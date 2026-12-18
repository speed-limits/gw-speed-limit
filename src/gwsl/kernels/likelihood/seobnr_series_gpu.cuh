// The strain series of one row of SEOBNRv5PHM, made and kept in the shared memory of the block that owns the row.
//
// The strain of a row is a sum of four series. Series j (j = 1..4) holds every term that turns with j times the
// orbital phase, so a change of the reference phase by x multiplies its spectrum by exp(i j x).
//
// What this file does, in the order the block runs it:
//   stage_nodes          copies the nodes of the waveform into the block, as single precision
//   inspiral_samples     the samples before the attachment: a thread takes a node interval and its samples
//   ringdown_samples     the samples after the attachment: a thread a sample
//   condition_series     LAL's conditioning of one series, in place
//
// Only the part of the segment that is not zero is kept (SeriesLayout). Nothing here writes device memory.
#pragma once

#include "waveforms/seobnr/synthesis.cuh"

namespace gwsl::seobnr {

constexpr int kGroups = 4;               // series of a row: the harmonics 1..4 of the reference phase
constexpr double kStrainScale = 0x1p70;  // the series are float32 and hold the strain times this
// The samples of the segment are those of the event (a power of two: the length of the transform), and so is the
// sample spacing. Two sizes of the conditioning are times, so samples of the event's spacing (EdgeFilter):
constexpr double kEdgeTailTime = 0.375;   // kept outside a series for the tails of the high-pass filter [s]
constexpr double kEdgeStripTime = 0.125;  // the longest taper of stage 2 that is made whole [s]

// ---------------------------------------------------------------------------------------------- where samples are
// Sample n of a series is sample shift + n of the segment: its last sample is the last of the segment.
// Place i of the memory of a series holds sample (first + i) mod segment of the segment.
struct SeriesLayout {
    int samples;  // samples of the series, up to its last one that is not zero
    int segment;  // samples of the segment
    int shift;    // segment - samples
    int first;    // the sample of the segment at place 0
    int length;   // places in use
};

// tail: the samples kept outside the series for the tails of the filter (EdgeFilter::tail)
SEOB_DEV SeriesLayout series_layout(int samples, int tail, int segment) {
    SeriesLayout s;
    s.samples = samples;
    s.segment = segment;
    s.shift = segment - samples;
    const bool compact = samples + 2 * tail <= segment;
    s.first = compact ? s.shift - tail : 0;
    s.length = compact ? samples + 2 * tail : segment;
    return s;
}

// The place of sample m of the segment, or -1 if the series keeps nothing there.
SEOB_DEV int series_place(const SeriesLayout& s, int m) {
    const int i = (m - s.first) & (s.segment - 1);
    return i < s.length ? i : -1;
}

// ---------------------------------------------------------------------------------------------- nodes
// A node of the waveform as the series read it: 88 bytes.
struct SeriesNode {
    double t;      // time [M]
    double phase;  // orbital phase, less the shift of the reference [rad]
    float omega;   // orbital frequency: the slope of the phase
    float unused;
    float d[kNodeSym];  // the eight envelopes D_{+1..+4}, D_{-1..-4} as (re, im)
};

// The nodes of a row, a thread a node. The envelopes are those without the antisymmetric modes (ys) plus the
// antisymmetric terms (ya) with the fit factors of the row as they are now.
SEOB_DEV void stage_nodes(const NodeBuffers& nb, const MergerRow& g, int row, int count, SeriesNode* nodes) {
    for (int q = threadIdx.x; q < count; q += blockDim.x) {
        const size_t at = (size_t)row * nb.cap + q;
        const double* ys = nb.ys + at * kNodeSym;
        const double* ya = nb.ya + at * kNodeAsym;
        cplx D[9];  // D[4 + m'], m' = -4..4
#pragma unroll
        for (int m = 1; m <= 4; ++m) {
            D[4 + m] = cplx(ys[2 * (m - 1)], ys[2 * (m - 1) + 1]);
            D[4 - m] = cplx(ys[8 + 2 * (m - 1)], ys[8 + 2 * (m - 1) + 1]);
        }
#pragma unroll
        for (int k = 0; k < 3; ++k) {  // the antisymmetric part of mode (l, l), l = k + 2
            const int l = k + 2;
            cplx f(1.0, 0.0);
            if (k == 0 && g.asym_flag[0]) f = f * (1.0 + g.b6 * ya[16]);
            if (g.asym_flag[k]) f = f * expi(g.asym_b1[k] * ya[17]);
            D[4 + (l - 1)] += cplx(ya[4 * k], ya[4 * k + 1]) * f;
            D[4 - (l - 1)] += cplx(ya[4 * k + 2], ya[4 * k + 3]) * conj(f);
            if (k == 0) {
                D[4 + 3] += cplx(ya[12], ya[13]) * f;
                D[4 - 3] += cplx(ya[14], ya[15]) * conj(f);
            }
        }
        SeriesNode node;
        node.t = nb.t[at];
        node.phase = nb.p[2 * at];
        node.omega = (float)nb.p[2 * at + 1];
        node.unused = 0.f;
#pragma unroll
        for (int m = 1; m <= 4; ++m) {
            node.d[2 * (m - 1)] = (float)D[4 + m].re;
            node.d[2 * (m - 1) + 1] = (float)D[4 + m].im;
            node.d[8 + 2 * (m - 1)] = (float)D[4 - m].re;
            node.d[8 + 2 * (m - 1) + 1] = (float)D[4 - m].im;
        }
        nodes[q] = node;
    }
}

// ---------------------------------------------------------------------------------------------- samples
// What the samples of a row need besides its nodes.
struct SeriesRow {
    SeriesLayout layout;
    float scale;        // strain of a unit sample, times kStrainScale (negative: LAL's sign)
    int taper;          // samples of the taper at the start (stage 1 of LAL's conditioning)
    double base_phase;  // the reference phase the series are made at
    int first;          // the memory holds the series from this one on (0: all four)
    int capacity;       // places of one series in memory
};
// groups, below: bit j of it says that series j (0..3, the harmonic j + 1) is wanted.

// A sample goes to memory with the scale, the taper and LAL's sign of the imaginary part.
SEOB_DEV void put_sample(const SeriesRow& r, float2* series, int j, int n, float taper, float re, float im) {
    const float a = taper * r.scale;
    series[(size_t)(j - r.first) * r.capacity + r.layout.shift - r.layout.first + n] = make_float2(a * re, -a * im);
}

// The samples before the attachment. A thread takes a node interval and makes its samples from registers:
// - an envelope is the cubic through four nodes around the interval;
// - the orbital phase is the cubic through its values and slopes at the two nodes of the interval.
// Double precision is used once an interval (the phase at its start), not once a sample.
SEOB_DEV void inspiral_samples(const SeriesNode* nodes, int count, const MergerRow& g, const SeriesRow& r,
                               unsigned groups, float2* series) {
    const double dt = g.dt;
    for (int lo = threadIdx.x; lo < count - 1; lo += blockDim.x) {
        const SeriesNode a = nodes[lo], b = nodes[lo + 1];
        const int k0 = lo == 0 ? 0 : (int)ceil(a.t / dt);
        const int k1 = min(lo == count - 2 ? g.idx_match + 1 : (int)ceil(b.t / dt), g.idx_match + 1);
        if (k1 <= k0) continue;
        // the four nodes of the envelope cubic: times from the start of the interval, values, weights
        const int s0 = min(max(lo - 1, 0), count - 4);
        float x[4], w[4], d[4][kNodeSym];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = (float)(nodes[s0 + i].t - a.t);
#pragma unroll
            for (int f = 0; f < kNodeSym; ++f) d[i][f] = nodes[s0 + i].d[f];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float product = 1.f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (j != i) product *= x[i] - x[j];
            w[i] = 1.f / product;
        }
        const float h = (float)(b.t - a.t), rise = (float)(b.phase - a.phase);
        const float slope_a = h * a.omega, slope_b = h * b.omega;
        // the carrier turns backwards with the orbital phase; one turn is taken out in double precision
        double turns = -(a.phase + r.base_phase) * (0.5 / kPi);
        turns -= rint(turns);
        const float angle0 = (float)(turns * (2.0 * kPi)), u0 = (float)(k0 * dt - a.t), du = (float)dt;
        for (int k = k0; k < k1; ++k) {
            const float u = u0 + (float)(k - k0) * du, q = u / h, q2 = q * q, q3 = q2 * q;
            const float e0 = u - x[0], e1 = u - x[1], e2 = u - x[2], e3 = u - x[3], e01 = e0 * e1, e23 = e2 * e3;
            const float c[4] = {w[0] * e1 * e23, w[1] * e0 * e23, w[2] * e01 * e3, w[3] * e01 * e2};
            const float angle =
                angle0 - (rise * (3.f * q2 - 2.f * q3) + slope_a * (q3 - 2.f * q2 + q) + slope_b * (q3 - q2));
            float sn, cs;
            sincosf(angle, &sn, &cs);
            const float taper = k < r.taper ? 0.5f - 0.5f * cospif((float)k / r.taper) : 1.f;
            float cr = cs, ci = sn;  // the carrier to the power j
#pragma unroll
            for (int j = 0; j < kGroups; ++j) {
                if (groups >> j & 1) {
                    float v[4];  // the two envelopes of series j at this sample
#pragma unroll
                    for (int part = 0; part < 4; ++part) {
                        const int f = (part < 2 ? 0 : 8) + 2 * j + (part & 1);
                        v[part] = c[0] * d[0][f] + c[1] * d[1][f] + c[2] * d[2][f] + c[3] * d[3][f];
                    }
                    put_sample(r, series, j, k, taper, (v[0] + v[2]) * cr - (v[1] - v[3]) * ci,
                               (v[0] - v[2]) * ci + (v[1] + v[3]) * cr);
                }
                const float next = cr * cs - ci * sn;
                ci = cr * sn + ci * cs;
                cr = next;
            }
        }
    }
}

// The samples after the attachment, a thread a sample: the merger and ringdown of each mode, turned to the observer.
// Double precision: there are some tens of them a row.
SEOB_DEV void ringdown_samples(const MergerRow& g, double nu, const SeriesRow& r, unsigned groups, float2* series) {
    for (int k = g.idx_match + 1 + threadIdx.x; k < r.layout.samples; k += blockDim.x) {
        const double tau = k * g.dt - g.t_attach;
        cplx h[kSym], ha[3];
        for (int i = 0; i < kSym; ++i) h[i] = mr_eval(g.mr[i], tau, nu);
        h[3] = g.mix_zero[0] ? cplx(0.0, 0.0) : h[0] * g.mix_c[0][0] + mr_eval(g.mix[0], tau, nu) * g.mix_c[0][1];
        h[5] = g.mix_zero[1] ? cplx(0.0, 0.0) : h[2] * g.mix_c[1][0] + mr_eval(g.mix[1], tau, nu) * g.mix_c[1][1];
        for (int i = 0; i < 3; ++i) ha[i] = mr_eval(g.amr[i], tau, nu);
        // the frame of the modes goes on turning at the rate of the ringdown
        const quat frame = quat_from_euler(g.euler_att[0] + tau * g.prec_rate, g.euler_att[1],
                                           g.euler_att[2] - cos(g.euler_att[1]) * tau * g.prec_rate);
        const quat to_observer = qmul(qconj(frame), g.q_obs2);
        double alpha, beta, gamma;
        euler_from_quat(to_observer, &alpha, &beta, &gamma);
        cplx Y[12];
        swsh12(beta, alpha, Y);
        cplx G[kGroups];
        for (int i = 0; i < kSym; ++i) {
            const int l = kSymL[i], m = kSymM[i];
            const double sign = (l & 1) ? -1.0 : 1.0;
            const cplx turned = h[i] * expi(-m * r.base_phase);
            G[m - 1] += Y[i] * turned + Y[6 + i] * conj(turned) * sign;
            // the antisymmetric modes already have the reference phase: their fits were made at it
            if (l == m) G[l - 2] += Y[i] * ha[l - 2] - Y[6 + i] * conj(ha[l - 2]) * sign;
        }
        const cplx twist = expi(2.0 * gamma);
        for (int j = 0; j < kGroups; ++j)
            if (groups >> j & 1) {
                const cplx v = G[j] * twist;
                put_sample(r, series, j, k, 1.f, (float)v.re, (float)v.im);
            }
    }
}

// Zeros where a series keeps places but has no sample: the room for the tails of the filter.
SEOB_DEV void clear_tails(const SeriesRow& r, unsigned groups, float2* series) {
    const int start = r.layout.shift - r.layout.first, end = start + r.layout.samples;
    for (int i = threadIdx.x; i < r.layout.length; i += blockDim.x) {
        if (i >= start && i < end) continue;
        for (int j = 0; j < kGroups; ++j)
            if (groups >> j & 1) series[(size_t)(j - r.first) * r.capacity + i] = make_float2(0.f, 0.f);
    }
}

// ---------------------------------------------------------------------------------------------- LAL's conditioning
// LAL's high-pass filter as condition_series applies it, from the host (gwsl.kernels.seobnr.edge_filter). Pole i is
// the pole of section i / 2 in the upper half plane, or its conjugate when i is odd.
constexpr int kEdgePoles = 8;
constexpr int kEdgeConstants = 278;                                             // doubles of the header
constexpr int kEdgePole = 5, kEdgeAlpha = 13, kEdgeEnd = 21, kEdgeStart = 149;  // places in constants
struct EdgeFilter {
    const double* constants;  // on the device: kappa0, the reaches, the poles, their alpha, and the two maps
    const float2* powers;     // on the device: p^d of the upper pole of each section for d < reach
    int reach[4], first[4];   // how far the mode of a section goes from an end [samples], and its first power
    int longest;              // the largest reach
    int tail;                 // samples kept outside a series for the tails (kEdgeTailTime, the longest reach at most)
    int strip;                // samples of a taper of stage 2 at most (kEdgeStripTime)
};
// Scratch of condition_series, in shared memory. The filtered samples of the four strips of stage 2 (4 strip
// places) are apart: the caller has room for them.
struct EdgeScratch {
    double2 sums[4 * kEdgePoles];
    float2 sizes[4 * kEdgePoles];
};

SEOB_DEV double2 edge_times(double2 a, double2 b) { return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
SEOB_DEV float2 edge_times(float2 a, float2 b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
// p_i^d, and zero past the reach of its section
SEOB_DEV float2 edge_power(const EdgeFilter& e, int i, int d) {
    const int s = i >> 1;
    if (d >= e.reach[s]) return make_float2(0.f, 0.f);
    const float2 p = e.powers[e.first[s] + d];
    return make_float2(p.x, (i & 1) ? -p.y : p.y);
}
// The sum of a value over the first eight lanes of a warp (a pole each), on each of them
SEOB_DEV float edge_sum8(float v) {
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// The value of pole i at a place of the constants (that of the conjugate pole is the conjugate)
SEOB_DEV double2 edge_constant(const EdgeFilter& e, int place, int i) {
    const double* c = e.constants + place + 2 * (i >> 1);
    return make_double2(c[0], (i & 1) ? -c[1] : c[1]);
}

// What LAL's conditioning needs of a row
struct ConditionRow {
    int start_taper, end_taper;  // samples of the one-cycle tapers of stage 2 (at least 4)
    int zeros_after;             // zeros that LAL's passes run over after the last sample of the series
};

// One series x (it has the taper of stage 1 already) becomes the series that the transform takes.
//
// LAL filters x with four sections of a Butterworth high-pass, each run forward and then backward over the series
// from a zero state, then tapers one cycle at each end. On an endless line the eight passes are a product with a
// real response at each frequency: the event arrays hold that response, so the bulk costs nothing here. A series
// is finite, though. Each pass loses what leaves the series, and that adds decaying modes of the four sections at
// its two ends. Their sizes follow from 16 sums of the series near its ends. This function adds, to the samples
// near the ends: the modes, the tapers of stage 2 on the filtered samples, and minus the endless-line filter
// outside the series (the tails). Against LAL's passes this is 5e-8 of the strain when the waveform starts well
// below the band and 2e-6 when it starts at its edge (tests/test_seobnr.py).
//
// Nothing waits for another sample but in the two strips of stage 2 (some 100 samples), where a lane a pole runs
// a recurrence.
// strips [4 e.strip]: scratch for the filtered samples of the strips of stage 2.
SEOB_DEV void condition_series(const SeriesLayout& s, const ConditionRow& c, const EdgeFilter& e, float2* xs,
                               EdgeScratch& scratch, float2* strips) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, nt = blockDim.x, nw = nt >> 5;
    const int L2 = s.samples, base = s.shift - s.first;  // sample n of the series is xs [base + n]
    if (L2 < 1) return;
    const bool stage2 = L2 >= 8;
    const int ns = c.start_taper, ne = c.end_taper, strip = e.strip;
    const int n_start = stage2 ? min(ns, min(L2, strip)) : 0, n_end = stage2 ? min(ne, min(L2, strip)) : 1;
    const int anchor = L2 - n_end;  // the last sample before the strip at the end

    // The sums of x with the modes, a warp a sum with its lanes over the samples: from the strip at the end back
    // (0..7), from the strip at the start on (8..15), over the strip at the end back from the last sample (16..23),
    // and over the strip at the start (24..31). The power of a lane goes on by p^32, with no load.
    for (int q = w; q < 4 * kEdgePoles; q += nw) {
        const int i = q & 7, kind = q >> 3, reach = e.reach[i >> 1];
        const int first = kind == 0 ? anchor : kind == 1 ? n_start : kind == 2 ? L2 - 1 : 0, way = kind & 1 ? 1 : -1;
        const int count = min(reach, kind == 0   ? anchor + 1
                                     : kind == 1 ? L2 - n_start
                                     : kind == 2 ? n_end - 1
                                                 : n_start);
        const float2 by = edge_power(e, i, 32);
        float2 pw = edge_power(e, i, lane);
        float sr = 0.f, si = 0.f;
        for (int d = lane; d < count; d += 32) {
            const float2 x = xs[base + first + way * d];
            sr += x.x * pw.x - x.y * pw.y;
            si += x.x * pw.y + x.y * pw.x;
            pw = edge_times(pw, by);
        }
        const double re = warp_sum((double)sr), im = warp_sum((double)si);
        if (lane == 0) scratch.sums[q] = make_double2(re, im);
    }
    __syncthreads();

    // The endless-line filter on the samples of the two strips. Warp 0 has the strip at the start and warp 1 that
    // at the end. Lanes 0..7, a pole each, go forward for what is before a sample, and lanes 8..15 go back for
    // what is after it.
    if (w < 2) {
        const bool at_start = w == 0, back = (lane & 8) != 0;
        const int i = lane & 7, first = at_start ? 0 : anchor + 1, count = at_start ? n_start : n_end - 1;
        const float kappa0 = (float)e.constants[0];
        const double2 pole64 = edge_constant(e, kEdgePole, i), alpha64 = edge_constant(e, kEdgeAlpha, i);
        const double2 from64 = scratch.sums[at_start ? kEdgePoles + i : i];  // the sum from the inner edge of the strip
        const float2 pole = make_float2((float)pole64.x, (float)pole64.y);
        const float2 alpha = lane < 16 ? make_float2((float)alpha64.x, (float)alpha64.y) : make_float2(0.f, 0.f);
        const float2 inner = edge_times(pole, make_float2((float)from64.x, (float)from64.y));
        float2* out = strips + (at_start ? 0 : 2 * strip) + (back ? strip : 0);
        float2 state = back == at_start ? inner : make_float2(0.f, 0.f);  // what comes from outside the strip
        for (int step = 0; step < count; ++step) {
            const int j = back ? count - 1 - step : step;
            const float2 x = xs[base + first + j];
            const float2 term = edge_times(alpha, state);
            const float re = edge_sum8(term.x), im = edge_sum8(term.y);
            if (lane == 0) out[j] = make_float2(kappa0 * x.x + re, kappa0 * x.y + im);
            if (lane == 8) out[j] = make_float2(re, im);
            state = edge_times(pole, make_float2(state.x + x.x, state.y + x.y));
        }
    }
    // The sizes, in warp 2: of the modes inside the series from its end (0..7) and from its start (8..15), and of
    // the tails after its end (16..23) and before its start (24..31).
    if (w == 2) {
        const int kind = lane >> 3, i = lane & 7, gap = c.zeros_after;
        // the sum from an end of the series itself: that of its strip, and that from the strip on
        auto whole = [&](int k, bool start) {
            const float2 far = edge_power(e, k, start ? n_start : n_end - 1);
            const double2 on = edge_times(scratch.sums[(start ? kEdgePoles : 0) + k], make_double2(far.x, far.y));
            const double2 strip = scratch.sums[(start ? 3 : 2) * kEdgePoles + k];
            return make_double2(strip.x + on.x, strip.y + on.y);
        };
        double2 v = make_double2(0.0, 0.0);
        if (kind < 2) {
            const double* M = e.constants + (kind ? kEdgeStart : kEdgeEnd) + 2 * kEdgePoles * i;
            for (int k = 0; k < kEdgePoles; ++k) {
                double2 sum = whole(k, kind == 1);
                if (kind == 0) {
                    const float2 far = edge_power(e, k, gap);
                    sum = edge_times(sum, make_double2(far.x, far.y));
                }
                const double2 ms = edge_times(make_double2(M[2 * k], M[2 * k + 1]), sum);
                v = make_double2(v.x + ms.x, v.y + ms.y);
            }
            if (kind == 0) {
                const float2 far = edge_power(e, i, gap);
                v = edge_times(v, make_double2(far.x, far.y));
            }
        } else {
            const double2 as = edge_times(edge_constant(e, kEdgeAlpha, i), whole(i, kind == 3));
            v = make_double2(-as.x, -as.y);
        }
        scratch.sizes[lane] = make_float2((float)v.x, (float)v.y);
    }
    __syncthreads();

    // The correction of each sample that the series keeps
    for (int place = t; place < s.length; place += nt) {
        const int m = (s.first + place) & (s.segment - 1), n = m - s.shift;
        // the tail after the end of the series starts at the start of the segment; the other ends at its start
        const int after = m + 1, before = (s.shift - m + s.segment) % s.segment;
        float vr = 0.f, vi = 0.f;
        // the modes of section k at the distance d, with the sizes of its pole and of the conjugate pole
        auto add = [&](int which, int k, int d) {
            if (d >= e.reach[k]) return;
            const float2 pw = e.powers[e.first[k] + d], a = scratch.sizes[which + 2 * k],
                         b = scratch.sizes[which + 2 * k + 1];
            vr += (a.x + b.x) * pw.x - (a.y - b.y) * pw.y;
            vi += (a.x - b.x) * pw.y + (a.y + b.y) * pw.x;
        };
        if (n >= 0) {
            const int to_end = L2 - 1 - n;
            if (to_end < e.longest || n < e.longest)
                for (int k = 0; k < 4; ++k) {
                    add(0, k, to_end);
                    add(kEdgePoles, k, n);
                }
            if (n < n_start || n > anchor) {  // LAL tapers the filtered sample
                float wk = 1.f;
                if (n < n_start) wk *= 0.5f - 0.5f * cospif((float)n / ns);
                if (n > anchor) wk *= 0.5f - 0.5f * cospif((float)(L2 - n) / ne);
                const float2* part = strips + (n < n_start ? n : 2 * strip + n - anchor - 1);
                const float Ix = part[0].x + part[strip].x, Iy = part[0].y + part[strip].y;
                vr = wk * (Ix + vr) - Ix;
                vi = wk * (Iy + vi) - Iy;
            }
        }
        if (after < e.longest || (before >= 1 && before < e.longest))
            for (int k = 0; k < 4; ++k) {
                add(2 * kEdgePoles, k, after);
                if (before >= 1) add(3 * kEdgePoles, k, before);
            }
        xs[place] = make_float2(xs[place].x + vr, xs[place].y + vi);
    }
    __syncthreads();
}

}  // namespace gwsl::seobnr
