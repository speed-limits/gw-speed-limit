// The tables of the bins in time (seobnr_time_bins.cuh), made on the device.
//
// A bin function is the cubic through four time edges of a unit value at one of them, on the carrier of a harmonic
// (the fiducial's phase, with time stretched for a member). Its spectrum over the band is a sum over the samples
// where it is, a few hundred at most, so it is made directly: no transform of the segment. From the spectra of a
// member come its tables, each a sum over the bins of the band:
//   the pairs     every two terms of two harmonics, with the weights of a detector (one product of matrices)
//   the split     each term's shares over the moments of the calibration's intervals, taken to the pairs of nodes
//   the data      every term with the data of a detector at every arrival sample, at the nodes
// The spectra and the split are in double precision: a share is a ratio of sums that can nearly cancel. The pairs
// and the data are sums in single precision, as the kernels that read them are.
#pragma once

#include "likelihood/seobnr_time_bins.cuh"

namespace gwsl::seobnr {

// The samples around the arrival sample where a function can be (TimeBins::grid_first, grid_count): as far back as
// a waveform that the segment holds can start (the samples of the segment; the functions of the far ends meet
// around the segment, where no row has both).
constexpr int kCarrierOver = 8;  // points a sample of the table of the carrier's phase
// The points of that table for a grid.
SEOB_HD int carrier_points(int grid_count) { return (grid_count - 1) * kCarrierOver + 1; }
constexpr int kSplitMoments = kCalInt * kPowerMoments;  // of the power: each interval's, each power of the place
static_assert(kPowerMoments == kPower, "the moments of the power of a bin");

// What the tables are made from, besides the tables of the event: on the device, as gwsl.kernels.seobnr_time_bins
// packs it after the edges.
struct BinTableInputs {
    const double* response;    // [nb]: the response of the filter of the conditioning at the bins of the band
    const double* to_nodes;    // [kCalInt][kDataMoments][kCalN]: the moments of the data to the nodes
    const double* to_pairs;    // [kSplitMoments][kNodePairs]: the moments of the power to the pairs of nodes
    const double* rate;        // [2][kGroups]: the rate of each phase before and after its table [rad a sample]
    const double* theta;       // [kGroups][carrier_points]: the phase of each harmonic of the fiducial
    const double2* reference;  // [members][offsets][kDetN][kGroups][edges]: the fiducial at the edges of each member
                               // (at time / stretch, as far off the sample as the rows of each offset), with the
                               // carrier still on it
};
// What the kernels below keep between them (one member at a time).
struct BinTableScratch {
    int* first;         // [grid_count]: the first of the four edges whose functions a sample has (-1: none)
    double* weight;     // [grid_count][4]: those functions there
    int* support;       // [edges][2]: the first and the last sample of the function of an edge
    float2* root;       // [samples of the segment]: exp(2 pi i k / samples)
    double2* turn;      // [half the samples]: exp(-2 pi i k / samples)
    double2* fold;      // [edges][samples]: the functions of a harmonic at the samples, then their transforms
    float* to_nodes;    // the inputs' in single precision
    double2* carrier;   // [kGroups][grid_count]: exp(i phase) at the samples
    double2* at_edges;  // [kGroups][edges]: at the edges
    double2* spectra;   // [kGroups][2 edges][nb]: of the functions of each harmonic, then of their conjugates
    float2* single;     // the same in single precision
    float* left;        // [kGroups padded][inner]: the left side of the product of the pairs
    float* right;       // [inner][kGroups 2 padded]: the right side
    float* product;     // [kGroups padded][kGroups 2 padded]
    double2* partner;   // [offsets][kDetN][kGroups][nb]: the conjugate of the spectrum of each reference
    double2* moments;   // [offsets + 1][kDetN][kHarmonicPairs][2 edges][kSplitMoments]: of each term with each
                        // reference, then with its own partner
};
// The floats of the product of the pairs: its inner size (the bins of the band as re, im, to a multiple of 16).
SEOB_HD int pair_inner(int nb) { return (2 * nb + 15) / 16 * 16; }

// ------------------------------------------------------------------------------------------------ once an event
// A thread a sample of the grid: the four edges around it whose cubic gives a value there, and the weight of each.
// At the arrival sample and before it the edges are the first `left`; after it the others.
__global__ void bin_functions_kernel(TimeBins bins, int* first, double* weight) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= bins.grid_count) return;
    const double at = bins.grid_first + g;
    const bool after = at > 0.0;
    const double* e = bins.edge_at + (after ? bins.left : 0);
    const int count = after ? bins.edges - bins.left : bins.left;
    first[g] = -1;
    for (int a = 0; a < 4; ++a) weight[4 * g + a] = 0.0;
    if (at < e[0] || at > e[count - 1]) return;
    int i = 0;  // the last edge at or before the sample
    while (i < count - 2 && e[i + 1] <= at) ++i;
    const int s = min(max(i - 1, 0), count - 4);
    for (int a = 0; a < 4; ++a) {
        double w = 1.0;
        for (int b = 0; b < 4; ++b)
            if (a != b) w *= (at - e[s + b]) / (e[s + a] - e[s + b]);
        weight[4 * g + a] = w;
    }
    first[g] = s + (after ? bins.left : 0);
}
// A thread an edge: the samples where its function is (one stretch of them: the edges are in order).
__global__ void bin_support_kernel(int edges, int grid_count, const int* first, int* support) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= edges) return;
    int lo = grid_count, hi = -1;
    for (int g = 0; g < grid_count; ++g)
        if (first[g] >= 0 && first[g] <= k && k <= first[g] + 3) {
            lo = min(lo, g);
            hi = max(hi, g);
        }
    support[2 * k] = lo;
    support[2 * k + 1] = hi;
}
// A thread a root of one, of as many as the segment has samples.
__global__ void bin_roots_kernel(int samples, float2* root) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= samples) return;
    double s, c;
    sincospi(2.0 * k / samples, &s, &c);
    root[k] = make_float2((float)c, (float)s);
}

// ------------------------------------------------------------------------------------------------ a member
// The phase of harmonic j of the fiducial at a sample from its attachment, with time stretched: the cubic through
// the four points of the table around the time, and a constant rate outside the table.
SEOB_DEV double carrier_phase(const TimeBins& bins, const BinTableInputs& in, int j, double sample, double stretch) {
    const int points = carrier_points(bins.grid_count);
    const double lo = bins.grid_first, hi = bins.grid_first + bins.grid_count - 1, t = sample / stretch;
    const double x = (fmin(fmax(t, lo), hi) - lo) * kCarrierOver;
    const int i = min(max((int)x, 1), points - 3);
    const double s = x - i;  // from point i, of the points i - 1 .. i + 2
    const double* y = in.theta + (size_t)j * points + i - 1;
    double phase = -s * (s - 1.0) * (s - 2.0) / 6.0 * y[0] + (s + 1.0) * (s - 1.0) * (s - 2.0) / 2.0 * y[1]
                   - (s + 1.0) * s * (s - 2.0) / 2.0 * y[2] + (s + 1.0) * s * (s - 1.0) / 6.0 * y[3];
    if (t < lo) phase += in.rate[j] * (t - lo);
    if (t > hi) phase += in.rate[kGroups + j] * (t - hi);
    return phase;
}
// A thread a point of the carrier of a member: exp(i phase) at the samples of the grid and at the edges; the
// conjugate at the edges is the table of the carriers.
__global__ void bin_carrier_kernel(TimeBins bins, BinTableInputs in, double stretch, double2* carrier,
                                   double2* at_edges, float2* table) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x, count = bins.grid_count, per = count + bins.edges;
    if (item >= kGroups * per) return;
    const int j = item / per, k = item % per;
    const bool grid = k < count;
    double s, c;
    sincos(carrier_phase(bins, in, j, grid ? bins.grid_first + k : bins.edge_at[k - count], stretch), &s, &c);
    if (grid) {
        carrier[(size_t)j * count + k] = make_double2(c, s);
    } else {
        at_edges[j * bins.edges + k - count] = make_double2(c, s);
        table[j * bins.edges + k - count] = make_float2((float)c, (float)-s);
    }
}

// The spectrum over the band of the function of an edge on the carrier of a harmonic, and of its conjugate, is a sum
// over the samples where the function is, which turns by one step of the bin a sample. Made bin by bin it is the
// samples of a function times the bins of the band, and both grow with the segment (35 ms a member for 8192
// samples, 3.2 s for 65536). So a function is put at the samples of the segment and transformed once,
// in double precision (radix 2, a launch a stage, the result in bit-reversed order), and the bins of the band are
// read from the transform: the function's at its bin, its conjugate's the conjugate at the bin of the opposite
// frequency. One harmonic at a time: `fold` has the functions of the edges of one.

// A thread a root of one: exp(-2 pi i k / samples) for k below half the samples (the turns of the stages).
__global__ void bin_turns_kernel(int samples, double2* turn) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (2 * k >= samples) return;
    double s, c;
    sincospi(-2.0 * k / samples, &s, &c);
    turn[k] = make_double2(c, s);
}
// A thread an edge and a sample of the segment: the function of the edge on the carrier of harmonic j there. The
// grid is longer than the segment (by what follows the arrival), so a sample of the segment is two samples of the
// grid at most, and a function has one of them.
__global__ void bin_fold_kernel(TimeBins bins, int samples, int j, const int* first, const double* weight,
                                const int* support, const double2* carrier, double2* fold) {
    const size_t item = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= (size_t)bins.edges * samples) return;
    const int n = (int)(item % samples), k = (int)(item / samples), lo = support[2 * k], hi = support[2 * k + 1];
    double re = 0.0, im = 0.0;
    for (int g = (n - bins.grid_first) % samples; g < bins.grid_count; g += samples)
        if (g >= lo && g <= hi) {
            const double w = weight[4 * g + k - first[g]];
            const double2 z = carrier[(size_t)j * bins.grid_count + g];
            re += z.x * w;
            im += z.y * w;
        }
    fold[item] = make_double2(re, im);
}
// A stage of the transforms of the functions (decimation in frequency): a thread a function and two samples half a
// span apart.
__global__ void bin_stage_kernel(int functions, int samples, int span, const double2* turn, double2* fold) {
    const size_t item = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int half = span / 2, pairs = samples / 2;
    if (item >= (size_t)functions * pairs) return;
    const int u = (int)(item % pairs), inside = u % half;
    double2* x = fold + item / pairs * samples + (u / half * span + inside);
    const double2 a = x[0], b = x[half], w = turn[(size_t)inside * (samples / span)];
    const double dr = a.x - b.x, di = a.y - b.y;
    x[0] = make_double2(a.x + b.x, a.y + b.y);
    x[half] = make_double2(dr * w.x - di * w.y, dr * w.y + di * w.x);
}
// A thread an edge and a bin of the band: the spectra there of the function of harmonic j and of its conjugate
// (times dt; the response of the filter is with the weights), from the transform of the function.
__global__ void bin_gather_kernel(TimeBins bins, EventConst E, double dt, int j, const double2* fold,
                                  double2* spectra, float2* single) {
    const size_t item = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = E.nb, K = bins.edges;
    if (item >= (size_t)K * nb) return;
    const int f = (int)(item % nb), k = (int)(item / nb), bin = E.k0 + f;
    const int shift = __clz(E.samples) + 1;  // 32 less the bits of a place in the transform
    const double2* x = fold + (size_t)k * E.samples;
    const double2 own = x[__brev((unsigned)bin) >> shift];
    const double2 opposite = x[__brev((unsigned)((E.samples - bin) & (E.samples - 1))) >> shift];
    const size_t plus = ((size_t)j * 2 * K + k) * nb + f, minus = plus + (size_t)K * nb;
    spectra[plus] = make_double2(own.x * dt, own.y * dt);
    spectra[minus] = make_double2(opposite.x * dt, -opposite.y * dt);
    single[plus] = make_float2((float)(own.x * dt), (float)(own.y * dt));
    single[minus] = make_float2((float)(opposite.x * dt), (float)(-opposite.y * dt));
}

// ------------------------------------------------------------------------------------------------ the pairs
// The table of the pairs of a detector: for a partner harmonic p and a harmonic j <= p,
//   [n][j][m] = 0.25 sum over the bins of w R(j, v) T(p, c),  n and m the places of c and v among `padded`,
// with R(j, v) the spectrum of term v of j, and T(p, c) what the real part (c < K) or the imaginary part (c >= K)
// of value c of p stands for: the conjugates of its two terms, added, or their difference times i.
// A complex product is two real ones: the left side has T as (re, im) along the bins, the right side w R as
// (re, -im) for the real part of the product and (im, re) for the imaginary part.

// A thread a harmonic, an edge and a bin: the two rows of the left side that the edge has.
__global__ void pair_left_kernel(TimeBins bins, int nb, const float2* single, float* left) {
    const size_t item = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int K = bins.edges, half = bins.padded / 2, inner = pair_inner(nb);
    if (item >= (size_t)kGroups * K * nb) return;
    const int f = (int)(item % nb), k = (int)(item / nb % K), p = (int)(item / ((size_t)nb * K));
    const float2 a = single[((size_t)p * 2 * K + k) * nb + f], b = single[((size_t)p * 2 * K + K + k) * nb + f];
    float* real = left + ((size_t)p * bins.padded + k) * inner + 2 * f;
    float* imaginary = left + ((size_t)p * bins.padded + half + k) * inner + 2 * f;
    real[0] = a.x + b.x;
    real[1] = -(a.y + b.y);
    imaginary[0] = b.y - a.y;
    imaginary[1] = b.x - a.x;
}
// A thread a bin, a harmonic and a term: its four entries of the right side, with the weights of a detector.
__global__ void pair_right_kernel(TimeBins bins, int nb, const float* ww, const float2* single, float* right) {
    const size_t item = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int K = bins.edges, half = bins.padded / 2, width = kGroups * 2 * bins.padded;
    if (item >= (size_t)kGroups * 2 * K * nb) return;
    const int f = (int)(item % nb), v = (int)(item / nb % (2 * K)), j = (int)(item / ((size_t)nb * 2 * K));
    const float2 r = single[((size_t)j * 2 * K + v) * nb + f];
    const float q = 0.25f * ww[f];
    const int m = v < K ? v : half + v - K;
    float* even = right + (size_t)(2 * f) * width + (j * bins.padded + m) * 2;
    float* odd = even + width;
    even[0] = q * r.x;
    odd[0] = -q * r.y;
    even[1] = q * r.y;
    odd[1] = q * r.x;
}
// A thread a float of the table of the pairs of a detector: the rows of partner p are the rows of the product, as
// far as harmonic p.
__global__ void pair_table_kernel(int padded, const float* product, float* table) {
    const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = row / padded, n = row % padded, width = (p + 1) * 2 * padded;
    if (col >= width) return;
    table[(size_t)padded * padded * p * (p + 1) + (size_t)n * width + col] =
        product[(size_t)row * (kGroups * 2 * padded) + col];
}

// ------------------------------------------------------------------------------------------------ the split
// A thread an offset, a detector, a harmonic and a bin: the conjugate of the spectrum of the reference of the
// harmonic (the fiducial over the carrier at the edges, on the functions of one sense).
__global__ void split_reference_kernel(TimeBins bins, int nb, const double2* reference, const double2* at_edges,
                                       const double2* spectra, double2* partner) {
    const size_t item = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int K = bins.edges;
    if (item >= (size_t)bins.offsets * kDetN * kGroups * nb) return;
    const int f = (int)(item % nb), h = (int)(item / nb % kGroups);
    const double2* u = reference + item / nb * K;  // [edges] of this offset, detector and harmonic
    double re = 0.0, im = 0.0;
    for (int k = 0; k < K; ++k) {
        // u over the carrier (the carrier has size one), times the spectrum
        const double2 c = at_edges[h * K + k], r = spectra[((size_t)h * 2 * K + k) * nb + f];
        const double ur = u[k].x * c.x + u[k].y * c.y, ui = u[k].y * c.x - u[k].x * c.y;
        re += ur * r.x - ui * r.y;
        im += ur * r.y + ui * r.x;
    }
    partner[item] = make_double2(re, -im);
}
// The harmonics of a pair: pairs go by their lag, lag (9 - lag) / 2 + j for the harmonics j and j + lag.
SEOB_HD void pair_harmonics(int pair, int* lag, int* j) {
    int l = 0;
    while (l < kGroups - 1 && (l + 1) * (9 - (l + 1)) / 2 <= pair) ++l;
    *lag = l;
    *j = pair - l * (9 - l) / 2;
}
// A thread a reference (the offsets, then the term's own partner), a detector, a pair of harmonics, a term and an
// interval of the calibration: the sum over the bins of the interval of the weighted term times the reference,
// times each power of the place of a bin.
__global__ void split_moments_kernel(TimeBins bins, EventConst E, const double* w, const double* bas,
                                     const double* response, const double2* spectra, const double2* partner,
                                     double2* moments) {
    const size_t item = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = E.nb, K2 = 2 * bins.edges;
    if (item >= (size_t)(bins.offsets + 1) * kDetN * kHarmonicPairs * K2 * kCalInt) return;
    const int iv = (int)(item % kCalInt), v = (int)(item / kCalInt % K2);
    const int pair = (int)(item / ((size_t)kCalInt * K2) % kHarmonicPairs);
    const int d = (int)(item / ((size_t)kCalInt * K2 * kHarmonicPairs) % kDetN);
    const int which = (int)(item / ((size_t)kCalInt * K2 * kHarmonicPairs * kDetN));
    int lag, j;
    pair_harmonics(pair, &lag, &j);
    const double2* term = spectra + ((size_t)j * K2 + v) * nb;
    const double2* own = spectra + ((size_t)(j + lag) * K2 + v) * nb;
    const bool alone = which == bins.offsets;
    const double2* with = partner + ((size_t)((alone ? 0 : which) * kDetN + d) * kGroups + j + lag) * nb;
    const double scale = 0.25 / (kStrainScale * kStrainScale);
    double sum[kPower][2] = {};
#pragma unroll 1
    for (int f = E.ib[d][iv]; f < E.ib[d][iv + 1]; ++f) {
        const double q = scale * w[(size_t)d * nb + f] * response[f] * response[f];
        const double place = bas[((size_t)d * nb + f) * 4 + 1];
        const double ar = q * term[f].x, ai = q * term[f].y;
        const double br = alone ? own[f].x : with[f].x, bi = alone ? -own[f].y : with[f].y;
        double re = ar * br - ai * bi, im = ar * bi + ai * br;
#pragma unroll
        for (int p = 0; p < kPower; ++p) {
            sum[p][0] += re;
            sum[p][1] += im;
            re *= place;
            im *= place;
        }
    }
    double2* out = moments + item * kPower;
#pragma unroll
    for (int p = 0; p < kPower; ++p) out[p] = make_double2(sum[p][0], sum[p][1]);
}
// A block an offset, a detector and a pair of harmonics; a thread a term: its shares over the moments (the moments
// with the reference over their sum; the term's own where the reference has next to nothing of it), taken to the
// pairs of nodes, to the table of the split of the member: [offset][detector][pair][padded][kSplitShares] shares
// (re, im). (The table once had every share a second time, times i, for a product of real numbers: the kernel of
// the split multiplies complex numbers, and half the table passes through it.)
__global__ void split_table_kernel(TimeBins bins, const double* to_pairs, const double2* moments, float* table) {
    const int v = threadIdx.x, K = bins.edges, K2 = 2 * K;
    const int pair = blockIdx.x % kHarmonicPairs, d = blockIdx.x / kHarmonicPairs % kDetN;
    const int o = blockIdx.x / (kHarmonicPairs * kDetN);
    __shared__ double size[256];
    const size_t each = (size_t)kSplitMoments;
    const double2* with = moments + (((size_t)(o * kDetN + d) * kHarmonicPairs + pair) * K2 + min(v, K2 - 1)) * each;
    const double2* own =
        moments + (((size_t)(bins.offsets * kDetN + d) * kHarmonicPairs + pair) * K2 + min(v, K2 - 1)) * each;
    double tr = 0.0, ti = 0.0, ar = 0.0, ai = 0.0;  // the sums of the moments of the power 0
    for (int iv = 0; iv < kCalInt; ++iv) {
        tr += with[iv * kPower].x;
        ti += with[iv * kPower].y;
        ar += own[iv * kPower].x;
        ai += own[iv * kPower].y;
    }
    size[v] = v < K2 ? sqrt(tr * tr + ti * ti) : 0.0;
    __syncthreads();
    if (v >= K2) return;
    double largest = 0.0;
    for (int k = 0; k < K2; ++k) largest = fmax(largest, size[k]);
    const bool good = size[v] > 1e-9 * largest;
    // one over the sum (of the term's own: over its size)
    const double norm = good ? tr * tr + ti * ti : fmax(sqrt(ar * ar + ai * ai), 1e-300);
    const double2* from = good ? with : own;
    const double sr = good ? tr / norm : 1.0 / norm, si = good ? -ti / norm : 0.0;
    const int n = v < K ? v : bins.padded / 2 + v - K;
    float* row = table + (((size_t)(o * kDetN + d) * kHarmonicPairs + pair) * bins.padded + n) * kSplitWidth;
    for (int q = 0; q < kNodePairs; ++q) {
        double re = 0.0, im = 0.0;
        for (int m = 0; m < kSplitMoments; ++m) {
            const double weight = to_pairs[m * kNodePairs + q];
            re += weight * from[m].x;
            im += weight * from[m].y;
        }
        row[2 * q] = (float)(re * sr - im * si);
        row[2 * q + 1] = (float)(re * si + im * sr);
    }
}

// ------------------------------------------------------------------------------------------------ the data
// A block a detector, a harmonic and an edge (and a stretch of arrivals); a thread an arrival sample: the products
// with the data of the two terms of the edge at the nodes of the calibration, as the real and the imaginary part
// of the value of the edge have them; for the second harmonic also their sums over the nodes (the whole band: the
// functions of the nodes add up to one), for the best phase. An arrival a sample later turns a bin by its number
// of steps: the roots of one.
__global__ void bin_data_kernel(TimeBins bins, EventConst E, const float2* dw, const float* bas, const float* to_nodes,
                                const float2* root, const float2* single, float2* data, float2* phase) {
    const int arrival = blockIdx.y * blockDim.x + threadIdx.x, K = bins.edges, nb = E.nb;
    if (arrival >= bins.arrivals) return;
    const int k = blockIdx.x % K, j = blockIdx.x / K % kGroups, d = blockIdx.x / (K * kGroups);
    // (the turns of a bin are taken modulo the samples of the segment, a power of two: unsigned products)
    const unsigned mask = (unsigned)E.samples - 1u, turns = (unsigned)(bins.first_arrival[d] + arrival) & mask;
    const float2* function = single + ((size_t)j * 2 * K + k) * nb;
    const float2* conjugate = function + (size_t)K * nb;
    float at[2][kCalN][2] = {};  // of the function and of its conjugate, at the nodes
    for (int iv = 0; iv < kCalInt; ++iv) {
        float m[2][kDataMoments][2] = {};
#pragma unroll 1
        for (int f = E.ib[d][iv]; f < E.ib[d][iv + 1]; ++f) {
            const float2 turn = root[((unsigned)(E.k0 + f) * turns) & mask], x = dw[(size_t)d * nb + f];
            const float cr = x.x * turn.x - x.y * turn.y, ci = x.x * turn.y + x.y * turn.x;
            const float place = bas[((size_t)d * nb + f) * 4 + 1];
#pragma unroll
            for (int sense = 0; sense < 2; ++sense) {
                const float2 r = sense ? conjugate[f] : function[f];
                float re = r.x * cr + r.y * ci, im = r.x * ci - r.y * cr;  // the conjugate of r, times the data
#pragma unroll
                for (int p = 0; p < kDataMoments; ++p) {
                    m[sense][p][0] += re;
                    m[sense][p][1] += im;
                    re *= place;
                    im *= place;
                }
            }
        }
#pragma unroll
        for (int p = 0; p < kDataMoments; ++p)
            for (int node = 0; node < kCalN; ++node) {
                const float weight = 0.5f * to_nodes[(iv * kDataMoments + p) * kCalN + node];
#pragma unroll
                for (int sense = 0; sense < 2; ++sense) {
                    at[sense][node][0] += weight * m[sense][p][0];
                    at[sense][node][1] += weight * m[sense][p][1];
                }
            }
    }
    const size_t place = (((size_t)d * bins.arrivals + arrival) * kGroups + j) * bins.padded;
    float2* real = data + (place + k) * kCalN;
    float2* imaginary = data + (place + bins.padded / 2 + k) * kCalN;
    float2 whole[2] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
    for (int node = 0; node < kCalN; ++node) {
        // the two terms added, and their difference times i
        real[node] = make_float2(at[0][node][0] + at[1][node][0], at[0][node][1] + at[1][node][1]);
        imaginary[node] = make_float2(at[0][node][1] - at[1][node][1], at[1][node][0] - at[0][node][0]);
        whole[0].x += real[node].x;
        whole[0].y += real[node].y;
        whole[1].x += imaginary[node].x;
        whole[1].y += imaginary[node].y;
    }
    if (j == 1) {
        float2* out = phase + ((size_t)d * bins.arrivals + arrival) * bins.padded;
        out[k] = whole[0];
        out[bins.padded / 2 + k] = whole[1];
    }
}

}  // namespace gwsl::seobnr
