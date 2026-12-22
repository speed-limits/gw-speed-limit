// The likelihood of a row of SEOBNRv5PHM from the nodes of its waveform, marginalised over the reference phase and
// the calibration. One block owns one row and keeps its series and its spectra in shared memory. GPU only.
//
// Model of a detector (bilby's GravitationalWaveTransient with a CubicSpline calibration):
//   h(f) = (F+ H+(f) + Fx Hx(f)) exp(-2 pi i f tau) K(f)
// H+, Hx: the transform of the conditioned series. tau: when the attachment of the waveform (the peak of its
// (2,2) mode) arrives at the detector. K = (1 + dA)(2 + i dphi) / (2 - i dphi), with dA and dphi cubic splines in
// log f through ten nodes with Gaussian priors. The mean of K is in the data on the host; its fluctuations enter to
// first order, so at a fixed phase ln L is quadratic in them and their Gaussian marginal is
//   ln L = ln L0 + g^T (F + Sigma^-1)^-1 g / 2 - ln det(1 + Sigma F) / 2,
// two 10 x 10 Cholesky solves a detector. Where the preferred calibration leaves 3 sigma the value is ln L0.
//
// The phase. A change x of the reference phase multiplies the spectrum of series j by exp(i j x), so
//   ln L0(x) = Re sum_j exp(-i j x) Z_j - G_0 / 2 - sum_{d = 1..3} Re(exp(-i d x) G_d),
//   Z_j = sum conj(H_j) d' w',   G_d = sum_j sum H_j conj(H_{j+d}) w',
// a short trigonometric series. It is evaluated on 1024 phases and L is averaged over them. Two things are only
// right at the phase the series were made at (a part of a series with the carrier of the other sign, and the fits of
// the antisymmetric modes), so the series are made twice: best_phase_kernel finds the best phase from series 2
// alone, and marginal_kernel makes the four series at that phase.
//
// The sums. Z_j and G_d, and their moments with the spline functions of the calibration, are sums over the bins of
// the band. A thread belongs to one detector, one interval of the spline and one of the two kinds of sum, and keeps
// its sums in registers from the first bin to the last. The spline functions of an interval are cubics of the place
// b of a bin in it, so a thread sums with the powers 1, b, .., b^6 and the moments follow at the end.
#pragma once

#include <algorithm>

#include "likelihood/seobnr_comb_gpu.cuh"

namespace gwsl::seobnr {

constexpr int kCalN = 10, kCalInt = kCalN - 1, kDetN = GWSL_EOB_DETECTORS;
static_assert(kDetN >= 1 && kDetN <= 3);

// ---------------------------------------------------------------------------------------------- the event
// The band, the segment and the nodes of the calibration are those of the event. A detector has its own nodes (ten,
// equally spaced in log f, so one node matrix for all), and a band that may start higher than the others': its
// weights are zero below it.
struct EventConst {
    double t_start, gmst0, gmst_rate, t_gmst;  // gmst = gmst0 + gmst_rate (t_geo - t_gmst)
    double Dt[kDetN][9], vtx[kDetN][3], c_light;
    double C[kCalN][kCalN];  // bilby's node matrix
    double sigA2[kDetN][kCalN], sigP2[kDetN][kCalN];
    int k0, nb;            // first bin (f = k0 df) and the number of bins
    int ib[kDetN][kCalN];  // bins of interval i of a detector: [ib[i], ib[i+1]) (ib[kCalInt] = nb)
    int samples, combs;    // of the segment (a power of two), and its combs of 512 bins
    double df;
};
struct EventData {
    const double2* d;   // [det][nb] data with the mean calibration
    const double* w;    // [det][nb] weights 4 df |K_mu|^2 / S
    const double* bas;  // [det][nb][4] the spline functions a, b, c, d of the bin's interval
};
// The same in single precision, with the factors of kStrainScale that keep the products in range, and with the
// response of the high-pass filter of the conditioning.
struct EventData32 {
    const float2* dw;  // [det][nb] d' w' r / kStrainScale
    const float* ww;   // [det][nb] w' r^2 / kStrainScale^2
    const float* bas;  // [det][nb][4] as EventData::bas
};
struct LnlRow {  // where a row is in the sky and in time
    double ra, dec, psi, t_geo;
};

// exp(2 pi i k / 1024), from the handler
__device__ double2 detector_phasors[1024];

// sin and cos of an angle in turns: the nearest 1/1024 turn from the table, then a short series for the rest.
__device__ __forceinline__ void detector_sincos(double turns, double* sn, double* cs) {
    if (!(fabs(turns) < 0x1p40)) {
        sincospi(2. * turns, sn, cs);
        return;
    }
    constexpr double magic = 0x1.8p52, step = 0x1.921fb54442d18p-8;
    constexpr double h2 = step * step, h4 = h2 * h2;
    const double index = fma(turns, 1024., magic);
    const double x = fma(turns, 1024., magic - index), x2 = x * x;
    const double cr = fma(x2, fma(x2, h4 / 24., -h2 / 2.), 1.);
    const double sr = x * fma(x2, fma(x2, h4 * step / 120., -h2 * step / 6.), step);
    const double2 anchor = detector_phasors[__double_as_longlong(index) & 1023];
    *cs = fma(anchor.x, cr, -anchor.y * sr);
    *sn = fma(anchor.x, sr, anchor.y * cr);
}

// The antenna factors of detector d and the time the signal reaches it after the centre of the Earth.
SEOB_DEV void response(const EventConst& E, int d, double ra, double dec, double psi, double gmst, double* fp,
                       double* fx, double* delay) {
    const double phi = ra - gmst, theta = 0.5 * kPi - dec;
    double sp, cp, st, ct, sq, cq;
    sincos(phi, &sp, &cp);
    sincos(theta, &st, &ct);
    sincos(psi, &sq, &cq);
    const double u[3] = {cp * ct, ct * sp, -st}, v[3] = {-sp, cp, 0.0};
    double m[3], nn[3];
    for (int i = 0; i < 3; ++i) {
        m[i] = -u[i] * sq - v[i] * cq;
        nn[i] = -u[i] * cq + v[i] * sq;
    }
    double a = 0.0, b = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            a += E.Dt[d][3 * i + j] * (m[i] * m[j] - nn[i] * nn[j]);
            b += E.Dt[d][3 * i + j] * (m[i] * nn[j] + nn[i] * m[j]);
        }
    *fp = a;
    *fx = b;
    const double nh[3] = {st * cp, st * sp, ct};
    *delay = -(nh[0] * E.vtx[d][0] + nh[1] * E.vtx[d][1] + nh[2] * E.vtx[d][2]) / E.c_light;
}

// ---------------------------------------------------------------------------------------------- the phase
constexpr int kPhaseGrid = 1024;      // phases of the grid
constexpr double kPhasePrune = 40.0;  // nats below the best phase where a phase gets no calibration term
constexpr int kMargAux = 4;  // of a row: the attachment in the segment [s], the best phase, ln L0 there, phases kept
static_assert(kPhaseGrid == 1024, "the phases of the grid are those of detector_phasors");

// cos and sin of j x, j = 1..4, at phase n of the grid.
SEOB_DEV void phase_powers(int n, double* er, double* ei) {
    const double2 phasor = detector_phasors[n];
    const double cs = phasor.x, sn = phasor.y;
    er[0] = cs;
    ei[0] = sn;
    for (int j = 1; j < kGroups; ++j) {
        er[j] = er[j - 1] * cs - ei[j - 1] * sn;
        ei[j] = er[j - 1] * sn + ei[j - 1] * cs;
    }
}

// The sums G_d of a bin or of many: G_0, then (re, im) of G_1, G_2, G_3.
constexpr int kPower = 7;
// |sum_j exp(i j x) H_j|^2 from them, with the powers of phase_powers.
SEOB_DEV double power_at_phase(const double* G, const double* er, const double* ei) {
    double v = G[0];
    for (int d = 1; d < kGroups; ++d) v += 2.0 * (er[d - 1] * G[2 * d - 1] + ei[d - 1] * G[2 * d]);
    return v;
}

// ---------------------------------------------------------------------------------------------- the row of a block
// Device memory for the rows whose nodes or series do not fit in the shared memory of a block. A block takes a free
// slot and gives it back, so there are as many slots as blocks that run at once.
// The blocks of a likelihood kernel that an SM should hold. With more than one, the series of every row are in a
// slot of device memory and the shared memory of a block holds its transforms only.
#ifndef GWSL_LIKELIHOOD_BLOCKS
#define GWSL_LIKELIHOOD_BLOCKS 1
#endif
constexpr int kLikelihoodBlocks = GWSL_LIKELIHOOD_BLOCKS;

struct LongRowSlots {
    float2* spectra;    // Optional detector spectra of the reference row.
    float2* series;     // [count][kGroups][samples of the segment]
    SeriesNode* nodes;  // [count][the capacity of the nodes of a row]
    int* taken;         // [count]: 0 free, 1 taken
    int count;
};

constexpr int kRowWords = (sizeof(MergerRow) + 7) / 8;
constexpr size_t kWorkBytes = sizeof(float2) * kCombSlots * kCombBins;  // the transforms of a pass: 32 kB
constexpr int kWorkNodes = (int)(kWorkBytes / sizeof(SeriesNode));      // nodes that fit there before the passes
// Shared memory that the two kernels declare themselves (the row of the merger, the scratch of the conditioning and
// small tables), rounded up: the launch gives a block what is left of the device's limit.
constexpr size_t kStaticShared = 12 * 1024;
static_assert(sizeof(double) * kRowWords + sizeof(EdgeScratch) + 1024 <= kStaticShared, "the estimate above");

struct RowPlan {
    SeriesRow series;
    ConditionRow condition;
    double attach_time;  // of the attachment from the start of the transform's segment [s]
    double nu;
    float dt;                           // sample spacing [s]
    int nodes;                          // nodes of the row
    int slot;                           // of LongRowSlots, or -1
    int nodes_in_slot, series_in_slot;  // what the slot holds
};

// The plan of a row, on one thread. places: samples that the shared memory of the block holds. The kernel keeps
// the n_series series from series first on.
SEOB_DEV RowPlan plan_row(const DynBuffers& b, const MergerBuffers& mb, const NodeBuffers& nb, const PhysRow* phys,
                          const EdgeFilter& filter, const MergerRow& g, int row, int places, int first, int n_series,
                          double base_phase, const LongRowSlots& slots) {
    RowPlan p;
    const PhysRow source = phys[row];
    const CondRow c = b.cond[row];
    const double total_mass = source.m1 + source.m2, dt = source.dt;
    const SeriesLayout layout = series_layout(g.idx_match + g.n_ring + 1, filter.tail, source.samples);
    p.series.layout = layout;
    p.series.scale = (float)(-total_mass * kMrsunSI / (mb.ext[row].distance * 1e6 * kPcSI) * kStrainScale);
    // LALSimulation (LALSimInspiral.c): XLALSimInspiralTDConditionStage1, the taper over the extra time at the start
    p.series.taper = (int)llround(c.textra1 / dt);
    p.series.base_phase = base_phase;
    p.series.first = first;
    // LALSimulation: XLALSimInspiralTDConditionStage2, one cycle at each end (f_min, and the orbit at 6 M), 4 samples
    // at least
    p.condition.start_taper = max((int)llround(1.0 / (c.f_min_eff * dt)), 4);
    p.condition.end_taper = max((int)llround(1.0 / (c.f_isco6 * dt)), 4);
    p.condition.zeros_after = g.n_total - layout.samples;
    p.attach_time = (layout.shift + g.t_attach / g.dt) * dt;
    p.nu = b.rows[row].pn.nu;
    p.dt = (float)dt;
    p.nodes = nb.count[row];
    p.nodes_in_slot = p.nodes > kWorkNodes;
    p.series_in_slot = layout.length * n_series > places;
    p.series.capacity = p.series_in_slot ? source.samples : places / n_series;
    p.slot = -1;
    if (p.nodes_in_slot || p.series_in_slot) {
        int slot = row % slots.count;
        while (atomicCAS(&slots.taken[slot], 0, 1) != 0) slot = slot + 1 == slots.count ? 0 : slot + 1;
        p.slot = slot;
    }
    return p;
}

// The series of the plan, conditioned: every thread of the block calls it. work: the shared memory of the transforms
// (it holds the nodes until the samples are made). groups: bit j - 1 for series j.
SEOB_DEV float2* make_series(const NodeBuffers& nb, const MergerRow& g, const EdgeFilter& filter, const RowPlan& p,
                             const LongRowSlots& slots, int row, unsigned groups, float2* work, float2* store,
                             EdgeScratch& edge) {
    SeriesNode* nodes = p.nodes_in_slot ? slots.nodes + (size_t)p.slot * nb.cap : reinterpret_cast<SeriesNode*>(work);
    float2* series =
        p.series_in_slot ? slots.series + (size_t)p.slot * kGroups * p.series.layout.segment : store;
    stage_nodes(nb, g, row, p.nodes, nodes);
    __syncthreads();
    clear_tails(p.series, groups, series);
    inspiral_samples(nodes, p.nodes, g, p.series, groups, series);
    ringdown_samples(g, p.nu, p.series, groups, series);
    __syncthreads();
    // (the samples are made: the memory of the transforms is free for the strips of the conditioning)
    for (int j = 0; j < kGroups; ++j)
        if (groups >> j & 1)
            condition_series(p.series.layout, p.condition, filter,
                             series + (size_t)(j - p.series.first) * p.series.capacity, edge, work);
    return series;
}

// The strain of one series in a detector at a bin, times kStrainScale: z and zc are the bin and the bin of the
// conjugate frequency.
SEOB_DEV float2 detector_strain(float2 z, float2 zc, float dt, float fp, float fx) {
    float2 plus, cross;
    comb_polarisations(z, zc, dt, &plus, &cross);
    return make_float2(fp * plus.x + fx * cross.x, fp * plus.y + fx * cross.y);
}

// The bins of comb r from bin lo of the band to bin hi: their first index in the comb and the index after the last.
SEOB_DEV void comb_range(const EventConst& E, int r, int lo, int hi, int* m_lo, int* m_hi) {
    *m_lo = max(E.k0 + lo - r + E.combs - 1, 0) / E.combs;
    *m_hi = min(max(E.k0 + hi - r + E.combs - 1, 0) / E.combs, kCombBins);
}

// ---------------------------------------------------------------------------------------------- the best phase
// The passes for one series: every comb of the one series of the block, eight a pass. First comb 0 and the middle
// one (each holds its own conjugate frequencies), then the others in pairs r, combs - r (each holds the other's):
// for sixteen combs 0, 8, 1, 15, 2, 14, 3, 13, then 4, 12, 5, 11, 6, 10, 7, 9. -1: no comb (a segment of four combs).
SEOB_DEV int phase_comb(int combs, int pass, int slot) {
    const int q = pass * kCombSlots + slot, pair = q >> 1;
    if (q >= combs) return -1;
    return pair == 0 ? (q ? combs / 2 : 0) : (q & 1 ? combs - pair : pair);
}
// The slot of the comb with the conjugate frequencies.
SEOB_DEV int phase_mirror(int pass, int slot) { return pass == 0 && slot < 2 ? slot : slot ^ 1; }

// The phase that makes Re exp(-2 i x) Z_2 largest, in [0, pi), to phase [row]: series 2 alone, at the phase 0.
// One block a row. places: samples that the shared memory after the transforms holds.
__global__ void __launch_bounds__(kCombBlock, kLikelihoodBlocks)
    best_phase_kernel(DynBuffers b, MergerBuffers mb, NodeBuffers nb, const PhysRow* phys, EdgeFilter filter,
                      EventConst E, EventData32 ev32, const LnlRow* sky, LongRowSlots slots, int places,
                      double* phase) {
    const int row = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31;
    if (mb.rows[row].status) {
        if (t == 0) phase[row] = 0.0;
        return;
    }
    extern __shared__ __align__(16) unsigned char memory[];
    float2* work = reinterpret_cast<float2*>(memory);
    float2* store = reinterpret_cast<float2*>(memory + kWorkBytes);
    __shared__ __align__(16) double row_words[kRowWords];
    __shared__ RowPlan plan;
    __shared__ EdgeScratch edge;
    __shared__ double resp[kDetN][3], part[kCombBlock / 32][2];
    {
        const double* from = reinterpret_cast<const double*>(&mb.rows[row]);
        for (int i = t; i < kRowWords; i += blockDim.x) row_words[i] = from[i];
    }
    __syncthreads();
    const MergerRow& g = *reinterpret_cast<const MergerRow*>(row_words);
    const LnlRow x = sky[row];
    if (t == 0) plan = plan_row(b, mb, nb, phys, filter, g, row, places, 1, 1, 0.0, slots);
    if (t < kDetN)
        response(E, t, x.ra, x.dec, x.psi, E.gmst0 + E.gmst_rate * (x.t_geo - E.t_gmst), &resp[t][0], &resp[t][1],
                 &resp[t][2]);
    __syncthreads();
    const float2* series = make_series(nb, g, filter, plan, slots, row, 2u, work, store, edge);

    // Assign 256 threads to each detector after the 512-thread transform.
    const int mine = t & 255;
    float zr = 0.f, zi = 0.f;
    for (int pass = 0; pass * kCombSlots < E.combs; ++pass) {
        CombPass combs;
#pragma unroll
        for (int slot = 0; slot < kCombSlots; ++slot) {
            combs.comb[slot] = (short)phase_comb(E.combs, pass, slot);
            combs.series[slot] = 0;
        }
        comb_transforms(combs, plan.series.layout, series, plan.series.capacity, work);
        for (int d = t >> 8; d < kDetN; d += 2) {
            const float fp = (float)resp[d][0], fx = (float)resp[d][1];
            const double tau = (x.t_geo - E.t_start) - plan.attach_time + resp[d][2];
#pragma unroll
            for (int slot = 0; slot < kCombSlots; ++slot) {
                const int r = combs.comb[slot];
                if (r < 0) continue;
                int m_lo, m_hi;
                comb_range(E, r, 0, E.nb, &m_lo, &m_hi);
                for (int m = m_lo + ((mine + 32 * slot) & 255); m < m_hi; m += 256) {
                    int rc, mc;
                    comb_mirror(E.combs, r, m, &rc, &mc);
                    const float2 h =
                        detector_strain(work[slot * kCombBins + comb_place(m)],
                                        work[phase_mirror(pass, slot) * kCombBins + comb_place(mc)], plan.dt, fp, fx);
                    const int bin = r + E.combs * m - E.k0;
                    double sn, cs;
                    detector_sincos(-((E.k0 + bin) * E.df) * tau, &sn, &cs);
                    const float snf = (float)sn, csf = (float)cs;
                    const float hr = h.x * csf - h.y * snf, hi = h.x * snf + h.y * csf;
                    if (slots.spectra && row == 0) slots.spectra[d * (kGroups + 1) * E.nb + bin] = make_float2(hr, hi);
                    const float2 dd = ev32.dw[(size_t)d * E.nb + bin];
                    zr += hr * dd.x + hi * dd.y;
                    zi += hr * dd.y - hi * dd.x;
                }
            }
        }
        __syncthreads();
    }
    const double sr = warp_sum((double)zr), si = warp_sum((double)zi);
    if (lane == 0) {
        part[w][0] = sr;
        part[w][1] = si;
    }
    __syncthreads();
    if (t != 0) return;
    double re = 0.0, im = 0.0;
    for (int i = 0; i < kCombBlock / 32; ++i) {
        re += part[i][0];
        im += part[i][1];
    }
    double best = 0.5 * atan2(im, re);
    if (best < 0.0) best += kPi;
    phase[row] = best;
    if (plan.slot >= 0) atomicExch(&slots.taken[plan.slot], 0);
}

// ---------------------------------------------------------------------------------------------- the sums of the bins
// The passes for the four series, half as many as the segment has combs: comb 0 and the middle one hold their own
// conjugate frequencies, and combs r and combs - r hold each other's. Slots 0..3: the four series of the first
// comb; slots 4..7: of the second.
SEOB_DEV CombPass marginal_pass(int combs, int pass) {
    const short a = (short)pass, b = (short)(pass == 0 ? combs / 2 : combs - pass);
    return CombPass{{a, a, a, a, b, b, b, b}, {0, 1, 2, 3, 0, 1, 2, 3}};
}

// What a thread sums: kSumsData values for the products with the data (Z_j: 4 series, re and im, the powers
// b^0..b^3), or kSumsPower for the products of the series (G_d: kPower values, the powers b^0..b^6).
constexpr int kDataMoments = 4, kPowerMoments = 7;
constexpr int kSumsData = kGroups * 2 * kDataMoments, kSumsPower = kPower * kPowerMoments;
constexpr int kSums = kSumsData + kSumsPower;          // of a detector and an interval
constexpr int kSumThreads = kCombBlock / (2 * kDetN);  // threads of a detector and a kind of sum

// The first thread of each interval of detector d among the kSumThreads of a detector and a kind: in proportion to
// its bins, and at least one.
SEOB_DEV void interval_threads(const EventConst& E, int d, int* first) {
    first[0] = 0;
    for (int iv = 1; iv < kCalInt; ++iv) {
        const int fair = (int)(((long long)kSumThreads * E.ib[d][iv] + E.nb / 2) / E.nb);
        first[iv] = min(max(fair, first[iv - 1] + 1), kSumThreads - (kCalInt - iv));
    }
    first[kCalInt] = kSumThreads;
}

// The bins of a pass that belong to this thread, added to its sums. data: this thread sums the products with the
// data, else the products of the series. iv, place, share: its interval, and it takes every share-th bin from place.
SEOB_DEV void sum_bins(const CombPass& pass, const EventConst& E, const EventData32& ev32, const float2* work,
                       bool data, int d, int iv, int place, int share, float fp, float fx, float dt, double tau,
                       float* sums, float2* spectra) {
#pragma unroll
    for (int side = 0; side < 2; ++side) {
        const int r = pass.comb[4 * side];
        // a comb that holds its own conjugate frequencies has them in its own slots
        const int mirror_slot = ((E.combs - r) & (E.combs - 1)) == r ? 4 * side : 4 * (1 - side);
        int m_lo, m_hi;
        comb_range(E, r, E.ib[d][iv], E.ib[d][iv + 1], &m_lo, &m_hi);
        for (int m = m_lo + place; m < m_hi; m += share) {
            int rc, mc;
            comb_mirror(E.combs, r, m, &rc, &mc);
            const int at = comb_place(m), at_mirror = comb_place(mc), bin = r + E.combs * m - E.k0;
            float2 h[kGroups];
#pragma unroll
            for (int j = 0; j < kGroups; ++j)
                h[j] = detector_strain(work[(4 * side + j) * kCombBins + at],
                                       work[(mirror_slot + j) * kCombBins + at_mirror], dt, fp, fx);
            const float bq = ev32.bas[((size_t)d * E.nb + bin) * 4 + 1];
            if (data) {
                // the time shift of the detector goes to the data: one phasor for the four series
                double sn, cs;
                detector_sincos(-((E.k0 + bin) * E.df) * tau, &sn, &cs);
                const float snf = (float)sn, csf = (float)cs;
                const float2 dd = ev32.dw[(size_t)d * E.nb + bin];
                if (spectra) {
                    for (int j = 0; j < kGroups; ++j)
                        spectra[(d * (kGroups + 1) + 1 + j) * E.nb + bin] =
                            make_float2(h[j].x * csf - h[j].y * snf, h[j].x * snf + h[j].y * csf);
                }
                const float dx = csf * dd.x + snf * dd.y, dy = csf * dd.y - snf * dd.x;
#pragma unroll
                for (int j = 0; j < kGroups; ++j) {
                    float re = h[j].x * dx + h[j].y * dy, im = h[j].x * dy - h[j].y * dx;  // conj(H_j) d' w'
#pragma unroll
                    for (int p = 0; p < kDataMoments; ++p) {
                        sums[(2 * j) * kDataMoments + p] += re;
                        sums[(2 * j + 1) * kDataMoments + p] += im;
                        re *= bq;
                        im *= bq;
                    }
                }
            } else {
                const float ww = ev32.ww[(size_t)d * E.nb + bin];
                float v[kPower];
                v[0] = (h[0].x * h[0].x + h[0].y * h[0].y + h[1].x * h[1].x + h[1].y * h[1].y + h[2].x * h[2].x
                        + h[2].y * h[2].y + h[3].x * h[3].x + h[3].y * h[3].y)
                       * ww;
#pragma unroll
                for (int dd = 1; dd < kGroups; ++dd) {  // sum_j H_j conj(H_{j + dd})
                    float re = 0.f, im = 0.f;
#pragma unroll
                    for (int j = 0; j + dd < kGroups; ++j) {
                        re += h[j].x * h[j + dd].x + h[j].y * h[j + dd].y;
                        im += h[j].y * h[j + dd].x - h[j].x * h[j + dd].y;
                    }
                    v[2 * dd - 1] = re * ww;
                    v[2 * dd] = im * ww;
                }
#pragma unroll
                for (int s = 0; s < kPower; ++s) {
                    float value = v[s];
#pragma unroll
                    for (int p = 0; p < kPowerMoments; ++p) {
                        sums[s * kPowerMoments + p] += value;
                        value *= bq;
                    }
                }
            }
        }
    }
}

// The sums of the threads become those of each detector and interval, in double precision: moments
// [kDetN][kCalInt][kSums], the sums with the data first. A thread has at most kSumsPower sums; they go through
// chunk (the shared memory of the transforms) kRound at a time. first [kDetN][kCalInt + 1]: interval_threads.
template <int kRound>
SEOB_DEV void gather_sums(const float* sums, const int (*first)[kCalInt + 1], float* chunk, double* moments) {
    const int t = threadIdx.x;
    for (int round = 0; round * kRound < kSumsPower; ++round) {
#pragma unroll
        for (int i = 0; i < kRound; ++i)
            chunk[t * kRound + i] = round * kRound + i < kSumsPower ? sums[round * kRound + i] : 0.f;
        __syncthreads();
        // an item: a kind of sum, a detector, an interval and one of the sixteen sums of the round
        for (int item = t; item < 2 * kDetN * kCalInt * kRound; item += blockDim.x) {
            const int i = item % kRound, iv = (item / kRound) % kCalInt, d = (item / (kRound * kCalInt)) % kDetN,
                      kind = item / (kRound * kCalInt * kDetN), index = round * kRound + i;
            if (index >= (kind ? kSumsPower : kSumsData)) continue;
            const int threads = (kind * kDetN + d) * kSumThreads;  // the first thread of this kind and detector
            double v = 0.0;
            for (int q = first[d][iv]; q < first[d][iv + 1]; ++q) v += (double)chunk[(threads + q) * kRound + i];
            moments[(d * kCalInt + iv) * kSums + (kind ? kSumsData : 0) + index] = v;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------- the marginal
// The spline functions of an interval as cubics of the place b of a bin: function m = sum_p kSplinePower[m][p] b^p.
SEOB_CONST double kSplinePower[4][4] = {
    {1.0, -1.0, 0.0, 0.0}, {0.0, 1.0, 0.0, 0.0}, {0.0, -1.0 / 3.0, 0.5, -1.0 / 6.0}, {0.0, -1.0 / 6.0, 0.0, 1.0 / 6.0}};
// The weight of node k on the spline function m of an interval (bilby's node matrix).
SEOB_DEV double spline_map(const EventConst& E, int interval, int m, int k) {
    return m == 0 ? double(k == interval) : m == 1 ? double(k == interval + 1) : E.C[interval + m - 2][k];
}

constexpr int kSeries = 9;                                 // parts of a series in the phase: 1, cos x, sin x, ..
constexpr int kSeriesPairs = kSeries * (kSeries + 1) / 2;  // of its squares
constexpr int kSystems = 2 * kDetN * 2;                    // a peak, a detector, the amplitude or the phase
// The doubles of the scratch of marginal_from_sums
constexpr int kMarginalScratch =
    kCalInt * kCalN * 4 + kDetN * kGroups * 2 + kDetN * kPower + kDetN * kCalN * kGroups * 2 + kDetN * kCalN * kPower
    + 2 * kDetN * kCalInt * kPowerMoments + 2 * kDetN * kCalN * kCalN + kSystems * kCalN * kCalN + 2 * kSystems + 16 * 4
    + 5 + kDetN * 2 * kSeries * kCalN + 2 * kSystems * kSeries * kCalN + 2 * kSeriesPairs + kSystems * kCalN + 2;

// The precessing GPU accumulator (sums_gpu.cuh, acct_sums) stores the four groups in order, after adding
// both slots of harmonic 2. Its Z and G are conjugated relative to SEOBNR and its nonzero lags include the
// factor of two that power_at_phase applies. Each section starts at a multiple of four floats.
static_assert(kGroups == 4 && kPower == 7 && kCalN == 10, "acct_sums layout for the calibrated SEOBNR event");
constexpr int kAcctZ = 16, kAcctG = 96, kAcctPairs = 168, kAcctStride = 556;

SEOB_DEV double acct_power(const float* g, int s) { return s == 0 ? g[0] : (s & 1 ? 0.5 : -0.5) * g[s]; }

// Load the unweighted and single-node terms. Node pairs are only needed at the two peaks.
SEOB_DEV void acct_harmonics(const float* acct, double* Z0, double* Gam, double* zk, double* Gk) {
    for (int i = threadIdx.x; i < kDetN * (kCalN + 1) * 8; i += blockDim.x) {
        const int d = i / (8 * (kCalN + 1)), k = (i / 8) % (kCalN + 1) - 1, s = i % 8;
        const float* a = acct + d * kAcctStride;
        const float* z = k < 0 ? a : a + kAcctZ + 8 * k;
        const float* g = k < 0 ? a + 8 : a + kAcctG + kPower * k;
        const int j = k < 0 ? d : d * kCalN + k;
        (k < 0 ? Z0 : zk)[8 * j + s] = (s & 1) ? -z[s] : z[s];
        if (s < kPower) (k < 0 ? Gam : Gk)[kPower * j + s] = acct_power(g, s);
    }
}

constexpr int kCoefScratch = kCalInt * kCalN * 4;
constexpr int kPowerScratch = 2 * kDetN * kCalInt * kPowerMoments;
constexpr int kRelativeScratch = kMarginalScratch - kCoefScratch - kPowerScratch;
constexpr int kEdgeCalY = kSystems * kSeries * kCalN;
constexpr int kEdgeScratch = kRelativeScratch - kEdgeCalY;
static_assert(kEdgeCalY <= kDetN * ((1 + kCalN) * (2 * kGroups + kPower) + 2 * kCalN * kCalN),
              "caly must fit in Z0, Gam, zk, Gk and Gn before low");

// ln L of a row from the sums of its bins, with the phase and the calibration marginalised. Every thread of the
// block calls it. moments: of gather_sums. L0, Lc [kPhaseGrid] and scr [kMarginalScratch]: scratch. phi0: the phase
// the series were made at. grid, or null: ln L of each phase without and with the calibration term.
// The edge likelihood reads acct_sums and reuses the phase grid and harmonic scratch.
template <bool EdgeOnly = false>
SEOB_DEV void marginal_from_sums(int row, const EventConst& E, const double* moments, double* L0, double* Lc,
                                 double* scr, double attach_time, double phi0, double* out, double* aux, double* grid,
                                 const float* acct = nullptr) {
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    double* coef = scr;                                 // [kCalInt][kCalN][4]: node k on an interval, as a cubic of b
    double* Z0 = coef + (EdgeOnly ? 0 : kCoefScratch);  // [kDetN][kGroups][2]: Z_j
    double* Gam = Z0 + kDetN * kGroups * 2;             // [kDetN][kPower]: G_d
    double* zk = Gam + kDetN * kPower;                  // [kDetN][kCalN][kGroups][2]: Z_j at the nodes
    double* Gk = zk + kDetN * kCalN * kGroups * 2;      // [kDetN][kCalN][kPower]: G_d at the nodes
    double* pw = Gk + kDetN * kCalN * kPower;           // [2][kDetN][kCalInt][kPowerMoments]: the power at a peak
    double* Gn = pw + (EdgeOnly ? 0 : kPowerScratch);   // [2][kDetN][kCalN][kCalN]: the matrix F at each peak
    double* low = Gn + 2 * kDetN * kCalN * kCalN;       // [kSystems][kCalN][kCalN]: Cholesky factors
    double* res = low + kSystems * kCalN * kCalN;       // [kSystems][2]: ln det, finite
    double* red = res + 2 * kSystems;                   // [nw][4]: the values of the warps
    double* glob = red + 16 * 4;                        // [5]: -, best ln L0, its phase, largest Lc, second peak
    double* cal = glob + 5;                             // [kDetN][2][kSeries][kCalN]: the parts of g
    // The barrier after forming cal retires all the fields from Z0 up to (but excluding) low.
    double* after_cal = cal + kDetN * 2 * kSeries * kCalN;
    double* caly = EdgeOnly ? Z0 : after_cal;               // [kSystems][kSeries][kCalN]: L^-1 of them
    double* calx = after_cal + (EdgeOnly ? 0 : kEdgeCalY);  // [kSystems][kSeries][kCalN]: shifts in sigma
    double* calq = calx + kSystems * kSeries * kCalN;       // [2][kSeriesPairs]: the quadratic form of each peak
    double* calr = calq + 2 * kSeriesPairs;                 // [kSystems][kCalN]: the largest shift of any phase
    double* calb = calr + kSystems * kCalN;                 // [2]: the largest of them at each peak
    auto data_moment = [&](int d, int iv, int j, int part, int p) {
        return moments[(d * kCalInt + iv) * kSums + (2 * j + part) * kDataMoments + p];
    };
    auto power_moment = [&](int d, int iv, int s, int p) {
        return moments[(d * kCalInt + iv) * kSums + kSumsData + s * kPowerMoments + p];
    };

    if constexpr (EdgeOnly) {
        acct_harmonics(acct, Z0, Gam, zk, Gk);
    } else {
        for (int item = t; item < kCalInt * kCalN * 4; item += blockDim.x) {
            const int p = item & 3, k = (item >> 2) % kCalN, iv = item / (4 * kCalN);
            double v = 0.0;
            for (int m = 0; m < 4; ++m) v += spline_map(E, iv, m, k) * kSplinePower[m][p];
            coef[item] = v;
        }
        __syncthreads();

        // Z_j and G_d of each detector, and their values at the nodes of the calibration
        constexpr int nz0 = kDetN * kGroups * 2, ngm = kDetN * kPower, nzk = kDetN * kCalN * kGroups * 2,
                      ngk = kDetN * kCalN * kPower;
        for (int item = t; item < nz0 + ngm + nzk + ngk; item += blockDim.x) {
            double v = 0.0;
            if (item < nz0) {
                const int part = item & 1, j = (item >> 1) % kGroups, d = item / (2 * kGroups);
                for (int iv = 0; iv < kCalInt; ++iv) v += data_moment(d, iv, j, part, 0);
                Z0[item] = v;
            } else if (item < nz0 + ngm) {
                const int u = item - nz0, s = u % kPower, d = u / kPower;
                for (int iv = 0; iv < kCalInt; ++iv) v += power_moment(d, iv, s, 0);
                Gam[u] = v;
            } else if (item < nz0 + ngm + nzk) {
                const int u = item - nz0 - ngm, part = u & 1, j = (u >> 1) % kGroups, k = (u / (2 * kGroups)) % kCalN,
                          d = u / (2 * kGroups * kCalN);
                for (int iv = 0; iv < kCalInt; ++iv)
                    for (int p = 0; p < 4; ++p) v += coef[(iv * kCalN + k) * 4 + p] * data_moment(d, iv, j, part, p);
                zk[u] = v;
            } else {
                const int u = item - nz0 - ngm - nzk, s = u % kPower, k = (u / kPower) % kCalN,
                          d = u / (kPower * kCalN);
                for (int iv = 0; iv < kCalInt; ++iv)
                    for (int p = 0; p < 4; ++p) v += coef[(iv * kCalN + k) * 4 + p] * power_moment(d, iv, s, p);
                Gk[u] = v;
            }
        }
    }
    __syncthreads();

    // ln L0 on the grid of the phase, and the best phase
    {
        double bv = -INFINITY;
        int bn = 0;
        if constexpr (EdgeOnly) {
            // Each thread owns the four phases x + q*pi/2. Combine the
            // detector sums first, then rotate each harmonic by i^(q*j).
            double er[kGroups], ei[kGroups];
            phase_powers(t, er, ei);
            double real[kGroups], imag[3];
#pragma unroll
            for (int j = 0; j < kGroups; ++j) {
                double a = 0., b = 0., ga = 0., gb = 0.;
#pragma unroll
                for (int d = 0; d < kDetN; ++d) {
                    a += Z0[2 * (kGroups * d + j)];
                    b += Z0[2 * (kGroups * d + j) + 1];
                    if (j < 3) {
                        ga += Gam[d * kPower + 2 * j + 1];
                        gb += Gam[d * kPower + 2 * j + 2];
                    }
                }
                a -= ga;
                b -= gb;
                real[j] = er[j] * a + ei[j] * b;
                if (!(j & 1)) imag[j] = er[j] * b - ei[j] * a;
            }
            double power = 0.;
#pragma unroll
            for (int d = 0; d < kDetN; ++d) power += Gam[d * kPower];
            const double even = real[3] - 0.5 * power;
            const double p = even + real[1], q = even - real[1];
            const double r = real[0] + real[2], u = imag[0] - imag[2];
            const double values[4] = {p + r, q + u, p - r, q - u};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int n = t + k * 256;
                L0[n] = values[k];
                if (values[k] > bv) {
                    bv = values[k];
                    bn = n;
                }
            }
        } else
            for (int n = t; n < kPhaseGrid; n += blockDim.x) {
                double er[kGroups], ei[kGroups], v = 0.0;
                phase_powers(n, er, ei);
                for (int d = 0; d < kDetN; ++d) {
                    const double* z = Z0 + d * kGroups * 2;
                    for (int j = 0; j < kGroups; ++j)
                        v += er[j] * z[2 * j] + ei[j] * z[2 * j + 1];  // Re exp(-i j x) Z_j
                    v -= 0.5 * power_at_phase(Gam + d * kPower, er, ei);
                }
                L0[n] = v;
                if (v > bv) {
                    bv = v;
                    bn = n;
                }
            }
        for (int s = 16; s > 0; s >>= 1) {
            const double ov = __shfl_xor_sync(0xffffffffu, bv, s);
            const int on = __shfl_xor_sync(0xffffffffu, bn, s);
            if (ov > bv || (ov == bv && on < bn)) {
                bv = ov;
                bn = on;
            }
        }
        if (lane == 0) {
            red[w * 4] = bv;
            red[w * 4 + 1] = (double)bn;
        }
    }
    __syncthreads();
    if (t == 0) {
        double bv = red[0], bn = red[1];
        for (int i = 1; i < nw; ++i)
            if (red[i * 4] > bv || (red[i * 4] == bv && red[i * 4 + 1] < bn)) {
                bv = red[i * 4];
                bn = red[i * 4 + 1];
            }
        glob[1] = bv;
        glob[2] = bn;
    }
    __syncthreads();
    const double best = glob[1];
    const int nbest = (int)glob[2];
    // The second peak: the best phase in the half of the circle opposite to the best one. The (2,2) mode does not
    // change with a shift of pi, so L has two peaks.
    auto far = [&](int n) {
        const int dn = abs(n - nbest);
        return min(dn, kPhaseGrid - dn) > kPhaseGrid / 4;
    };
    {
        double bv = -INFINITY;
        int bn = (nbest + kPhaseGrid / 2) % kPhaseGrid;
        for (int n = t; n < kPhaseGrid; n += blockDim.x)
            if (far(n) && L0[n] > bv) {
                bv = L0[n];
                bn = n;
            }
        for (int s = 16; s > 0; s >>= 1) {
            const double ov = __shfl_xor_sync(0xffffffffu, bv, s);
            const int on = __shfl_xor_sync(0xffffffffu, bn, s);
            if (ov > bv || (ov == bv && on < bn)) {
                bv = ov;
                bn = on;
            }
        }
        if (lane == 0) {
            red[w * 4] = bv;
            red[w * 4 + 1] = (double)bn;
        }
    }
    __syncthreads();
    if (t == 0) {
        double bv = red[0], bn = red[1];
        for (int i = 1; i < nw; ++i)
            if (red[i * 4] > bv || (red[i * 4] == bv && red[i * 4 + 1] < bn)) {
                bv = red[i * 4];
                bn = red[i * 4 + 1];
            }
        glob[4] = bn;
    }
    __syncthreads();
    const int npeak[2] = {nbest, (int)glob[4]};

    if constexpr (EdgeOnly) {
        // acct_sums already projected onto S_l S_k for l <= k. Only the lower triangle enters Cholesky.
        for (int item = t; item < 2 * kDetN * kCalN * kCalN; item += blockDim.x) {
            const int pd = item / (kCalN * kCalN), k = (item / kCalN) % kCalN, l = item % kCalN;
            if (l > k) continue;
            const int pair = l * kCalN - l * (l + 1) / 2 + k;
            const float* g = acct + (pd % kDetN) * kAcctStride + kAcctPairs + kPower * pair;
            double er[kGroups], ei[kGroups], G[kPower];
            phase_powers(npeak[pd / kDetN], er, ei);
            for (int s = 0; s < kPower; ++s) G[s] = acct_power(g, s);
            Gn[item] = power_at_phase(G, er, ei);
        }
    } else {
        // The matrix F of the calibration at each peak: the power there with two spline functions. First the power
        // with the powers of b in each interval, then the products of the cubics of two nodes.
        for (int item = t; item < 2 * kDetN * kCalInt * kPowerMoments; item += blockDim.x) {
            const int p = item % kPowerMoments, iv = (item / kPowerMoments) % kCalInt,
                      d = (item / (kPowerMoments * kCalInt)) % kDetN, pk = item / (kPowerMoments * kCalInt * kDetN);
            double er[kGroups], ei[kGroups], G[kPower];
            phase_powers(npeak[pk], er, ei);
            for (int s = 0; s < kPower; ++s) G[s] = power_moment(d, iv, s, p);
            pw[item] = power_at_phase(G, er, ei);
        }
        __syncthreads();
        for (int item = t; item < 2 * kDetN * kCalN * kCalN; item += blockDim.x) {
            const int pd = item / (kCalN * kCalN), k = (item / kCalN) % kCalN, l = item % kCalN;  // pd: peak, detector
            double v = 0.0;
            for (int iv = 0; iv < kCalInt; ++iv) {
                const double* ck = coef + (iv * kCalN + k) * 4;
                const double* cl = coef + (iv * kCalN + l) * 4;
                const double* P = pw + (pd * kCalInt + iv) * kPowerMoments;
                for (int p = 0; p < 4; ++p)
                    for (int q = 0; q < 4; ++q) v += ck[p] * cl[q] * P[p + q];
            }
            Gn[item] = v;
        }
    }
    __syncthreads();

    // The Cholesky factor of F + Sigma^-1 for each peak, each detector, and the amplitude and the phase of the
    // calibration: one warp each, a lane owns one row.
    for (int sys = w; sys < kSystems; sys += nw) {
        const int pk = sys / (2 * kDetN), d = (sys / 2) % kDetN;
        const bool phase = sys % 2;
        double* lower = low + sys * kCalN * kCalN;
        const double variance = lane < kCalN ? (phase ? E.sigP2[d][lane] : E.sigA2[d][lane]) : 1.0;
        double ld;
        if constexpr (EdgeOnly) {
            // Right-looking Cholesky. Keep one partially updated row in
            // registers. Broadcast each new column through shuffles instead
            // of reloading previous columns from shared memory at every step.
            double a[kCalN];
#pragma unroll
            for (int j = 0; j < kCalN; ++j) {
                const int pos = ((pk * kDetN + d) * kCalN + lane) * kCalN + j;
                a[j] = lane < kCalN && lane >= j ? Gn[pos] : 0.;
                if (lane == j) a[j] += 1. / variance;
            }
            double diag = 1.;
#pragma unroll
            for (int col = 0; col < kCalN; ++col) {
                const double pivot2 = __shfl_sync(0xffffffffu, a[col], col);
                const double inv = rsqrt(pivot2);
                const double value = a[col] * inv;
                if (lane == col) diag = pivot2;
                // Diagonal stores the reciprocal, reused by both triangular solves.
                if (lane >= col && lane < kCalN) lower[lane * kCalN + col] = lane == col ? inv : value;
#pragma unroll
                for (int j = col + 1; j < kCalN; ++j) a[j] -= value * __shfl_sync(0xffffffffu, value, j);
            }
            ld = warp_sum(log(diag * variance));
        } else {
            double mine = 1.0;  // the pivot of the column of this lane
            for (int col = 0; col < kCalN; ++col) {
                double a = 0.0;
                if (lane >= col && lane < kCalN) {
                    a = Gn[((pk * kDetN + d) * kCalN + lane) * kCalN + col] + (lane == col ? 1.0 / variance : 0.0);
                    for (int j = 0; j < col; ++j) a -= lower[lane * kCalN + j] * lower[col * kCalN + j];
                }
                const double pivot = sqrt(__shfl_sync(0xffffffffu, a, col));
                if (lane == col) mine = pivot;
                if (lane >= col && lane < kCalN) lower[lane * kCalN + col] = lane == col ? pivot : a / pivot;
                __syncwarp();
            }
            ld = warp_sum(2.0 * log(mine) + log(variance));
        }
        if (lane == 0) {
            res[sys * 2] = ld;
            res[sys * 2 + 1] = isfinite(ld) ? 1.0 : 0.0;
        }
    }
    __syncthreads();

    // The right-hand sides g of the calibration term are series in the phase,
    //   g = c_0 + sum_{m = 1..4} (c_{2m-1} cos m x + c_{2m} sin m x),
    // and the solves are linear in g. So they are made for the nine parts of each system, not for each phase.
    for (int item = t; item < kDetN * 2 * kSeries * kCalN; item += blockDim.x) {
        const int k = item % kCalN, a = (item / kCalN) % kSeries, blk = (item / (kCalN * kSeries)) % 2,
                  d = item / (kCalN * kSeries * 2);
        const double* z = zk + ((d * kCalN + k) * kGroups) * 2;
        const double* G = Gk + (d * kCalN + k) * kPower;
        double v;
        if (a == 0) {
            v = blk ? 0.0 : -G[0];
        } else {
            const int m = (a + 1) / 2, sine = (a & 1) == 0;
            const double zr = z[2 * (m - 1)], zi = z[2 * (m - 1) + 1];
            if (blk) v = sine ? -zr : zi;
            else v = (sine ? zi : zr) - 2.0 * (m < kGroups ? G[2 * m - 1 + sine] : 0.0);
        }
        cal[item] = v;
    }
    __syncthreads();
    for (int item = t; item < kSystems * kSeries; item += blockDim.x) {
        const int a = item % kSeries, sys = item / kSeries, blk = sys % 2, d = (sys / 2) % kDetN;
        const double* lower = low + sys * kCalN * kCalN;
        const double* s2 = blk ? E.sigP2[d] : E.sigA2[d];
        const double* c = cal + ((d * 2 + blk) * kSeries + a) * kCalN;
        double y[kCalN];
        for (int i = 0; i < kCalN; ++i) {
            double v = c[i];
            for (int j = 0; j < i; ++j) v -= lower[i * kCalN + j] * y[j];
            y[i] = EdgeOnly ? v * lower[i * kCalN + i] : v / lower[i * kCalN + i];
            caly[item * kCalN + i] = y[i];
        }
        for (int i = kCalN - 1; i >= 0; --i) {
            double v = y[i];
            for (int j = i + 1; j < kCalN; ++j) v -= lower[j * kCalN + i] * y[j];
            y[i] = EdgeOnly ? v * lower[i * kCalN + i] : v / lower[i * kCalN + i];
            calx[item * kCalN + i] = EdgeOnly ? y[i] * rsqrt(s2[i]) : y[i] / sqrt(s2[i]);
        }
    }
    __syncthreads();
    // With T = (1, cos x, sin x, cos 2 x, ..), the quadratic term of a phase is sum_{a <= b} Q_ab T_a T_b.
    // A shift is at most |x_0| + sum_m |(x_{2m-1}, x_{2m})| at any phase.
    for (int item = t; item < 2 * kSeriesPairs + kSystems * kCalN; item += blockDim.x) {
        if (item < 2 * kSeriesPairs) {
            const int pk = item / kSeriesPairs;
            int a = 0, rest = item % kSeriesPairs;
            while (rest >= kSeries - a) rest -= kSeries - a++;
            const int other = a + rest;
            double v = 0.0;
            for (int sys = pk * 2 * kDetN; sys < (pk + 1) * 2 * kDetN; ++sys) {
                const double* ya = caly + (sys * kSeries + a) * kCalN;
                const double* yb = caly + (sys * kSeries + other) * kCalN;
                for (int i = 0; i < kCalN; ++i) v += ya[i] * yb[i];
            }
            calq[item] = a == other ? v : 2.0 * v;
        } else {
            const int u = item - 2 * kSeriesPairs;
            const double* x = calx + (u / kCalN) * kSeries * kCalN + u % kCalN;  // part a at x[a kCalN]
            double bound = fabs(x[0]);
            for (int m = 1; m <= 4; ++m) {
                const double c = x[(2 * m - 1) * kCalN], sn = x[2 * m * kCalN];
                bound += sqrt(c * c + sn * sn);
            }
            calr[u] = bound;
        }
    }
    __syncthreads();
    if constexpr (EdgeOnly) {
        // The triangle bound typically rules out most calibration shifts.
        // Use one mask per peak for amplitude and phase shifts at all nodes.
        constexpr int nodes = 2 * kDetN * kCalN;
        static_assert(nodes <= 64, "two ballots cover the calibration nodes");
        if (w < 2) {
            const double* bounds = calr + w * nodes;
            const unsigned lo = __ballot_sync(0xffffffffu, lane < nodes && !(bounds[lane] < 3.));
            const unsigned hi = __ballot_sync(0xffffffffu, 32 + lane < nodes && !(bounds[32 + lane] < 3.));
            if (lane == 0) calb[w] = __longlong_as_double((static_cast<long long>(hi) << 32) | lo);
        }
    } else if (t < 2) {
        double top = 0.0;
        for (int u = t * 2 * kDetN * kCalN; u < (t + 1) * 2 * kDetN * kCalN; ++u)
            top = calr[u] > top || !isfinite(calr[u]) ? calr[u] : top;
        calb[t] = top;
    }
    __syncthreads();

    // The calibration term of each phase near the best one, then the mean of L over the grid. A phase has the
    // matrix F of its peak, and g at the phase itself.
    double mv = -INFINITY, count = 0.0;
    for (int n = t; n < kPhaseGrid; n += blockDim.x) {
        double v = L0[n];
        const int pk = far(n) ? 1 : 0;
        const double* rs = res + pk * 4 * kDetN;
        bool valid = v >= best - kPhasePrune;
#pragma unroll
        for (int i = 0; i < 2 * kDetN; ++i) valid = valid && rs[2 * i + 1] != 0.0;
        if (valid) {
            double er[kGroups], ei[kGroups];
            phase_powers(n, er, ei);
            const double T[kSeries] = {1.0, er[0], ei[0], er[1], ei[1], er[2], ei[2], er[3], ei[3]};
            const double* Q = calq + pk * kSeriesPairs;
            double quad = 0.0;
            for (int a = 0, q = 0; a < kSeries; ++a) {
                double inner = 0.0;
                for (int other = a; other < kSeries; ++other) inner += Q[q++] * T[other];
                quad += T[a] * inner;
            }
            // The shifts of this phase, where one of them can reach 3 sigma at some phase.
            double shift = 0.0;
            if constexpr (EdgeOnly) {
                unsigned long long mask = __double_as_longlong(calb[pk]);
                while (mask) {
                    const int u = __ffsll(mask) - 1;
                    const double* x = calx + (pk * 2 * kDetN + u / kCalN) * kSeries * kCalN + u % kCalN;
                    double value = 0.0;
#pragma unroll
                    for (int a = 0; a < kSeries; ++a) value += T[a] * x[a * kCalN];
                    shift = fmax(shift, fabs(value));
                    if (shift >= 3.) break;
                    mask &= mask - 1;
                }
            } else if (!(calb[pk] < 3.0)) {
                for (int u = 0; u < 2 * kDetN * kCalN; ++u) {
                    const double* x = calx + (pk * 2 * kDetN + u / kCalN) * kSeries * kCalN + u % kCalN;
                    double value = 0.0;
                    for (int a = 0; a < kSeries; ++a) value += T[a] * x[a * kCalN];
                    shift = fmax(shift, fabs(value));
                }
            }
            double logdet = 0.;
#pragma unroll
            for (int i = 0; i < 2 * kDetN; ++i) logdet += rs[2 * i];
            const double vc = v + 0.5 * quad - 0.5 * logdet;
            if (shift < 3.0 && isfinite(vc)) v = vc;
            count += 1.0;
        }
        Lc[n] = v;
        mv = fmax(mv, v);
        if (grid) {
            grid[((size_t)row * 2) * kPhaseGrid + n] = L0[n];
            grid[((size_t)row * 2 + 1) * kPhaseGrid + n] = v;
        }
    }
    for (int s = 16; s > 0; s >>= 1) mv = fmax(mv, __shfl_xor_sync(0xffffffffu, mv, s));
    count = warp_sum(count);
    if (lane == 0) {
        red[w * 4] = mv;
        red[w * 4 + 2] = count;
    }
    __syncthreads();
    if (t == 0) {
        double m = red[0];
        for (int i = 1; i < nw; ++i) m = fmax(m, red[i * 4]);
        glob[3] = m;
    }
    __syncthreads();
    const double top = glob[3];
    // Preserve the 512-thread reduction order when each warp handles two logical warps.
    constexpr int passes = EdgeOnly ? 2 : 1;
    for (int pass = 0; pass < passes; ++pass) {
        double sum = 0.0;
        for (int n = t + pass * blockDim.x; n < kPhaseGrid; n += passes * blockDim.x) {
            const double delta = Lc[n] - top;
            // exp(-746) rounds to zero even with double subnormals enabled.
            if (!EdgeOnly || !(delta < -746.)) sum += exp(delta);
        }
        sum = warp_sum(sum);
        if (lane == 0) red[(w + pass * nw) * 4 + 1] = sum;
    }
    __syncthreads();
    if (t != 0) return;
    double total = 0.0, kept = 0.0;
    for (int i = 0; i < passes * nw; ++i) {
        total += red[i * 4 + 1];
        if (i < nw) kept += red[i * 4 + 2];
    }
    const double lnl = top + log(total / kPhaseGrid);
    out[row] = isfinite(lnl) ? lnl : -INFINITY;
    aux[(size_t)row * kMargAux] = attach_time;
    aux[(size_t)row * kMargAux + 1] = phi0 + 2.0 * kPi * nbest / kPhaseGrid;
    aux[(size_t)row * kMargAux + 2] = best;
    aux[(size_t)row * kMargAux + 3] = kept;
}

// One warp solves each calibration system in up to two passes. After choosing both peaks, each
// phase is read and overwritten by the same thread, and no posterior grid is saved.
__global__ void __launch_bounds__(256, kDetN == 3 ? 2 : 3)
    edge_only_marginal(const PhysRow* src, EventConst E, const float* acct, double* out, double* aux) {
    const int row = blockIdx.x;
    if (!(src[row].m1 > 0.0)) {
        if (threadIdx.x == 0) {
            out[row] = -INFINITY;
            for (int i = 0; i < kMargAux; ++i) aux[(size_t)row * kMargAux + i] = 0.0;
        }
        return;
    }
    static_assert(kCombBlock == 512, "two logical warps per physical warp");
    static_assert(sizeof(double) * (kPhaseGrid + kEdgeScratch) <= 48 * 1024, "edge marginal shared memory");
    __shared__ double values[kPhaseGrid], scratch[kEdgeScratch];
    marginal_from_sums<true>(row, E, nullptr, values, values, scratch, 0.0, 0.0, out, aux, nullptr,
                             acct + (size_t)row * kDetN * kAcctStride);
}

// After the transforms the first 16 KiB hold the reduction buffer, then both phase grids.
// The moments start at 16 KiB, followed by the marginal scratch.
constexpr size_t kMomentOffset = kWorkBytes / 2;
constexpr size_t kMarginalBytes =
    sizeof(double) * (kDetN * kCalInt * kSums + kMarginalScratch) + kMomentOffset - kWorkBytes;
constexpr bool kSeriesInDevice = kLikelihoodBlocks > 1;
static_assert(sizeof(double) * 2 * kPhaseGrid <= kMomentOffset && sizeof(float) * 8 * kCombBlock <= kMomentOffset,
              "the reduction buffer and the grids must fit before the moments");
// The shared memory that a block of a likelihood kernel takes at its launch. places: the samples that it holds
// after the transforms (0 with the series in device memory).
SEOB_HD size_t likelihood_shared(int places) {
    return kWorkBytes + (kSeriesInDevice ? kMarginalBytes : sizeof(float2) * (size_t)places);
}

// The marginal ln L of a row, to out [row]: the four series at the phase base [row], their spectra comb by comb, the
// sums of the bins, and the marginal. One block a row. places: samples that the shared memory after the transforms
// holds (at least kMarginalBytes of it). aux [n][kMargAux]. grid [n][2][kPhaseGrid], or null: ln L of each phase
// without and with the calibration term (phase n of the grid is base [row] + 2 pi n / kPhaseGrid).
__global__ void __launch_bounds__(kCombBlock, kLikelihoodBlocks)
    marginal_kernel(DynBuffers b, MergerBuffers mb, NodeBuffers nb, const PhysRow* phys, EdgeFilter filter,
                    EventConst E, EventData32 ev32, const LnlRow* sky, LongRowSlots slots, int places,
                    const double* base, double* out, double* aux, double* grid) {
    const int row = blockIdx.x, t = threadIdx.x;
    if (mb.rows[row].status) {
        if (t == 0) {
            out[row] = -INFINITY;
            for (int i = 0; i < kMargAux; ++i) aux[(size_t)row * kMargAux + i] = 0.0;
        }
        return;
    }
    extern __shared__ __align__(16) unsigned char memory[];
    float2* work = reinterpret_cast<float2*>(memory);
    float2* store = reinterpret_cast<float2*>(memory + kWorkBytes);
    __shared__ __align__(16) double row_words[kRowWords];
    __shared__ RowPlan plan;
    __shared__ EdgeScratch edge;
    __shared__ double resp[kDetN][3];
    __shared__ int first_thread[kDetN][kCalInt + 1];
    {
        const double* from = reinterpret_cast<const double*>(&mb.rows[row]);
        for (int i = t; i < kRowWords; i += blockDim.x) row_words[i] = from[i];
    }
    __syncthreads();
    const MergerRow& g = *reinterpret_cast<const MergerRow*>(row_words);
    const LnlRow x = sky[row];
    if (t == 0) plan = plan_row(b, mb, nb, phys, filter, g, row, places, 0, kGroups, base[row], slots);
    if (t < kDetN) {
        interval_threads(E, t, first_thread[t]);
        response(E, t, x.ra, x.dec, x.psi, E.gmst0 + E.gmst_rate * (x.t_geo - E.t_gmst), &resp[t][0], &resp[t][1],
                 &resp[t][2]);
    }
    __syncthreads();
    const float2* series = make_series(nb, g, filter, plan, slots, row, 15u, work, store, edge);

    // One group for each detector and sum kind. Any remaining threads still take part in the transforms.
    const int group = t / kSumThreads, mine = t % kSumThreads, d = group % kDetN;
    const bool data = group < kDetN;
    int iv = 0;
    while (iv + 1 < kCalInt && mine >= first_thread[d][iv + 1]) ++iv;
    const int place = mine - first_thread[d][iv], share = first_thread[d][iv + 1] - first_thread[d][iv];
    const float fp = (float)resp[d][0], fx = (float)resp[d][1];
    const double tau = (x.t_geo - E.t_start) - plan.attach_time + resp[d][2];
    float sums[kSumsPower];
#pragma unroll
    for (int i = 0; i < kSumsPower; ++i) sums[i] = 0.f;
    for (int pass = 0; 2 * pass < E.combs; ++pass) {
        const CombPass combs = marginal_pass(E.combs, pass);
        comb_transforms(combs, plan.series.layout, series, plan.series.capacity, work);
        if (group < 2 * kDetN)
            sum_bins(combs, E, ev32, work, data, d, iv, place, share, fp, fx, plan.dt, tau, sums,
                     row == 0 ? slots.spectra : nullptr);
        __syncthreads();
    }
    double* moments = reinterpret_cast<double*>(memory + kMomentOffset);
    gather_sums<8>(sums, first_thread, reinterpret_cast<float*>(work), moments);
    double* L0 = reinterpret_cast<double*>(work);
    double* scratch = moments + kDetN * kCalInt * kSums;
    marginal_from_sums(row, E, moments, L0, L0 + kPhaseGrid, scratch, plan.attach_time, base[row], out, aux, grid);
    __syncthreads();
    if (t == 0 && plan.slot >= 0) atomicExch(&slots.taken[plan.slot], 0);
}

}  // namespace gwsl::seobnr
