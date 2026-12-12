// The density of SEOBNRv5PHM for a batch of rows of the unit cube on the GPU, in steps, each a launch over the rows of
// the batch. GPU only: the waveform kernels (waveforms/seobnr/) are written for warps and blocks.
//
//   seobnr_front        a thread a row: the precessing chart and its prior (density/chart.h), then the source, its
//                       orientation and its place in the sky as the waveform takes them
//   the dynamics        the set-up, the PN evolution of the spins, the post-adiabatic inspiral and the orbital
//                       evolution to the merger (waveforms/seobnr/dynamics.cuh, orbit.cuh)
//   the merger          the attachment of the merger and ringdown (waveforms/seobnr/merger.cuh)
//   the nodes           the envelopes of the modes at the nodes of the waveform (waveforms/seobnr/synthesis.cuh)
//   the likelihood      a block a row, which keeps the row in its shared memory: the strain series from the nodes,
//                       LAL's conditioning, the spectra, and the marginal over the phase and the calibration
//                       (likelihood/seobnr_marginal_gpu.cuh)
//   seobnr_finish       a thread a row: the density of each row, to its place in the output
//
// For a binned proposal, project_edge_ratios supplies the harmonic ratios to acct_sums. This path skips
// the dynamics, merger, waveform nodes and transforms.
//
// The full likelihood runs twice (see seobnr_marginal_gpu.cuh): the best phase from the harmonic 2 at the phase 0, then
// the four harmonics at the best phase, with the fits of the antisymmetric modes made again at that phase in
// between. The time coordinate of the chart is the arrival time of the attachment of the waveform (the peak of
// its (2,2) mode), which the data pin down, so the chart has no linear-free shift. seobnr_posterior gives the
// phase of a point and the time of the peak of its strain afterwards.
//
// A batch goes through these steps in chunks of rows, and the device holds the memory of one chunk only: a row
// does not depend on the others, so the chunk can be as small as the memory of the device needs it.
//
// The launches need no synchronisation with the host, so that a CUDA graph can capture them (latent_gpu.cuh).
#pragma once

#include <cuda_runtime.h>

#include "core/random.h"
#include "density/density.h"
#include "waveforms/seobnr/orbit.cuh"
#include "likelihood/seobnr_marginal_gpu.cuh"
#include "likelihood/seobnr_edge_ratios.cuh"

namespace gwsl {

// The doubles that the tables start with (see seobnr_tables): the scalars of the event (8), the geometry,
// the node matrix of the calibration spline, its variances, the first bin of each interval, and the constants of
// the high-pass filter. An even number, so that the pairs of doubles after them are aligned.
constexpr int SEOBNR_HEADER = 8 + 13 * seobnr::kDetN + seobnr::kCalN * seobnr::kCalN + 2 * seobnr::kDetN * seobnr::kCalN
                              + seobnr::kCalN + seobnr::kEdgeConstants;
static_assert(SEOBNR_HEADER % 2 == 0, "the data after the header are pairs of doubles");

// The tables of an event (see gwsl.kernels.seobnr for their layout)
struct SeobnrTables {
    seobnr::RelativeWorkspace rb;
    seobnr::EdgeRatios edges;
    seobnr::EventConst event;
    seobnr::EventData data;      // on the device
    seobnr::EventData32 data32;  // on the device
    seobnr::EdgeFilter filter;   // LAL's high-pass filter
    const double* geometry;      // (kDetN, 13): the response tensor and the vertex [m] of each detector, for the chart
    double gmst;                 // the sidereal time of the trigger
    double t_trigger;            // the trigger time from the start of the segment [s]
    double f_ref, f_min, dt;     // the reference frequency, the start of the waveform [Hz] and its sample spacing [s]
    bool symmetric_only;         // the model without its antisymmetric modes
};

// The tables from the arguments of the call: header points to the first SEOBNR_HEADER doubles on the host, and the
// arrays stay on the device. doubles: the header, then d' (kDetN, n_bins, 2), w' (kDetN, n_bins) and the four spline
// functions of each bin (n_bins, 4). floats: d' w' r / s (kDetN, n_bins, 2), w' r^2 / s^2 (kDetN, n_bins), the spline
// functions (n_bins, 4) and the powers of the poles
// of the filter, with s = seobnr::kStrainScale and r the response of the filter.
inline SeobnrTables seobnr_tables(const double* header, const double* doubles, const float* floats, int n_bins,
                                  int first_bin) {
    using namespace seobnr;
    SeobnrTables t = {};
    EventConst& E = t.event;
    const double* h = header;
    t.gmst = h[0];
    E.gmst0 = h[0];
    E.gmst_rate = h[1];
    t.t_trigger = h[2];
    E.t_gmst = h[2];  // the times of the kernels are from the start of the segment
    E.t_start = 0.0;
    t.f_ref = h[3];
    t.f_min = h[4];
    t.dt = h[5];
    E.df = h[6];
    t.symmetric_only = h[7] != 0.0;
    h += 8;
    for (int d = 0; d < kDetN; d++) {
        for (int i = 0; i < 9; i++) E.Dt[d][i] = h[13 * d + i];
        for (int i = 0; i < 3; i++) E.vtx[d][i] = h[13 * d + 9 + i];
    }
    h += 13 * kDetN;
    E.c_light = 299792458.0;
    for (int i = 0; i < kCalN; i++)
        for (int j = 0; j < kCalN; j++) E.C[i][j] = *h++;
    for (int d = 0; d < kDetN; d++)
        for (int i = 0; i < kCalN; i++) E.sigA2[d][i] = *h++;
    for (int d = 0; d < kDetN; d++)
        for (int i = 0; i < kCalN; i++) E.sigP2[d][i] = *h++;
    for (int i = 0; i < kCalN; i++) E.ib[i] = (int)*h++;
    t.filter.constants = doubles + (h - header);  // the header is on the device too
    for (int s = 0, first = 0; s < 4; s++) {
        t.filter.reach[s] = (int)h[1 + s];
        t.filter.first[s] = first;
        first += t.filter.reach[s];
        t.filter.longest = s == 0 || t.filter.reach[s] > t.filter.longest ? t.filter.reach[s] : t.filter.longest;
    }
    E.k0 = first_bin;
    E.nb = n_bins;
    t.geometry = doubles + 8;
    const double* arrays = doubles + SEOBNR_HEADER;
    t.data.d = reinterpret_cast<const double2*>(arrays);
    t.data.w = arrays + (size_t)kDetN * n_bins * 2;
    t.data.bas = t.data.w + (size_t)kDetN * n_bins;
    t.data32.dw = reinterpret_cast<const float2*>(floats);
    t.data32.ww = floats + (size_t)kDetN * n_bins * 2;
    t.data32.bas = t.data32.ww + (size_t)kDetN * n_bins;
    // the powers are pairs of floats, which the device reads at multiples of 8 bytes: a pad after an odd count
    t.filter.powers = reinterpret_cast<const float2*>(t.data32.bas + (size_t)4 * n_bins);
    return t;
}

// The chart reads the geometry and the sidereal time from the tables of a precessing likelihood.
inline PrecessingTables seobnr_chart_tables(const SeobnrTables& t) {
    PrecessingTables p = {};
    p.n_detectors = seobnr::kDetN;
    p.geometry = t.geometry;
    p.gmst = t.gmst;
    p.f_ref = t.f_ref;
    return p;
}

// The memory of the rows of a chunk on the device
struct SeobnrRows {
    int* active;
    seobnr::DynBuffers dynamics;
    seobnr::MergerBuffers merger;
    seobnr::NodeBuffers nodes;
    seobnr::PhysRow* source;         // (max_rows,): m1 = -1 for a row without a source
    seobnr::LnlRow* sky;             // (max_rows,): t_geo is the time of the attachment of the waveform
    double* log_prior;               // (max_rows,): with the log volume
    seobnr::LongRowSlots long_rows;  // for the rows that do not fit in the shared memory of a block
    int series_places;               // samples that the shared memory of a block of the likelihood holds
    double* marginal;                // (max_rows, kMargAux): see kMargAux
    double* phase;                   // (max_rows,): the reference phase of the four series of a row
    double* log_likelihood;          // (max_rows,)
    unsigned long long* tally;       // in prior, missing waveform, proposal floor
    int max_rows;                    // the rows of a chunk
    int merger_rows;  // the rows of a block of the merger kernel: what the shared memory of the device holds
};

// A thread a row of a chunk (the n rows of the batch from row first): the chart, the prior, and the row of the
// waveform at the reference phase 0. A row past the count or outside the prior has no source, so every later step
// leaves at once; one outside the prior has no density.
__global__ void seobnr_front(Chart c, PrecessingTables chart_tables, SeobnrTables t, SeobnrRows r, const float* rows,
                             const int* count, const int* index, int first, int n, int d, float* out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, row = first + j;
    if (j == 0 && r.active) *r.active = min(n, max(0, *count - first));
    if (j >= n) return;
    seobnr::PhysRow source = {};
    source.m1 = source.m2 = -1.0;
    seobnr::ExtRow orientation = {1.0, 0.0, 0.0, 0.0};
    seobnr::LnlRow sky = {};
    if (row < *count) {
        float u[MAX_DIMENSIONS];
        bool inside = true;
        for (int i = 0; i < d; i++) {
            u[i] = rows[(size_t)row * d + i];
            inside &= u[i] > 0.0f && u[i] < 1.0f;
        }
        if (inside) {
            const PrecessingChartPoint x = precessing_chart_point(c, chart_tables, u);
            inside = x.inside && precessing_time_inside(c, x, 0.0);
            if (inside) {
                PrecessingPoint p;
                precessing_point_from(x, t.f_ref, x.d_L, x.ra, x.dec, x.psi, x.t_c, &p);
                source.m1 = p.m_1;
                source.m2 = p.m_2;
                for (int i = 0; i < 3; i++) {
                    source.chi1[i] = p.chi_1[i];
                    source.chi2[i] = p.chi_2[i];
                }
                source.f_min = t.f_min;
                source.f_ref = t.f_ref;
                source.dt = t.dt;
                source.symmetric_only = t.symmetric_only;
                orientation.distance = p.d_L;
                orientation.inclination = p.iota;
                sky = seobnr::LnlRow{p.ra, p.dec, p.psi, t.t_trigger + p.t_c};
                r.log_prior[j] = x.log_prior + (double)c.log_volume;
            }
        }
        if (!inside) out[index[row]] = -INFINITY;
    }
    r.source[j] = source;
    r.merger.ext[j] = orientation;
    r.sky[j] = sky;
}

// A thread a row of a chunk: the density of a row inside the prior, and the tally of the rows without a waveform
__global__ void seobnr_finish(SeobnrRows r, const int* count, const int* index, int first, int n, float* out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, row = first + j;
    if (j >= n || row >= *count || !(r.source[j].m1 > 0.0)) return;
    const double log_likelihood = r.log_likelihood[j], value = log_likelihood + r.log_prior[j];
    const bool finite = isfinite(log_likelihood) && isfinite(value);
    out[index[row]] = finite ? (float)value : -INFINITY;
    atomicAdd(&r.tally[0], 1ull);
    if (!finite) atomicAdd(&r.tally[1], 1ull);
}

// The dynamics and the merger of the rows of a batch, from their sources: the launches of the waveform up to the
// attachment of the merger and ringdown
inline void seobnr_dynamics(cudaStream_t s, const SeobnrRows& r, int n) {
    using namespace seobnr;
    const DynBuffers& b = r.dynamics;
    setup_kernel<<<(n + 127) / 128, 128, 0, s>>>(r.source, n, b);
    // the spins on their grid, then the orbit: four rows a warp
    spin_history_kernel<<<dim3((n + 31) / 32, 2), 32, 0, s>>>(n, b);
    orbit_kernel<<<(n + kOrbitRows - 1) / kOrbitRows, 32, kOrbitRows * sizeof(PanelShared), s>>>(n, b);
    merger_kernel<<<(n + r.merger_rows - 1) / r.merger_rows, 32 * r.merger_rows, r.merger_rows * kMergerRowSmem, s>>>(
        n, b, r.merger, r.source);
}

// The marginal likelihood of the rows of a batch, from their sources, to r.log_likelihood. grid (n, 2, kPhaseGrid),
// or null: ln L of each phase of the grid, without and with the calibration term, for the posterior.
inline void seobnr_marginal_likelihood(cudaStream_t s, const SeobnrTables& t, const SeobnrRows& r, int n,
                                       double* grid) {
    using namespace seobnr;
    const DynBuffers& b = r.dynamics;
    const MergerBuffers& m = r.merger;
    if (t.edges.table) {
        const auto& edge = t.edges;
        const auto& rb = t.rb;
        const int width = edge.pitch;
        edge_features<false><<<n, 128, 0, s>>>(r.source, m.ext, r.active, edge, r.phase);
        edge_product(s, n, r.active, kEdgeTerms, width * 20, edge.x, edge.table + 32, edge.coeff);
        project_edge_ratios<false><<<n, 256, 0, s>>>(r.source, m.ext, r.sky, t.event, r.active, edge, r.phase, nullptr);
        edge_features<true><<<n, 128, 0, s>>>(r.source, m.ext, r.active, edge, r.phase);
        edge_product(s, n, r.active, kEdgeTerms, width * 16, edge.x, edge.table + 32 + kEdgeTerms * 20 * width,
                     edge.delta);
        project_edge_ratios<true><<<n, 256, 0, s>>>(r.source, m.ext, r.sky, t.event, r.active, edge, r.phase,
                                                    reinterpret_cast<float2*>(rb.ratios));
        acct_kernel<<<dim3((n + 31) / 32, 18), ACCT_THREADS, ACCT_SHARED, s>>>(rb.tables, rb.constants, rb.ratios,
                                                                               r.active, rb.moments);
        acct_sums<<<dim3(n, 2), ACCT_SUMS_THREADS, sizeof(float) * 9 * N_MOMENTS, s>>>(rb.tables, rb.constants,
                                                                                       rb.moments, r.active, rb.sums);
        edge_only_marginal<<<n, 256, 0, s>>>(r.source, t.event, rb.sums, r.log_likelihood, r.marginal);
        return;
    }
    seobnr_dynamics(s, r, n);
    node_plan_kernel<<<(n + 3) / 4, 128, 0, s>>>(n, b, m, r.nodes);
    node_eval_kernel<<<dim3(1, n), 128, 0, s>>>(n, b, m, r.nodes, true);
    // the best phase from the harmonic 2 alone, at the phase 0
    const size_t shared = likelihood_shared(r.series_places);
    best_phase_kernel<<<n, kCombBlock, shared, s>>>(b, m, r.nodes, r.source, t.filter, t.event, t.data32, r.sky,
                                                    r.long_rows, r.series_places, r.phase);
    // the fits of the antisymmetric modes again at that phase, then the four harmonics and the marginal
    merger_kernel<<<(n + r.merger_rows - 1) / r.merger_rows, 32 * r.merger_rows, r.merger_rows * kMergerRowSmem, s>>>(
        n, b, m, r.source, r.phase);
    marginal_kernel<<<n, kCombBlock, shared, s>>>(b, m, r.nodes, r.source, t.filter, t.event, t.data32, r.sky,
                                                  r.long_rows, r.series_places, r.phase, r.log_likelihood, r.marginal,
                                                  grid);
}

// A failed local expansion must not remove a prior-valid point from the
// sampling distribution. Keep the score finite on that tail. This applies
// only to the edge proposal, never to a full SEOBNR evaluation.
__global__ void proposal_floor(SeobnrRows r, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n || !(r.source[j].m1 > 0.0)) return;
    constexpr double floor = -10000.;
    if (isfinite(r.log_likelihood[j]) && r.log_likelihood[j] >= floor) return;
    r.log_likelihood[j] = floor;
    atomicAdd(&r.tally[2], 1ull);
}

// The density of a batch of rows (out[index[j]] for row j < *count), a chunk of r.max_rows rows at a time
inline void seobnr_batch_density(cudaStream_t s, const Chart& c, const SeobnrTables& t, const SeobnrRows& r,
                                 const float* rows, const int* count, const int* index, int max_rows, int d,
                                 float* out) {
    for (int first = 0; first < max_rows; first += r.max_rows) {
        const int n = min(r.max_rows, max_rows - first);
        const unsigned blocks = (n + 127) / 128;
        seobnr_front<<<blocks, 128, 0, s>>>(c, seobnr_chart_tables(t), t, r, rows, count, index, first, n, d, out);
        seobnr_marginal_likelihood(s, t, r, n, nullptr);
        if (t.edges.table) proposal_floor<<<blocks, 128, 0, s>>>(r, n);
        seobnr_finish<<<blocks, 128, 0, s>>>(r, count, index, first, n, out);
    }
}

// ------------------------------------------------------------------------------------------ physical points
// The likelihood of a batch of physical points rather than rows of the cube (EOB.log_likelihood):
// a point is m_1, m_2 [solar masses], chi_1 (3) and chi_2 (3) in LAL's frame at the reference phase 0, d_L [Mpc],
// iota, ra, dec, psi, and the arrival time of the attachment of the waveform at the centre of the Earth, less the
// trigger time [s].
constexpr int N_SEOBNR_PARAMETERS = 14;

// A thread a point: its source, orientation and sky. A point that is not finite, or not that of a binary, has no
// source.
__global__ void seobnr_front_physical(SeobnrRows r, const double* params, int n, double f_min, double f_ref, double dt,
                                      bool symmetric_only, double t_trigger) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    if (j == 0 && r.active) *r.active = n;
    const double* x = params + (size_t)N_SEOBNR_PARAMETERS * j;
    seobnr::PhysRow source = {};
    source.m1 = x[0];
    source.m2 = x[1];
    for (int i = 0; i < 3; i++) {
        source.chi1[i] = x[2 + i];
        source.chi2[i] = x[5 + i];
    }
    source.f_min = f_min;
    source.f_ref = f_ref;
    source.dt = dt;
    source.symmetric_only = symmetric_only;
    bool valid = x[0] > 0.0 && x[1] > 0.0 && x[8] > 0.0;
    for (int i = 0; i < N_SEOBNR_PARAMETERS; i++) valid = valid && isfinite(x[i]);
    for (int i = 2; i <= 5; i += 3) valid = valid && x[i] * x[i] + x[i + 1] * x[i + 1] + x[i + 2] * x[i + 2] <= 1.0;
    if (!valid) source.m1 = source.m2 = -1.0;
    r.source[j] = source;
    r.merger.ext[j] = seobnr::ExtRow{valid ? x[8] : 1.0, x[9], 0.0, 0.0};
    r.sky[j] = seobnr::LnlRow{x[10], x[11], x[12], t_trigger + x[13]};
}

// A thread a point: its marginal likelihood (minus infinity without a waveform)
__global__ void seobnr_finish_physical(SeobnrRows r, int n, double* out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const double value = r.log_likelihood[j];
    out[j] = r.source[j].m1 > 0.0 && isfinite(value) ? value : -INFINITY;
}

inline void seobnr_physical_likelihood(cudaStream_t s, const SeobnrTables& t, const SeobnrRows& r, const double* params,
                                       int n_points, double* out, float* capture = nullptr) {
    SeobnrRows batch = r;
    for (int first = 0; first < n_points; first += r.max_rows) {
        batch.long_rows.spectra = first == 0 ? reinterpret_cast<float2*>(capture) : nullptr;
        const int n = min(r.max_rows, n_points - first);
        const unsigned blocks = (n + 127) / 128;
        seobnr_front_physical<<<blocks, 128, 0, s>>>(r, params + (size_t)N_SEOBNR_PARAMETERS * first, n, t.f_min,
                                                     t.f_ref, t.dt, t.symmetric_only, t.t_trigger);
        seobnr_marginal_likelihood(s, t, batch, n, nullptr);
        if (t.edges.table) proposal_floor<<<blocks, 128, 0, s>>>(batch, n);
        seobnr_finish_physical<<<blocks, 128, 0, s>>>(r, n, out + first);
    }
}

// ------------------------------------------------------------------------------------------------ the posterior
// The sampler has neither the reference phase nor the time of the peak of the strain of a point: its likelihood is
// the marginal over the phase, and its time is that of the attachment of the waveform. The kernels below make both
// for the rows of a batch: a phase drawn from the likelihood on the grid, then the waveform at that phase for the
// time of its peak.

// A thread a row: a phase from the likelihood of the row on the grid of the phase (the second part of its grid:
// with the calibration term), uniform in its cell of the grid, to r.phase
__global__ void seobnr_draw_phase(SeobnrRows r, int n, uint64_t seed, int first, const double* grid) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const double* log_l = grid + ((size_t)j * 2 + 1) * seobnr::kPhaseGrid;
    double top = -INFINITY, total = 0.0;
    for (int k = 0; k < seobnr::kPhaseGrid; k++) top = fmax(top, log_l[k]);
    for (int k = 0; k < seobnr::kPhaseGrid; k++) total += exp(log_l[k] - top);
    const double target = u01(seed, 4001, 0, first + j, 0) * total;
    double sum = 0.0;
    int k = 0;
    for (; k < seobnr::kPhaseGrid - 1; k++) {
        sum += exp(log_l[k] - top);
        if (sum >= target) break;
    }
    // place k of the grid is the reference phase of the series of the row plus 2 pi k / kPhaseGrid
    const double phase = r.phase[j] + 2.0 * PI_D * (k + u01(seed, 4001, 0, first + j, 1) - 0.5) / seobnr::kPhaseGrid;
    r.phase[j] = phase - 2.0 * PI_D * floor(phase / (2.0 * PI_D));
}

// A thread a row: the source of the row at its phase. LAL's frame of the spins turns with the reference phase about
// the orbital angular momentum, so the spins of the phase 0 are turned by minus the phase.
__global__ void seobnr_turn_to_phase(SeobnrRows r, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    seobnr::PhysRow& p = r.source[j];
    const double c = cos(r.phase[j]), s = sin(r.phase[j]);
    const double x1 = p.chi1[0], y1 = p.chi1[1], x2 = p.chi2[0], y2 = p.chi2[1];
    p.chi1[0] = c * x1 + s * y1;
    p.chi1[1] = -s * x1 + c * y1;
    p.chi2[0] = c * x2 + s * y2;
    p.chi2[1] = -s * x2 + c * y2;
    r.merger.ext[j].phi_ref = r.phase[j];
}

// A thread a row: the phase of the row, and the time from the attachment of its waveform (the time coordinate of the
// chart) to the peak of its strain at that phase [s] (peak_kernel), to phase and shift.
__global__ void seobnr_peak_shift(SeobnrRows r, int n, float* phase, float* shift) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const seobnr::MergerRow& g = r.merger.rows[j];
    if (g.status) {
        phase[j] = shift[j] = 0.0f;
        return;
    }
    const double total_mass = r.source[j].m1 + r.source[j].m2;
    phase[j] = (float)r.phase[j];
    shift[j] = (float)((g.t_peak - g.t_attach) * total_mass * seobnr::kMtsunSI);
}

// The phase and the time shift of the first n rows of a batch (n at most r.max_rows), from their rows of the cube;
// count and index: n and the places 0..n-1 on the device; grid: scratch of (n, 2, kPhaseGrid) doubles; out: scratch
// of n floats. first: the place of the first row among the points of the run, which keys its random numbers.
inline void seobnr_posterior(cudaStream_t s, const Chart& c, const SeobnrTables& t, const SeobnrRows& r,
                             const float* rows, const int* count, const int* index, int n, int d, uint64_t seed,
                             int first, double* grid, float* out, float* phase, float* shift) {
    using namespace seobnr;
    const SeobnrRows& batch = r;
    const unsigned blocks = (n + 127) / 128;
    seobnr_front<<<blocks, 128, 0, s>>>(c, seobnr_chart_tables(t), t, batch, rows, count, index, 0, n, d, out);
    seobnr_marginal_likelihood(s, t, batch, n, grid);
    seobnr_draw_phase<<<blocks, 128, 0, s>>>(batch, n, seed, first, grid);
    seobnr_turn_to_phase<<<blocks, 128, 0, s>>>(batch, n);
    seobnr_dynamics(s, batch, n);
    node_plan_kernel<<<(n + 3) / 4, 128, 0, s>>>(n, batch.dynamics, batch.merger, batch.nodes);
    node_eval_kernel<<<dim3(1, n), 128, 0, s>>>(n, batch.dynamics, batch.merger, batch.nodes, false);
    node_spline_kernel<<<(n + 3) / 4, 128, 0, s>>>(n, batch.merger, batch.nodes);
    wave_kernel<<<dim3(16, n), 256, 0, s>>>(n, batch.dynamics, batch.merger, batch.nodes);
    peak_kernel<<<(n + 3) / 4, 128, 0, s>>>(n, batch.merger);
    seobnr_peak_shift<<<blocks, 128, 0, s>>>(batch, n, phase, shift);
}

}  // namespace gwsl
