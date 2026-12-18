// SEOBNR event tables and temporary storage for the CUDA sampler.
#pragma once

#include <cstdio>
#include <functional>
#include "likelihood/seobnr_gpu.cuh"

namespace gwsl {

// Validate and unpack the shared dense or binned tables on a CUDA stream.
static const char* seobnr_unpack(cudaStream_t stream, const double* device_doubles, size_t nd,
                                 const float* device_floats, size_t nf, int n_bins, int first_bin, SeobnrTables* t) {
    using namespace seobnr;
    // (of a detector and a bin: the data (2), the weight and the four spline functions)
    const size_t in_bins = (size_t)7 * kDetN * (n_bins > 0 ? n_bins : 0);
    if (n_bins < 1 || first_bin < 0 || nd != SEOBNR_HEADER + in_bins || nf < in_bins)
        return "the tables of SEOBNRv5PHM have the wrong size";
    double header[SEOBNR_HEADER];
    cudaMemcpyAsync(header, device_doubles, sizeof(header), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    if (!(header[5] > 0.0) || !(header[6] > 0.0) || !(header[5] * header[6] * kCombsLeast * kCombBins <= 1.0))
        return "the tables of SEOBNRv5PHM are not those of an event";
    *t = seobnr_tables(header, device_doubles, device_floats, n_bins, first_bin);
    // the segment: a power of two of samples, 2048 at least, that holds the band
    const int samples = t->event.samples;
    if (samples < kCombsLeast * kCombBins || (samples & (samples - 1)) || std::fabs(samples * t->dt * t->event.df - 1.0) > 1e-9
        || first_bin + n_bins > samples / 2 + 1)
        return "the segment of SEOBNRv5PHM is a power of two of samples that holds the band";
    size_t powers = 0;  // of the poles of the filter: a pair of floats each
    for (int s = 0; s < 4; s++) {
        if (t->filter.reach[s] < 1 || t->filter.reach[s] > samples)
            return "the tables of SEOBNRv5PHM are not those of an event";
        powers += t->filter.reach[s];
    }
    const size_t full = in_bins + (in_bins & 1) + 2 * powers;
    if (nf != full) return "the tables of SEOBNRv5PHM have the wrong size";
    for (int d = 0; d < kDetN; d++) {
        const int* first = t->event.ib[d];  // the first bin of each interval of the spline, then the number of bins
        bool ordered = first[0] == 0 && first[kCalInt] == n_bins;
        for (int i = 0; i < kCalInt; i++) ordered = ordered && first[i] <= first[i + 1];
        if (!ordered) return "the tables of SEOBNRv5PHM are not those of an event";
    }
    // exp(2 pi i k / 1024), which the phasors of the detectors start from
    static bool phasors_made = false;
    if (!phasors_made) {
        static double2 phasors[1024];
        for (int i = 0; i < 1024; i++) {
            const double angle = (i < 512 ? i : i - 1024) * (2.0 * kPi / 1024.0);
            phasors[i] = make_double2(std::cos(angle), std::sin(angle));
        }
        if (cudaMemcpyToSymbol(detector_phasors, phasors, sizeof(phasors)) != cudaSuccess)
            return "could not copy the phasors of the detectors";
        phasors_made = true;
    }
    return nullptr;
}

// The memory of a chunk of rows in one block from take, and the constants that every row reads; false if take has no
// block of that size. Only the small buffers start at zero (the counts, the states, the locks, the tallies and the
// tables of the spins, whose ends a short row leaves unwritten: 22 kB a row). Every kernel writes what a later one
// reads of the large ones, as it must for the calls after the first of a sampler stage, which find them as the call
// before left them.
// The polarisations, their amplitude and the 19 functions of a node are those of the posterior (seobnr_posterior),
// which runs once and has them from zero: the density makes none of them.
template <class Take>
static bool seobnr_rows(cudaStream_t stream, const SeobnrTables& t, int rows, bool posterior, Take take,
                        SeobnrRows* out) {
    using namespace seobnr;
    const size_t n = rows;
    SeobnrRows r = {};
    r.active = t.rb.active;
    r.samples = t.event.samples;
    if (t.edges.table) {
        if (posterior) return false;
        // Sampling only requires the physical coordinates and likelihood scratch.
        r.max_rows = rows;
        r.source = static_cast<PhysRow*>(take(sizeof(PhysRow) * n));
        r.sky = static_cast<LnlRow*>(take(sizeof(LnlRow) * n));
        r.merger.ext = static_cast<ExtRow*>(take(sizeof(ExtRow) * n));
        r.log_prior = static_cast<double*>(take(sizeof(double) * n));
        r.marginal = static_cast<double*>(take(sizeof(double) * n * kMargAux));
        r.phase = static_cast<double*>(take(sizeof(double) * n));
        r.log_likelihood = static_cast<double*>(take(sizeof(double) * n));
        r.tally = static_cast<unsigned long long*>(take(3 * sizeof(unsigned long long)));
        if (!r.source || !r.sky || !r.merger.ext || !r.log_prior || !r.marginal || !r.phase || !r.log_likelihood
            || !r.tally)
            return false;
        cudaMemsetAsync(r.tally, 0, 3 * sizeof(unsigned long long), stream);
        *out = r;
        return true;
    }
    r.max_rows = rows;
    char* block = nullptr;
    size_t used = 0;
    // The first pass sizes the block, the second places the buffers in it
    for (int pass = 0; pass < 2; pass++) {
        used = 0;
        auto place = [&](size_t bytes) -> void* {
            void* p = block ? block + used : nullptr;
            used += (bytes + 15) & ~(size_t)15;
            return p;
        };
        // (a buffer that starts at zero)
        auto zeroed = [&](size_t bytes) -> void* {
            void* p = place(bytes);
            if (p) cudaMemsetAsync(p, 0, bytes, stream);
            return p;
        };
        DynBuffers& b = r.dynamics;
        b.amplitudes = static_cast<double*>(place(sizeof(double) * n * kPaAmplitudes));
        b.amplitudes_flux = static_cast<FluxReal*>(place(sizeof(FluxReal) * n * kPaAmplitudes));
        b.spins.grid = static_cast<SpinGrid*>(zeroed(sizeof(SpinGrid) * n));
        b.spins.y = static_cast<SpinReal*>(zeroed(sizeof(SpinReal) * n * kSpinKnots * kSpinWords));
        b.rows = static_cast<DynRow*>(zeroed(sizeof(DynRow) * n));
        b.cond = static_cast<CondRow*>(zeroed(sizeof(CondRow) * n));
        b.flux = static_cast<FluxTable*>(place(sizeof(FluxTable) * n));
        b.scratch = static_cast<FluxEntry*>(place(sizeof(FluxEntry) * n * kFluxCap));
        place((128 - used % 128) % 128);  // (a point of an orbit is a line of the cache)
        b.ode = static_cast<OrbitPoint*>(place(sizeof(OrbitPoint) * n * kOrbitPoints));
        b.ode_count = static_cast<int*>(zeroed(sizeof(int) * n));
        b.ode_info = static_cast<double*>(zeroed(sizeof(double) * 8 * n));
        MergerBuffers& m = r.merger;
        const size_t samples = t.event.samples;
        m.samples = t.event.samples;
        m.rows = static_cast<MergerRow*>(zeroed(sizeof(MergerRow) * n));
        m.ext = static_cast<ExtRow*>(zeroed(sizeof(ExtRow) * n));
        m.hg = static_cast<double*>(zeroed(sizeof(double) * n * kSpinKnots * 2));
        m.fine = static_cast<double*>(zeroed(sizeof(double) * n * kFineWords));
        m.hpc = posterior ? static_cast<double2*>(zeroed(sizeof(double2) * n * samples)) : nullptr;
        m.amp = posterior ? static_cast<double*>(zeroed(sizeof(double) * n * samples)) : nullptr;
        // The nodes of a row: eight an orbit, and a waveform that the segment holds has at most 0.8 orbits a second
        // for each Hz of the frequency it starts at (1.6 f t cycles of the wave to its merger). Half as many again.
        NodeBuffers& nodes = r.nodes;
        const size_t cap = std::max(kNodeCapLeast, ((int)std::ceil(9.6 * t.f_min / t.event.df) + 127) / 128 * 128);
        nodes.cap = (int)cap;
        nodes.t = static_cast<double*>(place(sizeof(double) * n * cap));
        nodes.y = posterior ? static_cast<double*>(zeroed(sizeof(double) * n * kNodeFun * cap)) : nullptr;
        nodes.M = posterior ? static_cast<double*>(zeroed(sizeof(double) * n * kNodeFun * cap)) : nullptr;
        nodes.c = posterior ? static_cast<double*>(zeroed(sizeof(double) * n * cap)) : nullptr;
        nodes.count = static_cast<int*>(zeroed(sizeof(int) * n));
        nodes.ys = static_cast<double*>(place(sizeof(double) * n * kNodeSym * cap));
        nodes.ya = static_cast<double*>(place(sizeof(double) * n * kNodeAsym * cap));
        nodes.p = static_cast<double*>(place(sizeof(double) * n * 2 * cap));
        r.source = static_cast<PhysRow*>(zeroed(sizeof(PhysRow) * n));
        r.sky = static_cast<LnlRow*>(zeroed(sizeof(LnlRow) * n));
        r.log_prior = static_cast<double*>(zeroed(sizeof(double) * n));
        // The blocks of the likelihood that run at once are one an SM (a block takes the shared memory of an SM),
        // and one that finds no free slot waits for one: as many slots as the device has SMs, and 256 while they
        // are small.
        int device = 0, processors = 256;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device);
        const int most = samples <= 16384 ? 256 : std::max(processors, 1) * std::max(kLikelihoodBlocks, 1);
        r.long_rows.count = rows < most ? rows : most;
        r.long_rows.series = static_cast<float2*>(place(sizeof(float2) * r.long_rows.count * kGroups * samples));
        r.long_rows.nodes = static_cast<SeriesNode*>(place(sizeof(SeriesNode) * r.long_rows.count * cap));
        r.long_rows.taken = static_cast<int*>(zeroed(sizeof(int) * r.long_rows.count));
        r.marginal = static_cast<double*>(zeroed(sizeof(double) * n * kMargAux));
        r.phase = static_cast<double*>(zeroed(sizeof(double) * n));
        r.log_likelihood = static_cast<double*>(zeroed(sizeof(double) * n));
        r.tally = static_cast<unsigned long long*>(zeroed(sizeof(unsigned long long) * 3));
        if (pass == 0) {
            block = static_cast<char*>(take(used));
            if (!block) return false;
        }
    }
    *out = r;
    return true;
}

// The shared memory of the kernels that take it at the launch (before any capture of a graph). The merger kernel has
// 16 rows a block on an A100; a device with less shared memory a block (99 kB on SM 8.6 and 8.9) has fewer. A block
// of the likelihood takes all that the device gives a block: the more it has, the longer the series that stay in it.
static bool seobnr_shared_memory(SeobnrRows* r) {
    using namespace seobnr;
    if (r->active) return true;  // The edge likelihood uses static shared memory only.
    int device = 0, limit = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    r->merger_rows = kMergerRows;
    while (r->merger_rows > 1 && r->merger_rows * kMergerRowSmem > (size_t)limit) r->merger_rows /= 2;
    const size_t fixed = kStaticShared + kWorkBytes;
    if ((size_t)limit < fixed + kMarginalBytes) return false;
    // (no more places than the four series of a whole segment, but the marginal has its memory there too)
    const size_t places = ((size_t)limit - fixed) / sizeof(float2);
    const size_t whole = std::max((size_t)kGroups * r->samples, (kMarginalBytes + sizeof(float2) - 1) / sizeof(float2));
    r->series_places = (int)(places < whole ? places : whole);
    if (kLikelihoodBlocks > 1) r->series_places = 0;
    const int likelihood = (int)likelihood_shared(r->series_places);
    const cudaFuncAttribute shared = cudaFuncAttributeMaxDynamicSharedMemorySize;
    return cudaFuncSetAttribute(orbit_kernel, shared, (int)(kOrbitRows * sizeof(PanelShared))) == cudaSuccess
           && cudaFuncSetAttribute(merger_kernel, shared, (int)(r->merger_rows * kMergerRowSmem)) == cudaSuccess
           && cudaFuncSetAttribute(best_phase_kernel, shared, likelihood) == cudaSuccess
           && cudaFuncSetAttribute(marginal_kernel, shared, likelihood) == cudaSuccess;
}

// The rows of a chunk: the batch in equal chunks of at most rows rows (rows < 1: the whole batch)
static int seobnr_chunk_rows(int rows, int max_rows) {
    if (rows < 1 || rows >= max_rows) return max_rows;
    const int chunks = (max_rows + rows - 1) / rows;
    return (max_rows + chunks - 1) / chunks;
}

// The density of a batch of rows (seobnr_gpu.cuh), with the memory of a chunk of them
template <class Take>
static std::function<void(cudaStream_t, const float*, const int*, const int*, int, float*)> seobnr_density_of(
    cudaStream_t stream, const Chart& c, const SeobnrTables& t, int d, int max_rows, int rows, Take take,
    SeobnrRows* rows_out = nullptr) {
    SeobnrRows r;
    if (!seobnr_rows(stream, t, seobnr_chunk_rows(rows, max_rows), false, take, &r) || !seobnr_shared_memory(&r))
        return {};
    if (rows_out) *rows_out = r;
    return [=](cudaStream_t s, const float* rows, const int* count, const int* index, int n, float* out) {
        seobnr_batch_density(s, c, t, r, rows, count, index, n, d, out);
    };
}

void report_seobnr_rows(cudaStream_t stream, const unsigned long long* device_tally) {
    unsigned long long tally[3] = {};
    cudaMemcpyAsync(tally, device_tally, sizeof(tally), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    if (tally[2])
        fprintf(stderr, "SEOBNR edge likelihood: %llu of %llu rows at the proposal floor\n", tally[2], tally[0]);
    if (tally[1])
        fprintf(stderr, "SEOBNRv5PHM stage: %llu of %llu rows inside the prior had no waveform (ln L = -inf)\n",
                tally[1], tally[0]);
}

// The places 0 .. n-1 and their number, on the device
__global__ void seobnr_all_rows(int n, int* count, int* index) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j == 0) *count = n;
    if (j < n) index[j] = j;
}

}  // namespace gwsl
