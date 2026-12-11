// SEOBNRv5PHM as XLA custom calls on the GPU: the density of a batch of points of the unit cube, the density of the
// rows of a latent stage (samplers.cu), the likelihood of a batch of physical points, and the phase and the time of
// the peak of the points of a posterior.
//
// Built apart from the other handlers (CMakeLists.txt): without -use_fast_math, as the waveform was validated.
#include "gpu/common.cuh"
#include "likelihood/seobnr_gpu.cuh"

namespace gwsl {

// The tables of the event from the arguments of a call, with their header read on the host
static ffi::Error seobnr_device_tables(cudaStream_t stream, const Words& doubles, const Floats& floats, int n_bins,
                                       int first_bin, SeobnrTables* t) {
    using namespace seobnr;
    const size_t in_bins = (size_t)(3 * kDetN + 4) * (n_bins > 0 ? n_bins : 0);
    if (n_bins < 1 || first_bin < 0 || first_bin + n_bins > kSegment / 2 + 1
        || doubles.element_count() != 2 * (SEOBNR_HEADER + in_bins) || floats.element_count() < in_bins)
        return ffi::Error::InvalidArgument("the tables of SEOBNRv5PHM have the wrong size");
    double header[SEOBNR_HEADER];
    const double* device_doubles = reinterpret_cast<const double*>(doubles.typed_data());
    cudaMemcpyAsync(header, device_doubles, sizeof(header), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    *t = seobnr_tables(header, device_doubles, floats.typed_data(), n_bins, first_bin);
    size_t powers = 0;  // of the poles of the filter: a pair of floats each
    for (int s = 0; s < 4; s++) {
        if (t->filter.reach[s] < 1 || t->filter.reach[s] > kSegment)
            return ffi::Error::InvalidArgument("the tables of SEOBNRv5PHM are not those of an event");
        powers += t->filter.reach[s];
    }
    if (floats.element_count() != in_bins + 2 * powers)
        return ffi::Error::InvalidArgument("the tables of SEOBNRv5PHM have the wrong size");
    const int* first = t->event.ib;  // the first bin of each interval of the spline, then the number of bins
    bool ordered = first[0] == 0 && first[kCalInt] == n_bins;
    for (int i = 0; i < kCalInt; i++) ordered = ordered && first[i] <= first[i + 1];
    if (!ordered || !(t->dt > 0.0) || !(t->event.df > 0.0))
        return ffi::Error::InvalidArgument("the tables of SEOBNRv5PHM are not those of an event");
    // exp(2 pi i k / 1024), which the phasors of the detectors start from
    static bool phasors_made = false;
    if (!phasors_made) {
        static double2 phasors[1024];
        for (int i = 0; i < 1024; i++) {
            const double angle = (i < 512 ? i : i - 1024) * (2.0 * kPi / 1024.0);
            phasors[i] = make_double2(std::cos(angle), std::sin(angle));
        }
        if (cudaMemcpyToSymbol(detector_phasors, phasors, sizeof(phasors)) != cudaSuccess)
            return ffi::Error::Internal("could not copy the phasors of the detectors");
        phasors_made = true;
    }
    return ffi::Error::Success();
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
        b.ode = static_cast<double*>(place(sizeof(double) * n * kOdeCap * kOdeNode));
        b.ode_count = static_cast<int*>(zeroed(sizeof(int) * n));
        b.ode_info = static_cast<double*>(zeroed(sizeof(double) * 8 * n));
        b.spin_moments = static_cast<double*>(place(sizeof(double) * n * 2 * kSpinMomentStride));
        MergerBuffers& m = r.merger;
        m.rows = static_cast<MergerRow*>(zeroed(sizeof(MergerRow) * n));
        m.ext = static_cast<ExtRow*>(zeroed(sizeof(ExtRow) * n));
        m.hg = static_cast<double*>(zeroed(sizeof(double) * n * kSpinKnots * 2));
        m.hpc = posterior ? static_cast<double2*>(zeroed(sizeof(double2) * n * kSampCap)) : nullptr;
        m.amp = posterior ? static_cast<double*>(zeroed(sizeof(double) * n * kSampCap)) : nullptr;
        NodeBuffers& nodes = r.nodes;
        nodes.t = static_cast<double*>(place(sizeof(double) * n * kNodeCap));
        nodes.y = posterior ? static_cast<double*>(zeroed(sizeof(double) * n * kNodeFun * kNodeCap)) : nullptr;
        nodes.M = posterior ? static_cast<double*>(zeroed(sizeof(double) * n * kNodeFun * kNodeCap)) : nullptr;
        nodes.c = posterior ? static_cast<double*>(zeroed(sizeof(double) * n * kNodeCap)) : nullptr;
        nodes.count = static_cast<int*>(zeroed(sizeof(int) * n));
        nodes.ys = static_cast<double*>(place(sizeof(double) * n * kNodeSym * kNodeCap));
        nodes.ya = static_cast<double*>(place(sizeof(double) * n * kNodeAsym * kNodeCap));
        nodes.p = static_cast<double*>(place(sizeof(double) * n * 2 * kNodeCap));
        r.source = static_cast<PhysRow*>(zeroed(sizeof(PhysRow) * n));
        r.sky = static_cast<LnlRow*>(zeroed(sizeof(LnlRow) * n));
        r.log_prior = static_cast<double*>(zeroed(sizeof(double) * n));
        // shortcut: the blocks of the likelihood that run at once are fewer than this (one an SM), upgrade with the
        // count of the device if a card ever runs more
        r.long_rows.count = rows < 256 ? rows : 256;
        r.long_rows.series = static_cast<float2*>(place(sizeof(float2) * r.long_rows.count * kGroups * kSegment));
        r.long_rows.nodes = static_cast<SeriesNode*>(place(sizeof(SeriesNode) * r.long_rows.count * kNodeCap));
        r.long_rows.taken = static_cast<int*>(zeroed(sizeof(int) * r.long_rows.count));
        r.marginal = static_cast<double*>(zeroed(sizeof(double) * n * kMargAux));
        r.phase = static_cast<double*>(zeroed(sizeof(double) * n));
        r.log_likelihood = static_cast<double*>(zeroed(sizeof(double) * n));
        r.tally = static_cast<unsigned long long*>(zeroed(sizeof(unsigned long long) * 2));
        if (pass == 0) {
            block = static_cast<char*>(take(used));
            if (!block) return false;
        }
    }
    *out = r;
    return true;
}

}  // namespace gwsl

// The bytes of the memory of a chunk of rows, with the buffers of the posterior (gwsl.kernels.seobnr.chunk_rows)
extern "C" size_t gwsl_seobnr_bytes(int rows, int n_bins) {
    gwsl::SeobnrTables t = {};
    t.event.nb = n_bins;
    size_t bytes = 0;
    gwsl::SeobnrRows r;
    auto measure = [&](size_t b) -> void* {
        bytes = b;
        return nullptr;
    };
    gwsl::seobnr_rows(nullptr, t, rows, true, measure, &r);
    return bytes;
}

namespace gwsl {

// The shared memory of the kernels that take it at the launch (before any capture of a graph). The merger kernel has
// 16 rows a block on an A100; a device with less shared memory a block (99 kB on SM 8.6 and 8.9) has fewer. A block
// of the likelihood takes all that the device gives a block: the more it has, the longer the series that stay in it.
static bool seobnr_shared_memory(SeobnrRows* r) {
    using namespace seobnr;
    int device = 0, limit = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    r->merger_rows = kMergerRows;
    while (r->merger_rows > 1 && r->merger_rows * kMergerRowSmem > (size_t)limit) r->merger_rows /= 2;
    const size_t fixed = kStaticShared + kWorkBytes;
    if ((size_t)limit < fixed + kMarginalBytes) return false;
    const size_t places = ((size_t)limit - fixed) / sizeof(float2);
    r->series_places = (int)(places < (size_t)kGroups * kSegment ? places : (size_t)kGroups * kSegment);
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
static BatchDensity seobnr_density_of(cudaStream_t stream, const Chart& c, const SeobnrTables& t, int d, int max_rows,
                                      int rows, Take take, SeobnrRows* rows_out = nullptr) {
    SeobnrRows r;
    if (!seobnr_rows(stream, t, seobnr_chunk_rows(rows, max_rows), false, take, &r) || !seobnr_shared_memory(&r))
        return {};
    if (rows_out) *rows_out = r;
    return [=](cudaStream_t s, const float* rows, const int* count, const int* index, int n, float* out) {
        seobnr_batch_density(s, c, t, r, rows, count, index, n, d, out);
    };
}

ffi::Error seobnr_stage_density(cudaStream_t stream, const Chart& c, const Words& doubles, const Floats& floats,
                                int n_bins, int first_bin, int rows, int d, int max_rows, const Take& take,
                                BatchDensity* density, unsigned long long** tally) {
    SeobnrTables t;
    ffi::Error error = seobnr_device_tables(stream, doubles, floats, n_bins, first_bin, &t);
    if (error.failure()) return error;
    SeobnrRows r = {};
    *density = seobnr_density_of(stream, c, t, d, max_rows, rows, take, &r);
    *tally = r.tally;
    return ffi::Error::Success();
}

void report_seobnr_rows(cudaStream_t stream, const unsigned long long* device_tally) {
    unsigned long long tally[2] = {0, 0};
    cudaMemcpyAsync(tally, device_tally, sizeof(tally), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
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

// The chart of a call on the host
static ffi::Error seobnr_chart(cudaStream_t stream, const Floats& chart, const Floats& points, Chart* c) {
    if (chart.element_count() != CHART_SIZE) return ffi::Error::InvalidArgument("the chart has the wrong size");
    float host[CHART_SIZE];
    cudaMemcpyAsync(host, chart.typed_data(), sizeof(host), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    *c = chart_from(host);
    if (points.dimensions().size() != 2 || (int)points.dimensions()[1] != c->n_dimensions || !c->precessing)
        return ffi::Error::InvalidArgument("the points do not fit the chart");
    return ffi::Error::Success();
}

static ffi::Error seobnr_density_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Floats points, Floats chart,
                                      GWSL_SEOBNR_ARGUMENTS, ffi::ResultBuffer<ffi::F32> log_density) {
    SeobnrTables t;
    ffi::Error error = seobnr_device_tables(stream, doubles, floats, n_bins, first_bin, &t);
    if (error.failure()) return error;
    Chart c;
    error = seobnr_chart(stream, chart, points, &c);
    if (error.failure()) return error;
    const int n = (int)points.dimensions()[0], d = (int)points.dimensions()[1];
    if (n == 0) return ffi::Error::Success();
    auto take = [&](size_t bytes) -> void* {
        auto memory = scratch.Allocate(bytes, 16);
        return memory.has_value() ? *memory : nullptr;
    };
    int* places = static_cast<int*>(take(sizeof(int) * (n + 1)));
    SeobnrRows r = {};
    BatchDensity density = seobnr_density_of(stream, c, t, d, n, rows, take, &r);
    if (!places || !density) return ffi::Error::Internal("could not allocate the memory of the density");
    seobnr_all_rows<<<(n + 127) / 128, 128, 0, stream>>>(n, places, places + 1);
    density(stream, points.typed_data(), places, places + 1, n, log_density->typed_data());
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    report_seobnr_rows(stream, r.tally);
    return ffi::Error::Success();
}

// The marginal likelihood of a batch of physical points (n, N_SEOBNR_PARAMETERS), in double precision
static ffi::Error seobnr_likelihood_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Doubles params,
                                         GWSL_SEOBNR_ARGUMENTS, ffi::ResultBuffer<ffi::F64> log_likelihood) {
    SeobnrTables t;
    ffi::Error error = seobnr_device_tables(stream, doubles, floats, n_bins, first_bin, &t);
    if (error.failure()) return error;
    if (params.dimensions().size() != 2 || params.dimensions()[1] != N_SEOBNR_PARAMETERS)
        return ffi::Error::InvalidArgument("the parameters must be of shape (n, 14)");
    const int n = (int)params.dimensions()[0];
    if (n == 0) return ffi::Error::Success();
    auto take = [&](size_t bytes) -> void* {
        auto memory = scratch.Allocate(bytes, 16);
        return memory.has_value() ? *memory : nullptr;
    };
    SeobnrRows r;
    if (!seobnr_rows(stream, t, seobnr_chunk_rows(rows, n), false, take, &r) || !seobnr_shared_memory(&r))
        return ffi::Error::Internal("could not allocate the memory of the likelihood");
    seobnr_physical_likelihood(stream, t, r, params.typed_data(), n, log_likelihood->typed_data());
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}

// The reference phase of each point, drawn from its likelihood on the grid of the phase, and the time of its peak
// less the time of its attachment (the time coordinate of the chart): phase and shift (n,). A point outside the prior
// or without a waveform has zeros.
static ffi::Error seobnr_posterior_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Floats points,
                                        Words seed_words, Floats chart, GWSL_SEOBNR_ARGUMENTS,
                                        ffi::ResultBuffer<ffi::F32> phase, ffi::ResultBuffer<ffi::F32> shift) {
    SeobnrTables t;
    ffi::Error error = seobnr_device_tables(stream, doubles, floats, n_bins, first_bin, &t);
    if (error.failure()) return error;
    Chart c;
    error = seobnr_chart(stream, chart, points, &c);
    if (error.failure()) return error;
    const int n = (int)points.dimensions()[0], d = (int)points.dimensions()[1];
    if (n == 0) return ffi::Error::Success();
    uint32_t words[2];
    cudaMemcpyAsync(words, seed_words.typed_data(), sizeof(words), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    const uint64_t seed = ((uint64_t)words[0] << 32) | words[1];
    auto take = [&](size_t bytes) -> void* {
        auto memory = scratch.Allocate(bytes, 16);
        return memory.has_value() ? *memory : nullptr;
    };
    const int batch = seobnr_chunk_rows(rows, n);
    int* places = static_cast<int*>(take(sizeof(int) * (batch + 1)));
    double* grid = static_cast<double*>(take(sizeof(double) * (size_t)batch * 2 * seobnr::kPhaseGrid));
    float* densities = static_cast<float*>(take(sizeof(float) * batch));
    SeobnrRows r;
    if (!places || !grid || !densities || !seobnr_rows(stream, t, batch, true, take, &r) || !seobnr_shared_memory(&r))
        return ffi::Error::Internal("could not allocate the memory of the posterior");
    for (int first = 0; first < n; first += batch) {
        const int m = n - first < batch ? n - first : batch;
        seobnr_all_rows<<<(m + 127) / 128, 128, 0, stream>>>(m, places, places + 1);
        seobnr_posterior(stream, c, t, r, points.typed_data() + (size_t)first * d, places, places + 1, m, d, seed,
                         first, grid, densities, phase->typed_data() + first, shift->typed_data() + first);
    }
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}

}  // namespace gwsl

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_seobnr_density_cuda, gwsl::seobnr_density_cuda,
                              GWSL_BIND_SEOBNR(GWSL_BIND_CUDA
                                                   .Arg<gwsl::Floats>()   // points
                                                   .Arg<gwsl::Floats>())  // chart
                                  .Ret<gwsl::Floats>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_seobnr_likelihood_cuda, gwsl::seobnr_likelihood_cuda,
                              GWSL_BIND_SEOBNR(GWSL_BIND_CUDA.Arg<gwsl::Doubles>())  // params
                                  .Ret<xla::ffi::Buffer<xla::ffi::F64>>());          // log_likelihood

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_seobnr_posterior_cuda, gwsl::seobnr_posterior_cuda,
                              GWSL_BIND_SEOBNR(GWSL_BIND_CUDA
                                                   .Arg<gwsl::Floats>()   // points
                                                   .Arg<gwsl::Words>()    // seed_words
                                                   .Arg<gwsl::Floats>())  // chart
                                  .Ret<gwsl::Floats>()                    // phase
                                  .Ret<gwsl::Floats>());                  // shift
