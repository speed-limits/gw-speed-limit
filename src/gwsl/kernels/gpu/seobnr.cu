// C ABI for synchronous SEOBNR CUDA calls. The sampler's initial live set is supplied by the
// caller. All proposals, density evaluations and stopping decisions run on the device.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "gpu/cuda_stage.h"
#include "gpu/seobnr_common.cuh"
#include "likelihood/seobnr_capture_edges.cuh"

namespace gwsl::cuda_stage {

struct Input {
    const double* doubles;
    const float* floats;
    int nd, nf, n_bins, first_bin, rows;
    const float* relative;
    int length, count;
    const float* edge_table;
    int edge_size;
};

void check_cuda(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

struct Call {
    cudaStream_t s = cudaStreamPerThread;
    SeobnrTables table;
    int rows;
    std::vector<void*> blocks;

    ~Call() {
        for (auto p : blocks) cudaFreeAsync(p, s);
        cudaStreamSynchronize(s);
    }
    template <typename T>
    T* reserve(size_t n, const T* src = nullptr) {
        void* p;
        check_cuda(cudaMallocAsync(&p, std::max<size_t>(1, n) * sizeof(T), s));
        blocks.push_back(p);
        if (src && n) check_cuda(cudaMemcpyAsync(p, src, n * sizeof(T), cudaMemcpyHostToDevice, s));
        return static_cast<T*>(p);
    }
    template <typename T>
    void copy(T* dst, const T* src, size_t n) {
        check_cuda(cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyDeviceToHost, s));
    }
    void setup_relative(const Input& in) {
        const int B = in.count, E = B + 1;
        if (!in.relative || !in.edge_table || B < 4 || B > 428 || E % 16 == 0 || in.length != 349 * B + 5330 + 24 * E)
            throw std::invalid_argument("invalid SEOBNR relative bin table");
        // Host layout of seobnr_moments.py. Only the sparse coefficients and edge factors
        // are uploaded. No point-by-point complex matches or full-grid spectra are retained.
        auto& rb = table.rb;
        auto& t = rb.tables;
        t.n_detectors = 2;
        t.n_nodes = 10;
        t.n_edges = E;
        t.n_bins = B;
        const auto widths = in.relative, a0 = widths + B, a1 = a0 + 20 * B, b0 = a1 + 20 * B, b1 = b0 + 100 * B,
                   b2 = b1 + 100 * B, phi = b2 + 100 * B, ranges = phi + 8 * B, k1 = ranges + 20, kk = k1 + 360,
                   factors = kk + 4950;
        t.range = reserve<float>(20, ranges);
        std::vector<float> constants;
        std::vector<int> order, k1_n, kq_n;
        std::vector<int2> k1_list, kq_list;
        int longest = 0;
        const double err = acct_constants(t, widths, a0, a1, b0, b1, b2, phi, ranges, constants, order, &longest);
        if (!(err < 1e-6)) throw std::invalid_argument("unsupported calibration basis");
        acct_lists(t, k1, kk, k1_list, k1_n, kq_list, kq_n);
        rb.constants = {reinterpret_cast<float4*>(reserve<float>(constants.size(), constants.data())),
                        reserve<int>(order.size(), order.data()),
                        longest,
                        reserve<int2>(k1_list.size(), k1_list.data()),
                        reserve<int>(k1_n.size(), k1_n.data()),
                        reserve<int2>(kq_list.size(), kq_list.data()),
                        reserve<int>(kq_n.size(), kq_n.data())};
        auto& bins = table.edges;
        bins.count = E;
        bins.inverse = reinterpret_cast<float2*>(reserve<float>(24 * E, factors));
        bins.summary = bins.inverse + 10 * E;
        rb.active = reserve<int>(1);
        rb.ratios = reserve<float>((size_t)rows * 20 * E);
        rb.moments = reserve<float>((size_t)rows * 18 * N_MOMENTS);
        rb.sums = reserve<float>((size_t)rows * 2 * sums_stride(t));
        check_cuda(cudaStreamSynchronize(s));  // release the temporary host vectors
    }
    void setup(const Input& in) {
        rows = in.rows;
        if (in.nd <= 0 || in.nf <= 0 || rows < 1) throw std::invalid_argument("bad table or row size");
        const auto d = reserve<double>(in.nd, in.doubles);
        const auto f = reserve<float>(in.nf, in.floats);
        if (const char* error = seobnr_unpack(s, d, in.nd, f, in.nf, in.n_bins, in.first_bin, &table))
            throw std::invalid_argument(error);
        if (in.length || in.edge_size || in.count) {
            using namespace seobnr;
            setup_relative(in);
            auto& u = table.edges;
            u.pitch = ((u.count + 15) / 16) * 16;
            if (in.edge_size != 32 + kEdgeTerms * 36 * u.pitch)
                throw std::invalid_argument("unexpected spectral edge coefficient count");
            u.table = reserve<float>(in.edge_size, in.edge_table);
            u.x = reserve<float>(rows * kEdgeTerms);
            u.coeff = reserve<float>((size_t)rows * 20 * u.pitch);
            u.delta = reserve<float>((size_t)rows * 16 * u.pitch);
        }
    }
    SeobnrRows workspace(int n, bool post = false) {
        SeobnrRows r;
        auto take = [&](size_t size) -> void* { return reserve<char>(size); };
        const int chunk = seobnr_chunk_rows(post ? std::min(rows, 1024) : rows, n);
        if (!seobnr_rows(s, table, chunk, post, take, &r) || !seobnr_shared_memory(&r))
            throw std::runtime_error("SEOBNR workspace or shared-memory limit");
        return r;
    }
    void finish() {
        check_cuda(cudaGetLastError());
        check_cuda(cudaStreamSynchronize(s));
    }
};

template <class Function>
const char* run(const Input* input, Function f) {
    static thread_local std::string error;
    try {
        Call c;
        c.setup(*input);
        f(c);
        c.finish();
        return nullptr;
    } catch (const std::exception& e) {
        error = e.what();
        return error.c_str();
    }
}

static Chart chart(const float* values) {
    Chart c = chart_from(values);
    if (!c.precessing || c.n_dimensions != 14) throw std::invalid_argument("expected a precessing chart");
    return c;
}

extern "C" const char* gwsl_cuda_eob_attachment(const Input* in, int n, const double* points, double* out) {
    return run(in, [&](Call& c) {
        using namespace seobnr;
        if (n < 1 || n > in->rows || c.table.edges.table) throw std::invalid_argument("invalid attachment capture");
        const size_t len = (size_t)n * kAttachmentFields;
        auto output = c.reserve<double>(len);
        check_cuda(cudaMemsetAsync(output, 0, len * sizeof(double), c.s));
        auto x = c.reserve<double>((size_t)n * 14, points);
        auto r = c.workspace(n);
        const auto& t = c.table;
        seobnr_front_physical<<<(n + 127) / 128, 128, 0, c.s>>>(r, x, n, t.f_min, t.f_ref, t.dt, t.symmetric_only,
                                                                t.t_trigger);
        seobnr_dynamics(c.s, r, n);
        capture_attachment<<<(n + 127) / 128, 128, 0, c.s>>>(n, r.dynamics, r.merger, output);
        c.copy(out, output, len);
    });
}

extern "C" const char* gwsl_cuda_eob_likelihood(const Input* in, int n, const double* p, double* out, float* capture) {
    return run(in, [&](Call& c) {
        if (capture && c.table.edges.table) throw std::invalid_argument("capture requires full likelihood");
        const size_t size = 2 * seobnr::kDetN * (1 + seobnr::kGroups) * in->n_bins;
        auto h = capture ? c.reserve<float>(size) : nullptr;
        if (h) check_cuda(cudaMemsetAsync(h, 0, size * sizeof(float), c.s));
        auto values = c.reserve<double>(n);
        auto rows = c.workspace(n);
        seobnr_physical_likelihood(c.s, c.table, rows, c.reserve<double>((size_t)n * 14, p), n, values, h);
        c.copy(out, values, n);
        if (h) c.copy(capture, h, size);
    });
}

// During the final full rescore we already have the complete calibrated phase
// likelihood. Draw from it now, before recycling the grid for the next chunk.
// The draw is keyed by the row in the rescore, independent of the chunk size.
extern "C" const char* gwsl_cuda_eob_score_and_draw(const Input* in, int n, const double* points, uint64_t seed,
                                                    double* scores, double* phases) {
    return run(in, [&](Call& c) {
        using namespace seobnr;
        if (n < 1 || in->length || !points || !scores || !phases)
            throw std::invalid_argument("phase sampling requires full SEOBNR rows");
        auto r = c.workspace(n);
        const auto& t = c.table;
        auto x = c.reserve<double>((size_t)n * N_SEOBNR_PARAMETERS, points);
        auto values = c.reserve<double>(n), draws = c.reserve<double>(n);
        const size_t size = (size_t)r.max_rows * 2 * kPhaseGrid;
        auto grid = c.reserve<double>(size);
        // An invalid waveform has no phase grid and receives zero corrected weight.
        check_cuda(cudaMemsetAsync(grid, 0, size * sizeof(double), c.s));
        check_cuda(cudaMemsetAsync(draws, 0, n * sizeof(double), c.s));
        for (int first = 0; first < n; first += r.max_rows) {
            const int m = std::min(r.max_rows, n - first), blocks = (m + 127) / 128;
            r.phase = draws + first;
            seobnr_front_physical<<<blocks, 128, 0, c.s>>>(r, x + (size_t)first * N_SEOBNR_PARAMETERS, m, t.f_min,
                                                           t.f_ref, t.dt, t.symmetric_only, t.t_trigger);
            seobnr_marginal_likelihood(c.s, t, r, m, grid);
            seobnr_finish_physical<<<blocks, 128, 0, c.s>>>(r, m, values + first);
            seobnr_draw_phase<<<blocks, 128, 0, c.s>>>(r, m, seed, first, grid);
        }
        c.copy(scores, values, n);
        c.copy(phases, draws, n);
    });
}

// Only the phase-rotated waveform remains for rows with appreciable mass.
extern "C" const char* gwsl_cuda_eob_peak_at_phase(const Input* in, int n, const double* points, const double* draws,
                                                   float* phase, float* shift) {
    return run(in, [&](Call& c) {
        using namespace seobnr;
        if (n < 1 || in->length || !points || !draws || !phase || !shift)
            throw std::invalid_argument("peak recovery requires full SEOBNR rows and phase draws");
        auto r = c.workspace(n, true);
        const auto& t = c.table;
        auto x = c.reserve<double>((size_t)n * N_SEOBNR_PARAMETERS, points);
        auto angles = c.reserve<double>(n, draws);
        auto p = c.reserve<float>(n), dt = c.reserve<float>(n);
        for (int first = 0; first < n; first += r.max_rows) {
            const int m = std::min(r.max_rows, n - first), blocks = (m + 127) / 128;
            r.phase = angles + first;
            seobnr_front_physical<<<blocks, 128, 0, c.s>>>(r, x + (size_t)first * N_SEOBNR_PARAMETERS, m, t.f_min,
                                                           t.f_ref, t.dt, t.symmetric_only, t.t_trigger);
            seobnr_turn_to_phase<<<blocks, 128, 0, c.s>>>(r, m);
            seobnr_dynamics(c.s, r, m);
            node_plan_kernel<<<(m + 3) / 4, 128, 0, c.s>>>(m, r.dynamics, r.merger, r.nodes);
            node_eval_kernel<<<dim3(1, m), 128, 0, c.s>>>(m, r.dynamics, r.merger, r.nodes, false);
            node_spline_kernel<<<(m + 3) / 4, 128, 0, c.s>>>(m, r.merger, r.nodes);
            wave_kernel<<<dim3(16, m), 256, 0, c.s>>>(m, r.dynamics, r.merger, r.nodes);
            peak_kernel<<<(m + 3) / 4, 128, 0, c.s>>>(m, r.merger);
            seobnr_peak_shift<<<blocks, 128, 0, c.s>>>(r, m, p + first, dt + first);
        }
        c.copy(phase, p, n);
        c.copy(shift, dt, n);
    });
}

// Convert the exact cube rows used by the sampler, using the same map and prior as seobnr_front.
__global__ void project(Chart c, PrecessingTables t, int n, const float* u, double* rows, double* lp, double* params) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* point = u + 14 * i;
    auto x = precessing_chart_point(c, t, point);
    bool valid = x.inside && precessing_time_inside(c, x, 0.);
    for (int j = 0; j < 14; j++) valid = valid && point[j] > 0 && point[j] < 1;
    lp[i] = valid ? x.log_prior + c.log_volume : -INFINITY;
    PrecessingPoint p;
    precessing_point_from(x, t.f_ref, x.d_L, x.ra, x.dec, x.psi, x.t_c, &p);
    const double binary[14] = {p.m_1,      p.m_2, p.chi_1[0], p.chi_1[1], p.chi_1[2], p.chi_2[0], p.chi_2[1],
                               p.chi_2[2], p.d_L, p.iota,     p.ra,       p.dec,      p.psi,      p.t_c};
    const double physical[14] = {x.M_c,    x.q,        x.a[0], x.a[1], x.tilt[0], x.tilt[1], x.phi_12,
                                 x.phi_jl, x.theta_jn, x.d_L,  x.ra,   x.dec,     x.psi,     x.t_c};
    for (int k = 0; k < 14; k++) {
        rows[14 * i + k] = binary[k];
        params[14 * i + k] = physical[k];
    }
}

extern "C" const char* gwsl_cuda_eob_project(const Input* in, int n, const float* ch, const float* u, double* binary,
                                             double* lp, double* params) {
    return run(in, [&](Call& c) {
        auto points = c.reserve<float>(14 * n, u);
        auto p = c.reserve<double>(14 * n), x = c.reserve<double>(14 * n), l = c.reserve<double>(n);
        project<<<(n + 127) / 128, 128, 0, c.s>>>(chart(ch), seobnr_chart_tables(c.table), n, points, p, l, x);
        c.copy(binary, p, 14 * n);
        c.copy(lp, l, n);
        c.copy(params, x, 14 * n);
    });
}

extern "C" const char* gwsl_cuda_eob_density(const Input* in, int n, const float* ch, const float* u, float* out) {
    return run(in, [&](Call& c) {
        auto points = c.reserve<float>(14 * n, u);
        auto values = c.reserve<float>(n);
        auto places = c.reserve<int>(n + 1);
        auto r = c.workspace(n);
        seobnr_all_rows<<<(n + 127) / 128, 128, 0, c.s>>>(n, places, places + 1);
        seobnr_batch_density(c.s, chart(ch), c.table, r, points, places, places + 1, n, 14, values);
        c.copy(out, values, n);
        report_seobnr_rows(c.s, r.tally);
    });
}

extern "C" const char* gwsl_cuda_eob_posterior(const Input* in, int n, const float* ch, const float* u, uint64_t seed,
                                               float* phase, float* shift) {
    return run(in, [&](Call& c) {
        if (c.table.edges.table) throw std::invalid_argument("phase recovery requires full likelihood");
        auto points = c.reserve<float>(14 * n, u);
        auto r = c.workspace(n, true);
        const int batch = r.max_rows;
        auto places = c.reserve<int>(batch + 1);
        auto grid = c.reserve<double>((size_t)batch * 2 * seobnr::kPhaseGrid);
        auto densities = c.reserve<float>(batch), p = c.reserve<float>(n), t = c.reserve<float>(n);
        const Chart coordinates = chart(ch);
        for (int first = 0; first < n; first += batch) {
            const int m = std::min(batch, n - first);
            seobnr_all_rows<<<(m + 127) / 128, 128, 0, c.s>>>(m, places, places + 1);
            seobnr_posterior(c.s, coordinates, c.table, r, points + first * 14, places, places + 1, m, 14, seed, first,
                             grid, densities, p + first, t + first);
        }
        c.copy(phase, p, n);
        c.copy(shift, t, n);
    });
}

extern "C" const char* gwsl_cuda_eob_stage(const Input* in, int N, const float* ch, const float* u0, const float* l0,
                                           float log_x0, uint64_t seed, int K, int S, const char* head,
                                           const char* block, int n_blocks, float width, float dlogz, int max_iter,
                                           int n_mirrors, const double* mirrors, int* iterations, float* u, float* l,
                                           float* elapsed_ms) {
    return run(in, [&](Call& c) {
        if (K < 1 || K > 4096 || N - K < 2 || N > 12288 || S < 1 || S > 16 || max_iter < 1 || max_iter > 100000)
            throw std::invalid_argument("bad CUDA stage dimensions");
        const Chart coordinates = chart(ch);
        auto live_u = c.reserve<float>(N * 14), live_l = c.reserve<float>(N);
        auto dead_u = c.reserve<float>((size_t)max_iter * K * 14), dead_l = c.reserve<float>((size_t)max_iter * K);
        auto planes = c.reserve<double>(4 * n_mirrors, mirrors);
        auto take = [&](size_t bytes) -> void* { return c.reserve<char>(bytes); };
        SeobnrRows r{};
        auto density = seobnr_density_of(c.s, coordinates, c.table, 14, K * S, in->rows, take, &r);
        if (!density) throw std::runtime_error("SEOBNR density workspace");
        auto it = c.reserve<int>(1);
        auto initial = c.reserve<float>(N * 14, u0), scores = c.reserve<float>(N, l0), x = c.reserve<float>(1, &log_x0);
        launch_latent(c.s, coordinates, take, density, N, K, S, max_iter, n_blocks, n_mirrors, planes, head, block,
                      width, dlogz, seed, initial, scores, x, it, live_u, live_l, dead_u, dead_l, elapsed_ms);
        c.copy(iterations, it, 1);
        c.finish();
        int k = *iterations;
        if (k < 1 || k >= max_iter) throw std::runtime_error("latent stage iteration limit");
        size_t count = (size_t)k * K;
        c.copy(u, dead_u, count * 14);
        c.copy(l, dead_l, count);
        c.copy(u + count * 14, live_u, N * 14);
        c.copy(l + count, live_l, N);
        report_seobnr_rows(c.s, r.tally);
    });
}

extern "C" const char* gwsl_cuda_eob_spectral_edges(const Input* in, int n, const double* points, const double* phases,
                                                    int stride, float2* out, const int* offsets, int edges) {
    return run(in, [&](Call& c) {
        using namespace seobnr;
        const auto& t = c.table;
        if (n < 1 || !points || !phases || !out || stride < 1 || (in->n_bins - 1) % stride || t.edges.table)
            throw std::invalid_argument("invalid full SEOBNR spectral edge request");
        auto r = c.workspace(n);
        const int chunk = r.max_rows;
        const int size = 1 + (in->n_bins - 1) / stride;
        if (edges && (!offsets || edges < 2 || edges > size || offsets[0] || offsets[edges - 1] != in->n_bins - 1))
            throw std::invalid_argument("invalid edge offsets");
        for (int k = 1; k < edges; ++k)
            if (offsets[k] <= offsets[k - 1] || offsets[k] % stride) throw std::invalid_argument("invalid edge order");
        auto index = edges ? c.reserve<int>(edges, offsets) : nullptr;
        const size_t width = 2 * kGroups * (edges ? edges : size);
        const size_t shared = likelihood_shared(r.series_places);
        check_cuda(
            cudaFuncSetAttribute(capture_spectral_edges, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared));
        auto x = c.reserve<double>((size_t)chunk * N_SEOBNR_PARAMETERS);
        auto result = c.reserve<float2>((size_t)chunk * width);
        const int merger_rows = r.merger_rows;
        for (int first = 0; first < n; first += chunk) {
            const int count = std::min(chunk, n - first);
            check_cuda(cudaMemcpyAsync(x, points + (size_t)first * N_SEOBNR_PARAMETERS,
                                       (size_t)count * N_SEOBNR_PARAMETERS * sizeof(double), cudaMemcpyHostToDevice,
                                       c.s));
            check_cuda(cudaMemcpyAsync(r.phase, phases + first, count * sizeof(double), cudaMemcpyHostToDevice, c.s));
            seobnr_front_physical<<<(count + 127) / 128, 128, 0, c.s>>>(r, x, count, t.f_min, t.f_ref, t.dt,
                                                                        t.symmetric_only, t.t_trigger);
            seobnr_dynamics(c.s, r, count);
            node_plan_kernel<<<(count + 3) / 4, 128, 0, c.s>>>(count, r.dynamics, r.merger, r.nodes);
            node_eval_kernel<<<dim3(1, count), 128, 0, c.s>>>(count, r.dynamics, r.merger, r.nodes, true);
            merger_kernel<<<(count + merger_rows - 1) / merger_rows, 32 * merger_rows, merger_rows * kMergerRowSmem,
                            c.s>>>(count, r.dynamics, r.merger, r.source, r.phase);
            capture_spectral_edges<<<count, kCombBlock, shared, c.s>>>(r.dynamics, r.merger, r.nodes, r.source,
                                                                       t.filter, t.event, r.long_rows, r.series_places,
                                                                       r.phase, stride, result, index, edges);
            c.copy(out + (size_t)first * width, result, count * width);
        }
    });
}

}  // namespace gwsl::cuda_stage
