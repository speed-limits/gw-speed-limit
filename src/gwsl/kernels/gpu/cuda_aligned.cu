// Direct CUDA launch of the IMRPhenomD density and DE stage used before the first SEOBNR refit.
// All arguments of the exported function are host values. The existing kernels own the graph
// of nested-sampling iterations, including the stopping rule.
#include "samplers/de_gpu.cuh"

#include <stdexcept>
#include <string>

namespace gwsl::cuda_aligned {
static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

struct Arena {
    std::vector<void*> allocations;

    template <class T = float>
    T* take(size_t n, const T* src = nullptr) {
        T* ptr = nullptr;
        check(cudaMalloc(&ptr, n * sizeof(T)));
        allocations.push_back(ptr);
        if (src) check(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }
    ~Arena() {
        for (void* p : allocations) cudaFree(p);
    }
};

// Recover the physical coordinates of the dead points and live set using the same chart and
// linear-free shift as edge_stage. Output columns skip both tidal deformabilities.
__global__ void decode(Chart c, Tables t, StageTables s, int n, const float* u, float* physical, float* prior) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    ChartPoint x = chart_point(c, t, u + i * 10);
    Waveform w = setup_waveform(t, x.p);
    const PhenomD& model = w.model.bbh;
    const MassPowers m = mass_powers(model);
    const int lane = threadIdx.x % 32;
    const bool ringdown = !(s.f_max < model.f2 && s.f_max < model.f4);
    float sum = 0.f;
    for (int place = lane; place < s.places; place += 32) {
        const float4 a = s.edges[place], b = s.edges[place + s.places], e = s.edges[place + 2 * s.places];
        const float p[N_POWERS] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float amplitude, phase;
        phenomd_fast(model, model, m, p, &amplitude, &phase, ringdown);
        sum += e.w * (phase - e.y);
    }
    const float shift = linear_free_shift(t, warp_total(sum));
    if (lane == 0) {
        x.p[T_C] += shift;
        for (int j = 0; j < 10; ++j) physical[i * 10 + j] = x.p[j < 4 ? j : j + 2];
        prior[i] = x.log_prior + c.log_volume;
    }
}

template <int NW, int C>
static void sample(Arena& mem, Chart c, Tables t, StageTables s, int n_draws, const float* draws, int N, int K,
                   int steps, uint64_t seed, int max_iter, double dlogz, int* counts, float* cube, float* density,
                   float* physical, float* prior) {
    using G = Group<NW, C>;
    const int d = c.n_dimensions, H = (N - K) / 2;
    const size_t bytes = group_bytes<G>(s);
    auto initial = s.window     ? staged_density<NW, C, true>
                   : s.epl == 2 ? staged_density<NW, C, false, 2>
                                : staged_density<NW, C, false>;
    check(cudaFuncSetAttribute(initial, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
    auto points = mem.take((size_t)n_draws * d, draws);
    auto values = mem.take(n_draws);
    initial<<<(n_draws + G::SLOTS - 1) / G::SLOTS, 32 * G::WARPS, bytes>>>(c, t, s, points, n_draws, d, values);
    check(cudaGetLastError());
    std::vector<float> all(n_draws);
    check(cudaMemcpy(all.data(), values, n_draws * sizeof(float), cudaMemcpyDeviceToHost));
    int accepted = 0;
    for (int i = 0; i < n_draws; ++i) {
        if (!std::isfinite(all[i])) continue;
        if (accepted < N) {
            std::copy_n(draws + i * d, d, cube + accepted * d);
            density[accepted] = all[i];
        }
        ++accepted;
    }
    counts[0] = accepted;
    if (accepted < N) return;
    const size_t capacity = (size_t)max_iter * K + N;
    const float log_x0 = std::log((double)accepted / n_draws);
    StageBuffers b{N,
                   K,
                   d,
                   H,
                   max_iter,
                   dlogz,
                   seed,
                   mem.take(N * d, cube),
                   mem.take(N, density),
                   mem.take(N * d),
                   mem.take(N),
                   mem.take(H * d),
                   mem.take(H),
                   mem.take(H * d),
                   mem.take<int>(K),
                   mem.take(capacity * d),
                   mem.take(capacity),
                   mem.take<StageState>(1)};
    float* initial_volume = mem.take(1, &log_x0);
    start_stage<<<1, 1>>>(b.state, initial_volume);
    WalkerArgs a{K, d, steps, H, 0, 0.f, seed, b.state, b.starts, b.start_l, b.donors, b.start, b.u, b.l};
    void* args[] = {&c, &t, &s, &a};
    auto walkers = s.window     ? staged_walkers<NW, C, true>
                   : s.epl == 2 ? staged_walkers<NW, C, false, 2>
                                : staged_walkers<NW, C, false>;
    check(cudaFuncSetAttribute(walkers, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
    cudaKernelNodeParams p = {};
    p.func = (void*)walkers;
    p.gridDim = dim3((K + NW - 1) / NW);
    p.blockDim = dim3(32 * G::WARPS);
    p.sharedMemBytes = (unsigned)bytes;
    p.kernelParams = args;
    if (!iteration_loop(nullptr, b, p)) throw std::runtime_error("could not launch aligned CUDA graph");
    StageState state;
    check(cudaMemcpy(&state, b.state, sizeof(state), cudaMemcpyDeviceToHost));
    counts[1] = state.iteration;
    if (state.iteration >= max_iter) throw std::runtime_error("aligned stage reached iteration limit");
    const int dead = K * state.iteration, n = dead + N;
    check(cudaMemcpy(b.dead_u + dead * d, b.su, N * d * sizeof(float), cudaMemcpyDeviceToDevice));
    check(cudaMemcpy(b.dead_l + dead, b.sl, N * sizeof(float), cudaMemcpyDeviceToDevice));
    auto phys = mem.take(n * d), lp = mem.take(n);
    decode<<<(n + 3) / 4, 128>>>(c, t, s, n, b.dead_u, phys, lp);
    check(cudaGetLastError());
    check(cudaMemcpy(cube, b.dead_u, n * d * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(density, b.dead_l, n * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(physical, phys, n * d * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(prior, lp, n * sizeof(float), cudaMemcpyDeviceToHost));
}

extern "C" const char* gwsl_cuda_aligned_network(const float* const* inputs, int nb, int nq, int nd, const float* chart,
                                                 int n_draws, const float* draws, int N, int K, int steps,
                                                 uint64_t seed, int max_iter, double dlogz, int* counts, float* cube,
                                                 float* density, float* physical, float* prior) {
    try {
        Chart c = chart_from(chart);
        if (c.n_dimensions != 10 || c.precessing || c.tidal || nd < 1 || nd > 3 || nb < 1 || nq < 2 || N <= K + 3
            || N > 12288 || K <= 0 || K > BOOK_THREADS || steps < 1 || max_iter < 1 || n_draws < N)
            return "invalid aligned stage dimensions";
        const float* v = inputs[8];
        Tables t{};
        t.edges = inputs[0];
        t.widths = inputs[1];
        t.bins = inputs[2];
        t.detectors = inputs[3];
        t.basis = inputs[4];
        t.variances = inputs[5];
        t.qnm = {inputs[6], inputs[7], nq};
        t.n_edges = nb + 1;
        t.n_bins = nb;
        t.n_detectors = nd;
        t.n_nodes = LOCAL_NODES;
        t.waveform = IMRPHENOMD;
        t.inv_scale = v[0];
        t.f_ref = v[1];
        t.df = v[2];
        t.gmst = v[3];
        t.shift_max = v[4];
        t.calibration_shift_max = v[5];
        finish_tables(t);
        std::vector<float> powers(t.n_edges * N_POWERS);
        fill_powers(t, powers.data());
        StageTablesHost holder{};
        if (!stage_tables(t, holder)) return "invalid calibration basis in aligned stage";
        Arena mem;
        stage_pointers(holder, mem.take(holder.data.size(), holder.data.data()));
        // The staged kernels take the edges, bins, calibration and powers from holder.
        t.detectors = mem.take(13 * t.n_detectors, t.detectors);
        t.qnm = {mem.take(nq, t.qnm.f_ringdown), mem.take(nq, t.qnm.f_damping), nq};
        t.edges = t.widths = t.bins = t.basis = t.variances = t.powers = nullptr;
        int group = choose_group(holder.t, t.n_detectors);
        using Fn = decltype(&sample<5, 3>);
        Fn run = group == GROUP_TREE ? sample<5, 3> : group == GROUP_SINGLE ? sample<5, 1> : sample<3, 1>;
        if (group < 0) return "aligned stage too large for device shared memory";
        run(mem, c, t, holder.t, n_draws, draws, N, K, steps, seed, max_iter, dlogz, counts, cube, density, physical,
            prior);
        return nullptr;
    } catch (const std::exception& e) {
        static thread_local std::string error;
        error = e.what();
        return error.c_str();
    }
}
}  // namespace gwsl::cuda_aligned
