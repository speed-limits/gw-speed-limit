// Direct call to the same device loop as gpu/samplers.cu. This unit uses the sampler's fast-math
// flags, while the SEOBNR density stays in its own translation unit without fast math.
#include "samplers/de_gpu.cuh"
#include "samplers/latent_gpu.cuh"
#include "gpu/cuda_stage.h"
#include <stdexcept>

namespace gwsl::cuda_stage {
void launch_latent(cudaStream_t stream, const Chart& coordinates, const Allocate& take, const Density& density, int N,
                   int K, int S, int max_iter, int n_blocks, int n_mirrors, const double* mirrors, const char* head,
                   const char* block, float width, float dlogz, uint64_t seed, const float* initial,
                   const float* scores, const float* x, int* it, float* live_u, float* live_l, float* dead_u,
                   float* dead_l, float* elapsed_ms) {
    if (K < 1 || K > 4096 || N - K < 2 || N > 12288 || S < 1 || S > MAX_CANDIDATES || n_blocks < 1 || max_iter < 1)
        throw std::invalid_argument("bad size for latent stage");
    const auto schedule = latent_schedule(head, block, n_blocks, n_mirrors);
    if (schedule.empty() || schedule.find_first_not_of("MIG") != std::string::npos)
        throw std::invalid_argument("invalid move schedule");
    const int ng = std::count(schedule.begin(), schedule.end(), 'G');
    const int ni = std::count(schedule.begin(), schedule.end(), 'I');
    LatentArgs a = {};
    a.N = N;
    a.K = K;
    a.S = S;
    a.d = 14;
    a.n_modes = 4;
    a.n_mirrors = n_mirrors;
    a.max_iter = max_iter;
    a.n_blocks = n_blocks;
    a.mode_mask = (1u << 7) | (1u << 8);  // phi_jl, cos_theta_jn
    a.width = width;
    a.radius = sqrt(a.d + 2.0);
    a.dlogz = dlogz;
    a.seed = seed;
    a.live_u = live_u;
    a.live_l = live_l;
    a.dead_u = dead_u;
    a.dead_l = dead_l;
    a.mirrors = mirrors;
    if (!latent_memory(a, ng, ni, take)) throw std::runtime_error("latent stage workspace");
    struct Event {
        cudaEvent_t value;
        Event() {
            if (cudaEventCreate(&value) != cudaSuccess) throw std::runtime_error("cudaEventCreate");
        }
        ~Event() { cudaEventDestroy(value); }
    } start, stop;
    if (cudaEventRecord(start.value, stream) != cudaSuccess
        || !latent_stage_gpu(stream, a, coordinates, head, block, false, n_blocks, initial, scores, x, it, density)
        || cudaEventRecord(stop.value, stream) != cudaSuccess || cudaEventSynchronize(stop.value) != cudaSuccess
        || cudaEventElapsedTime(elapsed_ms, start.value, stop.value) != cudaSuccess)
        throw std::runtime_error("latent stage graph or timing failed");
}
}  // namespace gwsl::cuda_stage
