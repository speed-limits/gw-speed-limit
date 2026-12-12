#pragma once
#include <cuda_runtime.h>
#include <functional>
#include "density/chart.h"

namespace gwsl::cuda_stage {
using Allocate = std::function<void*(size_t)>;
using Density = std::function<void(cudaStream_t, const float*, const int*, const int*, int, float*)>;
void launch_latent(cudaStream_t stream, const Chart& coordinates, const Allocate& take, const Density& density, int N,
                   int K, int S, int max_iter, int n_blocks, int n_mirrors, const double* mirrors, const char* head,
                   const char* block, float width, float dlogz, uint64_t seed, const float* initial,
                   const float* scores, const float* x, int* it, float* live_u, float* live_l, float* dead_u,
                   float* dead_l, float* elapsed_ms);
}  // namespace gwsl::cuda_stage
