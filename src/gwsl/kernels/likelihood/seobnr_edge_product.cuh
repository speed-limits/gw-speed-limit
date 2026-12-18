// Evaluate the relative harmonic coefficients for a device-resident batch.
#pragma once

#include <cuda_runtime.h>

namespace gwsl::seobnr {

// A block owns 128 x 128 outputs. Its eight warps each take 32 x 64, with
// four groups of eight lanes working on the same four rows in each half.
__global__ void __launch_bounds__(256, 2)
    edge_product_kernel(int n, const int* active, int k, int w, const float* __restrict__ x,
                        const float* __restrict__ a, float* __restrict__ y, int repeat) {
    const int r0 = blockIdx.y * 128, c0 = blockIdx.x * 128;
    const int rows = active ? repeat * min(*active, n) : n * repeat;
    if (r0 >= rows) return;
    const int t = threadIdx.x;
    const int r = (t >> 6) * 32 + ((t >> 3) & 3) * 4;
    const int c = ((t >> 5) & 1) * 64 + (t & 7) * 4;
    // The transpose deposits eight adjacent rows for each of four k-groups
    // per warp. Eight words of padding give each group its own bank range.
    __shared__ __align__(16) float xt[16][128 + 8];
    __shared__ float4 at[16][32];
    float4 acc[8][2] = {};
    for (int base = 0; base < k; base += 16) {
        float4 xv[2], av[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = r0 + (t >> 2) + 64 * i, col = c0 + 4 * (t & 31);
            const int ka = base + (t >> 5) + 8 * i, kx = base + 4 * (t & 3);
            xv[i] = row < rows ? *reinterpret_cast<const float4*>(x + row * k + kx) : float4{};
            av[i] = col < w ? *reinterpret_cast<const float4*>(a + ka * w + col) : float4{};
        }
        if (base) __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = (t >> 2) + 64 * i, p = t & 3;
            xt[p][row] = xv[i].x;
            xt[p + 4][row] = xv[i].y;
            xt[p + 8][row] = xv[i].z;
            xt[p + 12][row] = xv[i].w;
            at[(t >> 5) + 8 * i][t & 31] = av[i];
        }
        __syncthreads();
#pragma unroll 4
        for (int p = 0; p < 16; ++p) {
            const int xp = (p >> 2) + 4 * (p & 3);
            const float4 x0 = *reinterpret_cast<const float4*>(&xt[xp][r]);
            const float4 x1 = *reinterpret_cast<const float4*>(&xt[xp][r + 16]);
            const float u[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float4 v = at[p][c / 4 + 8 * j];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i][j].x = fmaf(u[i], v.x, acc[i][j].x);
                    acc[i][j].y = fmaf(u[i], v.y, acc[i][j].y);
                    acc[i][j].z = fmaf(u[i], v.z, acc[i][j].z);
                    acc[i][j].w = fmaf(u[i], v.w, acc[i][j].w);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = r0 + r + (i & 3) + 16 * (i >> 2);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = c0 + c + 32 * j;
            if (row < rows && col < w) *reinterpret_cast<float4*>(y + row * w + col) = acc[i][j];
        }
    }
}

// All arrays are row-major and float4-aligned. Both k and w are multiples
// of 16. The device count can change between replays of the same graph.
inline void edge_product(cudaStream_t s, int n, const int* active, int k, int w, const float* x, const float* a,
                         float* y, int repeat = 1) {
    if (n <= 0 || w <= 0) return;
    edge_product_kernel<<<dim3((w + 127) / 128, (n * repeat + 127) / 128), 256, 0, s>>>(n, active, k, w, x, a, y,
                                                                                        repeat);
}

}  // namespace gwsl::seobnr
