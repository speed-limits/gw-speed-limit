// Source-frame, phase-separated SEOBNR edge coefficients. No trajectory, node,
// time-series, conditioning or FFT kernels are used in a sampling call.
#pragma once
#include "likelihood/seobnr_edge_product.cuh"
#include "likelihood/seobnr_marginal_gpu.cuh"
#include "likelihood/sums_gpu.cuh"
namespace gwsl::seobnr {

// One workspace per CUDA graph, reused across chunks. The active count stays on device.
struct RelativeWorkspace {
    PrecessingTables tables;
    AcctTables constants;
    float *ratios, *moments, *sums;
    int* active;
};

constexpr int kEdgeTerms = 416;  // 45 x 9 real inclination functions, padded
struct EdgeRatios {
    const float* table;
    float *x, *coeff, *delta;
    int count, pitch;
    int terms[5]{};
    const float* codes[5]{};
    float* input[5]{};
    const float2 *inverse, *summary;
};

__device__ __forceinline__ float2 er_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ float2 er_exp(float x) {
    float2 z;
    sincosf(x, &z.y, &z.x);
    return z;
}

template <bool Correct>
__global__ void edge_features(const PhysRow* src, const ExtRow* ext, const int* active, EdgeRatios edge,
                              const double* base) {
    int row = blockIdx.x, t = threadIdx.x;
    if (row >= *active) return;
    float* dest = edge.x + row * kEdgeTerms;
    if (!(src[row].m1 > 0.)) {
        for (int i = t; i < kEdgeTerms; i += blockDim.x) dest[i] = 0;
        return;
    }
    __shared__ float v[45], a[9];
    if (t == 0) {
        const PhysRow& p = src[row];
        const double M = p.m1 + p.m2, nu = p.m1 * p.m2 / (M * M);
        const double z[] = {log(M) + .6 * log(nu),
                            (p.m1 - p.m2) / M,
                            (p.m1 * p.chi1[2] + p.m2 * p.chi2[2]) / M,
                            .5 * (p.chi1[2] - p.chi2[2]),
                            p.chi1[0],
                            p.chi1[1],
                            p.chi2[0],
                            p.chi2[1]};
        v[0] = 1.f;
        for (int j = 0; j < 8; j++) v[j + 1] = (float)((z[j] - edge.table[j]) / edge.table[8 + j]);
        a[0] = 1.f;
    }
    if (t >= 1 && t <= 4) sincosf(t * (float)ext[row].inclination, &a[2 * t], &a[2 * t - 1]);
    __syncthreads();
    if constexpr (Correct) {
        // Measure b from the candidate's attachment. A change in
        // accumulated orbital phase also rotates the asymmetric modes.
        const float* coeff = edge.coeff + (size_t)(row + 1) * 20 * edge.pitch;
        const float u = (float)base[row] + coeff[-1];
        // Sigma and S are complex in-plane vectors in the coprecessing
        // attachment frame. The rotational order of every sideband is one.
        __shared__ float aphase[46];
        if (t < 12) {
            const int h = t / 6;
            float2 z = make_float2(coeff[-1 - (1 + 2 * h) * edge.pitch], coeff[-1 - (2 + 2 * h) * edge.pitch]);
            float2 f = er_exp(2.f * u);
            float norm = z.x * z.x + z.y * z.y;
            float2 unit = make_float2(0.f, 0.f);
            if (norm > 1.e-24f) {
                unit = er_mul(f, make_float2((z.x * z.x - z.y * z.y) / norm, -2.f * z.x * z.y / norm));
            }
            if (t & 1) unit.y = -unit.y;
            for (int k = 0; k <= (t % 6) / 2; ++k) z = er_mul(z, unit);
            aphase[2 * t] = z.x;
            aphase[2 * t + 1] = z.y;
        }
        if (t == 12) sincosf(4.f * u, &aphase[41], &aphase[40]);
        __syncthreads();
        if (t < 16) aphase[24 + t] = v[1 + t / 4] * aphase[t % 4];
        __syncthreads();
        for (int i = t; i < kEdgeTerms; i += blockDim.x) dest[i] = i < 42 * 9 ? aphase[i / 9] * a[i % 9] : 0.f;
        return;
    } else if (t < 8) {
        int k = 9 + t * (17 - t) / 2;
        for (int j = t; j < 8; j++) v[k++] = v[1 + t] * v[1 + j];
    }
    __syncthreads();
    for (int i = t; i < kEdgeTerms; i += blockDim.x) dest[i] = (i < 405) ? v[i / 9] * a[i % 9] : 0.f;
}

// Two circular helicities of each signed time harmonic, in the same scaled
// strain units as detector_strain. Inclination is already in the coefficients.
template <bool Correct>
__device__ __forceinline__ float2 edge_strain(const float* p, const float* q, int pitch, int k, int j, float fp,
                                              float fx, float2 delay, float b) {
    const int h = (4 * j) * pitch + k;
    float r = p[h], i = p[h + pitch], u = p[h + 2 * pitch], v = p[h + 3 * pitch];
    if constexpr (Correct) {
        r += q[h];
        i += q[h + pitch];
        u += q[h + 2 * pitch];
        v += q[h + 3 * pitch];
    }
    const float2 amp = make_float2(fp * (r + u) - fx * (i - v), fp * (i + v) + fx * (r - u));
    const float arg = p[(16 + j) * pitch + k] + (j + 1) * b;
    return er_mul(er_mul(amp, er_exp(arg)), delay);
}

template <bool Correct>
__global__ void project_edge_ratios(const PhysRow* src, const ExtRow* ext, const LnlRow* sky, EventConst E,
                                    const int* active, EdgeRatios edge, double* phase, float2* ratios, int batch = 0) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    if (row >= *active) return;
    const int n = edge.count, pitch = edge.pitch;
    if constexpr (Correct) ratios += (size_t)row * 5 * kDetN * n;
    if (!(src[row].m1 > 0.)) {
        if constexpr (Correct) {
            for (int i = tid; i < 5 * kDetN * n; i += blockDim.x) ratios[i] = make_float2(0, 0);
        } else if (!tid) phase[row] = 0.;
        return;
    }
    const float* p = edge.coeff + (size_t)row * 20 * pitch;
    const float* q = batch ? nullptr : edge.delta + (size_t)row * 16 * pitch;
    const LnlRow x = sky[row];
    __shared__ double geom[kDetN][3], part[8][2];
    if (tid < kDetN) {
        double fp, fx, delay;
        response(E, tid, x.ra, x.dec, x.psi, E.gmst0 + E.gmst_rate * (x.t_geo - E.t_gmst), &fp, &fx, &delay);
        const double scale = edge.table[16] / ext[row].distance;
        geom[tid][0] = scale * fp;
        geom[tid][1] = scale * fx;
        geom[tid][2] = -(x.t_geo - E.t_start + delay) * E.df;
    }
    __syncthreads();
    float zr = 0.f, zi = 0.f;
    for (int i = tid; i < kDetN * n; i += blockDim.x) {
        int d = i / n, k = i - d * n;
        double sn, cs;
        // The unused second m=2 slot holds the frequency offsets.
        const int offset = (int)edge.inverse[2 * n + k].x;
        detector_sincos((E.k0 + offset) * geom[d][2], &sn, &cs);
        const float fp = geom[d][0], fx = geom[d][1];
        float2 delay = make_float2((float)cs, (float)sn);
        if constexpr (!Correct) {
            float2 h = edge_strain<false>(p, q, pitch, k, 1, fp, fx, delay, 0.f);
            const auto data = edge.summary[i];
            zr += h.x * data.x + h.y * data.y;
            zi += h.x * data.y - h.y * data.x;
        } else {
            ratios[(5 * d + 2) * n + k] = make_float2(0, 0);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int idx = (5 * d + j + (j >= 2)) * n + k;
                float2 h;
                if (batch) {
                    const float* pair = edge.coeff + ((size_t)batch * j + row) * 4 * pitch + k;
                    float a = pair[0], b = pair[pitch], c = pair[2 * pitch], v = pair[3 * pitch];
                    float arg = edge.coeff[((size_t)batch * 16 + row * 4 + j) * pitch + k];
                    float2 amp = make_float2(fp * (a + c) - fx * (b - v), fp * (b + v) + fx * (a - c));
                    h = er_mul(er_mul(amp, er_exp(arg)), delay);
                } else {
                    h = edge_strain<true>(p, q, pitch, k, j, fp, fx, delay, (float)phase[row]);
                }
                ratios[idx] = er_mul(h, edge.inverse[idx]);
            }
        }
    }
    if constexpr (!Correct) {
        const double re = warp_sum((double)zr), im = warp_sum((double)zi);
        if (!lane) {
            part[tid >> 5][0] = re;
            part[tid >> 5][1] = im;
        }
        __syncthreads();
        if (!tid) {
            double r = 0., v = 0.;
            for (int i = 0; i < blockDim.x / 32; i++) {
                r += part[i][0];
                v += part[i][1];
            }
            double b = .5 * atan2(v, r);
            phase[row] = b < 0 ? b + kPi : b;
        }
    }
}
}  // namespace gwsl::seobnr
