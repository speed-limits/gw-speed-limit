// The symmetric phase marginal permits one common shift of orbital phase
// per binary. Each source harmonic has two complex envelopes and one carrier.
#pragma once
namespace gwsl::seobnr {

__device__ inline float wigner(int l, int n, float c, float s) {
    // d^l_{n,2}. With l <= 4 there are at most three terms.
    constexpr float fact[] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320};
    float value = 0.f;
    for (int a = max(0, 2 - n); a <= min(l + 2, l - n); a++) {
        float term = ((n + a) & 1 ? -1.f : 1.f) / (fact[l + 2 - a] * fact[a] * fact[n - 2 + a] * fact[l - n - a]);
        for (int i = 0; i < 2 * l; ++i) term *= i < n - 2 + 2 * a ? s : c;
        value += term;
    }
    return value * sqrtf(fact[l + n] * fact[l - n] * fact[l + 2] * fact[l - 2]);
}

__global__ void symmetric_features(const PhysRow* src, const ExtRow* ext, const int* active, EdgeRatios edge) {
    const int row = blockIdx.x, t = threadIdx.x;
    if (row >= *active) return;
    const float* a = edge.table;
    const PhysRow& p = src[row];
    if (!(p.m1 > 0.)) {
        for (int m = 0; m <= 4; ++m) {
            const int size = edge.terms[m] * (m ? 4 : 1);
            for (int j = t; j < size; j += blockDim.x) edge.input[m][row * size + j] = 0;
        }
        return;
    }
    __shared__ float2 z[8], angular[3][9][2];
    __shared__ float v[11], c, s, g, h;
    if (!t) {
        float mass = p.m1 + p.m2;
        float u = p.m1 / mass, w = p.m2 / mass, d = u - w;
        float e = u * p.chi1[2] + w * p.chi2[2], diff = .5f * (p.chi1[2] - p.chi2[2]);
        float x = u * u * p.chi1[0] + w * w * p.chi2[0], y = u * u * p.chi1[1] + w * w * p.chi2[1];
        float r = u * p.chi1[0] - w * p.chi2[0], i = u * p.chi1[1] - w * p.chi2[1];
        float scale = logf(mass) + .57f * d * d - .3f * (e + d * diff) - .36f * (x * x + y * y);
        float coords[] = {scale, d, e, diff, x, x, r, r};
        for (int j = 0; j < 8; j++) {
            float im = j < 4 ? 0.f : (j < 6 ? y : i);
            z[j] = make_float2((coords[j] - a[j]) / a[8 + j], (j & 1 ? -im : im) / a[8 + j]);
        }
        float phase[] = {powf(mass, -5.f / 3.f) / (u * w),
                         d * d,
                         e,
                         d * diff,
                         diff * diff,
                         x * x + y * y,
                         r * r + i * i,
                         x * r + y * i,
                         y * r - x * i,
                         d};
        v[0] = 1;
        for (int j = 0; j < 10; j++) v[j + 1] = (phase[j] - a[18 + j]) / a[28 + j];
        float sn, cs;
        sincosf(.5f * ext[row].inclination, &sn, &cs);
        float2 b = make_float2(.7f * y, .7f * x);
        float2 l = make_float2(cs + sn * b.x, sn * b.y), k = make_float2(sn - cs * b.x, -cs * b.y);
        float norm = rsqrtf(1.f + b.x * b.x + b.y * b.y);
        c = sqrtf(l.x * l.x + l.y * l.y) * norm;
        s = sqrtf(k.x * k.x + k.y * k.y) * norm;
        g = atan2f(l.y, l.x);
        h = atan2f(k.y, k.x);
    }
    __syncthreads();
    if (t < 54) {
        int j = t / 2, l = j / 9 + 2, n = j % 9 - 4, k = t & 1;
        if (abs(n) <= l) {
            float d = wigner(l, k ? n : -n, c, s);
            if (!k && ((l - n) & 1)) d = -d;
            float2 r = er_exp(n * (g + h) + (k ? 2 : -2) * (g - h));
            angular[l - 2][n + 4][k] = make_float2(d * r.x, d * r.y);
        }
    }
    for (int j = t; j < edge.terms[0]; j += blockDim.x) {
        unsigned code = __float_as_uint(edge.codes[0][j]);
        edge.input[0][row * edge.terms[0] + j] = v[code & 15] * v[(code >> 4) & 15] * v[(code >> 8) & 15];
    }
    __syncthreads();
    for (int m = 1; m <= 4; ++m) {
        const int size = edge.terms[m];
        float* out = edge.input[m] + row * 4 * size;
        for (int j = t; j < size; j += blockDim.x) {
            unsigned code = __float_as_uint(edge.codes[m][j]);
            int l = (code >> 24) & 7, n = (code >> 27) & 15, order = (code >> 21) & 7;
            float2 u = make_float2(1.f, 0.f);
#pragma unroll
            for (int i = 0; i < 7; i++)
                if (i < order) u = er_mul(u, z[(code >> (3 * i)) & 7]);
            for (int k = 0; k < 2; k++) {
                float2 r = l ? er_mul(u, angular[l - 2][n][k]) : make_float2(0, 0);
                if (!k && (m & 1)) {
                    r.x = -r.x;
                    r.y = -r.y;
                }
                out[2 * k * size + 2 * j] = r.x;
                out[2 * k * size + 2 * j + 1] = r.y;
            }
        }
    }
}

inline void symmetric_edges(cudaStream_t stream, int n, const int* active, const PhysRow* rows, const ExtRow* ext,
                            EdgeRatios edge) {
    symmetric_features<<<n, 256, 0, stream>>>(rows, ext, active, edge);
    for (int m = 0; m <= 4; m++) {
        int k = edge.terms[m];
        edge_product(stream, n, active, m ? 2 * k : k, (m ? 2 : 4) * edge.pitch, edge.input[m], edge.codes[m] + k,
                     edge.coeff + (m ? m - 1 : 4) * 4 * edge.pitch * n, m ? 2 : 1);
    }
}
}  // namespace gwsl::seobnr
