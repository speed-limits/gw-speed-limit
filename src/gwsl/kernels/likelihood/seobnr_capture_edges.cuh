// Setup only. Keep the conditioned circular polarisations of all four harmonic
// groups at the requested frequencies. The original waveform kernels supply
// the inspiral, the antisymmetric fits at the chosen phase and the ringdown.
#pragma once

#include "likelihood/seobnr_marginal_gpu.cuh"

namespace gwsl::seobnr {

// Remove the accumulated orbital phase before the edge transform. The
// full likelihood and the posterior phase draws retain the original frame.
__global__ void attachment_origin(int n, DynBuffers b, MergerBuffers mb, double* base) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const MergerRow& g = mb.rows[i];
    base[i] = g.status || g.t_attach < 0. ? 0. : -sample_at(b, mb, i, g, g.t_attach).phi;
}

// One sample per point supplies the orbital phase, the two spins and the frame quaternion.
constexpr int kAttachmentFields = 11;
__global__ void capture_attachment(int n, DynBuffers b, MergerBuffers mb, double* states) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    const MergerRow& g = mb.rows[row];
    double* v = states + (size_t)row * kAttachmentFields;
    if (g.status || g.t_end - g.t_attach < 0.4 || g.t_attach < 0.) {
        v[0] = NAN;
        return;
    }
    const Sample s = sample_at(b, mb, row, g, g.t_attach);
    const quat q = qmul(g.q_i2j, j2p_at(g, s.pn, s.hg));
    v[0] = s.phi;
    v[1] = s.pn.chi1.x;
    v[2] = s.pn.chi1.y;
    v[3] = s.pn.chi1.z;
    v[4] = s.pn.chi2.x;
    v[5] = s.pn.chi2.y;
    v[6] = s.pn.chi2.z;
    v[7] = q.w;
    v[8] = q.x;
    v[9] = q.y;
    v[10] = q.z;
}

__global__ void __launch_bounds__(kCombBlock, kLikelihoodBlocks)
    capture_spectral_edges(DynBuffers b, MergerBuffers mb, NodeBuffers nb, const PhysRow* phys, EdgeFilter filter,
                           EventConst E, LongRowSlots slots, int places, const double* base, int stride, float2* dst,
                           const int* index, int edges) {
    const int row = blockIdx.x, tid = threadIdx.x, n = edges ? edges : 1 + (E.nb - 1) / stride;
    dst += (size_t)row * kGroups * 2 * n;
    if (mb.rows[row].status) {
        for (int i = tid; i < kGroups * 2 * n; i += blockDim.x) dst[i] = make_float2(NAN, NAN);
        return;
    }
    extern __shared__ __align__(16) unsigned char memory[];
    float2* work = reinterpret_cast<float2*>(memory);
    float2* store = reinterpret_cast<float2*>(memory + kWorkBytes);
    __shared__ __align__(16) double row_words[kRowWords];
    __shared__ RowPlan plan;
    __shared__ EdgeScratch edge;
    const double* from = reinterpret_cast<const double*>(&mb.rows[row]);
    for (int i = tid; i < kRowWords; i += blockDim.x) row_words[i] = from[i];
    __syncthreads();
    const MergerRow& g = *reinterpret_cast<const MergerRow*>(row_words);
    if (tid == 0) plan = plan_row(b, mb, nb, phys, filter, g, row, places, 0, kGroups, base[row], slots);
    __syncthreads();
    const float2* series = make_series(nb, g, filter, plan, slots, row, 15u, work, store, edge);
    // Strides of half the combs (8 and 16 for a segment of 8192 samples) use the first pair of combs only. The
    // other strides also cover arbitrary training grids, including the entire band.
    const int half = E.combs / 2, passes = (E.k0 % half == 0 && stride % half == 0) ? 1 : half;
    for (int pass = 0; pass < passes; ++pass) {
        const CombPass combs = marginal_pass(E.combs, pass);
        comb_transforms(combs, plan.series.layout, series, plan.series.capacity, work);
        for (int e = tid; e < n; e += blockDim.x) {
            const int f = E.k0 + (index ? index[e] : e * stride);
            const int r = f % E.combs, m = f / E.combs;
            if (r != combs.comb[0] && r != combs.comb[kGroups]) continue;
            int rc, mc;
            comb_mirror(E.combs, r, m, &rc, &mc);
            const int side = r == combs.comb[0] ? 0 : kGroups;
            const int mirror = rc == combs.comb[0] ? 0 : kGroups;
            // Move the transform's time origin to the continuous attachment.
            // Detector response and delay are applied later for each proposal.
            double sn, cs;
            detector_sincos(f * E.df * plan.attach_time, &sn, &cs);
            const float c = (float)(0.5 * plan.dt * cs), s = (float)(0.5 * plan.dt * sn);
#pragma unroll
            for (int j = 0; j < kGroups; ++j) {
                const float2 z = work[(side + j) * kCombBins + comb_place(m)];
                const float2 zc = work[(mirror + j) * kCombBins + comb_place(mc)];
                // Z = (Hplus + i Hcross)/dt, conj(Zc) = (Hplus - i Hcross)/dt.
                dst[(2 * j) * n + e] = make_float2(c * zc.x + s * zc.y, s * zc.x - c * zc.y);
                dst[(2 * j + 1) * n + e] = make_float2(c * z.x - s * z.y, s * z.x + c * z.y);
            }
        }
        __syncthreads();
    }
    if (tid == 0 && plan.slot >= 0) atomicExch(&slots.taken[plan.slot], 0);
}

}  // namespace gwsl::seobnr
