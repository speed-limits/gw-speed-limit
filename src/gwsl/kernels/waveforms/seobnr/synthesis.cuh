// Waveform synthesis from nodes, in place of the modes and the rotation at every sample.
//
// Every co-precessing mode is a smooth envelope times a carrier in the orbital phase phi:
// h_lm = E_lm e^{-i m phi}; the antisymmetric (l, l) parts carry e^{-i (l-1) phi} and, at NLO in
// the (2,2) mode, e^{-i (l+1) phi} (their in-plane spin projections on n and lambda turn with phi).
// The rotation to the observer and the spin-weighted harmonics are smooth too. So
//   h+ - i hx = sum_{m' = +-1..+-4} D_m'(t) e^{-i m' phi(t)}
// with 8 smooth complex D_m', and the frame-invariant amplitude squared is S(t) + Re(C(t) e^{2 i phi})
// (the cross terms of (l, m) and (l, -m) cancel). The kernels:
//   node_plan_kernel   warp per row: nodes in [0, t_attach], the dynamics knots (post-adiabatic, then
//                      ODE step ends) each split into equal parts by orbital phase, graded near t_attach.
//   node_eval_kernel   thread per node: the modes, the antisymmetric modes and the rotation at phi = 0
//                      (the expensive part, once per node), folded into D_m', S and C.
//   node_spline_kernel warp per row: not-a-knot cubic splines of the 19 functions through the nodes.
//   wave_kernel        thread per sample: phi(t) from the dynamics (exact), the 19 splines, the sum;
//                      merger-ringdown samples from the ansatz of the modes.
// The likelihood reads the nodes directly and makes its own series (likelihood/seobnr_series_gpu.cuh); the two
// kernels after node_eval_kernel are for the waveform of a posterior point at its phase.
#pragma once

#include "waveforms/seobnr/merger.cuh"

namespace gwsl::seobnr {

// The nodes that a row has at least room for (NodeBuffers::cap): a waveform of 8 s from 13 Hz has some 85 orbits, at
// eight nodes an orbit. An event with a longer segment has more room (seobnr_rows).
constexpr int kNodeCapLeast = 1024;
constexpr int kNodeFun = 19;              // D_{+1..+4}, D_{-1..-4} as (re, im), S, C (re, im)
constexpr int kNodeSym = 16;              // D_{+1..+4}, D_{-1..-4} as (re, im)
constexpr int kNodeAsym = 18;             // 8 complex terms (see node_eval), v^6, p1
constexpr double kNodeDphi = 0.25 * kPi;  // orbital phase per node interval
constexpr double kNodeGrade = 0.1;        // node spacing <= kNodeGrade (t_attach - t) near the attachment ...
constexpr double kNodeDtMin = 0.25;       // ... but not below this (M)
constexpr int kNodeSplitMax = 64;         // parts of one knot interval

struct NodeBuffers {
    int cap;     // the nodes that a row has room for
    double* t;   // [n][cap]
    int* count;  // [n]
    // For the waveform of a posterior point (null in the workspace of a density):
    double* y;  // [n][cap][kNodeFun] (node-major: a sample reads its two nodes' 19 values together)
    double* M;  // [n][cap][kNodeFun]: second derivatives
    double* c;  // [n][cap]: Thomas scratch
    // For the likelihood, which makes the fits of the antisymmetric modes two times: the parts of a node that do
    // not change with those fits (node_eval), which the series of a row are made from (seobnr_series_gpu.cuh).
    double* ys;  // [n][cap][kNodeSym]: D_m' without the antisymmetric modes
    double* ya;  // [n][cap][kNodeAsym]: the antisymmetric terms of D_m' without their fit factors, v^6, p1
    double* p;   // [n][cap][2]: the orbital phase (less the shift of the reference) and frequency at the node
};

// Point j of the orbit of a row: its time and the orbital frequency there (at the start: that of the next point,
// which no caller reads).
SEOB_DEV void knot_at(const DynBuffers& b, int row, int j, double* t, double* om) {
    const OrbitPoint* points = orbit_points(b, row);
    *t = points[j].t;
    *om = points[max(j, 1)].y[kAtOmega];
}

__global__ void __launch_bounds__(128) node_plan_kernel(int n, DynBuffers b, MergerBuffers mb, NodeBuffers nb) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 4 + w;
    if (row >= n) return;
    MergerRow& g = mb.rows[row];
    if (g.status) {
        if (lane == 0) nb.count[row] = 0;
        return;
    }
    const int nk = 1 + b.ode_count[row];
    const double ta = g.t_attach;
    double* T = nb.t + (size_t)row * nb.cap;
    int carry = 0;
    bool over = false;
    // interval j joins knots j - 1 and j; the part after t_attach is dropped
    for (int j0 = 1; j0 < nk; j0 += 32) {
        const int j = j0 + lane;
        int nj = 0;
        double t0 = 0.0, t1 = 0.0;
        if (j < nk) {
            double om0, om1;
            knot_at(b, row, j - 1, &t0, &om0);
            knot_at(b, row, j, &t1, &om1);
            if (t0 < ta) {
                t1 = fmin(t1, ta);
                const double dT = t1 - t0;
                const double cap = fmax(kNodeDtMin, kNodeGrade * (ta - t1));
                const double parts = fmax(ceil(fabs(om1) * dT / kNodeDphi), ceil(dT / cap));
                nj = dT > 0.0 ? (int)fmin((double)kNodeSplitMax, fmax(1.0, parts)) : 0;
            }
        }
        int inc = nj;
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        const int off = carry + inc - nj;
        if (off + nj >= nb.cap) over = true;
        else
            for (int q = 0; q < nj; ++q) T[off + q] = t0 + (t1 - t0) * q / nj;
        carry += __shfl_sync(0xffffffffu, inc, 31);
    }
    over = __any_sync(0xffffffffu, over) || carry + 1 > nb.cap || carry < 3;
    __syncwarp();
    if (lane == 0) {
        if (over) {
            g.status = 3;  // too many (or too few) nodes: the row fails (ln L = -inf)
            nb.count[row] = 0;
        } else {
            T[carry] = ta;
            nb.count[row] = carry + 1;
        }
    }
}

// exp(i (l - 1) pi / 2) for l = 2, 3, 4, as the library gives it for these angles in double precision
SEOB_CONST double kQuarterTurns[3][2] = {
    {6.123233995736766e-17, 1.0}, {-1.0, 1.2246467991473532e-16}, {-1.8369701987210297e-16, -1.0}};

// A node at time t (phi = 0), as one of two things.
// split [kNodeSym + kNodeAsym] (the density): the parts that the series of the likelihood are made from. They do not
//   change with the fits of the antisymmetric modes, which the likelihood makes two times.
// out [kNodeFun] (the waveform of a posterior point; split is null): D_m' (m' = 1..4, -1..-4), S and C.
// phase: the orbital phase and frequency at t. ft: a copy of b.flux [row] in shared memory. coeff: a copy of the
// amplitudes of the row there, or null for a row with equal masses (whose modes come from the table).
// state: the nine values of the orbit at t (OrbitValue), or null: they are read from the points of the orbit.
SEOB_DEV SEOB_BIG void node_eval(const DynBuffers& b, const MergerBuffers& mb, int row, const MergerRow& g, double t,
                                 double* out, double* split, const FluxTable& ft, const double* coeff, double* phase,
                                 const double* state = nullptr) {
    const DynRow& d = b.rows[row];
    const double nu = d.pn.nu, m1 = d.pn.m1, m2 = d.pn.m2;
    // (without the antisymmetric modes a node reads of the spins only the axis of the orbit, for its frame)
    const Sample s = sample_at(b, mb, row, g, t, d.symmetric_only ? kSpinsAxis : kSpinsAll, -1, nullptr, state);
    phase[0] = s.phi;
    phase[1] = s.omega;
    ModeState ms;
    mode_state(0.0, s.pphi, s.H, s.omega, s.omega_circ, nu, s.mode_chi1, s.mode_chi2, ms);
    cplx E[kSym];
    eob_modes(coeff, ft, ms, true, E);
    for (int i = 0; i < kSym; ++i) E[i] = E[i] * nqc_factor(g.nqc[i], s.r, s.pr, s.omega);
    const quat qj = j2p_at(g, s.pn, s.hg);
    const double v = cbrt(s.omega), p1 = s.pr / (s.r * s.omega), v3 = v * v * v, v6 = v3 * v3;
    // pySEOBNR models/SEOBNRv5HM.py: SEOBNRv5PHM_opt._evaluate_model with polarizations_from_coprec (custom_swsh)
    // the rotation to the observer: P_i = Y_i(beta, alpha) e^{2 i gamma}
    const quat qt = qmul(qconj(qj), g.q_obs2);
    double al, be, ga;
    euler_from_quat(qt, &al, &be, &ga);
    cplx P[12];
    swsh12(be, al, P);
    const cplx e2g = expi(2.0 * ga);
    for (int i = 0; i < 12; ++i) P[i] = P[i] * e2g;
    // pySEOBNR eob/waveform/compute_antisymmetric.py: compute_asymmetric_PN, at two phases
    // antisymmetric modes at phi = 0 and phi = pi/2: a(phi) = A e^{-i (l-1) phi} + B e^{-i (l+1) phi}
    cplx a0[3], a1[3];
    for (int k = 0; k < 3; ++k) a0[k] = a1[k] = cplx(0.0, 0.0);
    if (!d.symmetric_only) {
        const AsymProj pr0 = asym_proj(g, s.pn, 0.0, m1, m2, qj, nullptr, nullptr, false);
        const AsymProj pr1 = asym_proj(g, s.pn, 0.5 * kPi, m1, m2, qj, nullptr, nullptr, false);
        asym_pn(v, 0.0, nu, m1 - m2, pr0, a0);
        asym_pn(v, 0.5 * kPi, nu, m1 - m2, pr1, a1);
    }
    cplx D[9];  // D[4 + m'], m' = -4..4 (D[4] unused)
    for (int i = 0; i < 9; ++i) D[i] = cplx(0.0, 0.0);
    // pySEOBNR eob/utils/waveform_ops.py: frame_inv_amp (S and C make its square)
    double S = 0.0;
    for (int i = 0; i < kSym; ++i) {
        const int l = kSymL[i], m = kSymM[i];
        const double sl = (l & 1) ? -1.0 : 1.0;
        D[4 + m] += P[i] * E[i];
        D[4 - m] += P[6 + i] * conj(E[i]) * sl;
        S += 2.0 * norm2(E[i]);
    }
    if (split) {
        for (int m = 1; m <= 4; ++m) {
            split[2 * (m - 1)] = D[4 + m].re;
            split[2 * (m - 1) + 1] = D[4 + m].im;
            split[8 + 2 * (m - 1)] = D[4 - m].re;
            split[8 + 2 * (m - 1) + 1] = D[4 - m].im;
        }
        // The terms of D_m' of the antisymmetric modes before the factor of their fits. The order: for (2,2),
        // (3,3), (4,4): the terms of the carriers +(l - 1) and -(l - 1); then for (2,2) the terms of the carriers
        // +3 and -3.
        double* sa = split + kNodeSym;
        for (int k = 0; k < 3; ++k) {
            const int l = k + 2, i = 2 * k;
            const double sl = (l & 1) ? -1.0 : 1.0;
            const cplx rot(kQuarterTurns[k][0], kQuarterTurns[k][1]);
            const cplx A = (a0[k] + a1[k] * rot) * 0.5, B = (a0[k] - a1[k] * rot) * 0.5;
            const cplx p = P[i] * A, m = P[6 + i] * conj(A) * (-sl);
            sa[4 * k] = p.re;
            sa[4 * k + 1] = p.im;
            sa[4 * k + 2] = m.re;
            sa[4 * k + 3] = m.im;
            if (k == 0) {
                const cplx pb = P[i] * B, mb2 = P[6 + i] * conj(B) * (-sl);
                sa[12] = pb.re;
                sa[13] = pb.im;
                sa[14] = mb2.re;
                sa[15] = mb2.im;
            }
        }
        sa[16] = v6;
        sa[17] = p1;
        return;
    }
    for (int k = 0; k < 3; ++k) {
        cplx f(1.0, 0.0);
        if (k == 0 && g.asym_flag[0]) f = f * (1.0 + g.b6 * v6);
        if (g.asym_flag[k]) f = f * expi(g.asym_b1[k] * p1);
        a0[k] = a0[k] * f;
        a1[k] = a1[k] * f;
    }
    cplx C(0.0, 0.0);
    for (int k = 0; k < 3; ++k) {
        const int l = k + 2, i = 2 * k;  // (l, l) is mode 0, 2, 4
        const double sl = (l & 1) ? -1.0 : 1.0;
        const cplx rot(kQuarterTurns[k][0], kQuarterTurns[k][1]);  // e^{i m_a pi/2}
        const cplx A = (a0[k] + a1[k] * rot) * 0.5, B = (a0[k] - a1[k] * rot) * 0.5;
        D[4 + (l - 1)] += P[i] * A;
        D[4 - (l - 1)] += P[6 + i] * conj(A) * (-sl);
        if (l + 1 <= 4) {
            D[4 + (l + 1)] += P[i] * B;
            D[4 - (l + 1)] += P[6 + i] * conj(B) * (-sl);
        }
        S += 2.0 * (norm2(A) + norm2(B));
        C += A * conj(B) * 4.0;
    }
    for (int m = 1; m <= 4; ++m) {
        out[2 * (m - 1)] = D[4 + m].re;
        out[2 * (m - 1) + 1] = D[4 + m].im;
        out[8 + 2 * (m - 1)] = D[4 - m].re;
        out[8 + 2 * (m - 1) + 1] = D[4 - m].im;
    }
    out[16] = S;
    out[17] = C.re;
    out[18] = C.im;
}

// grid (1, rows), 128 threads: thread = node.
// 8: at most 64 registers a thread (188 without a limit), so an SM of an A100 holds 8 blocks and
// not 2. The kernel waits for memory, and is 26% shorter; 32 registers make it longer.
constexpr int kNodeMinBlocks = 8;
// split: the parts for the series of the likelihood (nb.ys, nb.ya, nb.p), which is all that the density reads of a
// node. Without it: the 19 functions (nb.y), for the waveform of a posterior point.
__global__ void __launch_bounds__(128, kNodeMinBlocks)
    node_eval_kernel(int n, DynBuffers b, MergerBuffers mb, NodeBuffers nb, bool split) {
    // One block is one row (grid (1, rows)): a thread takes the nodes q, q + 128, .. of the row.
    // With a block for each 128 nodes of the capacity (8 a row), 5 of the 8 blocks of a row had
    // no node, and each of the others read the row and its flux table again.
    const int row = blockIdx.y;
    if (row >= n) return;
    if (nb.count[row] <= 0) return;  // a row that failed has no nodes
    __shared__ __align__(16) double gbuf[(sizeof(MergerRow) + 7) / 8];
    {
        const double* src = reinterpret_cast<const double*>(&mb.rows[row]);
        for (int i = threadIdx.x; i < (int)((sizeof(MergerRow) + 7) / 8); i += blockDim.x) gbuf[i] = src[i];
    }
    // The flux table of the row: each thread reads all of it for the modes of its node. A copy in
    // shared memory (one read of the table for the block) in place of 128 walks of global memory,
    // which were 43% of the time of the kernel.
    __shared__ __align__(16) double fbuf[(sizeof(FluxTable) + 7) / 8];
    {
        const double* src = reinterpret_cast<const double*>(&b.flux[row]);
        for (int i = threadIdx.x; i < (int)((sizeof(FluxTable) + 7) / 8); i += blockDim.x) fbuf[i] = src[i];
    }
    // The amplitudes of a row with unequal masses, which its modes are summed from.
    __shared__ __align__(16) double abuf[kPaAmplitudes];
    const double dm = b.rows[row].pn.m1 - b.rows[row].pn.m2;
    const double* coeff = dm * dm != 0.0 ? abuf : nullptr;
    if (coeff)
        for (int i = threadIdx.x; i < kPaAmplitudes; i += blockDim.x)
            abuf[i] = b.amplitudes[(size_t)row * kPaAmplitudes + i];
    __syncthreads();
    const MergerRow& g = *reinterpret_cast<const MergerRow*>(gbuf);
    const int N = nb.count[row];
    if (g.status) return;
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < N; q += gridDim.x * blockDim.x) {
        double out[kNodeFun], parts[kNodeSym + kNodeAsym], phase[2];
        node_eval(b, mb, row, g, nb.t[(size_t)row * nb.cap + q], out, split ? parts : nullptr,
                  *reinterpret_cast<const FluxTable*>(fbuf), coeff, phase);
        if (split) {
            double* Ys = nb.ys + ((size_t)row * nb.cap + q) * kNodeSym;
            double* Ya = nb.ya + ((size_t)row * nb.cap + q) * kNodeAsym;
            for (int f = 0; f < kNodeSym; ++f) Ys[f] = parts[f];
            for (int f = 0; f < kNodeAsym; ++f) Ya[f] = parts[kNodeSym + f];
            nb.p[2 * ((size_t)row * nb.cap + q)] = phase[0];
            nb.p[2 * ((size_t)row * nb.cap + q) + 1] = phase[1];
        } else {
            double* Y = nb.y + ((size_t)row * nb.cap + q) * kNodeFun;
            for (int f = 0; f < kNodeFun; ++f) Y[f] = out[f];
        }
    }
}

// warp per row: lane f < kNodeFun solves the not-a-knot spline of function f (as build_spline);
// all lanes compute the same elimination factors, lane 0 keeps them in nb.c.
__global__ void __launch_bounds__(128) node_spline_kernel(int n, MergerBuffers mb, NodeBuffers nb) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 4 + w;
    if (row >= n || mb.rows[row].status) return;
    const int N = nb.count[row];
    if (N < 4) return;
    const double* T = nb.t + (size_t)row * nb.cap;
    double* Cs = nb.c + (size_t)row * nb.cap;
    const int f = min(lane, kNodeFun - 1);
    // node r of function f at [r kNodeFun + f]
    const double* Y0 = nb.y + (size_t)row * kNodeFun * nb.cap + f;
    double* M0 = nb.M + (size_t)row * kNodeFun * nb.cap + f;
    auto Y = [&](int r) { return Y0[(size_t)r * kNodeFun]; };
    auto M = [&](int r) -> double& { return M0[(size_t)r * kNodeFun]; };
    const bool act = lane < kNodeFun;
    const int m = N - 2;
    const double hm1 = T[N - 2] - T[N - 3], hm = T[N - 1] - T[N - 2];
    // The two sweeps are recurrences, but what they read is not: the values of kChunk nodes are
    // read first and the recurrence then runs on registers, so the waits for the loads of a chunk
    // are at the same time. (With one load in each step the kernel was in a wait for memory for 87%
    // of its time.) The arithmetic and its order do not change.
    constexpr int kChunk = 8;
    double cprev = 0.0, dprev = 0.0;
    for (int r0 = 1; r0 <= m; r0 += kChunk) {
        double tv[kChunk + 2], yv[kChunk + 2];
#pragma unroll
        for (int j = 0; j < kChunk + 2; ++j) {
            const int i = min(r0 - 1 + j, N - 1);
            tv[j] = T[i];
            yv[j] = Y(i);
        }
#pragma unroll
        for (int j = 0; j < kChunk; ++j) {
            const int r = r0 + j;
            if (r > m) continue;
            const double h0 = tv[j + 1] - tv[j], h1 = tv[j + 2] - tv[j + 1];
            double a = h0, bd = 2.0 * (h0 + h1), c = h1;
            const double rhs = 6.0 * ((yv[j + 2] - yv[j + 1]) / h1 - (yv[j + 1] - yv[j]) / h0);
            if (r == 1) {
                bd += h0 * (h0 + h1) / h1;
                c -= h0 * h0 / h1;
                a = 0.0;
            }
            if (r == m) {
                bd += hm * (hm + hm1) / hm1;
                a -= hm * hm / hm1;
                c = 0.0;
            }
            const double den = bd - a * cprev;
            cprev = c / den;
            dprev = (rhs - a * dprev) / den;
            if (lane == 0) Cs[r] = cprev;
            if (act) M(r) = dprev;
        }
    }
    __syncwarp();
    if (!act) return;
    double next = M(m);
    for (int r0 = m - 1; r0 >= 1; r0 -= kChunk) {
        double mv[kChunk], cv[kChunk];
#pragma unroll
        for (int j = 0; j < kChunk; ++j) {
            const int r = max(r0 - j, 1);
            mv[j] = M(r);
            cv[j] = Cs[r];
        }
#pragma unroll
        for (int j = 0; j < kChunk; ++j) {
            const int r = r0 - j;
            if (r < 1) continue;
            next = mv[j] - cv[j] * next;
            M(r) = next;
        }
    }
    const double h0 = T[1] - T[0], h1 = T[2] - T[1];
    M(0) = ((h0 + h1) * M(1) - h0 * M(2)) / h1;
    M(N - 1) = ((hm1 + hm) * M(N - 2) - hm * M(N - 3)) / hm1;
}

// The samples of the waveform of a row: thread = sample (strided). Before the attachment, the 19 splines of the
// nodes and the orbital phase from the dynamics; after it, the merger and ringdown of each mode.
SEOB_DEV void wave_samples(int row, DynBuffers b, MergerBuffers mb, NodeBuffers nb, const MergerRow& g, int start,
                           int stride, double2* samples) {
    const DynRow& d = b.rows[row];
    const double nu = d.pn.nu;
    const int N = nb.count[row];
    const double* T = nb.t + (size_t)row * nb.cap;
    const double* Yr = nb.y + (size_t)row * kNodeFun * nb.cap;
    const double* Mr = nb.M + (size_t)row * kNodeFun * nb.cap;
    for (int k = start; k < g.n_total; k += stride) {
        const double t = k * g.dt;
        double2* hout = samples + k;
        double* aout = mb.amp ? mb.amp + (size_t)row * mb.samples + k : nullptr;  // only where a peak is wanted
        if (k <= g.idx_match) {
            int lo = 0, hi = N - 2;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (T[mid] <= t) lo = mid;
                else hi = mid - 1;
            }
            const double h = T[lo + 1] - T[lo], bb = (t - T[lo]) / h;
            const double a = (T[lo + 1] - t) / h;
            const double ca = (a * a * a - a) * h * h / 6.0, cb = (bb * bb * bb - bb) * h * h / 6.0;
            double F[kNodeFun];
#pragma unroll
            for (int f = 0; f < kNodeFun; ++f) {
                const double* Y = Yr + (size_t)lo * kNodeFun + f;
                const double* M = Mr + (size_t)lo * kNodeFun + f;
                F[f] = a * Y[0] + bb * Y[kNodeFun] + ca * M[0] + cb * M[kNodeFun];
            }
            double y[4], om;
            base_at(b, mb, row, g, t, y, &om);
            const cplx c1 = expi(-(y[1] - g.phi_shift));
            const cplx c2 = c1 * c1, c3 = c2 * c1, c4 = c3 * c1;
            const cplx hp = cplx(F[0], F[1]) * c1 + cplx(F[2], F[3]) * c2 + cplx(F[4], F[5]) * c3
                            + cplx(F[6], F[7]) * c4 + cplx(F[8], F[9]) * conj(c1) + cplx(F[10], F[11]) * conj(c2)
                            + cplx(F[12], F[13]) * conj(c3) + cplx(F[14], F[15]) * conj(c4);
            const cplx cc2 = conj(c2);
            const double a2 = F[16] + F[17] * cc2.re - F[18] * cc2.im;
            *hout = make_double2(hp.re, hp.im);
            if (aout) *aout = sqrt(fmax(a2, 0.0));
            continue;
        }
        if (k >= g.idx_match + 1 + g.n_ring) {
            *hout = make_double2(0.0, 0.0);
            if (aout) *aout = 0.0;
            continue;
        }
        // merger-ringdown
        const double tau = t - g.t_attach;
        cplx h[kSym], ha[3];
        for (int i = 0; i < kSym; ++i) h[i] = mr_eval(g.mr[i], tau, nu);
        h[3] = g.mix_zero[0] ? cplx(0.0, 0.0) : h[0] * g.mix_c[0][0] + mr_eval(g.mix[0], tau, nu) * g.mix_c[0][1];
        h[5] = g.mix_zero[1] ? cplx(0.0, 0.0) : h[2] * g.mix_c[1][0] + mr_eval(g.mix[1], tau, nu) * g.mix_c[1][1];
        for (int i = 0; i < 3; ++i) ha[i] = mr_eval(g.amr[i], tau, nu);
        const quat qj = quat_from_euler(g.euler_att[0] + tau * g.prec_rate, g.euler_att[1],
                                        g.euler_att[2] - cos(g.euler_att[1]) * tau * g.prec_rate);
        cplx H[12];
        for (int i = 0; i < kSym; ++i) {
            const int l = kSymL[i], m = kSymM[i];
            const double sl = (l & 1) ? -1.0 : 1.0;
            cplx a(0.0, 0.0);
            if (l == m) a = ha[l - 2];
            H[i] = h[i] + a;
            H[6 + i] = conj(h[i]) * sl - conj(a) * sl;
        }
        double a2 = 0.0;
        for (int i = 0; i < 12; ++i) a2 += norm2(H[i]);
        const quat qt = qmul(qconj(qj), g.q_obs2);
        double al, be, ga;
        euler_from_quat(qt, &al, &be, &ga);
        cplx Y[12];
        swsh12(be, al, Y);
        cplx hp(0.0, 0.0);
        for (int i = 0; i < 12; ++i) hp += Y[i] * H[i];
        hp = hp * expi(2.0 * ga);
        *hout = make_double2(hp.re, hp.im);
        if (aout) *aout = sqrt(a2);
    }
}

// grid (16, rows), 256 threads: thread = output sample (strided).
__global__ void __launch_bounds__(256) wave_kernel(int n, DynBuffers b, MergerBuffers mb, NodeBuffers nb) {
    const int row = blockIdx.y;
    if (row >= n) return;
    __shared__ __align__(16) double gbuf[(sizeof(MergerRow) + 7) / 8];
    {
        const double* src = reinterpret_cast<const double*>(&mb.rows[row]);
        for (int i = threadIdx.x; i < (int)((sizeof(MergerRow) + 7) / 8); i += blockDim.x) gbuf[i] = src[i];
    }
    __syncthreads();
    const MergerRow& g = *reinterpret_cast<const MergerRow*>(gbuf);
    if (g.status) return;
    wave_samples(row, b, mb, nb, g, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x,
                 mb.hpc + (size_t)row * mb.samples);
}

}  // namespace gwsl::seobnr
