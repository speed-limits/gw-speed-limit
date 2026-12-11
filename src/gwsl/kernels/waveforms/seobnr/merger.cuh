// SEOBNRv5PHM merger stage (pySEOBNR 0.3.5 models/SEOBNRv5HM.py, SEOBNRv5PHM_opt._evaluate_model,
// with antisymmetric modes and polarizations_from_coprec). The synthesis of the samples is in
// synthesis.cuh.
//
// merger_kernel (warp per row): the scalars of the attachment. t_ref and the phase shift; r = 10 M, the Kerr ISCO,
// NR_deltaT, t_attach; remnant and QNMs; the J frame and the minimal-rotation twist hg(v) on every PN segment; special
// coefficients; NQC, merger-ringdown and antisymmetric-mode parameters. Values and time
// derivatives at t_attach come from local 32-node Chebyshev fits (lane = node) of the exact
// modes, in place of pySEOBNR's splines of its 0.1 M fine grid.
//
// The rotation is exact in v = omega^(1/3): J2P(v) = sqrt(-b z) exp(z hg(v)) with b = LN in
// the J frame and hg' = (b_x b_y' - b_y b_x') / (2 (1 + b_z)), integrated as Chebyshev series on
// the PN segments. pySEOBNR builds the same minimal rotation numerically on its dynamics grid.
#pragma once

#include "waveforms/seobnr/dynamics.cuh"
#include "waveforms/seobnr/modes.cuh"

namespace gwsl::seobnr {

// The samples of a series, which is also the samples of the segment of the data. A row with more has no waveform.
constexpr int kSampCap = 8192;

struct ExtRow {  // the parameters the merger stage adds to PhysRow
    double distance, inclination, phi_ref;
    double t_attach_force;  // test only: > 0 replaces t_attach (the reference's value)
};

struct MergerRow {
    int status, idx_match, n_total, n_ring, skip_special, mix_zero[2], asym_flag[3];
    double M, dt, t_end, t_ref, phi_shift, omega_ref, t_r10, r_isco, t_isco, nr_deltat, t_attach;
    double omega_attach, v_attach, chi1_att, chi2_att, mf, af, sign_af, prec_rate, qnm_rot;
    quat q_i2j, q_shift, q_obs2;  // q_obs2 = conj(q_i2j) from_euler(phiref, inclination, 0)
    vec3 e1J, e2J, e3J, Jhat, Lhat;
    double euler_att[3];
    double special[2];
    double nqc[kSym][5];
    ModeMR mr[kSym];
    ModeMR mix[2];     // the spheroidal (l, m) parts of (3,2) and (4,3)
    cplx mix_c[2][2];  // factors of [mixed mode][(m,m) MR, spheroidal (l,m) MR]
    double b6, asym_b1[3];
    ModeMR amr[3];
    double asym_fit[12];  // S_n, S_lamb, Sigma_n, Sigma_lamb, chi1L, chi2L, chi_eff, chi_a, amp22, w22, w33, w44
    double att[kSym][4];  // attachment of the NQC-corrected modes: amp, damp, phase, omega
    double t_peak;
    // The reference phase of the fits of the antisymmetric modes: the orbital phase of their spin
    // projections has this added (the phase-marginal likelihood makes the fits at its best phase).
    double asym_base;
    // The times of the grid of the antisymmetric fits near the attachment (fit_asym_grid), their
    // count and the index of the time nearest to the attachment. 0: no grid yet.
    int asym_n, asym_ia;
    double asym_t[25];
};

struct MergerBuffers {
    MergerRow* rows;
    ExtRow* ext;
    double* hg;    // [n][kSpinKnots][2]: the twist of the frame and its slope in rho at the knots of the spin table
    double2* hpc;  // [n][kSampCap]
    double* amp;   // [n][kSampCap]
};

// ---------------------------------------------------------------- the state at time t
struct Sample {
    double r, phi, pr, pphi, H, omega, omega_circ;
    double mode_chi1, mode_chi2;
    PnState pn;
    double hg;
};

// The state of the spins and the twist of the frame (hg) at v, the cube root of the orbital frequency.
SEOB_DEV PnState pn_hg_at(const DynBuffers& b, const MergerBuffers& mb, int row, double v, double* hg) {
    const SpinPlace p = spin_place(b.spins.grid[row], v);
    if (hg) {
        const double* knot = mb.hg + ((size_t)row * kSpinKnots + p.knot) * 2;
        double sum = 0.0;
#pragma unroll
        for (int k = 0; k < 4; ++k) sum = fma((double)p.w[k], knot[2 * k], fma((double)p.u[k], knot[2 * k + 1], sum));
        *hg = sum;
    }
    return spin_at(p, b.spins.y + (size_t)row * kSpinKnots * kSpinWords, b.rows[row].pn, v);
}

// r, phi, prst, pphi and an orbital frequency at t, from the knots of the orbit: the splines of the four state
// variables and the saved frequency.
// Tode: a copy of the knot times (a caller with many times for one row keeps them in shared memory, so the
// searches do not read global memory).
SEOB_DEV void base_at(const DynBuffers& b, const MergerBuffers& mb, int row, const MergerRow& g, double t, double* y,
                      double* om, double* H = nullptr, double* circ = nullptr, double* mode_chi1 = nullptr,
                      double* mode_chi2 = nullptr, const double* Tode = nullptr) {
    const double* nodes = b.ode + (size_t)row * kOdeCap * kOdeNode;
    const int cnt = b.ode_count[row];
    int lo = 0, hi = cnt - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if ((Tode ? Tode[mid] : nodes[(size_t)mid * kOdeNode]) <= t) lo = mid;
        else hi = mid - 1;
    }
    const double* nd = nodes + (size_t)lo * kOdeNode;
    const double h = nd[1], th = (t - nd[0]) / h;
    for (int i = 0; i < 4; ++i) y[i] = dense_eval(nd[2 + i], nd + 6 + 4 * i, th);
    *om = saved_omega_at(nd, th);
    if (H) *H = saved_right_at(nd[22], nd + 29, th);
    if (circ) *circ = saved_right_at(nd[24], nd + 32, th);
    const double* M = b.spin_moments + (size_t)row * 2 * kSpinMomentStride;
    if (mode_chi1) *mode_chi1 = mode_spin_at(nd, lo, cnt, 0, M, th);
    if (mode_chi2) *mode_chi2 = mode_spin_at(nd, lo, cnt, 1, M + kSpinMomentStride, th);
}

// The orbital frequency is interpolated together with the accepted trajectory.
// It determines both the spin state and the twist at this sample.
SEOB_DEV SEOB_BIG Sample sample_at(const DynBuffers& b, const MergerBuffers& mb, int row, const MergerRow& g,
                                   double t) {
    Sample s;
    double y[4];
    base_at(b, mb, row, g, t, y, &s.omega, &s.H, &s.omega_circ, &s.mode_chi1, &s.mode_chi2);
    s.r = y[0];
    s.phi = y[1] - g.phi_shift;
    s.pr = y[2];
    s.pphi = y[3];
    s.pn = pn_hg_at(b, mb, row, cbrt(s.omega), &s.hg);
    return s;
}

// Choose the hemisphere containing LN at the spin reference frequency (the
// inertial z axis). This keeps the minimal-rotation chart regular for a
// retrograde system with LN exactly opposite its final angular momentum.
SEOB_HD quat orbital_frame(const MergerRow& g, const vec3& axis, double hg) {
    if (g.e3J.z >= 0.0) return j2p_quat(axis, hg);
    const vec3 south{-axis.x, axis.y, -axis.z};  // inverse Ry(pi) applied to axis
    return qmul(quat{0.0, 0.0, 1.0, 0.0}, j2p_quat(south, hg));
}
// pySEOBNR eob/utils/utils_precession_opt.py: inspiral_merger_quaternion_angles, with minimal_quat
// J2P at the sample's frequency (with the reference shift).
SEOB_HD quat j2p_at(const MergerRow& g, const PnState& pn, double hg) {
    const vec3 bJ{dot3(pn.LNhat, g.e1J), dot3(pn.LNhat, g.e2J), dot3(pn.LNhat, g.e3J)};
    return qmul(orbital_frame(g, bJ, hg), g.q_shift);
}

// pySEOBNR eob/waveform/compute_antisymmetric.py: get_all_dynamics
// The antisymmetric projections of get_all_dynamics at one instant. symmetric_only: none, which leaves every
// antisymmetric term zero, as for a binary whose spins are along the axis of the orbit.
SEOB_HD AsymProj asym_proj(const MergerRow& g, const PnState& pn, double phi, double m1, double m2, quat q_j2p,
                           double* S1l, double* S2l, bool symmetric_only) {
    const quat q_copr = qmul(g.q_i2j, q_j2p);
    const vec3 LN = pn.LNhat;
    const double c = cos(0.5 * phi), s = sin(0.5 * phi);
    const quat Q = qmul(quat{c, LN.x * s, LN.y * s, LN.z * s}, q_copr);
    const vec3 nh = qrot(Q, vec3{1.0, 0.0, 0.0});
    const vec3 lam = cross3(LN, nh);
    const vec3 Sig = m2 * pn.chi2 - m1 * pn.chi1, S1 = m1 * m1 * pn.chi1, S2 = m2 * m2 * pn.chi2, S = S1 + S2;
    AsymProj p;
    p.Sigma_n = dot3(Sig, nh);
    p.Sigma_l = dot3(Sig, lam);
    p.S_n = dot3(S, nh);
    p.S_l = dot3(S, lam);
    if (S1l) *S1l = dot3(S1, LN);
    if (S2l) *S2l = dot3(S2, LN);
    if (symmetric_only) p = AsymProj{0.0, 0.0, 0.0, 0.0};
    return p;
}

// ---------------------------------------------------------------- the twist of the frame (warp)
// The frame that follows the axis of the orbit without turning about it has a twist hg about that axis, zero at
// the reference frequency of the spins. Its slope in rho comes from the axis and the slope of the axis in the frame
// of the final angular momentum (the rows e1J, e2J, e3J of g).
SEOB_DEV double twist_slope(const MergerRow& g, const vec3& axis, const vec3& axis_slope) {
    const double length = norm3(axis);
    const vec3 unit = axis / length, turn = (axis_slope - dot3(unit, axis_slope) * unit) / length;
    const double bx = dot3(unit, g.e1J), by = dot3(unit, g.e2J), bz = dot3(unit, g.e3J);
    const double dbx = dot3(turn, g.e1J), dby = dot3(turn, g.e2J);
    const double pole = g.e3J.z >= 0.0 ? 1.0 : -1.0;
    return pole * (bx * dby - by * dbx) / (2.0 * (1.0 + pole * bz));
}
// hg and its slope at the knots of the spin table of the row: the integral of the slope from the reference knot,
// three Gauss points to a step of the table, a lane a point. scratch [kSpinKnots]: of the warp.
SEOB_DEV void build_hg(const DynBuffers& b, const MergerBuffers& mb, int row, const MergerRow& g, double* scratch) {
    const int lane = threadIdx.x & 31;
    const SpinGrid grid = b.spins.grid[row];
    const SpinReal* y = b.spins.y + (size_t)row * kSpinKnots * kSpinWords;
    double* out = mb.hg + (size_t)row * kSpinKnots * 2;
    constexpr double kGaussAt[3] = {0.11270166537925831, 0.5, 0.88729833462074169};
    constexpr double kGaussWeight[3] = {5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0};
    auto rho_of = [&](double place) {
        return place >= kSpinDown ? grid.rho_ref - (place - kSpinDown) * grid.step_up
                                  : grid.rho_ref + (kSpinDown - place) * grid.step_down;
    };
    // the slope at each knot, and the integral over each step (a step and its three points on one lane)
    for (int k = grid.first + lane; k <= grid.last; k += 32) {
        const SpinReal* knot = y + (size_t)k * kSpinWords;
        out[2 * k + 1] = twist_slope(g, vec3{knot[0], knot[1], knot[2]}, vec3{knot[9], knot[10], knot[11]});
        double sum = 0.0;
        if (k < grid.last) {
            const double step = k >= kSpinDown ? -grid.step_up : -grid.step_down;  // of rho, towards the merger
#pragma unroll
            for (int point = 0; point < 3; ++point) {
                const double rho = rho_of(k + kGaussAt[point]);
                vec3 axis, slope;
                spin_axis(spin_place(grid, 1.0 / sqrt(rho)), y, &axis, &slope);
                sum = fma(kGaussWeight[point], twist_slope(g, axis, slope), sum);
            }
            sum *= step;
        }
        scratch[k] = sum;
    }
    __syncwarp();
    if (lane == 0) {
        out[2 * kSpinDown] = 0.0;
        double value = 0.0;
        for (int k = kSpinDown; k < grid.last; ++k) out[2 * (k + 1)] = value += scratch[k];
        value = 0.0;
        for (int k = kSpinDown - 1; k >= grid.first; --k) out[2 * k] = value -= scratch[k];
    }
    __syncwarp();
}

// ---------------------------------------------------------------- local fits (warp)
// pySEOBNR eob/waveform/compute_hlms.py: compute_IMR_modes (N_interp = 5) and NQC_correction.
// pySEOBNR fits values and derivatives at the attachment with not-a-knot cubic splines
// on up to ten fine-dynamics samples spaced by 0.1 M.
SEOB_DEV void store_attachment_samples(double* fit, const double* f, int ns) {
    const int lane = threadIdx.x & 31;
    for (int s = 0; s < ns; ++s) fit[s * 33 + lane] = f[s];
    __syncwarp();
}

SEOB_HD void attachment_spline(const double* y, int n, double x, double* val, double* d1, double* d2) {
    double upper[10], m[10];
    // m is the second derivative in units of one 0.1 M step. The not-a-knot
    // condition eliminates the outermost unknown from each end equation.
    for (int i = 1; i < n - 1; ++i) {
        const double rhs = 6.0 * ((y[i + 1] - y[i]) - (y[i] - y[i - 1]));
        if (i == 1 || i == n - 2) {
            upper[i] = 0.0;
            m[i] = rhs / 6.0;
        } else {
            upper[i] = 1.0 / (4.0 - upper[i - 1]);
            m[i] = (rhs - m[i - 1]) * upper[i];
        }
    }
    for (int i = n - 3; i >= 1; --i) m[i] -= upper[i] * m[i + 1];
    m[0] = 2.0 * m[1] - m[2];
    m[n - 1] = 2.0 * m[n - 2] - m[n - 3];
    const int j = min(max((int)floor(x), 0), n - 2);
    const double b = x - j, a = 1.0 - b;
    *val = a * y[j] + b * y[j + 1] + ((a * a * a - a) * m[j] + (b * b * b - b) * m[j + 1]) / 6.0;
    *d1 = 10.0 * (y[j + 1] - y[j] + ((1.0 - 3.0 * a * a) * m[j] + (3.0 * b * b - 1.0) * m[j + 1]) / 6.0);
    *d2 = 100.0 * (a * m[j] + b * m[j + 1]);
}

// unwrap a phase across the warp relative to lane 16
SEOB_DEV double unwrap_lane(double ph) {
    const double c = __shfl_sync(0xffffffffu, ph, 16);
    return c + remainder(ph - c, 2.0 * kPi);
}

// Native cubic through the uneven 32-samples/orbit knots. FITPACK's default uses
// not-a-knot ends; the mode phase must be unwrapped before its derivative is taken.
SEOB_DEV SEOB_BIG void asym_spline(const double* t, const double* y, int n, double x, double& value, double& deriv) {
    double M[32], upper[32];
    for (int i = 1; i < n - 1; ++i) {
        const double a = t[i] - t[i - 1], b = t[i + 1] - t[i];
        double l = a, d = 2 * (a + b), u = b;
        if (i == 1) {
            d += a * (a + b) / b;
            u -= a * a / b;
            l = 0;
        }
        if (i == n - 2) {
            d += b * (a + b) / a;
            l -= b * b / a;
            u = 0;
        }
        const double rhs = 6 * ((y[i + 1] - y[i]) / b - (y[i] - y[i - 1]) / a);
        const double inv = 1 / (d - (i == 1 ? 0.0 : l * upper[i - 1]));
        upper[i] = u * inv;
        M[i] = (rhs - (i == 1 ? 0.0 : l * M[i - 1])) * inv;
    }
    for (int i = n - 3; i >= 1; --i) M[i] -= upper[i] * M[i + 1];
    M[0] = M[1] + (t[1] - t[0]) / (t[2] - t[1]) * (M[1] - M[2]);
    M[n - 1] = M[n - 2] + (t[n - 1] - t[n - 2]) / (t[n - 2] - t[n - 3]) * (M[n - 2] - M[n - 3]);
    int j = 0;
    while (j < n - 2 && t[j + 1] < x) ++j;
    const double h = t[j + 1] - t[j], b = (x - t[j]) / h, a = 1 - b;
    value = a * y[j] + b * y[j + 1] + ((a * a * a - a) * M[j] + (b * b * b - b) * M[j + 1]) * h * h / 6;
    deriv = (y[j + 1] - y[j]) / h + ((1 - 3 * a * a) * M[j] + (3 * b * b - 1) * M[j + 1]) * h / 6;
}

// pySEOBNR eob/waveform/compute_antisymmetric.py: compute_time_for_asym.
// The release advances two grid points at each orbital frequency. March along
// the interpolated orbital phase, keeping a small ring around the attachment: the times of the last grid points go
// to ring [32] (the point i at ring [i & 31]), with the index of the point nearest to the attachment and of the last
// one (-1 where the march fails). A chain of float64 work on one thread, with what the kernel gives it in slot.
constexpr int kMarchSlot = 6;  // wanted, t_end, t_attach, nearest, last, the row is live
SEOB_DEV void asym_march(const double* nodes, int cnt, const double* slot, double* ring, int* nearest_out,
                         int* last_out) {
    const double t_end = slot[1], t_attach = slot[2];
    int nearest = 0, last = 0;
    double t = 0, best = fabs(t_attach);
    ring[0] = 0;
    int io = 0;
    while (t < t_end && last - nearest < 14) {
        while (io + 1 < cnt && nodes[(size_t)(io + 1) * kOdeNode] < t) ++io;
        const double* nd = nodes + (size_t)io * kOdeNode;
        const double om = dense_deriv(nd + 10, (t - nd[0]) / nd[1], nd[1]);
        const double dt = (2 * kPi / 32) / om;
        if (!(dt > 0.0) || !isfinite(dt) || !(t + dt > t)) {
            last = -1;
            break;
        }
        for (int j = 1; j <= 2; ++j) {
            const double tj = t + j * dt;
            if (tj >= t_end) break;
            ring[(++last) & 31] = tj;
            const double dist = fabs(tj - t_attach);
            if (dist < best) {
                best = dist;
                nearest = last;
            }
        }
        t += 2 * dt;
    }
    *nearest_out = nearest;
    *last_out = last;
}

// The fits of the antisymmetric modes on the grid of the march. slot: the march of the row (merger_kernel).
SEOB_DEV SEOB_BIG bool fit_asym_grid(const DynBuffers& b, const MergerBuffers& mb, int row, MergerRow& g, double nu,
                                     double m1, double m2, const double* ivs_w, double* fit, double (*out)[4],
                                     const double* slot) {
    const int lane = threadIdx.x & 31;
    if (!g.asym_flag[0] && !g.asym_flag[1] && !g.asym_flag[2]) return false;
    // The march gives the times of the grid near the attachment. It does not depend on the phase
    // of the fits, so the second call for a row (resume) takes the times that the first call left
    // in the row.
    int n, ia;
    double tj;
    if (g.asym_n > 0) {
        n = g.asym_n;
        ia = g.asym_ia;
        tj = g.asym_t[min(lane, n - 1)];
    } else {
        const int nearest = (int)slot[3], last = (int)slot[4];
        if (last < 3) return false;  // FITPACK cubic needs four distinct knots
        const int start = max(0, nearest - 12), stop = min(last, nearest + 12);
        n = stop - start + 1;
        ia = nearest - start;
        tj = fit[(start + min(lane, n - 1)) & 31];
        if (lane == 0) {
            g.asym_n = n;
            g.asym_ia = ia;
            for (int j = 0; j < n; ++j) g.asym_t[j] = fit[(start + j) & 31];
        }
        __syncwarp();
    }
    double *T = fit, *phi = fit + 33, *v = fit + 2 * 33, *p1 = fit + 3 * 33;
    const Sample sj = sample_at(b, mb, row, g, tj);
    if (lane < n) {
        T[lane] = tj;
        phi[lane] = sj.phi;
        p1[lane] = sj.pr / (sj.r * sj.omega);
    }
    __syncwarp();
    double unused, om;
    asym_spline(T, phi, n, tj, unused, om);
    const double vel = cbrt(om);
    const quat qj = j2p_at(g, sj.pn, sj.hg);
    const AsymProj pr =
        asym_proj(g, sj.pn, sj.phi + g.asym_base, m1, m2, qj, nullptr, nullptr, b.rows[row].symmetric_only);
    cplx ha[3];
    asym_pn(vel, sj.phi + g.asym_base, nu, m1 - m2, pr, ha);
    if (lane < n) {
        v[lane] = vel;
        for (int k = 0; k < 3; ++k) {
            fit[(4 + k) * 33 + lane] = cabs_(ha[k]);
            fit[(7 + k) * 33 + lane] = carg_(ha[k]);
        }
    }
    __syncwarp();
    // The frequency and b6 use the clipped time. Ringdown uses t_attach itself.
    const double tc = fmin(g.t_attach, T[n - 1]);
    const int kl = max(0, ia - 10), lo = max(0, ia - 5);
    const int window = min(n, ia + 5) - lo;
    if (n - kl < 4 || window < 4) return false;
    if (!__all_sync(0xffffffffu, isfinite(vel) && vel > 0.0)) return false;
    if (g.asym_flag[0]) {
        double value = 0.0;
        if (lane < 2) {
            const double* values = lane == 0 ? fit + 4 * 33 : v;
            asym_spline(T + kl, values + kl, n - kl, tc, value, unused);
        }
        const double known = __shfl_sync(0xffffffffu, value, 0);
        const double va = __shfl_sync(0xffffffffu, value, 1);
        if (known > 0.0 && va > 0.0) g.b6 = (nu * g.asym_fit[8] - known) / (known * pow(va, 6));
        if (lane < n) {
            const double factor = 1.0 + g.b6 * pow(vel, 6);
            fit[4 * 33 + lane] *= fabs(factor);
            if (factor < 0.0) fit[7 * 33 + lane] += kPi;
        }
    }
    __syncwarp();
    if (lane < 3) {
        double* phase = fit + (7 + lane) * 33;
        for (int j = 1; j < n; ++j) phase[j] = phase[j - 1] + remainder(phase[j] - phase[j - 1], 2 * kPi);
    }
    __syncwarp();
    // Each of these splines has independent data and the same ten-node window.
    // Assign one to each lane, sharing the single slope of pr/(r*omega).
    double d_raw = 0.0, amp = 0.0, d_amp = 0.0;
    if (lane < 4) {
        const double* values = lane == 3 ? p1 : fit + (7 + lane) * 33;
        asym_spline(T + lo, values + lo, window, tc, unused, d_raw);
    } else if (lane < 7) {
        asym_spline(T + lo, fit + lane * 33 + lo, window, g.t_attach, amp, d_amp);
    }
    const double dp = __shfl_sync(0xffffffffu, d_raw, 3);
    for (int k = 0; k < 3; ++k) {
        const double raw_omega = __shfl_sync(0xffffffffu, d_raw, k);
        g.asym_b1[k] = g.asym_flag[k] && dp != 0.0 ? (ivs_w[k] - fabs(raw_omega)) / (-dp) : 0.0;
        if (lane < n) fit[(7 + k) * 33 + lane] += g.asym_b1[k] * p1[lane];
        out[k][0] = __shfl_sync(0xffffffffu, amp, k + 4);
        out[k][1] = __shfl_sync(0xffffffffu, d_amp, k + 4);
    }
    __syncwarp();
    double phase_at = 0.0, d_phase = 0.0;
    if (lane < 3) {
        double* phase = fit + (7 + lane) * 33;
        for (int j = 1; j < n; ++j) phase[j] = phase[j - 1] + remainder(phase[j] - phase[j - 1], 2 * kPi);
        asym_spline(T + lo, phase + lo, window, g.t_attach, phase_at, d_phase);
    }
    for (int k = 0; k < 3; ++k) {
        out[k][2] = __shfl_sync(0xffffffffu, phase_at, k);
        out[k][3] = __shfl_sync(0xffffffffu, d_phase, k);
    }
    return true;
}

// pySEOBNR eob/utils/utils_precession_opt.py: interpolate_quats.
// Shoemake spherical cubic interpolation of the reference frame. The release
// interpolates the frame on its dynamics times, even when omega_ref is known.
// The frame of the orbit where the spins are given: at the reference frequency, or at the start of the orbit where
// the two are the same frequency.
SEOB_DEV quat reference_frame(const DynBuffers& b, const MergerBuffers& mb, int row, const MergerRow& g) {
    double omega = g.omega_ref;
    if (g.t_ref < 0.0) {
        double y[4];
        base_at(b, mb, row, g, 0.0, y, &omega);
    }
    double twist;
    const PnState s = pn_hg_at(b, mb, row, cbrt(omega), &twist);
    const vec3 axis = s.LNhat / norm3(s.LNhat);
    return orbital_frame(g, vec3{dot3(axis, g.e1J), dot3(axis, g.e2J), dot3(axis, g.e3J)}, twist);
}

// ---------------------------------------------------------------- merger kernel (warp per row)
// one row (one warp) of merger_kernel: its fits and the slot of its march
constexpr size_t kMergerRowSmem = (32 * 33 + kMarchSlot) * sizeof(double);
// The rows of a block. With every warp of an SM in one block the warps run the same code at the
// same time, so they share the instructions that the SM fetches.
constexpr int kMergerRows = 16;

// The time at which r (which 0) or the frequency (which 1) of the orbit takes a value, in the stretch of one knot
// that holds it: the orbit kernel names the knot (orbit.cuh), so nothing is searched. Newton on the polynomial of
// the stretch, from its end. Negative where the stretch does not hold the value.
SEOB_DEV double time_in_knot(const double* nodes, int knot, int which, double target) {
    const double* nd = nodes + (size_t)knot * kOdeNode;
    double th = 1.0, off = 0.0;
    for (int it = 0; it < 12; ++it) {
        const double q = th - 1.0;
        const double value = which == 0 ? dense_eval(nd[2], nd + 6, th) : saved_omega_at(nd, th);
        const double slope = which == 0 ? dense_deriv(nd + 6, th, 1.0) : nd[26] + q * (2.0 * nd[27] + 3.0 * q * nd[28]);
        off = target - value;
        if (fabs(off) <= 1e-14 * fabs(target)) break;
        th = fmin(fmax(th + off / slope, 0.0), 1.0);
    }
    return fabs(off) <= 1e-10 * fabs(target) ? nd[0] + th * nd[1] : -1.0;
}

SEOB_DEV double bisect_time(const DynBuffers& b, const MergerBuffers& mb, int row, const MergerRow& g, int which,
                            double target, double lo, double hi) {
    // which: 0 r (decreasing), 1 base omega (increasing)
    double y[4], om;
    for (int it = 0; it < 200 && hi - lo > 1e-12 * fmax(1.0, fabs(hi)); ++it) {
        const double mid = 0.5 * (lo + hi);
        base_at(b, mb, row, g, mid, y, &om);
        const double f = which == 0 ? target - y[0] : om - target;  // increasing in t
        if (f > 0.0) hi = mid;
        else lo = mid;
    }
    return 0.5 * (lo + hi);
}

// A copy of the row struct (5 KB) between global memory and the stack of one thread. The words go
// in groups of 16: 16 loads, then 16 stores, so the waits for the loads of a group are at the same
// time. (The assignment of the struct made one load and one store at a time: that was 11% of the
// time of the first pass of the kernel and 18% of the second.)
SEOB_DEV void merger_row_copy(MergerRow* to, const MergerRow* from) {
    static_assert(sizeof(MergerRow) % sizeof(double) == 0, "the row struct is a whole count of words");
    constexpr int kWords = sizeof(MergerRow) / sizeof(double), kGroup = 16;
    const double* s = reinterpret_cast<const double*>(from);
    double* d = reinterpret_cast<double*>(to);
    for (int i = 0; i < kWords; i += kGroup) {
        double v[kGroup];
#pragma unroll
        for (int k = 0; k < kGroup; ++k) v[k] = s[min(i + k, kWords - 1)];
#pragma unroll
        for (int k = 0; k < kGroup; ++k)
            if (i + k < kWords) d[i + k] = v[k];
    }
}
__global__ void __launch_bounds__(32 * kMergerRows, 16 / kMergerRows)
    merger_kernel(int n, DynBuffers b, MergerBuffers mb, const PhysRow* phys, const double* asym_base = nullptr) {
    extern __shared__ double msh[];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, rows = blockDim.x >> 5, row = blockIdx.x * rows + w;
    double* slots = msh + (size_t)rows * 32 * 33;  // [rows][kMarchSlot]
    double* slot = slots + kMarchSlot * w;
    if (lane == 0) slot[5] = 0.0;  // a row that leaves here has no march
    if (row >= n) return;
    double* fit = msh + (size_t)w * 32 * 33;
    MergerRow g;
    // Each thread has the row struct on its stack. The second pass takes the row of the first
    // pass (resume, below), so it does not clear the struct first.
    const bool keeps_row = asym_base != nullptr && mb.rows[row].status == 0;
    if (!keeps_row) memset(&g, 0, sizeof(g));
    g.asym_base = asym_base ? asym_base[row] : 0.0;
    const DynRow& d = b.rows[row];
    const double* info = b.ode_info + (size_t)row * 8;
    const int cnt = b.ode_count[row];
    if (d.status || cnt < 2 || info[1] < 0) {
        if (lane == 0) {
            if (keeps_row) memset(&g, 0, sizeof(g));
            g.status = 1;
            mb.rows[row] = g;
        }
        return;
    }
    PhysRow p = phys[row];
    if (p.m1 < p.m2) {
        const double t = p.m1;
        p.m1 = p.m2;
        p.m2 = t;
        for (int k = 0; k < 3; ++k) {
            const double s = p.chi1[k];
            p.chi1[k] = p.chi2[k];
            p.chi2[k] = s;
        }
    }
    const ExtRow ex = mb.ext[row];
    const double nu = d.pn.nu, m1 = d.pn.m1, m2 = d.pn.m2, Mt = p.m1 + p.m2;
    // resume: the row has the result of a call without asym_base. This call makes only the fits of
    // the antisymmetric modes again, at the phase asym_base [row] (the second pass of the
    // phase-marginal likelihood). The other values of the row stay.
    const bool resume = asym_base != nullptr && mb.rows[row].status == 0;
    Sample sa;
    if (!resume) {
        g.M = Mt;
        g.dt = p.dt / (Mt * kMtsunSI);
        // pySEOBNR eob/dynamics/integrate_ode_prec.py: compute_dynamics_prec_opt
        // 2. end of the dynamics: the omega peak in the last step (termination 3), else the stop
        const double* nodes = b.ode + (size_t)row * kOdeCap * kOdeNode;
        const double t_stop = info[0];
        g.t_end = t_stop;
        if ((int)info[1] == 3 && info[3] >= 0.0) {
            g.t_end = info[3];  // the omega peak on the fine steps of the ODE kernel
        } else if ((int)info[1] == 3) {
            const double* nd = nodes + (size_t)(cnt - 1) * kOdeNode;
            double lo = 0.0, hi = 1.0;
            for (int it = 0; it < 100; ++it) {  // ternary search of the saved frequency on the last step
                const double a = lo + (hi - lo) / 3.0, c = hi - (hi - lo) / 3.0;
                if (saved_omega_at(nd, a) < saved_omega_at(nd, c)) lo = a;
                else hi = c;
            }
            g.t_end = nd[0] + 0.5 * (lo + hi) * nd[1];
        }
        // The end stays where the orbit ended (the stop, or the peak of the frequency): a time rounded to a
        // grid that hangs on a knot would jump when the knots move.
        // pySEOBNR models/SEOBNRv5HM.py: SEOBNRv5PHM_opt._evaluate_model (as steps 4 and 5)
        // 3. reference time and phase
        g.omega_ref = d.pn.omega_ref;
        {
            const double f_start = d.omega_start / (kPi * Mt * kMtsunSI);
            double y[4], om;
            if (fabs(p.f_ref - f_start) > 1e-10) {
                g.t_ref = info[6] >= 0.0 ? time_in_knot(nodes, (int)info[6], 1, g.omega_ref) : -1.0;
                if (g.t_ref < 0.0) g.t_ref = bisect_time(b, mb, row, g, 1, g.omega_ref, 0.0, g.t_end);
                base_at(b, mb, row, g, g.t_ref, y, &om);
                g.phi_shift = y[1];
            } else {
                g.t_ref = -1.0;
                g.phi_shift = 0.0;
            }
        }
        // the spins at r = 10 M, then r_ISCO of the remnant (postadiabatic_C.pyx: Kerr_ISCO)
        // 4. r = 10 M: remnant and Kerr ISCO
        {
            double y[4], om;
            base_at(b, mb, row, g, 0.0, y, &om);
            g.t_r10 = y[0] <= 10.0 ? 0.0 : info[4] >= 0.0 ? time_in_knot(nodes, (int)info[4], 0, 10.0) : -1.0;
            if (g.t_r10 < 0.0) g.t_r10 = bisect_time(b, mb, row, g, 0, 10.0, 0.0, g.t_end);
            const Sample s = sample_at(b, mb, row, g, g.t_r10);
            g.r_isco = kerr_isco_radius(s.pn.chi1_LN, s.pn.chi2_LN, m1, m2);
            g.mf = final_mass_uib2016(m1, m2, s.pn.chi1_LN, s.pn.chi2_LN);
            int sg = 1;
            g.af = final_spin_precessing(s.pn.chi1_LN, s.pn.chi2_LN, s.pn.chi1, s.pn.chi2, s.pn.LNhat, m1, m2, &sg);
            g.sign_af = sg;
            base_at(b, mb, row, g, g.t_end, y, &om);
            g.t_isco = g.t_end;
            if (g.r_isco >= y[0]) {
                g.t_isco = info[5] >= 0.0 ? time_in_knot(nodes, (int)info[5], 0, g.r_isco) : -1.0;
                if (g.t_isco < 0.0) g.t_isco = bisect_time(b, mb, row, g, 0, g.r_isco, g.t_r10, g.t_end);
            }
        }
        // t_attach = t_ISCO - NR_deltaT, or the end of the dynamics where that is sooner
        // 5. attachment
        {
            const Sample s = sample_at(b, mb, row, g, g.t_isco);
            const double ap = s.pn.chi1_LN * m1 + s.pn.chi2_LN * m2, am = s.pn.chi1_LN * m1 - s.pn.chi2_LN * m2;
            g.nr_deltat = nr_delta_t(nu, ap, am);
            g.t_attach = fmin(g.t_isco - g.nr_deltat, g.t_end);
            if (ex.t_attach_force > 0.0) g.t_attach = ex.t_attach_force;
            sa = sample_at(b, mb, row, g, g.t_attach);
            g.omega_attach = sa.omega;
            g.v_attach = cbrt(sa.omega);
            g.chi1_att = sa.pn.chi1_LN;
            g.chi2_att = sa.pn.chi2_LN;
            const vec3 Jf = m1 * m1 * sa.pn.chi1 + m2 * m2 * sa.pn.chi2 + sa.pn.Lvec;
            g.Jhat = Jf / norm3(Jf);
            g.Lhat = sa.pn.Lvec / norm3(sa.pn.Lvec);
            j_frame(g.Jhat, &g.e1J, &g.e2J, &g.e3J);
            g.q_i2j = quat_from_columns(g.e1J, g.e2J, g.e3J);
        }
        // 6. the twist hg, the reference rotation and the Euler angles at the attachment
        build_hg(b, mb, row, g, fit);
        {
            const quat qref = reference_frame(b, mb, row, g);
            g.q_shift = qmul(qconj(qref), qconj(g.q_i2j));
            double hga;
            const PnState pa_ = pn_hg_at(b, mb, row, g.v_attach, &hga);
            // sa was sampled in step 5, before this call built mb.hg: its twist was stale (the previous call's row).
            sa.hg = hga;
            euler_from_quat(j2p_at(g, pa_, hga), &g.euler_att[0], &g.euler_att[1], &g.euler_att[2]);
            const cplx w22 = conj(qnm_omega(2, 2, g.af, g.mf)), w21 = conj(qnm_omega(2, 1, g.af, g.mf));
            g.prec_rate = (w22.re - w21.re) * g.sign_af;
            // pySEOBNR models/SEOBNRv5HM.py: qnm_rotation
            g.qnm_rot = (1.0 - fabs(cos(g.euler_att[1]))) * g.prec_rate;
            g.q_obs2 = qmul(qconj(g.q_i2j), quat_from_euler(0.5 * kPi - ex.phi_ref, ex.inclination, 0.0));
        }
    } else {
        merger_row_copy(&g, &mb.rows[row]);
        g.asym_base = asym_base[row];
        sa = sample_at(b, mb, row, g, g.t_attach);
        double hga;
        pn_hg_at(b, mb, row, g.v_attach, &hga);
        sa.hg = hga;
    }
    FluxTable& ft = b.flux[row];
    // the amplitudes of a row with unequal masses, which its modes are summed from (modes.cuh)
    const double* coeff = (m1 - m2) * (m1 - m2) != 0.0 ? b.amplitudes + (size_t)row * kPaAmplitudes : nullptr;
    const double chiA_in = 0.5 * (p.chi1[2] - p.chi2[2]);
    InputValueFitsP ivp = iv_params(m1, m2, g.chi1_att, g.chi2_att);
    // pySEOBNR eob/waveform/waveform.pyx: compute_special_coeffs, with amp_thresholds of models/SEOBNRv5HM.py
    // 7. special coefficients of (2,1) and (4,3) at the attachment (attachment spins)
    if (!resume) {
        g.skip_special = fabs(nu - 0.25) < 1e-14 && fabs(chiA_in) < 1e-14;
        {
            double hs[kFitModes];
            iv_hsign(ivp, hs);
            ModeState ms;
            mode_state(sa.phi, sa.pphi, sa.H, sa.omega, sa.omega_circ, nu, sa.pn.chi1_LN, sa.pn.chi2_LN, ms);
            const int ks[2] = {1, 5};
            for (int j = 0; j < 2; ++j) {
                const int k = ks[j], l = kSymL[k], m = kSymM[k], mi = mode_index(l, m);
                if (g.skip_special) {
                    g.special[j] = 0.0;
                    continue;
                }
                const double hm = cabs_(!coeff   ? eob_mode(ft, k, ms, false)
                                        : j == 0 ? eob_mode_exact<1>(coeff, ft, ms, false)
                                                 : eob_mode_exact<5>(coeff, ft, ms, false));
                const double rho = rho_lm(ft, l, m, ms.vs, ms.vhs[1], ms.mono, false).re;
                const double K = hm / fabs(rho);
                double amp = hs[k];
                const double amp22 = hs[0];
                if (fabs(amp) < 1e-4) amp = fabs(amp);
                const double min_amp = (k == 1) ? 300.0 : 200.0 * nu * (1.0 - 0.8 * chiA_in);
                if (fabs(amp) < amp22 / min_amp) amp = (amp > 0 ? 1.0 : (amp < 0 ? -1.0 : 0.0)) * amp22 / min_amp;
                amp *= nu;
                g.special[j] = (amp / K - rho) / ms.vs[7];
                (void)mi;
            }
            __syncwarp();
            if (lane == 0)
                for (int j = 0; j < 2; ++j) {
                    const int mi = mode_index(kSymL[ks[j]], kSymM[ks[j]]);
                    ft.f_special[mi] = g.special[j];
                    ft.special_power[mi] = g.skip_special ? 0 : 7;
                }
            __syncwarp();
        }
    }
    // pySEOBNR eob/waveform/compute_antisymmetric.py: get_params_for_fit and fits_iv_mrd_antisymmetric
    // 8. antisymmetric fits at the attachment
    double ivs_w[3], mrd[4][3];
    {
        double S1l, S2l;
        const quat qj = j2p_at(g, sa.pn, sa.hg);
        const AsymProj pr = asym_proj(g, sa.pn, sa.phi + g.asym_base, m1, m2, qj, &S1l, &S2l, d.symmetric_only);
        const double q = m1 / m2, chi1L = S1l / (m1 * m1), chi2L = S2l / (m2 * m2);
        const double chi_eff = (q * chi1L + chi2L) / (1.0 + q), chi_a = 0.5 * (chi1L - chi2L);
        const double Sig_in = sqrt(pr.Sigma_n * pr.Sigma_n + pr.Sigma_l * pr.Sigma_l);
        const double S_in = sqrt(pr.S_n * pr.S_n + pr.S_l * pr.S_l);
        const double phS = atan2(pr.S_l, pr.S_n), phSig = atan2(pr.Sigma_l, pr.Sigma_n);
        const double X1[7] = {nu, S_in, Sig_in, chi_eff, chi_a, cos(2.0 * phSig), sin(2.0 * phSig)};
        const double X2[7] = {nu, pr.S_n, pr.S_l, chi_eff, pr.Sigma_n, pr.Sigma_l, chi_a};
        double habs = fabs(SEOB_PREDICT(asym22_habs, X1)) * Sig_in;
        const double wpk = fabs(SEOB_PREDICT(asym22_omega_peak, X2));
        double w22 = SEOB_PREDICT(asym22_omegalm, X1) + wpk;
        const double X4[5] = {nu, chi_eff, chi_a, cos(2.0 * phS), sin(2.0 * phS)};
        double c1 = SEOB_PREDICT(asym22_c1f, X4);
        const double X5[6] = {nu, c1, chi_eff, chi_a, cos(2.0 * phS), sin(2.0 * phS)};
        double c2 = SEOB_PREDICT(asym22_c2f, X5);
        double w33 = SEOB_PREDICT(asym33_omegalm, X1), w44 = SEOB_PREDICT(asym44_omegalm, X1);
        // pySEOBNR eob/waveform/compute_antisymmetric.py: amp22_bounds and the five bounds after it
        habs = fmin(habs, 0.6);
        w22 = fmax(fmin(w22, 0.5), 0.05);
        c1 = fmax(fmin(c1, 0.15), 0.05);
        c2 = fmax(fmin(c2, -0.4), -1.4);
        w33 = fmax(fmin(w33, 0.8), 0.03);
        w44 = fmax(fmin(w44, 1.42), 0.03);
        ivs_w[0] = fabs(w22);
        ivs_w[1] = fabs(w33);
        ivs_w[2] = fabs(w44);
        const MergerRingdownFitsP mp = mr_params(m1, m2, chi1L, chi2L);
        double o[kFitModes];
        mr_c1f(mp, o);
        mrd[0][0] = c1;
        mrd[0][1] = o[2];
        mrd[0][2] = o[4];
        mr_c2f(mp, o);
        mrd[1][0] = c2;
        mrd[1][1] = o[2];
        mrd[1][2] = o[4];
        mr_d1f(mp, o);
        mrd[2][0] = o[0];
        mrd[2][1] = o[2];
        mrd[2][2] = o[4];
        mr_d2f(mp, o);
        mrd[3][0] = o[0];
        mrd[3][1] = o[2];
        mrd[3][2] = o[4];
        const double af[12] = {pr.S_n,  pr.S_l, pr.Sigma_n, pr.Sigma_l, chi1L, chi2L,
                               chi_eff, chi_a,  habs,       w22,        w33,   w44};
        for (int i = 0; i < 12; ++i) g.asym_fit[i] = af[i];
        // pySEOBNR eob/waveform/compute_antisymmetric.py: apply_antisym_factorized_correction, its threshold 1e-8
        // b6 and the flags from the PN amplitudes at the attachment
        cplx ha[3];
        asym_pn(g.v_attach, sa.phi + g.asym_base, nu, m1 - m2, pr, ha);
        for (int k = 0; k < 3; ++k) g.asym_flag[k] = cabs_(ha[k]) >= 1e-8;
        const double known = cabs_(ha[0]);
        g.b6 = g.asym_flag[0] ? (nu * habs - known) / (known * pow(g.v_attach, 6)) : 0.0;
    }
    // pySEOBNR eob/waveform/compute_hlms.py: compute_IMR_modes, the samples around the attachment
    // 9. local fits around the attachment: lane = node
    // Ten times 0.1 M apart with the attachment at the sixth (fewer after it where the orbit ends sooner): the
    // times hang on the attachment, so the fits change smoothly with the row.
    constexpr double fine_step = 0.1;
    const int fit_n = min(10, 6 + max(0, (int)floor((g.t_end - g.t_attach) / fine_step)));
    const double fit_start = g.t_attach - 5 * fine_step;
    const double fit_x = 5.0;
    const double tj = fit_start + min(lane, fit_n - 1) * fine_step;
    const Sample sj = sample_at(b, mb, row, g, tj);
    cplx hj[kSym];
    double f[32];
    for (int i = 0; i < 32; ++i) f[i] = 0.0;
    const double rO = sj.r * sj.omega, q1 = sj.pr * sj.pr / (rO * rO), q2 = q1 / sj.r, q3 = q2 / sqrt(sj.r);
    const double p1 = sj.pr / rO, p2 = p1 * sj.pr * sj.pr;
    if (!resume) {
        ModeState msj;
        mode_state(sj.phi, sj.pphi, sj.H, sj.omega, sj.omega_circ, nu, sj.mode_chi1, sj.mode_chi2, msj);
        eob_modes(coeff, ft, msj, true, hj);
        for (int k = 0; k < kSym; ++k) {
            const double A = cabs_(hj[k]);
            const double ph = unwrap_lane(carg_(hj[k] * expi(kSymM[k] * sj.phi))) - kSymM[k] * sj.phi;
            f[k] = A;
            f[6 + k] = ph;
            f[12 + k] = q1 * A;
            f[18 + k] = q2 * A;
            f[24 + k] = q3 * A;
        }
    }
    f[30] = p1;
    f[31] = p2;
    store_attachment_samples(fit, f, 32);
    double val = 0, d1 = 0, d2 = 0;
    attachment_spline(fit + lane * 33, fit_n, fit_x, &val, &d1, &d2);
    __syncwarp();
    fit[lane * 33 + 0] = val;  // reuse: [s][0..2] = value, d1, d2
    fit[lane * 33 + 1] = d1;
    fit[lane * 33 + 2] = d2;
    __syncwarp();
    // pySEOBNR eob/waveform/compute_hlms.py: NQC_correction
    // NQC solve (lane = mode)
    double hab[kFitModes], hd[kFitModes], hdd[kFitModes], wf[kFitModes], wdf[kFitModes];
    iv_habs(ivp, hab);
    iv_hdot(ivp, hd);
    iv_hdotdot(ivp, hdd);
    iv_omega(ivp, wf);
    iv_omegadot(ivp, wdf);
    if (!resume && lane < kSym) {
        const int k = lane, m = kSymM[k];
        const bool skip =
            (m & 1) && fabs(m1 - m2) < 1e-4
            && ((fabs(g.chi1_att) < 1e-4 && fabs(g.chi2_att) < 1e-4) || fabs(g.chi1_att - g.chi2_att) < 1e-4);
        double c[5] = {0, 0, 0, 0, 0};
        if (!skip) {
            double Q[3][3], rhs[3];
            for (int r = 0; r < 3; ++r) {
                Q[r][0] = fit[(12 + k) * 33 + r];
                Q[r][1] = fit[(18 + k) * 33 + r];
                Q[r][2] = fit[(24 + k) * 33 + r];
            }
            rhs[0] = nu * hab[k] - fit[k * 33 + 0];
            rhs[1] = nu * hd[k] - fit[k * 33 + 1];
            rhs[2] = nu * hdd[k] - fit[k * 33 + 2];
            // Gaussian elimination with partial pivoting
            int piv[3] = {0, 1, 2};
            for (int col = 0; col < 3; ++col) {
                int best = col;
                for (int r = col + 1; r < 3; ++r)
                    if (fabs(Q[piv[r]][col]) > fabs(Q[piv[best]][col])) best = r;
                const int t = piv[col];
                piv[col] = piv[best];
                piv[best] = t;
                for (int r = col + 1; r < 3; ++r) {
                    const double fct = Q[piv[r]][col] / Q[piv[col]][col];
                    for (int cc = col; cc < 3; ++cc) Q[piv[r]][cc] -= fct * Q[piv[col]][cc];
                    rhs[piv[r]] -= fct * rhs[piv[col]];
                }
            }
            double x[3];
            for (int r = 2; r >= 0; --r) {
                double sacc = rhs[piv[r]];
                for (int cc = r + 1; cc < 3; ++cc) sacc -= Q[piv[r]][cc] * x[cc];
                x[r] = sacc / Q[piv[r]][r];
            }
            c[0] = x[0];
            c[1] = x[1];
            c[2] = x[2];
            const double P00 = -fit[30 * 33 + 1], P01 = -fit[31 * 33 + 1], P10 = -fit[30 * 33 + 2],
                         P11 = -fit[31 * 33 + 2];
            double om = fit[(6 + k) * 33 + 1], omd = fit[(6 + k) * 33 + 2];
            if (om * omd > 0.0) {
                om = fabs(om);
                omd = fabs(omd);
            } else {
                om = fabs(om);
                omd = -fabs(omd);
            }
            const double r0 = fabs(wf[k]) - om, r1 = fabs(wdf[k]) - omd;
            const double det = P00 * P11 - P01 * P10;
            c[3] = (r0 * P11 - P01 * r1) / det;
            c[4] = (P00 * r1 - r0 * P10) / det;
        }
        for (int i = 0; i < 5; ++i) g.nqc[k][i] = c[i];
    }
    // broadcast the NQC coefficients
    if (!resume)
        for (int k = 0; k < kSym; ++k)
            for (int i = 0; i < 5; ++i) g.nqc[k][i] = __shfl_sync(0xffffffffu, g.nqc[k][i], k);
    const double p1_att = fit[30 * 33 + 0], p1d_att = fit[30 * 33 + 1];
    __syncwarp();
    // round 2: the NQC-corrected modes and the antisymmetric modes at the nodes
    double f2[18];
    for (int i = 0; i < 18; ++i) f2[i] = 0.0;
    {
        for (int k = 0; k < kSym && !resume; ++k) {
            const cplx h = hj[k] * nqc_factor(g.nqc[k], sj.r, sj.pr, sj.omega);
            f2[k] = cabs_(h);
            f2[6 + k] = unwrap_lane(carg_(h * expi(kSymM[k] * sj.phi))) - kSymM[k] * sj.phi;
        }
        const quat qj = j2p_at(g, sj.pn, sj.hg);
        const AsymProj pr = asym_proj(g, sj.pn, sj.phi + g.asym_base, m1, m2, qj, nullptr, nullptr, d.symmetric_only);
        cplx ha[3];
        const double v = cbrt(sj.omega);
        asym_pn(v, sj.phi + g.asym_base, nu, m1 - m2, pr, ha);
        if (g.asym_flag[0]) ha[0] = ha[0] * (1.0 + g.b6 * pow(v, 6));
        for (int k = 0; k < 3; ++k) {
            f2[12 + k] = cabs_(ha[k]);
            f2[15 + k] = unwrap_lane(carg_(ha[k] * expi((k + 2) * sj.phi))) - (k + 2) * sj.phi;
        }
    }
    store_attachment_samples(fit, f2, 18);
    if (lane < 18) attachment_spline(fit + lane * 33, fit_n, fit_x, &val, &d1, &d2);
    __syncwarp();
    if (lane < 18) {
        fit[lane * 33 + 0] = val;
        fit[lane * 33 + 1] = d1;
    }
    __syncwarp();
    // pySEOBNR eob/waveform/compute_MR.py: compute_MR_mode_free; the mixed modes as compute_mixed_mode
    // merger-ringdown parameters
    {
        const MergerRingdownFitsP mp = mr_params(m1, m2, g.chi1_att, g.chi2_att);
        double c1f[kFitModes], c2f[kFitModes], d1f[kFitModes], d2f[kFitModes];
        mr_c1f(mp, c1f);
        mr_c2f(mp, c2f);
        mr_d1f(mp, d1f);
        mr_d2f(mp, d2f);
        for (int k = 0; k < kSym && !resume; ++k) {
            const int l = kSymL[k], m = kSymM[k];
            const double A = fit[k * 33 + 0], Ad = fit[k * 33 + 1], ph = fit[(6 + k) * 33 + 0];
            const double om = (m & 1) ? wf[k] : fit[(6 + k) * 33 + 1];
            g.att[k][0] = A;
            g.att[k][1] = Ad;
            g.att[k][2] = ph;
            g.att[k][3] = om;
            g.mr[k] = mr_setup(l, m, A, Ad, om, ph, g.af, g.mf, c1f[k], c2f[k], d1f[k], d2f[k], g.qnm_rot, nu);
        }
        const int lm[2] = {3, 5}, mm[2] = {0, 2};
        for (int i = 0; i < 2 && !resume; ++i) {
            const int k = lm[i], km = mm[i], l = kSymL[k], m = kSymM[k];
            MixIn in;
            in.h = g.att[k][0];
            in.hm = g.att[km][0];
            in.hd = g.att[k][1];
            in.hdm = g.att[km][1];
            in.om = g.att[k][3];
            in.omm = g.att[km][3];
            in.ph = g.att[k][2];
            in.phm = g.att[km][2];
            g.mix_zero[i] = in.h < 1e-8;
            const MixOut o = mix_attach(l, m, g.af, in);
            g.mix[i] =
                mr_setup(l, m, o.h0, o.hd0, o.om0, o.ph0, g.af, g.mf, c1f[k], c2f[k], d1f[k], d2f[k], g.qnm_rot, nu);
            g.mix_c[i][0] = conj(mix_mu(m, l, m, g.af)) / conj(mix_mu(m, m, m, g.af));
            g.mix_c[i][1] = conj(mix_mu(m, l, l, g.af));
        }
        // Keep the fine-grid fallback for a row too short to fit the coarse orbit grid.
        double coarse[3][4], fine[3][4];
        for (int k = 0; k < 3; ++k) {
            fine[k][0] = fit[(12 + k) * 33];
            fine[k][1] = fit[(12 + k) * 33 + 1];
            fine[k][2] = fit[(15 + k) * 33];
            fine[k][3] = fit[(15 + k) * 33 + 1];
        }
        __syncwarp();
        // The march of the antisymmetric fits is a chain of float64 work on one thread, and a warp costs the same
        // with one lane at work as with all of them. So the lanes of one warp run the marches of the rows of the
        // block: those of the first row that is still here. The rows that left do not wait at the barriers.
        if (lane == 0) {
            slot[0] = (g.asym_flag[0] || g.asym_flag[1] || g.asym_flag[2]) && g.asym_n == 0;
            slot[1] = g.t_end;
            slot[2] = g.t_attach;
            slot[5] = 1.0;
        }
        __syncthreads();
        {
            int first = 0;
            while (first < rows - 1 && slots[kMarchSlot * first + 5] == 0.0) ++first;
            double* other = slots + kMarchSlot * lane;
            if (w == first && lane < rows && other[5] != 0.0 && other[0] != 0.0) {
                const int its = blockIdx.x * rows + lane;
                int nearest = 0, last = 0;
                asym_march(b.ode + (size_t)its * kOdeCap * kOdeNode, b.ode_count[its], other,
                           msh + (size_t)lane * 32 * 33, &nearest, &last);
                other[3] = nearest;
                other[4] = last;
            }
        }
        __syncthreads();
        const bool have_grid = fit_asym_grid(b, mb, row, g, nu, m1, m2, ivs_w, fit, coarse, slot);
        // pySEOBNR eob/waveform/compute_antisymmetric.py: apply_nqc_phase_antisymmetric
        // antisymmetric: NQC phase b1, then the ringdown of the corrected modes
        for (int k = 0; k < 3; ++k) {
            const int l = k + 2;
            const double* vals = have_grid ? coarse[k] : fine[k];
            const double A = vals[0], Ad = vals[1];
            double ph = vals[2], om = vals[3];
            if (!have_grid) g.asym_b1[k] = 0.0;
            if (!have_grid && g.asym_flag[k]) {
                const double P = -p1d_att;
                g.asym_b1[k] = (ivs_w[k] - fabs(om)) / P;
                ph += g.asym_b1[k] * p1_att;
                om += g.asym_b1[k] * p1d_att;
            }
            if (l == 3) om = wf[2];  // odd m: the symmetric (3,3) input-value fit
            g.amr[k] =
                mr_setup(l, l, A, Ad, om, ph, g.af, g.mf, mrd[0][k], mrd[1][k], mrd[2][k], mrd[3][k], g.qnm_rot, nu);
        }
    }
    // pySEOBNR eob/waveform/compute_hlms.py: compute_IMR_modes, a ringdown of 30 damping times
    // 10. output grid
    if (!resume) {
        const double dt = g.dt;
        long long k0 = (long long)floor(g.t_attach / dt);
        if (fabs((k0 + 1) * dt - g.t_attach) < fabs(k0 * dt - g.t_attach)) k0 = k0 + 1;
        if (k0 * dt > g.t_attach) k0 -= 1;
        g.idx_match = (int)k0;
        const cplx w22 = conj(qnm_omega(2, 2, g.af, g.mf));
        const double ringdown_time = (double)(long long)(30.0 * (1.0 / w22.im));
        g.n_ring = (int)ceil(ringdown_time / dt);
        g.n_total = g.idx_match + 2 + (int)floor(ringdown_time / dt) + 10;
        if (g.n_total > kSampCap) g.status = 2;
    }
    if (lane == 0) merger_row_copy(&mb.rows[row], &g);
}

// ---------------------------------------------------------------- peak time (warp per row)
// pySEOBNR eob/utils/utils.py: estimate_time_max_amplitude
// estimate_time_max_amplitude: argmax of the samples, a not-a-knot spline through 65 samples
// around it (the global spline of pySEOBNR differs below 1e-15 there), its maximum on the
// 0.001 M grid within one step of the coarse peak.
SEOB_DEV void estimate_peak(int row, MergerBuffers mb) {
    const int lane = threadIdx.x & 31;
    MergerRow& g = mb.rows[row];
    const double* A = mb.amp + (size_t)row * kSampCap;
    double best = -1.0;
    int bi = 0;
    for (int k = lane; k < g.n_total; k += 32)
        if (A[k] > best) {
            best = A[k];
            bi = k;
        }
    for (int o = 16; o > 0; o >>= 1) {
        const double ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) {
            best = ob;
            bi = oi;
        }
    }
    constexpr int H = 32, N = 2 * H + 1;
    const int k0 = max(0, min(bi - H, g.n_total - N));
    const double dt = g.dt;
    // second derivatives of the uniform not-a-knot spline: lane 0 solves, shares via registers
    double M[N];
    if (lane == 0) {
        double cp[N], dp[N];
        const int m = N - 2;
        double cprev = 0.0, dprev = 0.0;
        for (int r = 1; r <= m; ++r) {
            double a = 1.0, bd = 4.0, c = 1.0;
            const double rhs = 6.0 * (A[k0 + r + 1] - 2.0 * A[k0 + r] + A[k0 + r - 1]) / (dt * dt);
            if (r == 1) {
                bd += 2.0;
                c -= 1.0;
                a = 0.0;
            }
            if (r == m) {
                bd += 2.0;
                a -= 1.0;
                c = 0.0;
            }
            const double den = bd - a * cprev;
            cprev = c / den;
            dprev = (rhs - a * dprev) / den;
            cp[r] = cprev;
            dp[r] = dprev;
        }
        M[m] = dp[m];
        for (int r = m - 1; r >= 1; --r) M[r] = dp[r] - cp[r] * M[r + 1];
        M[0] = 2.0 * M[1] - M[2];
        M[N - 1] = 2.0 * M[N - 2] - M[N - 3];
    }
    for (int i = 0; i < N; ++i) M[i] = __shfl_sync(0xffffffffu, M[i], 0);
    const double tc = bi * dt, t0 = tc - dt;
    const int nf = (int)ceil(2.0 * dt / 0.001);
    double vb = -1.0;
    int ib = 0;
    for (int i = lane; i < nf; i += 32) {
        const double t = t0 + i * 0.001;
        int j = (int)floor(t / dt) - k0;
        j = max(0, min(j, N - 2));
        const double tl = (k0 + j) * dt, a = ((k0 + j + 1) * dt - t) / dt, bb = (t - tl) / dt;
        const double v = a * A[k0 + j] + bb * A[k0 + j + 1]
                         + ((a * a * a - a) * M[j] + (bb * bb * bb - bb) * M[j + 1]) * dt * dt / 6.0;
        if (v > vb) {
            vb = v;
            ib = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const double ov = __shfl_xor_sync(0xffffffffu, vb, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ib, o);
        if (ov > vb || (ov == vb && oi < ib)) {
            vb = ov;
            ib = oi;
        }
    }
    if (lane == 0) g.t_peak = t0 + ib * 0.001;
}

__global__ void peak_kernel(int n, MergerBuffers mb) {
    const int w = threadIdx.x >> 5, row = blockIdx.x * (blockDim.x >> 5) + w;
    if (row >= n) return;
    MergerRow& g = mb.rows[row];
    if (g.status) return;
    estimate_peak(row, mb);
}

}  // namespace gwsl::seobnr
