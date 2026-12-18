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

struct ExtRow {  // the parameters the merger stage adds to PhysRow
    double distance, inclination, phi_ref;
    double t_attach_force;  // test only: > 0 replaces t_attach (the reference's value)
};

struct MergerRow {
    int status, idx_match, n_total, n_ring, skip_special, mix_zero[2], asym_flag[3];
    int knot_attach;  // the knot of the orbit that the attachment is in (merger_rows_kernel, for the samples)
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
    double* fine;  // [n][kFineWords]: the samples around the attachment of a row (merger_samples_kernel)
    double2* hpc;  // [n][samples]
    double* amp;   // [n][samples]
    int samples;   // of the segment of the event (the samples of a series: a row with more has no waveform)
};

// ---------------------------------------------------------------- the state at time t
struct Sample {
    double r, phi, pr, pphi, H, omega, omega_circ;
    double mode_chi1, mode_chi2;
    PnState pn;
    double hg;
};

// What a sample has of the spins: nothing (a caller that reads the orbit alone), the unit axis of the orbit and the
// twist (all that the frame of the modes takes), or the whole state.
enum SampleSpins { kSpinsNone, kSpinsAxis, kSpinsAll };
// The state of the spins and the twist of the frame (hg) at v, the cube root of the orbital frequency.
// axis_only: of the state only the unit axis LNhat is made (as spin_at makes it); the rest is not set.
SEOB_DEV PnState pn_hg_at(const DynBuffers& b, const MergerBuffers& mb, int row, double v, double* hg,
                          bool axis_only = false) {
    const SpinPlace p = spin_place(b.spins.grid[row], v);
    if (hg) {
        const double* knot = mb.hg + ((size_t)row * kSpinKnots + p.knot) * 2;
        double sum = 0.0;
#pragma unroll
        for (int k = 0; k < 4; ++k) sum = fma((double)p.w[k], knot[2 * k], fma((double)p.u[k], knot[2 * k + 1], sum));
        *hg = sum;
    }
    const SpinReal* y = b.spins.y + (size_t)row * kSpinKnots * kSpinWords;
    if (!axis_only) return spin_at(p, y, b.rows[row].pn, v);
    const SpinReal* knot = y + (size_t)p.knot * kSpinWords;
    double axis[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        SpinReal sum = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            sum = fma(p.w[k], knot[k * kSpinWords + j], fma(p.u[k], knot[k * kSpinWords + kSpinState + j], sum));
        axis[j] = sum;
    }
    PnState st;
    const vec3 L{axis[0], axis[1], axis[2]};
    st.LNhat = L / norm3(L);
    return st;
}

// r, phi, prst, pphi and the orbital frequency at t, from the splines of the points of the orbit; with them, where
// asked for, the energy, the circular frequency and the two spins along the axis of the orbit.
// near: a knot close to the time (knot_of), or negative; at: where the knot of the time goes, or null.
SEOB_DEV void base_at(const DynBuffers& b, const MergerBuffers& mb, int row, const MergerRow& g, double t, double* y,
                      double* om, double* H = nullptr, double* circ = nullptr, double* mode_chi1 = nullptr,
                      double* mode_chi2 = nullptr, int near = -1, int* at = nullptr) {
    const OrbitPoint* points = orbit_points(b, row);
    const int knot = knot_of(points, b.ode_count[row], t, near);
    if (at) *at = knot;
    const OrbitPoint& from = points[knot];
    const OrbitPoint& to = points[knot + 1];
    const KnotWeights w = knot_weights(from, to, t);
    for (int i = 0; i < 4; ++i) y[i] = knot_value(from, to, w, i);
    *om = knot_value(from, to, w, kAtOmega);
    if (H) *H = knot_value(from, to, w, kAtH);
    if (circ) *circ = knot_value(from, to, w, kAtCirc);
    if (mode_chi1) *mode_chi1 = knot_value(from, to, w, kAtChi1);
    if (mode_chi2) *mode_chi2 = knot_value(from, to, w, kAtChi2);
}

// The orbital frequency is interpolated together with the accepted trajectory.
// It determines both the spin state and the twist at this sample.
// state: the nine values of the orbit at t (OrbitValue), or null: they are read from the points of the orbit, near
// the knot `near` if one is given; at: where the knot of the time goes, or null.
SEOB_DEV SEOB_BIG Sample sample_at(const DynBuffers& b, const MergerBuffers& mb, int row, const MergerRow& g, double t,
                                   int spins = kSpinsAll, int near = -1, int* at = nullptr,
                                   const double* state = nullptr) {
    Sample s;
    double y[4];
    if (state) {
        for (int i = 0; i < 4; ++i) y[i] = state[i];
        s.omega = state[kAtOmega];
        s.H = state[kAtH];
        s.omega_circ = state[kAtCirc];
        s.mode_chi1 = state[kAtChi1];
        s.mode_chi2 = state[kAtChi2];
    } else {
        base_at(b, mb, row, g, t, y, &s.omega, &s.H, &s.omega_circ, &s.mode_chi1, &s.mode_chi2, near, at);
    }
    s.r = y[0];
    s.phi = y[1] - g.phi_shift;
    s.pr = y[2];
    s.pphi = y[3];
    s.hg = 0.0;
    if (spins != kSpinsNone) s.pn = pn_hg_at(b, mb, row, cbrt(s.omega), &s.hg, spins == kSpinsAxis);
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
// The slope of the twist at knot k of the spin table of a row (y), and its integral over the step of the table from
// that knot towards the merger: three Gauss points.
SEOB_DEV double twist_at_knot(const MergerRow& g, const SpinReal* y, int k) {
    const SpinReal* knot = y + (size_t)k * kSpinWords;
    return twist_slope(g, vec3{knot[0], knot[1], knot[2]}, vec3{knot[9], knot[10], knot[11]});
}
SEOB_DEV double twist_over_step(const MergerRow& g, const SpinGrid& grid, const SpinReal* y, int k) {
    constexpr double kGaussAt[3] = {0.11270166537925831, 0.5, 0.88729833462074169};
    constexpr double kGaussWeight[3] = {5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0};
    const double step = k >= kSpinDown ? -grid.step_up : -grid.step_down;  // of rho, towards the merger
    double sum = 0.0;
#pragma unroll
    for (int point = 0; point < 3; ++point) {
        const double place = k + kGaussAt[point];
        const double rho = place >= kSpinDown ? grid.rho_ref - (place - kSpinDown) * grid.step_up
                                              : grid.rho_ref + (kSpinDown - place) * grid.step_down;
        vec3 axis, slope;
        spin_axis(spin_place(grid, 1.0 / sqrt(rho)), y, &axis, &slope);
        sum = fma(kGaussWeight[point], twist_slope(g, axis, slope), sum);
    }
    return sum * step;
}
// hg and its slope at the knots of the spin table of the row: the integral of the slope from the reference knot,
// a lane a step. scratch [kSpinKnots]: of the warp.
SEOB_DEV void build_hg(const DynBuffers& b, const MergerBuffers& mb, int row, const MergerRow& g, double* scratch) {
    const int lane = threadIdx.x & 31;
    const SpinGrid grid = b.spins.grid[row];
    const SpinReal* y = b.spins.y + (size_t)row * kSpinKnots * kSpinWords;
    double* out = mb.hg + (size_t)row * kSpinKnots * 2;
    for (int k = grid.first + lane; k <= grid.last; k += 32) {
        out[2 * k + 1] = twist_at_knot(g, y, k);
        scratch[k] = k < grid.last ? twist_over_step(g, grid, y, k) : 0.0;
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

// The same table on one thread from the table of the spins in single precision (spin_history_kernel keeps one for
// the bins, and the doubles of such a row are those values): the twist is an angle of the frame of the modes, wanted
// to about 1e-6, so its slopes are made in single precision and only the sums of the steps in double.
// frame: e1J, e2J, e3J.
SEOB_DEV float twist_slope_single(const float (*frame)[3], float pole, const float* axis, const float* axis_slope) {
    const float per = rsqrtf(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    const float unit[3] = {axis[0] * per, axis[1] * per, axis[2] * per};
    const float along = unit[0] * axis_slope[0] + unit[1] * axis_slope[1] + unit[2] * axis_slope[2];
    float turn[3], in_frame[3] = {0.f, 0.f, 0.f}, turned[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 3; ++j) turn[j] = (axis_slope[j] - along * unit[j]) * per;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 3; ++i) in_frame[i] = fmaf(unit[j], frame[i][j], in_frame[i]);
        turned[0] = fmaf(turn[j], frame[0][j], turned[0]);
        turned[1] = fmaf(turn[j], frame[1][j], turned[1]);
    }
    return pole * (in_frame[0] * turned[1] - in_frame[1] * turned[0]) / (2.f * (1.f + pole * in_frame[2]));
}
SEOB_DEV void twist_table_single(const MergerRow& g, const SpinGrid& grid, const float* y, double* hg) {
    const float frame[3][3] = {{(float)g.e1J.x, (float)g.e1J.y, (float)g.e1J.z},
                               {(float)g.e2J.x, (float)g.e2J.y, (float)g.e2J.z},
                               {(float)g.e3J.x, (float)g.e3J.y, (float)g.e3J.z}};
    const float pole = g.e3J.z >= 0.0 ? 1.f : -1.f;
    for (int k = grid.first; k <= grid.last; ++k) {
        const float* knot = y + (size_t)k * kSpinWords;
        hg[2 * k + 1] = twist_slope_single(frame, pole, knot, knot + kSpinState);
    }
    // the integral over the step from knot k towards the merger (twist_over_step)
    auto over_step = [&](int k) {
        constexpr float kGaussAt[3] = {0.11270166537925831f, 0.5f, 0.88729833462074169f};
        constexpr float kGaussWeight[3] = {5.f / 18.f, 8.f / 18.f, 5.f / 18.f};
        const bool inner = k >= kSpinDown || grid.first > kSpinDown - 3;
        float sum = 0.f;
#pragma unroll
        for (int point = 0; point < 3; ++point) {
            const SpinPlaceOf<float> p = spin_place_at<float>(grid, (double)k + (double)kGaussAt[point], inner);
            const float* knot = y + (size_t)p.knot * kSpinWords;
            float axis[3] = {0.f, 0.f, 0.f}, slope[3] = {0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 3; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float value = knot[q * kSpinWords + j], rate = knot[q * kSpinWords + kSpinState + j];
                    axis[j] = fmaf(p.w[q], value, fmaf(p.u[q], rate, axis[j]));
                    slope[j] = fmaf(p.dw[q], value, fmaf(p.du[q], rate, slope[j]));
                }
            sum = fmaf(kGaussWeight[point], twist_slope_single(frame, pole, axis, slope), sum);
        }
        return (double)sum * (k >= kSpinDown ? -grid.step_up : -grid.step_down);
    };
    hg[2 * kSpinDown] = 0.0;
    double value = 0.0;
    for (int k = kSpinDown; k < grid.last; ++k) hg[2 * (k + 1)] = value += over_step(k);
    value = 0.0;
    for (int k = kSpinDown - 1; k >= grid.first; --k) hg[2 * k] = value -= over_step(k);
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

// factors [10], or null: the factors of the sweep for n samples (attachment_factors), which are the same for every
// series of n samples: a caller with many series makes them once (they are a division a sample).
SEOB_HD void attachment_factors(int n, double* upper) {
    for (int i = 1; i < n - 1; ++i) upper[i] = i == 1 || i == n - 2 ? 0.0 : 1.0 / (4.0 - upper[i - 1]);
}
SEOB_HD void attachment_spline(const double* y, int n, double x, double* val, double* d1, double* d2,
                               const double* factors = nullptr) {
    double upper[10], m[10];
    // m is the second derivative in units of one 0.1 M step. The not-a-knot
    // condition eliminates the outermost unknown from each end equation.
    for (int i = 1; i < n - 1; ++i) {
        const double rhs = 6.0 * ((y[i + 1] - y[i]) - (y[i] - y[i - 1]));
        if (i == 1 || i == n - 2) {
            upper[i] = 0.0;
            m[i] = rhs / 6.0;
        } else {
            upper[i] = factors ? factors[i] : 1.0 / (4.0 - upper[i - 1]);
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
SEOB_DEV void asym_march(const OrbitPoint* points, int cnt, const double* slot, double* ring, int* nearest_out,
                         int* last_out) {
    const double t_end = slot[1], t_attach = slot[2];
    int nearest = 0, last = 0;
    double t = 0, best = fabs(t_attach);
    ring[0] = 0;
    int io = 0;
    while (t < t_end && last - nearest < 14) {
        while (io + 1 < cnt && points[io + 1].t < t) ++io;
        const double om = knot_rate(points[io], points[io + 1], t, kAtPhi);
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

// The same march with no double precision in a step, and one division: the time of a step is kept from the start
// of its knot, in single precision, what a knot gives its steps is read as it is (KnotTrack), and a time of the grid
// is made a double once, at the end. A sum in double precision waits some forty cycles for the one before it on an
// L4, and the march is a thousand steps and more, one after the other, from the start of the orbit. The times of
// the grid move by a thousandth of a step at most, which the fits do not see (they are splines through the grid).
// points: the times and the phases of the points of the row, side by side.
constexpr float kMarchNear = 256.f;  // [M] this near the end of the orbit, where it ends is made from the times
SEOB_DEV void asym_march_offsets(const KnotTrack& points, int cnt, double t_end, double t_attach, double* ring,
                                 int* nearest_out, int* last_out) {
    int nearest = 0, last = 0, io = 0, knot[32];
    float offset[32];  // the time of grid point i from the start of knot [i & 31]
    knot[0] = 0;
    offset[0] = (float)-points.t[0];  // (the march starts at the time 0, the start of the orbit)
    // Of the knot of the step: its length, what it gives the frequency, and where the orbit ends and the attachment
    // is, from its start. Far from the end those two are carried from knot to knot in single precision (they only
    // say that the end is far); near it they are made from the times.
    float h = points.h[0], per_h = 1.f / h, change = points.dphi[0], sixth = h * h / 6.f;
    float bend_from = points.bend[0], bend_to = points.bend[1];
    float to_end = (float)(t_end - points.t[0]), to_attach = (float)(t_attach - points.t[0]);
    float at = offset[0], best = fabsf(to_attach - at);  // at: the time of the step from the start of its knot
    while (at < to_end && last - nearest < 14) {
        while (io + 1 < cnt && h < at) {  // (cnt knots: the last one starts at point cnt - 1)
            at -= h;
            to_end -= h;
            to_attach -= h;
            ++io;
            h = points.h[io];
            per_h = 1.f / h;
            change = points.dphi[io];
            sixth = h * h / 6.f;
            bend_from = bend_to;
            bend_to = points.bend[io + 1];
            if (to_end < kMarchNear) {
                to_end = (float)(t_end - points.t[io]);
                to_attach = (float)(t_attach - points.t[io]);
            }
        }
        // (knot_rate)
        const float th = at * per_h, a = 1.f - th;
        const float om = (change + ((1.f - 3.f * a * a) * bend_from + (3.f * th * th - 1.f) * bend_to) * sixth) * per_h;
        const float dt = (float)(2 * kPi / 32) / om;
        if (!(dt > 0.f) || !(at + dt > at)) {  // (not a number, or no step)
            last = -1;
            break;
        }
        for (int j = 1; j <= 2; ++j) {
            const float tj = at + j * dt;
            if (tj >= to_end) break;
            knot[(++last) & 31] = io;
            offset[last & 31] = tj;
            const float dist = fabsf(tj - to_attach);
            if (dist < best) {
                best = dist;
                nearest = last;
            }
        }
        at += 2.f * dt;
    }
    for (int i = 0; i <= min(last, 31); ++i) ring[i] = points.t[knot[i]] + (double)offset[i];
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
SEOB_DEV double time_in_knot(const OrbitPoint* points, int knot, int which, double target) {
    const OrbitPoint& from = points[knot];
    const OrbitPoint& to = points[knot + 1];
    const double h = to.t - from.t;
    const int value = which == 0 ? kAtR : kAtOmega;
    double th = 1.0, off = 0.0;
    for (int it = 0; it < 12; ++it) {
        off = target - knot_value(from, to, knot_weights(h, th), value);
        if (fabs(off) <= 1e-14 * fabs(target)) break;
        th = fmin(fmax(th + off / knot_slope(from, to, th, value), 0.0), 1.0);
    }
    return fabs(off) <= 1e-10 * fabs(target) ? from.t + th * h : -1.0;
}
// The time at which the frequency of the last knot of an orbit is largest (a frequency that turned has its peak
// there): a search by thirds.
SEOB_DEV double last_knot_peak(const OrbitPoint* points, int cnt) {
    const OrbitPoint& from = points[cnt - 1];
    const OrbitPoint& to = points[cnt];
    const double h = to.t - from.t;
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 100; ++it) {
        const double a = lo + (hi - lo) / 3.0, c = hi - (hi - lo) / 3.0;
        if (knot_value(from, to, knot_weights(h, a), kAtOmega) < knot_value(from, to, knot_weights(h, c), kAtOmega))
            lo = a;
        else hi = c;
    }
    return from.t + 0.5 * (lo + hi) * h;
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
    const DynRow& d = b.rows[row];
    const double* info = b.ode_info + (size_t)row * 8;
    const int cnt = b.ode_count[row];
    // A row without an orbit has its status and nothing else: every stage after this one looks at the status
    // first. (Clearing the row on every lane and storing it was 1.8 ms of a call of 8192 rows that had no orbit.)
    if (d.status || cnt < 2 || info[1] < 0) {
        if (lane == 0) mb.rows[row].status = 1;
        return;
    }
    MergerRow g;
    // Each thread has the row struct on its stack. The second pass takes the row of the first
    // pass (resume, below), so it does not clear the struct first.
    const bool keeps_row = asym_base != nullptr && mb.rows[row].status == 0;
    if (!keeps_row) memset(&g, 0, sizeof(g));
    g.asym_base = asym_base ? asym_base[row] : 0.0;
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
        const OrbitPoint* nodes = orbit_points(b, row);
        const double t_stop = info[0];
        g.t_end = t_stop;
        if ((int)info[1] == 3 && info[3] >= 0.0) g.t_end = info[3];  // (the peak of omega, from the orbit kernel)
        else if ((int)info[1] == 3) g.t_end = last_knot_peak(nodes, cnt);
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
                // (a row with unequal masses may have no table: its sums are made from its amplitudes)
                const double rho = !coeff   ? rho_lm(ft, l, m, ms.vs, ms.vhs[1], ms.mono, false).re
                                   : j == 0 ? rho_exact<1>(coeff, ms)
                                            : rho_exact<5>(coeff, ms);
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
                asym_march(orbit_points(b, its), b.ode_count[its], other,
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
        if (g.n_total > p.samples) g.status = 2;
    }
    if (lane == 0) merger_row_copy(&mb.rows[row], &g);
}

// ---------------------------------------------------------------- the antisymmetric modes of a row of the bins
// The fits of the antisymmetric modes are made two times, at the reference phase 0 and at the best one, and nothing
// of the orbit changes between the two. So a row of the bins keeps the modes at the instants that the fits read,
// and the fits are a kernel of their own that reads this alone (asym_fits_kernel, seobnr_time_bins.cuh).
// The instants: the ten times 0.1 M apart around the attachment (the sixth is the attachment), then the times of
// the grid of the march.
constexpr int kAsymFine = 10, kAsymGrid = 25, kAsymSamples = kAsymFine + kAsymGrid, kAsymAttach = 5;
struct AsymSample {
    // The parts of the modes (asym_parts) with the carrier of the orbital phase of the instant: at the reference
    // phase beta and with v, (2,2) is (v^4 c[0] + v^6 c[1]) exp(-i beta) + v^6 c[2] exp(-3 i beta), (3,3) is
    // v^5 c[3] exp(-2 i beta) and (4,4) is v^6 c[4] exp(-3 i beta).
    float c[5][2];
    float v, p1;    // the cube root of the orbital frequency of the orbit, and pr / (r omega)
    float t, step;  // of a time of the grid: from the attachment [M], and its orbital phase less that of the one before
};
struct AsymRow {
    AsymSample at[kAsymSamples];
    float proj[4];      // at the attachment, at its orbital phase: Sigma_n, Sigma_l, S_n, S_l
    float nu, chi_eff, chi_a;
    // c1f, c2f, d1f, d2f of the ringdown of (2,2), (3,3), (4,4) (for (2,2) the fits give the first two)
    float fixed[4][3];
    float wr[3], wi[3];       // the frequencies of their ringdown
    float omega33;            // the frequency of (3,3) at the attachment: the fit of the symmetric mode
    float p1, p1_rate;        // pr / (r omega) at the attachment and its rate, from the ten times
    int fine, grid, nearest;  // how many of the ten times, times of the grid (0: none), the one nearest the attachment
};

// ---------------------------------------------------------------- merger kernels (thread per row)
// The same attachment with a thread a row, so the lanes of a warp are rows. merger_kernel gives a row a warp whose
// lanes repeat the serial work of the row (most of it), and a warp instruction costs the same with one lane at work
// as with 32. What that kernel spreads over its lanes is a loop here.
//
// Four kernels. A call of a sampler has some sixty warps of rows on as many SMs, so a kernel takes as long as the
// chain of one warp, and a double-precision instruction of a chain waits some forty cycles for the one before.
// What does not wait for one another has a thread of its own: the ten samples around the attachment (and the march
// of the antisymmetric fits beside them), then the fits of the six modes.
//   merger_rows_kernel     the landmarks of the orbit, the attachment, the frames, the fits' numbers of the modes
//   merger_samples_kernel  a thread a (row, sample): the modes at the samples around the attachment
//   merger_modes_kernel    a thread a (row, mode): the fits of the mode at the attachment, its ringdown
//   merger_last_kernel     the mixed modes, what the antisymmetric fits take, the length of the ringdown

// What a row keeps between them (mb.fine): at kAsymFine samples each the 32 values of the first fits, the orbit
// (r, prst, omega, phi) and the modes (re, im); nine numbers of the fits a mode (hab, hd, hdd, wf, wdf, c1f, c2f,
// d1f, d2f); the 32 times of the march of the antisymmetric fits with the nearest and the last; p1 and its rate
// at the attachment.
constexpr int kFineFirst = 32, kFineOrbit = 4;
constexpr int kFineSamples = (kFineFirst + kFineOrbit + 2 * kSym) * kAsymFine;
constexpr int kFineFits = 9 * kFitModes, kFineMarch = 34;
constexpr int kFineWords = kFineSamples + kFineFits + kFineMarch + 2;

// skip [n], or null: a row with a value other than zero there is left as it is.
// single_spins [n][kSpinKnots][kSpinWords], or null: the table of the spins in single precision, where the rows
// have one (the twist of the frame is then made from it).
__global__ void __launch_bounds__(32)
    merger_rows_kernel(int n, DynBuffers b, MergerBuffers mb, const PhysRow* phys, const int* skip,
                       const float* single_spins) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || (skip && skip[row])) return;
    MergerRow& g = mb.rows[row];  // of this thread alone
    const DynRow& d = b.rows[row];
    const double* info = b.ode_info + (size_t)row * 8;
    const int cnt = b.ode_count[row];
    if (d.status || cnt < 2 || info[1] < 0) {
        g.status = 1;
        return;
    }
    memset(&g, 0, sizeof(g));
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
    const OrbitPoint* nodes = orbit_points(b, row);
    // Each time below is read near a knot that is known (the landmarks of the orbit kernel, the end of the orbit,
    // the knot of the read before), so the points are walked from there: a search by halving reads a line of the
    // cache a step, far from one another.
    int knot_attach = cnt - 1;
    Sample sa;
    {
        g.M = Mt;
        g.dt = p.dt / (Mt * kMtsunSI);
        // pySEOBNR eob/dynamics/integrate_ode_prec.py: compute_dynamics_prec_opt
        // the end of the dynamics: the peak of the frequency in the last step (termination 3), else the stop
        g.t_end = info[0];
        if ((int)info[1] == 3 && info[3] >= 0.0) g.t_end = info[3];
        else if ((int)info[1] == 3) g.t_end = last_knot_peak(nodes, cnt);
        // pySEOBNR models/SEOBNRv5HM.py: SEOBNRv5PHM_opt._evaluate_model
        // the reference time and phase
        g.omega_ref = d.pn.omega_ref;
        {
            const double f_start = d.omega_start / (kPi * Mt * kMtsunSI);
            double y[4], om;
            if (fabs(p.f_ref - f_start) > 1e-10) {
                g.t_ref = info[6] >= 0.0 ? time_in_knot(nodes, (int)info[6], 1, g.omega_ref) : -1.0;
                if (g.t_ref < 0.0) g.t_ref = bisect_time(b, mb, row, g, 1, g.omega_ref, 0.0, g.t_end);
                base_at(b, mb, row, g, g.t_ref, y, &om, nullptr, nullptr, nullptr, nullptr, (int)info[6]);
                g.phi_shift = y[1];
            } else {
                g.t_ref = -1.0;
                g.phi_shift = 0.0;
            }
        }
        // r = 10 M: the remnant and the last stable orbit (postadiabatic_C.pyx: Kerr_ISCO)
        {
            double y[4], om;
            base_at(b, mb, row, g, 0.0, y, &om, nullptr, nullptr, nullptr, nullptr, 0);
            g.t_r10 = y[0] <= 10.0 ? 0.0 : info[4] >= 0.0 ? time_in_knot(nodes, (int)info[4], 0, 10.0) : -1.0;
            const int near_ten = g.t_r10 < 0.0 ? -1 : y[0] <= 10.0 ? 0 : (int)info[4];
            if (g.t_r10 < 0.0) g.t_r10 = bisect_time(b, mb, row, g, 0, 10.0, 0.0, g.t_end);
            const Sample s = sample_at(b, mb, row, g, g.t_r10, kSpinsAll, near_ten);
            g.r_isco = kerr_isco_radius(s.pn.chi1_LN, s.pn.chi2_LN, m1, m2);
            g.mf = final_mass_uib2016(m1, m2, s.pn.chi1_LN, s.pn.chi2_LN);
            int sg = 1;
            g.af = final_spin_precessing(s.pn.chi1_LN, s.pn.chi2_LN, s.pn.chi1, s.pn.chi2, s.pn.LNhat, m1, m2, &sg);
            g.sign_af = sg;
            base_at(b, mb, row, g, g.t_end, y, &om, nullptr, nullptr, nullptr, nullptr, cnt - 1);
            g.t_isco = g.t_end;
            if (g.r_isco >= y[0]) {
                // The knot in which the radius passes the last stable orbit: the landmark of the orbit kernel, or
                // a knot or two from it (the two kernels read the spins for that radius at different times; a
                // search by halving over the whole orbit was run for the rows where they differed).
                int knot = info[5] >= 0.0 ? (int)info[5] : cnt - 1;
                while (knot > 0 && nodes[knot].y[kAtR] < g.r_isco) --knot;
                while (knot + 1 < cnt && nodes[knot + 1].y[kAtR] > g.r_isco) ++knot;
                g.t_isco = time_in_knot(nodes, knot, 0, g.r_isco);
                if (g.t_isco < 0.0) g.t_isco = bisect_time(b, mb, row, g, 0, g.r_isco, g.t_r10, g.t_end);
            }
        }
        // the attachment: t_ISCO - NR_deltaT, or the end of the dynamics where that is sooner
        {
            // (the last stable orbit is in the last knots of an orbit, and the attachment a little before it)
            int knot_stable = 0;
            const Sample s = sample_at(b, mb, row, g, g.t_isco, kSpinsAll, info[5] >= 0.0 ? (int)info[5] : cnt - 1,
                                       &knot_stable);
            const double ap = s.pn.chi1_LN * m1 + s.pn.chi2_LN * m2, am = s.pn.chi1_LN * m1 - s.pn.chi2_LN * m2;
            g.nr_deltat = nr_delta_t(nu, ap, am);
            g.t_attach = fmin(g.t_isco - g.nr_deltat, g.t_end);
            if (ex.t_attach_force > 0.0) g.t_attach = ex.t_attach_force;
            sa = sample_at(b, mb, row, g, g.t_attach, kSpinsAll, knot_stable, &knot_attach);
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
        // the twist hg at the knots of the spin table (build_hg), the reference rotation and the Euler angles at
        // the attachment
        {
            const SpinGrid grid = b.spins.grid[row];
            const SpinReal* y = b.spins.y + (size_t)row * kSpinKnots * kSpinWords;
            double* hg = mb.hg + (size_t)row * kSpinKnots * 2;
            if (single_spins) {
                twist_table_single(g, grid, single_spins + (size_t)row * kSpinKnots * kSpinWords, hg);
            } else {
                for (int k = grid.first; k <= grid.last; ++k) hg[2 * k + 1] = twist_at_knot(g, y, k);
                hg[2 * kSpinDown] = 0.0;
                double value = 0.0;
                for (int k = kSpinDown; k < grid.last; ++k) hg[2 * (k + 1)] = value += twist_over_step(g, grid, y, k);
                value = 0.0;
                for (int k = kSpinDown - 1; k >= grid.first; --k) hg[2 * k] = value -= twist_over_step(g, grid, y, k);
            }
            const quat qref = reference_frame(b, mb, row, g);
            g.q_shift = qmul(qconj(qref), qconj(g.q_i2j));
            const PnState pa_ = pn_hg_at(b, mb, row, g.v_attach, &sa.hg);
            euler_from_quat(j2p_at(g, pa_, sa.hg), &g.euler_att[0], &g.euler_att[1], &g.euler_att[2]);
            const cplx w22 = conj(qnm_omega(2, 2, g.af, g.mf)), w21 = conj(qnm_omega(2, 1, g.af, g.mf));
            g.prec_rate = (w22.re - w21.re) * g.sign_af;
            // pySEOBNR models/SEOBNRv5HM.py: qnm_rotation
            g.qnm_rot = (1.0 - fabs(cos(g.euler_att[1]))) * g.prec_rate;
            g.q_obs2 = qmul(qconj(g.q_i2j), quat_from_euler(0.5 * kPi - ex.phi_ref, ex.inclination, 0.0));
        }
    }
    FluxTable& ft = b.flux[row];
    // the amplitudes of a row with unequal masses, which its modes are summed from (modes.cuh)
    const double* coeff = (m1 - m2) * (m1 - m2) != 0.0 ? b.amplitudes + (size_t)row * kPaAmplitudes : nullptr;
    const double chiA_in = 0.5 * (p.chi1[2] - p.chi2[2]);
    const InputValueFitsP ivp = iv_params(m1, m2, g.chi1_att, g.chi2_att);
    // pySEOBNR eob/waveform/waveform.pyx: compute_special_coeffs, with amp_thresholds of models/SEOBNRv5HM.py
    // the special coefficients of (2,1) and (4,3) at the attachment
    {
        g.skip_special = fabs(nu - 0.25) < 1e-14 && fabs(chiA_in) < 1e-14;
        double hs[kFitModes];
        iv_hsign(ivp, hs);
        ModeState ms;
        mode_state(sa.phi, sa.pphi, sa.H, sa.omega, sa.omega_circ, nu, sa.pn.chi1_LN, sa.pn.chi2_LN, ms);
        const int ks[2] = {1, 5};
        for (int j = 0; j < 2 && !g.skip_special; ++j) {
            const int k = ks[j], l = kSymL[k], m = kSymM[k];
            const double hm = cabs_(!coeff   ? eob_mode(ft, k, ms, false)
                                    : j == 0 ? eob_mode_exact<1>(coeff, ft, ms, false)
                                             : eob_mode_exact<5>(coeff, ft, ms, false));
            // (a row with unequal masses may have no table: its sums are made from its amplitudes)
            const double rho = !coeff   ? rho_lm(ft, l, m, ms.vs, ms.vhs[1], ms.mono, false).re
                               : j == 0 ? rho_exact<1>(coeff, ms)
                                        : rho_exact<5>(coeff, ms);
            const double K = hm / fabs(rho);
            double amp = hs[k];
            const double amp22 = hs[0];
            if (fabs(amp) < 1e-4) amp = fabs(amp);
            const double min_amp = (k == 1) ? 300.0 : 200.0 * nu * (1.0 - 0.8 * chiA_in);
            if (fabs(amp) < amp22 / min_amp) amp = (amp > 0 ? 1.0 : (amp < 0 ? -1.0 : 0.0)) * amp22 / min_amp;
            amp *= nu;
            g.special[j] = (amp / K - rho) / ms.vs[7];
        }
        for (int j = 0; j < 2; ++j) {
            const int mi = mode_index(kSymL[ks[j]], kSymM[ks[j]]);
            ft.f_special[mi] = g.special[j];
            ft.special_power[mi] = g.skip_special ? 0 : 7;
        }
    }
    g.knot_attach = knot_attach;
    // the numbers of the fits that every mode reads its own of (made once a row)
    double* fits = mb.fine + (size_t)row * kFineWords + kFineSamples;
    iv_habs(ivp, fits);
    iv_hdot(ivp, fits + kFitModes);
    iv_hdotdot(ivp, fits + 2 * kFitModes);
    iv_omega(ivp, fits + 3 * kFitModes);
    iv_omegadot(ivp, fits + 4 * kFitModes);
    const MergerRingdownFitsP mp = mr_params(m1, m2, g.chi1_att, g.chi2_att);
    mr_c1f(mp, fits + 5 * kFitModes);
    mr_c2f(mp, fits + 6 * kFitModes);
    mr_d1f(mp, fits + 7 * kFitModes);
    mr_d2f(mp, fits + 8 * kFitModes);
}

// A thread a (row, sample): the modes of the row at a sample around its attachment.
// pySEOBNR eob/waveform/compute_hlms.py: compute_IMR_modes, the samples around the attachment
// Ten times 0.1 M apart with the attachment at the sixth (fewer after it where the orbit ends sooner).
// A sample: the 32 values of the first fits (the amplitudes and phases of the six modes, the amplitudes times the
// three functions of the NQC amplitude, the two functions of its phase), the orbit and the modes.
SEOB_DEV int fine_samples(const MergerRow& g) {
    return min(kAsymFine, 6 + max(0, (int)floor((g.t_end - g.t_attach) / 0.1)));
}
// The items of merger_samples_kernel: the samples of every row, then a march a row (the marches in warps of their
// own, a row a lane: the warps of the samples are held by their double precision).
constexpr int kFineItems = kAsymFine + 1;
__global__ void __launch_bounds__(128)
    merger_samples_kernel(int n, DynBuffers b, MergerBuffers mb, KnotTrack track, const int* skip) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    const bool march_item = item >= n * kAsymFine;
    const int row = march_item ? item - n * kAsymFine : item / kAsymFine, s = item % kAsymFine;
    if (row >= n || (skip && skip[row])) return;
    const MergerRow& g = mb.rows[row];
    if (g.status) return;
    const DynRow& d = b.rows[row];
    if (march_item) {
        // the times of the grid of the row's antisymmetric fits, a march that waits for no sample
        // (pySEOBNR eob/waveform/compute_antisymmetric.py: compute_time_for_asym)
        if (d.symmetric_only) return;
        double* march = mb.fine + (size_t)row * kFineWords + kFineSamples + kFineFits;
        int nearest = 0, last = 0;
        asym_march_offsets(row_track(track, row), b.ode_count[row], g.t_end, g.t_attach, march, &nearest, &last);
        march[32] = nearest;
        march[33] = last;
        return;
    }
    if (s >= fine_samples(g)) return;
    const double nu = d.pn.nu, m1 = d.pn.m1, m2 = d.pn.m2;
    const FluxTable& ft = b.flux[row];
    const double* coeff = (m1 - m2) * (m1 - m2) != 0.0 ? b.amplitudes + (size_t)row * kPaAmplitudes : nullptr;
    constexpr double fine_step = 0.1;
    constexpr int kFitMost = kAsymFine;
    const int knot_attach = g.knot_attach;
    double* fine = mb.fine + (size_t)row * kFineWords;
    double (*first)[kFitMost] = reinterpret_cast<double (*)[kFitMost]>(fine);
    double (*orbit)[kFitMost] = reinterpret_cast<double (*)[kFitMost]>(fine + kFineFirst * kFitMost);
    cplx (*modes)[kFitMost] = reinterpret_cast<cplx (*)[kFitMost]>(fine + (kFineFirst + kFineOrbit) * kFitMost);
    {
        // (the spins of a sample are read by the antisymmetric modes alone, which are not made here)
        const Sample sj =
            sample_at(b, mb, row, g, g.t_attach + (s - kAsymAttach) * fine_step, kSpinsNone, knot_attach);
        const double rO = sj.r * sj.omega, q1 = sj.pr * sj.pr / (rO * rO), q2 = q1 / sj.r, q3 = q2 / sqrt(sj.r);
        const double p1 = sj.pr / rO;
        {
            // (The modes without the orbital phase: every use of them here takes it out again, with a sine and a
            // cosine in double precision each time. A mode with it is this one times exp(-i m phi).)
            ModeState msj;
            mode_state(0.0, sj.pphi, sj.H, sj.omega, sj.omega_circ, nu, sj.mode_chi1, sj.mode_chi2, msj);
            cplx hj[kSym];
            eob_modes(coeff, ft, msj, true, hj);
            for (int k = 0; k < kSym; ++k) {
                const double A = cabs_(hj[k]);
                modes[k][s] = hj[k];
                first[k][s] = A;
                first[6 + k][s] = carg_(hj[k]);  // unwrapped below
                first[12 + k][s] = q1 * A;
                first[18 + k][s] = q2 * A;
                first[24 + k][s] = q3 * A;
            }
        }
        first[30][s] = p1;
        first[31][s] = p1 * sj.pr * sj.pr;
        orbit[0][s] = sj.r;
        orbit[1][s] = sj.pr;
        orbit[2][s] = sj.omega;
        orbit[3][s] = sj.phi;
        }
}

// A thread a (row, mode): the fits of the mode at the attachment from the samples of the row, and its ringdown.
// pySEOBNR eob/waveform/compute_hlms.py: NQC_correction; eob/waveform/compute_MR.py: compute_MR_mode_free
__global__ void __launch_bounds__(128)
    merger_modes_kernel(int n, DynBuffers b, MergerBuffers mb, const int* skip) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x, row = item / kSym, k = item % kSym;
    if (row >= n || (skip && skip[row])) return;
    MergerRow& g = mb.rows[row];  // (a thread writes its mode's parts alone)
    if (g.status) return;
    const DynRow& d = b.rows[row];
    const double nu = d.pn.nu, m1 = d.pn.m1, m2 = d.pn.m2;
    constexpr double fit_x = kAsymAttach;
    constexpr int kFitMost = kAsymFine;
    const int fit_n = fine_samples(g), l = kSymL[k], m = kSymM[k];
    double* fine = mb.fine + (size_t)row * kFineWords;
    double (*first)[kFitMost] = reinterpret_cast<double (*)[kFitMost]>(fine);
    const double (*orbit)[kFitMost] = reinterpret_cast<const double (*)[kFitMost]>(fine + kFineFirst * kFitMost);
    const cplx (*modes)[kFitMost] = reinterpret_cast<const cplx (*)[kFitMost]>(fine + (kFineFirst + kFineOrbit) * kFitMost);
    const double* fits = fine + kFineSamples;
    const double hab = fits[k], hd = fits[kFitModes + k], hdd = fits[2 * kFitModes + k];
    const double wf = fits[3 * kFitModes + k], wdf = fits[4 * kFitModes + k];
    // A phase is taken within half a turn of that of the last sample, then has the carrier of the orbit taken out.
    auto settle_phase = [&](double* values) {
        const double last = values[fit_n - 1];
        for (int s = 0; s < fit_n; ++s) values[s] = last + remainder(values[s] - last, 2.0 * kPi) - m * orbit[3][s];
    };
    double factors[10];
    attachment_factors(fit_n, factors);  // (of all the splines of the mode)
    // The mode's own of the first fits (its amplitude, its phase, its amplitude times the three functions of the NQC
    // amplitude), then the two functions of the NQC phase, which every mode reads.
    enum { kA, kPhase, kQ1, kQ2, kQ3, kP1, kP3, kOwn };
    const int of[kOwn] = {k, 6 + k, 12 + k, 18 + k, 24 + k, 30, 31};
    double value[kOwn], slope[kOwn], bend[kOwn];
    settle_phase(first[6 + k]);
    for (int i = 0; i < kOwn; ++i)
        attachment_spline(first[of[i]], fit_n, fit_x, &value[i], &slope[i], &bend[i], factors);
    if (k == 0) {  // (p1 and its rate at the attachment, for merger_last_kernel)
        fine[kFineWords - 2] = value[kP1];
        fine[kFineWords - 1] = slope[kP1];
    }
    const bool skip_mode =
        (m & 1) && fabs(m1 - m2) < 1e-4
        && ((fabs(g.chi1_att) < 1e-4 && fabs(g.chi2_att) < 1e-4) || fabs(g.chi1_att - g.chi2_att) < 1e-4);
    double c[5] = {0, 0, 0, 0, 0};
    if (!skip_mode) {
        double Q[3][3] = {{value[kQ1], value[kQ2], value[kQ3]},
                          {slope[kQ1], slope[kQ2], slope[kQ3]},
                          {bend[kQ1], bend[kQ2], bend[kQ3]}};
        double rhs[3] = {nu * hab - value[kA], nu * hd - slope[kA], nu * hdd - bend[kA]};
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
        const double P00 = -slope[kP1], P01 = -slope[kP3], P10 = -bend[kP1], P11 = -bend[kP3];
        double om = slope[kPhase], omd = bend[kPhase];
        if (om * omd > 0.0) {
            om = fabs(om);
            omd = fabs(omd);
        } else {
            om = fabs(om);
            omd = -fabs(omd);
        }
        const double r0 = fabs(wf) - om, r1 = fabs(wdf) - omd;
        const double det = P00 * P11 - P01 * P10;
        c[3] = (r0 * P11 - P01 * r1) / det;
        c[4] = (P00 * r1 - r0 * P10) / det;
    }
    for (int i = 0; i < 5; ++i) g.nqc[k][i] = c[i];
    // the second fits: the mode with the NQC, at the samples (nqc_factor)
    double amp[kFitMost], arg[kFitMost];
    for (int s = 0; s < fit_n; ++s) {
        const double r = orbit[0][s], pr = orbit[1][s], rO = r * orbit[2][s];
        const double mc1 = pr * pr / (rO * rO), mc2 = 1.0 / r, mc3 = 1.0 / (r * sqrt(r));
        const double along = pr / rO, cubed = pr * pr * pr / rO;
        const double size = 1.0 + mc1 * (c[0] + c[1] * mc2 + c[2] * mc3);
        const cplx h = modes[k][s] * (expi(c[3] * along + cubed * c[4]) * size);
        amp[s] = cabs_(h);
        arg[s] = carg_(h);
    }
    settle_phase(arg);
    double A, Ad, ph, om_fit, unused;
    attachment_spline(amp, fit_n, fit_x, &A, &Ad, &unused, factors);
    attachment_spline(arg, fit_n, fit_x, &ph, &om_fit, &unused, factors);
    const double om = (m & 1) ? wf : om_fit;
    g.att[k][0] = A;
    g.att[k][1] = Ad;
    g.att[k][2] = ph;
    g.att[k][3] = om;
    g.mr[k] = mr_setup(l, m, A, Ad, om, ph, g.af, g.mf, fits[5 * kFitModes + k], fits[6 * kFitModes + k],
                       fits[7 * kFitModes + k], fits[8 * kFitModes + k], g.qnm_rot, nu);
}

// A thread a row, after its modes: the mixed modes, what the fits of its antisymmetric modes take, and the length of
// its ringdown.
// asym [n]: what a row with antisymmetric modes keeps for their fits, which are not made here (the row has no such
// mode until asym_fits_kernel).
__global__ void __launch_bounds__(32)
    merger_last_kernel(int n, DynBuffers b, MergerBuffers mb, const PhysRow* phys, const int* skip, AsymRow* asym) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || (skip && skip[row])) return;
    MergerRow& g = mb.rows[row];  // of this thread alone
    if (g.status) return;
    const DynRow& d = b.rows[row];
    const double nu = d.pn.nu, m1 = d.pn.m1, m2 = d.pn.m2;
    const double* fine = mb.fine + (size_t)row * kFineWords;
    const double* fits = fine + kFineSamples;
    const double* wf = fits + 3 * kFitModes;
    const double *c1f = fits + 5 * kFitModes, *c2f = fits + 6 * kFitModes, *d1f = fits + 7 * kFitModes,
                 *d2f = fits + 8 * kFitModes;
    const double p1_att = fine[kFineWords - 2], p1d_att = fine[kFineWords - 1];
    // pySEOBNR eob/waveform/compute_MR.py: the mixed modes as compute_mixed_mode
    const int lm[2] = {3, 5}, mm[2] = {0, 2};
    for (int i = 0; i < 2; ++i) {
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
    // The antisymmetric modes have no amplitude until their fits are made (asym_fits_kernel), with numbers of
    // their ringdown that are finite. What those fits take from here: the times of the grid of the march
    // (pySEOBNR eob/waveform/compute_antisymmetric.py: compute_time_for_asym), and what this kernel has of the
    // attachment.
    for (int k = 0; k < 3; ++k)
        g.amr[k] = mr_setup(k + 2, k + 2, 0.0, 0.0, 0.0, 0.0, g.af, g.mf, 0.1, -1.0, 1.0, 1.0, g.qnm_rot, nu);
    if (!d.symmetric_only) {
        const double* ring = fine + kFineSamples + kFineFits;  // (merger_samples_kernel)
        const int nearest = (int)ring[32], last = (int)ring[33];
        AsymRow& a = asym[row];
        a.fine = fine_samples(g);
        a.grid = a.nearest = 0;
        if (last >= 3) {  // (a cubic needs four times)
            const int start = max(0, nearest - 12), stop = min(last, nearest + 12);
            g.asym_n = a.grid = stop - start + 1;
            g.asym_ia = a.nearest = nearest - start;
            for (int j = 0; j < a.grid; ++j) g.asym_t[j] = ring[(start + j) & 31];
        }
        const double q = m1 / m2;
        a.nu = (float)nu;
        a.chi_eff = (float)((q * g.chi1_att + g.chi2_att) / (1.0 + q));
        a.chi_a = (float)(0.5 * (g.chi1_att - g.chi2_att));
        for (int k = 0; k < 3; ++k) {  // ((l, l) is mode 0, 2, 4)
            a.fixed[0][k] = (float)c1f[2 * k];
            a.fixed[1][k] = (float)c2f[2 * k];
            a.fixed[2][k] = (float)d1f[2 * k];
            a.fixed[3][k] = (float)d2f[2 * k];
            a.wr[k] = (float)g.mr[2 * k].wr;
            a.wi[k] = (float)g.mr[2 * k].wi;
        }
        a.omega33 = (float)wf[2];
        a.p1 = (float)p1_att;
        a.p1_rate = (float)p1d_att;
    }
    // pySEOBNR eob/waveform/compute_hlms.py: compute_IMR_modes, a ringdown of 30 damping times
    {
        const double dt = g.dt;
        long long k0 = (long long)floor(g.t_attach / dt);
        if (fabs((k0 + 1) * dt - g.t_attach) < fabs(k0 * dt - g.t_attach)) k0 = k0 + 1;
        if (k0 * dt > g.t_attach) k0 -= 1;
        g.idx_match = (int)k0;
        const cplx w22 = conj(qnm_omega(2, 2, g.af, g.mf));
        const double ringdown_time = (double)(long long)(30.0 * (1.0 / w22.im));
        g.n_ring = (int)ceil(ringdown_time / dt);
        g.n_total = g.idx_match + 2 + (int)floor(ringdown_time / dt) + 10;
        if (g.n_total > phys[row].samples) g.status = 2;
    }
}

// ---------------------------------------------------------------- peak time (warp per row)
// pySEOBNR eob/utils/utils.py: estimate_time_max_amplitude
// estimate_time_max_amplitude: argmax of the samples, a not-a-knot spline through 65 samples
// around it (the global spline of pySEOBNR differs below 1e-15 there), its maximum on the
// 0.001 M grid within one step of the coarse peak.
SEOB_DEV void estimate_peak(int row, MergerBuffers mb) {
    const int lane = threadIdx.x & 31;
    MergerRow& g = mb.rows[row];
    const double* A = mb.amp + (size_t)row * mb.samples;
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
