// The spins of a row along its inspiral.
//
// The two spins and the axis of the orbit precess by the post-Newtonian equations of pn_native.cuh. Their solution
// is a function of the orbital frequency alone, so a row has it once, as a table, and every later stage reads the
// table at the frequencies it needs.
//
// The table is uniform in rho = omega^(-2/3), the radius of a Keplerian orbit of that frequency: kSpinDown steps from
// the reference frequency of the spins out to the start of the waveform and kSpinUp steps in to the merger, the same
// for every row. So a thread integrates one side of one row with steps it does not have to choose, the threads of a
// warp stay together, and a reader finds its place in the table by arithmetic.
#pragma once

#include "waveforms/seobnr/eob_pn.cuh"

namespace gwsl::seobnr {

#include "waveforms/seobnr/pn_dop853.inc"
#include "waveforms/seobnr/gen/pn_mass.inc"
}  // namespace gwsl::seobnr
#include "waveforms/seobnr/pn_native.cuh"
namespace gwsl::seobnr {

// pySEOBNR eob/dynamics/pn_evolution_opt.py: build_splines_PN, with compute_Lvec_35PN_vec_opt
// What the model reads of the axis and the spins: the unit axis, the spins over their masses squared, the orbital
// angular momentum, and the spins along the two.
SEOB_HD PnState pn_from_series(const double* y, double v, const PnRowIn& in) {
    PnState st;
    const vec3 L{y[0], y[1], y[2]}, S1{y[3], y[4], y[5]}, S2{y[6], y[7], y[8]};
    st.LNhat = L / norm3(L);
    st.chi1 = S1 / (in.m1 * in.m1);
    st.chi2 = S2 / (in.m2 * in.m2);
    st.chi1_LN = dot3(st.chi1, st.LNhat);
    st.chi2_LN = dot3(st.chi2, st.LNhat);
    st.Lvec = pn_Lvec(in.m1 / in.m2, in.nu, in.X1, in.X2, v, S1, S2, st.LNhat, dot3(S1, S1), dot3(S2, S2), dot3(S1, S2),
                      dot3(S1, st.LNhat), dot3(S2, st.LNhat));
    const vec3 Lhat = st.Lvec / norm3(st.Lvec);
    st.chi1_L = dot3(st.chi1, Lhat);
    st.chi2_L = dot3(st.chi2, Lhat);
    st.t = y[9];
    return st;
}

constexpr int kSpinUp = 48;    // steps from the reference to higher frequency
constexpr int kSpinDown = 64;  // steps from the reference to lower frequency
constexpr int kSpinKnots = kSpinUp + kSpinDown + 1;
constexpr int kSpinState = 9;               // the axis of the orbit, then the two spins times their masses squared
constexpr int kSpinWords = 2 * kSpinState;  // of a knot: the state, then its slope in rho
// pySEOBNR eob/dynamics/pn_evolution_opt.py: compute_quasiprecessing_PNdynamics_opt, the bound omega > 0.35 of its
// stopping test
// The table ends at this rho: omega = 0.35, where the model stops the equations.
constexpr double kSpinRhoEnd = 2.0137527074704766;
// Not pySEOBNR's rule: its stopping test (spinTaylor_stoppingTest, same function) ends the equations where the
// frequency turns. Here they end sooner, and on a knot of the table:
// The equations are trusted while the frequency rises at more than this part of its leading-order rate.
constexpr double kSpinRateFloor = 0.05;

// The grid of one row. Knot kSpinDown is the reference; knot kSpinDown + j is j steps towards the merger.
struct SpinGrid {
    double rho_ref, step_up, step_down;
    int first, last;  // the knots that the table has
};

// The real type of the table and of the steps that make it. The values are needed only to about 1e-5 (they turn the
// frame of the waveform and enter the Hamiltonian in small terms), but they must be smooth from one radius to the
// next: every order of the post-adiabatic expansion takes a slope in r of the order before, and near 11 M two
// orders multiply a point-to-point error by about four. The rounding of single precision (6e-8) ends as 4e-5 of the
// radial momentum there, so the table is in double precision.
#ifndef GWSL_SPIN_REAL
#define GWSL_SPIN_REAL double
#endif
using SpinReal = GWSL_SPIN_REAL;

struct SpinHistory {
    SpinGrid* grid;  // [n]
    SpinReal* y;     // [n][kSpinKnots][kSpinWords]
};

// The slope in rho of x = (axis, spin 1, spin 2, omega) from its slope in time. The frequency is kept as a state so
// that the slope depends on x alone. False where the post-Newtonian frequency has stopped rising.
template <class Real>
SEOB_HD bool spin_slope(const PnNativeOf<Real>& c, Real* x, Real* f) {
    pn_native_rhs(c, x, f);
    const Real v = cbrt(x[9]), v2 = v * v, v4 = v2 * v2, v11 = v4 * v4 * v2 * v;
    const Real omega_per_rho = Real(-1.5) * x[9] * v2;  // d omega / d rho = -(3/2) omega^(5/3)
    const bool rising = f[9] > Real(kSpinRateFloor) * c.pref * v11;
    const Real per_rho = omega_per_rho / f[9];
    // The axis is a direction: the part of its slope along itself only changes its length, which the equations
    // then divide out. Without that part the length stays one and the steps keep their order.
    const Real along = f[0] * x[0] + f[1] * x[1] + f[2] * x[2];
#pragma unroll
    for (int j = 0; j < 3; ++j) f[j] -= along * x[j];
#pragma unroll
    for (int j = 0; j < kSpinState; ++j) f[j] *= per_rho;
    f[9] = omega_per_rho;
    return rising;
}

// A stage of the Dormand-Prince 8 step: the state after the stages named, and its slope.
template <class Real, int I, int... Previous>
SEOB_HD bool spin_stage(const PnNativeOf<Real>& c, const Real* x, Real h, Real k[][10], Real* next) {
#pragma unroll
    for (int j = 0; j < 10; ++j) {
        Real sum = 0;
        ((sum += Real(kDopA[I][Previous]) * k[Previous][j]), ...);
        next[j] = x[j] + h * sum;
    }
    return spin_slope(c, next, k[I]);
}

// One side of the table of a row: steps of h in rho from the reference (h < 0 towards the merger). knots: the words
// of the reference knot, which the knot `toward` (+1 or -1) places away follows. Returns the steps made: fewer than
// asked where the equations end first.
template <class Real>
SEOB_HD int spin_side(const PnRowIn& p, const PnNativeOf<Real>& c, double rho_ref, double step, int steps, int toward,
                      bool write_reference, Real* knots) {
    const double m1 = p.m1 * p.m1, m2 = p.m2 * p.m2;
    Real x[10] = {0,
                  0,
                  1,
                  Real(p.chi1[0] * m1),
                  Real(p.chi1[1] * m1),
                  Real(p.chi1[2] * m1),
                  Real(p.chi2[0] * m2),
                  Real(p.chi2[1] * m2),
                  Real(p.chi2[2] * m2),
                  Real(p.omega_ref)};
    Real k[13][10], x1[10];
    const Real h = Real(step);
    bool fine = spin_slope(c, x, k[0]);
    if (write_reference)
        for (int j = 0; j < kSpinState; ++j) {
            knots[j] = x[j];
            knots[kSpinState + j] = k[0][j];
        }
    int made = 0;
    for (int at = 1; at <= steps && fine; ++at) {
        fine &= spin_stage<Real, 1, 0>(c, x, h, k, x1);
        fine &= spin_stage<Real, 2, 0, 1>(c, x, h, k, x1);
        fine &= spin_stage<Real, 3, 0, 2>(c, x, h, k, x1);
        fine &= spin_stage<Real, 4, 0, 2, 3>(c, x, h, k, x1);
        fine &= spin_stage<Real, 5, 0, 3, 4>(c, x, h, k, x1);
        fine &= spin_stage<Real, 6, 0, 3, 4, 5>(c, x, h, k, x1);
        fine &= spin_stage<Real, 7, 0, 3, 4, 5, 6>(c, x, h, k, x1);
        fine &= spin_stage<Real, 8, 0, 3, 4, 5, 6, 7>(c, x, h, k, x1);
        fine &= spin_stage<Real, 9, 0, 3, 4, 5, 6, 7, 8>(c, x, h, k, x1);
        fine &= spin_stage<Real, 10, 0, 3, 4, 5, 6, 7, 8, 9>(c, x, h, k, x1);
        fine &= spin_stage<Real, 11, 0, 3, 4, 5, 6, 7, 8, 9, 10>(c, x, h, k, x1);
        fine &= spin_stage<Real, 12, 0, 5, 6, 7, 8, 9, 10, 11>(c, x, h, k, x1);
#pragma unroll
        for (int j = 0; j < 10; ++j) fine &= isfinite(x1[j]);
        if (!fine) break;
        const double rho = rho_ref + at * step;
        x1[9] = Real(1.0 / (rho * sqrt(rho)));  // the frequency of the knot, exactly
        Real* knot = knots + (ptrdiff_t)toward * at * kSpinWords;
#pragma unroll
        for (int j = 0; j < 10; ++j) {
            if (j < kSpinState) {
                knot[j] = x1[j];
                knot[kSpinState + j] = k[12][j];
            }
            x[j] = x1[j];
            k[0][j] = k[12][j];
        }
        made = at;
    }
    return made;
}

// The grid of a row, before its table is made. up, down: its steps each way (fewer than the table holds: coarser).
SEOB_HD SpinGrid spin_grid(const PnRowIn& p, int up = kSpinUp, int down = kSpinDown) {
    SpinGrid g;
    const double v_ref = cbrt(p.omega_ref), v_lo = cbrt(p.omega_lo);
    g.rho_ref = 1.0 / (v_ref * v_ref);
    g.step_up = (g.rho_ref - kSpinRhoEnd) / up;
    g.step_down = p.omega_lo < p.omega_ref ? (1.0 / (v_lo * v_lo) - g.rho_ref) / down : 0.0;
    g.first = g.last = kSpinDown;
    return g;
}

// The orbital frequency of the last knot of the table: the model follows an orbit no further.
SEOB_HD double spin_last_omega(const SpinGrid& g) {
    const double rho = g.rho_ref - (g.last - kSpinDown) * g.step_up;
    return 1.0 / (rho * sqrt(rho));
}

// A place in the table of a row: the four knots around an orbital frequency, on its side of the reference, with the
// weights of their states (w) and of their slopes (u) in the polynomial of degree seven through them, and the same
// for the slope in rho of that polynomial (dw, du). Past an end of the table the place is that end.
// R: the real type of the weights (that of the table that is read with them).
template <class R>
struct SpinPlaceOf {
    int knot;
    bool past;  // the frequency is past an end of the table
    R w[4], u[4], dw[4], du[4];
};
using SpinPlace = SpinPlaceOf<SpinReal>;
// place: in knots (kSpinDown is the reference). inner: on the knots from the reference towards the merger.
template <class R = SpinReal>
SEOB_HD SpinPlaceOf<R> spin_place_at(const SpinGrid& g, double place, bool inner) {
    const int lo = inner ? kSpinDown : g.first, hi = inner ? g.last : kSpinDown;
    const double step = inner ? g.step_up : g.step_down;
    SpinPlaceOf<R> p;
    p.past = !(place >= (double)lo && place <= (double)hi);
    place = fmin(fmax(place, (double)lo), (double)hi);
    p.knot = min(max((int)place - 1, lo), hi - 3);
    const R s = R(place - p.knot), sixth = R(1.0 / 6.0), half = R(0.5), back = R(-step);
    // the cubics that are one at a knot and zero at the three others, for knots one apart, and their slopes
    const R a0 = s, a1 = s - 1, a2 = s - 2, a3 = s - 3;
    const R l[4] = {-sixth * a1 * a2 * a3, half * a0 * a2 * a3, -half * a0 * a1 * a3, sixth * a0 * a1 * a2};
    const R dl[4] = {-sixth * (a2 * a3 + a1 * a3 + a1 * a2), half * (a2 * a3 + a0 * a3 + a0 * a2),
                     -half * (a1 * a3 + a0 * a3 + a0 * a1), sixth * (a1 * a2 + a0 * a2 + a0 * a1)};
    const R at[4] = {a0, a1, a2, a3}, tilt[4] = {R(11.0 / 3.0), 1, -1, R(-11.0 / 3.0)};  // -2 l_k'(k)
    const R per_place = R(-1.0 / step);  // a place towards the merger is -step of rho
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const R q = l[k] * l[k], dq = 2 * l[k] * dl[k], head = 1 + tilt[k] * at[k];
        p.w[k] = head * q;
        p.u[k] = back * at[k] * q;
        p.dw[k] = per_place * (tilt[k] * q + head * dq);
        p.du[k] = q + at[k] * dq;
    }
    return p;
}
// v: the cube root of the orbital frequency.
template <class R = SpinReal>
SEOB_HD SpinPlaceOf<R> spin_place(const SpinGrid& g, double v) {
    const double rho = 1.0 / (v * v);
    const bool inner = rho <= g.rho_ref || g.first > kSpinDown - 3;
    return spin_place_at<R>(g, kSpinDown + (g.rho_ref - rho) / (inner ? g.step_up : g.step_down), inner);
}
// The state of the model at a place. y: the table of the row.
SEOB_HD PnState spin_at(const SpinPlace& p, const SpinReal* y, const PnRowIn& in, double v) {
    const SpinReal* knot = y + (size_t)p.knot * kSpinWords;
    double x[10];
#pragma unroll
    for (int j = 0; j < kSpinState; ++j) {
        SpinReal sum = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            sum = fma(p.w[k], knot[k * kSpinWords + j], fma(p.u[k], knot[k * kSpinWords + kSpinState + j], sum));
        x[j] = sum;
    }
    x[9] = 0.0;
    return pn_from_series(x, v, in);
}
SEOB_HD PnState spin_at(const SpinGrid& g, const SpinReal* y, const PnRowIn& in, double omega) {
    const double v = cbrt(omega);
    return spin_at(spin_place(g, v), y, in, v);
}
// One read of the table near a frequency: the state there and its slope in rho. The state at a frequency close by
// is then along that slope, with no further read. Past an end of the table the state stays that of the end.
// turn2: the square of the fastest rate at which the axis or a spin turns there (radians for 1 M of rho; from half
// a radian on most rows to a few radians for unequal masses with large spins in the plane of the orbit).
struct SpinNear {
    double rho, turn2, y[kSpinState], slope[kSpinState];
};
SEOB_HD SpinNear spin_near(const SpinGrid& g, const SpinReal* y, double omega) {
    const double v = cbrt(omega);
    const SpinPlace p = spin_place(g, v);
    const SpinReal* knot = y + (size_t)p.knot * kSpinWords;
    SpinNear o;
    o.rho = 1.0 / (v * v);
#pragma unroll
    for (int j = 0; j < kSpinState; ++j) {
        SpinReal state = 0, slope = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const SpinReal value = knot[k * kSpinWords + j], rate = knot[k * kSpinWords + kSpinState + j];
            state = fma(p.w[k], value, fma(p.u[k], rate, state));
            slope = fma(p.dw[k], value, fma(p.du[k], rate, slope));
        }
        o.y[j] = state;
        o.slope[j] = p.past ? 0.0 : (double)slope;
    }
    o.turn2 = 0.0;
#pragma unroll
    for (int k = 0; k < kSpinState; k += 3) {
        const double size2 = o.y[k] * o.y[k] + o.y[k + 1] * o.y[k + 1] + o.y[k + 2] * o.y[k + 2];
        const double rate2 =
            o.slope[k] * o.slope[k] + o.slope[k + 1] * o.slope[k + 1] + o.slope[k + 2] * o.slope[k + 2];
        if (rate2 > o.turn2 * size2) o.turn2 = rate2 / size2;
    }
    return o;
}
// Whether the spins have turned by more than 1e-5 rad between the read and this frequency. Along the slope they are
// then off by less than 1e-10, which is what a read of the table is good to, and the table is read again otherwise.
SEOB_HD bool spin_far(const SpinNear& near, double omega) {
    const double v = cbrt(omega), moved = 1.0 / (v * v) - near.rho;
    return near.turn2 * moved * moved > 1e-10;
}
SEOB_HD PnState spin_at(const SpinNear& near, const PnRowIn& in, double omega) {
    const double v = cbrt(omega), moved = 1.0 / (v * v) - near.rho;
    double x[10];
#pragma unroll
    for (int j = 0; j < kSpinState; ++j) x[j] = fma(moved, near.slope[j], near.y[j]);
    x[9] = 0.0;
    return pn_from_series(x, v, in);
}
// The axis of the orbit at a place (not of unit length to the last digits) and its slope in rho.
SEOB_HD void spin_axis(const SpinPlace& p, const SpinReal* y, vec3* axis, vec3* slope) {
    const SpinReal* knot = y + (size_t)p.knot * kSpinWords;
    SpinReal a[3] = {0, 0, 0}, d[3] = {0, 0, 0};
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const SpinReal value = knot[k * kSpinWords + j], rate = knot[k * kSpinWords + kSpinState + j];
            a[j] = fma(p.w[k], value, fma(p.u[k], rate, a[j]));
            d[j] = fma(p.dw[k], value, fma(p.du[k], rate, d[j]));
        }
    *axis = {a[0], a[1], a[2]};
    *slope = {d[0], d[1], d[2]};
}

}  // namespace gwsl::seobnr
