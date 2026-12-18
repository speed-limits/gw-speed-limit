// What the orbit of a row starts from: its set-up, the Hamiltonian on jets, the starting conditions of the model
// and the memory of the rows. The orbit itself is in orbit.cuh. The Hamiltonian is the split form of
// gen/ham_split.inc: row constants R once per row, spin constants S once per step, the fast part per evaluation.
#pragma once

#include <cstddef>

#include "waveforms/seobnr/eob_flux.cuh"
#include "waveforms/seobnr/eob_hamiltonian.cuh"
#include "waveforms/seobnr/ham_native.cuh"
#include "waveforms/seobnr/eob_remnant.cuh"
#include "waveforms/seobnr/spins.cuh"

namespace gwsl::seobnr {

constexpr int kOdeCap = 768;  // knots of the orbital evolution (a row has at most some 300)
constexpr int kOrbitPoints = kOdeCap + 1;
// A point of the orbit: its start, then the end of every knot. Between two points each value is the cubic of the
// spline through the points of the row. The second derivatives (M) are single precision: they give the cubic part
// of a knot, some 1e-2 of the change of the value over it at most, and a knot still ends exactly where the next one
// starts. A point is 128 bytes, one line of the cache: a reader of a knot has two lines, and the fits of a row pass
// its points twice and nothing else.
constexpr int kOrbitValues = 9;
enum OrbitValue { kAtR, kAtPhi, kAtPrst, kAtPphi, kAtOmega, kAtH, kAtCirc, kAtChi1, kAtChi2 };
struct alignas(32) OrbitPoint {
    double t;
    double y[kOrbitValues];
    float M[kOrbitValues];
    float upper;  // of the sweep that makes M (knot_moments)
    double spare;
};
static_assert(sizeof(OrbitPoint) == 128, "a point of the orbit is one line of the cache");

// The spline between two points at the part th of the knot (0 at `from`, 1 at `to`): the weights of the two values
// and of the two second derivatives.
struct KnotWeights {
    double left, right, bend_left, bend_right;
};
SEOB_HD KnotWeights knot_weights(double h, double th) {
    const double a = 1.0 - th, sixth = h * h / 6.0;
    return {a, th, (a * a * a - a) * sixth, (th * th * th - th) * sixth};
}
SEOB_HD KnotWeights knot_weights(const OrbitPoint& from, const OrbitPoint& to, double t) {
    const double h = to.t - from.t;
    return knot_weights(h, (t - from.t) / h);
}
SEOB_HD double knot_value(const OrbitPoint& from, const OrbitPoint& to, const KnotWeights& w, int value) {
    return w.left * from.y[value] + w.right * to.y[value]
           + (w.bend_left * (double)from.M[value] + w.bend_right * (double)to.M[value]);
}
// Its slope in th, and in time.
SEOB_HD double knot_slope(const OrbitPoint& from, const OrbitPoint& to, double th, int value) {
    const double h = to.t - from.t, a = 1.0 - th;
    const double bends = (1.0 - 3.0 * a * a) * (double)from.M[value] + (3.0 * th * th - 1.0) * (double)to.M[value];
    return to.y[value] - from.y[value] + bends * (h * h / 6.0);
}
SEOB_HD double knot_rate(const OrbitPoint& from, const OrbitPoint& to, double t, int value) {
    const double h = to.t - from.t;
    return knot_slope(from, to, (t - from.t) / h, value) / h;
}
// The knot of a time: the last one that starts at or before it (the first knot for a time before the orbit).
// near: a knot close to it, from which the points are walked (a reader that knows about where its time is reads the
// points around it and no others); negative: none is known, and the knot is found by halving.
SEOB_HD int knot_of(const OrbitPoint* points, int count, double t, int near = -1) {
    if (near < 0) {
        int lo = 0, hi = count - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (points[mid].t <= t) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    }
    int knot = min(max(near, 0), count - 1);
    while (knot > 0 && points[knot].t > t) --knot;
    while (knot + 1 < count && points[knot + 1].t <= t) ++knot;
    return knot;
}

// The time, the orbital phase and the second derivative of its spline at the points of the orbits of a chunk of
// rows, side by side, each [rows][kOrbitPoints]: what a reader reads that walks an orbit or looks a time up in it.
// A point of the orbit is two lines of the cache, and the points of the rows of a call are more than the cache
// holds, so a walk of the points waits for the memory at every point; these are a line for eight points.
// h, dphi: the length of the knot that starts at a point and the change of the phase over it, in single precision
// (a reader of a knot then has no difference of doubles to make). (knot_fits_kernel makes them from the points.)
struct KnotTrack {
    double* t;
    double* phi;
    float* h;
    float* dphi;
    float* bend;
};
SEOB_HD KnotTrack row_track(const KnotTrack& track, int row) {
    const size_t first = (size_t)row * kOrbitPoints;
    return {track.t + first, track.phi + first, track.h + first, track.dphi + first, track.bend + first};
}
// (knot_of, from the times alone)
SEOB_HD int knot_of(const double* times, int count, double t, int near = -1) {
    if (near < 0) {
        int lo = 0, hi = count - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (times[mid] <= t) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    }
    int knot = min(max(near, 0), count - 1);
    while (knot > 0 && times[knot] > t) --knot;
    while (knot + 1 < count && times[knot + 1] <= t) ++knot;
    return knot;
}

// The amplitudes that the generated flux reads: the terms of the flux table of the row, in their fixed order.
constexpr int kPaAmplitudes = kFluxEntriesMax + 21;

struct PhysRow {
    double m1, m2;
    double chi1[3], chi2[3];
    double f_min, f_ref;
    double dt;
    int symmetric_only;  // the model without its antisymmetric modes (pySEOBNR's default)
    int samples;         // of the segment of the event: a waveform with more has no place in it
};
struct CondRow {
    double fstart, f_min_eff, textra1, f_isco6;
    int swapped;
};
struct DynRow {
    PnRowIn pn;
    double R[kHamRow];
    double omega_start;
    int status, symmetric_only;
};
// The real type of the flux where the orbit integrates it. The flux sets how fast the orbit shrinks; it is a sum of
// smooth terms of one sign, and single precision gives it to a few parts in ten million, which moves the phase of an
// orbit by about 1e-5 rad. (The post-adiabatic expansion takes slopes of what the flux made: it has the flux in
// double precision whatever this is.)
#ifndef GWSL_FLUX_REAL
#define GWSL_FLUX_REAL float
#endif
using FluxReal = GWSL_FLUX_REAL;

struct DynBuffers {
    SpinHistory spins;  // the spins of every row (spins.cuh)
    DynRow* rows;
    CondRow* cond;
    FluxTable* flux;
    FluxEntry* scratch;
    double* amplitudes;         // [rows][kPaAmplitudes]: of the flux of a row with unequal masses
    FluxReal* amplitudes_flux;  // the same, in the real type of the flux
    OrbitPoint* ode;            // [rows][kOrbitPoints]: the points of the orbit of a row
    int* ode_count;             // [rows]: its knots (one less than its points)
    double* ode_info;           // [rows][8]
};
SEOB_HD OrbitPoint* orbit_points(const DynBuffers& b, int row) { return b.ode + (size_t)row * kOrbitPoints; }

// LAL: G_SI and C_SI. The five bounds below are LALSimulation's (LALSimInspiral.c).
constexpr double kGSI = 6.67430e-11, kCSI = 299792458.0;
// LALSimulation: XLALSimInspiralChirpTimeBound
SEOB_HD double chirp_time_bound(double f, double m1, double m2, double s1, double s2) {
    const double M = m1 + m2, eta = m1 * m2 / (M * M);
    const double chi = fabs(fabs(s1) > fabs(s2) ? s1 : s2);
    const double Ms = M * kGSI / (kCSI * kCSI * kCSI);
    const double c0 = fabs(-5.0 * Ms / (256.0 * eta));
    const double c2 = 7.43 / 2.52 + 11.0 / 3.0 * eta, c3 = (226.0 / 15.0) * chi;
    const double c4 = 30.58673 / 5.08032 + 54.29 / 5.04 * eta + 61.7 / 7.2 * eta * eta;
    const double v = cbrt(kPi * kGSI * M * f) / kCSI;
    return c0 * pow(v, -8) * (1.0 + (c2 + (c3 + c4 * v) * v) * v * v);
}
// LALSimulation: XLALSimInspiralMergeTimeBound
SEOB_HD double merge_time_bound(double m1, double m2) {
    return 2.0 * kPi * (9.0 * (m1 + m2) * kMrsunSI / kMsunSI) / (kCSI / 3.0);
}
// LALSimulation: XLALSimInspiralRingdownTimeBound
SEOB_HD double ringdown_time_bound(double M, double s) {
    const double omega = (1.5251 - 1.1568 * pow(1.0 - s, 0.1292)) / (M * kMtsunSI / kMsunSI);
    return 11.0 * 2.0 * (0.7 + 1.4187 * pow(1.0 - s, -0.4990)) / omega;
}
// LALSimulation: XLALSimInspiralFinalBlackHoleSpinBound
SEOB_HD double final_spin_bound(double s1z, double s2z) {
    double s = fmax(fmax(0.686 + 0.15 * (s1z + s2z), fabs(s1z)), fabs(s2z));
    return fmin(s, 0.998);
}
// LALSimulation: XLALSimInspiralChirpStartFrequencyBound
SEOB_HD double chirp_start_frequency_bound(double tchirp, double m1, double m2) {
    const double M = m1 + m2, eta = m1 * m2 / (M * M);
    const double c0 = 1.0 / (8.0 * kPi * M * kGSI / (kCSI * kCSI * kCSI));
    return c0 * pow(5.0 * M * (kMtsunSI / kMsunSI) / (eta * tchirp), 3.0 / 8.0);
}

// The spin constants of one step at orbital frequency omega.
struct StepSpins {
    double S[kHamSpin];
    double chiS, chiA;
    PnState st;
};
// R: the constants of the Hamiltonian of the row; pn: its masses.
SEOB_HD void step_spin_constants(const double* R, const PnRowIn& pn, StepSpins& o) {
    const double X1 = pn.X1, X2 = pn.X2;
    const double ap = o.st.chi1_LN * X1 + o.st.chi2_LN * X2, am = o.st.chi1_LN * X1 - o.st.chi2_LN * X2;
    ham_spin(R, o.st.chi1.x, o.st.chi1.y, o.st.chi1.z, o.st.chi2.x, o.st.chi2.y, o.st.chi2.z, o.st.chi1_LN,
             o.st.chi2_LN, o.st.chi1_L, o.st.chi2_L, dSO_fit(pn.nu, ap, am), o.S);
    o.chiS = 0.5 * (o.st.chi1_LN + o.st.chi2_LN);
    o.chiA = 0.5 * (o.st.chi1_LN - o.st.chi2_LN);
}
SEOB_HD void step_spin_constants(const DynRow& d, StepSpins& o) { step_spin_constants(d.R, d.pn, o); }
// At pr*=0 the radial kinetic term and Q vanish. A, Bp, Bnpa and Hodd are
// independent of pr*, so the same potentials also give dH/dL on the circular orbit.
SEOB_HD double circular_omega(const HamPot<Jet<double, 3>>& p, double r, double L, const double* R, const double* S) {
    const double ur = 1.0 / r;
    const double angular = (p.Bnpa.v * S[29] + p.Bp.v) * ur * ur;
    const double even = sqrt(p.A.v * (1.0 + L * L * angular));
    const double root = sqrt(1.0 + R[58] * (even + p.Hodd.v - 1.0));
    return (p.A.v * L * angular / even + p.Hodd.d[2]) / root;
}

// H, xi, gradient, omega and omega_circ on one thread.
SEOB_HD SEOB_BIG HamEval ham_eval2(double r, double prst, double L, const double* R, const double* S) {
    using J = Jet<double, 3>;
    const HamPot<J> p = ham_fast_seeded<J>(J(r, 0), J(prst, 1), J(L, 2), R, S);
    return {p.H.v, p.xi.v, p.H.d[0], p.H.d[1], p.H.d[2], circular_omega(p, r, L, R, S)};
}

// The PA grid keeps r fixed while its spin state and momenta evolve. The
// nonspinning potentials and their radial derivatives are constant at each node.
struct PaRadial {
    double Dbpm, dDbpm, Apm, dApm;
    template <int N>
    SEOB_HD HamRadial<Jet<double, N>> operator()(const Jet<double, N>& r, const Jet<double, N>&, const double*) const {
        Jet<double, N> D(Dbpm), A(Apm);
        for (int i = 0; i < N; ++i) {
            D.d[i] = dDbpm * r.d[i];
            A.d[i] = dApm * r.d[i];
        }
        return {D, A};
    }
};

struct HamPA {
    double H, xi, A, Bnp, Bnpa, Q, Heven, Hodd, Bp;
    double dAdr, dBnpdr, dBnpadr, dxidr, dQdr, dQdprst, dHodddr, dBpdr;
    double omega, omega_circ;
};

// The same from the native form (ham_native.cuh) at a node of the post-adiabatic grid.
SEOB_HD_FLAT HamPA ham_pa_native(double r, double prst, double L, const double* R, const double* S, const PaRadial& g) {
    const HamFull f = ham_native_node(r, prst, L, R, S, g.Apm, g.dApm, g.Dbpm, g.dDbpm);
    HamPA o;
    o.H = f.H;
    o.xi = f.xi;
    o.A = f.A;
    o.Bnp = f.Bnp;
    o.Bnpa = f.Bnpa;
    o.Q = f.Q;
    o.Heven = f.Heven;
    o.Hodd = f.Hodd;
    o.Bp = f.Bp;
    o.dAdr = f.dA;
    o.dBnpdr = f.dBnp;
    o.dBnpadr = f.dBnpa;
    o.dxidr = f.dxi;
    o.dQdr = f.dQdr;
    o.dQdprst = f.dQdp;
    o.dHodddr = f.dHodd;
    o.dBpdr = f.dBp;
    o.omega = f.omega;
    o.omega_circ = f.omega_circ;
    return o;
}

// pySEOBNR eob/dynamics/initial_conditions_aligned_precessing.py: IC_cons_augm.
// (r0, pphi0) of computeIC_augm by Newton with the exact Hessian (second-order jets).
SEOB_HD SEOB_BIG bool ic_conservative2(double omega, const double* R, const double* S, double* r_out, double* L_out) {
    using J = Jet<double, 2>;
    using JJ = Jet<J, 2>;
    double r = pow(omega, -2.0 / 3.0), L = sqrt(r);
    for (int it = 0; it < 60; ++it) {
        const HamPot<JJ> p = ham_fast_seeded<JJ>(JJ(J(r, 0), 0), JJ(0.0), JJ(J(L, 1), 1), R, S);
        const double Hr = p.H.d[0].v, HL = p.H.d[1].v;
        const double Hrr = p.H.d[0].d[0], HrL = p.H.d[0].d[1], HLL = p.H.d[1].d[1];
        const double F0 = HL - omega, F1 = Hr, det = HrL * HrL - HLL * Hrr;
        if (det == 0.0 || !isfinite(det)) return false;
        const double dr = (-F0 * HrL + F1 * HLL) / det, dL = (-F1 * HrL + F0 * Hrr) / det;
        r += dr;
        L += dL;
        if (fabs(dr) < 1e-14 * fabs(r) && fabs(dL) < 1e-14 * fabs(L)) break;
    }
    *r_out = r;
    *L_out = L;
    return isfinite(r) && isfinite(L);
}
// pySEOBNR eob/dynamics/initial_conditions_aligned_precessing.py: IC_diss_augm
SEOB_HD SEOB_BIG double ic_pr_residual2(double pr, double r, double L, const double* R, const StepSpins& sp,
                                        const FluxTable& ft) {
    using J = Jet<double, 2>;
    using JJ = Jet<J, 2>;
    const HamPot<JJ> p = ham_fast_seeded<JJ>(JJ(J(r, 0), 0), JJ(pr), JJ(J(L, 1), 1), R, sp.S);
    const double dLdr = -p.H.d[0].d[0] / p.H.d[0].d[1];
    const HamEval e = ham_eval2(r, pr, L, R, sp.S);
    const double nu = R[0];
    const double flux = flux_thread(ft, e.omega, e.omega_circ, nu * e.H, L, sp.chiS, sp.chiA) / nu;
    const RRForce f = rr_from_flux(flux, e.omega, pr, L);
    return f.Fphi / (e.xi * dLdr) - e.dHdprst;
}
// pySEOBNR eob/dynamics/initial_conditions_aligned_precessing.py: computeIC_augm, its bracket [-3e-2, 0]
SEOB_HD double ic_pr2(double r, double L, const double* R, const StepSpins& sp, const FluxTable& ft) {
    double a = -3e-2, b = 0.0;
    double fa = ic_pr_residual2(a, r, L, R, sp, ft), fb = ic_pr_residual2(b, r, L, R, sp, ft);
    for (int it = 0; it < 200 && fabs(b - a) > 1e-14 + 1e-12 * fabs(b); ++it) {
        const double c = (a * fb - b * fa) / (fb - fa), fc = ic_pr_residual2(c, r, L, R, sp, ft);
        if ((fc > 0) == (fb > 0)) {
            fa *= 0.5;
        } else {
            a = b;
            fa = fb;
        }
        b = c;
        fb = fc;
    }
    return b;
}
// ---------------------------------------------------------------- set-up (thread per row)
// The constants of a row from its source: the masses in units of the total mass, the frequencies where the waveform
// and the spins start, the constants of the Hamiltonian and the table of the flux. A row without a binary (a
// padding row of the sampler's batch) gets status 1 and no work downstream.
// The amplitudes of a row as they come, in double precision and in the real type of the flux: a place for the
// entries of flux_entries_unequal that keeps their values alone.
struct AmplitudesOnly {
    double* values;
    FluxReal* flux_values;
    struct Slot {
        double* value;
        FluxReal* flux_value;
        SEOB_HD void operator=(const FluxEntry& e) const {
            *value = e.val;
            *flux_value = (FluxReal)e.val;
        }
    };
    SEOB_HD Slot operator[](int i) const { return {values + i, flux_values + i}; }
};
// amplitudes, flux_amplitudes [kPaAmplitudes]: of the row. table: the table of the flux is made whatever the
// masses. Without it a row with unequal masses has its amplitudes and the head of its table only, which is all that
// its flux and its modes read (the sorted entries are for equal masses and for the start of a whole orbit, whose
// rows get them from flux_table_kernel): a tenth of the memory that the row writes with the table.
SEOB_HD void setup_row(PhysRow p, DynRow& d, CondRow& c, FluxTable& flux, FluxEntry* scratch, double* amplitudes,
                       FluxReal* flux_amplitudes, bool table) {
    memset(&d, 0, sizeof(d));
    d.status = 1;
    if (!(p.m1 > 0.0 && p.m2 > 0.0)) return;
    c.swapped = p.m1 < p.m2;
    if (c.swapped) {
        const double t = p.m1;
        p.m1 = p.m2;
        p.m2 = t;
        for (int k = 0; k < 3; ++k) {
            const double s = p.chi1[k];
            p.chi1[k] = p.chi2[k];
            p.chi2[k] = s;
        }
    }
    // LALSimulation gwsignal (waveform_conditioning.py: generate_conditioned_fd_waveform_from_td, as
    // XLALSimInspiralFD): the waveform starts early enough for its tapers, 10% of the chirp time and 3 cycles
    const double Mt = p.m1 + p.m2, m1kg = p.m1 * kMsunSI, m2kg = p.m2 * kMsunSI;
    const double fisco9 = 1.0 / (pow(9.0, 1.5) * kPi * Mt * kMtsunSI);
    const double fmn = fmin(p.f_min, fisco9);
    const double tchirp = chirp_time_bound(fmn, m1kg, m2kg, p.chi1[2], p.chi2[2]);
    const double tmerge =
        merge_time_bound(m1kg, m2kg) + ringdown_time_bound(Mt * kMsunSI, final_spin_bound(p.chi1[2], p.chi2[2]));
    const double textra = 3.0 / fmn;
    c.fstart = chirp_start_frequency_bound(1.1 * tchirp + tmerge + textra, m1kg, m2kg);
    c.f_min_eff = fmn;
    c.textra1 = 0.1 * tchirp + textra;
    c.f_isco6 = 1.0 / (pow(6.0, 1.5) * kPi * Mt * kMtsunSI);
    const double q = p.m1 / p.m2, m1 = q / (1.0 + q), m2 = 1.0 / (1.0 + q), nu = fmin(m1 * m2, 0.25);
    d.pn.m1 = m1;
    d.pn.m2 = m2;
    d.pn.nu = nu;
    d.pn.X1 = m1;
    d.pn.X2 = m2;
    for (int k = 0; k < 3; ++k) {
        d.pn.chi1[k] = p.chi1[k];
        d.pn.chi2[k] = p.chi2[k];
    }
    // pySEOBNR models/SEOBNRv5HM.py: SEOBNRv5PHM_opt.__init__. No start inside 10.5 M; and where the reference
    // frequency is below the starting frequency that was asked for, the start is the reference.
    const double om_asked = kPi * c.fstart * Mt * kMtsunSI;
    double om_start = om_asked;
    if (pow(om_start, -2.0 / 3.0) < 10.5) om_start = pow(10.5, -1.5);
    const double om_ref = kPi * p.f_ref * Mt * kMtsunSI;
    const double f_start = om_asked / (Mt * kMtsunSI * kPi);
    if (fabs(p.f_ref - f_start) > 1e-10 && p.f_ref < f_start) om_start = om_ref;
    d.omega_start = om_start;
    d.symmetric_only = p.symmetric_only;
    d.pn.omega_ref = om_ref;
    // pySEOBNR eob/dynamics/integrate_ode_prec.py: compute_dynamics_quasiprecessing, the spins from 0.9 omega_start
    d.pn.omega_lo = 0.9 * om_start;
    ham_row(nu, a6_fit(nu), m1, m2, m1 - m2, 0.0, d.R);
    d.status = 0;
    const double dm = (m1 - m2) / (m1 + m2);  // (as flux_table_build has it)
    if (!table && dm * dm != 0.0) {
        flux_entries_unequal(m1 * m2 / ((m1 + m2) * (m1 + m2)), dm, AmplitudesOnly{amplitudes, flux_amplitudes});
        flux_table_head(m1, m2, flux);
        return;
    }
    flux_table_build(m1, m2, flux, scratch);
    for (int j = 0; j < kPaAmplitudes; ++j) {
        amplitudes[j] = scratch[j].val;
        flux_amplitudes[j] = (FluxReal)scratch[j].val;
    }
}
// skip [n], or null: a row with a value other than zero there is left as it is. table: see setup_row.
__global__ void setup_kernel(const PhysRow* in, int n, DynBuffers b, const int* skip = nullptr, bool table = true) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (skip && skip[i])) return;
    DynRow d;
    CondRow c;
    setup_row(in[i], d, c, b.flux[i], b.scratch + (size_t)i * kFluxCap, b.amplitudes + (size_t)i * kPaAmplitudes,
              b.amplitudes_flux + (size_t)i * kPaAmplitudes, table);
    if (!d.status) b.cond[i] = c;
    b.rows[i] = d;
}
// The table of the flux of the rows that setup_kernel left without one. skip [n]: a row with a value other than
// zero there is left as it is.
__global__ void flux_table_kernel(int n, DynBuffers b, const int* skip) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || skip[i] || b.rows[i].status) return;
    flux_table_build(b.rows[i].pn.m1, b.rows[i].pn.m2, b.flux[i], b.scratch + (size_t)i * kFluxCap);
}

// ---------------------------------------------------------------- the flux of a row with unequal masses
// Table: FluxTable, or a struct with its prefix_abs and equal_mass.
template <int L, int M, class Table, class Real>
SEOB_DEV Real pa_mode_power(const Table& t, const FluxSharedOf<Real>& f, Real rho, Real fre, Real fim) {
    constexpr int eps = (L + M) & 1, mi = L * (L - 1) / 2 - 1 + M - 1;
    Real rl = rho;
#pragma unroll
    for (int i = 1; i < L; ++i) rl *= rho;
    const Real real = t.equal_mass && (M & 1) ? fre : rl + fre;
    const Real rho2 = real * real + fim * fim;
    const Real k = M * f.a, k2 = (M * M) * f.a2;
    Real prod = 1;
#pragma unroll
    for (int j = 1; j <= L; ++j) prod *= 4 * k2 + (Real)(j * j);
    const Real tail = (Real)(4 * kPi * kInvFact2[L]) * k / f.tail[M] * prod;
    const Real prefix = (Real)t.prefix_abs[mi] * (Real)kYlm[M][L - eps];
    const Real hN2 = prefix * prefix * f.xpow[L + eps];
    const Real S = eps ? f.src2 : f.heff;
    return (Real)(M * M) * tail * S * S * hN2 * rho2;
}
#include "waveforms/seobnr/gen/pa_flux_exact.inc"
#include "waveforms/seobnr/gen/pa_flux_slots.inc"

}  // namespace gwsl::seobnr
