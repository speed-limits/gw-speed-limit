// The orbit of a row, on radii that are laid out the same way for every row.
//
// The orbit is the radius r, the phase phi and the momenta prst and pphi of the effective-one-body Hamiltonian,
// driven by the flux of gravitational waves. It only shrinks, so the radius is the coordinate here: the unknowns are
// the momenta, the time and the phase as functions of r. They are smooth in r where they would wind in time, so a
// few points carry them. The radii come in panels of eight points (the lanes of a row, four rows a warp).
//
// What the model computes is kept; how it is computed is not.
//   The post-adiabatic stretch, from the first radius r0 in to r_f, for the rows that the model gives one: the
//     eight orders of its expansion at the points of each panel. An order needs the slope in r of what the order
//     before made, which is a sum over the lanes.
//   The equations of motion, from r_f in (or from the model's starting state at r0, for a row without the
//     stretch): the momenta at the points of a panel solve the equations together (Newton, three steps). The lanes
//     keep the matrix of a step in registers and trade rows of it by shuffles.
// The panels end at the radii that the model singles out (r_f, 10 M, the last stable orbit), so the values there
// need no search. A row does the same work in the same order whatever its neighbours do.
#pragma once

#include "waveforms/seobnr/dynamics.cuh"
#include "waveforms/seobnr/modes.cuh"

namespace gwsl::seobnr {

// The eight points of a panel as parts of it (the right Radau points, c), the matrix that integrates the polynomial
// through values at the points from the start of the panel to each point (A), and the weights of the polynomial
// through the start and the points (kColBary).
constexpr int kColS = 8;  // the points of a step: the lanes of a row
// c, A (A_ij = integral of the Lagrange polynomial of point j from 0 to c_i), the barycentric
// weights of the 9 points 0, c_1 .. c_8, and the weights that continue the polynomial through
// 0, c_1 .. c_7 to 1 (its difference from the value at c_8 = 1 is the error estimate).
SEOB_CONST double kColC[kColS] = {
    0.022479386438712498109, 0.11467905316090423191, 0.26578982278458946848, 0.452846373669444617,
    0.64737528288683036263,  0.81975930826310763501, 0.94373743946307785353, 1.0};
SEOB_CONST double kColA[kColS][kColS] = {
    {0.028802823892616741227, -0.01082169805201563681, 0.0080690102038513812974, -0.0064930735965357412555,
     0.0053000410172951216633, -0.0042233096500098417507, 0.0030694133491409289297, -0.0012238207256304551919},
    {0.061680826212949944669, 0.063307905435285805126, -0.016766167621301961904, 0.011276575963180063695,
     -0.0085754008480832753537, 0.0066070568984230025476, -0.0047238173739918932742, 0.0018720744944425464042},
    {0.055285563267234655183, 0.13457201985444415562, 0.08883018189912992528, -0.020322485837009038535,
     0.012631022220423706839, -0.0089700257540425781096, 0.0061809009170075418312, -0.0024173537825988996342},
    {0.058300686057539361005, 0.12047766147733864465, 0.18641428431849139153, 0.10143090415741593434,
     -0.021196196398555058755, 0.012247274295397012648, -0.0077986377779008088553, 0.0029703975397181404301},
    {0.056682008984800836868, 0.12704316148341017294, 0.1680883704193657351, 0.20920224876383809734,
     0.099187005744833001351, -0.019275308810543568779, 0.0100696465051650388, -0.0036218502040389509927},
    {0.057543032017243113193, 0.12374099223938747147, 0.17595155228374013928, 0.19081981374722284715,
     0.19945688894319688049, 0.082437024757501810642, -0.014724795758020657185, 0.0045348000328360299727},
    {0.057146971559234027473, 0.12522069473806975363, 0.17264331318806793813, 0.19741443613973729531,
     0.18521078469685743704, 0.15862128747389664069, 0.053712487446550115366, -0.0062325357793353541137},
    {0.057254407372128599671, 0.12482395066493248163, 0.17350739781725064011, 0.19578608372624679654,
     0.18825877269455927829, 0.15206531032339256449, 0.09267907740148963927, 0.015625}};
SEOB_CONST double kColBary[kColS + 1] = {6435.0,
                                         -10269.771635486373343,
                                         6713.6000262332084575,
                                         -5199.2221682536444495,
                                         4231.204479179781934,
                                         -3470.148865070189484,
                                         2771.5355217415931326,
                                         -2016.5723583443762472,
                                         804.375};

// What the flux reads of the flux table of a row.
struct FluxHot {
    double prefix_abs[kFluxModes];
    double nu;
    int equal_mass;
};

// The splines of the orbit: the second derivatives at the points 0 .. count of a row of the cubic spline through one
// of its values, with not-a-knot ends, to M of the points. The sweeps are recurrences, but what they read of the
// points is not, and the points are in global memory: those of kFitChunk knots are read first and the recurrence
// then runs on registers, so the waits for the loads of a chunk are at the same time.
//
// Real: the real type of the sweeps. A second derivative is the small cubic part of a knot, so single precision,
// 1e-6 of it, is enough where the orbit is one of the bins; the differences of the values are in double precision
// whatever Real is. What the sweep back reads of the sweep forward is in the points, in single precision. Every
// value of a row has the same factors (upper), so the threads of its values may make them at the same time.
// A spin (chi1, chi2) has at the first point its value at the second: the orbit has none before its first knot.
constexpr int kFitChunk = 8;
template <class Real>
SEOB_DEV void knot_moments(OrbitPoint* points, int count, int value) {
    if (count <= 0) return;
    if (value >= kAtChi1) points[0].y[value] = points[1].y[value];
    auto width = [&](int i) { return points[i + 1].t - points[i].t; };
    auto at = [&](int i) { return points[i].y[value]; };
    Real first_M = 0, last_M = 0;
    if (count == 2) {
        const Real s0 = Real(at(1) - at(0)) / Real(width(0)), s1 = Real(at(2) - at(1)) / Real(width(1));
        first_M = last_M = 2 * (s1 - s0) / Real(width(0) + width(1));
        points[1].M[value] = (float)first_M;
    } else if (count > 2) {
        Real cp = 0, dp = 0, prev_slope = Real(at(1) - at(0)) / Real(width(0));
        for (int i0 = 1; i0 < count; i0 += kFitChunk) {
            // the times of the points i0 - 1 .. i0 + kFitChunk and the values of i0 .. i0 + kFitChunk
            double time[kFitChunk + 2], v[kFitChunk + 1];
#pragma unroll
            for (int j = 0; j <= kFitChunk + 1; ++j) time[j] = points[min(i0 - 1 + j, count)].t;
#pragma unroll
            for (int j = 0; j <= kFitChunk; ++j) v[j] = at(min(i0 + j, count));
#pragma unroll
            for (int j = 0; j < kFitChunk; ++j) {
                const int i = i0 + j;
                if (i >= count) continue;
                const Real h0 = Real(time[j + 1] - time[j]), h1 = Real(time[j + 2] - time[j + 1]);
                const Real next_slope = Real(v[j + 1] - v[j]) / h1;
                Real a = h0, b = 2 * (h0 + h1), c = h1;
                if (i == 1) {
                    b += h0 * (h0 + h1) / h1;
                    c -= h0 * h0 / h1;
                    a = 0;
                }
                if (i == count - 1) {
                    b += h1 * (h0 + h1) / h0;
                    a -= h1 * h1 / h0;
                    c = 0;
                }
                const Real inv = 1 / (b - a * cp);
                cp = c * inv;
                dp = (6 * (next_slope - prev_slope) - a * dp) * inv;
                points[i].M[value] = (float)dp;
                points[i].upper = (float)cp;
                prev_slope = next_slope;
            }
        }
        Real next = points[count - 1].M[value];
        for (int i0 = count - 2; i0 >= 1; i0 -= kFitChunk) {
            Real mv[kFitChunk], uv[kFitChunk];
#pragma unroll
            for (int j = 0; j < kFitChunk; ++j) {
                mv[j] = points[max(i0 - j, 1)].M[value];
                uv[j] = points[max(i0 - j, 1)].upper;
            }
#pragma unroll
            for (int j = 0; j < kFitChunk; ++j) {
                const int i = i0 - j;
                if (i < 1) continue;
                next = mv[j] - uv[j] * next;
                points[i].M[value] = (float)next;
            }
        }
        const Real m1 = points[1].M[value], m2 = points[2].M[value];
        first_M = m1 + Real(width(0)) / Real(width(1)) * (m1 - m2);
        const Real last = points[count - 1].M[value], before = points[count - 2].M[value];
        last_M = last + Real(width(count - 1)) / Real(width(count - 2)) * (last - before);
    }
    points[0].M[value] = (float)first_M;
    points[count].M[value] = (float)last_M;
}

// The spins of a row at an orbital frequency, with the constants of the Hamiltonian that depend on them.
SEOB_HD void row_spins(const DynBuffers& b, int row, double omega, StepSpins& o) {
    o.st = spin_at(b.spins.grid[row], b.spins.y + (size_t)row * kSpinKnots * kSpinWords, b.rows[row].pn, omega);
    step_spin_constants(b.rows[row], o);
}

// The same from the table in single precision (spin_history_kernel), with the constants made in single precision
// too: about sixty double-precision operations where row_spins has several hundred. What a row gives its reads:
struct SingleRow {
    const float* spins;  // [kSpinKnots][kSpinWords], or null: the row reads the table in double precision
    Single q, nu, X1, X2, per_m1, per_m2;  // per_m: one over a mass squared
    Single R[kHamRow];
};
SEOB_DEV void single_row(const DynRow& d, const float* spins, SingleRow& c) {
    c.spins = spins;
    if (!spins) return;
    c.q = Single(d.pn.m1 / d.pn.m2);
    c.nu = Single(d.pn.nu);
    c.X1 = Single(d.pn.X1);
    c.X2 = Single(d.pn.X2);
    c.per_m1 = Single(1.0 / (d.pn.m1 * d.pn.m1));
    c.per_m2 = Single(1.0 / (d.pn.m2 * d.pn.m2));
    for (int i = 0; i < kHamRow; ++i) c.R[i] = Single(d.R[i]);
}
// Of the result only the constants that the Hamiltonian reads (S [17] on), the two spins along the axis of the orbit
// and their sum and difference are set. The place in the table is single precision too: it is right to some 3e-6
// of a knot, over which the spins turn by a part of a radian (the cube root and the two divisions of the place in
// double precision were a hundred instructions of the slow pipe a read).
SEOB_DEV void row_spins(const SpinGrid& g, const SingleRow& c, double omega, StepSpins& o) {
    const float v = cbrtf((float)omega), rho = 1.f / (v * v), rho_ref = (float)g.rho_ref;
    const bool inner = rho <= rho_ref || g.first > kSpinDown - 3;
    const float place = kSpinDown + (rho_ref - rho) / (float)(inner ? g.step_up : g.step_down);
    const SpinPlaceOf<float> p = spin_place_at<float>(g, (double)place, inner);
    const float* knot = c.spins + (size_t)p.knot * kSpinWords;
    float x[kSpinState];
#pragma unroll
    for (int j = 0; j < kSpinState; ++j) {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            sum = fmaf(p.w[k], knot[k * kSpinWords + j], fmaf(p.u[k], knot[k * kSpinWords + kSpinState + j], sum));
        x[j] = sum;
    }
    // pySEOBNR eob/dynamics/pn_evolution_opt.py: build_splines_PN (pn_from_series)
    const vec3s L{x[0], x[1], x[2]}, S1{x[3], x[4], x[5]}, S2{x[6], x[7], x[8]};
    const vec3s axis = L / sqrt(dot3(L, L)), chi1 = S1 * c.per_m1, chi2 = S2 * c.per_m2;
    const Single chi1_LN = dot3(chi1, axis), chi2_LN = dot3(chi2, axis);
    const vec3s Lvec = pn_Lvec(c.q, c.nu, c.X1, c.X2, Single(v), S1, S2, axis, dot3(S1, S1), dot3(S2, S2), dot3(S1, S2),
                               dot3(S1, axis), dot3(S2, axis));
    const vec3s Lhat = Lvec / sqrt(dot3(Lvec, Lvec));
    const Single ap = chi1_LN * c.X1 + chi2_LN * c.X2, am = chi1_LN * c.X1 - chi2_LN * c.X2;
    Single S[kHamSpin];
    ham_spin(c.R, chi1.x, chi1.y, chi1.z, chi2.x, chi2.y, chi2.z, chi1_LN, chi2_LN, dot3(chi1, Lhat), dot3(chi2, Lhat),
             dSO_fit(c.nu, ap, am), S);
#pragma unroll
    for (int i = 17; i < kHamSpin; ++i) o.S[i] = S[i].v;
    o.st.chi1_LN = chi1_LN.v;
    o.st.chi2_LN = chi2_LN.v;
    o.chiS = 0.5 * (o.st.chi1_LN + o.st.chi2_LN);
    o.chiA = 0.5 * (o.st.chi1_LN - o.st.chi2_LN);
}

// A thread a side of a row (grid (blocks of rows, 2): the blocks with y = 0 go towards the merger).
// steps_up, steps_down: the steps of the table each way.
// single [n][kSpinKnots][kSpinWords], or null: the steps are made in single precision and kept there as well, for a
// stage that reads the spins at a few points and takes no slope of what it reads (the bins in radius). Their
// rounding (1e-6 of a spin) is far below what the frame of the waveform and the small terms of the Hamiltonian
// need; only the post-adiabatic expansion, which multiplies a point-to-point error, needs the steps in double.
// skip [n], or null: a row with a value other than zero there is left as it is.
// also [n][kSpinKnots][kSpinWords], or null: a copy in single precision of a table that is made in double
// precision (single is null), for a reader of the single-precision table of every row.
__global__ void spin_history_kernel(int n, DynBuffers b, int steps_up = kSpinUp, int steps_down = kSpinDown,
                                    float* single = nullptr, const int* skip = nullptr, float* also = nullptr) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || (skip && skip[row])) return;
    const bool up = blockIdx.y == 0;
    const PnRowIn p = b.rows[row].pn;
    const SpinGrid g = spin_grid(p, steps_up, steps_down);
    SpinReal* reference = b.spins.y + ((size_t)row * kSpinKnots + kSpinDown) * kSpinWords;
    int made = 0;
    if (!b.rows[row].status && g.step_up > 0.0 && (up || g.step_down > 0.0)) {
        PnNative exact;
        double mass[kPnMassTerms];
        pn_mass_terms(p, mass);
        pn_native_build(p.nu, p.m1, p.m2, p.X1, p.X2, mass, exact);
        if (single) {
            float* knots = single + ((size_t)row * kSpinKnots + kSpinDown) * kSpinWords;
            const PnNativeOf<float> c = pn_native_as<float>(exact);
            made = up ? spin_side(p, c, g.rho_ref, -g.step_up, steps_up, 1, true, knots)
                      : spin_side(p, c, g.rho_ref, g.step_down, steps_down, -1, false, knots);
            // (the stages that read doubles have the same values)
            const int toward = up ? 1 : -1;
            for (int at = up ? 0 : 1; at <= made; ++at)
                for (int j = 0; j < kSpinWords; ++j)
                    reference[(ptrdiff_t)toward * at * kSpinWords + j] = knots[(ptrdiff_t)toward * at * kSpinWords + j];
        } else {
            const PnNativeOf<SpinReal> c = pn_native_as<SpinReal>(exact);
            made = up ? spin_side(p, c, g.rho_ref, -g.step_up, steps_up, 1, true, reference)
                      : spin_side(p, c, g.rho_ref, g.step_down, steps_down, -1, false, reference);
            if (also) {
                float* knots = also + ((size_t)row * kSpinKnots + kSpinDown) * kSpinWords;
                const int toward = up ? 1 : -1;
                for (int at = up ? 0 : 1; at <= made; ++at)
                    for (int j = 0; j < kSpinWords; ++j)
                        knots[(ptrdiff_t)toward * at * kSpinWords + j] =
                            (float)reference[(ptrdiff_t)toward * at * kSpinWords + j];
            }
        }
    }
    // each side writes its own words of the grid
    SpinGrid& out = b.spins.grid[row];
    if (up) {
        out.rho_ref = g.rho_ref;
        out.step_up = g.step_up;
        out.step_down = g.step_down;
        out.last = kSpinDown + made;
    } else {
        out.first = kSpinDown - made;
    }
}

// ------------------------------------------------------------------------------------------------- the row
// The energy flux of a state, over nu: from the generated amplitudes of a row with unequal masses (exact: an array of
// them or what reads them where they are kept, with the part of its flux table that they read), or by the direct
// formula for equal masses.
template <class Amplitudes>
SEOB_DEV double orbit_flux(const Amplitudes& exact, bool unequal, const FluxHot& hot, const FluxTable& table,
                           double omega, double omega_circ, double H, double pphi, double nu, double chiS,
                           double chiA) {
    if (unequal)
        return (double)pa_flux_exact(exact, hot, (FluxReal)omega, (FluxReal)omega_circ, (FluxReal)(nu * H - 1.0),
                                     (FluxReal)pphi, (FluxReal)chiS, (FluxReal)chiA)
               / nu;
    return flux_thread(table, omega, omega_circ, nu * H, pphi, chiS, chiA) / nu;
}

// Whether the amplitudes of the flux of a row are copied to the shared memory of its lanes (3.6 KB a row, which
// leaves room for fewer blocks on an SM) or read where they are, in global memory.
#ifndef GWSL_ORBIT_SHARED_AMPLITUDES
#define GWSL_ORBIT_SHARED_AMPLITUDES 1
#endif
// The constants of a row that the orbit reads at every point, in the shared memory of its lanes. The amplitudes of
// the flux are there twice: the expansion takes slopes in r of what the flux made, so it needs them in double
// precision.
struct OrbitRow {
    double R[kHamRow];
    FluxHot hot;
#if GWSL_ORBIT_SHARED_AMPLITUDES
    FluxReal amplitudes[kPaAmplitudes];
    double amplitudes_exact[kPaAmplitudes];
#endif
};
// The amplitudes of the flux of a row, in the real type of the flux and in double precision. Null for a row with
// equal masses, whose flux has a direct formula.
struct OrbitAmplitudes {
    const FluxReal* flux;
    const double* exact;
};
// Every lane of the row calls it (lanes of them), then the caller waits for the lanes.
SEOB_DEV OrbitAmplitudes stage_orbit_row(const DynBuffers& b, int row, int lane, int lanes, OrbitRow& sh) {
    const DynRow& d = b.rows[row];
    const FluxTable& table = b.flux[row];
    for (int i = lane; i < kHamRow; i += lanes) sh.R[i] = d.R[i];
    for (int i = lane; i < kFluxModes; i += lanes) sh.hot.prefix_abs[i] = table.prefix_abs[i];
    if (lane == 0) {
        sh.hot.nu = table.nu;
        sh.hot.equal_mass = table.equal_mass;
    }
    const double dm = d.pn.m1 - d.pn.m2;
    if (dm * dm == 0.0) return {nullptr, nullptr};
#if GWSL_ORBIT_SHARED_AMPLITUDES
    for (int j = lane; j < kPaAmplitudes; j += lanes) {
        sh.amplitudes_exact[j] = b.amplitudes[(size_t)row * kPaAmplitudes + j];
        sh.amplitudes[j] = b.amplitudes_flux[(size_t)row * kPaAmplitudes + j];
    }
    return {sh.amplitudes, sh.amplitudes_exact};
#else
    return {b.amplitudes_flux + (size_t)row * kPaAmplitudes, b.amplitudes + (size_t)row * kPaAmplitudes};
#endif
}

// pySEOBNR eob/dynamics/postadiabatic_C_prec.pyx: compute_adiabatic_solution (j0_eqn)
// The angular momentum of the circular orbit of radius r: dH/dr = 0 without radial momentum. By the secant rule
// from a guess (r / sqrt(r - 3), the orbit around a black hole without spin, is within a thousandth).
SEOB_DEV double circular_pphi(double r, const double* R, const double* S, const PaRadial& g, double guess) {
    double before = guess * (1.0 + 1e-6), pphi = guess, last = 1e300;
    double slope_before = ham_native_node(r, 0.0, before, R, S, g.Apm, g.dApm, g.Dbpm, g.dDbpm).dHdr;
    for (int it = 0; it < 30; ++it) {
        const double slope = ham_native_node(r, 0.0, pphi, R, S, g.Apm, g.dApm, g.Dbpm, g.dDbpm).dHdr;
        const double step = -slope * (pphi - before) / (slope - slope_before);
        if (!(fabs(step) < last) && it >= 3) break;
        before = pphi;
        slope_before = slope;
        pphi += step;
        last = fabs(step);
        if (last < 1e-15 * pphi) break;
    }
    return pphi;
}

// pySEOBNR eob/dynamics/postadiabatic_C_prec.pyx: compute_postadiabatic_dynamics, r_final
// The radius where the post-adiabatic stretch of the model ends (r_f), from the spins at the start of the waveform.
SEOB_DEV double stretch_end(const DynRow& d, const StepSpins& sp) {
    const double nu = d.pn.nu, X1 = d.pn.X1, X2 = d.pn.X2;
    const double ap = sp.st.chi1_LN * X1 + sp.st.chi2_LN * X2;
    const vec3 cp = sp.st.chi1 * X1 + sp.st.chi2 * X2 - ap * sp.st.LNhat;
    const double r_isco = kerr_isco_radius(sp.st.chi1_LN, sp.st.chi2_LN, X1, X2);
    return fmax(11.0, (2.7 + (ap - 0.5 * norm3(cp)) * (1 - 4.0 * nu)) * r_isco);
}
// pySEOBNR eob/dynamics/postadiabatic_C_prec.pyx: compute_postadiabatic_dynamics: no stretch if
// r_size <= 10 (with dr0 = 0.1), r0 <= 11.5 or r_final >= r0.
// Whether a row has the stretch: as the model, not a short one and not one that starts close in.
SEOB_HD bool has_inspiral(double r0, double rf) { return r0 - rf > 1.0 && r0 > 11.5; }

// ------------------------------------------------------------------------------------------------- panels
constexpr int kPanelPoints = 8;  // the points of a panel: the lanes of a row

// The derivative at each point of a panel of the polynomial through values at its eight points (in the panel's own
// variable s, from 0 at its start to 1 at its end), and that polynomial at the start.
SEOB_CONST double kPanelSlope[kPanelPoints][kPanelPoints] = {
    {-22.242599964335927, 36.171371117915633, -24.602018795925726, 19.285491806530189, -15.572247842670993,
     12.343852935382712, -8.9482571779970002, 3.5644079211011155},
    {-3.2521931152628802, -4.3599941420728001, 11.877956852641923, -7.3594220434676458, 5.4775333981119445,
     -4.1853202092082604, 2.9815377691594627, -1.1800985099016774},
    {0.686606291894023, -3.6869514741382972, -1.8811856479743412, 7.4125094940936123, -4.2602558195934712,
     2.9678656658450073, -2.0313844928393827, 0.79279598271299268},
    {-0.27995703272429395, 1.1882094936351635, -3.8555726689764995, -1.1041272031137197, 6.0270550746427318,
     -3.2316839088422356, 2.0233217883834982, -0.76724554300527892},
    {0.16444979910998114, -0.64336246506545081, 1.6120580831343077, -4.3845652428866018, -0.77234953699579023,
     5.8668578867235048, -2.8584988926870238, 1.0154103686642397},
    {-0.12744641004224988, 0.48061155009293088, -1.097953820955297, 2.2985030279687138, -5.7358844785933378,
     -0.60993512969369235, 6.7563649902223126, -1.9642597290046844},
    {0.13167367235659455, -0.4879658747912714, 1.0710644149785793, -2.0509958690631152, 3.9830566092429294,
     -9.6293445326908262, -0.52980837582293105, 7.5123199557757756},
    {-0.29360317730089491, 1.081135824534293, -2.3399024862207085, 4.3535853390169024, -7.9201408431597713,
     15.670952569583587, -42.052027226465242, 31.499999999999176}};
SEOB_CONST double kPanelStart[kPanelPoints] = {1.5959241080786908,   -1.0432944873711281, 0.80795993290654933,
                                               -0.65752983359437167, 0.5392616728935804,  -0.4306970507756942,
                                               0.31337565786237392,  -0.12499999999999996};

// pySEOBNR eob/dynamics/postadiabatic_C_prec.pyx: pr_eqn_analytic and pphi_eqn_analytic
// An order of the post-adiabatic expansion of the model at a radius: the radial momentum of an odd order from the
// slope of pphi in r, and the angular momentum of an even order from the slope of prst. h: the Hamiltonian at the
// state before the order; flux: the energy flux there, over nu; spin: chi1_L X1 + chi2_L X2. ok: false where the
// even order has no real solution.
SEOB_HD double expansion_prst(const HamPA& h, double nu, double flux, double prst, double pphi, double dpphi_dr) {
    const RRForce force = rr_from_flux(flux, h.omega, prst, pphi);
    return h.xi / (2.0 * (1.0 + h.Bnp)) * (force.Fphi / dpphi_dr * 2.0 * nu * h.H * h.Heven / h.A - h.xi * h.dQdprst);
}
SEOB_HD double expansion_pphi(const HamPA& h, double nu, double flux, double r, double prst, double pphi,
                              double dprst_dr, double spin, bool* ok) {
    const RRForce force = rr_from_flux(flux, h.omega, prst, pphi);
    const double drdt = h.A / (2 * nu * h.H * h.Heven) * (2 * prst / h.xi * (1 + h.Bnp) + h.xi * h.dQdprst);
    const double p2 = prst * prst, xi2 = h.xi * h.xi, xi3 = xi2 * h.xi, r2 = r * r, r3 = r2 * r, spin2 = spin * spin;
    const double C2 = h.dAdr * (h.Bp / r2 + spin2 / r2 * h.Bnpa)
                      + h.A * (-2 * h.Bp / r3 - 2 * spin2 / r3 * h.Bnpa + spin2 / r2 * h.dBnpadr + 1 / r2 * h.dBpdr);
    const double C1 = h.dHodddr / pphi * 2 * h.Heven;
    const double C0a = h.dAdr * (1 + p2 / xi2 * (1 + h.Bnp) + h.Q)
                       + h.A * (h.dQdr - 2 * p2 / xi3 * h.dxidr * (1 + h.Bnp) + p2 / xi2 * h.dBnpdr);
    const double tmp = 2 * h.Heven * nu * h.H / h.xi;
    const double C0 = C0a + dprst_dr * drdt * tmp - prst / pphi * tmp * force.Fphi;
    double D = C1 * C1 - 4 * C2 * C0;
    if (D < 0 && fabs(D) < 1e-10) D = 0.0;
    *ok = D >= 0;
    return (-C1 - sqrt(fmax(D, 0.0))) / (2 * C2);
}

// The potentials of a radius. A point keeps its radius through a panel, so it has them once.
struct RadialPotentials {
    double Apm, dApm, Dbpm, dDbpm;
};
// rs, lg: 1 / sqrt(r) and ln r.
SEOB_DEV RadialPotentials radial_potentials(const double hrow[8][kHamDeg], double R29, double r, double rs, double lg) {
    double P[kHamPolys], D[kHamPolys];
#pragma unroll
    for (int k = 0; k < 8; ++k) ham_poly_eval(hrow[k], r, &P[kHamPolyR + k], &D[kHamPolyR + k]);
    RadialPotentials g;
    ham_native_radial(r, lg, rs * rs, P, D, R29, &g.Apm, &g.dApm, &g.Dbpm, &g.dDbpm);
    return g;
}
SEOB_DEV RadialPotentials radial_potentials(const double hrow[8][kHamDeg], double R29, double r) {
    return radial_potentials(hrow, R29, r, ham_rsqrt(r), log(r));
}

// pySEOBNR eob/dynamics/rhs_precessing.pyx: get_rhs_prec
// The equations of motion at a point, with the radius as the coordinate: f is the slope of t, phi, prst and pphi
// along a panel of the given width, from its start (s = 0) inwards to its end (s = 1). The time derivatives of r
// and prst are kept for the rules that end an orbit. From the Hamiltonian at the point and the flux there, over nu.
struct PointSlopes {
    double f[4], H, omega, omega_circ, drdt, dprdt;
};
template <class Ham>  // HamFull, or HamAt
SEOB_DEV PointSlopes point_slopes(const Ham& h, double flux, double prst, double pphi, double width) {
    const RRForce force = rr_from_flux(flux, h.omega, prst, pphi);
    PointSlopes o;
    o.drdt = h.xi * h.dHdp;
    o.dprdt = -h.xi * h.dHdr + force.Fr;
    const double per = -width / o.drdt;  // dt / ds
    o.f[0] = per;
    o.f[1] = per * h.omega;
    o.f[2] = per * o.dprdt;
    o.f[3] = per * force.Fphi;
    o.H = h.H;
    o.omega = h.omega;
    o.omega_circ = h.omega_circ;
    return o;
}
// The same from an evaluation of ham_at, in its real type: what it reads has the rounding of that type already.
template <class F>
SEOB_DEV PointSlopes point_slopes(const HamAtOf<F>& h, double flux, double prst, double pphi, double width) {
    const F f = (F)flux / h.omega, radial_force = -(F)prst / (F)pphi * f;  // (rr_from_flux)
    const F drdt = h.xi * h.dHdp, dprdt = -h.xi * h.dHdr + radial_force, per = -(F)width / drdt;
    PointSlopes o;
    o.drdt = drdt;
    o.dprdt = dprdt;
    o.f[0] = per;
    o.f[1] = per * h.omega;
    o.f[2] = per * dprdt;
    o.f[3] = -per * f;
    o.H = h.H;
    o.omega = h.omega;
    o.omega_circ = h.omega_circ;
    return o;
}
SEOB_DEV PointSlopes point_slopes(const OrbitRow& sh, const FluxTable& table, const FluxReal* exact,
                                  const StepSpins& sp, const RadialPotentials& g, double r, double prst, double pphi,
                                  double width) {
    const HamFull h = ham_native_node(r, prst, pphi, sh.R, sp.S, g.Apm, g.dApm, g.Dbpm, g.dDbpm);
    return point_slopes(
        h,
        orbit_flux(exact, exact != nullptr, sh.hot, table, h.omega, h.omega_circ, h.H, pphi, sh.R[0], sp.chiS, sp.chiA),
        prst, pphi, width);
}

// ------------------------------------------------------------------------------------------------- the kernel
constexpr double kPanelRatio = 0.9;                // of the radii of the two ends of a panel: none is longer
constexpr double kPanelLog = 0.10536051565782628;  // -ln kPanelRatio
constexpr int kPanelsInner = 6;                    // panels from 10 M in to the last stable orbit
constexpr int kPanelsLast = 8;                     // at most, inside the last stable orbit
constexpr int kNewtonSteps = 3;                    // of every panel
constexpr int kNewtonMore = 5;                     // more, only for a panel whose third step is not small
constexpr int kNewtonOn = 2;                       // of every panel of a row that goes on from a hand (see orbit_rows)
// The real type of what does not cancel in the Hamiltonian of such a row (ham_at): its panels are the last few
// turns of the orbit, where single precision moves the phase by 1e-6 rad.
#ifndef GWSL_MARCH_SINGLE
#define GWSL_MARCH_SINGLE 1
#endif
#if GWSL_MARCH_SINGLE
using MarchReal = float;
#else
using MarchReal = double;
#endif
// A step this small (as a part of the momenta) leaves an error a hundred times smaller. The steps of a row stop
// shrinking near 2e-6, the noise of the flux in single precision, so the bound is above that.
constexpr double kNewtonSmall = 1e-5;
// A row without the post-adiabatic stretch starts a little off the slow orbit and rings around it (the model's
// starting state is the first order of the expansion). A panel follows the ringing only if it holds less than a
// turn of it, so no panel of such a row is longer than this part of a turn.
constexpr double kTurnPart = 0.8;
constexpr int kOrbitRows = 32 / kPanelPoints;  // the rows of a warp
// The blocks of the orbit kernel that an SM should hold: the compiler then keeps the registers of a thread to what
// that many blocks leave (65536 registers an SM over 32 threads a block).
#ifndef GWSL_ORBIT_BLOCKS
#define GWSL_ORBIT_BLOCKS 8
#endif
constexpr int kOrbitBlocks = GWSL_ORBIT_BLOCKS;
static_assert(kPanelPoints == kColS, "a panel has the points of the tables above");

// The shared memory of one row of the orbit kernel: the constants that every point reads. What the lanes exchange
// goes from register to register (shuffles).
struct PanelShared {
    OrbitRow row;
    double hrow[8][kHamDeg];  // the polynomials in r of the Hamiltonian
};
// The same with what a read of the spins in single precision takes (a row that goes on from a hand).
struct PanelSharedSingle {
    PanelShared panel;
    SingleRow single;
};

// What the kernel that began the orbit of a row leaves for the panels (radial_bins.cuh: the bins in radius).
struct OrbitHand {
    double state[4];     // t, phi, prst and pphi where the panels go on
    double r, omega;     // the radius there and the frequency
    double stable;       // the last stable orbit of the row
    double guess[4][4];  // ln r, prst, pphi and omega of the row at four radii, from that one outwards
    double shrink;       // the ratio of the radii of the two ends of a panel from there on (kPanelRatio, or less)
    double log_start;    // of the kernel that began: the logarithm of the first radius, its first edge and its edges
    int first_edge, edges;
    int knots, knot_ten, knot_reference;  // the knots that it made (their points are in place, the last one where
                                          // the panels go on) and the landmarks among them (-1: none)
};
// What the panels do for a row: nothing, its whole orbit, or its orbit on from a hand.
enum OrbitMode { kOrbitNone, kOrbitWhole, kOrbitOn };

// The lanes of a row and its place in the warp.
struct RowLanes {
    int lane, base;  // the lane in the row, and the first lane of the row in its warp
    unsigned mask;   // the lanes of the row
};
SEOB_DEV RowLanes row_lanes() {
    const int lane = threadIdx.x & 31, base = lane & ~(kPanelPoints - 1);
    return {lane - base, base, ((1u << kPanelPoints) - 1u) << base};
}
// The value that lane `from` of the row holds.
template <class T>
SEOB_DEV T of_lane(const RowLanes& q, T value, int from) {
    return __shfl_sync(q.mask, value, q.base + from);
}
// The sum over the lanes of the row of a weight for each lane times the value that the lane holds.
SEOB_DEV double over_lanes(const RowLanes& q, const double* weights, double value) {
    double sum = 0.0;
#pragma unroll
    for (int j = 0; j < kPanelPoints; ++j) sum = fma(weights[j], of_lane(q, value, j), sum);
    return sum;
}
// The largest value that a lane of the row holds.
SEOB_DEV double largest_of_lanes(const RowLanes& q, double value) {
#pragma unroll
    for (int apart = kPanelPoints / 2; apart > 0; apart >>= 1)
        value = fmax(value, __shfl_xor_sync(q.mask, value, apart));
    return value;
}

// The Newton step of a panel. Its matrix is one minus the integration matrix times how the slopes of the momenta
// change with the momenta: eight by eight blocks of two by two. A lane holds the eight blocks of its own point in
// registers, and the lanes take the points out one after another: the lane of a point inverts its own block, and
// the others clear that point from their rows with what it sends them. No rows are exchanged: the matrix is close
// to one where a panel is short and to the integration matrix where it is long, and both come apart safely in this
// order (no entry grows by more than a half).
// After it a lane has, for the points before its own, what it cleared them with; for its own point, the inverse of
// its block; for the points after, its row. True: a block had no inverse.
SEOB_DEV bool panel_eliminate(const RowLanes& q, float m[kPanelPoints][4]) {
    bool poor = false;
#pragma unroll
    for (int k = 0; k < kPanelPoints; ++k) {
        // the inverse of the block of point k (it counts on the lane of that point)
        const float det = m[k][0] * m[k][3] - m[k][1] * m[k][2], scale = 1.0f / det;
        const float size = m[k][0] * m[k][0] + m[k][1] * m[k][1] + m[k][2] * m[k][2] + m[k][3] * m[k][3];
        const float inverse[4] = {m[k][3] * scale, -m[k][1] * scale, -m[k][2] * scale, m[k][0] * scale};
        if (q.lane == k) poor = !(fabsf(det) > 1e-6f * size);
#pragma unroll
        for (int j = k + 1; j < kPanelPoints; ++j) {
            const float mine[4] = {
                inverse[0] * m[j][0] + inverse[1] * m[j][2], inverse[0] * m[j][1] + inverse[1] * m[j][3],
                inverse[2] * m[j][0] + inverse[3] * m[j][2], inverse[2] * m[j][1] + inverse[3] * m[j][3]};
            float sent[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) sent[w] = of_lane(q, mine[w], k);
            if (q.lane == k) {
#pragma unroll
                for (int w = 0; w < 4; ++w) m[j][w] = mine[w];
            } else if (q.lane > k) {
                m[j][0] -= m[k][0] * sent[0] + m[k][1] * sent[2];
                m[j][1] -= m[k][0] * sent[1] + m[k][1] * sent[3];
                m[j][2] -= m[k][2] * sent[0] + m[k][3] * sent[2];
                m[j][3] -= m[k][2] * sent[1] + m[k][3] * sent[3];
            }
        }
        if (q.lane == k) {
#pragma unroll
            for (int w = 0; w < 4; ++w) m[k][w] = inverse[w];
        }
    }
    return __any_sync(q.mask, poor);
}
// A lane gives the two residuals of its point and gets the two steps of its point.
SEOB_DEV void panel_solve(const RowLanes& q, const float m[kPanelPoints][4], float step[2]) {
#pragma unroll
    for (int k = 0; k < kPanelPoints; ++k) {
        const float mine[2] = {m[k][0] * step[0] + m[k][1] * step[1], m[k][2] * step[0] + m[k][3] * step[1]};
        const float sent[2] = {of_lane(q, mine[0], k), of_lane(q, mine[1], k)};
        if (q.lane == k) {
            step[0] = mine[0];
            step[1] = mine[1];
        } else if (q.lane > k) {
            step[0] -= m[k][0] * sent[0] + m[k][1] * sent[1];
            step[1] -= m[k][2] * sent[0] + m[k][3] * sent[1];
        }
    }
#pragma unroll
    for (int k = kPanelPoints - 1; k > 0; --k) {
        const float sent[2] = {of_lane(q, step[0], k), of_lane(q, step[1], k)};
        if (q.lane < k) {
            step[0] -= m[k][0] * sent[0] + m[k][1] * sent[1];
            step[1] -= m[k][2] * sent[0] + m[k][3] * sent[1];
        }
    }
}

// The orbit of a row. Eight lanes a row, four rows a warp; a lane is a point of the panel at hand.
// kHanded: the rows have a mode each (OrbitMode), and one that goes on starts at its hand, with its spins read in
// single precision from single_spins (or in double, if that is null). Without it every row has its whole orbit.
// orbit_memory: the shared memory of the rows of the block (PanelShared, or PanelSharedSingle if kHanded).
template <bool kHanded>
SEOB_DEV void orbit_rows(int n, const DynBuffers& b, double* orbit_memory, int mode, const OrbitHand* hand,
                         const float* single_spins) {
    const RowLanes q = row_lanes();
    const int lane = q.lane, slot = q.base / kPanelPoints, row = blockIdx.x * kOrbitRows + slot;
    if (row >= n || (kHanded && mode == kOrbitNone)) return;
    const bool on = kHanded && mode == kOrbitOn, by_single = on && single_spins != nullptr;
    const DynRow& d = b.rows[row];
    double* info = b.ode_info + (size_t)row * 8;
    if (lane == 0) {
        b.ode_count[row] = 0;
        info[1] = -1.0;
    }
    if (d.status) return;
    PanelSharedSingle* with_single = kHanded ? reinterpret_cast<PanelSharedSingle*>(orbit_memory) + slot : nullptr;
    PanelShared& sh = kHanded ? with_single->panel : reinterpret_cast<PanelShared*>(orbit_memory)[slot];
    const OrbitAmplitudes amplitudes = stage_orbit_row(b, row, lane, kPanelPoints, sh.row);
    const FluxReal* exact = amplitudes.flux;
    if (lane == 0) {
        if (by_single) single_row(d, single_spins, with_single->single);
        double T[kHamPolys][kHamDeg];
        for (int k = 0; k < kHamPolys; ++k)
            for (int j = 0; j < kHamDeg; ++j) T[k][j] = 0.0;
        ham_row_polys(d.R, T);
        for (int k = 0; k < 8; ++k)
            for (int j = 0; j < kHamDeg; ++j) sh.hrow[k][j] = T[kHamPolyR + k][j];
    }
    __syncwarp(q.mask);
    const FluxTable& table = b.flux[row];
    const double* R = sh.row.R;
    const double nu = R[0], m1 = d.pn.m1, m2 = d.pn.m2, c = kColC[lane];
    const double omega_last = spin_last_omega(b.spins.grid[row]);
    // the rows of the lane in the matrices that integrate and that take the slope along a panel
    double integral[kPanelPoints], slope_of[kPanelPoints];
#pragma unroll
    for (int j = 0; j < kPanelPoints; ++j) {
        integral[j] = kColA[lane][j];
        slope_of[j] = kPanelSlope[lane][j];
    }
    // The spins: the lane reads the table of the row near a frequency, and then has the spins at the frequencies
    // close to it without another read.
    const PnRowIn pn = d.pn;
    const SpinGrid grid = b.spins.grid[row];
    const SpinReal* spin_table = b.spins.y + (size_t)row * kSpinKnots * kSpinWords;
    StepSpins sp;
    SpinNear near;
    auto spins_at = [&](double omega, bool read) {
        if (by_single) {
            row_spins(grid, with_single->single, omega, sp);
            return;
        }
        if (read) near = spin_near(grid, spin_table, omega);
        sp.st = spin_at(near, pn, omega);
        step_spin_constants(R, pn, sp);
    };
    // whether a frequency is off the part of the table that the lane has (a read in single precision is of the
    // frequency itself)
    auto off_table = [&](double omega) { return !by_single && spin_far(near, omega); };

    // pySEOBNR eob/dynamics/initial_conditions_aligned_precessing.py: IC_cons_augm (the same two conditions)
    // The first radius: where the circular orbit turns at the frequency of the start of the waveform. Each lane
    // takes a radius near a centre, and the polynomial through the eight frequencies gives the radius: first around
    // the Keplerian radius, then around the result, a thousand times closer (to the last digits).
    double r0 = on ? hand->r : 0.0;
    if (!on) row_spins(b, row, d.omega_start, sp);
    if (!on) {
        const double v = cbrt(d.omega_start);
        double centre = 1.0 / (v * v), spread = 0.004;
#pragma unroll
        for (int round = 0; round < 2; ++round) {
            const double r_try = centre * (1.0 + spread * (lane - 3.5));
            const RadialPotentials g = radial_potentials(sh.hrow, R[29], r_try);
            const PaRadial pg{g.Dbpm, g.dDbpm, g.Apm, g.dApm};
            const double pphi_try = circular_pphi(r_try, R, sp.S, pg, r_try / sqrt(r_try - 3.0));
            const double omega_try =
                ham_native_node(r_try, 0.0, pphi_try, R, sp.S, g.Apm, g.dApm, g.Dbpm, g.dDbpm).omega;
            double omegas[kPanelPoints];
#pragma unroll
            for (int k = 0; k < kPanelPoints; ++k) omegas[k] = of_lane(q, omega_try, k);
            r0 = 0.0;
#pragma unroll
            for (int k = 0; k < kPanelPoints; ++k) {
                double weight = 1.0;
#pragma unroll
                for (int j = 0; j < kPanelPoints; ++j)
                    if (j != k) weight *= (d.omega_start - omegas[j]) / (omegas[k] - omegas[j]);
                r0 = fma(weight, of_lane(q, r_try, k), r0);
            }
            centre = r0;
            spread = 4e-6;
        }
    }
    if (!isfinite(r0)) return;
    // Which rows have the post-adiabatic stretch is the model's rule (sp has the spins at the start here). A row
    // that goes on is on the slow orbit as they are: its panels have no ringing to follow.
    const double rf = on ? 0.0 : stretch_end(d, sp);
    const bool expanded = on || has_inspiral(r0, rf);

    // The start of the panel at hand, which every lane has: t, phi, prst, pphi, and the frequency and dr/dt there.
    double start[4] = {0.0, 0.0, 0.0, 0.0}, start_omega = d.omega_start, start_drdt = 0.0;
    double start_H = 0.0, start_circ = 0.0;  // the energy and the circular frequency at r0
    double first_omega = d.omega_start;      // the frequency at the first point of the orbit
    if (on) {
#pragma unroll
        for (int i = 0; i < 4; ++i) start[i] = hand->state[i];
        start_omega = hand->omega;
    }
    if (!expanded) {
        // pySEOBNR eob/dynamics/initial_conditions_aligned_precessing.py: computeIC_augm
        // The model's starting state: the circular orbit at r0, with the radial momentum that the flux gives it.
        double own[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        if (lane == 0) {
            const RadialPotentials g = radial_potentials(sh.hrow, R[29], r0);
            const PaRadial pg{g.Dbpm, g.dDbpm, g.Apm, g.dApm};
            own[1] = circular_pphi(r0, R, sp.S, pg, r0 / sqrt(r0 - 3.0));
            own[0] = ic_pr2(r0, own[1], R, sp, table);
            const PointSlopes at = point_slopes(sh.row, table, exact, sp, g, r0, own[0], own[1], 1.0);
            own[2] = at.H;
            own[3] = at.omega_circ;
            own[4] = at.drdt;
        }
        start[2] = of_lane(q, own[0], 0);
        start[3] = of_lane(q, own[1], 0);
        start_H = of_lane(q, own[2], 0);
        start_circ = of_lane(q, own[3], 0);
        start_drdt = of_lane(q, own[4], 0);
    }

    // The stretches of an orbit, each in panels of equal ratio of radii: 0, the post-adiabatic one, in to r_f; 1, in
    // to 10 M; 2, in to the last stable orbit; 3, on from there until the waveform is attached.
    int stage = expanded && !on ? 0 : r0 > 10.01 ? 1 : 2, in_stage = 0, panels = 0, count = on ? hand->knots : 0;
    int term = 0;
    bool enter = true;
    double ra = r0, to = 0.0, shrink = 1.0, t_cut = 1e300;
    // Landmarks for the stage after this one: the knots that end at 10 M and at the last stable orbit, and the knot
    // in which the frequency passes the reference frequency of the spins (-1: the orbit has none).
    int knot_ten = on ? hand->knot_ten : -1, knot_stable = -1, knot_reference = on ? hand->knot_reference : -1;
    OrbitPoint* points = orbit_points(b, row);
    // The point of the lane: its radius (and logarithm), its state and what the model reads there.
    double r = r0, log_r = 0.0, t = 0.0, phi = 0.0, prst = 0.0, pphi = 0.0;
    PointSlopes e = {};
    if (on) {
        // What the guess of a panel reads of the panel before (its last four lanes): for the first panel, the row
        // at four radii from its start outwards.
        const double* at = hand->guess[kPanelPoints - 1 - max(lane, 4)];
        log_r = at[0];
        prst = at[1];
        pphi = at[2];
        e.omega = at[3];
    }
    while (!term) {
        if (enter) {
            enter = false;
            if (stage == 2 && on) {
                // (the kernel that began the orbit has the last stable orbit)
                to = hand->stable;
                shrink = pow(to / ra, 1.0 / ceil(log(ra / to) / -log(hand->shrink)));
                if (!(to < 0.999 * ra)) stage = 3;
            } else if (stage == 2) {
                // the last stable orbit, from the spins where the orbit comes to 10 M (or starts, inside it)
                double isco = 0.0;
                if (lane == kPanelPoints - 1) {
                    row_spins(b, row, start_omega, sp);
                    isco = kerr_isco_radius(sp.st.chi1_LN, sp.st.chi2_LN, m1, m2);
                }
                to = of_lane(q, isco, kPanelPoints - 1);
                shrink = pow(to / ra, 1.0 / kPanelsInner);
                if (!(to < 0.999 * ra)) stage = 3;
            } else if (stage < 2) {
                to = stage == 0 ? rf : 10.0;
                shrink = pow(to / ra, 1.0 / ceil(log(ra / to) / kPanelLog));
            }
            if (stage == 3) {
                to = 0.0;
                shrink = on ? hand->shrink : kPanelRatio;
            }
        }
        double rb = ra * shrink;
        bool edge = stage < 3 && rb < to * (1.0 + 1e-9);  // the panel ends its stretch
        if (!expanded) {
            const double turn = kTurnPart * 2.0 * kPi * fabs(start_drdt) / start_omega;
            if (ra - rb > turn) {
                rb = ra - turn;
                edge = stage < 3 && rb - to < 0.25 * turn;
            }
        }
        if (edge) rb = to;
        const double width = ra - rb;
        // What the guess of this panel reads of the one before: the logarithms of the lane's radius, momenta and
        // frequency. A row that goes on from its edges has the last three in single precision (see the guess).
        const double log_r_before = log_r;
        double log_prst_before = 0.0, log_pphi_before = 0.0, log_omega_before = 0.0;
        float single_before[3] = {0.f, 0.f, 0.f};
        if (on) {
            single_before[0] = logf((float)-prst);
            single_before[1] = logf((float)pphi);
            single_before[2] = logf((float)e.omega);
        } else {
            log_prst_before = log(-prst);
            log_pphi_before = log(pphi);
            log_omega_before = log(e.omega);
        }
        r = ra - c * width;
        log_r = log(r);
        const double root = ham_rsqrt(r);  // (with ln r: once a point, for the potentials and the Hamiltonian)
        const RadialPotentials g = radial_potentials(sh.hrow, R[29], r, root, log_r);
        // A row that goes on evaluates the model several times at each point, at one radius: what the Hamiltonian
        // has of the radius and the spins is made when the spins are read (ham_point), and an evaluation is the
        // rest (ham_at). The other rows have the whole Hamiltonian each time, as the model does.
        HamPointOf<MarchReal> at_point;
        auto read_spins = [&](double omega, bool read) {
            spins_at(omega, read);
            if (on) at_point = ham_point<MarchReal>(r, root, log_r, R, sp.S, g.Apm, g.dApm, g.Dbpm, g.dDbpm);
        };
        auto slopes_at = [&](double at_prst, double at_pphi) {
            if (!on) return point_slopes(sh.row, table, exact, sp, g, r, at_prst, at_pphi, width);
            const HamAtOf<MarchReal> h = ham_at(at_point, at_prst, at_pphi);
            return point_slopes(h,
                                orbit_flux(exact, exact != nullptr, sh.row.hot, table, h.omega, h.omega_circ, h.H,
                                           at_pphi, R[0], sp.chiS, sp.chiA),
                                at_prst, at_pphi, width);
        };
        const PaRadial pg{g.Dbpm, g.dDbpm, g.Apm, g.dApm};
        // A guess of the state at the point, for every panel but the first of a row: the momenta and the frequency
        // are close to powers of r, so the cubic in ln r through their logarithms at the last four points of the
        // panel before.
        double guess_prst = 0.0, guess_pphi = 0.0, guess_omega = 0.0;
        if (on) {
            // A row that goes on from its edges: the same cubic in single precision, but for the differences of
            // ln r, which are of close numbers. (Its panels are solved to a move of kNewtonSmall, far above the
            // rounding of a guess; in double precision the three logarithms and exponentials of every point were
            // a third of the double precision of the kernel.)
            double x[4];
            float gap[4], sums[3] = {0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                x[k] = of_lane(q, log_r_before, 4 + k);
                gap[k] = (float)(log_r - x[k]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float weight = 1.f;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (j != k) weight *= gap[j] / (float)(x[k] - x[j]);
#pragma unroll
                for (int i = 0; i < 3; ++i) sums[i] = fmaf(weight, of_lane(q, single_before[i], 4 + k), sums[i]);
            }
            guess_prst = -expf(sums[0]);
            guess_pphi = expf(sums[1]);
            guess_omega = expf(sums[2]);
        } else {
            guess_pphi = r / sqrt(r - 3.0);
            guess_omega = 1.0 / (r * sqrt(r));
        }
        if (panels && !on) {
            double x[4], u = 0.0, v = 0.0, w = 0.0;
#pragma unroll
            for (int k = 0; k < 4; ++k) x[k] = of_lane(q, log_r_before, 4 + k);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                double weight = 1.0;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (j != k) weight *= (log_r - x[j]) / (x[k] - x[j]);
                u = fma(weight, of_lane(q, log_prst_before, 4 + k), u);
                v = fma(weight, of_lane(q, log_pphi_before, 4 + k), v);
                w = fma(weight, of_lane(q, log_omega_before, 4 + k), w);
            }
            guess_prst = -exp(u);
            guess_pphi = exp(v);
            guess_omega = exp(w);
        }
        if (stage == 0) {
            // The post-adiabatic expansion of the model at the points of the panel: from the circular orbit of each
            // radius, eight orders. An odd order gives the radial momentum from the slope of pphi in r, an even
            // one the angular momentum from the slope of prst.
            double omega = guess_omega;
            spins_at(omega, true);
            pphi = circular_pphi(r, R, sp.S, pg, guess_pphi);
            prst = 0.0;
            omega = ham_native_node(r, 0.0, pphi, R, sp.S, g.Apm, g.dApm, g.Dbpm, g.dDbpm).omega;
            // (every order reads the table of the spins at its own frequency, as the model does)
            bool real = true;
            // pySEOBNR models/SEOBNRv5HM.py: PA_order = 8 (postadiabatic_C_prec.pyx: compute_postadiabatic_solution)
            for (int order = 1; order <= 8; ++order) {
                const bool odd = order & 1;
                const double slope = over_lanes(q, slope_of, odd ? pphi : prst) / -width;
                spins_at(omega, true);
                const HamPA h = ham_pa_native(r, prst, pphi, R, sp.S, pg);
                // the flux of the order, over nu, in double precision: the orders take slopes of what it made
                const double flux =
                    (exact ? pa_flux_exact(amplitudes.exact, sh.row.hot, h.omega, h.omega_circ, nu * h.H - 1.0, pphi,
                                           sp.chiS, sp.chiA)
                           : flux_thread(table, h.omega, h.omega_circ, nu * h.H, pphi, sp.chiS, sp.chiA))
                    / nu;
                omega = h.omega;
                if (odd) {
                    prst = expansion_prst(h, nu, flux, prst, pphi, slope);
                } else {
                    bool ok;
                    pphi = expansion_pphi(h, nu, flux, r, prst, pphi, slope,
                                          sp.st.chi1_L * pn.X1 + sp.st.chi2_L * pn.X2, &ok);
                    real &= ok;
                }
            }
            // (the stretch does not read the slopes of the momenta, so this needs no flux)
            spins_at(omega, true);
            e = point_slopes(ham_native_node(r, prst, pphi, R, sp.S, g.Apm, g.dApm, g.Dbpm, g.dDbpm), 0.0, prst, pphi,
                             width);
            if (__any_sync(q.mask, !real || !isfinite(prst) || !isfinite(pphi) || !(e.drdt < 0.0))) term = -11;
            if (panels == 0) {
                // the state at r0: the polynomial through the points of the first panel, carried back
                start[2] = over_lanes(q, kPanelStart, prst);
                start[3] = over_lanes(q, kPanelStart, pphi);
                double at_start[2] = {0.0, 0.0};
                if (lane == 0) {
                    StepSpins first;
                    row_spins(b, row, d.omega_start, first);
                    const HamEval h0 = ham_eval2(r0, start[2], start[3], R, first.S);
                    at_start[0] = h0.H;
                    at_start[1] = h0.omega_circ;
                }
                start_H = of_lane(q, at_start[0], 0);
                start_circ = of_lane(q, at_start[1], 0);
            }
        } else {
            if (panels == 0 && !on) {
                // The first panel of a row without the stretch has no panel before it. A guess: the circular orbit
                // of each radius, and the frequency and the radial momentum of the start carried on by their leading
                // powers of r.
                const double closer = ra / r;
                spins_at(start_omega * closer * sqrt(closer), true);
                pphi = circular_pphi(r, R, sp.S, pg, guess_pphi);
                prst = start[2] * closer * closer * closer * sqrt(closer);
            } else {
                prst = guess_prst;
                pphi = guess_pphi;
                read_spins(guess_omega, true);
            }
            e = slopes_at(prst, pphi);
            if (off_table(e.omega)) {
                // the guess of the frequency was off by enough to turn the spins: the table again, at the frequency
                // that the guess of the state has
                read_spins(e.omega, true);
                e = slopes_at(prst, pphi);
            }
            // How the slopes of the momenta change with the momenta, by differences (the flux is in single
            // precision: a difference of less than a thousandth would be its noise). Then the blocks of the lane's
            // point in the Newton matrix: one minus the integration matrix times these changes at each point.
            float m[kPanelPoints][4];
            {
                float change[4];
#pragma unroll
                for (int moved = 0; moved < 2; ++moved) {
                    const double del = 1e-3 * (moved ? pphi : fmax(fabs(prst), 1e-4));
                    const PointSlopes there = slopes_at(prst + (moved ? 0.0 : del), pphi + (moved ? del : 0.0));
                    change[moved] = (float)((there.f[2] - e.f[2]) / del);
                    change[2 + moved] = (float)((there.f[3] - e.f[3]) / del);
                }
#pragma unroll
                for (int j = 0; j < kPanelPoints; ++j) {
                    const float a = (float)integral[j];
#pragma unroll
                    for (int w = 0; w < 4; ++w)
                        m[j][w] = (j == lane && (w == 0 || w == 3) ? 1.0f : 0.0f) - a * of_lane(q, change[w], j);
                }
            }
            if (panel_eliminate(q, m)) term = -11;
            bool small = false;
            const int least = on ? kNewtonOn : kNewtonSteps;
            for (int step = 0; step < kNewtonSteps + kNewtonMore && !(small && step >= least) && !term; ++step) {
                // the residual of the lane's point, then the step of every point, which the lanes solve for together
                float move[2];
#pragma unroll
                for (int a = 0; a < 2; ++a)
                    move[a] = (float)(start[2 + a] - (a ? pphi : prst) + over_lanes(q, integral, e.f[2 + a]));
                panel_solve(q, m, move);
                const double size =
                    largest_of_lanes(q, fmax(fabs(move[0]) / (fabs(prst) + 1e-6), fabs(move[1]) / fabs(pphi)));
                small = size < kNewtonSmall;
                if (__any_sync(q.mask, !isfinite(move[0]) || !isfinite(move[1]))) term = -11;
                prst += move[0];
                pphi += move[1];
                if (on) {
                    // The spins stay as they are for an evaluation; after a step that was not small they are read
                    // at the frequency of the new state, and the state is evaluated again. So the last step is
                    // made with the spins of a frequency that is off by less than a small step.
                    e = slopes_at(prst, pphi);
                    if (!small) {
                        read_spins(e.omega, off_table(e.omega));
                        e = slopes_at(prst, pphi);
                    }
                } else {
                    spins_at(e.omega, off_table(e.omega));
                    e = slopes_at(prst, pphi);
                }
            }
            if (!small) term = -11;
        }
        // the time and the phase: the integrals of their slopes
        t = start[0] + over_lanes(q, integral, e.f[0]);
        phi = start[1] + over_lanes(q, integral, e.f[1]);
        // pySEOBNR eob/dynamics/integrate_ode_prec.py: check_terminal, inside 6 M as in compute_dynamics_prec_opt
        // The rules of the model that end an orbit, at the point of the lane.
        // (every lane takes part in every shuffle of its row: one that a lane skipped would be undefined)
        const int lane_before = lane ? lane - 1 : 0;
        const double omega_shifted = of_lane(q, e.omega, lane_before);
        const double omega_before = lane ? omega_shifted : start_omega;
        int rule = 0;
        if (!(e.drdt < 0.0) || !isfinite(t) || !isfinite(phi)) rule = -2;
        else if (r <= 6.0) {
            if (r <= 1.4) rule = 1;
            else if (!isfinite(e.omega) || !isfinite(e.dprdt) || !isfinite(e.omega_circ)) rule = -2;
            else if (e.omega < omega_before) rule = 3;  // the frequency has turned
            else if (r < 3.0 && e.dprdt > 0.0) rule = 6;
            else if (r < 3.0 && e.omega_circ > 1.0) rule = 7;
            else if (e.omega > omega_last) rule = 9;
        }
        const unsigned ended = (__ballot_sync(q.mask, rule != 0) >> q.base) & ((1u << kPanelPoints) - 1u);
        const int last = ended ? __ffs((int)ended) - 1 : kPanelPoints - 1;  // the last point of the orbit in this panel
        // The point of the lane, as the stages after this one read the orbit: the end of the knot that starts at
        // the point of the lane before. A whole orbit has its start as its first point (a row that goes on has the
        // points of its edges, and the last of them is where its panels start).
        {
            if (!on && panels == 0 && lane == 0) {
                OrbitPoint& first = points[0];
                first.t = start[0];
                first.y[kAtR] = ra;
                first.y[kAtPhi] = start[1];
                first.y[kAtPrst] = start[2];
                first.y[kAtPphi] = start[3];
                first.y[kAtOmega] = first_omega;
                first.y[kAtH] = start_H;
                first.y[kAtCirc] = start_circ;
            }
            OrbitPoint& mine = points[count + lane + 1];
            mine.t = t;
            mine.y[kAtR] = r;
            mine.y[kAtPhi] = phi;
            mine.y[kAtPrst] = prst;
            mine.y[kAtPphi] = pphi;
            mine.y[kAtOmega] = e.omega;
            mine.y[kAtH] = e.H;
            mine.y[kAtCirc] = e.omega_circ;
            mine.y[kAtChi1] = sp.chiS + sp.chiA;
            mine.y[kAtChi2] = sp.chiS - sp.chiA;
        }
        if (knot_reference < 0) {
            const unsigned passed = (__ballot_sync(q.mask, e.omega >= pn.omega_ref) >> q.base) & ((2u << last) - 1u);
            if (passed) knot_reference = count + __ffs((int)passed) - 1;
        }
        count += last + 1;
        if (term) break;
        if (ended) {
            term = of_lane(q, rule, last);
            break;
        }
        // on to the next panel, which starts where this one ends
        ++panels;
        ++in_stage;
        ra = rb;
        start[0] = of_lane(q, t, kPanelPoints - 1);
        start[1] = of_lane(q, phi, kPanelPoints - 1);
        start[2] = of_lane(q, prst, kPanelPoints - 1);
        start[3] = of_lane(q, pphi, kPanelPoints - 1);
        start_omega = of_lane(q, e.omega, kPanelPoints - 1);
        start_drdt = of_lane(q, e.drdt, kPanelPoints - 1);
        if (edge) {
            if (stage == 1) knot_ten = count - 1;
            if (stage == 2) knot_stable = count - 1;
            if (stage == 2) {
                // pySEOBNR models/SEOBNRv5HM.py: SEOBNRv5PHM_opt._evaluate_model, t_attach = t_ISCO - NR_deltaT
                // The waveform is attached at the crossing of the last stable orbit less a fitted time, or at the
                // end of the orbit if that is sooner. The orbit goes on until it is 3 M past that.
                double stop = 0.0;
                if (lane == kPanelPoints - 1) {
                    const double ap = sp.st.chi1_LN * m1 + sp.st.chi2_LN * m2,
                                 am = sp.st.chi1_LN * m1 - sp.st.chi2_LN * m2;
                    stop = t - nr_delta_t(nu, ap, am) + 3.0;
                }
                t_cut = of_lane(q, stop, kPanelPoints - 1);
            }
            ++stage;
            in_stage = 0;
            enter = true;
        }
        if (stage == 3 && start[0] >= t_cut) term = 2;
        else if (stage == 3 && in_stage >= kPanelsLast) term = -1;
        else if ((kHanded ? count : panels * kPanelPoints) + kPanelPoints > kOdeCap) term = -1;
    }
    // pySEOBNR eob/dynamics/integrate_ode_prec.py: compute_dynamics_prec_opt, the peak of omega (parabolaExtrema there)
    // The end: a frequency that turned has its peak inside the last panel (the largest value of the polynomial
    // through the frequencies of the start and the points of the panel).
    double t_peak = -1.0;
    if (term == 3) {
        double omegas[kPanelPoints + 1], times[kPanelPoints + 1];
        omegas[0] = start_omega;
        times[0] = start[0];
#pragma unroll
        for (int k = 0; k < kPanelPoints; ++k) {
            omegas[k + 1] = of_lane(q, e.omega, k);
            times[k + 1] = of_lane(q, t, k);
        }
        // The polynomial through nine values at s, times a constant above zero (values null: of ones, the constant):
        // the sum over the points of weight times value times the product of s - x over the other points. It has
        // no division, and a search compares its values as they are.
        auto along = [&](const double* values, double s) {
            double before[kPanelPoints + 1], product = 1.0, sum = 0.0;
#pragma unroll
            for (int k = 0; k <= kPanelPoints; ++k) {
                before[k] = product;
                product *= s - (k ? kColC[k - 1] : 0.0);
            }
            product = 1.0;
#pragma unroll
            for (int k = kPanelPoints; k >= 0; --k) {
                sum = fma(kColBary[k] * (values ? values[k] : 1.0), before[k] * product, sum);
                product *= s - (k ? kColC[k - 1] : 0.0);
            }
            return sum;
        };
        int top = 0;
#pragma unroll
        for (int k = 1; k <= kPanelPoints; ++k)
            if (omegas[k] > omegas[top]) top = k;
        double lo = top > 1 ? kColC[top - 2] : 0.0, hi = top < kPanelPoints ? kColC[top] : 1.0;
        // Its largest value between the neighbours of the largest sample. Each lane has a place between the ends,
        // and the places around the best one are the next ends: 4.5 times closer a round, to 1e-8 of a panel.
        for (int round = 0; round < 12; ++round) {
            const double step = (hi - lo) / (kPanelPoints + 1);
            const double value = along(omegas, lo + step * (lane + 1));
            const double best = largest_of_lanes(q, value);
            const unsigned at = (__ballot_sync(q.mask, value == best) >> q.base) & ((1u << kPanelPoints) - 1u);
            const double middle = lo + step * __ffs((int)at);
            lo = middle - step;
            hi = middle + step;
        }
        t_peak = along(times, 0.5 * (lo + hi)) / along(nullptr, 0.5 * (lo + hi));
    }
    __syncwarp(q.mask);
    // The splines of the points that the stages after this one read, a lane a value (the last lane: the two spins).
    // (The rows of the bins have theirs from a kernel of their own, knot_fits_kernel.)
    if (!kHanded && term > 0 && count > 0) {
        knot_moments<double>(points, count, lane);
        if (lane == kPanelPoints - 1) knot_moments<double>(points, count, kAtChi2);
    }
    if (lane == 0) {
        b.ode_count[row] = term > 0 ? count : 0;
        info[0] = count > 0 ? points[count].t : 0.0;
        info[1] = term;
        info[2] = omega_last;
        info[3] = t_peak;
        info[4] = knot_ten;
        info[5] = knot_stable;
        info[6] = knot_reference;
    }
}

// The whole orbit of every row.
__global__ void __launch_bounds__(32, kOrbitBlocks) orbit_kernel(int n, DynBuffers b) {
    extern __shared__ __align__(16) double orbit_memory[];
    orbit_rows<false>(n, b, orbit_memory, kOrbitWhole, nullptr, nullptr);
}

}  // namespace gwsl::seobnr
