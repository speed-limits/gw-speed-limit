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

// The cubic splines of the knots. The sweeps are recurrences, but what they read of the knots is
// not, and the knots are records in global memory. The values of kFitChunk knots are read first
// and the recurrence then runs on registers, so the waits for the loads of a chunk are at the
// same time. (With one load in each step the fits were 19% of the time of the kernel.)
constexpr int kFitChunk = 8;
// width(i): the interval i. value(i), i = 0 .. count: the function at the knots. moment(i),
// upper(i), i = 1 .. count - 1: where the second derivatives and the factors of the sweep go.
template <class Width, class Value, class Moment, class Upper>
SEOB_DEV void col_curvatures(int count, Width width, Value value, Moment moment, Upper upper, double& first_M,
                             double& last_M) {
    first_M = last_M = 0.0;
    if (count == 2) {
        const double s0 = (value(1) - value(0)) / width(0), s1 = (value(2) - value(1)) / width(1);
        first_M = last_M = 2 * (s1 - s0) / (width(0) + width(1));
        moment(1) = first_M;
    } else if (count > 2) {
        double cp = 0.0, dp = 0.0, prev_slope = (value(1) - value(0)) / width(0);
        for (int i0 = 1; i0 < count; i0 += kFitChunk) {
            double w[kFitChunk + 1], v[kFitChunk + 1];
#pragma unroll
            for (int j = 0; j <= kFitChunk; ++j) {
                w[j] = width(min(i0 - 1 + j, count - 1));
                v[j] = value(min(i0 + j, count));
            }
#pragma unroll
            for (int j = 0; j < kFitChunk; ++j) {
                const int i = i0 + j;
                if (i >= count) continue;
                const double h0 = w[j], h1 = w[j + 1], next_slope = (v[j + 1] - v[j]) / h1;
                double a = h0, b = 2 * (h0 + h1), c = h1;
                if (i == 1) {
                    b += h0 * (h0 + h1) / h1;
                    c -= h0 * h0 / h1;
                    a = 0.0;
                }
                if (i == count - 1) {
                    b += h1 * (h0 + h1) / h0;
                    a -= h1 * h1 / h0;
                    c = 0.0;
                }
                const double inv = 1.0 / (b - a * cp);
                cp = c * inv;
                dp = (6 * (next_slope - prev_slope) - a * dp) * inv;
                moment(i) = dp;
                upper(i) = cp;
                prev_slope = next_slope;
            }
        }
        double next = moment(count - 1);
        for (int i0 = count - 2; i0 >= 1; i0 -= kFitChunk) {
            double mv[kFitChunk], uv[kFitChunk];
#pragma unroll
            for (int j = 0; j < kFitChunk; ++j) {
                mv[j] = moment(max(i0 - j, 1));
                uv[j] = upper(max(i0 - j, 1));
            }
#pragma unroll
            for (int j = 0; j < kFitChunk; ++j) {
                const int i = i0 - j;
                if (i < 1) continue;
                next = mv[j] - uv[j] * next;
                moment(i) = next;
            }
        }
        const double h0 = width(0), h1 = width(1);
        first_M = moment(1) + h0 / h1 * (moment(1) - moment(2));
        const double a = width(count - 2), b = width(count - 1);
        last_M = moment(count - 1) + b / a * (moment(count - 1) - moment(count - 2));
    }
}
SEOB_DEV void col_fit_ode(double* nodes, int count, int col, double last, double first) {
    if (count <= 0) return;
    const bool anchored_right = col >= 4;
    const int base = col == 6 ? 24 : col == 5 ? 22 : col == 4 ? 23 : 2 + col;
    const int coeff = col == 6 ? 32 : col == 5 ? 29 : col == 4 ? 26 : 6 + 4 * col;
    auto node = [&](int i) { return nodes + (size_t)i * kOdeNode; };
    auto value = [&](int i) {
        if (i == count) return last;
        if (anchored_right) return i == 0 ? first : node(i - 1)[base];
        return node(i)[base];
    };
    auto width = [&](int i) { return node(i)[1]; };
    double first_M, last_M;
    col_curvatures(
        count, width, value, [&](int i) -> double& { return node(i)[coeff]; },
        [&](int i) -> double& { return node(i)[coeff + 1]; }, first_M, last_M);
    double M = first_M;
    for (int i0 = 0; i0 < count; i0 += kFitChunk) {
        double w[kFitChunk], v[kFitChunk + 1], nm[kFitChunk];
#pragma unroll
        for (int j = 0; j < kFitChunk; ++j) {
            w[j] = width(min(i0 + j, count - 1));
            nm[j] = i0 + j + 1 >= count ? last_M : node(i0 + j + 1)[coeff];
        }
#pragma unroll
        for (int j = 0; j <= kFitChunk; ++j) v[j] = value(min(i0 + j, count));
#pragma unroll
        for (int j = 0; j < kFitChunk; ++j) {
            const int i = i0 + j;
            if (i >= count) continue;
            double* nd = node(i);
            const double next_M = nm[j];
            const double h2 = w[j] * w[j], diff = v[j + 1] - v[j];
            nd[coeff] = anchored_right ? diff + h2 * (M + 2 * next_M) / 6 : diff - h2 * (2 * M + next_M) / 6;
            nd[coeff + 1] = h2 * (anchored_right ? next_M : M) / 2;
            nd[coeff + 2] = h2 * (next_M - M) / 6;
            if (col == 2 || col == 3) nd[coeff + 3] = 0.0;
            M = next_M;
        }
    }
}
SEOB_DEV void col_fit_spin(double* nodes, int count, int component, double* moments) {
    const int spin = component == 0 ? 25 : 35, scratch = component == 0 ? 9 : 13;
    auto node = [&](int i) { return nodes + (size_t)i * kOdeNode; };
    const double start = moments[kOdeCap];
    double first_M, last_M;
    col_curvatures(
        count, [&](int i) { return node(i)[1]; }, [&](int i) { return i == 0 ? start : node(i - 1)[spin]; },
        [&](int i) -> double& { return moments[i - 1]; }, [&](int i) -> double& { return node(i - 1)[scratch]; },
        first_M, last_M);
    moments[count - 1] = last_M;
    for (int i = 0; i < count; ++i) node(i)[scratch] = 0.0;
}

// The spins of a row at an orbital frequency, with the constants of the Hamiltonian that depend on them.
SEOB_HD void row_spins(const DynBuffers& b, int row, double omega, StepSpins& o) {
    o.st = spin_at(b.spins.grid[row], b.spins.y + (size_t)row * kSpinKnots * kSpinWords, b.rows[row].pn, omega);
    step_spin_constants(b.rows[row], o);
}

// A thread a side of a row (grid (blocks of rows, 2): the blocks with y = 0 go towards the merger).
__global__ void spin_history_kernel(int n, DynBuffers b) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    const bool up = blockIdx.y == 0;
    const PnRowIn p = b.rows[row].pn;
    const SpinGrid g = spin_grid(p);
    SpinReal* reference = b.spins.y + ((size_t)row * kSpinKnots + kSpinDown) * kSpinWords;
    int made = 0;
    if (!b.rows[row].status && g.step_up > 0.0 && (up || g.step_down > 0.0)) {
        PnNative exact;
        double mass[kPnMassTerms];
        pn_mass_terms(p, mass);
        pn_native_build(p.nu, p.m1, p.m2, p.X1, p.X2, mass, exact);
        const PnNativeOf<SpinReal> c = pn_native_as<SpinReal>(exact);
        made = up ? spin_side(p, c, g.rho_ref, -g.step_up, kSpinUp, 1, true, reference)
                  : spin_side(p, c, g.rho_ref, g.step_down, kSpinDown, -1, false, reference);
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
// The energy flux of a state, over nu: from the generated amplitudes of a row with unequal masses (exact, with the
// part of its flux table that they read), or by the direct formula for equal masses (exact is null).
SEOB_DEV double orbit_flux(const FluxReal* exact, const FluxHot& hot, const FluxTable& table, double omega,
                           double omega_circ, double H, double pphi, double nu, double chiS, double chiA) {
    if (exact)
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
SEOB_DEV RadialPotentials radial_potentials(const double hrow[8][kHamDeg], double R29, double r) {
    const double rs = ham_rsqrt(r), lg = log(r);
    double P[kHamPolys], D[kHamPolys];
#pragma unroll
    for (int k = 0; k < 8; ++k) ham_poly_eval(hrow[k], r, &P[kHamPolyR + k], &D[kHamPolyR + k]);
    RadialPotentials g;
    ham_native_radial(r, lg, rs * rs, P, D, R29, &g.Apm, &g.dApm, &g.Dbpm, &g.dDbpm);
    return g;
}

// pySEOBNR eob/dynamics/rhs_precessing.pyx: get_rhs_prec
// The equations of motion at a point, with the radius as the coordinate: f is the slope of t, phi, prst and pphi
// along a panel of the given width, from its start (s = 0) inwards to its end (s = 1). The time derivatives of r
// and prst are kept for the rules that end an orbit. From the Hamiltonian at the point and the flux there, over nu.
struct PointSlopes {
    double f[4], H, omega, omega_circ, drdt, dprdt;
};
SEOB_DEV PointSlopes point_slopes(const HamFull& h, double flux, double prst, double pphi, double width) {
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
SEOB_DEV PointSlopes point_slopes(const OrbitRow& sh, const FluxTable& table, const FluxReal* exact,
                                  const StepSpins& sp, const RadialPotentials& g, double r, double prst, double pphi,
                                  double width) {
    const HamFull h = ham_native_node(r, prst, pphi, sh.R, sp.S, g.Apm, g.dApm, g.Dbpm, g.dDbpm);
    return point_slopes(h,
                        orbit_flux(exact, sh.hot, table, h.omega, h.omega_circ, h.H, pphi, sh.R[0], sp.chiS, sp.chiA),
                        prst, pphi, width);
}

// ------------------------------------------------------------------------------------------------- the kernel
constexpr double kPanelRatio = 0.9;                // of the radii of the two ends of a panel: none is longer
constexpr double kPanelLog = 0.10536051565782628;  // -ln kPanelRatio
constexpr int kPanelsInner = 6;                    // panels from 10 M in to the last stable orbit
constexpr int kPanelsLast = 8;                     // at most, inside the last stable orbit
constexpr int kNewtonSteps = 3;                    // of every panel
constexpr int kNewtonMore = 5;                     // more, only for a panel whose third step is not small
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

// The whole orbit of a row. Eight lanes a row, four rows a warp; a lane is a point of the panel at hand.
__global__ void __launch_bounds__(32, kOrbitBlocks) orbit_kernel(int n, DynBuffers b) {
    extern __shared__ __align__(16) double orbit_memory[];
    const RowLanes q = row_lanes();
    const int lane = q.lane, slot = q.base / kPanelPoints, row = blockIdx.x * kOrbitRows + slot;
    if (row >= n) return;
    const DynRow& d = b.rows[row];
    double* info = b.ode_info + (size_t)row * 8;
    if (lane == 0) {
        b.ode_count[row] = 0;
        info[1] = -1.0;
    }
    if (d.status) return;
    PanelShared& sh = reinterpret_cast<PanelShared*>(orbit_memory)[slot];
    const OrbitAmplitudes amplitudes = stage_orbit_row(b, row, lane, kPanelPoints, sh.row);
    const FluxReal* exact = amplitudes.flux;
    if (lane == 0) {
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
        if (read) near = spin_near(grid, spin_table, omega);
        sp.st = spin_at(near, pn, omega);
        step_spin_constants(R, pn, sp);
    };

    // pySEOBNR eob/dynamics/initial_conditions_aligned_precessing.py: IC_cons_augm (the same two conditions)
    // The first radius: where the circular orbit turns at the frequency of the start of the waveform. Each lane
    // takes a radius near a centre, and the polynomial through the eight frequencies gives the radius: first around
    // the Keplerian radius, then around the result, a thousand times closer (to the last digits).
    double r0 = 0.0;
    row_spins(b, row, d.omega_start, sp);
    {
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
    // Which rows have the post-adiabatic stretch is the model's rule (sp has the spins at the start here).
    const double rf = stretch_end(d, sp);
    const bool expanded = has_inspiral(r0, rf);

    // The start of the panel at hand, which every lane has: t, phi, prst, pphi, and the frequency and dr/dt there.
    double start[4] = {0.0, 0.0, 0.0, 0.0}, start_omega = d.omega_start, start_drdt = 0.0;
    double start_H = 0.0, start_circ = 0.0;  // the energy and the circular frequency at r0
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
    int stage = expanded ? 0 : r0 > 10.01 ? 1 : 2, in_stage = 0, panels = 0, count = 0, term = 0;
    bool enter = true;
    double ra = r0, to = 0.0, shrink = 1.0, t_cut = 1e300;
    double end_state[4] = {0.0, 0.0, 0.0, 0.0};  // r, phi, prst, pphi where the orbit ends
    // Landmarks for the stage after this one: the knots that end at 10 M and at the last stable orbit, and the knot
    // in which the frequency passes the reference frequency of the spins (-1: the orbit has none).
    int knot_ten = -1, knot_stable = -1, knot_reference = -1;
    double* nodes = b.ode + (size_t)row * kOdeCap * kOdeNode;
    // The point of the lane: its radius (and logarithm), its state and what the model reads there.
    double r = r0, log_r = 0.0, t = 0.0, phi = 0.0, prst = 0.0, pphi = 0.0;
    PointSlopes e = {};
    while (!term) {
        if (enter) {
            enter = false;
            if (stage == 2) {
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
                shrink = kPanelRatio;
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
        // what the guess of this panel reads of the one before: the logarithms of the lane's radius and momenta
        const double log_r_before = log_r, log_prst_before = log(-prst), log_pphi_before = log(pphi),
                     log_omega_before = log(e.omega);
        r = ra - c * width;
        log_r = log(r);
        const RadialPotentials g = radial_potentials(sh.hrow, R[29], r);
        const PaRadial pg{g.Dbpm, g.dDbpm, g.Apm, g.dApm};
        // A guess of the state at the point, for every panel but the first of a row: the momenta and the frequency
        // are close to powers of r, so the cubic in ln r through their logarithms at the last four points of the
        // panel before.
        double guess_prst = 0.0, guess_pphi = r / sqrt(r - 3.0), guess_omega = 1.0 / (r * sqrt(r));
        if (panels) {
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
            if (panels == 0) {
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
                spins_at(guess_omega, true);
            }
            e = point_slopes(sh.row, table, exact, sp, g, r, prst, pphi, width);
            if (spin_far(near, e.omega)) {
                // the guess of the frequency was off by enough to turn the spins: the table again, at the frequency
                // that the guess of the state has
                spins_at(e.omega, true);
                e = point_slopes(sh.row, table, exact, sp, g, r, prst, pphi, width);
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
                    const PointSlopes there = point_slopes(sh.row, table, exact, sp, g, r, prst + (moved ? 0.0 : del),
                                                           pphi + (moved ? del : 0.0), width);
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
            for (int step = 0; step < kNewtonSteps + kNewtonMore && !(small && step >= kNewtonSteps) && !term; ++step) {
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
                spins_at(e.omega, spin_far(near, e.omega));
                e = point_slopes(sh.row, table, exact, sp, g, r, prst, pphi, width);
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
        // The knot of the lane, as the stages after this one read the orbit: the stretch that ends at its point,
        // which starts at the point of the lane before (or at the start of the panel).
        {
            const double shifted[4] = {of_lane(q, t, lane_before), of_lane(q, phi, lane_before),
                                       of_lane(q, prst, lane_before), of_lane(q, pphi, lane_before)};
            double before[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) before[i] = lane ? shifted[i] : start[i];
            double* nd = nodes + (size_t)(count + lane) * kOdeNode;
            nd[0] = before[0];
            nd[1] = t - before[0];
            nd[2] = ra - (lane ? kColC[lane - 1] : 0.0) * width;
            nd[3] = before[1];
            nd[4] = before[2];
            nd[5] = before[3];
            nd[22] = e.H;
            nd[23] = e.omega;
            nd[24] = e.omega_circ;
            nd[25] = sp.chiS + sp.chiA;
            nd[35] = sp.chiS - sp.chiA;
        }
        if (knot_reference < 0) {
            const unsigned passed = (__ballot_sync(q.mask, e.omega >= pn.omega_ref) >> q.base) & ((2u << last) - 1u);
            if (passed) knot_reference = count + __ffs((int)passed) - 1;
        }
        count += last + 1;
        end_state[0] = ra - kColC[last] * width;
        end_state[1] = of_lane(q, phi, last);
        end_state[2] = of_lane(q, prst, last);
        end_state[3] = of_lane(q, pphi, last);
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
        else if ((panels + 1) * kPanelPoints > kOdeCap) term = -1;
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
        if (lane == 0) {
            auto along = [&](const double* values, double s) {
                double above = 0.0, below = 0.0;
                for (int k = 0; k <= kPanelPoints; ++k) {
                    const double at = k ? kColC[k - 1] : 0.0;
                    if (s == at) return values[k];
                    const double weight = kColBary[k] / (s - at);
                    above += weight * values[k];
                    below += weight;
                }
                return above / below;
            };
            int top = 0;
            for (int k = 1; k <= kPanelPoints; ++k)
                if (omegas[k] > omegas[top]) top = k;
            double lo = top > 1 ? kColC[top - 2] : 0.0, hi = top < kPanelPoints ? kColC[top] : 1.0;
            for (int it = 0; it < 60; ++it) {
                const double low = lo + (hi - lo) / 3.0, high = hi - (hi - lo) / 3.0;
                if (along(omegas, low) < along(omegas, high)) lo = low;
                else hi = high;
            }
            t_peak = along(times, 0.5 * (lo + hi));
        }
    }
    __syncwarp(q.mask);
    // The fits of the knots that the stages after this one read, a lane a column.
    if (term > 0 && count > 0) {
        const double* end = nodes + (size_t)(count - 1) * kOdeNode;
        if (lane < 7) {
            const double last_value = lane < 4 ? end_state[lane] : lane == 4 ? end[23] : lane == 5 ? end[22] : end[24];
            col_fit_ode(nodes, count, lane, last_value, lane == 4 ? d.omega_start : lane == 5 ? start_H : start_circ);
        } else {
            for (int spin = 0; spin < 2; ++spin) {
                double* moments = b.spin_moments + ((size_t)row * 2 + spin) * kSpinMomentStride;
                moments[kOdeCap] = nodes[spin == 0 ? 25 : 35];
                col_fit_spin(nodes, count, spin, moments);
            }
        }
    }
    if (lane == 0) {
        b.ode_count[row] = term > 0 ? count : 0;
        info[0] = count > 0 ? nodes[(size_t)(count - 1) * kOdeNode] + nodes[(size_t)(count - 1) * kOdeNode + 1] : 0.0;
        info[1] = term;
        info[2] = omega_last;
        info[3] = t_peak;
        info[4] = knot_ten;
        info[5] = knot_stable;
        info[6] = knot_reference;
    }
}

}  // namespace gwsl::seobnr
