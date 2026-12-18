// The orbit of a row from bins in radius, relative to one stored orbit of the event (the fiducial).
//
// Outside 1.2 times the last stable orbit of a row its two momenta are solved at fixed radii (the edges) as
// differences from the fiducial's at the same radius, from the model's equations at those radii only. Its time and
// phase are the fiducial's plus the integral of the difference of the rates. From the innermost edge on, the orbit
// is the model's own, in the panels of the orbit kernel (orbit.cuh). The result is written as the points of that
// kernel's orbit (OrbitPoint), so the merger and the nodes read it unchanged.
//
// Three kernels, each with the lanes that its work has:
//   radial_start_kernel  a thread a row: its first radius and its edges (a short chain of its own)
//   radial_edges_kernel  the edges of a row on lanes, two rows a warp: what an edge holds stays in registers, what
//                        the row gives its edges is read once for all of them, and a pass is one step of the chain
//   radial_march_kernel  the points of a panel on lanes, four rows a warp (orbit_rows): from the innermost edge in
//                        to the attachment, and the fits of the knots. A row whose edges do not hold (too short an
//                        orbit, a start outside the table, differences that did not settle) has its whole orbit here.
// Then knot_fits_kernel makes the splines of the points of every row, which the merger and the nodes read.
#pragma once

#include "waveforms/seobnr/orbit.cuh"

namespace gwsl::seobnr {

// An edge of the table, kEdgeWords doubles:
//   0 radius, 1 its logarithm
//   2, 3 the fiducial's prst and pphi; 4, 5 their slopes in r; 6, 7 its dt/dr and dphi/dr
//   8 dt/dr of the equations at the fiducial's state
//   9..12 how the slopes of prst and pphi change with prst and pphi there (row-major)
//   13, 14 the fiducial's slopes less the equations'; 15, 16 the same for the rates
//   17..21 the fiducial's omega, H, omega_circ, chi1, chi2 less the equations'; 22..26 those values
//   27, 28 the fiducial's time and phase
constexpr int kEdgeWords = 32;
// A point of the fiducial's orbit, kListWords doubles, from the outside in:
//   0 ln r, 1 r, 2 the edge at or below it
//   3..11 time, phase, prst, pphi, omega, H, omega_circ, chi1, chi2; 12..20 their slopes in ln r
constexpr int kListWords = 22;
constexpr int kBinValues = 9;    // prst, pphi, time, phase, omega, H, omega_circ, chi1, chi2
constexpr int kEdgesMost = 16;   // edges of a row: the lanes of a row of radial_edges_kernel
constexpr int kSplineMost = 24;  // points of a spline made here
// Evaluations of an edge at most: five, and seven more for a row whose last move was not small. With two more,
// 0.3% of the rows of a run did not settle and took their whole orbit, which set the time of the panels' kernel;
// with seven, 0.001%.
#ifndef GWSL_BINS_PASSES
#define GWSL_BINS_PASSES 12
#endif

struct RadialBins {
    const double* edges;  // [count][kEdgeWords], the radii rising
    const double* list;   // [points][kListWords]
    int count, points;
    double omega_ten;           // the fiducial's orbital frequency at 10 M
    double inside;              // the edges of a row are outside this many of its last stable orbits
    double pace, beyond;        // (of a form of the orbit that is gone: the header of the tables still has them)
    double settled;             // the largest last move of prst, as a part of it, of a row that is binned
    double panel;               // the ratio of the radii of the ends of a panel of a row that goes on from its edges
    const float* spins;         // of a chunk of rows [rows][kSpinKnots][kSpinWords]: their spins in single precision
    OrbitHand* hand;            // of a chunk of rows [rows]: a row between the kernels of its orbit
    KnotTrack track;            // of a chunk of rows: the times and phases of their orbits, side by side
    unsigned long long* whole;  // [kBinAgain + 1]: the rows that had their whole orbit, by the code that led to it
};

// Why a row has no binned orbit (0: it has one). Between the kernels of an orbit a row waits for the edges with
// kBinNotFinite and for the panels with kBinPlunge. kBinPlunge after the panels: they failed from the edges of the
// row; kBinAgain: such a row, waiting for its whole orbit; kBinOrbit: the whole orbit failed.
enum BinFailure {
    kBinNoSetup = 1,
    kBinEdges,
    kBinNotFinite,
    kBinNotSettled,
    kBinStart,
    kBinPlunge,
    kBinKnots,
    kBinOrbit,
    kBinAgain
};

// The second derivatives at n points (at least three) of the cubic spline through them, with not-a-knot ends (the
// rule of the knots' own fits, col_curvatures). In the real type of the values: the envelopes of the modes are
// splines in single precision. kMost: the most points that it is called with.
template <class Real, int kMost = kSplineMost>
SEOB_DEV void spline_moments(int n, const Real* x, const Real* y, Real* M) {
    const int last = n - 1;
    if (n == 3) {
        const Real h0 = x[1] - x[0], h1 = x[2] - x[1];
        M[0] = M[1] = M[2] = 2 * ((y[2] - y[1]) / h1 - (y[1] - y[0]) / h0) / (h0 + h1);
        return;
    }
    Real upper[kMost], cp = 0, dp = 0, slope = (y[1] - y[0]) / (x[1] - x[0]);
    for (int i = 1; i < last; ++i) {
        const Real h0 = x[i] - x[i - 1], h1 = x[i + 1] - x[i], next = (y[i + 1] - y[i]) / h1;
        Real a = h0, b = 2 * (h0 + h1), c = h1;
        if (i == 1) {
            b += h0 * (h0 + h1) / h1;
            c -= h0 * h0 / h1;
            a = 0;
        }
        if (i == last - 1) {
            b += h1 * (h0 + h1) / h0;
            a -= h1 * h1 / h0;
            c = 0;
        }
        const Real inverse = 1 / (b - a * cp);
        cp = c * inverse;
        dp = (6 * (next - slope) - a * dp) * inverse;
        M[i] = dp;
        upper[i] = cp;
        slope = next;
    }
    for (int i = last - 2; i >= 1; --i) M[i] -= upper[i] * M[i + 1];
    M[0] = M[1] + (x[1] - x[0]) / (x[2] - x[1]) * (M[1] - M[2]);
    M[last] = M[last - 1] + (x[last] - x[last - 1]) / (x[last - 1] - x[last - 2]) * (M[last - 1] - M[last - 2]);
}
// That spline at a place of interval i: the weights of the values and of the second derivatives at its two ends
// (the same for every spline through these points), and the value.
template <class Real>
SEOB_DEV void spline_weights(const Real* x, int i, Real at, Real* w) {
    const Real h = x[i + 1] - x[i], per = 1 / h, a = (x[i + 1] - at) * per, b = (at - x[i]) * per, sixth = h * h / 6;
    w[0] = a;
    w[1] = b;
    w[2] = (a * a * a - a) * sixth;
    w[3] = (b * b * b - b) * sixth;
}
template <class Real>
SEOB_DEV Real spline_value(const Real* y, const Real* M, int i, const Real* w) {
    return w[0] * y[i] + w[1] * y[i + 1] + w[2] * M[i] + w[3] * M[i + 1];
}
template <class Real>
SEOB_DEV Real spline_value(const Real* x, const Real* y, const Real* M, int i, Real at) {
    Real w[4];
    spline_weights(x, i, at, w);
    return spline_value(y, M, i, w);
}
// Its slope at point i.
template <class Real>
SEOB_DEV Real spline_slope(int n, const Real* x, const Real* y, const Real* M, int i) {
    if (i < n - 1) {
        const Real h = x[i + 1] - x[i];
        return (y[i + 1] - y[i]) / h - h * (2 * M[i] + M[i + 1]) / 6;
    }
    const Real h = x[i] - x[i - 1];
    return (y[i] - y[i - 1]) / h + h * (2 * M[i] + M[i - 1]) / 6;
}

// The slope s_k of a not-a-knot spline at its points solves a tridiagonal system whose right side has the values
// d of three points: tl s_(k-1) + td s_k + tu s_(k+1) = sl d_(k-1) + sd d_k + su d_(k+1). The first row has s_0, s_1
// and d_0, d_1, d_2 (the weight of d_2 is `extra`); the last has s_(n-2), s_(n-1) and d_(n-3) (`extra`), d_(n-2),
// d_(n-1).
template <class Real>
struct SlopeRowOf {
    Real tl, td, tu, sl, sd, su, extra;
};
template <class Real>
SEOB_DEV void spline_slope_rows(int n, const Real* x, SlopeRowOf<Real>* row) {
    for (int k = 1; k < n - 1; ++k) {
        const Real a = 1 / (x[k] - x[k - 1]), b = 1 / (x[k + 1] - x[k]);
        row[k] = {a, 2 * (a + b), b, -3 * a * a, 3 * (a * a - b * b), 3 * b * b, 0};
    }
    {
        const Real h0 = x[1] - x[0], h1 = x[2] - x[1], inner = (3 * h0 + 2 * h1) * h1 / (h0 * (h0 + h1)),
                   outer = h0 * h0 / (h1 * (h0 + h1));
        row[0] = {0, h1, h0 + h1, 0, -inner, inner - outer, outer};
    }
    {
        const Real a = x[n - 2] - x[n - 3], b = x[n - 1] - x[n - 2], inner = (2 * a + 3 * b) * a / (b * (a + b)),
                   outer = b * b / (a * (a + b));
        row[n - 1] = {a + b, a, 0, outer - inner, inner, 0, -outer};
    }
}
// 2 x 2 matrices, row-major.
template <class Real>
SEOB_DEV void times2(const Real* a, const Real* b, Real* c) {
    const Real c0 = a[0] * b[0] + a[1] * b[2], c1 = a[0] * b[1] + a[1] * b[3];
    const Real c2 = a[2] * b[0] + a[3] * b[2], c3 = a[2] * b[1] + a[3] * b[3];
    c[0] = c0;
    c[1] = c1;
    c[2] = c2;
    c[3] = c3;
}
template <class Real>
SEOB_DEV bool inverse2(const Real* a, Real* b) {
    const Real det = a[0] * a[3] - a[1] * a[2], inverse = 1 / det;
    const Real b0 = a[3] * inverse, b1 = -a[1] * inverse, b2 = -a[2] * inverse, b3 = a[0] * inverse;
    b[0] = b0;
    b[1] = b1;
    b[2] = b2;
    b[3] = b3;
    return isfinite(inverse) && det != 0;
}
// The moves m_k of the two differences at n edges (at least four) that solve, for every edge,
//   P_k m_k - (slope at edge k of the splines through the moves) = -g_k,
// P_k a 2 x 2 matrix. With the slopes eliminated through their tridiagonal system, the moves solve a system of
// 2 x 2 blocks, three a row and one more in the first and the last row: block elimination, about forty
// multiplications an edge, in place of a full system of 2 n unknowns. False for a block without an inverse.
// Single precision is enough for it: a move that is a little off is made up by the next evaluation.
template <class Real>
SEOB_DEV bool solve_moves(int n, const SlopeRowOf<Real>* row, const Real (*P)[4], const Real (*g)[2], Real (*move)[2]) {
    Real inverse[kEdgesMost][4], upper[kEdgesMost][4], right[kEdgesMost][2];
    auto block = [](Real t, const Real* p, Real s, Real* m) {
        m[0] = t * p[0] - s;
        m[1] = t * p[1];
        m[2] = t * p[2];
        m[3] = t * p[3] - s;
    };
    Real A[4], L[4], W[4], T[4];
    block(row[0].td, P[0], row[0].sd, A);
    block(row[0].tu, P[1], row[0].su, upper[0]);
    for (int a = 0; a < 2; ++a) right[0][a] = -(row[0].td * g[0][a] + row[0].tu * g[1][a]);
    if (!inverse2(A, inverse[0])) return false;
    for (int k = 1; k < n - 1; ++k) {
        block(row[k].tl, P[k - 1], row[k].sl, L);
        block(row[k].td, P[k], row[k].sd, A);
        block(row[k].tu, P[k + 1], row[k].su, upper[k]);
        times2(L, inverse[k - 1], W);
        times2(W, upper[k - 1], T);
        for (int i = 0; i < 4; ++i) A[i] -= T[i];
        // (the first row also has the values of edge 2: minus its weight, times the unit matrix)
        if (k == 1)
            for (int i = 0; i < 4; ++i) upper[1][i] += row[0].extra * W[i];
        for (int a = 0; a < 2; ++a)
            right[k][a] = -(row[k].tl * g[k - 1][a] + row[k].td * g[k][a] + row[k].tu * g[k + 1][a])
                          - (W[2 * a] * right[k - 1][0] + W[2 * a + 1] * right[k - 1][1]);
        if (!inverse2(A, inverse[k])) return false;
    }
    {
        // the last row: the values of edge n - 3 first (minus its weight, times the unit matrix), then edge n - 2
        const int k = n - 1;
        block(row[k].tl, P[k - 1], row[k].sl, L);
        block(row[k].td, P[k], row[k].sd, A);
        Real r[2];
        for (int a = 0; a < 2; ++a) r[a] = -(row[k].tl * g[k - 1][a] + row[k].td * g[k][a]);
        for (int i = 0; i < 4; ++i) W[i] = -row[k].extra * inverse[k - 2][i];
        times2(W, upper[k - 2], T);
        for (int i = 0; i < 4; ++i) L[i] -= T[i];
        for (int a = 0; a < 2; ++a) r[a] -= W[2 * a] * right[k - 2][0] + W[2 * a + 1] * right[k - 2][1];
        times2(L, inverse[k - 1], W);
        times2(W, upper[k - 1], T);
        for (int i = 0; i < 4; ++i) A[i] -= T[i];
        for (int a = 0; a < 2; ++a) r[a] -= W[2 * a] * right[k - 1][0] + W[2 * a + 1] * right[k - 1][1];
        if (!inverse2(A, T)) return false;
        for (int a = 0; a < 2; ++a) move[k][a] = T[2 * a] * r[0] + T[2 * a + 1] * r[1];
    }
    for (int k = n - 2; k >= 0; --k) {
        Real r[2];
        for (int a = 0; a < 2; ++a) {
            r[a] = right[k][a] - (upper[k][2 * a] * move[k + 1][0] + upper[k][2 * a + 1] * move[k + 1][1]);
            if (k == 0) r[a] += row[0].extra * move[2][a];
        }
        for (int a = 0; a < 2; ++a) move[k][a] = inverse[k][2 * a] * r[0] + inverse[k][2 * a + 1] * r[1];
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ the equations
// What the equations give at a point: the slopes in r of prst, pphi, t and phi, then omega, H, omega_circ and the
// two spins along the axis of the orbit.
constexpr int kPointWords = 9;
// The constants of a row that its equations read at every point.
struct RowConstants {
    FluxHot hot;
    double hrow[8][kHamDeg];  // the polynomials in r of the Hamiltonian
    SingleRow single;         // for the spins from their table in single precision, where the row has one
};
// spins: the table of the row in single precision, or null.
SEOB_DEV void row_constants(const DynBuffers& b, int row, const float* spins, RowConstants& c) {
    const DynRow& d = b.rows[row];
    single_row(d, spins, c.single);
    const FluxTable& table = b.flux[row];
    for (int i = 0; i < kFluxModes; ++i) c.hot.prefix_abs[i] = table.prefix_abs[i];
    c.hot.nu = table.nu;
    c.hot.equal_mass = table.equal_mass;
    double T[kHamPolys][kHamDeg];
    for (int k = 0; k < kHamPolys; ++k)
        for (int j = 0; j < kHamDeg; ++j) T[k][j] = 0.0;
    ham_row_polys(d.R, T);
    for (int k = 0; k < 8; ++k)
        for (int j = 0; j < kHamDeg; ++j) c.hrow[k][j] = T[kHamPolyR + k][j];
}
// The amplitudes of the flux that the equations read at every point (kFluxUsed of a row's), of the rows of a warp
// side by side: amplitude slot s of lane l at [32 s + l]. For a kernel with a thread a row: in the shared memory of
// a block a load is then one line for the 32 lanes and never leaves the SM, where each row's own table in device
// memory is 32 lines a load.
constexpr size_t kLaneAmplitudes = (size_t)kFluxUsed * 32;
struct LaneAmplitudes {
    const FluxReal* lane;  // of this thread
    SEOB_DEV FluxReal operator[](int index) const { return lane[flux_slot(index) * 32]; }
};
// What the equations of a row read, where a kernel keeps it. Amplitudes: of the flux, as the kernel reads them.
template <class Amplitudes>
struct RowEquationsOf {
    const RowConstants* constants;
    Amplitudes exact;
    bool unequal;  // the masses differ: the flux is made from the amplitudes (else from the table)
};
SEOB_DEV bool unequal_masses(const DynRow& d) {
    const double dm = d.pn.m1 - d.pn.m2;
    return dm * dm != 0.0;
}
// For a thread with a row of its own. lane: where it keeps the amplitudes of the flux of the row (one lane of
// kLaneAmplitudes words).
SEOB_DEV RowEquationsOf<LaneAmplitudes> lane_equations(const DynBuffers& b, int row, const RowConstants& constants,
                                                       FluxReal* lane) {
    const bool unequal = unequal_masses(b.rows[row]);
    if (unequal) {
        const FluxReal* amplitudes = b.amplitudes_flux + (size_t)row * kPaAmplitudes;
        for (int slot = 0; slot < kFluxUsed; ++slot) lane[slot * 32] = amplitudes[kFluxIndex[slot]];
    }
    return {&constants, LaneAmplitudes{lane}, unequal};
}
// The spins of a row at an orbital frequency, from the table that the row has.
SEOB_DEV void equation_spins(const DynBuffers& b, int row, const SingleRow& single, double omega, StepSpins& sp) {
    if (single.spins) row_spins(b.spins.grid[row], single, omega, sp);
    else row_spins(b, row, omega, sp);
}
// The model's equations at a point of a row (point_slopes of the orbit kernel). rs, lg: 1 / sqrt(r) and ln r.
// omega: where the table of the spins is read. again: the spins are read once more at the frequency that the
// Hamiltonian then gives, as a step in time needs. sp: the spins that were used.
template <class Amplitudes>
SEOB_DEV void equations_at(const DynBuffers& b, int row, const RowEquationsOf<Amplitudes>& q, const RadialPotentials& g,
                           double r, double rs, double lg, double prst, double pphi, double omega, bool again,
                           double* out, StepSpins& sp) {
    const double* R = b.rows[row].R;
    const SingleRow& single = q.constants->single;
    equation_spins(b, row, single, omega, sp);
    if (again)
        equation_spins(b, row, single,
                       ham_native_node(r, rs, lg, prst, pphi, R, sp.S, g.Apm, g.dApm, g.Dbpm, g.dDbpm).omega, sp);
    const HamFull h = ham_native_node(r, rs, lg, prst, pphi, R, sp.S, g.Apm, g.dApm, g.Dbpm, g.dDbpm);
    const double flux = orbit_flux(q.exact, q.unequal, q.constants->hot, b.flux[row], h.omega, h.omega_circ, h.H, pphi,
                                   R[0], sp.chiS, sp.chiA);
    const PointSlopes e = point_slopes(h, flux, prst, pphi, 1.0);
    out[0] = -e.f[2];
    out[1] = -e.f[3];
    out[2] = -e.f[0];
    out[3] = -e.f[1];
    out[4] = e.omega;
    out[5] = e.H;
    out[6] = e.omega_circ;
    out[7] = sp.st.chi1_LN;
    out[8] = sp.st.chi2_LN;
}

// The same from the Hamiltonian of the point as ham_point has it (ham_native.cuh): for an edge, whose radius does
// not change and whose spins change only while its frequency still moves. sp: the spins that the point was made with.
template <class Amplitudes>
SEOB_DEV void equations_at_point(const DynBuffers& b, int row, const RowEquationsOf<Amplitudes>& q,
                                 const HamPointOf<MarchReal>& point, const StepSpins& sp, double prst, double pphi,
                                 double* out) {
    const HamAtOf<MarchReal> h = ham_at(point, prst, pphi);
    const double flux = orbit_flux(q.exact, q.unequal, q.constants->hot, b.flux[row], h.omega, h.omega_circ, h.H, pphi,
                                   b.rows[row].R[0], sp.chiS, sp.chiA);
    const PointSlopes e = point_slopes(h, flux, prst, pphi, 1.0);
    out[0] = -e.f[2];
    out[1] = -e.f[3];
    out[2] = -e.f[0];
    out[3] = -e.f[1];
    out[4] = e.omega;
    out[5] = e.H;
    out[6] = e.omega_circ;
    out[7] = sp.st.chi1_LN;
    out[8] = sp.st.chi2_LN;
}
// An edge reads its spins again where its frequency has moved by more than this part since it read them. The spins
// turn by some tens of radians for a frequency e times higher, so they are then right to about 1e-3 rad: 1e-6 of the
// Hamiltonian's small terms that hold them.
constexpr double kEdgeSpinsMoved = 3e-5;

// ------------------------------------------------------------------------------------------------ the start
// Where the orbit of a row starts and which edges it has: the last stable orbit, the logarithm of the first radius,
// the first edge and their count. Returns why the row has no binned orbit, or 0.
SEOB_DEV int row_start(const DynBuffers& b, int row, const RowConstants& constants, const RadialBins& bins,
                       double* stable_out, double* log_start_out, int* first_edge, int* edges) {
    const DynRow& d = b.rows[row];
    if (d.status) return kBinNoSetup;
    StepSpins sp;
    equation_spins(b, row, constants.single, bins.omega_ten, sp);
    const double stable = kerr_isco_radius(sp.st.chi1_LN, sp.st.chi2_LN, d.pn.m1, d.pn.m2);
    // pySEOBNR eob/dynamics/initial_conditions_aligned_precessing.py: IC_cons_augm (the same condition)
    // The first radius, as the orbit kernel has it: where the circular orbit turns at the frequency of the start of
    // the waveform. By the secant rule in the logarithms, from the radius of a Keplerian orbit.
    double log_start = 0.0;
    {
        equation_spins(b, row, constants.single, d.omega_start, sp);
        // The angular momentum of the circular orbit of a radius (circular_pphi), by a set number of secant steps
        // from the value of the radius before: every row of a warp then does the same work.
        double guess = 0.0;
        auto miss = [&](double log_r) {  // ln of the circular frequency there over the starting one
            const double r = exp(log_r), rs = ham_rsqrt(r);
            const RadialPotentials g = radial_potentials(constants.hrow, d.R[29], r, rs, log_r);
            auto slope = [&](double pphi) {
                return ham_native_node(r, rs, log_r, 0.0, pphi, d.R, sp.S, g.Apm, g.dApm, g.Dbpm, g.dDbpm).dHdr;
            };
            double pphi = guess > 0.0 ? guess : r / sqrt(r - 3.0), other = pphi * (1.0 + 1e-6);
            double slope_other = slope(other);
            for (int it = 0; it < 3; ++it) {
                const double value = slope(pphi), step = -value * (pphi - other) / (value - slope_other);
                other = pphi;
                slope_other = value;
                if (isfinite(step)) pphi += step;
            }
            guess = pphi;
            return log(ham_native_node(r, rs, log_r, 0.0, pphi, d.R, sp.S, g.Apm, g.dApm, g.Dbpm, g.dDbpm).omega
                       / d.omega_start);
        };
        double before = -log(d.omega_start) / 1.5, miss_before = miss(before);
        log_start = before + miss_before / 1.5;
        for (int it = 0; it < 3; ++it) {
            const double value = miss(log_start), step = -value * (log_start - before) / (value - miss_before);
            before = log_start;
            miss_before = value;
            if (isfinite(step) && value != 0.0) log_start += step;
        }
    }
    // The edges of the row: from the first outside its last stable orbit to the first past its start. At most
    // kEdgesMost: the innermost are left to the steps in time.
    const double* E = bins.edges;
    int k0 = 0, k1 = bins.count - 1;
    while (k0 < bins.count && E[k0 * kEdgeWords] < bins.inside * stable) ++k0;
    for (int k = bins.count - 1; k >= 0 && E[k * kEdgeWords + 1] > log_start; --k) k1 = k;
    if (k1 - k0 + 1 > kEdgesMost) k0 = k1 - kEdgesMost + 1;
    const int count = k1 - k0 + 1;
    if (!isfinite(log_start) || count < 4 || !(E[k1 * kEdgeWords + 1] > log_start)) return kBinEdges;
    *stable_out = stable;
    *log_start_out = log_start;
    *first_edge = k0;
    *edges = count;
    return 0;
}

// The row's values at a place of the fiducial's orbit are the fiducial's plus the splines of the differences. The
// order of the fiducial's words: time, phase, prst, pphi, omega, H, omega_circ, chi1, chi2.
SEOB_CONST int kSplineOf[kBinValues] = {2, 3, 0, 1, 4, 5, 6, 7, 8};
// The fiducial at the start of a row, between two points of its list (p, then q): the cubic through its values and
// slopes there. s: the part of the way from p to q.
SEOB_DEV void fiducial_between(const double* p, const double* q, double s, double* value) {
    const double h = q[0] - p[0], s2 = s * s, s3 = s2 * s;
    const double w0 = 2 * s3 - 3 * s2 + 1, w1 = s3 - 2 * s2 + s, w2 = -2 * s3 + 3 * s2, w3 = s3 - s2;
    for (int c = 0; c < kBinValues; ++c)
        value[c] = w0 * p[3 + c] + w1 * h * p[12 + c] + w2 * q[3 + c] + w3 * h * q[12 + c];
}
// A point of the orbit from the nine values at a radius: t, r, phi, prst, pphi, H, omega, omega_circ, chi1, chi2.
SEOB_DEV void orbit_point(const double* value, double r, const double* origin, double* p) {
    p[0] = value[0] - origin[0];
    p[1] = r;
    p[2] = value[1] - origin[1];
    p[3] = value[2];
    p[4] = value[3];
    p[5] = value[5];
    p[6] = value[4];
    p[7] = value[6];
    p[8] = value[7];
    p[9] = value[8];
}

// ------------------------------------------------------------------------------------------- the three kernels
// A thread a row: where its orbit starts and which edges it has, to its hand. The tables do not hold a row with a
// failure already; a row that goes on waits for the edges (kBinNotFinite). whole: no row has edges (to compare).
__global__ void __launch_bounds__(32, kOrbitBlocks)
    radial_start_kernel(int n, DynBuffers b, RadialBins bins, int* failure, bool whole) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    b.ode_count[row] = 0;
    b.ode_info[(size_t)row * 8 + 1] = -1.0;
    if (failure[row]) return;
    RowConstants constants;
    row_constants(b, row, bins.spins ? bins.spins + (size_t)row * kSpinKnots * kSpinWords : nullptr, constants);
    OrbitHand& hand = bins.hand[row];
    const int code = row_start(b, row, constants, bins, &hand.stable, &hand.log_start, &hand.first_edge, &hand.edges);
    failure[row] = code ? code : whole ? kBinEdges : kBinNotFinite;
}

constexpr int kEdgeRows = 32 / kEdgesMost;  // the rows of a warp of radial_edges_kernel
static_assert(kEdgeRows * kEdgesMost == 32 && kBinValues <= kEdgesMost, "a row has a power of two of lanes");
// What the lanes of a row have together, in the shared memory of the block.
struct EdgeShared {
    RowConstants constants;
    double value[kBinValues][kEdgesMost];  // the differences at the edges (for time and phase: first the rates)
    // The second derivatives of their splines, in single precision: they are the small cubic part between two edges
    // (1e-2 of a difference at most), wanted to 1e-5 of itself.
    float moment[kBinValues][kEdgesMost];
    // Of a pass, in single precision (a move that is a little off is made up by the next evaluation): ln r of the
    // edges from the first, the differences of the two momenta and the second derivatives of their splines, the
    // system of the moves, the moves and the largest of them.
    float x[kEdgesMost], delta[2][kEdgesMost], bend[2][kEdgesMost];
    float prst[kEdgesMost];  // the fiducial's prst at the edges, for the size of a move
    SlopeRowOf<float> slopes[kEdgesMost];
    float P[kEdgesMost][4], g[kEdgesMost][2], move[kEdgesMost][2], last_move;
    int solved;
};

// The edges of a row on lanes (kEdgesMost lanes a row, kEdgeRows rows a warp): the differences of its momenta at
// its edges, then the knots of its orbit down to the innermost edge, a lane a point. A row that goes on waits for
// the panels (kBinPlunge).
__global__ void __launch_bounds__(32, kOrbitBlocks)
    radial_edges_kernel(int n, DynBuffers b, RadialBins bins, int* failure) {
    const int slot = threadIdx.x / kEdgesMost, lane = threadIdx.x % kEdgesMost, row = blockIdx.x * kEdgeRows + slot;
    if (row >= n || failure[row] != kBinNotFinite) return;  // (the lanes of a row alike, here and below)
    const RowLanes q{lane, slot * kEdgesMost, ((1u << kEdgesMost) - 1u) << (slot * kEdgesMost)};
    __shared__ EdgeShared shared[kEdgeRows];
    EdgeShared& sh = shared[slot];
    const DynRow& d = b.rows[row];
    OrbitHand& hand = bins.hand[row];
    const double log_start = hand.log_start;
    const int k0 = hand.first_edge, count = hand.edges;
    const double* edge = bins.edges + (size_t)k0 * kEdgeWords;
    if (lane == 0) {
        row_constants(b, row, bins.spins ? bins.spins + (size_t)row * kSpinKnots * kSpinWords : nullptr, sh.constants);
        for (int k = 0; k < count; ++k) {
            sh.x[k] = (float)(edge[k * kEdgeWords + 1] - edge[1]);
            sh.prst[k] = (float)edge[k * kEdgeWords + 2];
        }
        spline_slope_rows(count, sh.x, sh.slopes);
    }
    __syncwarp(q.mask);
    // every lane of the row reads the same amplitudes of the flux, where the row has them
    const RowEquationsOf<const FluxReal*> model{&sh.constants, b.amplitudes_flux + (size_t)row * kPaAmplitudes,
                                                unequal_masses(d)};
    // The edge of the lane. A lane past the last edge of the row has the last one again and is not counted.
    const int mine = min(lane, count - 1);
    const bool counted = lane < count;
    const double* e = edge + (size_t)mine * kEdgeWords;
    const double R = e[0], log_r = e[1], root = ham_rsqrt(R);
    const RadialPotentials potentials = radial_potentials(sh.constants.hrow, d.R[29], R, root, log_r);

    // The differences of the momenta at the edges. The equations there, with the fiducial's own defect, must give
    // the fiducial's slope plus the slope of the differences. Each move uses the fiducial's change of the slopes
    // with the momenta, times the row's dt/dr over the fiducial's: the slopes go as dt/dr.
    // The radius of an edge is the same in every pass, and so is the Hamiltonian's part of the radius and the spins
    // (ham_point) once the frequency, at which the spins are read, has stopped moving.
    StepSpins sp;
    HamPointOf<MarchReal> point;
    double delta[2] = {0.0, 0.0}, at[kPointWords], omega = e[22], read_at = -1.0;
    float last_move = 1e30f;
    int code = 0;
    for (int pass = 0; pass < GWSL_BINS_PASSES; ++pass) {
        if (!(fabs(omega - read_at) <= kEdgeSpinsMoved * read_at)) {
            equation_spins(b, row, sh.constants.single, omega, sp);
            point = ham_point<MarchReal>(R, root, log_r, d.R, sp.S, potentials.Apm, potentials.dApm, potentials.Dbpm,
                                         potentials.dDbpm);
            read_at = omega;
        }
        equations_at_point(b, row, model, point, sp, e[2] + delta[0], e[3] + delta[1], at);
        if (isfinite(at[4])) omega = at[4];
        if ((pass == 4 && last_move <= (float)bins.settled) || pass == GWSL_BINS_PASSES - 1) break;
        // the slopes of the splines through the differences as they are (a lane a spline), then the moves
        sh.delta[0][lane] = (float)delta[0];
        sh.delta[1][lane] = (float)delta[1];
        __syncwarp(q.mask);
        if (lane < 2) spline_moments(count, sh.x, sh.delta[lane], sh.bend[lane]);
        __syncwarp(q.mask);
        double g[2];
#pragma unroll
        for (int a = 0; a < 2; ++a)  // (times r: the splines are in ln r)
            g[a] =
                (at[a] + e[13 + a] - e[4 + a]) * R - (double)spline_slope(count, sh.x, sh.delta[a], sh.bend[a], mine);
        const double scale = R * at[2] / e[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) sh.P[lane][i] = (float)(scale * e[9 + i]);
        sh.g[lane][0] = (float)g[0];
        sh.g[lane][1] = (float)g[1];
        const bool lost = __any_sync(q.mask, counted && !isfinite(g[0] + g[1]));
        __syncwarp(q.mask);
        if (lane == 0) {
            sh.solved = !lost && solve_moves<float>(count, sh.slopes, sh.P, sh.g, sh.move);
            float largest = 0.f;
            for (int k = 0; k < count; ++k)
                largest = fmaxf(largest, fabsf(sh.move[k][0] / sh.prst[k]));
            sh.last_move = largest;
        }
        __syncwarp(q.mask);
        if (!sh.solved) {
            code = kBinNotFinite;
            break;
        }
        delta[0] += sh.move[mine][0];
        delta[1] += sh.move[mine][1];
        last_move = sh.last_move;
    }
    if (!code && !(last_move <= (float)bins.settled)) code = kBinNotSettled;
    if (code) {
        if (lane == 0) failure[row] = code;
        return;
    }

    // The differences of the nine values at the edges, and their splines in ln r (a lane a spline). Time and phase:
    // the integral from the innermost edge of the spline through the differences of the rates (times r, as ln r is
    // the place).
    sh.value[0][lane] = delta[0];
    sh.value[1][lane] = delta[1];
#pragma unroll
    for (int c = 0; c < 2; ++c) sh.value[2 + c][lane] = (at[2 + c] + e[15 + c] - e[6 + c]) * R;
#pragma unroll
    for (int c = 0; c < 5; ++c) sh.value[4 + c][lane] = at[4 + c] + e[17 + c] - e[22 + c];
    double x[kEdgesMost];  // ln r of the edges of the row
    for (int k = 0; k < count; ++k) x[k] = edge[k * kEdgeWords + 1];
    __syncwarp(q.mask);
    // (the second derivatives of a spline in single precision, from its values rounded to it; sh.x: ln r of the
    // edges from the first, in single precision)
    if (lane == 2 || lane == 3) {
        double rate[kEdgesMost];
        float rounded[kEdgesMost], M[kEdgesMost];
        for (int k = 0; k < count; ++k) {
            rate[k] = sh.value[lane][k];
            rounded[k] = (float)rate[k];
        }
        spline_moments(count, sh.x, rounded, M);
        double sum = 0.0;
        sh.value[lane][0] = 0.0;
        for (int k = 0; k + 1 < count; ++k) {
            const double h = x[k + 1] - x[k];
            sum += 0.5 * h * (rate[k] + rate[k + 1]) - h * h * h * (double)(M[k] + M[k + 1]) / 24.0;
            sh.value[lane][k + 1] = sum;
        }
    }
    __syncwarp(q.mask);
    bool lost = false;
    if (lane < kBinValues) {
        lost = !isfinite(sh.value[lane][0] + sh.value[lane][count - 1]);
        if (!lost) {
            float rounded[kEdgesMost];
            for (int k = 0; k < count; ++k) rounded[k] = (float)sh.value[lane][k];
            spline_moments(count, sh.x, rounded, sh.moment[lane]);
        }
    }
    lost = __any_sync(q.mask, lost);
    __syncwarp(q.mask);
    if (lost) {
        if (lane == 0) failure[row] = kBinNotFinite;
        return;
    }
    // (spline_weights and spline_value, with the cubic part in single precision)
    auto add_differences = [&](int interval, double at_log_r, double* value) {
        const double h = x[interval + 1] - x[interval], per = 1.0 / h;
        const double a = (x[interval + 1] - at_log_r) * per, c = (at_log_r - x[interval]) * per;
        const float a1 = (float)a, c1 = (float)c, sixth = (float)(h * h) / 6.f;
        const float left = (a1 * a1 * a1 - a1) * sixth, right = (c1 * c1 * c1 - c1) * sixth;
#pragma unroll
        for (int v = 0; v < kBinValues; ++v) {
            const int s = kSplineOf[v];
            value[v] += a * sh.value[s][interval] + c * sh.value[s][interval + 1]
                        + (double)(left * sh.moment[s][interval] + right * sh.moment[s][interval + 1]);
        }
    };

    // The start of the row, between two points of the fiducial's list (which goes inwards), and the points of the
    // list from there to the innermost edge.
    const double* L = bins.list;
    const double log_inner = x[0];
    auto last_outside = [&](double bound) {  // the last point of the list outside a radius (0: none is)
        int lo = 0, hi = bins.points - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (L[(size_t)mid * kListWords] > bound) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    };
    int at_list = last_outside(log_start);
    code = at_list + 1 >= bins.points || !(L[(size_t)at_list * kListWords] >= log_start)
           || !(log_start > log_inner + 1e-3);
    double origin[2] = {0.0, 0.0}, start[10] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (!code) {
        const double* p = L + (size_t)at_list * kListWords;
        const double* next = p + kListWords;
        const double s = (log_start - p[0]) / (next[0] - p[0]);
        double value[kBinValues];
        fiducial_between(p, next, s, value);
        add_differences(min(max((int)next[2] - k0, 0), count - 2), log_start, value);
        origin[0] = value[0];
        origin[1] = value[1];
        orbit_point(value, exp(log_start), origin, start);
        // (a point of the list right at the start would make a knot of almost no length)
        if (s > 0.7) ++at_list;
    }
    // the points: the start, those of the list down to the innermost edge, and that edge, where the panels go on
    const int from_list = at_list + 1, last_inside = last_outside(log_inner + 5e-4);
    const int listed = L[(size_t)last_inside * kListWords] > log_inner + 5e-4 ? max(last_inside - from_list + 1, 0) : 0;
    const int points = 2 + listed;
    if (code || listed < 1 || points > kOdeCap) {
        if (lane == 0) failure[row] = kBinStart;
        return;
    }
    // (the lane of the innermost edge has the row there, with what the equations gave at that state)
    double inner[10] = {e[27] - origin[0],
                        R,
                        e[28] + sh.value[3][0] - origin[1],
                        e[2] + delta[0],
                        e[3] + delta[1],
                        at[5],
                        at[4],
                        at[6],
                        at[7],
                        at[8]};
#pragma unroll
    for (int k = 0; k < 10; ++k) inner[k] = of_lane(q, inner[k], 0);
    // A lane a point, sixteen at a time: each writes its own point, 80 bytes side by side. The point before it
    // (which the lane before has, or, for the first lane, the last lane of the round before) says whether time
    // goes on and where the landmarks are passed.
    OrbitPoint* orbit = orbit_points(b, row);
    double carried[10];
    int knot_ten = -1, knot_reference = -1;
    bool broken = false;
#pragma unroll
    for (int k = 0; k < 10; ++k) carried[k] = 0.0;
    for (int round = 0; round < points; round += kEdgesMost) {
        const int j = min(round + lane, points - 1);  // (a lane past the last point has the last one again)
        const bool live = round + lane < points;
        double p[10];
        if (j == 0 || j == points - 1) {
#pragma unroll
            for (int k = 0; k < 10; ++k) p[k] = j ? inner[k] : start[k];
        } else {
            const double* from = L + (size_t)(from_list + j - 1) * kListWords;
            double value[kBinValues];
#pragma unroll
            for (int c = 0; c < kBinValues; ++c) value[c] = from[3 + c];
            add_differences(min(max((int)from[2] - k0, 0), count - 2), from[0], value);
            orbit_point(value, from[1], origin, p);
        }
        double before[10];
#pragma unroll
        for (int k = 0; k < 10; ++k) {
            const double shifted = of_lane(q, p[k], lane ? lane - 1 : 0);
            before[k] = lane ? shifted : carried[k];
        }
        bool bad = false;
#pragma unroll
        for (int k = 0; k < 10; ++k) bad = bad || !isfinite(p[k]);
        const bool knot = live && j > 0;
        bad = live && (bad || (knot && !(p[0] > before[0])));
        if (live && !bad) {
            OrbitPoint& mine = orbit[j];
            mine.t = p[0];
            mine.y[kAtR] = p[1];
            mine.y[kAtPhi] = p[2];
            mine.y[kAtPrst] = p[3];
            mine.y[kAtPphi] = p[4];
            mine.y[kAtOmega] = p[6];
            mine.y[kAtH] = p[5];
            mine.y[kAtCirc] = p[7];
            mine.y[kAtChi1] = p[8];
            mine.y[kAtChi2] = p[9];
        }
        broken = __any_sync(q.mask, bad) || broken;
        // the landmarks: the knot of the lane where the radius or the frequency passes them
        const unsigned row_lanes = (1u << kEdgesMost) - 1u;
        const unsigned ten = (__ballot_sync(q.mask, knot && p[1] <= 10.0 && before[1] > 10.0) >> q.base) & row_lanes;
        const unsigned reference =
            (__ballot_sync(q.mask, knot && p[6] >= d.pn.omega_ref && before[6] < d.pn.omega_ref) >> q.base) & row_lanes;
        if (ten) knot_ten = round + __ffs((int)ten) - 2;
        if (reference) knot_reference = round + __ffs((int)reference) - 2;
#pragma unroll
        for (int k = 0; k < 10; ++k) carried[k] = of_lane(q, p[k], kEdgesMost - 1);
    }
    if (broken) {
        if (lane == 0) failure[row] = kBinStart;
        return;
    }
    // What the panels go on from: the innermost edge (this lane's) and the row at its four innermost edges, for the
    // guess of the first panel.
    if (lane == 0) {
        hand.state[0] = inner[0];
        hand.state[1] = inner[2];
        hand.state[2] = inner[3];
        hand.state[3] = inner[4];
        hand.r = inner[1];
        hand.omega = inner[6];
        for (int k = 0; k < 4; ++k) {
            const double* from = edge + (size_t)k * kEdgeWords;
            hand.guess[k][0] = from[1];
            hand.guess[k][1] = from[2] + sh.value[0][k];
            hand.guess[k][2] = from[3] + sh.value[1][k];
            hand.guess[k][3] = from[22] + sh.value[4][k];
        }
        hand.shrink = bins.panel;
        hand.knots = points - 1;
        hand.knot_ten = knot_ten;
        hand.knot_reference = knot_reference;
        failure[row] = kBinPlunge;
    }
}

// Whether a row has its whole orbit in radial_march_kernel: its edges did not hold (too short an orbit or a start
// outside the table, differences that were not finite or did not settle, no points before the innermost edge), or
// the panels failed from them.
SEOB_DEV bool takes_whole_orbit(int code) {
    return code == kBinEdges || code == kBinNotFinite || code == kBinNotSettled || code == kBinStart
           || code == kBinAgain;
}
// A thread a row, before the panels: 0 for a row that takes its whole orbit, for a kernel that skips the others.
// again: after the panels, for the rows whose panels failed from their edges (they take the whole orbit next).
__global__ void whole_rows_kernel(int n, int* failure, int* others, bool again) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    if (again) {
        others[row] = failure[row] != kBinPlunge;
        if (!others[row]) failure[row] = kBinAgain;
    } else {
        others[row] = !takes_whole_orbit(failure[row]);
    }
}

// A thread a value of a row (kOrbitValues of them), after the panels: the splines of its points that the stages after
// the orbit read (knot_moments), as the orbit kernel makes them for its own rows, with the sweeps in the real type of
// the panels of the bins. A row is two passes of its points, which are a few kilobytes: the kernel is launched with
// few enough blocks at a time (the shared memory that a block asks for and does not use) that the points of the
// rows at hand stay in the cache between the two.
constexpr int kFitsBlocks = 3;  // blocks of 128 threads an SM at a time
constexpr size_t kFitsMemory = 28 << 10;
static_assert((kFitsBlocks + 1) * (kFitsMemory + 1024) > 102400 && kFitsBlocks * (kFitsMemory + 1024) <= 102400,
              "the shared memory of a block of knot_fits_kernel sets the blocks of an SM");
// skip [n]: a row with a value other than zero there has no orbit.
// track: where the times and the phases of the points of a row go, side by side (KnotTrack).
__global__ void knot_fits_kernel(int n, DynBuffers b, KnotTrack track, const int* skip) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x, row = item / kOrbitValues, value = item % kOrbitValues;
    if (row >= n || skip[row]) return;
    const int count = b.ode_count[row];
    if (count <= 0) return;
    const OrbitPoint* points = orbit_points(b, row);
    knot_moments<MarchReal>(orbit_points(b, row), count, value);
    if (value != kAtPhi) return;
    // (eight points are read, then written: the waits for their loads are at the same time)
    const KnotTrack mine = row_track(track, row);
    for (int i0 = 0; i0 <= count; i0 += kFitChunk) {
        double time[kFitChunk + 1], phase[kFitChunk + 1];
        float bend[kFitChunk];
#pragma unroll
        for (int j = 0; j <= kFitChunk; ++j) {
            const OrbitPoint& point = points[min(i0 + j, count)];
            time[j] = point.t;
            phase[j] = point.y[kAtPhi];
            if (j < kFitChunk) bend[j] = point.M[kAtPhi];
        }
#pragma unroll
        for (int j = 0; j < kFitChunk; ++j) {
            const int i = i0 + j;
            if (i > count) continue;
            mine.t[i] = time[j];
            mine.phi[i] = phase[j];
            mine.bend[i] = bend[j];
            mine.h[i] = (float)(time[j + 1] - time[j]);
            mine.dphi[i] = (float)(phase[j + 1] - phase[j]);
        }
    }
}

// The orbit of each row from where its edges leave it (orbit_rows), or the whole of it for a row whose edges do
// not hold: the model's own orbit, which costs that row more and no other row anything.
__global__ void __launch_bounds__(32, kOrbitBlocks)
    radial_march_kernel(int n, DynBuffers b, RadialBins bins, int* failure) {
    extern __shared__ __align__(16) double orbit_memory[];
    const RowLanes q = row_lanes();
    const int row = blockIdx.x * kOrbitRows + q.base / kPanelPoints;
    if (row >= n) return;
    const int code = failure[row];  // (every lane of the row reads it before lane 0 writes it)
    const int mode = code == kBinPlunge ? kOrbitOn : takes_whole_orbit(code) ? kOrbitWhole : kOrbitNone;
    orbit_rows<true>(n, b, orbit_memory, mode, bins.hand + row,
                     bins.spins ? bins.spins + (size_t)row * kSpinKnots * kSpinWords : nullptr);
    if (mode == kOrbitNone || q.lane) return;
    failure[row] = b.ode_info[(size_t)row * 8 + 1] > 0.0 ? 0 : mode == kOrbitOn ? kBinPlunge : kBinOrbit;
    if (mode == kOrbitWhole) atomicAdd(&bins.whole[code], 1ull);
}

}  // namespace gwsl::seobnr
