// The SEOBNRv5PHM Hamiltonian and its gradient in a form for one warp.
//
// gen/ham_split.inc is the value code of pySEOBNR on a jet type: every lane that wants a
// derivative runs the whole expression. Here the structure of the Hamiltonian does the work:
//   - It is made of 23 polynomials, of degree 5 at most, in u = 1 / r or in r. Their coefficients
//     depend on the row (R) or on the spins of the step (S). One lane evaluates one polynomial
//     and its derivative, all lanes with the same instructions (ham_poly_eval).
//   - The rest is a short combination with ln r and sqrt r (ham_native_combine). The derivatives
//     in prst and L are closed forms, because H is a polynomial in prst^2 and in L under two
//     square roots. Only the derivative in r goes through the combination.
//   - Every division by a quantity of the row is in the coefficients. The combination has six
//     reciprocals and four reciprocal square roots.
// With the potentials  A, Bnp, Bnpa, Bp, xi  and  Q = q4 prst^4 + q6 prst^6 + q8 prst^8:
//   Heven^2 = A (1 + L^2 u^2 (Bnpa S29 + Bp) + prst^2 (Bnp + 1) / xi^2 + Q),
//   Hodd    = L (h1 + L^2 h3 + L^4 h5) / (S17 (r + 2) + r^3),
//   H       = sqrt(1 + 2 nu (Heven + Hodd - 1)) / nu.
#pragma once
#include "waveforms/seobnr/eob_hamiltonian.cuh"
namespace gwsl::seobnr {

constexpr int kHamDeg = 6;  // coefficients of a polynomial
enum HamPoly {
    // in u = 1 / r
    hpBnpS,
    hpBp,
    hpAn,
    hpAd,
    hpH1,
    hpH3,
    hpH5,
    hpQ4,
    hpQ6,
    hpQ8,
    hpQ4s,
    hpQ6s,
    hpQ8s,
    hpQ4l,
    // in r
    hpN0,
    hpN1,
    hpD0,
    hpD1,
    hpBN0,
    hpBN1,
    hpBD0,
    hpBD1,
    hpDen,
    kHamPolys
};
constexpr int kHamPolyR = hpN0;  // the first polynomial in r
// pySEOBNR eob/hamiltonian/Ham_AvgS2precess_simple_cython_PA_AD.pyx: _call (as the literals below)
constexpr double kHamLog2 = 5787938193408.0;  // the coefficient of (ln r)^2 in D_bpm

// pySEOBNR eob/hamiltonian/Ham_AvgS2precess_simple_cython_PA_AD.pyx: _call: the literals of A_pm, D_bpm and Q.
// The polynomials that depend on the row only. T [kHamPolys][kHamDeg], zero before the call.
SEOB_HD void ham_row_polys(const double* R, double (*T)[kHamDeg]) {
    T[hpQ4][2] = R[40];
    T[hpQ4][3] = R[39];
    T[hpQ4][4] = R[36] + 452.542166996693 * R[37] - 1796.13660498019 * R[38];
    T[hpQ6][2] = R[42];
    T[hpQ6][3] = R[41];
    T[hpQ8][1] = R[44];
    T[hpQ8][2] = R[43];
    T[hpQ4s][5] = R[45];
    T[hpQ6s][4] = R[47];
    T[hpQ8s][3] = R[46];                                      // times sqrt r
    T[hpQ4l][4] = -51.6952380952381 * R[37] + 118.4 * R[38];  // times ln r
    // A_pm = 7680 r^4 (N0 + ln r N1) / (D0 + ln r D1 + (ln r)^2 R29)
    T[hpN0][0] = R[33];
    T[hpN0][1] = R[34];
    T[hpN1][0] = R[35] * R[32];
    T[hpN1][1] = 336.0 * R[35];
    T[hpD0][0] = R[26] + R[27] * (R[18] + 59.0 * R[19]) - 1188987459.03162 * R[28] + R[30] * (16.0 * R[20]);
    T[hpD0][1] =
        R[27] * (3.0 * R[19] + 122635399361.987) - 163683964.822551 * R[28]
        + R[30] * (8.0 * R[20] + 128.0 * -33722.4297811176 + 113485.217444961 * 16.0 + 148.04406601634 * 36400.0);
    T[hpD0][2] = R[27] * 2064783811.32587 - 17833256.898555 * R[28]
                 + R[30] * (4.0 * R[20] + 128.0 * 13218.7851094412 + 113485.217444961 * 8.0 + 148.04406601634 * 7704.0);
    T[hpD0][3] = R[27] * -6178501407.53758
                 + R[30] * (2.0 * R[20] + 128.0 * 8529.39255472061 + 113485.217444961 * 4.0 + 148.04406601634 * 3852.0);
    T[hpD0][4] = R[27] * -3089250703.76879
                 + R[30] * (R[20] + 128.0 * 4264.6962773603 + 113485.217444961 * 2.0 + 148.04406601634 * 1926.0);
    T[hpD0][5] = R[27] * 1426660551.8844
                 + R[30] * (128.0 * -6852.34813868015 - 113485.217444961 + 148.04406601634 * 349.0) + 13212057600.0;
    T[hpD1][0] = R[31] * R[21];
    T[hpD1][1] = R[31] * R[22];
    T[hpD1][2] = R[31] * R[25];
    T[hpD1][3] = R[31] * R[24];
    T[hpD1][4] = R[31] * R[23];
    T[hpD1][5] = R[31] * 161280.0;
    // D_bpm = r (BN0 + ln r BN1 + (ln r)^2 c) / (BD0 + ln r BD1 + (ln r)^2 c r)
    T[hpBN0][0] = R[15];
    T[hpBN0][1] = R[17];
    T[hpBN0][2] = R[16];
    T[hpBN1][0] = -R[13];
    T[hpBN1][1] = -R[14];
    T[hpBN1][2] = 879923036160.0;
    T[hpBD0][0] = R[10];
    T[hpBD0][1] = R[9];
    T[hpBD0][2] = R[11];
    T[hpBD0][3] = R[12];
    T[hpBD1][0] = R[8];
    T[hpBD1][1] = R[6];
    T[hpBD1][2] = R[7];
    T[hpBD1][3] = 879923036160.0;
}

// A polynomial of degree 5 and its derivative at z.
SEOB_HD void ham_poly_eval(const double* c, double z, double* value, double* derivative) {
    double p = c[5], d = 0.0;
#pragma unroll
    for (int k = 4; k >= 0; --k) {
        d = fma(d, z, p);
        p = fma(p, z, c[k]);
    }
    *value = p;
    *derivative = d;
}

SEOB_HD double ham_rsqrt(double x) { return rsqrt(x); }
SEOB_HD float ham_rsqrt(float x) { return rsqrtf(x); }

// Everything a caller can want at one phase-space point: the ODE takes H, xi and the gradient,
// the post-adiabatic iteration takes the potentials and their derivatives in r as well.
struct HamFull {
    double H, xi, dxi, A, dA, Bnp, dBnp, Bnpa, dBnpa, Bp, dBp, Q, dQdr, dQdp, Heven, Hodd, dHodd;
    double dHdr, dHdp, omega, omega_circ;
};

// A_pm and D_bpm with their derivatives in r, from their polynomials. lg = ln r, u = 1 / r.
SEOB_HD_FLAT void ham_native_radial(double r, double lg, double u, const double* P, const double* D, double R29,
                                    double* Apm_, double* dApm_, double* Dbpm_, double* dDbpm_) {
    const double r2 = r * r, r3 = r2 * r, r4 = r2 * r2;
    const double an = P[hpN0] + lg * P[hpN1], dan = D[hpN0] + u * P[hpN1] + lg * D[hpN1];
    const double ad = P[hpD0] + lg * (P[hpD1] + lg * R29);
    const double dad = D[hpD0] + u * P[hpD1] + lg * D[hpD1] + 2.0 * R29 * lg * u;
    const double bn = P[hpBN0] + lg * (P[hpBN1] + lg * kHamLog2);
    const double dbn = D[hpBN0] + u * P[hpBN1] + lg * D[hpBN1] + 2.0 * kHamLog2 * lg * u;
    const double bd = P[hpBD0] + lg * (P[hpBD1] + lg * kHamLog2 * r);
    const double dbd = D[hpBD0] + u * P[hpBD1] + lg * D[hpBD1] + kHamLog2 * lg * (2.0 + lg);
    const double iad = 1.0 / ad, ibd = 1.0 / bd;
    const double Apm = 7680.0 * r4 * an * iad, Dbpm = r * bn * ibd;
    *Apm_ = Apm;
    *dApm_ = 7680.0 * (4.0 * r3 * an + r4 * dan) * iad - Apm * dad * iad;
    *Dbpm_ = Dbpm;
    *dDbpm_ = (bn + r * dbn) * ibd - Dbpm * dbd * ibd;
}

// The Hamiltonian from A_pm, D_bpm and the other polynomials (P, D: values and derivatives in r;
// the entries of A_pm and D_bpm are not read). rs = 1 / sqrt(r), lg = ln r.
SEOB_HD_FLAT HamFull ham_native_rest(double r, double prst, double L, double rs, double lg, const double* P,
                                     const double* D, double Apm, double dApm, double Dbpm, double dDbpm, double nu,
                                     double inu, double S17, double S18, double S29) {
    const double u = rs * rs, sr = r * rs, r2 = r * r, u2 = u * u, u3 = u2 * u;
    // the reciprocals that do not depend on one another
    const double im = 1.0 / (S17 + r2), io = 1.0 / P[hpDen], iAd = 1.0 / P[hpAd];
    // xi = sqrt(D_bpm) r^2 (A_pm + S17 u^2) / (S17 + r^2)
    const double isD = ham_rsqrt(Dbpm), sD = Dbpm * isD, dsD = 0.5 * dDbpm * isD;
    const double t = Apm + S17 * u2, dt = dApm - 2.0 * S17 * u3;
    const double m = r2 * im, dm = 2.0 * r * S17 * im * im;
    HamFull f;
    f.xi = sD * t * m;
    f.dxi = dsD * t * m + sD * (dt * m + t * dm);
    const double ux = 1.0 / f.xi, dux = -f.dxi * ux * ux, ux2 = ux * ux, ux4 = ux2 * ux2;
    // the potentials
    const double Bnp1 = Apm * Dbpm + P[hpBnpS];
    f.Bnp = Bnp1 - 1.0;
    f.dBnp = dApm * Dbpm + Apm * dDbpm + D[hpBnpS];
    f.Bnpa = -(r + 2.0) * io;
    f.dBnpa = -io - f.Bnpa * D[hpDen] * io;
    f.Bp = P[hpBp];
    f.dBp = D[hpBp];
    const double ang = (f.Bnpa * S29 + f.Bp) * u2, dang = (f.dBnpa * S29 + f.dBp) * u2 - 2.0 * u * ang;
    f.A = (P[hpAn] + Apm) * iAd;
    f.dA = (D[hpAn] + dApm) * iAd - f.A * D[hpAd] * iAd;
    // Q = q4 prst^4 + q6 prst^6 + q8 prst^8, and the kinetic term kin prst^2
    const double q4 = P[hpQ4] + lg * P[hpQ4l] + sr * P[hpQ4s] + S18 * ux4 * u3;
    const double dq4 = D[hpQ4] + u * P[hpQ4l] + lg * D[hpQ4l] + sr * (0.5 * u * P[hpQ4s] + D[hpQ4s])
                       + S18 * ux2 * u3 * (4.0 * ux * dux - 3.0 * ux2 * u);
    const double q6 = P[hpQ6] + sr * P[hpQ6s], dq6 = D[hpQ6] + sr * (0.5 * u * P[hpQ6s] + D[hpQ6s]);
    const double q8 = P[hpQ8] + sr * P[hpQ8s], dq8 = D[hpQ8] + sr * (0.5 * u * P[hpQ8s] + D[hpQ8s]);
    const double kin = ux2 * Bnp1, dkin = 2.0 * ux * dux * Bnp1 + ux2 * f.dBnp;
    const double p2 = prst * prst, p4 = p2 * p2, L2 = L * L;
    f.Q = p4 * (q4 + p2 * (q6 + p2 * q8));
    f.dQdr = p4 * (dq4 + p2 * (dq6 + p2 * dq8));
    f.dQdp = prst * p2 * (4.0 * q4 + p2 * (6.0 * q6 + p2 * (8.0 * q8)));
    const double E0 = 1.0 + L2 * ang, E = E0 + p2 * kin + f.Q, dE = L2 * dang + p2 * dkin + f.dQdr;
    const double AE = f.A * E, iH = ham_rsqrt(AE);
    f.Heven = AE * iH;
    const double hl = P[hpH1] + L2 * (P[hpH3] + L2 * P[hpH5]);
    f.Hodd = L * hl * io;
    f.dHodd = L * (D[hpH1] + L2 * (D[hpH3] + L2 * D[hpH5])) * io - f.Hodd * D[hpDen] * io;
    const double Hodd_L = (P[hpH1] + L2 * (3.0 * P[hpH3] + 5.0 * L2 * P[hpH5])) * io;
    const double g = 1.0 + 2.0 * nu * (f.Heven + f.Hodd - 1.0), ig = ham_rsqrt(g);
    const double AE0 = f.A * E0, iH0 = ham_rsqrt(AE0);
    const double g0 = 1.0 + 2.0 * nu * (AE0 * iH0 + f.Hodd - 1.0);
    f.H = g * ig * inu;
    f.dHdr = (0.5 * (f.dA * E + f.A * dE) * iH + f.dHodd) * ig;
    f.dHdp = 0.5 * f.A * (2.0 * prst * kin + f.dQdp) * iH * ig;
    f.omega = (f.A * L * ang * iH + Hodd_L) * ig;
    f.omega_circ = (f.A * L * ang * iH0 + Hodd_L) * ham_rsqrt(g0);
    return f;
}

// pySEOBNR eob/hamiltonian/Ham_AvgS2precess_simple_cython_PA_AD.pyx: _call: the literals of Q.
// One thread at a radial node of the post-adiabatic grid, where r does not change: the caller
// holds A_pm and D_bpm of the node and their derivatives. The spins (S) change with the node and
// the iteration, so the thread makes its own polynomials: short explicit forms in u, with
// d u^k / dr = -k u^(k + 1).
// rs, lg: 1 / sqrt(r) and ln r, which a caller that made A_pm and D_bpm at this radius has already.
// The polynomials of a node and their derivatives in r (the entries of A_pm and D_bpm are not made).
SEOB_HD_FLAT void ham_node_polys(double r, double rs, const double* R, const double* S, double* P, double* D) {
    const double u = rs * rs;
    const double u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u;
    P[hpBnpS] = u2 * (S[17] + u * (S[20] + u * S[19]));
    D[hpBnpS] = -u3 * (2.0 * S[17] + u * (3.0 * S[20] + 4.0 * u * S[19]));
    P[hpBp] = 1.0 + u2 * (S[23] + u * (S[22] + u * S[21]));
    D[hpBp] = -u3 * (2.0 * S[23] + u * (3.0 * S[22] + 4.0 * u * S[21]));
    const double a4 = S[28] + S[25], a5 = S[27] + S[24];
    P[hpAn] = u2 * (S[17] + u * (S[26] + u * (a4 + u * a5)));
    D[hpAn] = -u3 * (2.0 * S[17] + u * (3.0 * S[26] + u * (4.0 * a4 + 5.0 * u * a5)));
    P[hpAd] = 1.0 + u2 * S[17] * (1.0 + 2.0 * u);
    D[hpAd] = -u3 * S[17] * (2.0 + 6.0 * u);
    const double h10 = 1.75 * S[35] + 0.25 * S[37], h11 = R[53] * S[35] + R[48] * S[37];
    const double h12 = S[34] * S[30] + S[35] * S[32] + R[54] * S[35] + R[49] * S[37];
    P[hpH1] = h10 + u * (h11 + u * (h12 + u * S[36]));
    D[hpH1] = -u2 * (h11 + u * (2.0 * h12 + 3.0 * u * S[36]));
    const double h32 = R[56] * S[35] + R[51] * S[37],
                 h33 = S[34] * S[31] + S[35] * S[33] + R[55] * S[35] + R[50] * S[37];
    P[hpH3] = u2 * (h32 + u * h33);
    D[hpH3] = -u3 * (2.0 * h32 + 3.0 * u * h33);
    const double h54 = R[57] * S[35] + R[52] * S[37];
    P[hpH5] = u4 * h54;
    D[hpH5] = -4.0 * u5 * h54;
    P[hpDen] = S[17] * (r + 2.0) + r * r * r;
    D[hpDen] = S[17] + 3.0 * r * r;
    const double c4 = R[36] + 452.542166996693 * R[37] - 1796.13660498019 * R[38];
    P[hpQ4] = u2 * (R[40] + u * (R[39] + u * c4));
    D[hpQ4] = -u3 * (2.0 * R[40] + u * (3.0 * R[39] + 4.0 * u * c4));
    P[hpQ6] = u2 * (R[42] + u * R[41]);
    D[hpQ6] = -u3 * (2.0 * R[42] + 3.0 * u * R[41]);
    P[hpQ8] = u * (R[44] + u * R[43]);
    D[hpQ8] = -u2 * (R[44] + 2.0 * u * R[43]);
    P[hpQ4s] = R[45] * u5;
    D[hpQ4s] = -5.0 * R[45] * u5 * u;
    P[hpQ6s] = R[47] * u4;
    D[hpQ6s] = -4.0 * R[47] * u5;
    P[hpQ8s] = R[46] * u3;
    D[hpQ8s] = -3.0 * R[46] * u4;
    const double cl = -51.6952380952381 * R[37] + 118.4 * R[38];
    P[hpQ4l] = cl * u4;
    D[hpQ4l] = -4.0 * cl * u5;
}
SEOB_HD_FLAT HamFull ham_native_node(double r, double rs, double lg, double prst, double L, const double* R,
                                     const double* S, double Apm, double dApm, double Dbpm, double dDbpm) {
    double P[kHamPolys], D[kHamPolys];
    ham_node_polys(r, rs, R, S, P, D);
    return ham_native_rest(r, prst, L, rs, lg, P, D, Apm, dApm, Dbpm, dDbpm, R[0], R[59], S[17], S[18], S[29]);
}
SEOB_HD_FLAT HamFull ham_native_node(double r, double prst, double L, const double* R, const double* S, double Apm,
                                     double dApm, double Dbpm, double dDbpm) {
    return ham_native_node(r, ham_rsqrt(r), log(r), prst, L, R, S, Apm, dApm, Dbpm, dDbpm);
}

// The same Hamiltonian for a point that is evaluated more than once at one radius and one set of spins (the steps
// of a solve for its momenta): what it has of r and the spins is made once, and an evaluation is then the polynomial
// in prst^2 and L under the two square roots.
//
// F: the real type of what does not cancel. On a slow orbit the two halves of dH/dr nearly cancel: A' E and A E',
// with E = 1 + L^2 ang + (prst^2 kin + Q). So A, ang and their slopes in r are in double precision whatever F is,
// and so are the sums. The terms with prst (kin, Q) are a thousandth of E at most outside the last stable orbit, and
// the odd part does not cancel in itself: with F = float they have the rounding of single precision (1e-7 of each),
// which leaves dH/dr an error of a few parts in 1e9 of one of its halves. Made in double precision they were three
// quarters of the 280 operations of a point.
template <class F>
struct HamPointOf {
    double A, dA, ang, dang;
    F xi, kin, dkin, q4, q6, q8, dq4, dq6, dq8, h1, h3, h5, dh1, dh3, dh5, io, dden, nu, inu;
    F A_rounded, ang_rounded;
};
// What an evaluation gives (as HamFull has them).
template <class F>
struct HamAtOf {
    F H, xi, dHdr, dHdp, omega, omega_circ;
};
// (as ham_native_node and ham_native_rest, up to where prst and L come in)
template <class F>
SEOB_HD_FLAT HamPointOf<F> ham_point(double r, double rs, double lg, const double* R, const double* S, double Apm,
                                     double dApm, double Dbpm, double dDbpm) {
    HamPointOf<F> c;
    const double S17 = S[17];
    {
        // (ham_node_polys: hpBp, hpAn, hpAd, hpDen)
        const double u = rs * rs, u2 = u * u, u3 = u2 * u;
        const double den = S17 * (r + 2.0) + r * r * r, dden = S17 + 3.0 * r * r, io = 1.0 / den;
        const double Bp = 1.0 + u2 * (S[23] + u * (S[22] + u * S[21]));
        const double dBp = -u3 * (2.0 * S[23] + u * (3.0 * S[22] + 4.0 * u * S[21]));
        const double Bnpa = -(r + 2.0) * io, dBnpa = -io - Bnpa * dden * io;
        c.ang = (Bnpa * S[29] + Bp) * u2;
        c.dang = (dBnpa * S[29] + dBp) * u2 - 2.0 * u * c.ang;
        const double a4 = S[28] + S[25], a5 = S[27] + S[24];
        const double An = u2 * (S17 + u * (S[26] + u * (a4 + u * a5)));
        const double dAn = -u3 * (2.0 * S17 + u * (3.0 * S[26] + u * (4.0 * a4 + 5.0 * u * a5)));
        const double iAd = 1.0 / (1.0 + u2 * S17 * (1.0 + 2.0 * u)), dAd = -u3 * S17 * (2.0 + 6.0 * u);
        c.A = (An + Apm) * iAd;
        c.dA = (dAn + dApm) * iAd - c.A * dAd * iAd;
        c.io = (F)io;
        c.dden = (F)dden;
    }
    c.A_rounded = (F)c.A;
    c.ang_rounded = (F)c.ang;
    c.nu = (F)R[0];
    c.inu = (F)R[59];
    // the rest in F
    const F x = (F)rs * (F)rs, x2 = x * x, x3 = x2 * x, x4 = x2 * x2, x5 = x4 * x;  // u and its powers
    const F rf = (F)r, sr = rf * (F)rs, log_r = (F)lg, s17 = (F)S17, s18 = (F)S[18];
    const F apm = (F)Apm, dapm = (F)dApm, dbpm = (F)Dbpm, ddbpm = (F)dDbpm;
    const F im = 1 / (s17 + rf * rf);
    const F isD = ham_rsqrt(dbpm), sD = dbpm * isD, dsD = (F)0.5 * ddbpm * isD;
    const F t = apm + s17 * x2, dt = dapm - 2 * s17 * x3;
    const F m = rf * rf * im, dm = 2 * rf * s17 * im * im;
    c.xi = sD * t * m;
    const F dxi = dsD * t * m + sD * (dt * m + t * dm);
    const F ux = 1 / c.xi, dux = -dxi * ux * ux, ux2 = ux * ux, ux4 = ux2 * ux2;
    const F s20 = (F)S[20], s19 = (F)S[19];
    const F Bnp1 = apm * dbpm + x2 * (s17 + x * (s20 + x * s19));
    const F dBnp = dapm * dbpm + apm * ddbpm - x3 * (2 * s17 + x * (3 * s20 + 4 * x * s19));
    c.kin = ux2 * Bnp1;
    c.dkin = 2 * ux * dux * Bnp1 + ux2 * dBnp;
    // (ham_node_polys: the polynomials of Q)
    const F c4 = (F)(R[36] + 452.542166996693 * R[37] - 1796.13660498019 * R[38]);
    const F cl = (F)(-51.6952380952381 * R[37] + 118.4 * R[38]);
    const F r40 = (F)R[40], r39 = (F)R[39], r42 = (F)R[42], r41 = (F)R[41], r44 = (F)R[44], r43 = (F)R[43];
    const F Q4s = (F)R[45] * x5, dQ4s = -5 * Q4s * x;
    const F Q6s = (F)R[47] * x4, dQ6s = -4 * (F)R[47] * x5;
    const F Q8s = (F)R[46] * x3, dQ8s = -3 * (F)R[46] * x4;
    const F Q4l = cl * x4, dQ4l = -4 * cl * x5;
    c.q4 = x2 * (r40 + x * (r39 + x * c4)) + log_r * Q4l + sr * Q4s + s18 * ux4 * x3;
    c.dq4 = -x3 * (2 * r40 + x * (3 * r39 + 4 * x * c4)) + x * Q4l + log_r * dQ4l + sr * ((F)0.5 * x * Q4s + dQ4s)
            + s18 * ux2 * x3 * (4 * ux * dux - 3 * ux2 * x);
    c.q6 = x2 * (r42 + x * r41) + sr * Q6s;
    c.dq6 = -x3 * (2 * r42 + 3 * x * r41) + sr * ((F)0.5 * x * Q6s + dQ6s);
    c.q8 = x * (r44 + x * r43) + sr * Q8s;
    c.dq8 = -x2 * (r44 + 2 * x * r43) + sr * ((F)0.5 * x * Q8s + dQ8s);
    // (ham_node_polys: the polynomials of the odd part. Their coefficients are sums of products of the numbers of
    // the row and of the spins: made in double precision, then rounded.)
    const F h10 = (F)(1.75 * S[35] + 0.25 * S[37]), h11 = (F)(R[53] * S[35] + R[48] * S[37]);
    const F h12 = (F)(S[34] * S[30] + S[35] * S[32] + R[54] * S[35] + R[49] * S[37]), s36 = (F)S[36];
    const F h32 = (F)(R[56] * S[35] + R[51] * S[37]);
    const F h33 = (F)(S[34] * S[31] + S[35] * S[33] + R[55] * S[35] + R[50] * S[37]);
    const F h54 = (F)(R[57] * S[35] + R[52] * S[37]);
    c.h1 = h10 + x * (h11 + x * (h12 + x * s36));
    c.dh1 = -x2 * (h11 + x * (2 * h12 + 3 * x * s36));
    c.h3 = x2 * (h32 + x * h33);
    c.dh3 = -x3 * (2 * h32 + 3 * x * h33);
    c.h5 = x4 * h54;
    c.dh5 = -4 * x5 * h54;
    return c;
}
// An evaluation. Double precision: the two sums and the product of the halves of dH/dr; the rest is in F.
template <class F>
SEOB_HD_FLAT HamAtOf<F> ham_at(const HamPointOf<F>& c, double prst, double L) {
    const F l = (F)L, p = (F)prst, l2 = l * l, p2 = p * p, p4 = p2 * p2;
    const F Q = p4 * (c.q4 + p2 * (c.q6 + p2 * c.q8)), dQdr = p4 * (c.dq4 + p2 * (c.dq6 + p2 * c.dq8));
    const F with_prst = p2 * c.kin + Q, slope_with_prst = p2 * c.dkin + dQdr;
    const double L2 = L * L, E0 = 1.0 + L2 * c.ang;
    const double E = E0 + (double)with_prst, dE = L2 * c.dang + (double)slope_with_prst;
    const double AE = c.A * E, radial = 0.5 * (c.dA * E + c.A * dE);
    const F dQdp = p * p2 * (4 * c.q4 + p2 * (6 * c.q6 + p2 * (8 * c.q8)));
    const F iH = ham_rsqrt((F)AE), Heven = (F)AE * iH;
    const F Hodd = l * (c.h1 + l2 * (c.h3 + l2 * c.h5)) * c.io;
    const F dHodd = l * (c.dh1 + l2 * (c.dh3 + l2 * c.dh5)) * c.io - Hodd * c.dden * c.io;
    const F Hodd_L = (c.h1 + l2 * (3 * c.h3 + 5 * l2 * c.h5)) * c.io;
    const F g = 1 + 2 * c.nu * (Heven + Hodd - 1), ig = ham_rsqrt(g);
    const F AE0 = (F)(c.A * E0), iH0 = ham_rsqrt(AE0);
    const F g0 = 1 + 2 * c.nu * (AE0 * iH0 + Hodd - 1);
    HamAtOf<F> f;
    f.xi = c.xi;
    f.H = g * ig * c.inu;
    // (the halves have cancelled in `radial`: what is left of them is rounded to F with the odd part)
    f.dHdr = ((F)radial * iH + dHodd) * ig;
    f.dHdp = (F)0.5 * c.A_rounded * (2 * p * c.kin + dQdp) * iH * ig;
    f.omega = (c.A_rounded * l * c.ang_rounded * iH + Hodd_L) * ig;
    f.omega_circ = (c.A_rounded * l * c.ang_rounded * iH0 + Hodd_L) * ham_rsqrt(g0);
    return f;
}

}  // namespace gwsl::seobnr
