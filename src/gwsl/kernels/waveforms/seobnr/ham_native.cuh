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
SEOB_HD_FLAT HamFull ham_native_node(double r, double prst, double L, const double* R, const double* S, double Apm,
                                     double dApm, double Dbpm, double dDbpm) {
    const double rs = ham_rsqrt(r), u = rs * rs, lg = log(r);
    const double u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u;
    double P[kHamPolys], D[kHamPolys];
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
    return ham_native_rest(r, prst, L, rs, lg, P, D, Apm, dApm, Dbpm, dDbpm, R[0], R[59], S[17], S[18], S[29]);
}

}  // namespace gwsl::seobnr
