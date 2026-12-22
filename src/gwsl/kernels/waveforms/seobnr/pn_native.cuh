// The PN spin and frequency equations of the model in a form for one GPU thread.
//
// Written out as pySEOBNR has them, the equations are one nested expression with about sixty divisions:
// a thread waits for each operation in turn. Here the equations are
//   S1' = (LN x S1) a1 + (S1 x S2) b,      S2' = (LN x S2) a2 - (S1 x S2) b,
//   LN' = (LN x S1) p1 + (LN x S2) p2 + (S1 x S2) p3 + LN (LN . S1 x S2) p4,
//   omega' = pref v^11 (Q0 + wlog v^6 ln v + v^3 (l1 QL1 + l2 QL2) + v^4 sum_i I_i Qq_i),
// where l1 = LN . S1, l2 = LN . S2, I = (l1 l2, S1 . S2, l1^2, l2^2, S1^2, S2^2), and each scalar
// is a short series in v with coefficients that depend on the masses only. pn_native_build makes
// the coefficients once for a leg (every division is there). pn_native_rhs then has no division
// but the normalisation of LN, and its series do not depend on one another, so the thread can
// issue them one after the other without a wait.
#pragma once
#include "waveforms/seobnr/common.cuh"
namespace gwsl::seobnr {

template <class Real>
struct PnNativeOf {
    // Series in w = v^2: c[0] + c[1] w + c[2] w^2.
    Real a1c[3], a1s1[3], cross[3], a2c[3], a2s2[3], b[3];
    Real p1c[3], p1s2[3], p1s1[3], p2c[3], p2s1[3], p2s2[3];
    Real p3[2], p4[2];  // c[0] + c[1] w
    // omega': the series without a spin (powers 0, 2, 3, 4, 5, 6, 7 of v), those of l1 and l2
    // (v^3 times powers 0, 2, 3, 4, 5) and those of the six products (v^4 times powers 0, 2, 3, 4).
    Real w0[7], wl1[5], wl2[5], wq[6][4];
    Real wlog, pref;
};

using PnNative = PnNativeOf<double>;
// The same constants in another real type (the words of the struct are all of that type).
template <class Real>
SEOB_HD PnNativeOf<Real> pn_native_as(const PnNative& c) {
    PnNativeOf<Real> o;
    const double* from = reinterpret_cast<const double*>(&c);
    Real* to = reinterpret_cast<Real*>(&o);
    for (int i = 0; i < (int)(sizeof(PnNative) / sizeof(double)); ++i) to[i] = (Real)from[i];
    return o;
}

// pySEOBNR eob/dynamics/pn_evolution_opt.py: prec_eqns_20102022
// M: the mass terms of pn_mass_terms (gen/pn_mass.inc), which keep the literals of the equations.
SEOB_HD void pn_native_build(double nu, double m1, double m2, double X1, double X2, const double* M, PnNative& c) {
    const double q = m1 / m2, dm = m1 - m2, in = 1.0 / nu, in2 = in * in, pi = kPi;
    const double x1 = (X1 - nu) * in2, x2 = (X2 - nu) * in2;
    c.a1c[0] = M[0];
    c.a1c[1] = M[1];
    c.a1c[2] = M[2];
    c.a1s1[0] = -1.5 / q;
    c.a1s1[1] = M[4];
    c.a1s1[2] = M[7];
    c.cross[0] = -1.5;
    c.cross[1] = M[3];
    c.cross[2] = M[6];
    c.a2c[0] = M[8];
    c.a2c[1] = M[9];
    c.a2c[2] = M[10];
    c.a2s2[0] = -1.5 * q;
    c.a2s2[1] = M[11];
    c.a2s2[2] = M[12];
    c.b[0] = -0.5;
    c.b[1] = 0.25 * nu;
    c.b[2] = -M[5];
    c.p1c[0] = -0.25 * M[21] * in;
    c.p1c[1] = M[25] * in / 8.0;
    c.p1c[2] = M[14] * in / 96.0;
    c.p1s2[0] = 1.5 * in;
    c.p1s2[1] = -0.0625 * M[27] * in;
    c.p1s2[2] = M[18] * in / 192.0;
    c.p1s1[0] = -0.75 * M[24] * in2;
    c.p1s1[1] = 0.5 * M[28] * in2;
    c.p1s1[2] = M[19] * in2 / 96.0;
    c.p2c[0] = -0.25 * M[22] * in;
    c.p2c[1] = M[26] * in / 8.0;
    c.p2c[2] = M[13] * in / 96.0;
    c.p2s1[0] = 1.5 * in;
    c.p2s1[1] = -0.0625 * M[29] * in;
    c.p2s1[2] = M[16] * in / 192.0;
    c.p2s2[0] = 0.75 * M[23] * in2;
    c.p2s2[1] = 0.5 * M[30] * in2;
    c.p2s2[2] = M[17] * in2 / 96.0;
    c.p3[0] = 0.375 * dm * in;
    c.p3[1] = -M[20] * in / 32.0;
    c.p4[0] = -0.625 * dm * in;
    c.p4[1] = dm * M[15] * in / 96.0;
    c.w0[0] = 1.0;
    c.w0[1] = M[31];
    c.w0[2] = 4.0 * pi;
    c.w0[3] = M[32];
    c.w0[4] = M[33];
    c.w0[5] = 117.72574285227559 - 1712.0 * kEulerGamma / 105.0 - 3424.0 * 0.69314718055994530942 / 105.0 - M[49]
              + M[50] - M[51] + M[52] + M[53];
    c.w0[6] = M[46];
    c.wl1[0] = M[37];
    c.wl1[1] = M[35];
    c.wl1[2] = -pi * M[55] * in / 6.0;
    c.wl1[3] = M[48] * in / 18144.0;
    c.wl1[4] = pi * M[43] * in / 2016.0;
    c.wl2[0] = M[36];
    c.wl2[1] = M[34];
    c.wl2[2] = -pi * M[54] * in / 6.0;
    c.wl2[3] = M[47] * in / 18144.0;
    c.wl2[4] = pi * M[40] * in / 2016.0;
    // l1 l2, S1 . S2, l1^2, l2^2, S1^2, S2^2
    c.wq[0][0] = 721.0 * in / 48.0;
    c.wq[0][1] = M[56];
    c.wq[0][2] = 207.0 * pi * in / 4.0;
    c.wq[0][3] = 13.0 * M[38] * in / 24192.0;
    c.wq[1][0] = -247.0 * in / 48.0;
    c.wq[1][1] = M[57];
    c.wq[1][2] = -12.0 * pi * in;
    c.wq[1][3] = -M[39] * in / 72576.0;
    c.wq[2][0] = 719.0 * x2 / 96.0;
    c.wq[2][1] = M[61] * in2 / 4032.0;
    c.wq[2][2] = 209.0 * pi * x2 / 8.0;
    c.wq[2][3] = M[44] * in2 / 48384.0;
    c.wq[3][0] = 719.0 * x1 / 96.0;
    c.wq[3][1] = M[59] * in2 / 4032.0;
    c.wq[3][2] = 209.0 * pi * x1 / 8.0;
    c.wq[3][3] = M[41] * in2 / 48384.0;
    c.wq[4][0] = -233.0 * x2 / 96.0;
    c.wq[4][1] = M[60] * in2 / 4032.0;
    c.wq[4][2] = -6.0 * pi * x2;
    c.wq[4][3] = M[45] * in2 / 145152.0;
    c.wq[5][0] = -233.0 * x1 / 96.0;
    c.wq[5][1] = M[58] * in2 / 4032.0;
    c.wq[5][2] = -6.0 * pi * x1;
    c.wq[5][3] = M[42] * in2 / 145152.0;
    c.wlog = -1712.0 / 105.0;
    c.pref = 96.0 * nu / 5.0;
}

// pySEOBNR eob/dynamics/pn_evolution_opt.py: prec_eqns_20102022
// x = (LN [3], S1 [3], S2 [3], omega): the function writes the unit LN back to x, as pySEOBNR's
// right-hand side does, and the ten derivatives to f.
template <class Real>
SEOB_HD void pn_native_rhs(const PnNativeOf<Real>& c, Real* x, Real* f) {
    const Real inv = Real(1) / sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    const Real Lx = x[0] * inv, Ly = x[1] * inv, Lz = x[2] * inv;
    x[0] = Lx;
    x[1] = Ly;
    x[2] = Lz;
    const Real ax = x[3], ay = x[4], az = x[5], bx = x[6], by = x[7], bz = x[8];
    const Real v = cbrt(x[9]), logv = log(v);
    const Real w = v * v, v3 = w * v, w2 = w * w, v5 = w2 * v, v6 = w2 * w, v7 = v6 * v, v9 = v6 * v3, v11 = v9 * w;
    // LN x S1, LN x S2, S1 x S2 and the scalar products
    const Real c1x = Ly * az - Lz * ay, c1y = Lz * ax - Lx * az, c1z = Lx * ay - Ly * ax;
    const Real c2x = Ly * bz - Lz * by, c2y = Lz * bx - Lx * bz, c2z = Lx * by - Ly * bx;
    const Real c3x = ay * bz - az * by, c3y = az * bx - ax * bz, c3z = ax * by - ay * bx;
    const Real l1 = ax * Lx + ay * Ly + az * Lz, l2 = bx * Lx + by * Ly + bz * Lz;
    const Real tr = Lx * c3x + Ly * c3y + Lz * c3z;
    const Real s12 = ax * bx + ay * by + az * bz, s11 = ax * ax + ay * ay + az * az, s22 = bx * bx + by * by + bz * bz;
#define SEOB_Q3(k) fma(k[2], w2, fma(k[1], w, k[0]))
    const Real cr = SEOB_Q3(c.cross);
    const Real a1 = v5 * SEOB_Q3(c.a1c) + v6 * (l2 * cr + l1 * SEOB_Q3(c.a1s1));
    const Real a2 = v5 * SEOB_Q3(c.a2c) + v6 * (l1 * cr + l2 * SEOB_Q3(c.a2s2));
    const Real bb = v6 * SEOB_Q3(c.b);
    const Real p1 = v6 * SEOB_Q3(c.p1c) + v7 * (l2 * SEOB_Q3(c.p1s2) + l1 * SEOB_Q3(c.p1s1));
    const Real p2 = v6 * SEOB_Q3(c.p2c) + v7 * (l1 * SEOB_Q3(c.p2s1) + l2 * SEOB_Q3(c.p2s2));
    const Real p3 = v9 * fma(c.p3[1], w, c.p3[0]);
    const Real p4 = tr * v9 * fma(c.p4[1], w, c.p4[0]);
#undef SEOB_Q3
    f[0] = c1x * p1 + c2x * p2 + c3x * p3 + Lx * p4;
    f[1] = c1y * p1 + c2y * p2 + c3y * p3 + Ly * p4;
    f[2] = c1z * p1 + c2z * p2 + c3z * p3 + Lz * p4;
    f[3] = c1x * a1 + c3x * bb;
    f[4] = c1y * a1 + c3y * bb;
    f[5] = c1z * a1 + c3z * bb;
    f[6] = c2x * a2 - c3x * bb;
    f[7] = c2y * a2 - c3y * bb;
    f[8] = c2z * a2 - c3z * bb;
    // omega'
    const Real q0 =
        fma(c.w0[1], w, c.w0[0])
        + v3 * (fma(c.w0[3], v, c.w0[2]) + w * (fma(c.w0[5], v, c.w0[4]) + w * c.w0[6]) + c.wlog * v3 * logv);
#define SEOB_QL(k) (fma(k[1], w, k[0]) + v3 * (fma(k[3], v, k[2]) + w * k[4]))
#define SEOB_QQ(k) (fma(k[1], w, k[0]) + v3 * fma(k[3], v, k[2]))
    const Real lin = l1 * SEOB_QL(c.wl1) + l2 * SEOB_QL(c.wl2);
    const Real quad = (l1 * l2) * SEOB_QQ(c.wq[0]) + s12 * SEOB_QQ(c.wq[1]) + (l1 * l1) * SEOB_QQ(c.wq[2])
                      + (l2 * l2) * SEOB_QQ(c.wq[3]) + s11 * SEOB_QQ(c.wq[4]) + s22 * SEOB_QQ(c.wq[5]);
#undef SEOB_QL
#undef SEOB_QQ
    f[9] = c.pref * v11 * (q0 + v3 * lin + w2 * quad);
}

}  // namespace gwsl::seobnr
