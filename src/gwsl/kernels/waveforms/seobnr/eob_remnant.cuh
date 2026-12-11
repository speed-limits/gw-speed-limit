// Remnant fits used by SEOBNRv5PHM (pySEOBNR eob/utils/nr_utils.py and postadiabatic_C*.pyx):
// HBR2016 final spin (version M3J4), UIB2016 final mass (version v2), the Kerr ISCO, and the
// precessing final spin with its sign from the aligned fit.
#pragma once

#include "waveforms/seobnr/common.cuh"

namespace gwsl::seobnr {

// pySEOBNR eob/utils/nr_utils.py: calc_isco_radius
SEOB_HD double isco_radius(double a) {
    a = fmin(a, 1.0);
    const double z1 = 1.0 + cbrt(1.0 - a * a) * (cbrt(1.0 + a) + cbrt(1.0 - a));
    const double z2 = sqrt(3.0 * a * a + z1 * z1);
    return 3.0 + z2 - sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2)) * sign_(a);
}

// pySEOBNR eob/utils/nr_utils.py: _bbh_HBR2016_ell, version M3J4
SEOB_HD double hbr_ell(double m1, double m2, double chi1z, double chi2z) {
    const double k00 = -5.97723, k01 = 3.39221, k02 = 4.48865, k03 = -5.77101, k04 = -13.0459;
    const double k10 = 35.1278, k11 = -72.9336, k12 = -86.0036, k13 = 93.7371, k14 = 200.975;
    const double k20 = -146.822, k21 = 387.184, k22 = 447.009, k23 = -467.383, k24 = -884.339;
    const double k30 = 223.911, k31 = -648.502, k32 = -697.177, k33 = 753.738, k34 = 1166.89;
    const double xi = 0.474046;
    const double m = m1 + m2, q = m2 / m1, eta = m1 * m2 / (m * m);
    const double atot = (chi1z + q * q * chi2z) / ((1.0 + q) * (1.0 + q));
    const double aeff = atot + xi * eta * (chi1z + chi2z);
    const double r_isco = isco_radius(aeff);
    const double e_isco = sqrt(1.0 - 2.0 / 3.0 / r_isco);
    const double l_isco = 2.0 / (3.0 * sqrt(3.0)) * (1.0 + 2.0 * sqrt(3.0 * r_isco - 2.0));
    const double aeff2 = aeff * aeff, aeff3 = aeff2 * aeff, eta2 = eta * eta, eta3 = eta2 * eta;
    double ksum = k00 + k01 * aeff + k02 * aeff2 + eta * (k10 + k11 * aeff + k12 * aeff2);
    ksum = ksum + (k03 + eta * k13) * aeff3 + eta2 * (k20 + k21 * aeff + k22 * aeff2 + k23 * aeff3)
           + eta3 * (k30 + k31 * aeff + k32 * aeff2 + k33 * aeff3);
    ksum = ksum + (k04 + eta * k14 + eta2 * k24 + eta3 * k34) * aeff3 * aeff;
    return fabs((l_isco - 2.0 * atot * (e_isco - 1.0)) + eta * ksum);
}

// pySEOBNR eob/utils/nr_utils.py: bbh_final_spin_non_precessing_HBR2016
SEOB_HD double final_spin_aligned(double m1, double m2, double chi1z, double chi2z) {
    const double q = m2 / m1;
    const double atot = (chi1z + chi2z * q * q) / ((1.0 + q) * (1.0 + q));
    return atot + hbr_ell(m1, m2, chi1z, chi2z) / (1.0 / q + 2.0 + q);
}

// pySEOBNR eob/utils/nr_utils.py: bbh_final_spin_precessing_HBR2016
SEOB_HD double final_spin_precessing_mag(double m1, double m2, double chi1, double chi2, double tilt1, double tilt2,
                                         double phi12) {
    const double q = m2 / m1, eps = 0.024;
    const double cb = cos(tilt1), cbs = cos(tilt1 + eps * sin(tilt1));
    const double cg = cos(tilt2), cgs = cos(tilt2 + eps * sin(tilt2));
    const double ca = sqrt((1 - cb * cb) * (1 - cg * cg)) * cos(phi12) + cb * cg;
    const double q2 = q * q;
    const double ell = hbr_ell(m1, m2, chi1 * cbs, chi2 * cgs);
    double arg = chi1 * chi1 + chi2 * chi2 * q2 * q2 + 2.0 * chi1 * chi2 * q2 * ca
                 + 2.0 * (chi1 * cbs + chi2 * q2 * cgs) * ell * q + ell * ell * q2;
    if (arg < 0.0) arg = 0.0;
    return sqrt(arg) / ((1.0 + q) * (1.0 + q));
}

// precessing_final_spin of postadiabatic_C_prec.pyx: magnitude from the precessing fit, sign
// from the aligned fit with the LN projections.
SEOB_HD double final_spin_precessing(double chi1_LN, double chi2_LN, vec3 chi1, vec3 chi2, vec3 LNhat, double m1,
                                     double m2, int* sign_out) {
    const double a1 = norm3(chi1), a2 = norm3(chi2);
    auto tilt = [](double proj, double a) {
        if (a == 0.0) return 0.0;
        const double c = proj / a;
        return c < -1.0 ? kPi : (c > 1.0 ? 0.0 : acos(c));
    };
    const double tilt1 = tilt(chi1_LN, a1), tilt2 = tilt(chi2_LN, a2);
    double phi12;
    if (a1 == 0.0 || a2 == 0.0) {
        phi12 = 0.5 * kPi;
    } else {
        const vec3 p1 = chi1 - chi1_LN * LNhat, p2 = chi2 - chi2_LN * LNhat;
        phi12 = acos(fmin(1.0, fmax(-1.0, dot3(p1 / a1, p2 / a2))));
    }
    const double aligned = final_spin_aligned(m1, m2, chi1_LN, chi2_LN);
    const int sign = (aligned != 0.0 && aligned < 0.0) ? -1 : 1;
    *sign_out = sign;
    return sign * final_spin_precessing_mag(m1, m2, a1, a2, tilt1, tilt2, phi12);
}

// Kerr_ISCO of postadiabatic_C.pyx: the ISCO radius for the aligned final spin.
SEOB_HD double kerr_isco_radius(double chi1, double chi2, double m1, double m2) {
    const double a = final_spin_aligned(m1, m2, chi1, chi2);
    const double z1 = 1 + cbrt(1 - a * a) * (cbrt(1 + a) + cbrt(1 - a));
    const double z2 = sqrt(3 * a * a + z1 * z1);
    return 3 + z2 - sign_(a) * sqrt((3 - z1) * (3 + z1 + 2 * z2));
}

// pySEOBNR eob/utils/nr_utils.py:
// bbh_final_mass_non_precessing_UIB2016 (v2).
SEOB_HD double final_mass_uib2016(double m1, double m2, double chi1, double chi2) {
    const double m = m1 + m2, msq = m * m, m1sq = m1 * m1, m2sq = m2 * m2;
    double eta = fmax(0.0, fmin(0.25, m1 * m2 / msq));
    const double eta2 = eta * eta, eta3 = eta2 * eta, eta4 = eta2 * eta2;
    const double Shat = (chi1 * m1sq + chi2 * m2sq) / (m1sq + m2sq);
    const double Shat2 = Shat * Shat, Shat3 = Shat2 * Shat;
    double chidiff = chi1 - chi2;
    if (m2 > m1) chidiff = sign_(m1 - m2) * chidiff;
    const double chidiff2 = chidiff * chidiff, sqrt2 = sqrt(2.0), sqrt1m4eta = sqrt(1.0 - 4.0 * eta);
    const double b10 = 0.346, b20 = 0.211, b30 = 0.128, b50 = -0.212;
    const double a2 = 0.5609904135313374, a3 = -0.84667563764404, a4 = 3.145145224278187;
    const double b1 = -0.2091189048177395, b2 = -0.19709136361080587, b3 = -0.1588185739358418, b5 = 2.9852925538232014;
    const double f20 = 4.271313308472851, f30 = 31.08987570280556, f50 = 1.5673498395263061, f10 = 1.8083565298668276,
                 f21 = 0.0;
    const double d10 = -0.09803730445895877, d11 = -3.2283713377939134, d20 = 0.01118530335431078,
                 d30 = -0.01978238971523653, d31 = -4.91667749015812;
    const double f11 = 15.738082204419655, f31 = -243.6299258830685, f51 = -0.5808669012986468;
    const double Erad = (((1.0 + -2.0 / 3.0 * sqrt2) * eta + a2 * eta2 + a3 * eta3 + a4 * eta4)
                         * (1.0 + b10 * b1 * Shat * (f10 + f11 * eta + (16.0 - 16.0 * f10 - 4.0 * f11) * eta2)
                            + b20 * b2 * Shat2 * (f20 + f21 * eta + (16.0 - 16.0 * f20 - 4.0 * f21) * eta2)
                            + b30 * b3 * Shat3 * (f30 + f31 * eta + (16.0 - 16.0 * f30 - 4.0 * f31) * eta2)))
                            / (1.0 + b50 * b5 * Shat * (f50 + f51 * eta + (16.0 - 16.0 * f50 - 4.0 * f51) * eta2))
                        + d10 * sqrt1m4eta * eta2 * (1.0 + d11 * eta) * chidiff
                        + d30 * Shat * sqrt1m4eta * eta * (1.0 + d31 * eta) * chidiff + d20 * eta3 * chidiff2;
    return m * (1.0 - Erad);
}

}  // namespace gwsl::seobnr
