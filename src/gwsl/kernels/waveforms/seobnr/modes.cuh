// SEOBNRv5PHM waveform pieces evaluated at one instant: the factorised inspiral modes
// (compute_mode of pySEOBNR 0.3.5 eob/waveform/waveform.pyx), the NQC factor
// (EOBNonQCCorrectionImpl), the merger-ringdown ansatz (compute_MR_mode_free), spheroidal mode
// mixing (auxiliary_functions_modemixing.py), QNM frequencies (the qnm package splines that
// compute_QNM uses), the antisymmetric-mode PN amplitudes (compute_asymmetric_PN) and their
// sparse fits, quaternions with the numpy-quaternion Euler convention, and custom_swsh.
#pragma once

#include "waveforms/seobnr/eob_flux.cuh"
#include "waveforms/seobnr/eob_remnant.cuh"

namespace gwsl::seobnr {

#include "waveforms/seobnr/gen/fits.inc"
#include "waveforms/seobnr/gen/merger_tables.inc"

// ---------------------------------------------------------------- symmetric modes
constexpr int kSym = 6;  // (2,2), (2,1), (3,3), (3,2), (4,4), (4,3): also the kFitModes order
SEOB_CONST int kSymL[kSym] = {2, 2, 3, 3, 4, 4};
SEOB_CONST int kSymM[kSym] = {2, 1, 3, 2, 4, 3};
// Y_{l-eps}^{-m}(pi/2, 0) of scipy's sph_harm (all positive for these modes)
SEOB_CONST double kSymY0[kSym] = {0.3862742020231896, 0.3454941494713355, 0.4172238236327842,
                                  0.3862742020231896, 0.4425326924449826, 0.4172238236327842};

// pySEOBNR eob/waveform/waveform.pyx: compute_mode calls scipy's loggamma; the coefficients here are Lanczos's.
// Gamma(z) for Re z >= 0.5 (Lanczos, g = 7, n = 9).
SEOB_HD cplx cgamma(cplx z) {
    const double p[9] = {0.99999999999980993,  676.5203681218851,     -1259.1392167224028,
                         771.32342877765313,   -176.61502916214059,   12.507343278686905,
                         -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7};
    z.re -= 1.0;
    cplx x(p[0], 0.0);
    for (int i = 1; i < 9; ++i) x += cplx(p[i], 0.0) / cplx(z.re + i, z.im);
    const cplx t(z.re + 7.5, z.im);
    // sqrt(2 pi) t^(z + 1/2) e^(-t) x
    const cplx lt = clog_(t);
    const cplx e = cplx(z.re + 0.5, z.im) * lt - t;
    return cexp_(e) * x * 2.5066282746310002;
}

// The state the modes need at one instant (pySEOBNR dynamics columns): H is H_real = nu H_eob.
struct ModeState {
    double phi, pphi, Hreal, omega, omega_circ, nu;
    double vs[11], vhs[11], mono[kMono];
    double vphi, heff, src2;
    // For the tails of the modes: log(4 omega), and Gamma(1 - 2 i m H omega) for m = 1..4. The six modes have four
    // values of m, and the logarithm and the Gamma function are among the longest float64 chains of a mode.
    double log4w;
    cplx gamma1[4];
};
SEOB_HD void mode_state(double phi, double pphi, double H_eob, double omega, double omega_circ, double nu,
                        double chi1_LN, double chi2_LN, ModeState& s) {
    s.phi = phi;
    s.pphi = pphi;
    s.Hreal = nu * H_eob;
    s.omega = omega;
    s.omega_circ = omega_circ;
    s.nu = nu;
    const double v = cbrt(omega), vh = cbrt(s.Hreal * omega);
    s.vs[0] = s.vhs[0] = 1.0;
    for (int j = 1; j < 11; ++j) {
        s.vs[j] = s.vs[j - 1] * v;
        s.vhs[j] = s.vhs[j - 1] * vh;
    }
    spin_monomials(0.5 * (chi1_LN + chi2_LN), 0.5 * (chi1_LN - chi2_LN), s.mono);
    const double c = cbrt(omega_circ);
    s.vphi = omega / (c * c);
    s.heff = (s.Hreal * s.Hreal - 1.0) / (2.0 * nu) + 1.0;
    s.src2 = v * pphi;
    s.log4w = log(4.0 * omega);
    for (int m = 1; m <= 4; ++m) s.gamma1[m - 1] = cgamma(cplx(1.0, -2.0 * m * s.Hreal * omega));
}

// pySEOBNR eob/waveform/waveform.pyx: compute_mode
// compute_mode: h_lm = T_lm e^{i delta_lm} S_lm rho_lm h_N, from rho_lm and delta_lm of mode k.
SEOB_HD cplx mode_from_sums(const FluxTable& t, int k, const ModeState& s, cplx rho, cplx d) {
    const int l = kSymL[k], m = kSymM[k], eps = (l + m) & 1;
    const double hk = m * s.Hreal * s.omega;
    // Gamma(l + 1 - 2 i hk) = Gamma(1 - 2 i hk) (1 - 2 i hk) .. (l - 2 i hk)
    cplx gamma = s.gamma1[m - 1];
    for (int j = 1; j <= l; ++j) gamma = gamma * cplx(j, -2.0 * hk);
    const int mi = mode_index(l, m);
    double vp = 1.0;
    for (int i = 0; i < l + eps; ++i) vp *= s.vphi;
    // The phases of the tail, of delta and of the orbit are one carrier, and their exponents one factor.
    const double phase = 2.0 * hk * (s.log4w + kLogM[m] - 0.5) + d.re - m * s.phi;
    const double size = exp(kPi * hk - d.im) / factorial(l) * (vp * kSymY0[k]) * (eps ? s.src2 : s.heff);
    return gamma * expi(phase) * rho * cplx(t.prefix_re[mi], t.prefix_im[mi]) * size;
}
// Mode k from the table of the row.
SEOB_HD cplx eob_mode(const FluxTable& t, int k, const ModeState& s, bool with_special) {
    const int l = kSymL[k], m = kSymM[k];
    const cplx rho = rho_lm(t, l, m, s.vs, s.vhs[1], s.mono, with_special);
    return mode_from_sums(t, k, s, rho, delta_lm(t, l, m, s.vs, s.vhs, s.mono));
}

#include "waveforms/seobnr/gen/modes_exact.inc"
// Mode K of a row with unequal masses from its amplitudes: the sums of rho_lm and delta_lm term by term, with no
// table to decode (the decoding was more than half of the instructions of a node). t: for the prefix and the
// special coefficient of the mode.
template <int K>
SEOB_DEV cplx eob_mode_exact(const double* coeff, const FluxTable& t, const ModeState& s, bool with_special) {
    constexpr int ls[kSym] = {2, 2, 3, 3, 4, 4}, ms[kSym] = {2, 1, 3, 2, 4, 3};
    constexpr int l = ls[K], m = ms[K], mi = l * (l - 1) / 2 - 1 + (m - 1);
    const RegPow pv = reg_pow(s.vs[1]), ph = reg_pow(s.vhs[1]), ps = reg_pow(s.mono[2]), pa = reg_pow(s.mono[1]);
    const double eulerlog = kEulerGamma + log(2.0 * m * pv.z);
    const double vh = s.vhs[1], vh3 = vh * vh * vh, vh6 = vh3 * vh3;
    double rho = 1.0, fre = 0.0, fim = 0.0;
    cplx d;
    mode_sums<K>(coeff, pv, ph, ps, pa, eulerlog, vh6, rho, fre, fim, d);
    if (with_special && t.special_power[mi]) fre += t.f_special[mi] * reg_pow_at(pv, t.special_power[mi]);
    const double rl = reg_pow_at(reg_pow(rho), l);
    return mode_from_sums(t, K, s, cplx(rl + fre, fim), d);
}
// The six modes at a state. coeff: the amplitudes of a row with unequal masses, or null (the table is read).
SEOB_DEV void eob_modes(const double* coeff, const FluxTable& t, const ModeState& s, bool with_special, cplx* E) {
    if (coeff) {
        E[0] = eob_mode_exact<0>(coeff, t, s, with_special);
        E[1] = eob_mode_exact<1>(coeff, t, s, with_special);
        E[2] = eob_mode_exact<2>(coeff, t, s, with_special);
        E[3] = eob_mode_exact<3>(coeff, t, s, with_special);
        E[4] = eob_mode_exact<4>(coeff, t, s, with_special);
        E[5] = eob_mode_exact<5>(coeff, t, s, with_special);
    } else {
        for (int k = 0; k < kSym; ++k) E[k] = eob_mode(t, k, s, with_special);
    }
}

// pySEOBNR eob/fits/EOB_fits.py: EOBNonQCCorrectionImpl, as eob/waveform/compute_hlms.py: apply_nqc_corrections
// The NQC multiplier of one mode: c = a1, a2, a3, b1, b2.
SEOB_HD cplx nqc_factor(const double* c, double r, double pr, double omega) {
    const double sr = sqrt(r), rO = r * omega;
    const double mc1 = pr * pr / (rO * rO), mc2 = 1.0 / r, mc3 = 1.0 / (r * sr);
    const double mag = 1.0 + mc1 * (c[0] + c[1] * mc2 + c[2] * mc3);
    const double ph = c[3] * (pr / rO) + (pr * pr * pr / rO) * c[4];
    return expi(ph) * mag;
}

// ---------------------------------------------------------------- QNMs and the MR ansatz
// pySEOBNR eob/fits/EOB_fits.py: compute_QNM
// compute_QNM(l, m, 0, af, Mf): the qnm package's cached spline at |af| (mode -m for af <= 0).
SEOB_HD cplx qnm_omega(int l, int m, double af, double mf) {
    int mi = 0;
    while (mi < kQnmModes - 1 && !(kQnmL[mi] == l && kQnmM[mi] == m)) ++mi;
    const int tb = 2 * mi + (af > 0.0 ? 0 : 1);
    const double a = fabs(af);
    const int o0 = kQnmOff[tb], n = kQnmOff[tb + 1] - o0;
    const double* brk = kQnmBrk + o0 + tb;
    int lo = 0, hi = n - 1;
    while (lo < hi) {  // last interval with brk[i] <= a
        const int mid = (lo + hi + 1) >> 1;
        if (brk[mid] <= a) lo = mid;
        else hi = mid - 1;
    }
    const double dx = a - brk[lo];
    const double* c = kQnmPoly + (size_t)(o0 + lo) * 8;
    const double re = ((c[0] * dx + c[1]) * dx + c[2]) * dx + c[3];
    const double im = ((c[4] * dx + c[5]) * dx + c[6]) * dx + c[7];
    return cplx(re / mf, im / mf);
}

// pySEOBNR eob/waveform/compute_MR.py: compute_MR_mode_free
// One merger-ringdown mode: h(tau) = nu (A1 tanh(c1f tau + c2f) + A2)
//   exp(i (phi0 - d1c log((1 + d2f e^{-d1f tau}) / (1 + d2f)))) exp(-i wr tau - wi tau).
struct ModeMR {
    double A1, A2, c1f, c2f, d1c, d1f, d2f, phi0, wr, wi;
};
SEOB_HD ModeMR mr_setup(int l, int m, double amp, double damp, double omega, double phi_match, double af, double mf,
                        double c1f, double c2f, double d1f, double d2f, double qnm_rot, double nu) {
    const cplx w = conj(qnm_omega(l, m, af, mf));
    const double wr = w.re - m * qnm_rot, wi = 1.0 / (1.0 / w.im);
    const double sigR = -wi, sigI = -wr;
    if (l == 2 && m == 2 && sigR > 2.0 * c1f * tanh(c2f)) c1f = sigR / (2.0 * tanh(c2f));
    const double ch = cosh(c2f), sh = sinh(c2f), g = (damp - sigR * amp) / (c1f * nu);
    ModeMR o;
    o.A1 = g * ch * ch;
    o.A2 = amp / nu - g * ch * sh;
    o.c1f = c1f;
    o.c2f = c2f;
    o.d1c = (omega - sigI) * (1.0 + d2f) / (d1f * d2f);
    o.d1f = d1f;
    o.d2f = d2f;
    o.phi0 = phi_match;
    o.wr = wr;
    o.wi = wi;
    return o;
}
SEOB_HD cplx mr_eval(const ModeMR& p, double tau, double nu) {
    const double A = p.A1 * tanh(p.c1f * tau + p.c2f) + p.A2;
    const double ph = p.phi0 - p.d1c * log((1.0 + p.d2f * exp(-p.d1f * tau)) / (1.0 + p.d2f));
    return expi(ph - p.wr * tau) * (nu * A * exp(-p.wi * tau));
}

// pySEOBNR auxiliary/mode_mixing/auxiliary_functions_modemixing.py: mu_fit and mu
// Spherical-spheroidal mixing (auxiliary_functions_modemixing.py).
SEOB_HD double mu_fit(double j, double p1, double p2, double p3, double p4) {
    return p1 * pow(fabs(j), p2) + p3 * pow(fabs(j), p4);
}
SEOB_HD cplx mix_mu(int m, int l, int lp, double j) {
    if (m == 2 && l == 2 && lp == 2)
        return cplx(1 + mu_fit(j, -7.39789e-03, 2.88933e00, -6.61369e-03, 1.71287e01),
                    mu_fit(j, 1.53046e-02, 1.21928e00, -9.34293e-03, 2.49915e01));
    if (m == 2 && l == 3 && lp == 2)
        return cplx(-mu_fit(j, -1.03512e-01, 1.22285e00, -5.74989e-02, 8.70536e00),
                    -mu_fit(j, -1.60040e-02, 9.53385e-01, 1.00344e-02, 1.47550e01));
    if (m == 2 && l == 3 && lp == 3)
        return cplx(1 + mu_fit(j, -2.51626e-02, 2.43323e00, -1.30029e-02, 1.09648e01),
                    mu_fit(j, -3.23812e-02, 9.21248e-01, 1.88165e-02, 1.06988e01));
    if (m == 3 && l == 3 && lp == 3)
        return cplx(1 + mu_fit(j, -1.20858e-02, 2.94266e00, -1.12402e-02, 1.72866e01),
                    mu_fit(j, -1.72988e-02, 8.51080e-01, 1.43925e-02, 5.98677e00));
    if (m == 3 && l == 4 && lp == 3)
        return cplx(-mu_fit(j, -1.32724e-01, 1.24145e00, -7.34932e-02, 8.51670e00),
                    -mu_fit(j, -1.15656e-02, 9.01101e-01, 7.32291e-03, 1.17007e01));
    // m == 3, l == 4, lp == 4
    return cplx(1 + mu_fit(j, -3.42425e-02, 2.59986e00, -2.12509e-02, 1.25368e01),
                mu_fit(j, -4.54823e-02, 9.25823e-01, 2.84355e-02, 1.14204e01));
}
// pySEOBNR eob/waveform/compute_hlms.py: compute_mixed_mode, with h_ellm0_nu, phi_ellm0, hdot_ellm0_nu and
// omega_ellm0 of auxiliary/mode_mixing/auxiliary_functions_modemixing.py
// The spheroidal (l, m, 0) attachment values from the spherical (l, m) and (m, m) ones.
struct MixIn {
    double h, hm, hd, hdm, om, omm, ph, phm;
};
struct MixOut {
    double h0, hd0, ph0, om0;
};
SEOB_HD MixOut mix_attach(int l, int m, double j, const MixIn& a) {
    const cplx mulm = mix_mu(m, l, m, j), mumm = mix_mu(m, m, m, j), mull = mix_mu(m, l, l, j);
    const double rho = cabs_(mulm) * a.hm / (a.h * cabs_(mumm));
    const double dphi = a.phm - a.ph - carg_(mulm) + carg_(mumm);
    const double F = sqrt((1 - rho * cos(dphi)) * (1 - rho * cos(dphi)) + rho * rho * sin(dphi) * sin(dphi));
    const double alpha = atan2(-rho * sin(dphi), 1 - rho * cos(dphi));
    const double rho_dot = cabs_(mulm) * (a.hdm / a.h - a.hm * a.hd / (a.h * a.h));
    const double dphi_dot = a.omm - a.om;
    const double F_dot = (rho * rho_dot + rho * sin(dphi) * dphi_dot - rho_dot * cos(dphi)) / F;
    const double alpha_dot = (rho * rho * dphi_dot - rho * cos(dphi) * dphi_dot - rho_dot * sin(dphi)) / (F * F);
    MixOut o;
    o.h0 = a.h * F / cabs_(mull);
    o.ph0 = a.ph + carg_(mull) + alpha;
    o.hd0 = (a.hd * F + a.h * F_dot) / cabs_(mull);
    o.om0 = a.om + alpha_dot;
    return o;
}

// pySEOBNR eob/fits/fits_Hamiltonian.py: NR_deltaT_NS and NR_deltaT
// NR_deltaT_NS + NR_deltaT of fits_Hamiltonian.py.
SEOB_HD double nr_delta_t(double nu, double ap, double am) {
    const double ns =
        pow(nu, -1.0 / 5 + 1.00513217e01 * nu)
        * (-5.96231800e01 + -1.05687385e03 * nu + -9.79317619e03 * nu * nu + 5.55652392e04 * nu * nu * nu);
    const double sp =
        pow(nu, -1.0 / 5 + 0 * nu)
        * (8.39238879807543 * am * am * ap - 16.9056858928167 * am * am * nu + 7.23410583477034 * am * am
           + 6.38975598319936 * am * ap * ap + 179.569824846781 * am * ap * nu - 40.6063653476775 * am * ap
           + 144.253395844761 * am * nu * nu - 90.1929138487509 * am * nu + 14.2203101910927 * am
           - 6.78913884987037 * ap * ap * ap * ap + 5.39962303470497 * ap * ap * ap - 132.224950777226 * ap * ap * nu
           + 49.8016443361381 * ap * ap + 384.201018794943 * ap * nu * nu - 141.253181790353 * ap * nu
           + 17.5710132409988 * ap);
    return ns + sp;
}

// ---------------------------------------------------------------- antisymmetric modes
// pySEOBNR eob/fits/antisymmetric_modes.py: PredictorSparseFits.predict
SEOB_HD double sparse_predict(int n, int dim, double intercept, const double* coef, const double* mean,
                              const unsigned char* pw, const double* X) {
    double s = intercept;
    for (int k = 0; k < n; ++k) {
        double p = 1.0;
        for (int v = 0; v < dim; ++v)
            for (int e = 0; e < pw[k * dim + v]; ++e) p *= X[v];
        s += coef[k] * (p - mean[k]);
    }
    return s;
}
#define SEOB_PREDICT(NAME, X)                                                                                          \
    sparse_predict(k_##NAME##_n, k_##NAME##_dim, k_##NAME##_intercept, k_##NAME##_coef, k_##NAME##_mean,               \
                   k_##NAME##_pow, X)

// pySEOBNR eob/waveform/compute_antisymmetric.py: compute_asymmetric_PN
// compute_asymmetric_PN for (2,2), (3,3), (4,4) (nlo22 on): out[k] of mode (k+2, k+2).
struct AsymProj {
    double Sigma_n, Sigma_l, S_n, S_l;
};
SEOB_HD void asym_pn(double v, double phi, double nu, double delta, const AsymProj& p, cplx* out) {
    const double prefac = -8.0 * nu * v * v / sqrt(5.0 / kPi), v2 = v * v, v3 = v2 * v, v4 = v2 * v2;
    const cplx lo22 = cplx(p.Sigma_l, p.Sigma_n) * (-v2 / 2.0);
    const cplx nlo22 = cplx(19.0 * delta * p.S_l + (5.0 - 43.0 * nu) * p.Sigma_l,
                            182.0 * delta * p.S_n + 14.0 * (7.0 - 20.0 * nu) * p.Sigma_n)
                       * (v4 / 84.0);
    out[0] = expi(-2.0 * phi) * (lo22 + nlo22) * prefac;
    const cplx lo33 = cplx(p.S_n + delta * p.Sigma_n, -(p.S_l + delta * p.Sigma_l)) * (-sqrt(10.0 / 21.0) * v3);
    out[1] = expi(-3.0 * phi) * lo33 * prefac;
    const cplx lo44 = cplx(delta * p.S_l + (1.0 - 3.0 * nu) * p.Sigma_l, delta * p.S_n + (1.0 - 3.0 * nu) * p.Sigma_n)
                      * (9.0 * sqrt(5.0 / 7.0) * v4 / 8.0);
    out[2] = expi(-4.0 * phi) * lo44 * prefac;
}

// ---------------------------------------------------------------- quaternions (w, x, y, z)
struct quat {
    double w, x, y, z;
};
SEOB_HD quat qmul(const quat& a, const quat& b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
SEOB_HD quat qconj(const quat& a) { return {a.w, -a.x, -a.y, -a.z}; }
// q v q^-1 for a unit quaternion
SEOB_HD vec3 qrot(const quat& q, const vec3& v) {
    const quat r = qmul(qmul(q, quat{0.0, v.x, v.y, v.z}), qconj(q));
    return {r.x, r.y, r.z};
}
// numpy-quaternion as_euler_angles / from_euler_angles: R = exp(alpha z/2) exp(beta y/2) exp(gamma z/2)
SEOB_HD void euler_from_quat(const quat& q, double* a, double* b, double* g) {
    const double n = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    const double t1 = atan2(q.z, q.w), t2 = atan2(-q.x, q.y);
    *a = t1 + t2;
    *b = 2.0 * acos(fmin(1.0, sqrt((q.w * q.w + q.z * q.z) / n)));
    *g = t1 - t2;
}
SEOB_HD quat quat_from_euler(double a, double b, double g) {
    const double cb = cos(0.5 * b), sb = sin(0.5 * b);
    return {cb * cos(0.5 * (a + g)), -sb * sin(0.5 * (a - g)), sb * cos(0.5 * (a - g)), cb * sin(0.5 * (a + g))};
}
// The rotation with matrix columns c0, c1, c2 (Shepperd's method).
SEOB_HD quat quat_from_columns(const vec3& c0, const vec3& c1, const vec3& c2) {
    const double m00 = c0.x, m10 = c0.y, m20 = c0.z, m01 = c1.x, m11 = c1.y, m21 = c1.z, m02 = c2.x, m12 = c2.y,
                 m22 = c2.z;
    const double tr = m00 + m11 + m22;
    quat q;
    if (tr >= m00 && tr >= m11 && tr >= m22) {
        const double s = 2.0 * sqrt(1.0 + tr);
        q = {0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s};
    } else if (m00 >= m11 && m00 >= m22) {
        const double s = 2.0 * sqrt(1.0 + m00 - m11 - m22);
        q = {(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s};
    } else if (m11 >= m22) {
        const double s = 2.0 * sqrt(1.0 + m11 - m00 - m22);
        q = {(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s};
    } else {
        const double s = 2.0 * sqrt(1.0 + m22 - m00 - m11);
        q = {(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s};
    }
    return q;
}
// pySEOBNR eob/utils/utils_precession_opt.py: SEOBBuildJframeVectors
// SEOBBuildJframeVectors
SEOB_HD void j_frame(const vec3& Jhat, vec3* e1, vec3* e2, vec3* e3) {
    const vec3 e3J = Jhat, ex{1.0, 0.0, 0.0}, ey{0.0, 1.0, 0.0};
    const double xd = Jhat.x, yd = Jhat.y, lam = 1.0 - fabs(xd);
    vec3 e1J;
    if (lam > 1e-4) {
        e1J = (ex - xd * e3J) * sqrt(1.0 - xd * xd);
    } else if (lam < 1e-5) {
        e1J = (ey - yd * e3J) * sqrt(1.0 - yd * yd);
    } else {
        const double wx = (lam - 1e-5) / (1e-4 - 1e-5), wy = 1.0 - wx;
        e1J = wx * (ex - xd * e3J) * sqrt(1.0 - xd * xd) + wy * (ey - yd * e3J) * sqrt(1.0 - yd * yd);
        e1J = e1J / norm3(e1J);
    }
    vec3 e2J = cross3(e3J, e1J);
    *e1 = e1J / norm3(e1J);
    *e2 = e2J / norm3(e2J);
    *e3 = e3J / norm3(e3J);
}
// pySEOBNR eob/utils/utils_precession_opt.py: minimal_quat
// The minimal-rotation quaternion from z to b (unit, J components) with the twist hg:
// sqrt(-b z) exp(z hg) of minimal_quat.
SEOB_HD quat j2p_quat(const vec3& b, double hg) {
    const double N = sqrt(2.0 * (1.0 + b.z));
    const quat r0{(1.0 + b.z) / N, -b.y / N, b.x / N, 0.0};
    return qmul(r0, quat{cos(hg), 0.0, 0.0, sin(hg)});
}

// pySEOBNR eob/utils/utils_precession_opt.py: custom_swsh
// custom_swsh(beta, alpha): -2Y_lm for the 12 (l, +-m) of the symmetric modes, order k, then -m.
SEOB_HD void swsh12(double beta, double alpha, cplx* Y) {
    const double c = cos(0.5 * beta), s = sin(0.5 * beta), c2 = c * c, s2 = s * s, c3 = c2 * c, s3 = s2 * s,
                 c4 = c3 * c, s4 = s3 * s, c5 = c4 * c, s5 = s4 * s, c6 = c5 * c, s6 = s5 * s;
    const cplx e1 = expi(alpha), e2 = e1 * e1, e3 = e2 * e1, e4 = e3 * e1;
    const cplx i1 = conj(e1), i2 = conj(e2), i3 = conj(e3), i4 = conj(e4);
    const double s5p = sqrt(5.0 / kPi), s7 = sqrt(7.0 / kPi), s105 = sqrt(10.5 / kPi), s35 = sqrt(3.5 / kPi);
    Y[0] = e2 * (0.5 * s5p * c4);                                  // (2,2)
    Y[1] = e1 * (s5p * c3 * s);                                    // (2,1)
    Y[2] = e3 * (-s105 * c5 * s);                                  // (3,3)
    Y[3] = e2 * (0.25 * s7 * c4 * (6.0 * (c2 - s2) - 4.0));        // (3,2)
    Y[4] = e4 * (3.0 * s7 * c6 * s2);                              // (4,4)
    Y[5] = e3 * (-0.75 * s35 * c5 * s * (8.0 * (c2 - s2) - 4.0));  // (4,3)
    Y[6] = i2 * (0.5 * s5p * s4);                                  // (2,-2)
    Y[7] = i1 * (s5p * s3 * c);                                    // (2,-1)
    Y[8] = i3 * (s105 * s5 * c);                                   // (3,-3)
    Y[9] = i2 * (0.25 * s7 * s4 * (6.0 * (c2 - s2) + 4.0));        // (3,-2)
    Y[10] = i4 * (3.0 * s7 * s6 * c2);                             // (4,-4)
    Y[11] = i3 * (0.75 * s35 * s5 * c * (8.0 * (c2 - s2) + 4.0));  // (4,-3)
}

}  // namespace gwsl::seobnr
