// Factorised-resummed amplitudes of SEOBNRv5: the energy flux of the evolution (l <= 8) and
// the inspiral modes.
//
// The PN coefficients of rho_lm, f_lm and delta_lm are polynomials in (chiS, chiA) whose
// coefficients depend on (nu, dm) only. gen/flux_tables.inc lists them; flux_table_build turns
// them into one sparse table per row, sorted by mode. During the evolution only chiS and chiA
// change, so a mode is a walk over its own table entries: every lane runs the same code on its
// own mode (flux: lane = mode, 35 modes on one warp).
#pragma once

#include "waveforms/seobnr/common.cuh"

namespace gwsl::seobnr {

struct FluxEntry {
    int aid, l, m, j, k, part;  // array (0 rho, 1 rho_log, 2 f, 3 f_vh, 4 delta, 5 delta_vh)
    double val;
};

#include "waveforms/seobnr/gen/flux_tables.inc"

constexpr int kFluxModes = 35;                  // l = 2..8, m = 1..l
constexpr int kFluxCap = kFluxEntriesMax + 32;  // plus the GSF terms
SEOB_HD int mode_index(int l, int m) { return l * (l - 1) / 2 - 1 + (m - 1); }

// One row's table. code = aid | j << 4 | k << 8 | part << 13.
struct FluxTable {
    int start[kFluxModes + 1];
    uint16_t code[kFluxCap];
    double val[kFluxCap];
    double prefix_re[kFluxModes], prefix_im[kFluxModes], prefix_abs[kFluxModes];
    double f_special[kFluxModes];  // f_lm v^power terms of compute_special_coeffs (modes only)
    int special_power[kFluxModes];
    double nu;
    int equal_mass;  // |nu - 1/4| < 1e-14: odd-m rho is f alone
};

// pySEOBNR eob/waveform/waveform.pyx: ylms
SEOB_CONST double kYlm[9][9] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {0.0, 0.3454941494713355, 0.0, 0.3231801841141506, 4.055554344078009e-17, 0.32028164857621516,
     8.000317029649286e-17, 0.31937046138540076, 1.1920022960993937e-16},
    {0.0, 0.0, 0.3862742020231896, 0.0, 0.33452327177864466, 4.447491653287784e-17, 0.32569524293385776,
     8.531070568407408e-17, 0.32254835519288305},
    {0.0, 0.0, 0.0, 0.4172238236327842, 0.0, 0.34594371914684025, 4.8749755603568385e-17, 0.331899519333737,
     9.130149959227967e-17},
    {0.0, 0.0, 0.0, 0.0, 0.4425326924449826, 0.0, 0.3567812628539981, 5.310595586255289e-17, 0.3382915688890245},
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.46413220344085826, 0.0, 0.3669287245764378, 5.745136532071183e-17},
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.48308411358006625, 0.0, 0.3764161087284946},
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5000395635705508, 0.0},
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5154289843972844}};

SEOB_CONST int kModeL[kFluxModes] = {2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6,
                                     6, 6, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8};
SEOB_CONST int kModeM[kFluxModes] = {1, 2, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 4, 5, 1, 2, 3, 4,
                                     5, 6, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 8};
SEOB_CONST double kLogM[9] = {0.0,
                              0.0,
                              0.69314718055994530942,
                              1.0986122886681098,
                              1.3862943611198906,
                              1.6094379124341003,
                              1.791759469228055,
                              1.9459101090932196,
                              2.0794415416798357};
SEOB_CONST double kInvFact2[9] = {
    1.0, 1.0, 0.25, 1.0 / 36.0, 1.0 / 576.0, 1.0 / 14400.0, 1.0 / 518400.0, 1.0 / 25401600.0, 1.0 / 1625702400.0};

SEOB_HD double factorial(int n) {
    double f = 1.0;
    for (int i = 2; i <= n; ++i) f *= i;
    return f;
}
SEOB_HD double factorial2(int n) {
    double f = 1.0;
    for (int i = n; i > 1; i -= 2) f *= i;
    return f;
}

// pySEOBNR eob/waveform/waveform.pyx: calculate_multipole_prefix
// calculate_multipole_prefix of pySEOBNR (Newtonian multipole prefactor).
SEOB_HD cplx multipole_prefix(double m1, double m2, int l, int m) {
    const double M = m1 + m2, x1 = m1 / M, x2 = m2 / M, eta = m1 * m2 / (M * M);
    const int eps = (l + m) % 2;
    const int sign = (m % 2 == 0) ? 1 : -1;
    double c;
    if (m1 != m2 || sign == 1) {
        // (whole powers by products: the library's pow was 80 calls a row of the set-up, half its double precision)
        double p1 = 1.0, p2 = 1.0;
        for (int i = 0; i < l + eps - 1; ++i) {
            p1 *= x1;
            p2 *= x2;
        }
        c = p2 + sign * p1;
    } else {
        c = (l == 2 || l == 3) ? -1.0 : ((l == 4 || l == 5) ? -0.5 : 0.0);
    }
    // (i m)^l
    cplx n(1.0, 0.0);
    for (int i = 0; i < l; ++i) n = n * cplx(0.0, (double)m);
    if (eps == 0) {
        n = n * (8.0 * kPi / factorial2(2 * l + 1)) * sqrt((double)((l + 1) * (l + 2)) / (l * (l - 1)));
    } else {
        double mult2 = (double)((2 * l + 1) * (l + 2) * (l * l - m * m));
        mult2 /= (double)((2 * l - 1) * (l + 1) * l * (l - 1));
        n = -n;
        n = n * cplx(0.0, 16.0 * kPi / factorial2(2 * l + 1)) * sqrt(mult2);
    }
    return n * (eta * c);
}

// pySEOBNR eob/fits/GSF_fits.py: GSF_amplitude_fits
// GSF amplitude terms of pySEOBNR (GSF_fits.GSF_amplitude_fits), added to rho as in
// compute_rholm_single. Each is (l, m, j, log?, value / nu).
SEOB_HD void gsf_terms(double nu, int* l, int* m, int* j, int* lg, double* val) {
    const double c[21] = {21.2,
                          -411.0,
                          12.0,
                          -215.0,
                          1.65,
                          26.5,
                          80.0,
                          -3.56,
                          15.6,
                          -216.0,
                          -2.61,
                          1.25,
                          -35.7,
                          0.333,
                          -6.5,
                          (98.0 - (1312549797426453052.0 / 176264081083715625.0) / nu),
                          (18778864.0 / 12629925.0) / nu,
                          -0.654,
                          -3.69,
                          18.5 - (2465107182496333.0 / 460490801971200.0) / nu,
                          (174381.0 / 67760.0) / nu};
    const int L[21] = {2, 2, 3, 3, 2, 2, 2, 4, 4, 4, 5, 5, 5, 3, 3, 3, 3, 4, 4, 4, 4};
    const int Mm[21] = {2, 2, 3, 3, 1, 1, 1, 4, 4, 4, 5, 5, 5, 2, 2, 2, 2, 3, 3, 3, 3};
    const int J[21] = {8, 10, 8, 10, 6, 8, 10, 6, 8, 10, 4, 6, 8, 6, 8, 10, 10, 4, 6, 8, 8};
    const int LG[21] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int i = 0; i < 21; ++i) {
        l[i] = L[i];
        m[i] = Mm[i];
        j[i] = J[i];
        lg[i] = LG[i];
        val[i] = nu * c[i];
    }
}

// What a table has besides its entries: the prefixes of the modes, no special coefficients yet, and the mass ratio.
SEOB_HD void flux_table_head(double m1, double m2, FluxTable& t) {
    const double M = m1 + m2, nu = m1 * m2 / (M * M);
    for (int l = 2; l <= 8; ++l)
        for (int m = 1; m <= l; ++m) {
            const cplx p = multipole_prefix(m1 / M, m2 / M, l, m);
            const int i = mode_index(l, m);
            t.prefix_re[i] = p.re;
            t.prefix_im[i] = p.im;
            t.prefix_abs[i] = cabs_(p);
            t.f_special[i] = 0.0;
            t.special_power[i] = 0;
        }
    t.nu = nu;
    t.equal_mass = fabs(nu - 0.25) < 1e-14;
}
// The entries of a row with unequal masses and the 21 terms after them, in their order, to a place for entries
// (flux_entries_dm). Returns their count.
template <class Entries>
SEOB_HD int flux_entries_unequal(double nu, double dm, Entries entries) {
    int n = flux_entries_dm(nu, dm, entries);
    int gl[21], gm[21], gj[21], glg[21];
    double gv[21];
    gsf_terms(nu, gl, gm, gj, glg, gv);
    for (int i = 0; i < 21; ++i) entries[n++] = FluxEntry{glg[i] ? 1 : 0, gl[i], gm[i], gj[i], 0, 0, gv[i]};
    return n;
}
// Build the table of one row (one thread). scratch holds kFluxCap entries.
SEOB_HD SEOB_BIG void flux_table_build(double m1, double m2, FluxTable& t, FluxEntry* scratch) {
    const double M = m1 + m2, nu = m1 * m2 / (M * M), dm = (m1 - m2) / M;
    int n;
    if (dm * dm != 0.0) {
        n = flux_entries_unequal(nu, dm, scratch);
    } else {
        n = flux_entries_equal(nu, dm, scratch);
        int gl[21], gm[21], gj[21], glg[21];
        double gv[21];
        gsf_terms(nu, gl, gm, gj, glg, gv);
        for (int i = 0; i < 21; ++i) scratch[n++] = FluxEntry{glg[i] ? 1 : 0, gl[i], gm[i], gj[i], 0, 0, gv[i]};
    }
    int count[kFluxModes] = {0};
    for (int i = 0; i < n; ++i)
        if (scratch[i].l <= 8 && scratch[i].val != 0.0) count[mode_index(scratch[i].l, scratch[i].m)]++;
    t.start[0] = 0;
    for (int i = 0; i < kFluxModes; ++i) t.start[i + 1] = t.start[i] + count[i];
    int fill[kFluxModes];
    for (int i = 0; i < kFluxModes; ++i) fill[i] = t.start[i];
    for (int i = 0; i < n; ++i) {
        const FluxEntry& e = scratch[i];
        if (e.l > 8 || e.val == 0.0) continue;
        const int at = fill[mode_index(e.l, e.m)]++;
        t.code[at] = (uint16_t)(e.aid | (e.j << 4) | (e.k << 8) | (e.part << 13));
        t.val[at] = e.val;
    }
    flux_table_head(m1, m2, t);
}

template <class Real>
SEOB_HD void spin_monomials(Real chiS, Real chiA, Real* mono) {
    Real s[5] = {1, chiS, chiS * chiS, chiS * chiS * chiS, chiS * chiS * chiS * chiS};
    Real a[5] = {1, chiA, chiA * chiA, chiA * chiA * chiA, chiA * chiA * chiA * chiA};
    for (int i = 0; i < kMono; ++i) mono[i] = s[kMonoS[i]] * a[kMonoA[i]];
}

// The powers of the mode tables without an indexed array. A thread of a mode kernel has its powers
// of v and its spin monomials in an array of its stack, and the tables index them: with every
// thread of an SM doing so, the stacks do not fit the caches and each term waits for memory.
// Here a power comes from a few powers of its base, which stay in registers, and the exponents of
// a monomial come from two constants (4 bits a monomial, as kMonoS and kMonoA). A power is chosen among them, with
// one product at most: a term of a table had twelve float64 products for its powers, the slow pipe of a consumer
// GPU (a fifth of the float64 work of the nodes), and has four now. The values are the same to the last bit.
// Real: double, or Single for the modes of a result that is single precision (the envelopes of the bins in time).
template <class Real>
struct RegPowOf {
    Real z, z2, z3, z4, z8, z12;
};
using RegPow = RegPowOf<double>;
template <class Real>
SEOB_HD RegPowOf<Real> reg_pow(Real z) {
    const Real z2 = z * z, z4 = z2 * z2, z8 = z4 * z4;
    return {z, z2, z * z2, z4, z8, z4 * z8};
}
template <class Real>
SEOB_HD Real reg_pow_at(const RegPowOf<Real>& p, int n) {  // z^n, 0 <= n < 16
    const int low = n & 3, high = n >> 2;
    return (low == 0   ? Real(1.0)
            : low == 1 ? p.z
            : low == 2 ? p.z2
                       : p.z3)
           * (high == 0   ? Real(1.0)
              : high == 1 ? p.z4
              : high == 2 ? p.z8
                          : p.z12);
}
template <class Real>
SEOB_HD Real reg_small_at(const RegPowOf<Real>& p, int n) {  // z^n, 0 <= n <= 4: no product
    return n == 0 ? Real(1.0) : n == 1 ? p.z : n == 2 ? p.z2 : n == 3 ? p.z3 : p.z4;
}
template <class Real>
SEOB_HD Real reg_mono(const RegPowOf<Real>& s, const RegPowOf<Real>& a, int k) {  // chiS^kMonoS[k] chiA^kMonoA[k]
    constexpr unsigned long long kS = 0x432103210210100ULL, kA = 0x012340123012010ULL;
    return reg_small_at(s, (int)((kS >> (4 * k)) & 15)) * reg_small_at(a, (int)((kA >> (4 * k)) & 15));
}

// pySEOBNR eob/waveform/waveform.pyx: compute_rholm_single
// rho_lm (with f_lm for odd m) of mode (l, m) at v, vh: compute_rholm_single. vs[1] = v,
// mono[1] = chiA, mono[2] = chiS (the function reads only these entries of the arrays).
// with_special adds the special coefficient of the mode (modes only, not the flux).
SEOB_HD SEOB_BIG cplx rho_lm(const FluxTable& t, int l, int m, const double* vs, double vh, const double* mono,
                             bool with_special) {
    const int mi = mode_index(l, m);
    const RegPow pv = reg_pow(vs[1]), ps = reg_pow(mono[2]), pa = reg_pow(mono[1]);
    const double eulerlog = kEulerGamma + log(2.0 * m * pv.z);
    const double vh3 = vh * vh * vh, vh6 = vh3 * vh3;
    double rho = 1.0, fre = 0.0, fim = 0.0;
    for (int e = t.start[mi]; e < t.start[mi + 1]; ++e) {
        const int code = t.code[e], aid = code & 15, j = (code >> 4) & 15, k = (code >> 8) & 31, part = code >> 13;
        if (aid > 3 || (j == 0 && aid < 3)) continue;  // rho and f sums start at v^1
        const double term = t.val[e] * reg_mono(ps, pa, k);
        const double tv = term * reg_pow_at(pv, j);
        if (aid == 0) {
            rho += tv;
        } else if (aid == 1) {
            rho += tv * eulerlog;
        } else if (aid == 2) {
            if (m % 2) (part ? fim : fre) += tv;
        } else if (j != 0) {  // (3,3): i vh^6 f_vh
            const double x = term * vh6;
            if (part) fre -= x;
            else fim += x;
        }
    }
    if (with_special && t.special_power[mi]) fre += t.f_special[mi] * reg_pow_at(pv, t.special_power[mi]);
    const double rl = reg_pow_at(reg_pow(rho), l);
    if (t.equal_mass && (m % 2)) return {fre, fim};
    return {rl + fre, fim};
}

// pySEOBNR eob/waveform/waveform.pyx: compute_deltalm_single
// delta_lm of mode (l, m): compute_deltalm_single (complex). vs[1] = v, vhs[1] = vh, mono as rho_lm.
SEOB_HD SEOB_BIG cplx delta_lm(const FluxTable& t, int l, int m, const double* vs, const double* vhs,
                               const double* mono) {
    const int mi = mode_index(l, m);
    const RegPow pv = reg_pow(vs[1]), ph = reg_pow(vhs[1]), ps = reg_pow(mono[2]), pa = reg_pow(mono[1]);
    cplx d;
    for (int e = t.start[mi]; e < t.start[mi + 1]; ++e) {
        const int code = t.code[e], aid = code & 15, j = (code >> 4) & 15, k = (code >> 8) & 31, part = code >> 13;
        if (aid < 4) continue;
        const double x = t.val[e] * reg_mono(ps, pa, k) * reg_pow_at(aid == 4 ? pv : ph, j);
        if (part) d.im += x;
        else d.re += x;
    }
    return d;
}

// pySEOBNR eob/waveform/waveform.pyx: compute_flux, with compute_tail and EOBFluxCalculateNewtonianMultipoleAbs
// |h_lm|^2 of one flux term without transcendental calls: the caller provides v^j, the powers
// of x = v_phi^2, log(2 v), E = exp(-4 pi Hreal omega), (Hreal omega)^2 and the two sources.
// |T_lm|^2 = 4 pi k / (1 - exp(-4 pi k)) prod_{j=1..l} (4 k^2 + j^2) / (l!)^2 with k = m Hreal omega.
SEOB_HD double flux_term(const FluxTable& t, int l, int m, const double* vs, double vh, const double* mono,
                         const double* xpow, double log2v, double Epow_m, double a, double a2, double heff,
                         double src2) {
    const int mi = mode_index(l, m), eps = (l + m) % 2;
    // rho_lm with eulerlog = gamma + log(2 m v)
    const double eulerlog = kEulerGamma + log2v + kLogM[m];
    double rho = 1.0, fre = 0.0, fim = 0.0;
    for (int e = t.start[mi]; e < t.start[mi + 1]; ++e) {
        const int code = t.code[e], aid = code & 15, j = (code >> 4) & 15, k = (code >> 8) & 31, part = code >> 13;
        if (aid >= 4 || (j == 0 && aid < 4)) continue;
        const double term = t.val[e] * mono[k];
        if (aid == 0) rho += term * vs[j];
        else if (aid == 1) rho += term * eulerlog * vs[j];
        else if (aid == 2) {
            if (m & 1) (part ? fim : fre) += term * vs[j];
        } else {
            const double vh3 = vh * vh * vh, x = term * vh3 * vh3;
            if (part) fre -= x;
            else fim += x;
        }
    }
    double rl = rho;
    for (int i = 1; i < l; ++i) rl *= rho;
    const double re = (t.equal_mass && (m & 1)) ? fre : rl + fre;
    const double rho2 = re * re + fim * fim;
    const double k = m * a, k2 = m * m * a2;
    double prod = 1.0;
    for (int j = 1; j <= l; ++j) prod *= 4.0 * k2 + j * j;
    const double T2 = 4.0 * kPi * k / (1.0 - Epow_m) * prod * kInvFact2[l];
    const double hN2 = t.prefix_abs[mi] * t.prefix_abs[mi] * xpow[l + eps] * kYlm[m][l - eps] * kYlm[m][l - eps];
    const double S = eps ? src2 : heff;
    return (double)(m * m) * T2 * S * S * hN2 * rho2;
}

// Everything a flux evaluation shares between its terms, in the real type of the evaluation: the flux is a sum of
// smooth terms of one sign, so single precision gives it to a few parts in ten million.
template <class Real>
struct FluxSharedOf {
    Real vs[11], vh, mono[kMono], xpow[10], log2v, Em[9], tail[9], a, a2, heff, src2, omega2;
};
using FluxShared = FluxSharedOf<double>;
// Table: FluxTable, or a struct with its nu (the orbit keeps the few values that it reads of the
// table of a row in shared memory).
// binding: the energy nu H less one. The energy is close to one and its difference from one is what the source
// needs, so the caller passes the difference (which single precision then holds in full).
template <class Table, class Real>
SEOB_HD FluxSharedOf<Real> flux_shared(const Table& t, Real omega, Real omega_circ, Real binding, Real pphi, Real chiS,
                                       Real chiA) {
    FluxSharedOf<Real> f;
    const Real v = cbrt(omega), Hreal = 1 + binding;
    f.vh = cbrt(Hreal * omega);
    f.vs[0] = 1;
    for (int j = 1; j < 11; ++j) f.vs[j] = f.vs[j - 1] * v;
    spin_monomials(chiS, chiA, f.mono);
    const Real c = cbrt(omega_circ), vphi = omega / (c * c), x = vphi * vphi;  // x^((l+eps)/2) = vphi^(l+eps)
    f.xpow[0] = 1;
    for (int i = 1; i < 10; ++i) f.xpow[i] = f.xpow[i - 1] * x;  // xpow[n] = vphi^(2n): |hN|^2 needs vphi^(2(l+eps))
    f.log2v = log(2 * v);
    f.a = Hreal * omega;
    f.a2 = f.a * f.a;
    // E = exp(-4 pi a) and tail[m] = 1 - E^m, without the cancellation of a small a: 1 - E from expm1, then
    // 1 - E^m = (1 - E)(1 + E + .. + E^(m-1))
    const Real less = -expm1((Real)(-4.0 * kPi) * f.a), E = 1 - less;
    f.Em[0] = 1;
    f.tail[0] = 0;
    Real series = 0;
    for (int m = 1; m < 9; ++m) {
        series += f.Em[m - 1];
        f.Em[m] = f.Em[m - 1] * E;
        f.tail[m] = less * series;
    }
    f.heff = binding * (binding + 2) / (2 * (Real)t.nu) + 1;  // (H^2 - 1) / (2 nu) + 1
    f.src2 = v * pphi;
    f.omega2 = omega * omega;
    return f;
}

// The same flux on one thread (post-adiabatic stage: thread = radial node).
SEOB_HD SEOB_BIG double flux_thread(const FluxTable& t, double omega, double omega_circ, double Hreal, double pphi,
                                    double chiS, double chiA) {
    const FluxShared f = flux_shared(t, omega, omega_circ, Hreal - 1.0, pphi, chiS, chiA);
    double sum = 0.0;
    for (int mi = 0; mi < kFluxModes; ++mi) {
        const int l = kModeL[mi], m = kModeM[mi];
        sum += flux_term(t, l, m, f.vs, f.vh, f.mono, f.xpow, f.log2v, f.Em[m], f.a, f.a2, f.heff, f.src2);
    }
    return sum * f.omega2 / (8.0 * kPi);
}

// pySEOBNR eob/waveform/waveform.pyx: RR_force
// Radiation-reaction force (F_r, F_phi) of RR_force: flux of nu H, divided by nu.
struct RRForce {
    double Fr, Fphi;
};
SEOB_HD RRForce rr_from_flux(double flux_over_nu, double omega, double prst, double pphi) {
    const double f = flux_over_nu / omega;
    return {-prst / pphi * f, -f};
}

}  // namespace gwsl::seobnr
