// Generated from gen/flux_tables.inc (the entries of flux_entries_dm in their order, then the 21 of gsf_terms):
// pySEOBNR 0.3.5 eob/waveform/waveform.pyx, compute_rholm_single and compute_deltalm_single term by term.
//
// The sums of rho_lm and delta_lm (eob_flux.cuh) for the six modes of the waveform, of a row with unequal masses:
// the same terms in the same order, read from the amplitudes of the row (coeff: the values of its flux table before
// the table is packed) and not decoded from the packed table. pv, ph, ps, pa: the powers of v, of v_h, of chi_S and
// of chi_A. rho starts at 1, the other sums at 0.
// (By hand, 2026-12-15: a function for each mode, chosen by ModeIs, with the real type of its sums a parameter:
// double, or Single with the amplitudes of the row in single precision. The terms are as they were generated.)
template <int K>
struct ModeIs {};

template <class Amp, class Real, class Cplx>
SEOB_DEV void mode_sums(ModeIs<0>, const Amp* coeff, const RegPowOf<Real>& pv, const RegPowOf<Real>& ph,
                        const RegPowOf<Real>& ps, const RegPowOf<Real>& pa, Real eulerlog, Real vh6, Real& rho, Real& fre,
                        Real& fim, Cplx& d) {  // (2, 2)
  rho += coeff[9] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 2);
  rho += coeff[10] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 3);
  rho += coeff[11] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 3);
  rho += coeff[12] * reg_mono(ps, pa, 5) * reg_pow_at(pv, 4);
  rho += coeff[13] * reg_mono(ps, pa, 4) * reg_pow_at(pv, 4);
  rho += coeff[14] * reg_mono(ps, pa, 3) * reg_pow_at(pv, 4);
  rho += coeff[15] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 4);
  rho += coeff[16] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 5);
  rho += coeff[17] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 5);
  rho += coeff[18] * reg_mono(ps, pa, 5) * reg_pow_at(pv, 6);
  rho += coeff[19] * reg_mono(ps, pa, 4) * reg_pow_at(pv, 6);
  rho += coeff[20] * reg_mono(ps, pa, 3) * reg_pow_at(pv, 6);
  rho += coeff[21] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6);
  rho += coeff[22] * reg_mono(ps, pa, 9) * reg_pow_at(pv, 7);
  rho += coeff[23] * reg_mono(ps, pa, 8) * reg_pow_at(pv, 7);
  rho += coeff[24] * reg_mono(ps, pa, 7) * reg_pow_at(pv, 7);
  rho += coeff[25] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 7);
  rho += coeff[26] * reg_mono(ps, pa, 6) * reg_pow_at(pv, 7);
  rho += coeff[27] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 7);
  rho += coeff[28] * reg_mono(ps, pa, 14) * reg_pow_at(pv, 8);
  rho += coeff[29] * reg_mono(ps, pa, 13) * reg_pow_at(pv, 8);
  rho += coeff[30] * reg_mono(ps, pa, 12) * reg_pow_at(pv, 8);
  rho += coeff[31] * reg_mono(ps, pa, 5) * reg_pow_at(pv, 8);
  rho += coeff[32] * reg_mono(ps, pa, 11) * reg_pow_at(pv, 8);
  rho += coeff[33] * reg_mono(ps, pa, 4) * reg_pow_at(pv, 8);
  rho += coeff[34] * reg_mono(ps, pa, 10) * reg_pow_at(pv, 8);
  rho += coeff[35] * reg_mono(ps, pa, 3) * reg_pow_at(pv, 8);
  rho += coeff[36] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8);
  rho += coeff[37] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10);
  rho += coeff[157] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6) * eulerlog;
  rho += coeff[158] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8) * eulerlog;
  rho += coeff[159] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10) * eulerlog;
  d.re += coeff[221] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 5);
  d.re += coeff[222] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6);
  d.re += coeff[223] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8);
  d.re += coeff[230] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 3);
  d.re += coeff[231] * reg_mono(ps, pa, 2) * reg_pow_at(ph, 6);
  d.re += coeff[232] * reg_mono(ps, pa, 1) * reg_pow_at(ph, 6);
  d.re += coeff[233] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 6);
  d.re += coeff[234] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 9);
  rho += coeff[276] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8);
  rho += coeff[277] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10);
}

template <class Amp, class Real, class Cplx>
SEOB_DEV void mode_sums(ModeIs<1>, const Amp* coeff, const RegPowOf<Real>& pv, const RegPowOf<Real>& ph,
                        const RegPowOf<Real>& ps, const RegPowOf<Real>& pa, Real eulerlog, Real vh6, Real& rho, Real& fre,
                        Real& fim, Cplx& d) {  // (2, 1)
  rho += coeff[0] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 1);
  rho += coeff[1] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 2);
  rho += coeff[2] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 3);
  rho += coeff[3] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 4);
  rho += coeff[4] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 5);
  rho += coeff[5] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6);
  rho += coeff[6] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 7);
  rho += coeff[7] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8);
  rho += coeff[8] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10);
  rho += coeff[153] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6) * eulerlog;
  rho += coeff[154] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 7) * eulerlog;
  rho += coeff[155] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8) * eulerlog;
  rho += coeff[156] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10) * eulerlog;
  fre += coeff[176] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 1);
  fre += coeff[177] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 1);
  fre += coeff[178] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 3);
  fre += coeff[179] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 3);
  fre += coeff[180] * reg_mono(ps, pa, 5) * reg_pow_at(pv, 4);
  fre += coeff[181] * reg_mono(ps, pa, 4) * reg_pow_at(pv, 4);
  fre += coeff[182] * reg_mono(ps, pa, 3) * reg_pow_at(pv, 4);
  fre += coeff[183] * reg_mono(ps, pa, 9) * reg_pow_at(pv, 5);
  fre += coeff[184] * reg_mono(ps, pa, 8) * reg_pow_at(pv, 5);
  fre += coeff[185] * reg_mono(ps, pa, 7) * reg_pow_at(pv, 5);
  fre += coeff[186] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 5);
  fre += coeff[187] * reg_mono(ps, pa, 6) * reg_pow_at(pv, 5);
  fre += coeff[188] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 5);
  fre += coeff[189] * reg_mono(ps, pa, 5) * reg_pow_at(pv, 6);
  fre += coeff[190] * reg_mono(ps, pa, 4) * reg_pow_at(pv, 6);
  fre += coeff[191] * reg_mono(ps, pa, 3) * reg_pow_at(pv, 6);
  d.re += coeff[220] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 5);
  d.re += coeff[226] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 3);
  d.re += coeff[227] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 6);
  d.re += coeff[228] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 7);
  d.re += coeff[229] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 9);
  rho += coeff[280] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6);
  rho += coeff[281] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8);
  rho += coeff[282] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10);
}

template <class Amp, class Real, class Cplx>
SEOB_DEV void mode_sums(ModeIs<2>, const Amp* coeff, const RegPowOf<Real>& pv, const RegPowOf<Real>& ph,
                        const RegPowOf<Real>& ps, const RegPowOf<Real>& pa, Real eulerlog, Real vh6, Real& rho, Real& fre,
                        Real& fim, Cplx& d) {  // (3, 3)
  rho += coeff[62] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 2);
  rho += coeff[63] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 3);
  rho += coeff[64] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 4);
  rho += coeff[65] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 5);
  rho += coeff[66] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6);
  rho += coeff[67] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 7);
  rho += coeff[68] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8);
  rho += coeff[69] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10);
  rho += coeff[164] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6) * eulerlog;
  rho += coeff[165] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8) * eulerlog;
  rho += coeff[166] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10) * eulerlog;
  fre += coeff[194] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 3);
  fre += coeff[195] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 3);
  fre += coeff[196] * reg_mono(ps, pa, 5) * reg_pow_at(pv, 4);
  fre += coeff[197] * reg_mono(ps, pa, 4) * reg_pow_at(pv, 4);
  fre += coeff[198] * reg_mono(ps, pa, 3) * reg_pow_at(pv, 4);
  fre += coeff[199] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 5);
  fre += coeff[200] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 5);
  fre += coeff[201] * reg_mono(ps, pa, 5) * reg_pow_at(pv, 6);
  fre += coeff[202] * reg_mono(ps, pa, 4) * reg_pow_at(pv, 6);
  fre += coeff[203] * reg_mono(ps, pa, 3) * reg_pow_at(pv, 6);
  fim += coeff[218] * reg_mono(ps, pa, 2) * vh6;
  fim += coeff[219] * reg_mono(ps, pa, 1) * vh6;
  d.re += coeff[225] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 5);
  d.re += coeff[243] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 3);
  d.re += coeff[244] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 6);
  d.re += coeff[245] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 9);
  rho += coeff[278] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8);
  rho += coeff[279] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10);
}

template <class Amp, class Real, class Cplx>
SEOB_DEV void mode_sums(ModeIs<3>, const Amp* coeff, const RegPowOf<Real>& pv, const RegPowOf<Real>& ph,
                        const RegPowOf<Real>& ps, const RegPowOf<Real>& pa, Real eulerlog, Real vh6, Real& rho, Real& fre,
                        Real& fim, Cplx& d) {  // (3, 2)
  rho += coeff[45] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 1);
  rho += coeff[46] * reg_mono(ps, pa, 5) * reg_pow_at(pv, 2);
  rho += coeff[47] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 2);
  rho += coeff[48] * reg_mono(ps, pa, 9) * reg_pow_at(pv, 3);
  rho += coeff[49] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 3);
  rho += coeff[50] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 3);
  rho += coeff[51] * reg_mono(ps, pa, 5) * reg_pow_at(pv, 4);
  rho += coeff[52] * reg_mono(ps, pa, 4) * reg_pow_at(pv, 4);
  rho += coeff[53] * reg_mono(ps, pa, 3) * reg_pow_at(pv, 4);
  rho += coeff[54] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 4);
  rho += coeff[55] * reg_mono(ps, pa, 9) * reg_pow_at(pv, 5);
  rho += coeff[56] * reg_mono(ps, pa, 8) * reg_pow_at(pv, 5);
  rho += coeff[57] * reg_mono(ps, pa, 7) * reg_pow_at(pv, 5);
  rho += coeff[58] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 5);
  rho += coeff[59] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 5);
  rho += coeff[60] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6);
  rho += coeff[61] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8);
  rho += coeff[162] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6) * eulerlog;
  rho += coeff[163] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8) * eulerlog;
  d.re += coeff[239] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 3);
  d.re += coeff[240] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 4);
  d.re += coeff[241] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 6);
  d.re += coeff[242] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 9);
  rho += coeff[289] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6);
  rho += coeff[290] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8);
  rho += coeff[291] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10);
  rho += coeff[292] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10) * eulerlog;
}

template <class Amp, class Real, class Cplx>
SEOB_DEV void mode_sums(ModeIs<4>, const Amp* coeff, const RegPowOf<Real>& pv, const RegPowOf<Real>& ph,
                        const RegPowOf<Real>& ps, const RegPowOf<Real>& pa, Real eulerlog, Real vh6, Real& rho, Real& fre,
                        Real& fim, Cplx& d) {  // (4, 4)
  rho += coeff[86] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 2);
  rho += coeff[87] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 3);
  rho += coeff[88] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 3);
  rho += coeff[89] * reg_mono(ps, pa, 5) * reg_pow_at(pv, 4);
  rho += coeff[90] * reg_mono(ps, pa, 4) * reg_pow_at(pv, 4);
  rho += coeff[91] * reg_mono(ps, pa, 3) * reg_pow_at(pv, 4);
  rho += coeff[92] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 4);
  rho += coeff[93] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 5);
  rho += coeff[94] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 5);
  rho += coeff[95] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6);
  rho += coeff[96] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8);
  rho += coeff[97] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10);
  rho += coeff[170] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6) * eulerlog;
  rho += coeff[171] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8) * eulerlog;
  rho += coeff[172] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10) * eulerlog;
  d.re += coeff[254] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 3);
  d.re += coeff[255] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 6);
  d.re += coeff[256] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 9);
  rho += coeff[283] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6);
  rho += coeff[284] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8);
  rho += coeff[285] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 10);
}

template <class Amp, class Real, class Cplx>
SEOB_DEV void mode_sums(ModeIs<5>, const Amp* coeff, const RegPowOf<Real>& pv, const RegPowOf<Real>& ph,
                        const RegPowOf<Real>& ps, const RegPowOf<Real>& pa, Real eulerlog, Real vh6, Real& rho, Real& fre,
                        Real& fim, Cplx& d) {  // (4, 3)
  rho += coeff[81] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 1);
  rho += coeff[82] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 2);
  rho += coeff[83] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 4);
  rho += coeff[84] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 5);
  rho += coeff[85] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6);
  rho += coeff[169] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6) * eulerlog;
  fre += coeff[206] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 1);
  fre += coeff[207] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 1);
  fre += coeff[208] * reg_mono(ps, pa, 2) * reg_pow_at(pv, 3);
  fre += coeff[209] * reg_mono(ps, pa, 1) * reg_pow_at(pv, 3);
  fre += coeff[210] * reg_mono(ps, pa, 5) * reg_pow_at(pv, 4);
  fre += coeff[211] * reg_mono(ps, pa, 4) * reg_pow_at(pv, 4);
  fre += coeff[212] * reg_mono(ps, pa, 3) * reg_pow_at(pv, 4);
  d.re += coeff[251] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 3);
  d.re += coeff[252] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 4);
  d.re += coeff[253] * reg_mono(ps, pa, 0) * reg_pow_at(ph, 6);
  rho += coeff[293] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 4);
  rho += coeff[294] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 6);
  rho += coeff[295] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8);
  rho += coeff[296] * reg_mono(ps, pa, 0) * reg_pow_at(pv, 8) * eulerlog;
}
