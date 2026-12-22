// Generated from gen/flux_tables.inc and gsf_terms (eob_flux.cuh): pySEOBNR 0.3.5 eob/waveform/waveform.pyx,
// compute_flux term by term, for a row with unequal masses.
// coeff: the amplitudes of the row by their index (an array, or what reads them where they are kept).
template <class Real, class Table, class Amplitudes>
SEOB_DEV SEOB_BIG Real pa_flux_exact(const Amplitudes& coeff, const Table& t,
    Real omega, Real omega_circ, Real binding, Real pphi, Real chiS, Real chiA) {
  const FluxSharedOf<Real> f = flux_shared(t, omega, omega_circ, binding, pphi, chiS, chiA);
  const Real vh3 = f.vh * f.vh * f.vh;
  Real sum = 0;
  { // (2, 1)
    Real rho=1, fre=0, fim=0;
    const Real lg = f.log2v + (Real)(kEulerGamma + kLogM[1]);
    rho += coeff[1] * f.vs[2];
    rho += coeff[3] * f.vs[4];
    rho += coeff[5] * f.vs[6];
    rho += coeff[7] * f.vs[8];
    rho += coeff[8] * f.vs[10];
    rho += coeff[153] * lg * f.vs[6];
    rho += coeff[155] * lg * f.vs[8];
    rho += coeff[156] * lg * f.vs[10];
    fre += coeff[176] * f.mono[2] * f.vs[1];
    fre += coeff[177] * f.mono[1] * f.vs[1];
    fre += coeff[178] * f.mono[2] * f.vs[3];
    fre += coeff[179] * f.mono[1] * f.vs[3];
    fre += coeff[180] * f.mono[5] * f.vs[4];
    fre += coeff[181] * f.mono[4] * f.vs[4];
    fre += coeff[182] * f.mono[3] * f.vs[4];
    fre += coeff[183] * f.mono[9] * f.vs[5];
    fre += coeff[184] * f.mono[8] * f.vs[5];
    fre += coeff[185] * f.mono[7] * f.vs[5];
    fre += coeff[186] * f.mono[2] * f.vs[5];
    fre += coeff[187] * f.mono[6] * f.vs[5];
    fre += coeff[188] * f.mono[1] * f.vs[5];
    fre += coeff[189] * f.mono[5] * f.vs[6];
    fre += coeff[190] * f.mono[4] * f.vs[6];
    fre += coeff[191] * f.mono[3] * f.vs[6];
    rho += coeff[280] * f.vs[6];
    rho += coeff[281] * f.vs[8];
    rho += coeff[282] * f.vs[10];
    sum += pa_mode_power<2, 1>(t, f, rho, fre, fim);
  }
  { // (2, 2)
    Real rho=1, fre=0, fim=0;
    const Real lg = f.log2v + (Real)(kEulerGamma + kLogM[2]);
    rho += coeff[9] * f.vs[2];
    rho += coeff[10] * f.mono[2] * f.vs[3];
    rho += coeff[11] * f.mono[1] * f.vs[3];
    rho += coeff[12] * f.mono[5] * f.vs[4];
    rho += coeff[13] * f.mono[4] * f.vs[4];
    rho += coeff[14] * f.mono[3] * f.vs[4];
    rho += coeff[15] * f.vs[4];
    rho += coeff[16] * f.mono[2] * f.vs[5];
    rho += coeff[17] * f.mono[1] * f.vs[5];
    rho += coeff[18] * f.mono[5] * f.vs[6];
    rho += coeff[19] * f.mono[4] * f.vs[6];
    rho += coeff[20] * f.mono[3] * f.vs[6];
    rho += coeff[21] * f.vs[6];
    rho += coeff[22] * f.mono[9] * f.vs[7];
    rho += coeff[23] * f.mono[8] * f.vs[7];
    rho += coeff[24] * f.mono[7] * f.vs[7];
    rho += coeff[25] * f.mono[2] * f.vs[7];
    rho += coeff[26] * f.mono[6] * f.vs[7];
    rho += coeff[27] * f.mono[1] * f.vs[7];
    rho += coeff[28] * f.mono[14] * f.vs[8];
    rho += coeff[29] * f.mono[13] * f.vs[8];
    rho += coeff[30] * f.mono[12] * f.vs[8];
    rho += coeff[31] * f.mono[5] * f.vs[8];
    rho += coeff[32] * f.mono[11] * f.vs[8];
    rho += coeff[33] * f.mono[4] * f.vs[8];
    rho += coeff[34] * f.mono[10] * f.vs[8];
    rho += coeff[35] * f.mono[3] * f.vs[8];
    rho += coeff[36] * f.vs[8];
    rho += coeff[37] * f.vs[10];
    rho += coeff[157] * lg * f.vs[6];
    rho += coeff[158] * lg * f.vs[8];
    rho += coeff[159] * lg * f.vs[10];
    rho += coeff[276] * f.vs[8];
    rho += coeff[277] * f.vs[10];
    sum += pa_mode_power<2, 2>(t, f, rho, fre, fim);
  }
  { // (3, 1)
    Real rho=1, fre=0, fim=0;
    const Real lg = f.log2v + (Real)(kEulerGamma + kLogM[1]);
    rho += coeff[38] * f.vs[2];
    rho += coeff[40] * f.vs[4];
    rho += coeff[42] * f.vs[6];
    rho += coeff[44] * f.vs[8];
    rho += coeff[160] * lg * f.vs[6];
    rho += coeff[161] * lg * f.vs[8];
    fre += coeff[192] * f.mono[2] * f.vs[3];
    fre += coeff[193] * f.mono[1] * f.vs[3];
    sum += pa_mode_power<3, 1>(t, f, rho, fre, fim);
  }
  { // (3, 2)
    Real rho=1, fre=0, fim=0;
    const Real lg = f.log2v + (Real)(kEulerGamma + kLogM[2]);
    rho += coeff[45] * f.mono[2] * f.vs[1];
    rho += coeff[46] * f.mono[5] * f.vs[2];
    rho += coeff[47] * f.vs[2];
    rho += coeff[48] * f.mono[9] * f.vs[3];
    rho += coeff[49] * f.mono[2] * f.vs[3];
    rho += coeff[50] * f.mono[1] * f.vs[3];
    rho += coeff[51] * f.mono[5] * f.vs[4];
    rho += coeff[52] * f.mono[4] * f.vs[4];
    rho += coeff[53] * f.mono[3] * f.vs[4];
    rho += coeff[54] * f.vs[4];
    rho += coeff[55] * f.mono[9] * f.vs[5];
    rho += coeff[56] * f.mono[8] * f.vs[5];
    rho += coeff[57] * f.mono[7] * f.vs[5];
    rho += coeff[58] * f.mono[2] * f.vs[5];
    rho += coeff[59] * f.mono[1] * f.vs[5];
    rho += coeff[60] * f.vs[6];
    rho += coeff[61] * f.vs[8];
    rho += coeff[162] * lg * f.vs[6];
    rho += coeff[163] * lg * f.vs[8];
    rho += coeff[289] * f.vs[6];
    rho += coeff[290] * f.vs[8];
    rho += coeff[291] * f.vs[10];
    rho += coeff[292] * lg * f.vs[10];
    sum += pa_mode_power<3, 2>(t, f, rho, fre, fim);
  }
  { // (3, 3)
    Real rho=1, fre=0, fim=0;
    const Real lg = f.log2v + (Real)(kEulerGamma + kLogM[3]);
    rho += coeff[62] * f.vs[2];
    rho += coeff[64] * f.vs[4];
    rho += coeff[66] * f.vs[6];
    rho += coeff[68] * f.vs[8];
    rho += coeff[69] * f.vs[10];
    rho += coeff[164] * lg * f.vs[6];
    rho += coeff[165] * lg * f.vs[8];
    rho += coeff[166] * lg * f.vs[10];
    fre += coeff[194] * f.mono[2] * f.vs[3];
    fre += coeff[195] * f.mono[1] * f.vs[3];
    fre += coeff[196] * f.mono[5] * f.vs[4];
    fre += coeff[197] * f.mono[4] * f.vs[4];
    fre += coeff[198] * f.mono[3] * f.vs[4];
    fre += coeff[199] * f.mono[2] * f.vs[5];
    fre += coeff[200] * f.mono[1] * f.vs[5];
    fre += coeff[201] * f.mono[5] * f.vs[6];
    fre += coeff[202] * f.mono[4] * f.vs[6];
    fre += coeff[203] * f.mono[3] * f.vs[6];
    fim += coeff[218] * f.mono[2] * vh3 * vh3;
    fim += coeff[219] * f.mono[1] * vh3 * vh3;
    rho += coeff[278] * f.vs[8];
    rho += coeff[279] * f.vs[10];
    sum += pa_mode_power<3, 3>(t, f, rho, fre, fim);
  }
  { // (4, 1)
    Real rho=1, fre=0, fim=0;
    const Real lg = f.log2v + (Real)(kEulerGamma + kLogM[1]);
    rho += coeff[71] * f.vs[2];
    rho += coeff[72] * f.vs[4];
    rho += coeff[74] * f.vs[6];
    rho += coeff[167] * lg * f.vs[6];
    fre += coeff[204] * f.mono[2] * f.vs[1];
    fre += coeff[205] * f.mono[1] * f.vs[1];
    sum += pa_mode_power<4, 1>(t, f, rho, fre, fim);
  }
  { // (4, 2)
    Real rho=1, fre=0, fim=0;
    const Real lg = f.log2v + (Real)(kEulerGamma + kLogM[2]);
    rho += coeff[75] * f.vs[2];
    rho += coeff[76] * f.mono[2] * f.vs[3];
    rho += coeff[77] * f.mono[1] * f.vs[3];
    rho += coeff[78] * f.vs[4];
    rho += coeff[80] * f.vs[6];
    rho += coeff[168] * lg * f.vs[6];
    sum += pa_mode_power<4, 2>(t, f, rho, fre, fim);
  }
  { // (4, 3)
    Real rho=1, fre=0, fim=0;
    const Real lg = f.log2v + (Real)(kEulerGamma + kLogM[3]);
    rho += coeff[82] * f.vs[2];
    rho += coeff[83] * f.vs[4];
    rho += coeff[85] * f.vs[6];
    rho += coeff[169] * lg * f.vs[6];
    fre += coeff[206] * f.mono[2] * f.vs[1];
    fre += coeff[207] * f.mono[1] * f.vs[1];
    fre += coeff[208] * f.mono[2] * f.vs[3];
    fre += coeff[209] * f.mono[1] * f.vs[3];
    fre += coeff[210] * f.mono[5] * f.vs[4];
    fre += coeff[211] * f.mono[4] * f.vs[4];
    fre += coeff[212] * f.mono[3] * f.vs[4];
    rho += coeff[293] * f.vs[4];
    rho += coeff[294] * f.vs[6];
    rho += coeff[295] * f.vs[8];
    rho += coeff[296] * lg * f.vs[8];
    sum += pa_mode_power<4, 3>(t, f, rho, fre, fim);
  }
  { // (4, 4)
    Real rho=1, fre=0, fim=0;
    const Real lg = f.log2v + (Real)(kEulerGamma + kLogM[4]);
    rho += coeff[86] * f.vs[2];
    rho += coeff[87] * f.mono[2] * f.vs[3];
    rho += coeff[88] * f.mono[1] * f.vs[3];
    rho += coeff[89] * f.mono[5] * f.vs[4];
    rho += coeff[90] * f.mono[4] * f.vs[4];
    rho += coeff[91] * f.mono[3] * f.vs[4];
    rho += coeff[92] * f.vs[4];
    rho += coeff[93] * f.mono[2] * f.vs[5];
    rho += coeff[94] * f.mono[1] * f.vs[5];
    rho += coeff[95] * f.vs[6];
    rho += coeff[96] * f.vs[8];
    rho += coeff[97] * f.vs[10];
    rho += coeff[170] * lg * f.vs[6];
    rho += coeff[171] * lg * f.vs[8];
    rho += coeff[172] * lg * f.vs[10];
    rho += coeff[283] * f.vs[6];
    rho += coeff[284] * f.vs[8];
    rho += coeff[285] * f.vs[10];
    sum += pa_mode_power<4, 4>(t, f, rho, fre, fim);
  }
  { // (5, 1)
    Real rho=1, fre=0, fim=0;
    rho += coeff[98] * f.vs[2];
    rho += coeff[100] * f.vs[4];
    sum += pa_mode_power<5, 1>(t, f, rho, fre, fim);
  }
  { // (5, 2)
    Real rho=1, fre=0, fim=0;
    rho += coeff[102] * f.vs[2];
    rho += coeff[104] * f.vs[4];
    sum += pa_mode_power<5, 2>(t, f, rho, fre, fim);
  }
  { // (5, 3)
    Real rho=1, fre=0, fim=0;
    rho += coeff[105] * f.vs[2];
    rho += coeff[107] * f.vs[4];
    sum += pa_mode_power<5, 3>(t, f, rho, fre, fim);
  }
  { // (5, 4)
    Real rho=1, fre=0, fim=0;
    rho += coeff[109] * f.vs[2];
    rho += coeff[111] * f.vs[4];
    sum += pa_mode_power<5, 4>(t, f, rho, fre, fim);
  }
  { // (5, 5)
    Real rho=1, fre=0, fim=0;
    const Real lg = f.log2v + (Real)(kEulerGamma + kLogM[5]);
    rho += coeff[112] * f.vs[2];
    rho += coeff[114] * f.vs[4];
    rho += coeff[116] * f.vs[6];
    rho += coeff[117] * f.vs[8];
    rho += coeff[118] * f.vs[10];
    rho += coeff[173] * lg * f.vs[6];
    rho += coeff[174] * lg * f.vs[8];
    rho += coeff[175] * lg * f.vs[10];
    fre += coeff[213] * f.mono[2] * f.vs[3];
    fre += coeff[214] * f.mono[1] * f.vs[3];
    fre += coeff[215] * f.mono[5] * f.vs[4];
    fre += coeff[216] * f.mono[4] * f.vs[4];
    fre += coeff[217] * f.mono[3] * f.vs[4];
    rho += coeff[286] * f.vs[4];
    rho += coeff[287] * f.vs[6];
    rho += coeff[288] * f.vs[8];
    sum += pa_mode_power<5, 5>(t, f, rho, fre, fim);
  }
  { // (6, 1)
    Real rho=1, fre=0, fim=0;
    rho += coeff[119] * f.vs[2];
    sum += pa_mode_power<6, 1>(t, f, rho, fre, fim);
  }
  { // (6, 2)
    Real rho=1, fre=0, fim=0;
    rho += coeff[121] * f.vs[2];
    rho += coeff[123] * f.vs[4];
    sum += pa_mode_power<6, 2>(t, f, rho, fre, fim);
  }
  { // (6, 3)
    Real rho=1, fre=0, fim=0;
    rho += coeff[124] * f.vs[2];
    sum += pa_mode_power<6, 3>(t, f, rho, fre, fim);
  }
  { // (6, 4)
    Real rho=1, fre=0, fim=0;
    rho += coeff[126] * f.vs[2];
    rho += coeff[128] * f.vs[4];
    sum += pa_mode_power<6, 4>(t, f, rho, fre, fim);
  }
  { // (6, 5)
    Real rho=1, fre=0, fim=0;
    rho += coeff[129] * f.vs[2];
    sum += pa_mode_power<6, 5>(t, f, rho, fre, fim);
  }
  { // (6, 6)
    Real rho=1, fre=0, fim=0;
    rho += coeff[131] * f.vs[2];
    rho += coeff[133] * f.vs[4];
    sum += pa_mode_power<6, 6>(t, f, rho, fre, fim);
  }
  { // (7, 1)
    Real rho=1, fre=0, fim=0;
    rho += coeff[134] * f.vs[2];
    sum += pa_mode_power<7, 1>(t, f, rho, fre, fim);
  }
  { // (7, 2)
    Real rho=1, fre=0, fim=0;
    rho += coeff[136] * f.vs[2];
    sum += pa_mode_power<7, 2>(t, f, rho, fre, fim);
  }
  { // (7, 3)
    Real rho=1, fre=0, fim=0;
    rho += coeff[137] * f.vs[2];
    sum += pa_mode_power<7, 3>(t, f, rho, fre, fim);
  }
  { // (7, 4)
    Real rho=1, fre=0, fim=0;
    rho += coeff[139] * f.vs[2];
    sum += pa_mode_power<7, 4>(t, f, rho, fre, fim);
  }
  { // (7, 5)
    Real rho=1, fre=0, fim=0;
    rho += coeff[140] * f.vs[2];
    sum += pa_mode_power<7, 5>(t, f, rho, fre, fim);
  }
  { // (7, 6)
    Real rho=1, fre=0, fim=0;
    rho += coeff[142] * f.vs[2];
    sum += pa_mode_power<7, 6>(t, f, rho, fre, fim);
  }
  { // (7, 7)
    Real rho=1, fre=0, fim=0;
    rho += coeff[143] * f.vs[2];
    sum += pa_mode_power<7, 7>(t, f, rho, fre, fim);
  }
  { // (8, 1)
    Real rho=1, fre=0, fim=0;
    rho += coeff[145] * f.vs[2];
    sum += pa_mode_power<8, 1>(t, f, rho, fre, fim);
  }
  { // (8, 2)
    Real rho=1, fre=0, fim=0;
    rho += coeff[146] * f.vs[2];
    sum += pa_mode_power<8, 2>(t, f, rho, fre, fim);
  }
  { // (8, 3)
    Real rho=1, fre=0, fim=0;
    rho += coeff[147] * f.vs[2];
    sum += pa_mode_power<8, 3>(t, f, rho, fre, fim);
  }
  { // (8, 4)
    Real rho=1, fre=0, fim=0;
    rho += coeff[148] * f.vs[2];
    sum += pa_mode_power<8, 4>(t, f, rho, fre, fim);
  }
  { // (8, 5)
    Real rho=1, fre=0, fim=0;
    rho += coeff[149] * f.vs[2];
    sum += pa_mode_power<8, 5>(t, f, rho, fre, fim);
  }
  { // (8, 6)
    Real rho=1, fre=0, fim=0;
    rho += coeff[150] * f.vs[2];
    sum += pa_mode_power<8, 6>(t, f, rho, fre, fim);
  }
  { // (8, 7)
    Real rho=1, fre=0, fim=0;
    rho += coeff[151] * f.vs[2];
    sum += pa_mode_power<8, 7>(t, f, rho, fre, fim);
  }
  { // (8, 8)
    Real rho=1, fre=0, fim=0;
    rho += coeff[152] * f.vs[2];
    sum += pa_mode_power<8, 8>(t, f, rho, fre, fim);
  }
  return sum * f.omega2 * (Real)(1.0 / (8.0 * kPi));
}
