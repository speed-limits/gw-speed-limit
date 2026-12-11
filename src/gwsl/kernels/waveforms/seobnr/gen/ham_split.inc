// Generated from pySEOBNR 0.3.5 eob/hamiltonian/Ham_AvgS2precess_simple_cython_PA_AD.pyx (_call).
// The Hamiltonian split into row constants R, per-step spin constants S and the
// fast part in (r, prst, L).
constexpr int kHamRow = 60;
constexpr int kHamSpin = 38;
// R from the row parameters (total mass 1).
SEOB_HD void ham_row(double nu, double a6, double X_1, double X_2, double delta, double ddSO, double* R) {
  R[0] = nu;
  R[1] = a6;
  R[2] = X_1;
  R[3] = X_2;
  R[4] = delta;
  R[5] = ddSO;
  R[6] = 5041721180160.0*ipow<2>(R[0]) + 20113376778784.36*R[0] - 104186110149937.39;
  R[7] = 4161798144000.0*R[0] + 12148770078720.0;
  R[8] = -1698693120.0*R[0]*(11592.0*R[0] + 69847.0);
  R[9] = 5927865218923.02*ipow<3>(R[0]) + 43133561885859.3*ipow<2>(R[0]) + 43393301259014.8*R[0] + 86618264430493.3*ipow<2>(1.0 - 0.496948781616935*R[0]) + 188440788778196.0;
  R[10] = 55296.0*R[0]*(14515200.0*ipow<3>(R[0]) - 42636451.6032331*ipow<2>(R[0]) - 2510664218.28128*R[0] + 1002013764.01019);
  R[11] = 1822680546449.2095*ipow<2>(R[0]) + 5807150888816.323*R[0] - 53501685054374.06;
  R[12] = 133772083200.0*ipow<2>(R[0]) + 2589101062873.807*R[0] + 5107745331375.709;
  R[13] = -5041721180160.0*ipow<2>(R[0]) - 25392914995744.3*R[0] + 104186110149937.0;
  R[14] = -4161798144000.0*R[0] - 12148770078720.0;
  R[15] = 6730497718123.02*ipow<3>(R[0]) + 80059249540278.2*ipow<2>(R[0]) - 12049908701745.2*R[0] + 275059053208689.0;
  R[16] = 133772083200.0*ipow<2>(R[0]) + 2589101062873.81*R[0] + 5107745331375.71;
  R[17] = 1822680546449.21*ipow<2>(R[0]) + 5807150888816.3545*R[0] - 53501685054374.01;
  R[18] = 745857848.115604*R[1] + 276057889687.011;
  R[19] = -39321600.0*R[1];
  R[20] = 7680.0*R[1];
  R[21] = -1882456.23663972*ipow<2>(R[0]) - 38842241.4769507*R[0] + 13447680.0;
  R[22] = -725760.0*ipow<2>(R[0]) - 1791904.9465588944*R[0] + 4143360.0;
  R[23] = 362880.0*R[0] + 517920.0;
  R[24] = 725760.0*R[0] + 1035840.0;
  R[25] = 1128960.0*R[0] + 2071680.0;
  R[26] = 241555486248.807*ipow<4>(R[0]);
  R[27] = 7.0*ipow<2>(R[0]);
  R[28] = 1120.0*ipow<3>(R[0]);
  R[29] = 67645734912.0*ipow<2>(R[0]);
  R[30] = 53760.0*R[0];
  R[31] = 32768.0*R[0];
  R[32] = 756.0*R[0] + 407.0;
  R[33] = -5416406.59541186*ipow<2>(R[0]) + 28.0*R[0]*(1920.0*R[1] + 733955.307463037) - 3440640.0;
  R[34] = 1300341.6488529672*ipow<2>(R[0]) - 6572428.801094219*R[0] + 1720320.0;
  R[35] = 2048.0*R[0];
  R[36] = 602.318540416564*ipow<3>(R[0]);
  R[37] = R[0];
  R[38] = ipow<2>(R[0]);
  R[39] = 10.0*ipow<3>(R[0]) - 131.0*ipow<2>(R[0]) + 92.7110442849544*R[0];
  R[40] = -6.0*ipow<2>(R[0]) + 8.0*R[0];
  R[41] = -14.0*ipow<4>(R[0]) + 188.0*ipow<3>(R[0]) - 89.5298327361234*ipow<2>(R[0]) - 33.9782122170436*R[0];
  R[42] = 6.0*ipow<3>(R[0]) - 5.4*ipow<2>(R[0]) - 2.78300763695006*R[0];
  R[43] = -6.0*ipow<4>(R[0]) + 3.42857142857143*ipow<3>(R[0]) + 3.33842023648322*ipow<2>(R[0]) + 1.38977750996128*R[0];
  R[44] = 0.121954868780449*R[0];
  R[45] = 147.443752990146*R[0];
  R[46] = 1.48275342024365*R[0];
  R[47] = -11.3175085791863*R[0];
  R[48] = 0.34375*R[0] + 0.09375;
  R[49] = 0.536458333333333*ipow<2>(R[0]) - 0.03125*R[0] + 0.078125;
  R[50] = -0.798177083333333*ipow<2>(R[0]) - 0.2734375*R[0] - 0.23046875;
  R[51] = 0.46875 - 0.28125*R[0];
  R[52] = 0.29296875*ipow<2>(R[0]) - 0.3515625*R[0] - 0.41015625;
  R[53] = 0.71875*R[0] - 0.09375;
  R[54] = 0.567708333333333*ipow<2>(R[0]) - 5.53125*R[0] - 0.078125;
  R[55] = -2.07161458333333*ipow<2>(R[0]) - 2.0859375*R[0] + 0.23046875;
  R[56] = -1.40625*R[0] - 0.46875;
  R[57] = 1.34765625*ipow<2>(R[0]) + 0.5859375*R[0] + 0.41015625;
  R[58] = 2.0*R[0];
  R[59] = (1.0/(R[0]));
}
// S from R and the spins of one step.
SEOB_HD void ham_spin(const double* R, double chix1, double chiy1, double chiz1, double chix2,
                      double chiy2, double chiz2, double chi_1, double chi_2, double chi_L1,
                      double chi_L2, double dSO_GR, double* S) {
  S[0] = dSO_GR + R[5];
  S[1] = ipow<2>(chix2) + ipow<2>(chiy2) + ipow<2>(chiz2);
  S[2] = ipow<2>(chix1) + ipow<2>(chiy1) + ipow<2>(chiz1);
  S[3] = ipow<2>(R[2])*S[2] + R[2]*R[3]*(2.0*chix1*chix2 + 2.0*chiy1*chiy2 + 2.0*chiz1*chiz2) + ipow<2>(R[3])*S[1];
  S[17] = S[3];
  S[4] = ipow<2>(R[2])*S[2] - ipow<2>(R[3])*S[1];
  S[5] = ipow<2>(R[2])*S[2] - R[2]*R[3]*(2.0*chix1*chix2 + 2.0*chiy1*chiy2 + 2.0*chiz1*chiz2) + ipow<2>(R[3])*S[1];
  S[18] = -0.46875*S[5]*(4.0*ipow<2>(R[0]) - 5.0*R[0] + 1.0) - 0.15625*S[3]*(32.0*ipow<2>(R[0]) - 33.0*R[0] - 5.0) + 0.3125*S[4]*R[4]*(18.0*R[0] - 1.0);
  S[19] = 0.015625*S[5]*(4.0*ipow<2>(R[0]) + 115.0*R[0] - 37.0) + 0.015625*S[3]*(-1171.0*R[0] - 861.0) + 0.03125*S[4]*R[4]*(26.0*R[0] + 449.0);
  S[20] = 0.1875*S[5]*(4.0*R[0] - 1.0) + S[3]*(3.0*R[0] + 2.8125) - 2.625*S[4]*R[4];
  S[6] = R[2]*chi_1 - R[3]*chi_2;
  S[7] = R[2]*chi_1 + R[3]*chi_2;
  S[8] = -0.5*S[6]*S[7] + 0.5*S[4];
  S[9] = ipow<2>(S[6]);
  S[10] = 0.5*S[5] - 0.5*S[9];
  S[11] = ipow<2>(S[7]);
  S[12] = 0.5*S[3] - 0.5*S[11];
  S[21] = -0.125*R[4]*S[8]*(98.0*R[0] + 43.0) + 0.015625*S[10]*(152.0*ipow<2>(R[0]) - 1090.0*R[0] + 219.0) + 0.00520833333333333*S[12]*(264.0*ipow<2>(R[0]) - 1610.0*R[0] + 375.0);
  S[22] = S[10]*(0.1875 - 0.75*R[0]) + S[12]*(-1.75*R[0] - 0.9375) + S[8]*(0.75 - 1.5*R[3]);
  S[23] = -S[12];
  S[24] = 0.25*R[4]*S[8]*(68.0*R[0] - 1.0) + 0.015625*S[10]*(-328.0*ipow<2>(R[0]) + 1166.0*R[0] - 171.0) + 0.00520833333333333*S[12]*(-264.0*ipow<2>(R[0]) + 2870.0*R[0] + 561.0);
  S[25] = 4.125*R[4]*S[8] + 0.125*S[10]*(-4.0*R[0] - 3.0) + 0.25*S[12]*(7.0*R[0] - 31.0);
  S[26] = 2.0*S[12];
  S[27] = 0.046875*S[5]*(28.0*ipow<2>(R[0]) - 27.0*R[0] - 3.0) - 0.390625*S[3]*(7.0*R[0] + 9.0) - 1.21875*S[4]*R[4]*(2.0*R[0] - 3.0);
  S[28] = 0.125*S[5]*(4.0*R[0] + 1.0) + 1.125*S[3] - 1.25*S[4]*R[4];
  S[13] = R[2]*chi_L1 + R[3]*chi_L2;
  S[14] = S[13];
  S[29] = ipow<2>(S[14]);
  S[15] = R[2]*chi_L1 - R[3]*chi_L2;
  S[16] = S[15];
  S[30] = 0.0416666666666667*S[3]*R[4] + S[12]*(0.416666666666667 - 0.833333333333333*R[3]);
  S[31] = -0.25*R[4]*S[12];
  S[32] = -0.25*S[3] + 0.208333333333333*S[4]*R[4] - 1.66666666666667*R[4]*S[8] - 0.75*S[12];
  S[33] = -0.25*S[12] + S[8]*(0.5 - R[3]);
  S[34] = S[16];
  S[35] = S[14];
  S[36] = S[0]*S[14]*R[0];
  S[37] = R[4]*S[16];
}
template <class T> struct HamRadial { T Dbpm, Apm; };
struct HamRadialFormula {
  template <class T> SEOB_HD HamRadial<T> operator()(const T& r, const T& logr, const double* R) const {
    const T Dbpm = r*(R[16]*ipow<2>(r) + R[17]*r + R[15] + 5787938193408.0*ipow<2>(logr) - logr*(R[13] + R[14]*r - 879923036160.0*ipow<2>(r)))/(R[9]*r + R[10] + R[11]*ipow<2>(r) + R[12]*ipow<3>(r) + 5787938193408.0*ipow<2>(logr)*r + logr*(R[6]*r + R[7]*ipow<2>(r) + R[8] + 879923036160.0*ipow<3>(r)));
    const T Apm = 7680.0*ipow<4>(r)*(R[33] + R[34]*r + R[35]*logr*(R[32] + 336.0*r))/(R[26] + R[27]*(R[18] + R[19]*(3.0*r + 59.0) + 1426660551.8844*ipow<5>(r) - 3089250703.76879*ipow<4>(r) - 6178501407.53758*ipow<3>(r) + 2064783811.32587*ipow<2>(r) + 122635399361.987*r) + R[28]*(-17833256.898555*ipow<2>(r) - 163683964.822551*r - 1188987459.03162) + R[29]*ipow<2>(logr) + R[30]*(R[20]*(ipow<4>(r) + 2.0*ipow<3>(r) + 4.0*ipow<2>(r) + 8.0*r + 16.0) + 128.0*r*(-6852.34813868015*ipow<4>(r) + 4264.6962773603*ipow<3>(r) + 8529.39255472061*ipow<2>(r) + 13218.7851094412*r - 33722.4297811176) + 113485.217444961*r*(-ipow<4>(r) + 2.0*ipow<3>(r) + 4.0*ipow<2>(r) + 8.0*r + 16.0) + 148.04406601634*r*(349.0*ipow<4>(r) + 1926.0*ipow<3>(r) + 3852.0*ipow<2>(r) + 7704.0*r + 36400.0)) + R[31]*logr*(R[21] + R[22]*r + R[23]*ipow<4>(r) + R[24]*ipow<3>(r) + R[25]*ipow<2>(r) + 161280.0*ipow<5>(r)) + 13212057600.0*ipow<5>(r));
    return {Dbpm, Apm};
  }
};
// ODE lanes only consume the energy, one seeded derivative and the tortoise factor.
struct HamMotion { double H, dH, xi; };
template <class T, class Geometry = HamRadialFormula, bool motion_only = false>
SEOB_HD_FLAT auto ham_fast_seeded(const T& r, const T& prst, const T& L, const double* R, const double* S,
                                   const Geometry& geometry = Geometry{}) {
  const T logr = log(r);
  const T sr = sqrt(r);
  const T ur = 1.0 / r;
  const auto radial = geometry(r, logr, R);
  const T Dbpm = radial.Dbpm, Apm = radial.Apm;
  const T xi = sqrt(Dbpm)*ipow<2>(r)*(Apm + S[17]*ipow<2>(ur))/(S[17] + ipow<2>(r));
  const T u_xi = 1.0 / xi;
  const T QSalign2 = S[18]*ipow<4>(prst)*ipow<4>(u_xi)*ipow<3>(ur);
  const T Qpm = R[39]*ipow<4>(prst)*ipow<3>(ur) + R[40]*ipow<4>(prst)*ipow<2>(ur) + R[41]*ipow<6>(prst)*ipow<3>(ur) + R[42]*ipow<6>(prst)*ipow<2>(ur) + R[43]*ipow<8>(prst)*ipow<2>(ur) + R[44]*ipow<8>(prst)*ur + R[45]*ipow<4>(prst)*sr*ipow<5>(ur) + R[46]*ipow<8>(prst)*sr*ipow<3>(ur) + R[47]*ipow<6>(prst)*sr*ipow<4>(ur) + ipow<4>(prst)*ipow<4>(ur)*(R[36] + R[37]*(452.542166996693 - 51.6952380952381*logr) + R[38]*(118.4*logr - 1796.13660498019));
  const T Qq = QSalign2 + Qpm;
  const T Bnpa = -r*(r + 2.0)/(S[17]*r*(r + 2.0) + ipow<4>(r));
  const T BnpSalign2 = S[19]*ipow<4>(ur) + S[20]*ipow<3>(ur);
  const T Bnp = Apm*Dbpm + BnpSalign2 + S[17]*ipow<2>(ur) - 1.0;
  const T BpSprec2 = S[21]*ipow<4>(ur) + S[22]*ipow<3>(ur) + S[23]*ipow<2>(ur);
  const T Bp = BpSprec2 + 1.0;
  const T ASprec2 = S[24]*ipow<5>(ur) + S[25]*ipow<4>(ur) + S[26]*ipow<3>(ur);
  const T ASalign2 = S[27]*ipow<5>(ur) + S[28]*ipow<4>(ur);
  const T A = (ASalign2 + ASprec2 + Apm + S[17]*ipow<2>(ur))/(S[17]*ipow<2>(ur)*(2.0*ur + 1.0) + 1.0);
  const T Heven = sqrt(A*(Bnpa*ipow<2>(L)*S[29]*ipow<2>(ur) + Bp*ipow<2>(L)*ipow<2>(ur) + Qq + ipow<2>(prst)*ipow<2>(u_xi)*(Bnp + 1.0) + 1.0));
  const T Ga3 = L*S[34]*(ipow<2>(L)*S[31]*ipow<3>(ur) + S[30]*ipow<2>(ur)) + L*S[35]*(ipow<2>(L)*S[33]*ipow<3>(ur) + S[32]*ipow<2>(ur));
  const T SOcalib = L*S[36]*ipow<3>(ur);
  const T gam = ipow<4>(L)*R[52]*ipow<4>(ur) + ipow<2>(L)*R[50]*ipow<3>(ur) + ipow<2>(L)*R[51]*ipow<2>(ur) + R[48]*ur + R[49]*ipow<2>(ur) + 0.25;
  const T gap = ipow<4>(L)*R[57]*ipow<4>(ur) + ipow<2>(L)*R[55]*ipow<3>(ur) + ipow<2>(L)*R[56]*ipow<2>(ur) + R[53]*ur + R[54]*ipow<2>(ur) + 1.75;
  const T Hodd = (Ga3 + L*S[35]*gap + L*S[37]*gam + SOcalib)/(S[17]*(r + 2.0) + ipow<3>(r));
  const T Heff = Heven + Hodd;
  const T H = R[59]*sqrt(R[58]*(Heff - 1.0) + 1.0);
  if constexpr (motion_only) return HamMotion{H.v, H.d[0], xi.v};
  else return HamPot<T>{H, xi, A, Bnp, Bnpa, Qq, Heven, Hodd, Bp};
}
