// The spin precession of SEOBNRv5PHM: what a row gives its equations (pn_native.cuh, spins.cuh), and what a
// lookup of their solution returns.
#pragma once

#include "waveforms/seobnr/common.cuh"

namespace gwsl::seobnr {

#include "waveforms/seobnr/gen/pn_equations.inc"

struct PnRowIn {
    double m1, m2, nu, X1, X2;   // total mass 1
    double chi1[3], chi2[3];     // at omega_ref, frame of LN(omega_ref) = z
    double omega_ref, omega_lo;  // the backward leg ends at omega_lo = 0.9 omega_start
};

// Everything build_splines_PN gives at one orbital frequency.
struct PnState {
    vec3 LNhat, chi1, chi2, Lvec;
    double chi1_LN, chi2_LN, chi1_L, chi2_L;
    double t;  // PN time from omega_ref
};

}  // namespace gwsl::seobnr
