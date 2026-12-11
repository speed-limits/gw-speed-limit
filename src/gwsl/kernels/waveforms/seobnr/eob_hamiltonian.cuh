// The SEOBNRv5PHM Hamiltonian (orbit-averaged in-plane spins), split by update rate.
//
// gen/ham_split.inc (generated from pySEOBNR 0.3.5) holds the value code of pySEOBNR's
// Ham_AvgS2precess_simple_cython_PA_AD._call as three parts: row constants R (once per row),
// spin constants S (once per step) and the fast part ham_fast_seeded<T>(r, prst, L) on any number type.
// Derivatives come from jets (dynamics.cuh: ham_eval2) or from the native form (ham_native.cuh).
#pragma once

#include "waveforms/seobnr/common.cuh"

namespace gwsl::seobnr {

template <class T>
struct HamPot {
    T H, xi, A, Bnp, Bnpa, Qq, Heven, Hodd, Bp;
};

#include "waveforms/seobnr/gen/ham_split.inc"

// pySEOBNR eob/fits/fits_Hamiltonian.py: dSO
// dSO fit of pySEOBNR (fits_Hamiltonian.dSO).
SEOB_HD double dSO_fit(double nu, double ap, double am) {
    return -7.71251231383957 * am * am * am - 17.2294679794015 * am * am * ap - 238.430383378296 * am * am * nu
           + 69.5461667822545 * am * am - 10.5225438990315 * am * ap * ap + 362.767393298729 * am * ap * nu
           - 85.8036338010274 * am * ap - 1254.66845939312 * am * nu * nu + 472.431937787377 * am * nu
           - 39.742317057316 * am - 7.58458103577458 * ap * ap * ap - 42.7601129678844 * ap * ap * nu
           + 18.1783435552183 * ap * ap - 201.905934468847 * ap * nu * nu - 90.5790079104259 * ap * nu
           + 49.6299175121658 * ap + 478.546231305475 * nu * nu * nu + 679.521769948995 * nu * nu
           - 177.334831768076 * nu - 37.6897780220529;
}
// pySEOBNR eob/fits/fits_Hamiltonian.py: a6_NS
// a6 fit (fits_Hamiltonian.a6_NS).
SEOB_HD double a6_fit(double nu) {
    return 4.17877875e01 + nu * (-3.02193382e03 + nu * (3.34144394e04 + nu * (-1.69019140e05 + nu * 3.29523262e05)));
}

// Everything the evolution needs at one phase-space point.
struct HamEval {
    double H;                     // H_real / nu (the Hamiltonian of the reduced motion)
    double xi;                    // tortoise factor
    double dHdr, dHdprst, omega;  // gradient; omega = dH/dL
    double omega_circ;            // dH/dL at prst = 0
};

}  // namespace gwsl::seobnr
