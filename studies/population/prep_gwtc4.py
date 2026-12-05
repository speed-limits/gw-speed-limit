"""The inputs of the GWTC-4.0 fiducial BBH analysis (Broken Power Law + 2 Peaks, Gaussian component spins, power law
in redshift; LVK 2025, arXiv:2508.18083) as arrays: the samples of the 153 BBH with FAR < 1/yr and the cumulative
O1-O4a injections. Writes gwtc4/gwtc4_inputs.npz.

Events, in the order of the population data release (record 16911563, BBHMassSpinRedshift_BrokenPowerLawTwoPeaks_...h5):
  * O1-O3 (69): every C01:Mixed sample of the GWTC-2.1 (record 6513631) and GWTC-3 (record 8177023) releases,
    reweighted to a d_L prior uniform in comoving volume and source-frame time (the "_cosmo" files, Planck15).
  * O4a (84): every sample of the label of o4a_event_list (C00:NRSur7dq4 or C00:Mixed) of the original PE release
    (record 16053484, the samples the population paper used). PE prior uniform in the detector-frame component masses,
    spin magnitudes uniform on [0, 0.99], isotropic tilts and d_L uniform in comoving volume and source-frame time:
    pi(m1_source, q, z) proportional to m1_source (1 + z) dV_c/dz, in the PE cosmology (H0 67.9, Om0 0.3065).
  The O1-O3 runs have the same priors, in Planck15.
Injections (record 16740128, mixture-semi_o1_o2-real_o3_o4a-cartesian_spins): found if the semianalytic SNR > 10 (O1,
O2) or the smallest FAR of the O3 and O4a searches < 1/yr; only those in the support of the model (m2 >= 3, m1 <= 300,
z <= 1.9) are kept. Their draw density, given in (m1, m2, z, Cartesian spins), is turned into one in
(m1, q, a, cos tilt, z) and divided by the mixture weight.

    venv-ref/bin/python prep_gwtc4.py
"""
import glob

import h5py
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from gwpopulation.models.redshift import PowerLawRedshift

HERE = "/data/jbga2/gw-speed-limit-pop"
G4 = f"{HERE}/gwtc4"
FIDUCIAL = f"{G4}/zenodo/BBHMassSpinRedshift_BrokenPowerLawTwoPeaks_GaussianComponentSpins_PowerLawRedshift.h5"
Z_MAX = 1.9
KEYS = ("mass_1", "mass_ratio", "a_1", "a_2", "cos_tilt_1", "cos_tilt_2", "redshift", "prior")


def main():
    with h5py.File(FIDUCIAL) as h:
        events = [x.decode() if isinstance(x, bytes) else x for x in h.attrs["events"]]
    dvc = PowerLawRedshift(z_max=Z_MAX).dvc_dz
    out = {k: [] for k in KEYS}

    def add(s, prior_dvc):
        z = s["redshift"]
        out["mass_1"].append(s["mass_1_source"])
        out["mass_ratio"].append(s["mass_ratio"])
        out["a_1"].append(s["a_1"])
        out["a_2"].append(s["a_2"])
        out["cos_tilt_1"].append(np.cos(s["tilt_1"]))
        out["cos_tilt_2"].append(np.cos(s["tilt_2"]))
        out["redshift"].append(z)
        out["prior"].append(s["mass_1_source"] * (1 + z) * prior_dvc(z) / (4 * 0.99 ** 2))

    # O1-O3: the C01:Mixed samples of GWTC-2.1 and GWTC-3, reweighted to a d_L prior uniform in comoving volume and
    # source-frame time in Planck15 (the "_cosmo" files)
    for e in events[:69]:
        (fn,) = glob.glob(f"{G4}/pe3/IGWN-GWTC*-{e}_PEDataRelease_mixed_cosmo.h5")
        with h5py.File(fn) as h:
            add(h["C01:Mixed"]["posterior_samples"][:], lambda z: np.asarray(dvc(z)) / 1e9)   # Gpc^3

    # O4a: the original PE release, d_L prior in the PE cosmology
    labels = dict(l.strip().split(",") for l in open(f"{G4}/zenodo/events_list_bbh_only.txt") if l.startswith("GW"))
    pe_cosmo = FlatLambdaCDM(H0=67.9, Om0=0.3065)
    zs = np.linspace(0, 3, 30001)
    pe_dvc = 4 * np.pi * pe_cosmo.differential_comoving_volume(zs).value / 1e9   # Gpc^3 per unit z
    for e in events[69:]:
        (fn,) = glob.glob(f"{G4}/pe/*-{e}-combined_PEDataRelease.hdf5")
        with h5py.File(fn) as h:
            add(h[labels[e]]["posterior_samples"][:], lambda z: np.interp(z, zs, pe_dvc))

    n = np.array([len(x) for x in out["mass_1"]])
    arrays = {f"event_{k}": np.concatenate(v).astype(float) for k, v in out.items()}
    arrays["event_dvc_dz"] = np.asarray(dvc(arrays["event_redshift"]))
    arrays["event_offsets"] = np.concatenate([[0], np.cumsum(n)])
    arrays["events"] = np.array(events)

    with h5py.File(f"{G4}/inj/mixture-semi_o1_o2-real_o3_o4a-cartesian_spins.hdf") as h:
        total = float(h.attrs["total_generated"])
        searches = [x.decode() if isinstance(x, bytes) else x for x in h.attrs["searches"]]
        ev = h["events"][:]
    far = np.min([ev[f"{s}_far"] for s in searches], axis=0)
    found = (ev["semianalytic_observed_phase_maximized_snr_net"] > 10) | (far < 1)
    m1, m2, z = ev["mass1_source"], ev["mass2_source"], ev["redshift"]
    keep = found & (m2 >= 3) & (m1 <= 300) & (z <= Z_MAX)
    print(f"injections: {found.sum()} found, {keep.sum()} in the support of the model, {total:.0f} generated")
    ev = ev[keep]
    a1 = np.sqrt(ev["spin1x"] ** 2 + ev["spin1y"] ** 2 + ev["spin1z"] ** 2)
    a2 = np.sqrt(ev["spin2x"] ** 2 + ev["spin2y"] ** 2 + ev["spin2z"] ** 2)
    ln_draw = ev["lnpdraw_mass1_source_mass2_source_redshift_spin1x_spin1y_spin1z_spin2x_spin2y_spin2z"]
    # p(m1, q) = p(m1, m2) m1; p(a, cos tilt, phi) = p(x, y, z) a^2, uniform in phi
    ln_prior = (ln_draw + np.log(ev["mass1_source"]) + 2 * np.log(a1) + 2 * np.log(a2) + 2 * np.log(2 * np.pi)
                - np.log(ev["weights"]))
    arrays.update({
        "injection_mass_1": ev["mass1_source"], "injection_mass_ratio": ev["mass2_source"] / ev["mass1_source"],
        "injection_a_1": a1, "injection_a_2": a2, "injection_cos_tilt_1": ev["spin1z"] / a1,
        "injection_cos_tilt_2": ev["spin2z"] / a2, "injection_redshift": ev["redshift"],
        "injection_prior": np.exp(ln_prior), "injection_dvc_dz": np.asarray(dvc(ev["redshift"])),
        "total_generated": total})
    rz = PowerLawRedshift(z_max=Z_MAX)
    arrays["z_grid"] = np.asarray(rz.zs)
    arrays["z_grid_dvc_dz"] = np.asarray(rz.dvc_dz(rz.zs))
    arrays["z_max"] = Z_MAX
    np.savez(f"{G4}/gwtc4_inputs.npz", **arrays)
    print(f"{len(events)} events, samples per event: min {n.min()}, median {np.median(n):.0f}, max {n.max()}")


if __name__ == "__main__":
    main()
