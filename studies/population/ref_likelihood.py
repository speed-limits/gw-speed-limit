"""The reference: gwpopulation's hyper-likelihood for the GWTC-3 Power Law + Peak analysis, on the LVK's own inputs
(the 69 events x 3194 samples with their PE prior from the population data release, and the O1+O2+O3 BBH sensitivity
injections, found at FAR < 1/yr in O3 or SNR > 10 in O1 and O2). Evaluated at draws of the published hyperposterior
and compared with the log likelihood stored with it. Writes ref_points.json (the points and both values), which the
JAX implementation is checked against.

    venv-ref/bin/python ref_likelihood.py
"""
import json
import time

import h5py
import numpy as np
import pandas as pd
from bilby.hyper.model import Model
from gwpopulation.conversions import convert_to_beta_parameters
from gwpopulation.hyperpe import HyperparameterLikelihood
from gwpopulation.models.mass import SinglePeakSmoothedMassDistribution
from gwpopulation.models.redshift import PowerLawRedshift
from gwpopulation.models.spin import iid_spin_magnitude_beta, iid_spin_orientation_gaussian_isotropic
from gwpopulation.vt import ResamplingVT
from gwpopulation_pipe.vt_helper import load_injection_data

Z = "/data/jbga2/gw-speed-limit-pop/zenodo"
PLP = f"{Z}/analyses/PowerLawPeak/o1o2o3_mass_c_iid_mag_iid_tilt_powerlaw_redshift"
KEYS = ["mass_1", "mass_ratio", "a_1", "a_2", "cos_tilt_1", "cos_tilt_2", "redshift", "prior"]


def posteriors():
    with h5py.File(f"{PLP}_samples.hdf5") as f:
        g = f["original"]
        return [pd.DataFrame({k: g[k][i] for k in KEYS}) for i in range(g["mass_1"].shape[0])]


def models():
    return Model([SinglePeakSmoothedMassDistribution(), iid_spin_magnitude_beta, iid_spin_orientation_gaussian_isotropic,
                  PowerLawRedshift(z_max=2.3)])


def main():
    posts = posteriors()
    injections = load_injection_data(f"{Z}/o1o2o3_bbhpop.hdf5", ifar_threshold=1, snr_threshold=10)
    print(f"{len(posts)} events x {len(posts[0])} samples; {len(injections['mass_1'])} found injections of "
          f"{injections['total_generated']}", flush=True)
    vt = ResamplingVT(model=models(), data=injections, n_events=len(posts))
    lik = HyperparameterLikelihood(posteriors=posts, hyper_prior=models(), selection_function=vt,
                                   conversion_function=convert_to_beta_parameters)
    r = json.load(open(f"{PLP}_result.json"))
    post = r["posterior"]["content"]
    keys = ["alpha", "beta", "mmax", "mmin", "lam", "mpp", "sigpp", "delta_m", "mu_chi", "sigma_chi", "xi_spin",
            "sigma_spin", "lamb", "amax"]
    rng = np.random.default_rng(0)
    rows = []
    t = time.time()
    for i in rng.choice(len(post["alpha"]), 50, replace=False):
        p = {k: float(post[k][i]) for k in keys}
        p["mu_spin"] = 1.0         # the tilt Gaussian is centred on aligned spins in GWTC-3 (a parameter in gwpopulation 1.4)
        rows.append({"parameters": p, "log_likelihood_ref": float(lik.log_likelihood_ratio(dict(p))),
                     "log_likelihood_published": float(post["log_likelihood"][i])})
    t = (time.time() - t) / len(rows)
    d = np.array([r["log_likelihood_ref"] - r["log_likelihood_published"] for r in rows])
    print(f"gwpopulation {t * 1e3:.1f} ms an evaluation; ref - published: mean {d.mean():+.4f}, sd {d.std():.4f}, "
          f"range [{d.min():+.3f}, {d.max():+.3f}]", flush=True)
    json.dump({"points": rows, "ms_per_evaluation": t * 1e3}, open("/data/jbga2/gw-speed-limit-pop/ref_points.json", "w"),
              indent=1)


if __name__ == "__main__":
    main()
