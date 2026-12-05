"""The inputs of the GWTC-3 Power Law + Peak analysis as arrays, made with gwpopulation's own code so that the JAX
likelihood and the reference see the same numbers: the 69 events x 3194 samples with their PE prior, the found
injections and their draw prior as gwpopulation_pipe loads them, and dV_c/dz (Planck15, as gwpopulation's redshift
model computes it) at every sample, every injection and on the grid of the redshift normalisation. Writes
gwtc3_plp_inputs.npz.

    venv-ref/bin/python prep_data.py
"""
import numpy as np
from gwpopulation.models.redshift import PowerLawRedshift
from gwpopulation_pipe.vt_helper import load_injection_data

from ref_likelihood import KEYS, Z, posteriors

Z_MAX = 2.3


def main():
    posts = posteriors()
    ev = {k: np.stack([p[k].to_numpy() for p in posts]) for k in KEYS}
    inj = load_injection_data(f"{Z}/o1o2o3_bbhpop.hdf5", ifar_threshold=1, snr_threshold=10)
    inj = {k: np.asarray(v) for k, v in inj.items()}
    rz = PowerLawRedshift(z_max=Z_MAX)
    dvc = lambda z: np.asarray(rz.dvc_dz(np.asarray(z)))
    out = {f"event_{k}": v for k, v in ev.items()}
    out["event_dvc_dz"] = dvc(ev["redshift"])
    for k in ("mass_1", "mass_ratio", "a_1", "a_2", "cos_tilt_1", "cos_tilt_2", "redshift", "prior"):
        out[f"injection_{k}"] = inj[k]
    out["injection_dvc_dz"] = dvc(inj["redshift"])
    out["total_generated"] = np.asarray(float(inj["total_generated"]))
    out["z_grid"] = np.asarray(rz.zs)
    out["z_grid_dvc_dz"] = dvc(rz.zs)
    out["z_max"] = np.asarray(Z_MAX)
    np.savez("/data/jbga2/gw-speed-limit-pop/gwtc3_plp_inputs.npz", **out)
    print({k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
