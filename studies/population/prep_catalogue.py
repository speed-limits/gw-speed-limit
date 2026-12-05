"""The inputs of the Power Law + Peak analysis with our catalogue (IMRPhenomXPHM-SpinTaylor at rung 12, the chosen run
of each event in speed-limits/catalogue, reweighted to the exact likelihood) in place of the LVK's samples, for the
same 69 events and the same injections. Writes gwtc3_plp_inputs_ours.npz in the format of gwtc3_plp_inputs.npz.

Each event of the LVK set (by superevent name) is matched to its GW name by date, and by the median detector-frame
chirp mass where two events share a date. 3194 samples are drawn from each chosen run with the weights of its exact
reweighting (as many as the LVK used). The PE prior in the population variables is that of the runs (uniform in the
detector-frame component masses, d_L^2, uniform spin magnitudes and isotropic tilts):
pi(m1_source, q, z, ...) proportional to m1_source (1 + z)^2 d_L^2 dd_L/dz, the same as the LVK's (checked against
their prior column to 1e-5).

    venv-ref/bin/python prep_catalogue.py
"""
import csv
import json

import h5py
import numpy as np
from astropy import units as u
from astropy.cosmology import Planck15
from gwpopulation.models.redshift import PowerLawRedshift
from huggingface_hub import snapshot_download

from ref_likelihood import PLP

N_SAMPLES = 3194
CATALOGUE = "speed-limits/catalogue"


def main():
    with h5py.File(f"{PLP}_samples.hdf5") as f:
        attrs = f["names"].attrs
        names = [attrs[f"i{i}"].decode() for i in range(69)]
        g = f["original"]
        lvk_mc = [np.median(g["mass_1"][i] * (1 + g["redshift"][i]) * g["mass_ratio"][i] ** 0.6
                            / (1 + g["mass_ratio"][i]) ** 0.2) for i in range(69)]
    root = snapshot_download(CATALOGUE, repo_type="dataset", allow_patterns=["runs.csv"])
    rows = [r for r in csv.DictReader(open(f"{root}/runs.csv")) if "chosen" in r["flags"].split()]
    by_date = {}
    for r in rows:
        by_date.setdefault(r["event"][2:8], []).append(r)
    candidates = []
    for name in names:
        date = name[2:8] if name.startswith("GW") else name[1:7]
        if not by_date.get(date):
            raise KeyError(f"{name}: no event of {date} in the catalogue")
        candidates.append(by_date[date])
    patterns = [f"{r['path']}/{f}" for cands in candidates for r in cands for f in ("samples.npz", "exact.npz")]
    root = snapshot_download(CATALOGUE, repo_type="dataset", allow_patterns=patterns)
    median_mc = lambda r: float(np.median(np.load(f"{root}/{r['path']}/samples.npz")["M_c"]))
    chosen = [min(cands, key=lambda r: abs(median_mc(r) - mc)) for cands, mc in zip(candidates, lvk_mc)]
    ambiguous = {n: [r["event"] for r in cands] for n, cands in zip(names, candidates) if len(cands) > 1}
    zs = np.linspace(1e-5, 4.0, 40000)
    dls = Planck15.luminosity_distance(zs).to(u.Mpc).value
    ddl_dz = np.gradient(dls, zs)
    rng = np.random.default_rng(0)
    keys = ("mass_1", "mass_ratio", "a_1", "a_2", "cos_tilt_1", "cos_tilt_2", "redshift", "prior")
    ev = {k: np.empty((69, N_SAMPLES)) for k in keys}
    matched, ess = [], []
    for i, r in enumerate(chosen):
        s = np.load(f"{root}/{r['path']}/samples.npz")
        e = np.load(f"{root}/{r['path']}/exact.npz")
        w = np.asarray(e["weights"], float)
        ess.append(float(w.sum() ** 2 / (w ** 2).sum()))
        pick = e["index"][rng.choice(len(w), N_SAMPLES, p=w / w.sum())]
        mc, q, dl = s["M_c"][pick], s["q"][pick], s["d_L"][pick]
        z = np.interp(dl, dls, zs)
        m1_det = mc * (1 + q) ** 0.2 / q ** 0.6
        ev["mass_1"][i] = m1_det / (1 + z)
        ev["mass_ratio"][i] = q
        ev["a_1"][i], ev["a_2"][i] = s["a_1"][pick], s["a_2"][pick]
        ev["cos_tilt_1"][i], ev["cos_tilt_2"][i] = np.cos(s["tilt_1"][pick]), np.cos(s["tilt_2"][pick])
        ev["redshift"][i] = z
        ev["prior"][i] = ev["mass_1"][i] * (1 + z) ** 2 * dl ** 2 * np.interp(z, zs, ddl_dz)
        matched.append([names[i], r["event"], r["path"]])
    lvk = dict(np.load("/data/jbga2/gw-speed-limit-pop/gwtc3_plp_inputs.npz"))
    out = {k: v for k, v in lvk.items() if not k.startswith("event_")}
    out.update({f"event_{k}": v for k, v in ev.items()})
    out["event_dvc_dz"] = np.asarray(PowerLawRedshift(z_max=2.3).dvc_dz(ev["redshift"]))
    np.savez("/data/jbga2/gw-speed-limit-pop/gwtc3_plp_inputs_ours.npz", **out)
    json.dump({"matched": matched, "ambiguous_dates": ambiguous, "exact_ess": ess},
              open("/data/jbga2/gw-speed-limit-pop/catalogue_match.json", "w"), indent=1)
    print(f"{len(matched)} events matched; dates with two events: {ambiguous}")
    print(f"ESS of the exact reweighting: min {min(ess):.0f}, median {np.median(ess):.0f}")


if __name__ == "__main__":
    main()
