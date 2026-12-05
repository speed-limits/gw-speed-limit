"""A float64 numpy version of the GWTC-4.0 fiducial BBH model (the equations of arXiv:2508.18083, appendix B), checked
against the columns of the LVK's hyperposterior: the selection efficiency mu (the same injections, so it must agree to
the precision of the normalisation grids) and the per-event ln BF (O4a events, where we have their samples; the
O1-O3 samples differ by their Monte Carlo draws). Writes gwtc4/ref_points.json for the JAX checks.

    venv-ref/bin/python ref_gwtc4.py [n points]
"""
import json
import sys

import numpy as np
from scipy.special import erf, logsumexp

G4 = "/data/jbga2/gw-speed-limit-pop/gwtc4"
FIDUCIAL = f"{G4}/zenodo/BBHMassSpinRedshift_BrokenPowerLawTwoPeaks_GaussianComponentSpins_PowerLawRedshift.h5"
M_HIGH = 300.0
M_GRID = np.geomspace(3.0, M_HIGH, 1000)
Q_GRID = np.linspace(0.001, 1.0, 500)
M_Q_GRID = np.geomspace(3.0, M_HIGH, 1000)
HYPER = ("alpha_1", "alpha_2", "break_mass", "mlow_1", "delta_m_1", "mlow_2", "delta_m_2", "lam_0", "lam_1", "mpp_1",
         "sigpp_1", "mpp_2", "sigpp_2", "beta", "mu_chi", "sigma_chi", "mu_spin", "sigma_spin", "xi_spin", "lamb")


def taper(m, low, delta):
    out = np.zeros_like(m)
    inside = (m > low) & (m < low + delta)
    x = m[inside] - low
    with np.errstate(over="ignore"):
        out[inside] = 1 / (1 + np.exp(delta / x + delta / (x - delta)))
    out[m >= low + delta] = 1.0
    return out


def truncnorm(x, mu, sigma, low, high):
    norm = 0.5 * (erf((high - mu) / (np.sqrt(2) * sigma)) - erf((low - mu) / (np.sqrt(2) * sigma)))
    p = np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma * norm)
    return np.where((x >= low) & (x <= high), p, 0.0)


def broken_powerlaw(m, a1, a2, mb, low, high):
    norm = mb * ((1 - (low / mb) ** (1 - a1)) / (1 - a1) + ((high / mb) ** (1 - a2) - 1) / (1 - a2))
    p = np.where(m < mb, (m / mb) ** -a1, (m / mb) ** -a2) / norm
    return np.where((m >= low) & (m < high), p, 0.0)


def p_m1_unnorm(m, p):
    bp = broken_powerlaw(m, p["alpha_1"], p["alpha_2"], p["break_mass"], p["mlow_1"], M_HIGH)
    g1 = truncnorm(m, p["mpp_1"], p["sigpp_1"], p["mlow_1"], np.inf)
    g2 = truncnorm(m, p["mpp_2"], p["sigpp_2"], p["mlow_1"], np.inf)
    mix = p["lam_0"] * bp + p["lam_1"] * g1 + (1 - p["lam_0"] - p["lam_1"]) * g2
    return mix * taper(m, p["mlow_1"], p["delta_m_1"])


def p_q_unnorm(q, m1, p):
    return np.where(q <= 1, q ** p["beta"], 0.0) * taper(m1 * q, p["mlow_2"], p["delta_m_2"])


class Model:
    def __init__(self, z_grid, z_grid_dvc):
        self.z_grid, self.z_grid_dvc = z_grid, z_grid_dvc

    def __call__(self, x, p):
        m1, q, z = x["mass_1"], x["mass_ratio"], x["redshift"]
        norm_m = np.trapezoid(p_m1_unnorm(M_GRID, p), M_GRID)
        norm_q = np.trapezoid(p_q_unnorm(Q_GRID[:, None], M_Q_GRID[None, :], p), Q_GRID, axis=0)
        out = p_m1_unnorm(m1, p) / norm_m
        nq = np.interp(m1, M_Q_GRID, norm_q)
        out = out * np.where(nq > 0, p_q_unnorm(q, m1, p) / np.where(nq > 0, nq, 1.0), 0.0)
        for a in ("a_1", "a_2"):
            out = out * truncnorm(x[a], p["mu_chi"], p["sigma_chi"], 0.0, 1.0)
        t = truncnorm(x["cos_tilt_1"], p["mu_spin"], p["sigma_spin"], -1, 1) * truncnorm(
            x["cos_tilt_2"], p["mu_spin"], p["sigma_spin"], -1, 1)
        out = out * (p["xi_spin"] * t + (1 - p["xi_spin"]) / 4)
        norm_z = np.trapezoid(self.z_grid_dvc * (1 + self.z_grid) ** (p["lamb"] - 1), self.z_grid)
        out = out * np.where(z <= self.z_grid[-1], x["dvc_dz"] * (1 + z) ** (p["lamb"] - 1) / norm_z, 0.0)
        return out


def main():
    import h5py

    n_points = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    d = np.load(f"{G4}/gwtc4_inputs.npz")
    model = Model(d["z_grid"], d["z_grid_dvc_dz"])
    keys = ("mass_1", "mass_ratio", "a_1", "a_2", "cos_tilt_1", "cos_tilt_2", "redshift", "dvc_dz", "prior")
    inj = {k: d[f"injection_{k}"] for k in keys}
    off = d["event_offsets"]
    ev = {k: d[f"event_{k}"] for k in keys}
    with h5py.File(FIDUCIAL) as h:
        hp = [x.decode() if isinstance(x, bytes) else x for x in h.attrs["hyperparameters"]]
        s = h["posterior/hyperparameter_samples"][:]
    post = {k: s[:, i] for i, k in enumerate(hp)}
    idx = np.random.default_rng(1).choice(len(s), n_points, replace=False)
    n_ev = len(off) - 1
    points, diffs = [], []
    for j in idx:
        p = {k: float(post[k][j]) for k in HYPER}
        w = model(inj, p) / inj["prior"]
        mu = w.sum() / d["total_generated"]
        pw = model(ev, p) / ev["prior"]
        ln_bf = np.array([np.log(np.mean(pw[off[i]:off[i + 1]])) for i in range(n_ev)])
        theirs = np.array([post[f"ln_bf_{i}"][j] for i in range(n_ev)])
        points.append({"parameters": p, "mu": mu, "mu_lvk": float(post["selection"][j]),
                       "ln_bf": ln_bf.tolist(), "ln_bf_lvk": theirs.tolist(),
                       "log_likelihood_lvk": float(post["log_likelihood"][j]),
                       "log_likelihood": float(ln_bf.sum() - n_ev * np.log(mu))})
        diffs.append(ln_bf - theirs)
        o4 = ln_bf[69:] - theirs[69:]
        o3 = ln_bf[:69] - theirs[:69]
        print(f"mu/mu_lvk - 1 = {mu / post['selection'][j] - 1:+.2e}   ln BF - LVK: O4a mean {o4.mean():+.4f} "
              f"sd {o4.std():.4f} max|.| {np.abs(o4).max():.3f};  O1-O3 mean {o3.mean():+.3f} sd {o3.std():.3f}",
              flush=True)
    diffs = np.array(diffs)
    print("per-event ln BF - LVK, spread over the points: O4a max sd %.4f, O1-O3 max sd %.4f"
          % (diffs[:, 69:].std(0).max(), diffs[:, :69].std(0).max()))
    json.dump({"points": points}, open(f"{G4}/ref_points.json", "w"))


if __name__ == "__main__":
    main()
