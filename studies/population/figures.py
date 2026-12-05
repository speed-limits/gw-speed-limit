"""Figures and numbers of the population run: the published GWTC-3 hyperposterior against our reproduction (the LVK's
samples, runs d1/d2) and against our catalogue (runs ours1/ours2): JSDs per hyperparameter (with seed against seed as
the noise floor), the marginals, the primary-mass distribution with its 90% band, and the timing.

    JAX_PLATFORMS=cpu python figures.py
"""
import json
from pathlib import Path

import numpy as np
from gwsl.plotting import C, use_style
from scipy.spatial.distance import jensenshannon

HERE = Path("/data/jbga2/gw-speed-limit-pop")
PLP = HERE / "zenodo/analyses/PowerLawPeak/o1o2o3_mass_c_iid_mag_iid_tilt_powerlaw_redshift_result.json"
KEYS = ["alpha", "beta", "mmin", "mmax", "lam", "mpp", "sigpp", "delta_m", "mu_chi", "sigma_chi", "xi_spin",
        "sigma_spin", "lamb"]
LABELS = {"alpha": r"$\alpha$", "beta": r"$\beta_q$", "mmin": r"$m_{\min}$", "mmax": r"$m_{\max}$", "lam": r"$\lambda_{\rm peak}$",
          "mpp": r"$\mu_m$", "sigpp": r"$\sigma_m$", "delta_m": r"$\delta_m$", "mu_chi": r"$\mu_\chi$",
          "sigma_chi": r"$\sigma^2_\chi$", "xi_spin": r"$\zeta$", "sigma_spin": r"$\sigma_t$", "lamb": r"$\kappa$"}
N = 5000


def draws(name, rng):
    z = np.load(HERE / "runs" / name / "samples.npz")
    w = z["weights"] / z["weights"].sum()
    i = rng.choice(len(w), N, p=w)
    return {k: z[k][i].astype(float) for k in KEYS}


def jsd(a, b, lo, hi):
    bins = np.linspace(lo, hi, 41)
    pa, _ = np.histogram(a, bins)
    pb, _ = np.histogram(b, bins)
    return 1e3 * jensenshannon(pa + 1e-12, pb + 1e-12, base=2) ** 2


def p_m1(d, m):
    """The primary-mass distribution of each draw (gwsl.population's, without the mass-ratio part)."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from gwsl.population import M_GRID, M_MAX, _ln_primary, _ln_smoothing, _trapezoid

    grid = jnp.linspace(*M_GRID)

    def one(p):
        f = lambda x: jnp.exp(_ln_primary(x, p) + _ln_smoothing(x, p["mmin"], M_MAX, p["delta_m"]))
        return f(jnp.asarray(m)) / _trapezoid(f(grid), grid)

    return np.asarray(jax.vmap(one)({k: jnp.asarray(v[:2000]) for k, v in d.items()}))


def main():
    plt = use_style()
    rng = np.random.default_rng(0)
    pub_all = json.load(open(PLP))["posterior"]["content"]
    i = rng.choice(len(pub_all["alpha"]), N)
    pub = {k: np.asarray(pub_all[k], float)[i] for k in KEYS}
    sets = {"d1": draws("d1", rng), "d2": draws("d2", rng), "ours1": draws("ours1", rng), "ours2": draws("ours2", rng)}
    table = {}
    for k in KEYS:
        allv = np.concatenate([pub[k]] + [s[k] for s in sets.values()])
        lo, hi = np.percentile(allv, [0.5, 99.5])
        table[k] = {"reproduction vs published": jsd(sets["d1"][k], pub[k], lo, hi),
                    "seed 1 vs seed 2": jsd(sets["d1"][k], sets["d2"][k], lo, hi),
                    "our catalogue vs published": jsd(sets["ours1"][k], pub[k], lo, hi),
                    "our catalogue, seed 1 vs 2": jsd(sets["ours1"][k], sets["ours2"][k], lo, hi)}
    print(f"{'':11s} " + "  ".join(f"{c:>28s}" for c in table["alpha"]))
    for k, row in table.items():
        print(f"{k:11s} " + "  ".join(f"{v:28.2f}" for v in row.values()))
    (HERE / "jsd_mbit.json").write_text(json.dumps(table, indent=1) + "\n")

    fig, axs = plt.subplots(3, 5, figsize=(17, 9.5), gridspec_kw={"hspace": 0.45, "wspace": 0.12})
    for ax, k in zip(axs.flat, KEYS):
        allv = np.concatenate([pub[k], sets["d1"][k], sets["ours1"][k]])
        lo, hi = np.percentile(allv, [0.2, 99.8])
        bins = np.linspace(lo, hi, 40)
        ax.hist(pub[k], bins, density=True, histtype="stepfilled", color="0.8", label="GWTC-3 (published)")
        ax.hist(sets["d1"][k], bins, density=True, histtype="step", color=C["main"], lw=1.8,
                label="reproduction (LVK samples)")
        ax.hist(sets["ours1"][k], bins, density=True, histtype="step", color=C["comparison"], lw=1.6, ls="--",
                label="our catalogue (SpinTaylor)")
        ax.set_xlabel(LABELS[k], fontsize=14)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(labelsize=11)
    ax = axs.flat[13]
    ax.set_axis_off()
    axs.flat[14].set_axis_off()
    handles, labels = axs.flat[0].get_legend_handles_labels()
    ax.legend(handles, labels, loc="center", frameon=False, fontsize=13)
    fig.savefig(HERE / "marginals.png", bbox_inches="tight", dpi=130)
    plt.close(fig)

    m = np.linspace(3, 100, 400)
    fig, ax = plt.subplots(figsize=(8, 5))
    for d, col, lab, ls in ((pub, "0.45", "GWTC-3 (published)", "-"), (sets["d1"], C["main"], "reproduction (LVK samples)", "-"),
                            (sets["ours1"], C["comparison"], "our catalogue (SpinTaylor)", "--")):
        p = p_m1(d, m)
        lo, med, hi = np.percentile(p, [5, 50, 95], axis=0)
        if ls == "-" and col == "0.45":
            ax.fill_between(m, lo, hi, color="0.85", lw=0)
        else:
            ax.plot(m, lo, color=col, lw=0.8, ls=ls)
            ax.plot(m, hi, color=col, lw=0.8, ls=ls)
        ax.plot(m, med, color=col, lw=1.8, ls=ls, label=lab)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 0.3)
    ax.set_xlim(3, 100)
    ax.set_xlabel(r"$m_1$ [M$_\odot$, source frame]", fontsize=14)
    ax.set_ylabel(r"$p(m_1)$ (median and 90\%)", fontsize=14)
    ax.legend(frameon=False, fontsize=12)
    fig.savefig(HERE / "mass_spectrum.png", bbox_inches="tight", dpi=130)
    plt.close(fig)

    runs = {n: json.loads((HERE / "runs" / n / "result.json").read_text()) for n in ("d1", "d2", "e1", "ours1", "ours2")}
    print({n: (round(r["time_sampling"], 1), r["n_likelihood"], round(r["log_evidence"], 2)) for n, r in runs.items()})


if __name__ == "__main__":
    main()
