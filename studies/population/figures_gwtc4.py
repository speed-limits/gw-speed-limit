"""Figures of the GWTC-4.0 reproduction: the published fiducial BBH hyperposterior against ours (runs r1, r2): JSDs per
hyperparameter (seed against seed as the noise floor), the marginals and the primary-mass distribution with its 90%
band.

    JAX_PLATFORMS=cpu python figures_gwtc4.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from gwsl.plotting import C, use_style
from scipy.spatial.distance import jensenshannon

sys.path.insert(0, str(Path(__file__).parent))
from ref_gwtc4 import M_GRID, p_m1_unnorm  # noqa: E402

HERE = Path("/data/jbga2/gw-speed-limit-pop/gwtc4")
KEYS = ["alpha_1", "alpha_2", "break_mass", "mlow_1", "delta_m_1", "mlow_2", "delta_m_2", "lam_0", "lam_1", "mpp_1",
        "sigpp_1", "mpp_2", "sigpp_2", "beta", "mu_chi", "sigma_chi", "mu_spin", "sigma_spin", "xi_spin", "lamb"]
LABELS = {"alpha_1": r"$\alpha_1$", "alpha_2": r"$\alpha_2$", "break_mass": r"$m_{\rm break}$",
          "mlow_1": r"$m_{1,\rm low}$", "delta_m_1": r"$\delta_{m,1}$", "mlow_2": r"$m_{2,\rm low}$",
          "delta_m_2": r"$\delta_{m,2}$", "lam_0": r"$\lambda_0$", "lam_1": r"$\lambda_1$", "mpp_1": r"$\mu_1$",
          "sigpp_1": r"$\sigma_1$", "mpp_2": r"$\mu_2$", "sigpp_2": r"$\sigma_2$", "beta": r"$\beta_q$",
          "mu_chi": r"$\mu_\chi$", "sigma_chi": r"$\sigma_\chi$", "mu_spin": r"$\mu_t$", "sigma_spin": r"$\sigma_t$",
          "xi_spin": r"$\zeta$", "lamb": r"$\kappa$"}
N = 4000
RUNS = sys.argv[1:3] if len(sys.argv) > 2 else ["r3", "r4"]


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


def p_m1(d, m, n=1500):
    out = []
    for j in range(n):
        p = {k: v[j] for k, v in d.items()}
        out.append(p_m1_unnorm(m, p) / np.trapezoid(p_m1_unnorm(M_GRID, p), M_GRID))
    return np.array(out)


def main():
    plt = use_style()
    rng = np.random.default_rng(0)
    lvk = dict(np.load(HERE / "lvk_posterior.npz"))
    i = rng.choice(len(lvk["lamb"]), N)
    pub = {k: lvk[k][i] for k in KEYS}
    r1, r2 = draws(RUNS[0], rng), draws(RUNS[1], rng)
    table = {}
    for k in KEYS:
        lo, hi = np.percentile(np.concatenate([pub[k], r1[k], r2[k]]), [0.5, 99.5])
        table[k] = {"ours vs published": jsd(r1[k], pub[k], lo, hi), "seed 1 vs seed 2": jsd(r1[k], r2[k], lo, hi)}
    for k, row in table.items():
        print(f"{k:11s} " + "  ".join(f"{v:7.2f}" for v in row.values()))
    (HERE / "jsd_mbit.json").write_text(json.dumps(table, indent=1) + "\n")

    fig, axs = plt.subplots(4, 6, figsize=(19, 11.5), gridspec_kw={"hspace": 0.5, "wspace": 0.12})
    for ax, k in zip(axs.flat, KEYS):
        lo, hi = np.percentile(np.concatenate([pub[k], r1[k]]), [0.2, 99.8])
        bins = np.linspace(lo, hi, 40)
        ax.hist(pub[k], bins, density=True, histtype="stepfilled", color="0.8", label="GWTC-4.0 (published)")
        ax.hist(r1[k], bins, density=True, histtype="step", color=C["main"], lw=1.8, label="gwsl, seed 1")
        ax.hist(r2[k], bins, density=True, histtype="step", color=C["comparison"], lw=1.4, ls="--", label="gwsl, seed 2")
        ax.set_xlabel(LABELS[k], fontsize=14)
        ax.set_title(f"{table[k]['ours vs published']:.1f} mbit", fontsize=10)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(labelsize=10)
    for ax in axs.flat[len(KEYS):]:
        ax.set_axis_off()
    h, l = axs.flat[0].get_legend_handles_labels()
    axs.flat[len(KEYS)].legend(h, l, loc="center", frameon=False, fontsize=13)
    fig.savefig(HERE / "marginals.png", bbox_inches="tight", dpi=110)
    plt.close(fig)

    m = np.geomspace(3, 150, 400)
    fig, ax = plt.subplots(figsize=(8, 5))
    for d, col, lab, ls in ((pub, "0.45", "GWTC-4.0 (published)", "-"), (r1, C["main"], "gwsl, seed 1", "-")):
        p = p_m1(d, m)
        lo, med, hi = np.percentile(p, [5, 50, 95], axis=0)
        if col == "0.45":
            ax.fill_between(m, lo, hi, color="0.85", lw=0)
        else:
            ax.plot(m, lo, color=col, lw=0.8, ls=ls)
            ax.plot(m, hi, color=col, lw=0.8, ls=ls)
        ax.plot(m, med, color=col, lw=1.8, ls=ls, label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 0.5)
    ax.set_xlim(3, 150)
    ax.set_xlabel(r"$m_1$ [M$_\odot$, source frame]", fontsize=14)
    ax.set_ylabel(r"$p(m_1)$ (median and 90\%)", fontsize=14)
    ax.legend(frameon=False, fontsize=12)
    fig.savefig(HERE / "mass_spectrum.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
