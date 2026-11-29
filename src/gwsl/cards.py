"""Cards for a folder of results, so that the folder can be put on Hugging Face as it is.

A folder of results holds one folder per run, ``<event>/<waveform>/<rung>/<hardware>/seed<N>``, as written by
``gwsl.run.save``. We refer to an event, waveform and rung together as a *setup*, and the card of a setup puts every
run of it side by side, whatever the seed and the hardware, so that the runs can be compared directly. The cards are
Markdown files, which Hugging Face shows when a folder is opened:

    <root>/README.md                           the card of the whole folder, with one line per setup
    <root>/runs.csv                            one row per run, which the Hugging Face viewer shows as a table
    <root>/<event>/README.md                   the setups of an event
    <root>/<event>/<waveform>/<rung>/README.md the card of a setup: the runs, the posterior and the evidence
    <root>/<event>/<waveform>/<rung>/plots/    its figures

Every card is rebuilt from the saved runs alone (plus the data and the LVK posterior from the dataset), so adding a run
and rebuilding the cards is all that is needed to update them.
"""
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

PARAMETERS = ["M_c", "q", "chi_1", "chi_2", "d_L", "iota", "ra", "dec", "psi", "t_c"]
LABELS = {"M_c": r"$\mathcal{M}$ [M$_\odot$]", "q": r"$q$", "chi_1": r"$\chi_1$", "chi_2": r"$\chi_2$",
          "d_L": r"$d_L$ [Mpc]", "iota": r"$\iota$", "ra": r"$\alpha$", "dec": r"$\delta$", "psi": r"$\psi$",
          "t_c": r"$t_c - t_{\rm trig}$ [ms]"}
NAMES = {"M_c": "detector-frame chirp mass [M<sub>☉</sub>]", "q": "mass ratio", "chi_1": "aligned spin of the primary",
         "chi_2": "aligned spin of the secondary", "d_L": "luminosity distance [Mpc]", "iota": "inclination [rad]",
         "ra": "right ascension [rad]", "dec": "declination [rad]", "psi": "polarisation angle [rad]",
         "t_c": "arrival time at the geocentre minus the trigger time [ms]"}
RUNGS = {"rung1": "the unoptimised analysis: the likelihood on the full frequency grid, marginalised over the phase, "
                  "in double precision, explored with the nested slice sampler"}
N_DRAWS = 200          # posterior draws for the waveform reconstruction
N_JSD = 5000           # equal-weight samples per run for the Jensen-Shannon divergences


def find_runs(root):
    """Every run under ``root``, as a list of dictionaries with the folder of the run (``dir``) and its
    ``result.json`` (``info``), sorted by setup, hardware and seed."""
    runs = [{"dir": p.parent, "info": json.loads(p.read_text())} for p in Path(root).glob("*/*/*/*/seed*/result.json")]
    return sorted(runs, key=lambda r: (*setup_of(r), r["info"]["hardware"]["label"], r["info"]["settings"]["seed"]))


def setup_of(run):
    """The setup of a run: its event, waveform and rung."""
    i = run["info"]
    return i["event"], i["waveform"], i["rung"]


def load_samples(run, keys=PARAMETERS):
    """The samples of the physical parameters of a run (``t_c`` in ms), and their weights."""
    with np.load(run["dir"] / "samples.npz") as z:
        x = {k: np.asarray(z[k], dtype=float) for k in keys}
        w = np.asarray(z["weights"], dtype=float)
    if "t_c" in x:
        x["t_c"] = 1e3 * x["t_c"]
    return x, w / w.sum()


def equal_weight(x, w, n, rng):
    """``n`` samples drawn from weighted samples, with replacement."""
    i = rng.choice(len(w), size=n, p=w)
    return {k: v[i] for k, v in x.items()}


def jsd(a, b, n_grid=300):
    """The Jensen-Shannon divergence between the distributions of two sets of samples [bits], from Gaussian kernel
    density estimates."""
    from scipy.stats import gaussian_kde

    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    if hi <= lo:
        return 0.0
    grid = np.linspace(lo, hi, n_grid)
    p, q = gaussian_kde(a)(grid), gaussian_kde(b)(grid)
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(u, v):
        keep = u > 0
        return np.sum(u[keep] * np.log2(u[keep] / v[keep]))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def lvk_posterior(run):
    """The LVK posterior of the event of a run in the physical parameters used here, and the name of the LVK analysis,
    or ``(None, None)`` if the run's data did not come from the dataset or a folder with the dataset's layout."""
    data = run["info"]["data"]
    event = run["info"]["event"]
    if "revision" in data:
        from huggingface_hub import hf_hub_download

        folder = Path(hf_hub_download(data["source"], f"events/{event}/lvk_posterior.parquet", repo_type="dataset",
                                      revision=data["commit"])).parent
    elif Path(data["source"]).is_dir():
        folder = Path(data["source"])
    else:
        return None, None
    if not (folder / "lvk_posterior.parquet").exists():
        return None, None
    import pyarrow.parquet as pq

    columns = ["chirp_mass", "mass_ratio", "a_1", "a_2", "tilt_1", "tilt_2", "theta_jn", "luminosity_distance", "ra",
               "dec", "psi", "geocent_time"]
    t = pq.read_table(folder / "lvk_posterior.parquet", columns=columns)
    c = {k: t.column(k).to_numpy() for k in columns}
    trigger = run["info"]["analysis"]["trigger_time"]
    x = {"M_c": c["chirp_mass"], "q": c["mass_ratio"], "chi_1": c["a_1"] * np.cos(c["tilt_1"]),
         "chi_2": c["a_2"] * np.cos(c["tilt_2"]), "d_L": c["luminosity_distance"], "iota": c["theta_jn"],
         "ra": c["ra"], "dec": c["dec"], "psi": c["psi"], "t_c": 1e3 * (c["geocent_time"] - trigger)}
    analysis = json.loads((folder / "event.json").read_text())["lvk"]["analysis"] if (folder / "event.json").exists() \
        else "LVK"
    return x, analysis


def reconstruction(run, draws, rng):
    """The whitened data of each detector, and the whitened signal of each posterior draw.

    The phase is not sampled, since the likelihood is marginalised over it, so for each draw we draw the phase from its
    conditional posterior given the other parameters, which is a von Mises distribution. Returns, for each detector,
    the times relative to the trigger [s], the whitened data and the whitened signals (one row per draw), in units of
    the standard deviation of the noise.
    """
    import jax
    import jax.numpy as jnp

    from .data import frequency_domain
    from .detectors import OMEGA_EARTH, detector, project, response, sidereal_time
    from .run import get_event
    from .waveforms import phenomd

    data = run["info"]["data"]
    if "revision" in data:
        event, _ = get_event(run["info"]["event"], data["commit"])
    elif Path(data["source"]).is_dir():
        event, _ = get_event(data["source"])
    else:
        return None
    s = event.settings
    fd = frequency_domain(event)
    f = jnp.asarray(fd.f)
    gmst = sidereal_time(s["trigger_time"])
    t_trigger = s["trigger_time"] - fd.t_start
    dets = [detector(name) for name in event.detectors]

    def signal(p):
        h_plus, h_cross = phenomd(f, p["M_c"], p["q"], p["chi_1"], p["chi_2"], p["d_L"], p["iota"], s["f_ref"])
        out = []
        for det in dets:
            f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], gmst + OMEGA_EARTH * p["t_c"])
            out.append(project(f, h_plus, h_cross, f_plus, f_cross, t_trigger + p["t_c"] + delay))
        return jnp.stack(out)

    p = {k: jnp.asarray(v) for k, v in draws.items()}
    p["t_c"] = p["t_c"] / 1e3
    h = np.asarray(jax.jit(jax.vmap(signal))(p))
    weight = np.stack([4 * fd.df / fd.psd[det] for det in event.detectors])
    d = np.stack([fd.data[det] for det in event.detectors])
    d_h = np.sum(np.conj(d) * weight * h, axis=(1, 2))
    phase = rng.vonmises(-np.angle(d_h), np.abs(d_h))
    h = h * np.exp(1j * phase)[:, None, None]
    out = {}
    duration = s["duration"]
    for j, det in enumerate(event.detectors):
        rate = event.strain[det][2]
        n = round(duration * rate)
        args = (round(fd.f[0] / fd.df), np.sqrt(fd.psd[det] * duration / 2), n)
        out[det] = {"t": fd.t_start + np.arange(n) / rate - s["trigger_time"], "data": _whiten(d[j], *args),
                    "model": _whiten(h[:, j], *args)}
    return out


def _whiten(x, i0, norm, n):
    """The whitened time series of a Fourier transform held from frequency bin i0 on, for a segment of n samples, in
    units of the standard deviation of the noise (norm is the square root of S_n T / 2)."""
    full = np.zeros(x.shape[:-1] + (n // 2 + 1,), complex)
    full[..., i0:i0 + x.shape[-1]] = x / norm
    return np.fft.irfft(full, n) * np.sqrt(n)


def plot_posterior(runs, samples, lvk, rec, path):
    """The posterior of every run of a setup over the LVK posterior, with the reconstruction in the top right."""
    import corner
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from .plotting import C, use_style

    plt = use_style()
    keys = PARAMETERS
    tex = plt.rcParams["text.usetex"]
    rng = np.random.default_rng(0)
    pooled = _pool([equal_weight(x, w, 20000, rng) for x, w in samples])
    ranges = []
    for k in keys:
        lo, hi = np.quantile(pooled[k], [0.002, 0.998])
        if lvk is not None:
            a, b = np.quantile(lvk[k], [0.002, 0.998])
            lo, hi = min(lo, a), max(hi, b)
        pad = 0.05 * (hi - lo)
        ranges.append((lo - pad, hi + pad))
    fig = plt.figure(figsize=(2.0 * 13, 2.0 * 13))
    common = {"fig": fig, "labels": [LABELS[k] for k in keys], "range": ranges, "bins": 30, "smooth": 1.0, "levels": (0.68, 0.95),
                  "plot_datapoints": False, "max_n_ticks": 3, "label_kwargs": {"fontsize": 26}, "labelpad": 0.08}
    if lvk is not None:
        i = rng.choice(len(lvk["M_c"]), min(len(lvk["M_c"]), 20000), replace=False)
        corner.corner(np.column_stack([lvk[k][i] for k in keys]), color=C["reference"], fill_contours=True,
                      hist_kwargs={"density": True, "histtype": "stepfilled", "alpha": 0.6, "lw": 0}, **common)
    for x, w in samples:
        corner.corner(np.column_stack([x[k] for k in keys]), weights=w, color=C["main"], plot_density=False,
                      fill_contours=False, no_fill_contours=True, contour_kwargs={"linewidths": 1.5},
                      hist_kwargs={"density": True, "histtype": "step", "lw": 1.5}, **common)
    for ax in fig.axes:
        ax.tick_params(labelsize=16)
        try:
            ax.ticklabel_format(useOffset=False)
        except AttributeError:
            pass
    info = runs[0]["info"]
    dets = info["analysis"]["detectors"]
    left, right, top, bottom = 0.50, 0.985, 0.93, 0.62
    if rec is not None:
        nd = len(dets)
        h = (top - bottom) / nd
        mc = np.median(pooled["M_c"])
        t_lo = -float(np.clip(2.18 * (1.21 / mc) ** (5 / 3) * (100 / 40.0) ** (8 / 3), 0.15, 0.4))
        tm = np.median(pooled["t_c"]) / 1e3
        axs = []
        for j, det in enumerate(dets):
            ax = fig.add_axes([left, top - (j + 1) * h + 0.012, right - left, h - 0.024],
                              sharex=axs[0] if axs else None)
            r = rec[det]
            m = (r["t"] > tm + t_lo - 0.05) & (r["t"] < tm + 0.1)
            ax.plot(r["t"][m], r["data"][m], color=C["data"], lw=1.0)
            lo, med, hi = np.percentile(r["model"][:, m], [5, 50, 95], axis=0)
            ax.fill_between(r["t"][m], lo, hi, color=C["main"], alpha=0.5, lw=0)
            ax.plot(r["t"][m], med, color=C["truth"], lw=1.0)
            ax.set_xlim(tm + t_lo, tm + 0.05)
            ax.text(0.015, 0.92, det, transform=ax.transAxes, fontsize=24, va="top")
            ax.set_ylabel(r"whitened strain [$\sigma$]", fontsize=22)
            ax.tick_params(labelsize=18)
            if j < nd - 1:
                plt.setp(ax.get_xticklabels(), visible=False)
            axs.append(ax)
        axs[-1].set_xlabel(r"$t - t_{\rm trig}$ [s]", fontsize=22)
    pct = r"\%" if tex else "%"
    handles = [Line2D([], [], color=C["main"], lw=2, label=f"{info['waveform']}, {_rung(info['rung'])}: each run"),
               Patch(color=C["main"], alpha=0.5, lw=0, label=f"its waveform, 90{pct} of the posterior")]
    if rec is not None:
        handles.append(Line2D([], [], color=C["data"], lw=2, label="whitened data"))
    if lvk is not None:
        handles.append(Patch(color=C["reference"], alpha=0.6, lw=0, label=_tex(f"LVK, {runs[0]['lvk_analysis']}", tex)))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left, bottom - 0.035), fontsize=22, frameon=False)
    hardware = sorted({r["info"]["hardware"]["name"] for r in runs})
    fig.text(left, 0.995, _tex(info["event"], tex), fontsize=40, va="top")
    fig.text(left, 0.968, _tex(f"{info['waveform']}, {_rung(info['rung'])}, {'+'.join(dets)}; {len(runs)} "
                               f"run{'s' if len(runs) > 1 else ''} on {', '.join(hardware)}", tex), fontsize=22, va="top")
    fig.savefig(path, dpi=55, bbox_inches=None)
    plt.close(fig)


def plot_runs(runs, path):
    """The evidence and the sampling time of every run of a setup, grouped by hardware."""
    from .plotting import C, use_style

    plt = use_style()
    tex = plt.rcParams["text.usetex"]
    labels = sorted({r["info"]["hardware"]["label"] for r in runs})
    x, ticks, groups, pos = [], [], [], 0
    for label in labels:
        group = [r for r in runs if r["info"]["hardware"]["label"] == label]
        groups.append((pos, pos + len(group) - 1, group[0]["info"]["hardware"]["name"]))
        for r in group:
            x.append(pos)
            ticks.append(str(r["info"]["settings"]["seed"]))
            pos += 1
        pos += 1
    ordered = [r for label in labels for r in runs if r["info"]["hardware"]["label"] == label]
    t = np.array([r["info"]["time_sampling"] for r in ordered])
    minutes = t.max() > 600
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
    a.errorbar(x, [r["info"]["log_evidence"] for r in ordered], [r["info"]["log_evidence_error"] for r in ordered],
               fmt="o", color=C["main"], ms=7, capsize=0, lw=2)
    b.plot(x, t / 60 if minutes else t, "o", color=C["main"], ms=7)
    a.ticklabel_format(axis="y", useOffset=False)
    a.set_ylabel(r"$\ln Z$")
    b.set_ylabel(r"$t_{\rm sampling}$ [min]" if minutes else r"$t_{\rm sampling}$ [s]")
    b.set_ylim(0, 1.2 * (t.max() / 60 if minutes else t.max()))
    for ax in (a, b):
        ax.set_xticks(x, ticks)
        ax.set_xlabel("seed")
        ax.set_xlim(-0.8, pos - 1.2)
        ax.minorticks_off()
        for lo, hi, name in groups:
            ax.text((lo + hi) / 2, 0.04, _tex(name.replace("NVIDIA ", ""), tex), transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def setup_card(root, runs, rng=None, figures=True):
    """Write the card and the figures of one setup, and return a summary of it for the cards above."""
    rng = np.random.default_rng(0) if rng is None else rng
    event, waveform, rung = setup_of(runs[0])
    folder = Path(root) / event / waveform / rung
    samples = [load_samples(r) for r in runs]
    lvk, analysis = lvk_posterior(runs[0])
    runs[0]["lvk_analysis"] = analysis
    draws = [equal_weight(x, w, N_JSD, rng) for x, w in samples]
    pooled = _pool(draws)
    worst = {k: max((jsd(a[k], b[k]) for a, b in combinations(draws, 2)), default=None) for k in PARAMETERS}
    if figures:
        (folder / "plots").mkdir(parents=True, exist_ok=True)
        i = rng.choice(len(pooled["M_c"]), N_DRAWS, replace=False)
        rec = reconstruction(runs[0], {k: v[i] for k, v in pooled.items()}, rng)
        plot_posterior(runs, samples, lvk, rec, folder / "plots" / "posterior.png")
        plot_runs(runs, folder / "plots" / "runs.png")
    info = runs[0]["info"]
    a = info["analysis"]
    lines = [f"# {event}: {waveform}, {_rung(rung)}", ""]
    lines += [(f"This card collects every run of {waveform} at {_rung(rung)} of the ladder ({RUNGS.get(rung, rung)}) on "
              f"{event}, i.e. {_count(len(runs), 'run')} on {_hardware_list(runs)}. Every run uses the same data and the "
              f"same analysis settings, which are those of the LVK analysis of the event, and differs from the others "
              f"only in its seed, its hardware and possibly the version of the code. {_data(info)}"), ""]
    lines += [(f"The analysis uses {'+'.join(a['detectors'])}, a segment of {a['duration']:g} s ending "
              f"{a['post_trigger_duration']:g} s after the trigger time (GPS {a['trigger_time']}), the band "
              f"{_band(a)} and a reference frequency of {a['f_ref']:g} Hz. The ranges of the prior are "
              f"{_prior(a['prior'])}. The sampler settings are {_settings(info['settings'])}."), ""]
    differ = _differences(runs)
    if differ:
        lines += [f"The runs do not all share the same {', '.join(differ)}, so they are not strictly comparable.", ""]
    lines += ["## Runs", "",
              "| Hardware | Seed | ln Z | Iterations | Effective sample size | Sampling | Compilation | Code | Finished |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        i = r["info"]
        lines.append(f"| {i['hardware']['name']} | [{i['settings']['seed']}]({_rel(r['dir'], folder)}) | "
                     f"{i['log_evidence']:.2f} ± {i['log_evidence_error']:.2f} | {i['n_iterations']} | "
                     f"{i['ess']:,.0f} | {_duration(i['time_sampling'])} | {_duration(i['time_compile'])} | "
                     f"`{(i['code']['commit'] or 'unknown')[:7]}` | {i['finished'][:10]} |")
    lines += [""]
    hw = _by_hardware(runs)
    lines += [" ".join(f"On {name}, the {len(rs)} run{'s' if len(rs) > 1 else ''} took "
                       f"{_duration(np.median([r['info']['time_sampling'] for r in rs]))} of sampling"
                       f"{' (median)' if len(rs) > 1 else ''}"
                       + (f", and their evidences have a standard deviation of "
                          f"{np.std([r['info']['log_evidence'] for r in rs], ddof=1):.2f}." if len(rs) > 1 else ".")
                       for name, rs in hw.items()), ""]
    if figures:
        lines += ["![The evidence and the sampling time of every run](plots/runs.png)", ""]
    lines += ["## Posterior", ""]
    if figures:
        lines += ["![The posterior of every run](plots/posterior.png)", "",
                  (f"Each orange contour (68% and 95%) and histogram is one run, and the grey ones are the LVK "
                  f"posterior{f' ({analysis})' if analysis else ''}, which uses a different waveform model and so is "
                  f"not expected to agree exactly. The LVK inclination is the angle between the total angular momentum "
                  f"and the line of sight, θ<sub>JN</sub>, and its aligned spins are the projections of the spin "
                  f"vectors. Top right: the whitened data and the whitened signal of {N_DRAWS} draws from the "
                  f"posterior of all the runs together (the band holds 90% of them, and the black line is the median), "
                  f"with the phase drawn from its conditional posterior since the likelihood is marginalised over it."),
                  ""]
    lines += ["| Parameter | All runs | LVK | Largest JSD between two runs [bits] |", "|---|---|---|---|"]
    for k in PARAMETERS:
        lines.append(f"| {NAMES[k]} | {_interval(pooled[k])} | {_interval(lvk[k]) if lvk is not None else '-'} | "
                     f"{f'{worst[k]:.4f}' if worst[k] is not None else '-'} |")
    lines += ["", ("Medians and 90% intervals. The Jensen-Shannon divergences are between the one-dimensional "
                  f"marginals of each pair of runs, from {N_JSD} samples of each, so that two runs that sample the same "
                  "posterior give a small value set by the number of samples."), ""]
    lines += ["## Files", "",
              ("Each run is a folder `<hardware>/seed<N>/` holding `result.json`, with everything needed to say exactly "
              "what was run (the data and their sha256, the analysis settings and prior, the code, its environment "
              "and the hardware), and `samples.npz`, with the samples in the sampled coordinates and in the physical "
              "parameters, their posterior weights, log likelihoods and log prior densities."), "",
              "```python", "import numpy as np", "", f"samples = np.load(\"{_rel(runs[0]['dir'], folder)}/samples.npz\")",
              "weights = samples[\"weights\"]", "```", ""]
    (folder / "README.md").write_text("\n".join(lines))
    return {"event": event, "waveform": waveform, "rung": rung, "runs": runs, "folder": folder,
            "hardware": {name: rs for name, rs in hw.items()}}


def event_card(root, event, setups):
    """Write the card of an event, with one line per setup."""
    lines = [f"# {event}", "", (f"The results for {event}, one setup (a waveform and a rung of the ladder) per line. "
             "Each setup has its own card, with every run of it."), "",
             "| Waveform | Rung | Runs | Hardware | ln Z | Sampling (median) |", "|---|---|---|---|---|---|"]
    for s in setups:
        lines.append(_setup_row(s, Path(root) / event))
    (Path(root) / event / "README.md").write_text("\n".join(lines) + "\n")


def dataset_card(root, setups, repo_id=None):
    """Write the card of the whole folder, and ``runs.csv``."""
    root = Path(root)
    repo_id = repo_id or "<namespace>/<name>"
    columns = ["event", "waveform", "rung", "hardware", "seed", "log_evidence", "log_evidence_error", "n_iterations",
               "ess", "time_sampling", "time_compile", "code_commit", "data_revision", "finished", "path"]
    with open(root / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for s in setups:
            for r in s["runs"]:
                i = r["info"]
                w.writerow([i["event"], i["waveform"], i["rung"], i["hardware"]["label"], i["settings"]["seed"],
                            f"{i['log_evidence']:.4f}", f"{i['log_evidence_error']:.4f}", i["n_iterations"],
                            f"{i['ess']:.1f}", f"{i['time_sampling']:.2f}", f"{i['time_compile']:.2f}",
                            i["code"]["commit"], i["data"].get("revision", i["data"]["source"]), i["finished"],
                            _rel(r["dir"], root)])
    n_runs = sum(len(s["runs"]) for s in setups)
    lines = ["---", "license: cc-by-4.0", "pretty_name: gw-speed-limit, the ladder", "tags:", "- gravitational-waves",
             "- parameter-estimation", "- nested-sampling", "configs:", "- config_name: default", "  data_files:",
             "  - split: train", "    path: runs.csv", "---", "",
             "# gw-speed-limit: the ladder", "",
             ("The results of the ladder of [gw-speed-limit](https://github.com/speed-limits/gw-speed-limit), i.e. "
             "every rung of every ladder, each run on several seeds and on several kinds of hardware so that both the "
             "posteriors and the run times can be compared. The data for every event come from "
             "[speed-limits/lvk-catalogue](https://huggingface.co/datasets/speed-limits/lvk-catalogue), and every "
             "run records the revision of the dataset it used."), "",
             (f"At present there {'is' if len(setups) == 1 else 'are'} {_count(len(setups), 'setup')} and "
             f"{_count(n_runs, 'run')}:"), "",
             "| Event | Waveform | Rung | Runs | Hardware | ln Z | Sampling (median) |", "|---|---|---|---|---|---|---|"]
    for s in setups:
        lines.append(f"| [{s['event']}]({s['event']}) " + _setup_row(s, root))
    lines += ["", "## Layout", "", "```",
              "README.md                                 this card",
              "runs.csv                                  one row per run",
              "<event>/README.md                         the setups of an event",
              "<event>/<waveform>/<rung>/README.md       every run of a setup: the runs, the posterior and the evidence",
              "<event>/<waveform>/<rung>/plots/          its figures",
              "<event>/<waveform>/<rung>/<hardware>/seed<N>/",
              "  result.json                             what was run, on what, and the evidence and run times",
              "  samples.npz                             samples, posterior weights, log likelihoods and log priors",
              "```", "",
              ("The hardware folders are named by a short label of the chip, e.g. `rtx-4500-ada` or `a100-sxm4-80gb` for "
              "a GPU, and `intel-core-i9-14900k-16t` for a CPU with 16 threads. The runs of a setup can be downloaded "
              "as follows:"), "",
              "```python", "from huggingface_hub import snapshot_download", "",
              f"root = snapshot_download(\"{repo_id}\", repo_type=\"dataset\", "
              f"allow_patterns=\"{setups[0]['event']}/{setups[0]['waveform']}/{setups[0]['rung']}/*\")"
              if setups else "", "```", "",
              "The cards are made from the saved runs by `gwsl cards`, and the folder is uploaded by `gwsl publish`.",
              ""]
    (root / "README.md").write_text("\n".join(lines))


def build(root, repo_id=None, figures=True, log=print):
    """Write every card under ``root``."""
    runs = find_runs(root)
    keys = sorted({setup_of(r) for r in runs})
    setups = []
    for key in keys:
        log(f"{'/'.join(key)}: {sum(setup_of(r) == key for r in runs)} runs")
        setups.append(setup_card(root, [r for r in runs if setup_of(r) == key], figures=figures))
    for event in sorted({s["event"] for s in setups}):
        event_card(root, event, [s for s in setups if s["event"] == event])
    dataset_card(root, setups, repo_id)
    return setups


def publish(root, repo_id, private=True, message=None):
    """Upload a folder of results with its cards to a dataset on Hugging Face, creating the dataset if needed."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    return api.upload_folder(folder_path=str(root), repo_id=repo_id, repo_type="dataset",
                             commit_message=message or "Update the results and their cards")


def _hardware_list(runs):
    names = list(dict.fromkeys(r["info"]["hardware"]["name"] for r in runs))
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + f" and {names[-1]}"


def _pool(draws):
    """Equal-weight samples of several runs put together."""
    return {k: np.concatenate([d[k] for d in draws]) for k in draws[0]}


def _rung(rung):
    return rung.replace("rung", "rung ")


def _tex(text, tex):
    return text.replace("_", r"\_") if tex else text


def _rel(path, start):
    return Path(path).relative_to(start).as_posix()


def _count(n, word):
    return f"{n} {word}{'s' if n != 1 else ''}"


def _duration(t):
    if t < 120:
        return f"{t:.1f} s"
    if t < 7200:
        return f"{t / 60:.1f} min"
    return f"{t / 3600:.1f} h"


def _interval(x):
    lo, med, hi = np.quantile(x, [0.05, 0.5, 0.95])
    width = min(med - lo, hi - med)
    digits = max(0, 1 - int(np.floor(np.log10(width)))) if width > 0 else 2
    return f"{med:.{digits}f}<sup>+{hi - med:.{digits}f}</sup><sub>−{med - lo:.{digits}f}</sub>"


def _by_hardware(runs):
    out = {}
    for r in runs:
        out.setdefault(r["info"]["hardware"]["name"], []).append(r)
    return out


def _setup_row(s, start):
    runs = s["runs"]
    z = [r["info"]["log_evidence"] for r in runs]
    times = "; ".join(f"{name.replace('NVIDIA ', '')}: {_duration(np.median([r['info']['time_sampling'] for r in rs]))}"
                      for name, rs in s["hardware"].items())
    lnz = f"{np.mean(z):.2f} ± {np.std(z, ddof=1):.2f}" if len(z) > 1 else f"{z[0]:.2f}"
    return (f"| {s['waveform']} | [{_rung(s['rung'])}]({_rel(s['folder'], start)}) | {len(runs)} | "
            f"{', '.join(n.replace('NVIDIA ', '') for n in s['hardware'])} | {lnz} | {times} |")


def _data(info):
    d = info["data"]
    if "revision" in d:
        return (f"The data are those of [{d['source']}](https://huggingface.co/datasets/{d['source']}) at revision "
                f"`{d['revision']}` (commit `{d['commit'][:12]}`).")
    return f"The data were read from `{d['source']}`."


def _band(a):
    lo, hi = set(a["f_min"].values()), set(a["f_max"].values())
    if len(lo) == 1 and len(hi) == 1:
        return f"{lo.pop():g}-{hi.pop():g} Hz"
    return ", ".join(f"{det} {a['f_min'][det]:g}-{a['f_max'][det]:g} Hz" for det in a["detectors"])


def _prior(p):
    return (f"a detector-frame chirp mass from {p['M_c'][0]:.2f} to {p['M_c'][1]:.2f} solar masses, a mass ratio above "
            f"{p['q_min']:g}, spin magnitudes below {p['a_max']:g}, a luminosity distance from {p['d_L'][0]:g} to "
            f"{p['d_L'][1]:g} Mpc and an arrival time within {p['t_c'][0]:+.3g} to {p['t_c'][1]:+.3g} s of the trigger")


def _settings(s):
    return ", ".join(f"`{k}={v}`" for k, v in s.items() if k != "seed")


def _differences(runs):
    """The parts of the record that should be shared by every run of a setup, but are not."""
    out = []
    first = runs[0]["info"]
    checks = {"data": lambda i: {k: v for k, v in i["data"].items() if k != "source"},
              "analysis settings": lambda i: i["analysis"],
              "sampler settings": lambda i: {k: v for k, v in i["settings"].items() if k != "seed"}}
    for name, get in checks.items():
        if any(get(r["info"]) != get(first) for r in runs[1:]):
            out.append(name)
    return out
