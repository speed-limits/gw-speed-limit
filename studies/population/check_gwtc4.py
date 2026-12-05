"""gwsl.population_gwtc4 against the numpy reference of ref_gwtc4.py (on the same 1993 samples an event), in double
and single precision, at points of the LVK's hyperposterior; its selection terms against the LVK's columns (mu and
N_eff of the injections, which are the same); and its time for a batch of points.

    python check_gwtc4.py
"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from gwsl.population_gwtc4 import KEYS, PRIOR, load_inputs, log_likelihood_fn  # noqa: E402

sys.path.insert(0, "/data/jbga2/projects/gw-speed-limit-pop/studies/population")
from ref_gwtc4 import G4, Model  # noqa: E402

PATH = f"{G4}/gwtc4_inputs.npz"


def reference(p, d, pick):
    """ln L, mu and the variance with the numpy model, on the samples of ``pick``."""
    model = Model(d["z_grid"], d["z_grid_dvc_dz"])
    ev = {k: d[f"event_{k}"][pick] for k in KEYS + ("dvc_dz", "prior")}
    inj = {k: d[f"injection_{k}"] for k in KEYS + ("dvc_dz", "prior")}
    w = model(ev, p) / ev["prior"]
    n = pick.shape[1]
    ln_bf = np.log(w.mean(1))
    var_ev = (n * (w ** 2).sum(1) / w.sum(1) ** 2 - 1) / (n - 1)
    s = model(inj, p) / inj["prior"]
    ng = d["total_generated"]
    mu = s.sum() / ng
    var_mu = (ng * (s ** 2).sum() / s.sum() ** 2 - 1) / (ng - 1)
    return ln_bf.sum() - len(ln_bf) * np.log(mu), mu, var_ev.sum() + len(ln_bf) ** 2 * var_mu, var_mu


def main():
    d = np.load(PATH)
    off = d["event_offsets"]
    rng = np.random.default_rng(0)
    pick = np.stack([rng.choice(np.arange(a, b), int(np.diff(off).min()), replace=False) for a, b in zip(off[:-1], off[1:])])
    post = dict(np.load(f"{G4}/lvk_posterior.npz"))
    idx = np.random.default_rng(2).choice(len(post["log_likelihood"]), 12, replace=False)
    pts = {k: post[k][idx] for k in PRIOR}
    ref = [reference({k: float(v[j]) for k, v in pts.items()}, d, pick) for j in range(len(idx))]
    ref_ll = np.array([r[0] for r in ref])
    print("numpy reference against the LVK's columns:")
    print("  mu / mu_LVK - 1:", np.array([r[1] / post["selection"][j] - 1 for r, j in zip(ref, idx)]).round(7))
    print("  N_eff(mu) / N_eff_LVK - 1:", np.array([1 / r[3] / post["pdet_n_effective"][j] - 1
                                                     for r, j in zip(ref, idx)]).round(7))
    print("  variance (ours, LVK):", np.array([[r[2], post["variance"][j]] for r, j in zip(ref, idx)]).round(3).tolist())
    dl = ref_ll - post["log_likelihood"][idx]
    print(f"  ln L - ln L_LVK: mean {dl.mean():.3f}, sd {dl.std():.3f} (a constant from the PE prior normalisation "
          f"and Monte Carlo noise)")
    print("device", jax.devices()[0], flush=True)
    for dtype in (jnp.float64, jnp.float32):
        for sort in (True,):
            inputs = load_inputs(PATH, None, dtype, sort=sort)
            for one_pass, fast in ((False, False), (True, False), (True, True)):
                f = jax.jit(jax.vmap(log_likelihood_fn(inputs, variance_cut=np.inf, one_pass=one_pass, fast=fast)))
                got = np.asarray(f({k: jnp.asarray(v, dtype) for k, v in pts.items()}), float)
                dd = got - ref_ll
                times = ""
                for n in ((1, 64, 256) if jax.devices()[0].platform == "gpu" else ()):
                    batch = {k: jnp.asarray(np.resize(v, n), dtype) for k, v in pts.items()}
                    jax.block_until_ready(f(batch))
                    t = time.perf_counter()
                    for _ in range(3):
                        jax.block_until_ready(f(batch))
                    t = (time.perf_counter() - t) / 3
                    times += f"  {n}/call: {1e6 * t / n:.0f} us a point"
                print(f"{jnp.dtype(dtype).name} sort={sort} one_pass={one_pass} fast={fast}: JAX - numpy mean {dd.mean():+.2e}, "
                      f"max |d| {np.abs(dd).max():.2e}{times}", flush=True)

if __name__ == "__main__":
    main()
