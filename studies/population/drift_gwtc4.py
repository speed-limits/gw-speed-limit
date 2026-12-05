"""Our ln L minus the LVK's along their hyperposterior, against m1_low and delta_m1, for three draws of the 1993
samples an event (a likelihood difference would show as a trend; a sampler problem would not).

    python drift_gwtc4.py
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from gwsl.population_gwtc4 import PRIOR, load_inputs, log_likelihood_fn  # noqa: E402

G4 = "/data/jbga2/gw-speed-limit-pop/gwtc4"
post = dict(np.load(f"{G4}/lvk_posterior.npz"))
pts = {k: jnp.asarray(post[k]) for k in PRIOR}
bins = [3, 3.5, 4, 4.5, 5, 6, 7, 10]
for seed in (0, 1, 2):
    inputs = load_inputs(f"{G4}/gwtc4_inputs.npz", None, jnp.float64, seed=seed)
    f = jax.jit(jax.vmap(log_likelihood_fn(inputs, variance_cut=np.inf, one_pass=False)))
    ll = np.concatenate([np.asarray(f({k: v[i:i + 256] for k, v in pts.items()})) for i in range(0, 3962, 256)])
    d = ll - post["log_likelihood"]
    d -= np.median(d)
    row = [np.median(d[(post["mlow_1"] >= a) & (post["mlow_1"] < b)]) for a, b in zip(bins[:-1], bins[1:])]
    row2 = [np.median(d[(post["delta_m_1"] >= a) & (post["delta_m_1"] < a + 2)]) for a in (0, 2, 4, 6, 8)]
    print(f"draw {seed}: sd {d.std():.2f}; by m1_low {bins}: {np.round(row, 2)}; by delta_m1 (0-10 in 2s): "
          f"{np.round(row2, 2)}", flush=True)
