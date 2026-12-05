"""How often the variance cut (ln L variance >= 1) removes the LVK's own hyperposterior samples under our inputs, for
three draws of the 1993 samples an event, by m1_low: the published hyperposterior has every sample below the cut on
their draw.

    python cut_gwtc4.py
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from gwsl.population_gwtc4 import PRIOR, load_inputs, log_likelihood_fn  # noqa: E402

G4 = "/data/jbga2/gw-speed-limit-pop/gwtc4"
post = dict(np.load(f"{G4}/lvk_posterior.npz"))
pts = {k: jnp.asarray(post[k]) for k in PRIOR}
low = post["mlow_1"] < 4.5
print(f"{len(low)} published samples, {low.sum()} with m1_low < 4.5", flush=True)
for seed in (0, 1, 2):
    inputs = load_inputs(f"{G4}/gwtc4_inputs.npz", None, jnp.float64, seed=seed)
    cut = jax.jit(jax.vmap(log_likelihood_fn(inputs, variance_cut=1.0, one_pass=False)))
    out = np.concatenate([np.asarray(cut({k: v[i:i + 256] for k, v in pts.items()}))
                          for i in range(0, len(low), 256)])
    removed = ~np.isfinite(out)
    print(f"draw {seed}: removed {removed[low].mean():.1%} of m1_low < 4.5, {removed[~low].mean():.1%} of the rest",
          flush=True)
