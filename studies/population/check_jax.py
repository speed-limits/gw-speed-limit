"""The JAX likelihood (gwsl.population) against gwpopulation's at the 50 points of ref_points.json, in double and in
single precision, and its time for a batch of points.

    python check_jax.py
"""
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from gwsl.population import PRIOR, load_inputs, log_likelihood_fn  # noqa: E402

ref = json.load(open("/data/jbga2/gw-speed-limit-pop/ref_points.json"))
pts = {k: np.array([r["parameters"][k] for r in ref["points"]]) for k in PRIOR}
want = np.array([r["log_likelihood_ref"] for r in ref["points"]])
print("device", jax.devices()[0], flush=True)
for dtype in (jnp.float64, jnp.float32):
    inputs = load_inputs("/data/jbga2/gw-speed-limit-pop/gwtc3_plp_inputs.npz", dtype)
    f = jax.jit(jax.vmap(log_likelihood_fn(inputs)))
    got = np.asarray(f({k: jnp.asarray(v, dtype) for k, v in pts.items()}), float)
    d = got - want
    print(f"{jnp.dtype(dtype).name}: JAX - gwpopulation: mean {d.mean():+.2e}, max |d| {np.abs(d).max():.2e}", flush=True)
    for n in (1, 64, 512, 2048):
        batch = {k: jnp.asarray(np.resize(v, n), dtype) for k, v in pts.items()}
        jax.block_until_ready(f(batch))
        t = time.perf_counter()
        for _ in range(5):
            jax.block_until_ready(f(batch))
        t = (time.perf_counter() - t) / 5
        print(f"   {n} points a call: {1e3 * t:.2f} ms a call, {1e6 * t / n:.1f} us a point", flush=True)
