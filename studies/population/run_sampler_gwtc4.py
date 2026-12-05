"""The GWTC-4.0 fiducial BBH hyperposterior (gwsl.population_gwtc4) with the nested sampler of gwsl.de
(differential-evolution moves, the whole loop compiled) in single precision, against the published hyperposterior
(dynesty). Writes gwtc4/runs/<name>/{samples.npz, result.json}.

    python run_sampler_gwtc4.py <name> <n_live> <n_delete> <n_steps> <seed> [batch size]
"""
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gwsl.de import de_nested_sampling
from gwsl.population_gwtc4 import PRIOR, PopulationPrior, load_inputs, log_likelihood_fn

name, n_live, n_delete, n_steps, seed = sys.argv[1], *map(int, sys.argv[2:6])
batch = int(sys.argv[6]) if len(sys.argv) > 6 else None
HERE = Path("/data/jbga2/gw-speed-limit-pop/gwtc4")
t0 = time.perf_counter()
import os
inputs = load_inputs(HERE / os.environ.get("POP_INPUTS", "gwtc4_inputs.npz"), None, jnp.float32)
log_l = log_likelihood_fn(inputs, one_pass=os.environ.get("POP_ONE_PASS", "1") == "1", fast=os.environ.get("POP_FAST", "1") == "1")
prior = PopulationPrior()
result = de_nested_sampling(log_l, prior, prior.box(), n_live=n_live, n_delete=n_delete, n_steps=n_steps, seed=seed,
                            dtype=jnp.float32, batch_size=batch, log=lambda m: print(m, flush=True))
t_wall = time.perf_counter() - t0
out = HERE / "runs" / name
out.mkdir(parents=True, exist_ok=True)
s = {k: np.asarray(v) for k, v in result.samples.items()}
np.savez(out / "samples.npz", weights=np.asarray(result.weights), **s)
w = np.asarray(result.weights, float)
ess = float(w.sum() ** 2 / (w ** 2).sum())
info = {"n_live": n_live, "n_delete": n_delete, "n_steps": n_steps, "seed": seed, "device": str(jax.devices()[0]),
        "log_evidence": float(result.log_evidence), "log_evidence_error": float(result.log_evidence_error),
        "n_iterations": int(result.n_iterations), "n_likelihood": int(result.n_iterations) * n_delete * n_steps + 4 * n_live,
        "time_sampling": float(result.time_sampling), "time_compile": float(result.time_compile), "time_wall": t_wall,
        "ess": ess}
(out / "result.json").write_text(json.dumps(info, indent=1) + "\n")
print(json.dumps(info), flush=True)


def quantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return np.interp(q, c / c[-1], x[o])


pub = dict(np.load(HERE / "lvk_posterior.npz"))
for k in PRIOR:
    ours = quantile(s[k].astype(float), w, [0.05, 0.5, 0.95])
    theirs = np.percentile(pub[k], [5, 50, 95])
    print(f"{k:11s} ours {np.round(ours, 3)}  published {np.round(theirs, 3)}", flush=True)
