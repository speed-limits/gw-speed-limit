"""How the injection sum of gwsl.population_gwtc4 should be reduced: the same per-injection expression, reduced in
different ways (a plain sum, one logsumexp, the two logsumexps of the likelihood, a shared maximum, and a single-pass
variadic reduction), with the primary-mass interpolation by binary search or by precomputed indices.

    python profile2_gwtc4.py [batch]
"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import logsumexp

from gwsl import population_gwtc4 as P

G4 = "/data/jbga2/gw-speed-limit-pop/gwtc4"


def timed(f, x, n=5):
    jax.block_until_ready(f(x))
    t = time.perf_counter()
    for _ in range(n):
        jax.block_until_ready(f(x))
    return (time.perf_counter() - t) / n


def main():
    batch = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    dtype = jnp.float32
    inputs = P.load_inputs(f"{G4}/gwtc4_inputs.npz", None, dtype)
    post = dict(np.load(f"{G4}/lvk_posterior.npz"))
    idx = np.random.default_rng(0).choice(len(post["lamb"]), batch)
    pts = {k: jnp.asarray(post[k][idx], dtype) for k in P.PRIOR}
    x = {k: inputs[f"injection_{k}"] for k in P.KEYS + ("ln_dvc", "ln_prior")}
    m_grid = jnp.geomspace(P.M_LOW, P.M_HIGH, P.N_M, dtype=dtype)
    # precomputed interpolation: the index of the grid interval of each mass and the fraction across it
    u = (np.log(np.asarray(x["mass_1"], float)) - np.log(P.M_LOW)) / (np.log(P.M_HIGH / P.M_LOW) / (P.N_M - 1))
    j = np.clip(np.floor(u).astype(np.int32), 0, P.N_M - 2)
    mg = np.asarray(m_grid, float)
    frac = jnp.asarray((np.asarray(x["mass_1"], float) - mg[j]) / (mg[j + 1] - mg[j]), dtype)
    j = jnp.asarray(j)

    def ln_p(p, interp):
        m1, q, z = x["mass_1"], x["mass_ratio"], x["redshift"]
        nq = jnp.exp(p["beta"] * jnp.log(m_grid / 300.0)) + 1.0   # a stand-in for the q normalisation
        if interp == "search":
            n = jnp.interp(m1, m_grid, nq)
        else:
            n = nq[j] * (1 - frac) + nq[j + 1] * frac
        out = P._ln_primary(m1, p) - jnp.log(n) + P._ln_mass_ratio(q, m1, p)
        out += P._ln_truncnorm(x["a_1"], p["mu_chi"], p["sigma_chi"], 0.0, 1.0)
        out += P._ln_truncnorm(x["a_2"], p["mu_chi"], p["sigma_chi"], 0.0, 1.0)
        g = (P._ln_truncnorm(x["cos_tilt_1"], p["mu_spin"], p["sigma_spin"], -1.0, 1.0)
             + P._ln_truncnorm(x["cos_tilt_2"], p["mu_spin"], p["sigma_spin"], -1.0, 1.0))
        out += jnp.logaddexp(jnp.log1p(-p["xi_spin"]) - jnp.log(4.0), jnp.log(p["xi_spin"]) + g)
        return out + (p["lamb"] - 1) * jnp.log1p(z) + x["ln_dvc"] - x["ln_prior"]

    def online(v):
        """(max, sum exp(v - max), sum exp(2 (v - max))) in one pass."""
        def combine(a, b):
            ma, s1a, s2a = a
            mb, s1b, s2b = b
            m = jnp.maximum(ma, mb)
            ea = jnp.where(ma == -jnp.inf, 0.0, jnp.exp(ma - m))
            eb = jnp.where(mb == -jnp.inf, 0.0, jnp.exp(mb - m))
            return m, s1a * ea + s1b * eb, s2a * ea * ea + s2b * eb * eb
        one = jnp.ones_like(v)
        zero = jnp.zeros((), v.dtype)
        return lax.reduce((v, one, one), (jnp.array(-jnp.inf, v.dtype), zero, zero), combine, (0,))

    variants = {
        "sum": lambda v: jnp.sum(v),
        "one logsumexp": lambda v: logsumexp(v),
        "two logsumexps (as now)": lambda v: logsumexp(v) + logsumexp(2 * v),
        "shared max": lambda v: (lambda m: m + jnp.log(jnp.sum(jnp.exp(v - m))) + jnp.log(jnp.sum(jnp.exp(2 * (v - m)))))(
            lax.stop_gradient(jnp.max(v))),
        "online variadic reduce": lambda v: (lambda r: r[0] + jnp.log(r[1]) + jnp.log(r[2]))(online(v)),
    }
    print(f"{jax.devices()[0]}, batch {batch}, {x['mass_1'].size} injections", flush=True)
    for interp in ("search", "indices"):
        for name, red in variants.items():
            f = jax.jit(jax.vmap(lambda p: red(ln_p(p, interp))))
            try:
                t = timed(f, pts)
                print(f"interp by {interp:8s} {name:26s}: {1e6 * t / batch:6.1f} us a point", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"interp by {interp:8s} {name:26s}: failed ({type(e).__name__}: {str(e)[:120]})", flush=True)


if __name__ == "__main__":
    main()
