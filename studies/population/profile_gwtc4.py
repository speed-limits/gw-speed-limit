"""Where the time of gwsl.population_gwtc4's likelihood goes, in single precision on the GPU: the whole likelihood,
and each part alone (the normalisations, the event sums, the injection sum), for a batch of points of the LVK's
hyperposterior.

    python profile_gwtc4.py [batch]
"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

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
    n_ev = inputs["event_mass_1"].size
    n_inj = inputs["injection_mass_1"].size
    print(f"{jax.devices()[0]}, batch {batch}: {n_ev} event samples, {n_inj} injections, q grid {P.N_Q} x {P.N_M}")

    full = jax.jit(jax.vmap(P.log_likelihood_fn(inputs)))
    t_full = timed(full, pts)
    print(f"whole likelihood: {1e6 * t_full / batch:.1f} us a point")

    m_grid = jnp.geomspace(P.M_LOW, P.M_HIGH, P.N_M, dtype=dtype)
    q_grid = jnp.linspace(P.Q_LOW, 1.0, P.N_Q, dtype=dtype)

    def norms(p):
        a = jnp.log(P._trapezoid(jnp.exp(P._ln_primary(m_grid, p)), m_grid))
        b = P._trapezoid(jnp.exp(P._ln_mass_ratio(q_grid[:, None], m_grid[None, :], p)), q_grid, axis=0)
        return a + jnp.sum(b)

    def norm_q_only(p):
        return jnp.sum(P._trapezoid(jnp.exp(P._ln_mass_ratio(q_grid[:, None], m_grid[None, :], p)), q_grid, axis=0))

    def part(who, interp=True):
        x = {k: inputs[f"{who}_{k}"] for k in P.KEYS + ("ln_dvc", "ln_prior")}

        def f(p):
            m1, q, z = x["mass_1"], x["mass_ratio"], x["redshift"]
            ln_p = P._ln_primary(m1, p)
            if interp:
                ln_p += jnp.log(jnp.interp(m1, m_grid, jnp.exp(p["beta"] * jnp.log(m_grid / 300.0))))
            ln_p += P._ln_mass_ratio(q, m1, p)
            ln_p += P._ln_truncnorm(x["a_1"], p["mu_chi"], p["sigma_chi"], 0.0, 1.0)
            ln_p += P._ln_truncnorm(x["a_2"], p["mu_chi"], p["sigma_chi"], 0.0, 1.0)
            g = (P._ln_truncnorm(x["cos_tilt_1"], p["mu_spin"], p["sigma_spin"], -1.0, 1.0)
                 + P._ln_truncnorm(x["cos_tilt_2"], p["mu_spin"], p["sigma_spin"], -1.0, 1.0))
            ln_p += jnp.logaddexp(jnp.log1p(-p["xi_spin"]) - jnp.log(4.0), jnp.log(p["xi_spin"]) + g)
            ln_p += (p["lamb"] - 1) * jnp.log1p(z) + x["ln_dvc"] - x["ln_prior"]
            ln_p = ln_p.reshape(-1)
            return jax.scipy.special.logsumexp(ln_p) + jax.scipy.special.logsumexp(2 * ln_p)

        return f

    for name, f in (("normalisations (m1 grid + q grid)", norms), ("q grid alone", norm_q_only),
                    ("event samples", part("event")), ("injections", part("injection")),
                    ("injections without interp", part("injection", False))):
        t = timed(jax.jit(jax.vmap(f)), pts)
        print(f"{name}: {1e6 * t / batch:.1f} us a point ({100 * t / t_full:.0f}%)", flush=True)


if __name__ == "__main__":
    main()
