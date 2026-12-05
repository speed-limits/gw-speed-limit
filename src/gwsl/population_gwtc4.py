"""Population inference: the fiducial binary black hole analysis of GWTC-4.0 (LVK 2025, arXiv:2508.18083), in JAX, for
the samplers of gwsl.

The population (appendix B of the paper): in the primary mass, a mixture of a broken power law and two left-truncated
Gaussian peaks, tapered at low mass (``TwoPeakBrokenPowerLawSmoothedMassDistribution``); in the mass ratio, a power law
tapered at the secondary mass with its own low edge and taper; iid spin magnitudes from a normal truncated to [0, 1];
tilts from a mixture of an isotropic distribution and a pair of normals of free mean truncated to [-1, 1]; and
``PowerLawRedshift`` up to z = 1.9. The primary mass is normalised on 1000 log-spaced masses in [3, 300], the mass
ratio on 500 mass ratios at the same primary masses (interpolated in between) and the redshift on gwpopulation's grid.

The likelihood is gwpopulation's with the rate marginalised, as in the paper (no Farr correction):

    ln L = sum_i ln < p(theta | Lambda) / pi_i(theta) >_i - N ln mu(Lambda),

and minus infinity where the variance of the Monte Carlo estimate of ln L,
sum_i Var_i / L_i^2 + N^2 Var(mu) / mu^2, is 1 or more. The inputs are those of ``prep_gwtc4.py``, with the same number
of samples for every event (1993, those of the event with the fewest).
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import erf, logsumexp

M_LOW, M_HIGH = 3.0, 300.0
N_M, N_Q = 1000, 500
Q_LOW = 0.001
Z_MAX = 1.9

PRIOR = {"alpha_1": (-4.0, 12.0), "alpha_2": (-4.0, 12.0), "break_mass": (20.0, 50.0), "mlow_1": (3.0, 10.0),
         "delta_m_1": (0.0, 10.0), "mlow_2": (3.0, 10.0), "delta_m_2": (0.0, 10.0), "lam_0": (0.0, 1.0),
         "lam_1": (0.0, 1.0), "mpp_1": (5.0, 20.0), "sigpp_1": (0.0, 10.0), "mpp_2": (25.0, 60.0),
         "sigpp_2": (0.0, 10.0), "beta": (-2.0, 7.0), "mu_chi": (0.0, 1.0), "sigma_chi": (0.005, 1.0),
         "mu_spin": (-1.0, 1.0), "sigma_spin": (0.1, 4.0), "xi_spin": (0.0, 1.0), "lamb": (-10.0, 10.0)}
KEYS = ("mass_1", "mass_ratio", "a_1", "a_2", "cos_tilt_1", "cos_tilt_2", "redshift")


def load_inputs(path, n_samples=None, dtype=jnp.float64, seed=0, sort=True, pad_to=1024):
    """The arrays of ``gwtc4_inputs.npz`` on the device: ``n_samples`` samples of each event, drawn without
    replacement (by default as many as the event with the fewest, as gwpopulation does: 1993), and the found
    injections, with the logs of the priors and of dV_c/dz. With ``sort``, the samples of each event and the injections
    are in order of primary mass, so that the lookups of the mass-ratio normalisation read memory in order (the sums
    do not depend on the order). The samples of each event and the injections are padded to a multiple of ``pad_to``
    with copies whose prior is infinite (terms of zero), so that the sums can be cut into equal chunks without copying
    (see ``_logsumexp_pair``)."""
    z = np.load(path)
    off = z["event_offsets"]
    n_samples = n_samples or int(np.diff(off).min())
    rng = np.random.default_rng(seed)
    pick = np.stack([rng.choice(np.arange(a, b), n_samples, replace=False) for a, b in zip(off[:-1], off[1:])])
    inj = np.arange(len(z["injection_mass_1"]))
    if sort:
        pick = np.take_along_axis(pick, np.argsort(z["event_mass_1"][pick], axis=1), axis=1)
        inj = np.argsort(z["injection_mass_1"])
    pad = lambda n: -n % pad_to if pad_to else 0
    n_ev_pad, n_inj_pad = pad(pick.shape[1]), pad(len(inj))
    pick = np.concatenate([pick, np.repeat(pick[:, -1:], n_ev_pad, axis=1)], axis=1)
    inj = np.concatenate([inj, np.repeat(inj[-1:], n_inj_pad)])
    ev_ln_prior = np.log(z["event_prior"][pick])
    ev_ln_prior[:, pick.shape[1] - n_ev_pad:] = np.inf
    inj_ln_prior = np.log(z["injection_prior"][inj])
    inj_ln_prior[len(inj) - n_inj_pad:] = np.inf
    out = {"n_samples": n_samples}
    for k in KEYS:
        out[f"event_{k}"] = jnp.asarray(z[f"event_{k}"][pick], dtype)
        out[f"injection_{k}"] = jnp.asarray(z[f"injection_{k}"][inj], dtype)
    out["event_ln_prior"] = jnp.asarray(ev_ln_prior, dtype)
    out["event_ln_dvc"] = jnp.asarray(np.log(z["event_dvc_dz"][pick]), dtype)
    out["injection_ln_prior"] = jnp.asarray(inj_ln_prior, dtype)
    out["injection_ln_dvc"] = jnp.asarray(np.log(z["injection_dvc_dz"][inj]), dtype)
    out["z_grid"] = jnp.asarray(z["z_grid"], dtype)
    out["z_grid_ln_dvc"] = jnp.asarray(np.log(z["z_grid_dvc_dz"]), dtype)
    out["ln_total_generated"] = float(np.log(z["total_generated"]))
    return out


def _trapezoid(y, x, axis=-1):
    dx = jnp.diff(x)
    y0 = jnp.take(y, jnp.arange(y.shape[axis] - 1), axis=axis)
    y1 = jnp.take(y, jnp.arange(1, y.shape[axis]), axis=axis)
    shape = [1] * y.ndim
    shape[axis] = -1
    return jnp.sum(0.5 * (y0 + y1) * dx.reshape(shape), axis=axis)


def _ln_taper(m, low, delta):
    """ln of the Planck taper: 0 below low, rising over [low, low + delta], 1 above."""
    x = m - low
    safe = jnp.clip(x, 1e-30, None)
    exponent = delta / safe + delta / jnp.where(x < delta, x - delta, -1.0)
    ln_s = -jnp.logaddexp(0.0, exponent)
    return jnp.where(x <= 0, -jnp.inf, jnp.where(x >= delta, 0.0, ln_s))


def _ln_truncnorm(x, mu, sigma, low, high):
    norm = 0.5 * (erf((high - mu) / (jnp.sqrt(2.0) * sigma)) - erf((low - mu) / (jnp.sqrt(2.0) * sigma)))
    ln_p = -0.5 * ((x - mu) / sigma) ** 2 - jnp.log(jnp.sqrt(2 * jnp.pi) * sigma) - jnp.log(norm)
    return jnp.where((x >= low) & (x <= high), ln_p, -jnp.inf)


def _ln_left_truncnorm(x, mu, sigma, low):
    norm = 0.5 * (1 - erf((low - mu) / (jnp.sqrt(2.0) * sigma)))
    ln_p = -0.5 * ((x - mu) / sigma) ** 2 - jnp.log(jnp.sqrt(2 * jnp.pi) * sigma) - jnp.log(norm)
    return jnp.where(x >= low, ln_p, -jnp.inf)


def _ln_broken_powerlaw(m, p):
    a1, a2, mb, low = p["alpha_1"], p["alpha_2"], p["break_mass"], p["mlow_1"]
    norm = mb * ((1 - (low / mb) ** (1 - a1)) / (1 - a1) + ((M_HIGH / mb) ** (1 - a2) - 1) / (1 - a2))
    ln_p = -jnp.where(m < mb, a1, a2) * jnp.log(m / mb) - jnp.log(norm)
    return jnp.where((m >= low) & (m < M_HIGH), ln_p, -jnp.inf)


def _ln_primary(m, p):
    """ln of the tapered, unnormalised mixture in the primary mass."""
    lam_2 = 1 - p["lam_0"] - p["lam_1"]
    ln_mix = logsumexp(jnp.stack([
        jnp.log(p["lam_0"]) + _ln_broken_powerlaw(m, p),
        jnp.log(p["lam_1"]) + _ln_left_truncnorm(m, p["mpp_1"], p["sigpp_1"], p["mlow_1"]),
        jnp.log(lam_2) + _ln_left_truncnorm(m, p["mpp_2"], p["sigpp_2"], p["mlow_1"])]), axis=0)
    return ln_mix + _ln_taper(m, p["mlow_1"], p["delta_m_1"])


def _ln_mass_ratio(q, m1, p):
    """ln of the unnormalised mass ratio: q^beta for q <= 1, tapered at the secondary mass."""
    return jnp.where(q <= 1, p["beta"] * jnp.log(q), -jnp.inf) + _ln_taper(m1 * q, p["mlow_2"], p["delta_m_2"])


def _online(v, axis):
    """(max, sum exp(v - max), sum exp(2 (v - max))) of v along ``axis`` (an int), in one pass."""
    def combine(a, b):
        ma, s1a, s2a = a
        mb, s1b, s2b = b
        m = jnp.maximum(ma, mb)
        ea = jnp.where(ma == -jnp.inf, 0.0, jnp.exp(ma - m))
        eb = jnp.where(mb == -jnp.inf, 0.0, jnp.exp(mb - m))
        return m, s1a * ea + s1b * eb, s2a * ea * ea + s2b * eb * eb

    one = jnp.ones_like(v)
    zero = jnp.zeros((), v.dtype)
    return lax.reduce((v, one, one), (jnp.array(-jnp.inf, v.dtype), zero, zero), combine, (axis,))


def _logsumexp_pair(v, axis, chunk=1024):
    """(logsumexp(v), logsumexp(2 v)) along ``axis`` in a single pass over v: a reduction of (max, sum exp(v - max),
    sum exp(2 (v - max))). jax.scipy's logsumexp reads v twice (for the maximum, then for the sum), and XLA then
    computes the expression of v twice rather than storing it, which doubles the cost of the likelihood. The terms
    are reduced in chunks of ``chunk`` and the chunks then combined, which keeps the rounding of single precision to
    that of short sums."""
    v = jnp.moveaxis(v, axis, -1)
    n = v.shape[-1]
    if n > chunk:
        pad = -n % chunk
        if pad:      # the inputs of load_inputs are padded so that this copy is not needed
            v = jnp.concatenate([v, jnp.full(v.shape[:-1] + (pad,), -jnp.inf, v.dtype)], axis=-1)
        v = v.reshape(v.shape[:-1] + (-1, chunk))
        m, s1, s2 = _online(v, v.ndim - 1)
        mm = jnp.max(m, axis=-1, keepdims=True)
        e = jnp.where(m == -jnp.inf, 0.0, jnp.exp(m - jnp.where(mm == -jnp.inf, 0.0, mm)))
        m, s1, s2 = mm[..., 0], jnp.sum(s1 * e, axis=-1), jnp.sum(s2 * e * e, axis=-1)
    else:
        m, s1, s2 = _online(v, v.ndim - 1)
    return m + jnp.log(s1), 2 * m + jnp.log(s2)


def _logsumexp_pair_two_pass(v, axis):
    return logsumexp(v, axis=axis), logsumexp(2 * v, axis=axis)


def _taper(x, delta):
    """The Planck taper of x = m - m_low, in linear space."""
    t = delta / jnp.where(x > 0, x, 1.0) + delta / jnp.where(x < delta, x - delta, -1.0)
    return jnp.where(x <= 0, 0.0, jnp.where(x >= delta, 1.0, 1 / (1 + jnp.exp(t))))


def _ln_gauss_pair(s2, s1, mu, sigma, low, high):
    """ln N(x1) + ln N(x2) for two values from a normal truncated to [low, high] (both inside), from their sum s1 and
    sum of squares s2."""
    norm = 0.5 * (erf((high - mu) / (jnp.sqrt(2.0) * sigma)) - erf((low - mu) / (jnp.sqrt(2.0) * sigma)))
    return -(s2 - 2 * mu * s1 + 2 * mu ** 2) / (2 * sigma ** 2) - 2 * jnp.log(jnp.sqrt(2 * jnp.pi) * sigma * norm)


def log_likelihood_fn(inputs, variance_cut=1.0, one_pass=False, fast=False):
    """The log likelihood of the hyperparameters (a dict of the keys of ``PRIOR``) for the inputs of ``load_inputs``,
    in their precision. With ``one_pass``, each sum over samples reads its terms once (see ``_logsumexp_pair``);
    otherwise it uses jax.scipy's logsumexp, which computes them twice. With ``fast``, the population density is
    computed with fewer transcendental functions: the terms that depend on the data alone (ln m1, ln q, ln(1 + z),
    the sums and sums of squares of the spins) once for all hyperparameters, and the mixture in the primary mass, the
    two tapers and the mass-ratio normalisation multiplied in linear space under a single logarithm."""
    pair = _logsumexp_pair if one_pass else _logsumexp_pair_two_pass
    dtype = inputs["event_mass_1"].dtype
    m_grid = jnp.geomspace(M_LOW, M_HIGH, N_M, dtype=dtype)
    q_grid = jnp.linspace(Q_LOW, 1.0, N_Q, dtype=dtype)
    n_events = inputs["event_mass_1"].shape[0]
    n_samples = inputs["n_samples"]
    ln_n = inputs["ln_total_generated"]

    def ln_population(x, p, ln_norm_m1, norm_q, ln_norm_z):
        m1, q, z = x["mass_1"], x["mass_ratio"], x["redshift"]
        ln_p = _ln_primary(m1, p) - ln_norm_m1
        nq = jnp.interp(m1, m_grid, norm_q)
        ln_p += jnp.where(nq > 0, _ln_mass_ratio(q, m1, p) - jnp.log(jnp.where(nq > 0, nq, 1.0)), -jnp.inf)
        ln_p += _ln_truncnorm(x["a_1"], p["mu_chi"], p["sigma_chi"], 0.0, 1.0)
        ln_p += _ln_truncnorm(x["a_2"], p["mu_chi"], p["sigma_chi"], 0.0, 1.0)
        gauss = (_ln_truncnorm(x["cos_tilt_1"], p["mu_spin"], p["sigma_spin"], -1.0, 1.0)
                 + _ln_truncnorm(x["cos_tilt_2"], p["mu_spin"], p["sigma_spin"], -1.0, 1.0))
        ln_p += jnp.logaddexp(jnp.log1p(-p["xi_spin"]) - jnp.log(4.0), jnp.log(p["xi_spin"]) + gauss)
        ln_p += jnp.where(z <= Z_MAX, (p["lamb"] - 1) * jnp.log1p(z) + x["ln_dvc"] - ln_norm_z, -jnp.inf)
        return ln_p

    def ln_population_fast(x, p, ln_norm_m1, norm_q, ln_norm_z):
        m1 = x["mass_1"]
        lam_2 = 1 - p["lam_0"] - p["lam_1"]
        a1, a2, mb, low = p["alpha_1"], p["alpha_2"], p["break_mass"], p["mlow_1"]
        ln_bp_norm = jnp.log(mb * ((1 - (low / mb) ** (1 - a1)) / (1 - a1) + ((M_HIGH / mb) ** (1 - a2) - 1) / (1 - a2)))
        alpha = jnp.where(m1 < mb, a1, a2)
        bp = p["lam_0"] * jnp.exp(-alpha * (x["ln_m1"] - jnp.log(mb)) - ln_bp_norm)

        def peak(lam, mu, sigma):
            ln_norm = jnp.log(jnp.sqrt(2 * jnp.pi) * sigma * 0.5 * (1 - erf((low - mu) / (jnp.sqrt(2.0) * sigma))))
            return lam * jnp.exp(-0.5 * ((m1 - mu) / sigma) ** 2 - ln_norm)

        mix = bp + peak(p["lam_1"], p["mpp_1"], p["sigpp_1"]) + peak(lam_2, p["mpp_2"], p["sigpp_2"])
        mix = jnp.where(m1 < M_HIGH, mix, 0.0)
        nq = jnp.interp(m1, m_grid, norm_q)
        lin = mix * _taper(m1 - low, p["delta_m_1"]) * _taper(x["m2"] - p["mlow_2"], p["delta_m_2"])
        lin = jnp.where(nq > 0, lin / jnp.where(nq > 0, nq, 1.0), 0.0)
        ln_p = jnp.log(lin) + p["beta"] * x["ln_q"] + (p["lamb"] - 1) * x["ln_1pz"] + x["base"]
        ln_p += _ln_gauss_pair(x["a_sq"], x["a_sum"], p["mu_chi"], p["sigma_chi"], 0.0, 1.0)
        g = _ln_gauss_pair(x["t_sq"], x["t_sum"], p["mu_spin"], p["sigma_spin"], -1.0, 1.0)
        ln_p += jnp.logaddexp(jnp.log1p(-p["xi_spin"]) - jnp.log(4.0), jnp.log(p["xi_spin"]) + g)
        return ln_p - ln_norm_m1 - ln_norm_z

    def data(who):
        x = {k: inputs[f"{who}_{k}"] for k in KEYS + ("ln_dvc", "ln_prior")}
        if not fast:
            return x
        return {"mass_1": x["mass_1"], "ln_m1": jnp.log(x["mass_1"]), "ln_q": jnp.log(x["mass_ratio"]),
                "m2": x["mass_1"] * x["mass_ratio"], "ln_1pz": jnp.log1p(x["redshift"]),
                "base": jnp.where(x["redshift"] <= Z_MAX, x["ln_dvc"] - x["ln_prior"], -jnp.inf),
                "a_sq": x["a_1"] ** 2 + x["a_2"] ** 2, "a_sum": x["a_1"] + x["a_2"],
                "t_sq": x["cos_tilt_1"] ** 2 + x["cos_tilt_2"] ** 2, "t_sum": x["cos_tilt_1"] + x["cos_tilt_2"]}

    events, injections = data("event"), data("injection")
    population = ln_population_fast if fast else ln_population

    def log_likelihood(p):
        p = {k: jnp.asarray(v, dtype) for k, v in p.items()}
        ln_norm_m1 = jnp.log(_trapezoid(jnp.exp(_ln_primary(m_grid, p)), m_grid))
        norm_q = _trapezoid(jnp.exp(_ln_mass_ratio(q_grid[:, None], m_grid[None, :], p)), q_grid, axis=0)
        zg = inputs["z_grid"]
        ln_norm_z = jnp.log(_trapezoid(jnp.exp((p["lamb"] - 1) * jnp.log1p(zg) + inputs["z_grid_ln_dvc"]), zg))
        args = (p, ln_norm_m1, norm_q, ln_norm_z)
        ln_w = population(events, *args) - (0.0 if fast else events["ln_prior"])
        ln_sum, ln_sum2 = pair(ln_w, -1)
        ln_bf = ln_sum - jnp.log(n_samples)
        # Var_i / L_i^2 = (sum w^2 / (n - 1) - n L^2 / (n - 1)) / (n L^2)
        ratio = jnp.exp(ln_sum2 - 2 * ln_sum)          # sum w^2 / (sum w)^2
        var_events = (n_samples * ratio - 1) / (n_samples - 1)
        ln_s = population(injections, *args) - (0.0 if fast else injections["ln_prior"])
        ln_total, ln_total2 = pair(ln_s, 0)
        ln_mu = ln_total - ln_n
        n_gen = jnp.exp(ln_n)
        var_mu = (n_gen * jnp.exp(ln_total2 - 2 * ln_total) - 1) / (n_gen - 1)   # Var(mu) / mu^2
        variance = jnp.sum(var_events) + n_events ** 2 * var_mu
        out = jnp.sum(ln_bf) - n_events * ln_mu
        return jnp.where((variance < variance_cut) & jnp.isfinite(out), out, -jnp.inf)

    return log_likelihood


class PopulationPrior:
    """The prior of the LVK's analysis: uniform in the ranges of ``PRIOR``, except that m1_low is uniform on [3, 10]
    and m2_low uniform on [3, m1_low] (a density 1 / (7 (m1_low - 3)), as their log_prior column shows; the paper's
    equation describes instead a prior uniform on the triangle m2_low <= m1_low), and lam_0, lam_1 follow
    Dirichlet(1, 1, 1) (uniform with lam_0 + lam_1 <= 1), in the interface of the samplers of gwsl."""

    def __init__(self, ranges=None):
        self.ranges = dict(ranges or PRIOR)
        self.sampled = list(self.ranges)
        self.periodic = {}
        widths = {k: np.log(hi - lo) for k, (lo, hi) in self.ranges.items()}
        # m2_low has the width m1_low - 3, not that of its box; the Dirichlet density is 2
        self.log_norm = float(sum(widths.values()) - widths["mlow_2"] - np.log(2.0))
        self.m_low_min = self.ranges["mlow_2"][0]

    def to_physical(self, c):
        return dict(c)

    def log_prior(self, c):
        inside = jnp.all(jnp.array([(c[k] >= lo) & (c[k] <= hi) for k, (lo, hi) in self.ranges.items()]))
        inside &= (c["mlow_2"] <= c["mlow_1"]) & (c["lam_0"] + c["lam_1"] <= 1)
        return jnp.where(inside, -self.log_norm - jnp.log(c["mlow_1"] - self.m_low_min), -jnp.inf)

    def box(self):
        return dict(self.ranges)


jax.tree_util.register_pytree_node(PopulationPrior, lambda p: ((), tuple(p.ranges.items())),
                                   lambda aux, _: PopulationPrior(dict(aux)))
