"""Population inference: the Power Law + Peak analysis of the binary black holes of GWTC-3 (LVK 2023, Phys. Rev. X 13,
011048), in JAX, for the samplers of gwsl.

The likelihood is that of gwpopulation (``HyperparameterLikelihood`` with ``ResamplingVT``), with the merger rate
marginalised: for hyperparameters Lambda,

    ln L(Lambda) = sum_i ln < p(theta | Lambda) / pi_i(theta) >_{samples of event i} - N ln mu(Lambda),
    mu(Lambda) = sum_{found injections} p(theta | Lambda) / p_draw(theta) / N_generated,

and minus infinity where the Monte Carlo estimate of mu is too uncertain (mu^2 / Var(mu) <= 4 N). The population is
gwpopulation's ``SinglePeakSmoothedMassDistribution`` (a power law and a Gaussian peak in the primary mass, smoothed at
low mass, and a smoothed power law in the mass ratio, each normalised on gwpopulation's grids), iid Beta spin
magnitudes, iid tilts from a mixture of an isotropic and an aligned truncated Gaussian, and ``PowerLawRedshift``
(dV_c/dz (1 + z)^(lambda - 1) up to z = 2.3). The inputs (the samples, the injections and dV_c/dz, from gwpopulation's
own code) are those of ``gwtc3_plp_inputs.npz``.

Every term is computed in log space, so that the likelihood can be run in single precision, and the likelihood of
many hyperparameters at once is a ``jax.vmap`` of it.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import betaln, erf, logsumexp

M_GRID = (2.0, 100.0, 1000)      # the primary masses of the normalisation (gwpopulation's defaults)
Q_GRID = (0.001, 1.0, 500)       # the mass ratios of the normalisation
M_MAX = 100.0                    # the largest primary mass of the model (and of the Gaussian peak)

# the hyperparameters and the ranges of their uniform priors (those of the GWTC-3 analysis); the spin magnitudes are
# also constrained to Beta distributions with alpha, beta > 1
PRIOR = {"alpha": (-4.0, 12.0), "beta": (-2.0, 7.0), "mmin": (2.0, 10.0), "mmax": (30.0, 100.0), "lam": (0.0, 1.0),
         "mpp": (20.0, 50.0), "sigpp": (1.0, 10.0), "delta_m": (0.0, 10.0), "mu_chi": (0.0, 1.0),
         "sigma_chi": (0.005, 0.25), "xi_spin": (0.0, 1.0), "sigma_spin": (0.1, 4.0), "lamb": (-10.0, 10.0)}


def load_inputs(path, dtype=jnp.float64):
    """The arrays of ``gwtc3_plp_inputs.npz`` on the device, in the precision of the likelihood, with the logs of the
    priors and of dV_c/dz."""
    z = np.load(path)
    out = {}
    for who in ("event", "injection"):
        for k in ("mass_1", "mass_ratio", "a_1", "a_2", "cos_tilt_1", "cos_tilt_2", "redshift"):
            out[f"{who}_{k}"] = jnp.asarray(z[f"{who}_{k}"], dtype)
        out[f"{who}_ln_prior"] = jnp.asarray(np.log(z[f"{who}_prior"]), dtype)
        out[f"{who}_ln_dvc"] = jnp.asarray(np.log(z[f"{who}_dvc_dz"]), dtype)
    out["z_grid"] = jnp.asarray(z["z_grid"], dtype)
    out["z_grid_ln_dvc"] = jnp.asarray(np.log(z["z_grid_dvc_dz"]), dtype)
    out["z_max"] = float(z["z_max"])
    out["ln_total_generated"] = float(np.log(z["total_generated"]))
    return out


def _trapezoid(y, x, axis=-1):
    dx = jnp.diff(x)
    y0 = jnp.take(y, jnp.arange(y.shape[axis] - 1), axis=axis)
    y1 = jnp.take(y, jnp.arange(1, y.shape[axis]), axis=axis)
    shape = [1] * y.ndim
    shape[axis] = -1
    return jnp.sum(0.5 * (y0 + y1) * dx.reshape(shape), axis=axis)


def _ln_powerlaw(x, alpha, low, high):
    """ln of the normalised power law x^alpha on [low, high] (gwpopulation's ``powerlaw``)."""
    ln_norm = jnp.where(alpha == -1, -jnp.log(jnp.log(high / low)),
                        jnp.log(jnp.abs(1 + alpha)) - jnp.log(jnp.abs(high ** (1 + alpha) - low ** (1 + alpha))))
    inside = (x >= low) & (x <= high)
    return jnp.where(inside, alpha * jnp.log(x) + ln_norm, -jnp.inf)


def _ln_truncnorm(x, mu, sigma, low, high):
    """ln of the normal distribution truncated to [low, high] (gwpopulation's ``truncnorm``)."""
    norm = 0.5 * (erf((high - mu) / (jnp.sqrt(2.0) * sigma)) + erf((mu - low) / (jnp.sqrt(2.0) * sigma)))
    ln_p = -0.5 * ((x - mu) / sigma) ** 2 - jnp.log(jnp.sqrt(2 * jnp.pi) * sigma) - jnp.log(norm)
    return jnp.where((x >= low) & (x <= high), ln_p, -jnp.inf)


def _ln_smoothing(m, mmin, mmax, delta_m):
    """ln of gwpopulation's low-mass window: a Planck taper over [mmin, mmin + delta_m], zero outside [mmin, mmax]."""
    shifted = jnp.clip(jnp.nan_to_num((m - mmin) / delta_m, nan=0.0), 1e-6, 1 - 1e-6)
    exponent = 1 / shifted - 1 / (1 - shifted)
    return jnp.where((m >= mmin) & (m <= mmax), -jnp.logaddexp(0.0, exponent), -jnp.inf)


def _ln_primary(m, p):
    """ln of the unsmoothed, unnormalised mixture of the power law and the peak in the primary mass."""
    ln_pow = _ln_powerlaw(m, -p["alpha"], p["mmin"], p["mmax"])
    ln_peak = _ln_truncnorm(m, p["mpp"], p["sigpp"], p["mmin"], M_MAX)
    return jnp.logaddexp(jnp.log1p(-p["lam"]) + ln_pow, jnp.log(p["lam"]) + ln_peak)


def _ln_mass_ratio(q, m1, p):
    """ln of the unnormalised mass ratio: a power law on [mmin / m1, 1] times the window at the secondary mass."""
    return _ln_powerlaw(q, p["beta"], p["mmin"] / m1, 1.0) + _ln_smoothing(m1 * q, p["mmin"], m1, p["delta_m"])


def _ln_spin_magnitude(a, alpha, beta):
    return (alpha - 1) * jnp.log(a) + (beta - 1) * jnp.log1p(-a) - betaln(alpha, beta)


def _ln_tilts(c1, c2, p):
    gauss = _ln_truncnorm(c1, 1.0, p["sigma_spin"], -1.0, 1.0) + _ln_truncnorm(c2, 1.0, p["sigma_spin"], -1.0, 1.0)
    return jnp.logaddexp(jnp.log1p(-p["xi_spin"]) - jnp.log(4.0), jnp.log(p["xi_spin"]) + gauss)


def beta_parameters(mu, var):
    """The Beta distribution of mean mu and variance var (gwpopulation's ``mu_var_max_to_alpha_beta_max``, amax = 1)."""
    alpha = (mu ** 2 * (1 - mu) - mu * var) / var
    beta = (mu * (1 - mu) ** 2 - (1 - mu) * var) / var
    return alpha, beta


def log_likelihood_fn(inputs, marginalize_uncertainty=True, minimum_event_n_effective=True):
    """The log likelihood of the hyperparameters (a dict of the keys of ``PRIOR``), for the inputs of
    ``load_inputs``. In the precision of the inputs.

    With ``marginalize_uncertainty`` (as in the GWTC-3 analysis), the selection term is marginalised over the Monte
    Carlo uncertainty of mu (Farr 2019, gwpopulation's ``ResamplingVT(marginalize_uncertainty=True)``): mu is replaced
    by mu exp(-(3 + N) / (2 N_eff)), with N_eff = mu^2 / Var(mu), which adds N (3 + N) / (2 N_eff) to ln L."""
    dtype = inputs["event_mass_1"].dtype
    m_grid = jnp.linspace(*M_GRID, dtype=dtype)
    q_grid = jnp.linspace(*Q_GRID, dtype=dtype)
    n_events, n_samples = inputs["event_mass_1"].shape

    def ln_population(x, p, ln_norm_m1, norm_q, ln_norm_z, alpha_chi, beta_chi):
        m1, q, z = x["mass_1"], x["mass_ratio"], x["redshift"]
        ln_p = _ln_primary(m1, p) + _ln_smoothing(m1, p["mmin"], M_MAX, p["delta_m"]) - ln_norm_m1
        nq = jnp.interp(m1, m_grid, norm_q)
        ln_p += jnp.where(nq > 0, _ln_mass_ratio(q, m1, p) - jnp.log(jnp.where(nq > 0, nq, 1.0)), -jnp.inf)
        ln_p += _ln_spin_magnitude(x["a_1"], alpha_chi, beta_chi) + _ln_spin_magnitude(x["a_2"], alpha_chi, beta_chi)
        ln_p += _ln_tilts(x["cos_tilt_1"], x["cos_tilt_2"], p)
        ln_p += jnp.where(z <= inputs["z_max"], (p["lamb"] - 1) * jnp.log1p(z) + x["ln_dvc"] - ln_norm_z, -jnp.inf)
        return ln_p

    def data(who):
        keys = ("mass_1", "mass_ratio", "a_1", "a_2", "cos_tilt_1", "cos_tilt_2", "redshift", "ln_dvc", "ln_prior")
        return {k: inputs[f"{who}_{k}"] for k in keys}

    events, injections = data("event"), data("injection")

    def log_likelihood(p):
        p = {k: jnp.asarray(v, dtype) for k, v in p.items()}
        # the normalisations, on gwpopulation's grids
        prim = jnp.exp(_ln_primary(m_grid, p) + _ln_smoothing(m_grid, p["mmin"], M_MAX, p["delta_m"]))
        ln_norm_m1 = jnp.log(_trapezoid(prim, m_grid))
        q_mass = jnp.exp(_ln_mass_ratio(q_grid[:, None], m_grid[None, :], p))            # (q, m1)
        norm_q = _trapezoid(q_mass, q_grid, axis=0)
        zg = inputs["z_grid"]
        ln_norm_z = jnp.log(_trapezoid(jnp.exp((p["lamb"] - 1) * jnp.log1p(zg) + inputs["z_grid_ln_dvc"]), zg))
        alpha_chi, beta_chi = beta_parameters(p["mu_chi"], p["sigma_chi"])
        args = (p, ln_norm_m1, norm_q, ln_norm_z, alpha_chi, beta_chi)
        ln_w = ln_population(events, *args) - events["ln_prior"]
        ln_bayes = logsumexp(ln_w, axis=-1) - jnp.log(n_samples)
        ln_s = ln_population(injections, *args) - injections["ln_prior"]
        ln_total = logsumexp(ln_s)
        ln_n = inputs["ln_total_generated"]
        ln_mu = ln_total - ln_n
        # Var(mu) = sum w^2 / N^2 - mu^2 / N; converged if mu^2 / Var(mu) > 4 n_events
        ln_var = jnp.log(jnp.exp(logsumexp(2 * ln_s) - 2 * ln_total) - jnp.exp(-ln_n)) + 2 * ln_total - 2 * ln_n
        converged = 2 * ln_mu - ln_var > jnp.log(4.0 * n_events)
        if minimum_event_n_effective:
            ln_n_eff = 2 * logsumexp(ln_w, axis=-1) - logsumexp(2 * ln_w, axis=-1)
            converged &= jnp.all(ln_n_eff > jnp.log(float(n_events)))
        out = jnp.sum(ln_bayes) - n_events * ln_mu
        if marginalize_uncertainty:
            out = out + n_events * (3 + n_events) / 2 * jnp.exp(ln_var - 2 * ln_mu)
        return jnp.where(converged & jnp.isfinite(out), out, -jnp.inf)

    return log_likelihood


class PopulationPrior:
    """The uniform prior of ``PRIOR`` on the hyperparameters, with the spin magnitudes constrained to Beta
    distributions with alpha, beta > 1, in the interface of the samplers of gwsl (sampled in the physical
    parameters)."""

    def __init__(self, ranges=None):
        self.ranges = dict(ranges or PRIOR)
        self.sampled = list(self.ranges)
        self.periodic = {}
        self.log_norm = float(sum(np.log(hi - lo) for lo, hi in self.ranges.values()))

    def to_physical(self, c):
        return dict(c)

    def log_prior(self, c):
        inside = jnp.all(jnp.array([(c[k] >= lo) & (c[k] <= hi) for k, (lo, hi) in self.ranges.items()]))
        alpha, beta = beta_parameters(c["mu_chi"], c["sigma_chi"])
        inside &= (alpha > 1) & (beta > 1)
        return jnp.where(inside, -self.log_norm, -jnp.inf)

    def box(self):
        return dict(self.ranges)


jax.tree_util.register_pytree_node(PopulationPrior, lambda p: ((), tuple(p.ranges.items())),
                                   lambda aux, _: PopulationPrior(dict(aux)))
