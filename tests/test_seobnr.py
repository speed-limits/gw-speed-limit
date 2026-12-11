"""SEOBNRv5PHM: the conditioning of its kernels against LAL's (on any machine), and the kernels on a GPU that has
them: the likelihood in chunks, the density, the option of the antisymmetric modes, and a short run."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.signal import lfilter
from test_relbin import TRIGGER, P

from gwsl import kernels
from gwsl.coordinates import SamplingCoordinates, network_weights
from gwsl.data import FrequencyData
from gwsl.detectors import detector, project, response, sidereal_time
from gwsl.kernels import seobnr
from gwsl.prior import Bounds, PrecessingPrior, component_masses, lal_frame_spins
from gwsl.waveforms import WAVEFORMS

F_REF, F_MIN = 20.0, 13.33
NODES = np.geomspace(20.0, 448.0, 10)
# LAL's sections for a waveform from 13.33 Hz sampled at 1024 Hz (lal.CreateREAL8IIRFilter)
LAL_SECTIONS = [
    [0.9878156790666854, -1.9756313581333709, 0.9878156790666854, -1.0, 1.9739239759618281, -0.977338740304915],
    [0.9675586069477853, -1.9351172138955706, 0.9675586069477853, -1.0, 1.9334448448995787, -0.936789582891563],
    [0.9526071250005875, -1.905214250001175, 0.9526071250005875, -1.0, 1.903567723775505, -0.906860776226845],
    [0.944706552797807, -1.889413105595614, 0.944706552797807, -1.0, 1.8877802350512716, -0.8910459761399557],
]


def synthetic_data():
    """Eight seconds of noise in two detectors between 20 and 448 Hz, with an IMRPhenomD signal 6 s after the start."""
    rng = np.random.default_rng(0)
    df = 0.125
    f = np.arange(160, 3585) * df
    psd = 1e-46 * (1 + (50 / f) ** 4 + (f / 300) ** 2)
    data = {det: np.sqrt(psd / (4 * df)) * (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) for det in ("H1", "L1")}
    t_start = TRIGGER - 6.0
    h_plus, h_cross = WAVEFORMS["IMRPhenomD"](jnp.asarray(f), P, F_REF)
    for det in ("H1", "L1"):
        f_plus, f_cross, delay = response(detector(det), P["ra"], P["dec"], P["psi"], sidereal_time(TRIGGER))
        data[det] = data[det] + np.asarray(project(jnp.asarray(f), h_plus, h_cross, f_plus, f_cross,
                                                   TRIGGER - t_start + P["t_c"] + delay))
    return FrequencyData(f, df, data, {"H1": psd, "L1": psd}, t_start)


def calibration(sigma=0.05, mu=0.01):
    return {det: {"f": NODES, "mu_A": np.full(10, mu), "sigma_A": np.full(10, sigma), "mu_phi": np.full(10, -mu),
                  "sigma_phi": np.full(10, sigma)} for det in ("H1", "L1")}


def likelihood(fd, **options):
    return kernels.seobnr_likelihood(fd, ["H1", "L1"], TRIGGER, F_REF, calibration(), f_min=F_MIN, **options)


def test_highpass_sections():
    assert np.array_equal(seobnr.highpass_sections(F_MIN, 1 / 1024), np.array(LAL_SECTIONS))


def conditioned_without_passes(h, last, n_total, n1, ns, ne, constants, powers, samples=8192):
    """A twin of ``condition_row_f`` in double precision: the segment that the kernel transforms, for a series h
    (plus + i cross) whose last sample that is not zero is ``last``, with LAL's passes over ``n_total`` samples."""
    kappa0, reach = constants[0], constants[1:5].astype(int)
    paired = lambda a: np.stack([a, a.conj()], 1).ravel()
    pole, alpha = (paired(constants[k:k + 8].view(complex)) for k in (5, 13))
    m_end, m_start = (constants[k:k + 128].view(complex).reshape(8, 8) for k in (21, 149))
    first = np.concatenate([[0], np.cumsum(reach)])

    def power(i, d):
        inside = d < reach[i // 2]
        value = powers[first[i // 2] + np.where(inside, d, 0)].astype(complex)
        return np.where(inside, value.conj() if i % 2 else value, 0.0)

    L2, shift = last + 1, samples - last - 1
    k = np.arange(L2)
    x = h[:L2] * np.where(k < n1, 0.5 - 0.5 * np.cos(k * np.pi / n1), 1.0)
    stage2 = L2 >= 8
    n_start, n_end = (min(ns, L2, 128), min(ne, L2, 128)) if stage2 else (0, 1)
    anchor = L2 - n_end
    sums = np.zeros(16, complex)
    for i in range(8):
        d = np.arange(min(reach[i // 2], anchor + 1))
        sums[i] = np.sum(x[anchor - d] * power(i, d))
        d = np.arange(min(reach[i // 2], L2 - n_start))
        sums[8 + i] = np.sum(x[n_start + d] * power(i, d))
    line = np.zeros(512, complex)
    for at_start in (True, False):
        begin, count, out = (0, n_start, 0) if at_start else (anchor + 1, n_end - 1, 256)
        source = sums[8:] if at_start else sums[:8]
        before = np.zeros(8, complex) if at_start else pole * source
        whole, pw = (np.zeros(8, complex) if at_start else source.copy()), np.ones(8, complex)
        for j in range(count):
            line[out + j] = kappa0 * x[begin + j] + np.sum(alpha * before)
            if at_start:
                whole, pw, before = whole + x[begin + j] * pw, pw * pole, pole * (before + x[begin + j])
            else:
                whole = before + x[begin + j]
                before = pole * whole
        if at_start:
            whole = whole + pw * source
        after = pole * source if at_start else np.zeros(8, complex)
        for j in range(count - 1, -1, -1):
            line[out + j] += np.sum(alpha * after)
            after = pole * (after + x[begin + j])
        sums[8 if at_start else 0:16 if at_start else 8] = whole
    gap = n_total - L2
    far = np.array([power(i, np.array(gap)) for i in range(8)])
    coef = np.concatenate([far * (m_end @ (far * sums[:8])), m_start @ sums[8:], -alpha * sums[:8], -alpha * sums[8:]])
    xs = np.zeros(samples, complex)
    xs[shift:] = x
    m = np.arange(samples)
    n = m - shift
    inside = n >= 0
    v = np.zeros(samples, complex)
    for i in range(8):
        v += np.where(inside, coef[i] * power(i, np.where(inside, L2 - 1 - n, 0))
                      + coef[8 + i] * power(i, np.where(inside, n, 0)), 0.0)
    wk = np.ones(samples)
    wk[inside & (n < n_start)] *= (0.5 - 0.5 * np.cos(n * np.pi / ns))[inside & (n < n_start)]
    wk[inside & (n > anchor)] *= (0.5 - 0.5 * np.cos((L2 - n) * np.pi / ne))[inside & (n > anchor)]
    strip = inside & ((n < n_start) | (n > anchor))
    filtered = line[np.where(n < n_start, n, 256 + n - anchor - 1)[strip]]
    v[strip] = wk[strip] * (filtered + v[strip]) - filtered
    before = (shift - m + samples) % samples
    for i in range(8):
        v += coef[16 + i] * power(i, m + 1) + np.where(before >= 1, coef[24 + i] * power(i, before), 0.0)
    return xs + v


@pytest.mark.parametrize("f_min, length", [(F_MIN, 3400), (20.0, 1500), (F_MIN, 7900)])
def test_conditioning(f_min, length):
    """LAL's conditioning of a chirp (its taper, its high-pass filter as passes over the series, the cut of the zeros
    and the tapers of stage 2), against the transform that the kernel makes: the series with the correction of its
    two ends, times the response of the filter."""
    dt, n1, ns, ne, zeros = 1 / 1024, 508, 77, 17, 10
    t = np.arange(length) * dt
    left = t[-1] + 0.01 - t                                         # the time to the merger
    f = np.minimum(0.86 * f_min * (left[0] / left) ** 0.375, 250.0)   # LAL starts the waveform below f_min
    phase = 2 * np.pi * np.cumsum(f) * dt
    amplitude = (f / 250.0) ** (2 / 3) * np.exp(-np.maximum(0.12 - left, 0.0) / 0.004)
    h = np.concatenate([amplitude * (np.exp(1j * phase) + 0.3 * np.exp(-1j * phase)), np.zeros(zeros)])
    last = length - 1
    k = np.arange(len(h))
    lal = h * np.where(k < n1, 0.5 - 0.5 * np.cos(k * np.pi / n1), 1.0)
    for c in seobnr.highpass_sections(f_min, dt):
        lal = lfilter(c[:3], [1.0, -c[4], -c[5]], lal)
        lal = lfilter(c[:3], [1.0, -c[4], -c[5]], lal[::-1])[::-1]
    lal = lal[:last + 1]
    lal[:ns] *= 0.5 - 0.5 * np.cos(np.arange(ns) * np.pi / ns)
    lal[len(lal) - np.arange(1, ne)] *= 0.5 - 0.5 * np.cos(np.arange(1, ne) * np.pi / ne)
    segment = np.zeros(8192, complex)
    segment[8192 - len(lal):] = lal
    response, constants, powers = seobnr.edge_filter(f_min, dt)
    ours = conditioned_without_passes(h, last, len(h), n1, ns, ne, constants, powers)
    frequency = np.fft.fftfreq(8192, dt)
    band = (np.abs(frequency) >= 20.0) & (np.abs(frequency) <= 448.0)
    ours, theirs = (response(np.abs(frequency)) * np.fft.fft(ours))[band], np.fft.fft(segment)[band]
    # 5e-8 where the waveform starts well below the band, 2e-6 where it starts at its edge (the response also
    # multiplies the correction there)
    assert np.linalg.norm(ours - theirs) < (1e-7 if f_min < 15.0 else 2e-6) * np.linalg.norm(theirs)


def gpu():
    try:
        return jax.devices("gpu")[0]
    except RuntimeError:
        return None


on_gpu = pytest.mark.skipif(not seobnr.built() or gpu() is None, reason="no GPU, or no kernels of SEOBNRv5PHM in the GPU library")


def chart():
    """The sampling coordinates of a prior around the signal, and their box."""
    fd = synthetic_data()
    gmst = sidereal_time(TRIGGER)
    prior = PrecessingPrior(Bounds((25.0, 35.0), 0.2, 0.99, (100.0, 2000.0), (-0.1, 0.1)), ["H1", "L1"], gmst)
    coordinates = SamplingCoordinates(prior, network_weights(fd, ["H1", "L1"]), gmst)
    box = coordinates.box(2000.0)
    box["tau"] = tuple(float(x) for x in prior.box["t_det"])
    return fd, coordinates, box


def physical_rows(coordinates, c):
    """The rows of ``CompiledSeobnrLikelihood.log_likelihood`` for points of the sampling coordinates."""
    with jax.enable_x64(True):
        p = jax.vmap(coordinates.to_physical)({k: jnp.asarray(v, jnp.float64) for k, v in c.items()})
        iota, chi_1, chi_2 = jax.vmap(lambda q: lal_frame_spins(q, F_REF))(p)
        m_1, m_2 = component_masses(p["M_c"], p["q"])
        rows = jnp.concatenate([jnp.stack([m_1, m_2], 1), chi_1, chi_2,
                                jnp.stack([p["d_L"], iota, p["ra"], p["dec"], p["psi"], p["t_c"]], 1)], 1)
    return np.asarray(rows)


def points(n, seed=2):
    """Rows of the likelihood for draws from the prior around the signal."""
    fd, coordinates, _ = chart()
    return fd, physical_rows(coordinates, coordinates.sample(np.random.default_rng(seed), n))


@on_gpu
def test_chunking():
    fd, rows = points(12)
    assert np.array_equal(likelihood(fd, rows=5).log_likelihood(rows), likelihood(fd).log_likelihood(rows))


@on_gpu
def test_antisymmetric():
    """The antisymmetric modes come from the spins in the plane of the orbit: leaving them out changes ln L of a
    precessing binary, and not that of one whose spins are along the axis of the orbit."""
    fd, rows = points(12)
    aligned = rows.copy()
    aligned[:, [2, 3, 5, 6]] = 0.0
    without, both = likelihood(fd, antisymmetric=False), likelihood(fd)
    assert np.allclose(without.log_likelihood(aligned), both.log_likelihood(aligned), rtol=0, atol=1e-6)
    assert np.max(np.abs(without.log_likelihood(rows) - both.log_likelihood(rows))) > 1e-3


@on_gpu
def test_density():
    fd, coordinates, box = chart()
    like = likelihood(fd)
    rng = np.random.default_rng(1)
    c = coordinates.sample(rng, 48)
    keys = list(coordinates.sampled)
    lo, width = np.array([box[k][0] for k in keys]), np.array([box[k][1] - box[k][0] for k in keys])
    u = ((np.stack([c[k] for k in keys], 1) - lo) / width).astype(np.float32)
    u = u[np.all((u > 0) & (u < 1), axis=1)]
    x = lo + width * u.astype(float)                    # the points as the kernel reads them
    c = {k: x[:, i] for i, k in enumerate(keys)}
    with jax.enable_x64(True):
        log_prior = np.asarray(jax.vmap(coordinates.log_prior)({k: jnp.asarray(v) for k, v in c.items()}))
    expected = like.log_likelihood(physical_rows(coordinates, c)) + log_prior + np.sum(np.log(width))
    ours = np.asarray(kernels.density(like, coordinates, box)(jnp.asarray(u)))
    assert np.array_equal(np.isfinite(ours), np.isfinite(expected))
    finite = np.isfinite(expected)
    assert finite.sum() >= 20
    # the chart of the kernel rounds differently from that of Python
    d = np.abs(ours - expected)[finite]
    assert np.median(d) < 0.02 and np.max(d) < 0.5


@on_gpu
def test_short_run():
    fd, coordinates, box = chart()
    like = likelihood(fd)
    result = kernels.latent_nested_sampling(like, coordinates, box, n_live=512, n_delete=256, head="M", block="IGGG",
                                            n_blocks=2, n_candidates=8, width=0.5, n_modes=4,
                                            mode_keys=["phi_jl", "cos_theta_jn"], seed=1, log=None)
    attachment = result.samples["t_c"].copy()
    kernels.peak_times(like, coordinates, box, result, seed=1)
    w = result.weights
    assert np.isfinite(result.log_evidence) and result.log_evidence > 100.0       # a signal of SNR about 25
    assert abs(np.sum(w * result.samples["M_c"]) - P["M_c"]) < 1.0
    shift = result.samples["t_c"] - attachment
    chosen = w >= seobnr.WEIGHT_MIN
    assert np.all(np.abs(shift[chosen]) < 0.01)                    # the peak of the strain is next to the attachment
    assert np.all((result.samples["phase"] >= 0.0) & (result.samples["phase"] < 2 * np.pi))
    assert abs(np.sum(w * result.samples["t_c"]) - P["t_c"]) < 5e-3               # the peak is at the signal's
