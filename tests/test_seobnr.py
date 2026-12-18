"""Check the SEOBNRv5PHM filter against LAL and run the likelihood and sampler on CUDA."""

import ctypes as ct
import json

import numpy as np
import pytest
from scipy.signal import lfilter
from test_seobnr_tables import event

from gwsl.calibration import event_calibration
from gwsl.coordinates import _antenna
from gwsl.data import frequency_domain
from gwsl.detectors import C, detector
from gwsl.kernels import available, library
from gwsl.kernels.cuda_aligned import Aligned
from gwsl.kernels.seobnr import EOB, cuda_stage
from gwsl.kernels.seobnr_tables import edge_filter, event_tables, highpass_sections, prepare, prepare_arrays
from gwsl.kernels.seobnr_time_bins import antenna, event_arrays
from gwsl.prior import component_masses

F_MIN = 13.33
# LAL's sections for a waveform from 13.33 Hz sampled at 1024 Hz (lal.CreateREAL8IIRFilter)
LAL_SECTIONS = [
    [0.9878156790666854, -1.9756313581333709, 0.9878156790666854, -1.0, 1.9739239759618281, -0.977338740304915],
    [0.9675586069477853, -1.9351172138955706, 0.9675586069477853, -1.0, 1.9334448448995787, -0.936789582891563],
    [0.9526071250005875, -1.905214250001175, 0.9526071250005875, -1.0, 1.903567723775505, -0.906860776226845],
    [0.944706552797807, -1.889413105595614, 0.944706552797807, -1.0, 1.8877802350512716, -0.8910459761399557],
]


def test_highpass_sections():
    assert np.array_equal(highpass_sections(F_MIN, 1 / 1024), np.array(LAL_SECTIONS))


def conditioned_without_passes(h, last, n_total, n1, ns, ne, constants, powers, samples=8192, strip=128):
    """A twin of ``condition_row_f`` in double precision: the segment that the kernel transforms, for a series h
    (plus + i cross) whose last sample that is not zero is ``last``, with LAL's passes over ``n_total`` samples.
    strip: the samples of a taper of stage 2 at most (EdgeFilter::strip: an eighth of a second)."""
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
    n_start, n_end = (min(ns, L2, strip), min(ne, L2, strip)) if stage2 else (0, 1)
    anchor = L2 - n_end
    sums = np.zeros(16, complex)
    for i in range(8):
        d = np.arange(min(reach[i // 2], anchor + 1))
        sums[i] = np.sum(x[anchor - d] * power(i, d))
        d = np.arange(min(reach[i // 2], L2 - n_start))
        sums[8 + i] = np.sum(x[n_start + d] * power(i, d))
    line = np.zeros(4 * strip, complex)
    for at_start in (True, False):
        begin, count, out = (0, n_start, 0) if at_start else (anchor + 1, n_end - 1, 2 * strip)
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
    tapered = inside & ((n < n_start) | (n > anchor))
    filtered = line[np.where(n < n_start, n, 2 * strip + n - anchor - 1)[tapered]]
    v[tapered] = wk[tapered] * (filtered + v[tapered]) - filtered
    before = (shift - m + samples) % samples
    for i in range(8):
        v += coef[16 + i] * power(i, m + 1) + np.where(before >= 1, coef[24 + i] * power(i, before), 0.0)
    return xs + v


@pytest.mark.parametrize("f_min, length, rate", [(F_MIN, 3400, 1024), (20.0, 1500, 1024), (F_MIN, 7900, 1024),
                                                 (F_MIN, 6800, 2048), (20.0, 6000, 4096)])
def test_conditioning(f_min, length, rate):
    """LAL's conditioning of a chirp (its taper, its high-pass filter as passes over the series, the cut of the zeros
    and the tapers of stage 2), against the transform that the kernel makes: the series with the correction of its
    two ends, times the response of the filter. At the sample spacing of an event: the segment of 8 s has 8192
    samples at 1024 Hz and more at a higher rate, and the tapers are as many more samples."""
    scale = rate // 1024
    samples, dt, zeros = 8192 * scale, 1 / rate, 10 * scale
    n1, ns, ne = 508 * scale, round(rate / f_min), 17 * scale
    t = np.arange(length) * dt
    left = t[-1] + 0.01 - t                                         # the time to the merger
    f = np.minimum(0.86 * f_min * (left[0] / left) ** 0.375, 250.0)   # LAL starts the waveform below f_min
    phase = 2 * np.pi * np.cumsum(f) * dt
    amplitude = (f / 250.0) ** (2 / 3) * np.exp(-np.maximum(0.12 - left, 0.0) / 0.004)
    h = np.concatenate([amplitude * (np.exp(1j * phase) + 0.3 * np.exp(-1j * phase)), np.zeros(zeros)])
    last = length - 1
    k = np.arange(len(h))
    lal = h * np.where(k < n1, 0.5 - 0.5 * np.cos(k * np.pi / n1), 1.0)
    for c in highpass_sections(f_min, dt):
        lal = lfilter(c[:3], [1.0, -c[4], -c[5]], lal)
        lal = lfilter(c[:3], [1.0, -c[4], -c[5]], lal[::-1])[::-1]
    lal = lal[:last + 1]
    lal[:ns] *= 0.5 - 0.5 * np.cos(np.arange(ns) * np.pi / ns)
    lal[len(lal) - np.arange(1, ne)] *= 0.5 - 0.5 * np.cos(np.arange(1, ne) * np.pi / ne)
    segment = np.zeros(samples, complex)
    segment[samples - len(lal):] = lal
    response, constants, powers = edge_filter(f_min, dt, samples)
    ours = conditioned_without_passes(h, last, len(h), n1, ns, ne, constants, powers, samples, 128 * scale)
    frequency = np.fft.fftfreq(samples, dt)
    band = (np.abs(frequency) >= 20.0) & (np.abs(frequency) <= 448.0)
    ours, theirs = (response(np.abs(frequency)) * np.fft.fft(ours))[band], np.fft.fft(segment)[band]
    # 5e-8 where the waveform starts well below the band, 2e-6 where it starts at its edge (the response also
    # multiplies the correction there)
    assert np.linalg.norm(ours - theirs) < (1e-7 if f_min < 15.0 else 2e-6) * np.linalg.norm(theirs)


@pytest.fixture(scope="module")
def tables():
    if not available("cuda_eob"):
        pytest.skip("SEOBNR CUDA library not built")
    try:
        driver = ct.CDLL("libcuda.so.1")
    except OSError:
        pytest.skip("CUDA driver not installed")
    count = ct.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ct.byref(count)) or not count.value:
        pytest.skip("no CUDA device")
    return prepare(event())


def points():
    """Thirteen precessing binaries so the last chunk is shorter than the others."""
    rows = np.tile([36., 34., .12, -.03, .05, .04, .16, -.13, 350., .94, 2., .1, 1., .002], (13, 1))
    rows[:, 0] += np.linspace(-1, 1, len(rows))
    rows[:, 6] += np.linspace(.2, -.2, len(rows))
    rows[:, -1] += np.linspace(-.004, .004, len(rows))
    return rows


def test_chunking(tables):
    rows = points()
    full = EOB.from_tables(tables)
    split = EOB.from_tables(tables, rows=5)
    expected = full.log_likelihood(rows)
    assert np.isfinite(expected).all()
    np.testing.assert_array_equal(split.log_likelihood(rows), expected)
    np.testing.assert_array_equal(split.attachment(rows), full.attachment(rows))
    # The draw at a fixed seed depends on the index in the full input.
    scores, draws = split.score_and_draw(rows, seed=17)
    np.testing.assert_array_equal(scores, expected)
    np.testing.assert_array_equal(draws, full.score_and_draw(rows, seed=17)[1])


def test_antisymmetric(tables):
    """The antisymmetric modes affect a binary with in-plane spins. They vanish for aligned spins."""
    source = event()
    doubles, floats, first = event_tables(frequency_domain(source), source.detectors, tables["trigger"],
                                          tables["f_ref"], event_calibration(source), F_MIN, antisymmetric=False)
    without = EOB.from_tables(dict(tables, doubles=doubles, floats=floats, first_bin=first))
    both = EOB.from_tables(tables)
    rows = points()
    aligned = rows.copy()
    aligned[:, [2, 3, 5, 6]] = 0.0
    np.testing.assert_allclose(without.log_likelihood(aligned), both.log_likelihood(aligned), rtol=0, atol=1e-6)
    assert np.max(np.abs(without.log_likelihood(rows) - both.log_likelihood(rows))) > 1e-3


def test_time_bins(tables):
    """Bins in time around one binary follow the full likelihood of the binaries near it. A binary that cannot be
    binned takes the full likelihood."""
    rows = points()
    full = EOB.from_tables(tables)
    arrays = event_arrays(tables)
    samples = np.array([antenna(arrays, *row[10:14])[1] for row in rows]) / arrays["dt"]
    arrival = [(int(a) - 2, int(b) + 2) for a, b in zip(np.floor(samples.min(axis=0)), np.floor(samples.max(axis=0)))]
    binned = full.with_time_bins(rows[6], arrival, (1 / 1.03, 1.03, 3))
    values, _, failures = binned.timed(rows)
    assert not failures.any()
    # ln L is near -330 here: the bins are within a part in a thousand of it
    np.testing.assert_allclose(values, full.log_likelihood(rows), rtol=0, atol=0.5)
    heavier = rows.copy()
    heavier[:, :2] *= 1.5  # no carrier is stretched that far
    assert binned.timed(heavier)[2].all()
    np.testing.assert_array_equal(binned.log_likelihood(heavier), full.log_likelihood(heavier))


def test_density(tables):
    """Check the prior and its Jacobian before comparing the cube density with the physical likelihood."""
    model = EOB.from_tables(tables)
    chart = tables["chart_eob"]
    u = np.random.default_rng(1).random((48, 14), dtype=np.float32)
    u[:, 9] = 0.02 + 0.05 * u[:, 9]  # put most distances inside the prior
    u[0, 9] = 0.0                     # include a rejected point
    rows, lp, source = model.physical(chart, u)
    x = chart[3:17] + chart[17:31] * u.astype(float)
    mc, lnq, d_hat, zenith = x[:, [0, 1, 9, 10]].T
    q, distance, tc = np.exp(lnq), source[:, 9], source[:, 13]
    valid = (100 < distance) & (distance < 2000) & (np.abs(tc) < 0.1)
    np.testing.assert_array_equal(np.isfinite(lp), valid)
    np.testing.assert_allclose(rows[:, :2].T, component_masses(mc, q))
    np.testing.assert_allclose(np.linalg.norm(rows[:, 2:8].reshape(-1, 2, 3), axis=2), x[:, 2:4])
    # The three cosines cancel the sines for the two tilts and theta_jn. All four polar angles contribute 1/2.
    log_prior = (np.log(mc) + 0.4 * np.log1p(q) - 0.2 * lnq + np.log(np.sin(zenith)) - 4 * np.log(2)
                 + float(chart[31]) + float(chart[32]))
    d = distance[valid]
    log_prior = log_prior[valid] + 2 * np.log(d) + np.log(d / d_hat[valid])
    np.testing.assert_allclose(lp[valid], log_prior, rtol=0, atol=1e-9)
    expected = np.full(len(u), -np.inf)
    expected[valid] = model.log_likelihood(rows[valid]) + log_prior
    assert np.isfinite(expected).sum() >= 20
    np.testing.assert_allclose(model.density(chart, u), expected, rtol=1e-6, atol=1e-4)


def injection(tables, mc, tc):
    """Add a PhenomD signal at 400 Mpc to simulated frequency-domain noise in each detector."""
    aligned = Aligned(ct.CDLL(str(library("cuda_aligned"))), tables)
    amplitude, phase = aligned.templates([mc, 0.8, 0.1, -0.2])
    h = amplitude[0] * np.exp(1j * phase[0]) / 400.0
    ci = np.cos(2.5)
    phi, dec = 1.9 - aligned.gmst, -1.2
    n = np.array([np.cos(dec) * np.cos(phi), np.cos(dec) * np.sin(phi), np.sin(dec)])
    rng = np.random.default_rng(0)
    f = aligned.f
    arrays = {"f": f, "t_start": tables["fd"].t_start, "trigger": tables["trigger"], "f_ref": tables["f_ref"],
              "f_wave": F_MIN, "priors": json.dumps(event().priors)}
    psd = 1e-46 * (1 + (50 / f) ** 4 + (f / 300) ** 2)
    for name in aligned.detectors:
        det = detector(name)
        fp, fx, _ = _antenna(det.tensor, n[None], np.array([1.0]))
        t = aligned.trigger + tc - n @ det.vertex / C
        signal = (fp[0] * (1 + ci**2) / 2 - 1j * fx[0] * ci) * h * np.exp(-2j * np.pi * f * t)
        noise = np.sqrt(psd / (4 * aligned.df)) * (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f)))
        arrays["d_" + name], arrays["psd_" + name] = signal + noise, psd
    return prepare_arrays(arrays)


@pytest.mark.skipif(not available("cuda_aligned"), reason="PhenomD CUDA library not built")
def test_short_run(tables):
    """Recover the chirp mass and peak time of a PhenomD injection in Gaussian noise."""
    mc, tc = 30.0, 0.02
    data = injection(tables, mc, tc)
    model = EOB.from_tables(data)
    chart = data["chart_eob"]
    keys = ("M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "theta_jn",
            "d_L", "ra", "dec", "psi", "t_c")
    result, _, _ = cuda_stage(model, chart, data["mirrors"], keys, seed=1, n_live=512, n_delete=256, log=None)
    assert np.isfinite(result.log_evidence) and result.log_evidence > 100.0
    assert abs(result.weights @ result.samples["M_c"] - mc) < 1.0
    selected = result.weights >= 1e-12
    phase, shift = model.posterior(chart, result.cube[selected], seed=1)
    assert np.all(np.abs(shift) < 0.01)
    assert np.all((phase >= 0.0) & (phase < 2 * np.pi))
    peak = result.samples["t_c"][selected] + shift
    assert abs(np.average(peak, weights=result.weights[selected]) - tc) < 5e-3


def test_symmetric_edge_fit(tables):
    """Check the complex normal equations and the two helicities on a partial last chunk."""
    from gwsl.kernels.seobnr_edges import edge_model, reference_rank

    source = event()
    source.settings["antisymmetric"] = False
    model = EOB.from_tables(prepare(source))
    rng = np.random.default_rng(17)
    xy = rng.normal(size=(513, 66, 2)).astype("f").view(np.complex64).reshape(513, 66)
    x, y = xy[:, :39], xy[:, 39:]
    np.testing.assert_allclose(model.edge_gram(x, y), x.conj().T @ xy, rtol=1.e-4, atol=2.e-3)
    rows = points()
    phase = -model.attachment(rows)[:, 0]
    edges = np.array([0, 8, 96, 512, 3424])
    np.testing.assert_allclose(
        model.spectral_edges(rows, None, edges=edges),
        model.spectral_edges(rows, phase, edges=edges),
        rtol=1.e-5, atol=1.e-7,
    )
    # Centre the fiducial as in refit. The test rows are sorted in mass and time.
    refs = np.tile(rows, (5, 1))[:64]
    centre = reference_rank(refs)
    refs[[0, centre]] = refs[[centre, 0]]
    binned, _, _ = edge_model(model, refs)
    assert binned.edge_table[17] == 1
    split = EOB(model.lib, model.doubles, model.floats, model.n_bins, model.first_bin, 5,
                binned.relative, binned.args.count, binned.edge_table)
    score = binned.log_likelihood(rows)
    np.testing.assert_allclose(split.log_likelihood(rows), score, atol=1.e-5, rtol=0)
    assert np.isfinite(score).all()
    assert np.max(abs(score - model.log_likelihood(rows))) < 2.


@pytest.mark.skipif(not available("cuda_eob_3"), reason="three-detector SEOBNR CUDA library not built")
def test_virgo_strain_enters_full_and_binned_scores(tables):
    from gwsl.kernels.seobnr_edges import edge_model, reference_rank

    source = event(("H1", "L1", "V1"))
    source.settings["antisymmetric"] = False
    refs = np.tile(points(), (5, 1))[:64]
    centre = reference_rank(refs)
    refs[[0, centre]] = refs[[centre, 0]]
    model = EOB.from_tables(prepare(source))
    strain, t0, rate = source.strain["V1"]
    source.strain["V1"] = (-strain, t0, rate)
    changed = EOB.from_tables(prepare(source))
    raw = model.reference(refs[:1])[1].reshape(3, 5, model.n_bins)
    assert np.all(np.linalg.norm(raw, axis=(1, 2)) > 0)
    full = model(refs)
    delta = changed(refs) - full
    assert np.isfinite(delta).all() and np.max(np.abs(delta)) > 1e-3
    edge = edge_model(model, refs)[0]
    other = edge_model(changed, refs)[0]
    binned = edge(refs)
    valid = (binned > -10000) & (other(refs) > -10000)
    assert np.any(valid) and np.max(np.abs((other(refs) - binned)[valid])) > 1e-3
