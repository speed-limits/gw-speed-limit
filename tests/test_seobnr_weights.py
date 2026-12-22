"""Check the SEOBNR stage boundaries and posterior correction without requiring CUDA."""

from types import SimpleNamespace

import numpy as np
import pytest

from gwsl.kernels.seobnr import Result
from gwsl.kernels.seobnr_edges import _aligned_rows, reference_rank, reweight_rows


def sampled(n=70, precessing=False):
    p = {"M_c": 30., "q": .8, "d_L": 400., "ra": 1.9, "dec": -.3, "psi": .4, "t_c": -.001}
    if precessing:
        p.update(a_1=.5, a_2=.3, tilt_1=1., tilt_2=2., theta_jn=.9, phi_jl=.7, phi_12=2.)
    else:
        p.update(chi_1=.5, chi_2=-.3, iota=.9)
    samples = {k: np.full(n, v) for k, v in p.items()}
    samples["M_c"] += np.arange(n) * .001
    return Result(samples, np.full(n, 1 / n), 10., .2, 8, 2., .4, {}, np.zeros(n), np.zeros(n))


def score_aligned(full, x, **kwargs):
    return reweight_rows(full, x, lambda i: _aligned_rows(x.samples, i), **kwargs)


def test_rank_and_reweight():
    x = sampled()
    x.samples["q"][-1] = 1.0
    x.weights[0] = 0
    x.weights[1] *= 2
    x.log_likelihood[-2] = 1e3
    full = SimpleNamespace(log_likelihood=lambda rows: np.arange(len(rows)) + 2000.)
    candidates, info = score_aligned(full, x)
    assert info["n_scored"] == 69 and len(candidates) == 64
    assert 68 not in info["indices"] and 69 in info["indices"]
    assert info["indices"][:2] == [69, 67]
    center = reference_rank(candidates)
    assert candidates[center, 0] > candidates[center, 1]
    np.testing.assert_array_equal(candidates[0, 2:8], [0., 0., .5, 0., 0., -.3])
    np.testing.assert_allclose(x.weights[-1], 1 / 70)
    _, corrected = score_aligned(full, x, final=True)
    assert x.weights[0] == 0 and x.weights[-2] == 0
    assert x.weights.sum() == pytest.approx(1)
    assert x.log_likelihood[-1] == 2068 and x.log_likelihood[0] == -np.inf
    assert x.log_evidence == pytest.approx(10 + corrected["log_mean_correction"])


def test_constant_correction_preserves_repeated_samples():
    x = sampled(precessing=True)
    rows = np.ones((70, 14))
    full = SimpleNamespace(log_likelihood=lambda rows: np.full(len(rows), 20.))
    _, correction = reweight_rows(full, x, lambda i: rows[i], final=True)
    assert correction["efficiency"] == pytest.approx(1.)
    assert x.ess == pytest.approx(70.)
    np.testing.assert_allclose(x.weights, 1 / 70)
    assert x.log_evidence == pytest.approx(30.)


def test_log_weights_keep_an_underflowed_point():
    x = sampled()
    x.log_weights = np.full(70, -np.log(69.))
    x.log_weights[0] = -1000.
    x.weights = np.exp(x.log_weights)
    full = SimpleNamespace(log_likelihood=lambda rows: np.r_[1000., np.zeros(len(rows) - 1)])
    _, info = score_aligned(full, x, final=True)
    assert info["n_scored"] == 70
    assert x.weights[0] == pytest.approx(.5)
    assert x.log_evidence == pytest.approx(10. + np.log(2.))


def test_no_overlap():
    full = SimpleNamespace(log_likelihood=lambda rows: np.full(len(rows), -np.inf))
    with pytest.raises(ValueError, match="overlap"):
        score_aligned(full, sampled(), final=True)


def test_initial_time_registration_only():
    x = sampled()
    original = x.samples["t_c"].copy()

    def score(rows):
        target = np.full(len(rows), -.005275)
        # One exceptional binary strongly favors an unrepresentative shift.
        target[::64] = .002
        return -((rows[:, -1] - target) / .001)**2

    full = SimpleNamespace(log_likelihood=score)
    candidates, info = score_aligned(full, x, align_bounds=(-.1, .1))
    alignment = info["time_registration"]
    assert alignment["n_scored"] == (81 + 11) * 64
    assert alignment["offset_seconds"] == pytest.approx(-.004275)
    np.testing.assert_allclose(candidates[:, -1], -.005275)
    np.testing.assert_array_equal(x.samples["t_c"], original)
    with pytest.raises(ValueError, match="initialization"):
        score_aligned(full, x, final=True, align_bounds=(-.1, .1))
