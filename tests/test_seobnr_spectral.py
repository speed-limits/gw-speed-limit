"""Spectral projection contracts without CUDA or a framework runtime."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

from gwsl.kernels import seobnr_edges as edges
from gwsl.kernels.seobnr_edges import reweight_rows, reweighting_ess


def test_inclination_and_helicity():
    # A rotated l<=4 signal is a trigonometric polynomial in inclination.
    # The other helicity supplies the missing half-circle.
    rng = np.random.default_rng(35)
    c = rng.normal(size=(9, 4, 7)) + 1j * rng.normal(size=(9, 4, 7))
    x = np.einsum("ij,jme->ime", edges.DESIGN, c)
    sign = np.array([-1, 1, -1, 1])[None, :, None]
    h = np.stack((x[:5], sign * x[5:]), axis=2)
    coeff = edges.angular(h[None])[0]
    np.testing.assert_allclose(coeff[:, :, 0], c, atol=1e-12)
    np.testing.assert_allclose(np.einsum("ij,jmhe->imhe", edges.DESIGN[:5], coeff), h, atol=1e-12)


def test_unwrapped_phase_and_mode_zeros():
    freq = np.arange(20, 450, 2)
    advance = np.array([0.0, 2.8, -4.3])
    h = np.zeros((3, 5, 4, 2, len(freq)), complex)
    h[:, :, 1] = np.exp(2j * advance)[:, None, None, None]
    lifted = edges.orbital_carrier(h, advance, freq)
    expected = advance[:, None, None] * np.arange(1, 5)[None, :, None]
    np.testing.assert_allclose(lifted, np.broadcast_to(expected, lifted.shape), atol=1e-12)


def test_phase_separated_edge_map():
    # All four m groups have a common orbital advance, a constant envelope
    # and a linear-in-spin asymmetric term rotating at the attachment phase.
    anchor = np.array([37, 34, 0.0, 0.0, -0.04, 0.0, 0.0, -0.04, 400.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    n = 15

    def variables(points):
        v = np.array([edges.coordinates(p) for p in points])
        x = (v - edges.coordinates(anchor)) / edges.STEPS
        return x, 2.3 * x[:, 0] + 0.2 * x[:, 1] - 0.1 * x[:, 2] ** 2

    class Solver:
        first_bin = 160
        doubles = [0.0] * 6 + [0.125]

        def attachment(self, points):
            state = np.zeros((len(points), 11))
            state[:, 0] = variables(points)[1]
            # Identity coprecessing frame and spins at the attachment.
            state[:, 1:7] = points[:, 2:8]
            state[:, 7] = 1
            return state

        def spectral_edges(self, points, phases, stride, *, edges):
            assert stride == 8 and len(edges) == n
            x, advance = variables(points)
            angle = advance + phases
            a = points[:, 0] / points[:, :2].sum(axis=1)
            z = (1 - a) * (points[:, 5] + 1j * points[:, 6]) - a * (points[:, 2] + 1j * points[:, 3])
            # Negative second sideband has spin azimuth order +3.
            ph = np.divide(z, z.conj(), out=np.zeros_like(z), where=abs(z) > 0)
            h = (
                1
                + 0.07 * x[:, 1] ** 2
                + 0.19 * (z * ph * np.exp(-2j * angle)).real
                + 0.11 * x[:, 0] * (z.conj() * np.exp(2j * angle)).imag
            )
            vals = np.exp(1j * angle[:, None] * np.arange(1, 5)) * h[:, None]
            a = np.stack((vals, vals * [-1, 1, -1, 1]), axis=2)
            return np.broadcast_to(a[..., None], (*a.shape, n)).copy()

    table = edges.fit_rotated(Solver(), anchor, np.arange(n) * 16)
    p = 16
    main = table[32 : 32 + 416 * 20 * p].reshape(416, 20, p)
    correction = table[32 + 416 * 20 * p :].reshape(416, 16, p)
    np.testing.assert_allclose(main[0, 0, :n], 1.0, atol=2e-6)
    np.testing.assert_allclose(main[9, 16:20, 0], 2.3 * np.arange(1, 5), atol=2e-6)
    np.testing.assert_allclose(main[9, -1, -1], 2.3, atol=2e-6)
    np.testing.assert_allclose(correction[2 * 9, 0, :n], 0.19, atol=2e-6)
    np.testing.assert_allclose(correction[25 * 9, 0, :n], 0.11, atol=2e-6)


@pytest.mark.parametrize("nd", [1, 2, 3])
def test_reference_captures_one_spectrum_per_detector_and_harmonic(nd):
    from gwsl.kernels.seobnr_tables import header_size

    doubles = np.zeros(header_size(nd) + 7 * nd * 3425)
    full = edges.EOB(None, doubles, [], 3425, 160, n_detectors=nd)
    points = np.ones((3, 14))

    def capture(method, n, p, *outputs):
        assert n == len(points)
        np.testing.assert_array_equal(points, p)
        if method == "likelihood":
            scores, spectra = outputs
            scores[:] = np.arange(n)
            spectra.fill(1j)
        else:
            assert method == "attachment"
            (states,) = outputs
            states.fill(0)

    full._call = capture
    scores, spectra = full.reference(points)
    np.testing.assert_array_equal(scores, np.arange(len(points)))
    assert spectra.shape == (nd * 5 * full.n_bins,)
    assert spectra.dtype == np.complex64
    assert full.attachment(points).shape == (len(points), 11)


def test_no_full_calls_in_edge_workspace():
    n = 215
    table = np.zeros(32 + 416 * 36 * 224, np.float32)
    table[8:17] = 1.0
    summary = np.zeros(349 * (n - 1) + 5330 + 24 * n, np.float32)
    edge = edges.EOB(None, [], [], 16 * (n - 1) + 1, 160, relative=summary, count=n - 1, edge_table=table)
    for call, args in [
        (edge.reference, (None,)),
        (edge.spectral_edges, (np.ones((1, 14)), 0)),
        (edge.attachment, (None,)),
        (edge.posterior, (None, None, 1)),
    ]:
        with pytest.raises(ValueError, match="full SEOBNR"):
            call(*args)


def test_nearly_equal_mass_reference():
    x = np.tile(
        [36.0, 35.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 400.0, 0.5, 0.0, 0.0, 0.0, 0.0],
        (64, 1),
    )
    x[0, 9] = 0.0
    assert 0 < edges.reference_rank(x) < 64
    x[:, 1] = x[:, 0]
    with pytest.raises(ValueError, match="no supported"):
        edges.reference_rank(x)


def test_joint_phase_rotation_and_zeros():
    z = np.array([0.0j, 0.1 + 0.3j, -0.4j, 0.2 - 0.01j])
    beta = np.arange(9) * np.pi / 9
    u = edges.sidebands(z, beta)
    np.testing.assert_array_equal(u[:, 0], 0)

    def as_complex(x):
        return x[..., ::2] + 1j * x[..., 1::2]

    alpha = 0.719
    rotation = np.exp(1j * alpha)
    rotated = edges.sidebands(z * rotation, beta + alpha)
    np.testing.assert_allclose(as_complex(rotated), rotation * as_complex(u), atol=1e-12)
    np.testing.assert_allclose(edges.sidebands(z, beta + np.pi), u, atol=1e-12)


def test_carrier_irregular_frequency_grid():
    f = np.array([20.0, 21.0, 24.0, 28.0, 40.0, 55.0, 83.0, 120.0, 169.0, 200.0, 305.0, 448.0])
    h = np.ones((2, 5, 4, 2, len(f)), complex)
    h[1, :, 1] *= np.exp(1j * 0.007 * (f - 120))
    phase = edges.orbital_carrier(h, np.zeros(2), f)
    for m in range(1, 5):
        expected = m * 0.0035 * (np.minimum(2 * f / m, 300.0) - 120)
        np.testing.assert_allclose(phase[1, m - 1], expected, atol=1.0e-12)


def test_fused_draw_preserves_correction():
    class Model:
        def log_likelihood(self, rows):
            return np.array([-1.0, -2.0, -3.0])

        def score_and_draw(self, rows, seed):
            assert seed == 430
            return self.log_likelihood(rows), np.array([0.3, 0.5, 0.9])

    def result():
        return SimpleNamespace(
            weights=np.array([0.4, 0.0, 0.6, 0.0]),
            log_weights=np.log([0.4, 1, 0.6, 1]) + np.array([0, -np.inf, 0, -1200]),
            log_likelihood=np.array([-1.0, -np.inf, -3.0, -1200.0]),
            log_evidence=0.0,
        )

    raw, fused = result(), result()
    for target, seed in ((raw, None), (fused, 430)):
        _, info = reweight_rows(Model(), target, lambda idx: idx, final=True, draw_seed=seed)
        assert info["n_scored"] == 3
    np.testing.assert_array_equal(raw.log_weights, fused.log_weights)
    np.testing.assert_array_equal(raw.log_likelihood, fused.log_likelihood)
    assert raw.log_evidence == fused.log_evidence
    assert fused.weights[-1] > 0
    np.testing.assert_allclose(fused.posterior_phase, [0.3, np.nan, 0.5, 0.9])


def test_catalogue_reweighting_counts_each_draw_once():
    # Compute the Kish denominator on the expanded draws independently.
    p = np.array([0.75, 0.2, 0.05, 0.0])
    old = np.array([3.0, 9.0, 5.0, -np.inf])
    exact = np.array([1003.0, 1010.0, -np.inf, -np.inf])
    index = np.random.default_rng(0).choice(len(p), 5000, p=p)
    ratios = np.exp(exact[index] - old[index] - 1001)
    expected = ratios.sum() ** 2 / (ratios @ ratios)
    info = reweighting_ess(p, old, exact)
    assert info["ess"] == pytest.approx(expected)
    assert info["ess_fraction"] == pytest.approx(expected / 5000)
    assert info["n_not_finite_draws"] == int((index == 2).sum())
    assert info["n_distinct"] == 3
    # Even 5,000 occurrences of a single index have equal importance ratios.
    assert reweighting_ess([1], [0], [3])["ess"] == 5000
    assert reweighting_ess([1], [0], [-np.inf])["ess_fraction"] is None
    with pytest.raises(ValueError, match="nonnegative"):
        reweighting_ess([-1], [0], [0])


def test_reject_bad_spectral_grids():
    for count in [3, 15, 31, 430]:
        with pytest.raises(ValueError, match="adaptive"):
            edges.edge_model(None, None, count=count)
    model = edges.EOB(None, [], [], 3425, 160)
    for offsets in ([0, 8, 8, 3424], [1, 8, 3424], [0, 7, 3424], [0, 8, 128]):
        with pytest.raises(ValueError, match="capture grid"):
            model.spectral_edges(np.ones((1, 14)), 0, 8, edges=offsets)


def features(x):
    return np.column_stack(
        [
            np.ones(len(x)),
            x,
            *(x[:, i] * x[:, j] for i in range(8) for j in range(i, 8)),
        ]
    )


def test_centered_quadratic():
    assert edges.DIRECTIONS.shape == (129, 8)
    # Test every coefficient at once, including the 1/2 on diagonal terms.
    np.testing.assert_allclose(edges.coefficients(features(edges.DIRECTIONS)), np.eye(45))


def test_stencil_coordinates_and_body_order():
    x = np.array([35.5, 35.2, 0.01, 0.02, 0.03, 0.04, 0.05, -0.06, 430, 0.3, 1.2, -0.1, 0.2, 0])
    origin, points, swap = edges.displaced_points(x)
    assert swap.any()
    assert (points[:, 0] >= points[:, 1]).all()
    np.testing.assert_array_equal(points[0], x)
    points[swap, :8] = points[swap][:, [1, 0, 5, 6, 7, 2, 3, 4]]
    delta = np.array([edges.coordinates(p) for p in points]) - origin
    np.testing.assert_allclose(delta / edges.STEPS, edges.DIRECTIONS, atol=1e-12)
    with pytest.raises(ValueError, match="mass or spin"):
        x[2] = 0.99
        edges.displaced_points(x)


def test_recover_underflowed_quadrature_mass():
    volume = np.array([0.1, 0.2, 0.3, 0.4])
    score = np.array([-1e4, 0, -1e4, 0])
    exact = np.array([-np.inf, -1e4, 1.0, 0])
    logw = np.log(volume) + score
    logz = logsumexp(logw)
    obj = SimpleNamespace(
        log_likelihood=score,
        log_weights=logw - logz,
        weights=np.exp(logw - logz),
        log_evidence=logz,
    )
    assert obj.weights[2] == 0
    solver = SimpleNamespace(log_likelihood=lambda i: exact[i])
    _, info = reweight_rows(solver, obj, lambda i: i, final=True)
    expected = volume * np.exp(exact)
    assert info["n_scored"] == len(exact)
    np.testing.assert_allclose(obj.weights, expected / expected.sum(), atol=1e-12)
    np.testing.assert_allclose(obj.log_evidence, np.log(expected.sum()), atol=1e-12)


def test_symmetric_setup_coordinates():
    from gwsl.kernels.seobnr_fit import _coordinates, _sample

    anchors = np.tile([51.0, 32.0, 0.0, 0.0, 0.1, 0.0, 0.0, -0.1, 700.0, 0.5, 0.0, 0.0, 0.0, 0.0], (64, 1))
    points = _sample(anchors, n=512)
    assert np.all(points[:, 0] >= points[:, 1]) and np.all(points[:, 1] > 0)
    assert np.all(np.linalg.norm(points[:, 2:8].reshape(-1, 3), axis=1) < 1)
    assert np.all(points[:, 8] == 1000)
    np.testing.assert_array_equal(points, _sample(anchors, n=512))
    # A common rotation of the transverse spins leaves the carrier unchanged.
    phase, envelope = _coordinates(points)
    for k in (2, 5):
        points[:, [k, k + 1]] = points[:, [k + 1, k]] * [-1, 1]
    rotated, z = _coordinates(points)
    np.testing.assert_allclose(rotated, phase, atol=1.0e-13)
    np.testing.assert_allclose(z, envelope * [1, 1, 1, 1, 1j, -1j, 1j, -1j], atol=1.0e-13)


def test_symmetric_envelope_and_helicities(monkeypatch):
    from gwsl.kernels import seobnr_fit as fit

    rng = np.random.default_rng(123)
    inclination = np.linspace(0, np.pi, 200)
    angles = fit._angles(inclination, np.zeros(len(inclination), complex))
    c, s = angles[:2]
    np.testing.assert_allclose(fit._wigner(2, 2, c, s), c**4)
    np.testing.assert_allclose(fit._wigner(2, -2, c, s), s**4)
    np.testing.assert_allclose(fit._wigner(2, 1, c, s), 2 * c**3 * s)

    # Restrict this analytic test to a constant and a single transverse term.
    monkeypatch.setattr(fit, "_terms", lambda m: iter([(2, 2, ()), (2, 1, (5,))]))
    z = np.zeros((len(c), 8), complex)
    z[:, 5] = rng.normal(size=len(c)) + 1j * rng.normal(size=len(c))
    a = np.array([1 + 2j, 3 - 2j])
    b = np.array([0.2 - 0.4j, -0.8 + 0.9j])
    h = np.stack((s**4, c**4), axis=1)[..., None] * a
    h += np.stack((-2 * c * s**3, 2 * c**3 * s), axis=1)[..., None] * z[:, 5, None, None] * b
    full = SimpleNamespace(edge_gram=lambda x, y: x.conj().T @ np.column_stack((x, y)))
    codes, coeff = fit._envelope(full, 2, z, angles, h)
    assert codes == [(2 << 24) | (6 << 27), 5 | (1 << 21) | (2 << 24) | (5 << 27)]
    np.testing.assert_allclose(coeff[:, 0] + 1j * coeff[:, 1], [a, b], rtol=1e-4)
    np.testing.assert_array_equal(coeff[:, 2], -coeff[:, 1])
    np.testing.assert_array_equal(coeff[:, 3], coeff[:, 0])
