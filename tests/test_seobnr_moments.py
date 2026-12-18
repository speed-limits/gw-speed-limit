"""Compare the CUDA input tables with dense sums of synthetic detector spectra."""

import numpy as np
import pytest

from gwsl.kernels.seobnr_moments import _curvature_edges, adaptive_edges, pack_relative


def event(nd=2):
    rng = np.random.default_rng(31)
    nf = 129
    h = rng.uniform(0.2, 1.5, (nd, 5, nf)) * np.exp(1j * rng.uniform(-np.pi, np.pi, (nd, 5, nf)))
    dw = (rng.normal(size=(nd, nf)) + 1j * rng.normal(size=(nd, nf))).astype(np.complex64)
    w = rng.uniform(0.1, 1, (nd, nf)).astype(np.float32)
    header = np.zeros(108 + 43 * nd)
    header[6] = 0.125
    offset = 8 + 13 * nd
    header[offset : offset + 100] = rng.normal(size=100)
    bounds = np.array([0, 1, 4, 5, 12, 21, 43, 48, 90, nf])
    header[-10 * nd:] = np.tile(bounds, nd)      # (the same nodes in every detector)
    b = np.concatenate([np.arange(n) / n for n in np.diff(bounds)])
    a = 1 - b
    phi = np.column_stack((a, b, (a**3 - a) / 6, (b**3 - b) / 6))
    floats = np.r_[dw.ravel().view(np.float32), w.ravel(), np.tile(phi.ravel(), nd)].astype(np.float32)
    return h, floats, header, dw, w


@pytest.mark.parametrize("stride", [8, 16, None])
@pytest.mark.parametrize("nd", [1, 2, 3])
def test_piecewise_affine_ratios(stride, nd):
    h, floats, header, dw, w = event(nd)
    nf = h.shape[-1]
    edges = np.array([0, 8, 24, 32, 56, 64, 88, 120, 128]) if stride is None else np.arange(0, nf, stride)
    n, e = len(edges) - 1, len(edges)
    packed = pack_relative(h, floats, header, edges)
    assert packed.dtype == np.float32 and packed.flags.c_contiguous
    assert packed.shape == (n + 5310 + nd * (174 * n + 10 + 12 * e),)
    with pytest.raises(ValueError, match="double-precision"):
        pack_relative(h, floats, header.astype(np.float32), edges)
    dn = nd * n
    lengths = [n, 10 * dn, 10 * dn, 50 * dn, 50 * dn, 50 * dn, 4 * dn, 10 * nd, 360, 4950, 10 * nd * e]
    widths, a0, a1, b0, b1, b2, phi, ranges, k1, kk, inv, seed = np.split(packed, np.cumsum(lengths))
    np.testing.assert_array_equal(widths, np.diff(edges) * header[6])
    a0, a1 = [v.view(np.complex64).reshape(nd, 5, n) for v in (a0, a1)]
    b0, b1, b2 = [v.view(np.complex64).reshape(nd, 5, 5, n) for v in (b0, b1, b2)]
    inv = inv.view(np.complex64).reshape(nd, 5, e)
    seed = seed.view(np.complex64).reshape(nd, e)
    np.testing.assert_array_equal(inv[0, 2], edges)
    inv[0, 2] = 0
    for v in (a0, a1, b0, b1, b2, inv):
        assert not v[:, 2].any()
    for v in (b0, b1, b2):
        assert not v[:, :, 2].any()

    # Distinct complex slopes in every bin and channel exercise both the phase
    # convention and the quadratic term in the products of two linear ratios.
    rng = np.random.default_rng(51)
    values = rng.normal(size=(nd * 5, e)) + 1j * rng.normal(size=(nd * 5, e))
    dense = h * np.array([np.interp(np.arange(nf), edges, y) for y in values]).reshape(h.shape)
    phase_sum = (dense[:, 0, edges].conj() * seed).sum(-1)
    np.testing.assert_allclose(phase_sum, (dense[:, 0].conj() * dw).sum(-1), atol=3e-6, rtol=1e-6)

    modes = np.zeros_like(dense)
    modes[:, [0, 1, 3, 4]] = dense[:, 1:]
    ratio = modes[..., edges] * inv
    mid = (ratio[..., 1:] + ratio[..., :-1]) / 2
    slope = np.diff(ratio, axis=-1) / widths
    data = a0 * mid + a1 * slope

    def cross(x, y):
        return x[:, :, None].conj() * y[:, None, :]

    power = b0 * cross(mid, mid) + b1 * (cross(mid, slope) + cross(slope, mid)) + b2 * cross(slope, slope)
    for i in range(n):
        section = slice(edges[i], edges[i + 1] if i + 1 < n else nf)
        x = modes[..., section]
        z = np.einsum("djf,df->dj", x, dw[:, section].conj())
        g = np.einsum("djf,dkf,df->djk", x.conj(), x, w[:, section])
        np.testing.assert_allclose(data[..., i], z, atol=3e-6, rtol=1e-6)
        np.testing.assert_allclose(power[..., i], g, atol=3e-6, rtol=1e-6)

    # Calibration intervals may be empty or start precisely at a bin centre.
    centers = (edges[:-1] + edges[1:]) // 2
    expected = floats[3 * nd * nf : (3 * nd + 4) * nf].reshape(nf, 4)[centers]
    np.testing.assert_array_equal(phi.reshape(nd, n, 4), np.stack([expected] * nd))
    start = np.searchsorted(centers, header[-10:])
    np.testing.assert_array_equal(ranges, np.tile(start, nd))
    iv = np.repeat(np.arange(9), np.diff(start))
    basis = np.einsum("bm,bmj->bj", expected, k1.reshape(9, 4, 10)[iv])
    p, q = np.triu_indices(4)
    j, k = np.triu_indices(10)
    product = np.einsum("bm,bmj->bj", expected[:, p] * expected[:, q], kk.reshape(9, 10, 55)[iv])
    np.testing.assert_allclose(product, basis[:, j] * basis[:, k], atol=5e-7)


def test_invalid_tables():
    h, floats, header, _, _ = event()
    edges = np.arange(0, h.shape[-1], 8)
    with pytest.raises(ValueError, match="five"):
        pack_relative(h[:, 1:], floats, header, edges)
    with pytest.raises(ValueError, match="event tables"):
        pack_relative(h, floats[:-1], header, edges)
    invalid = header.copy()
    invalid[175] = invalid[176] + 1
    with pytest.raises(ValueError, match="calibration"):
        pack_relative(h, floats, invalid, edges)
    for channel, value in ((0, 0), (4, 0), (2, np.nan)):
        bad = h.copy()
        bad[1, channel, -1] = value
        with pytest.raises(ValueError, match="fiducial"):
            pack_relative(bad, floats, header, edges)


def test_edge_validation():
    h, floats, header, *_ = event()
    for edges in ([0, 32, 32, 128], [0, 32, 120], [0.0, 128.0], [1, 128], [0, 32, 8, 128]):
        with pytest.raises(ValueError, match="edges"):
            pack_relative(h, floats, header, edges=edges)


def test_curvature_density():
    y = np.ones((4, 2, 4, 429), complex)
    w = np.ones((2, 429))
    even = _curvature_edges(y, w, 60)
    assert np.ptp(np.diff(even)) <= 8
    y[1:, :, 2, 70] = 3 + 2j
    narrow = _curvature_edges(y, w, 60)
    assert narrow.shape == (61,) and narrow[0] == 0 and narrow[-1] == 3424
    assert (np.diff(narrow) > 0).all() and not (narrow % 8).any()
    assert np.sum(abs(narrow - 560) <= 64) > np.sum(abs(even - 560) <= 64)
    y[0, :, 1, 30] = 0
    assert np.isfinite(_curvature_edges(y, w, 60)).all()
    with pytest.raises(ValueError, match="count"):
        _curvature_edges(y, w, 429)


def test_adaptive_projection():
    class Mock:
        n_detectors = 2
        first_bin = 160
        n_bins = 3425
        doubles = np.zeros(184)
        doubles[6] = 0.125
        doubles[8:17] = doubles[21:30] = np.diag([0.5, -0.5, 0]).ravel()
        floats = np.ones(10 * n_bins)

        @staticmethod
        def spectral_edges(points, base, stride):
            assert base == 0 and stride == 8
            y = np.ones((len(points), 4, 2, 429), complex)
            y[1:, 1, :, 140] = 0.5j
            return y

    points = np.zeros((64, 14))
    offsets = adaptive_edges(Mock(), points)
    assert offsets.dtype == np.int32 and offsets.shape == (61,)
    assert offsets[0] == 0 and offsets[-1] == 3424 and (np.diff(offsets) > 0).all()
    assert np.sum(abs(offsets - 1120) <= 64) > 8
