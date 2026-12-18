"""SEOBNR spectral ratios in the layout of gwsl's precessing CUDA bin sums."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..coordinates import _antenna
from ..detectors import C


def _calibration(header, basis, midpoint, nd):
    """The event already has the cubic basis at every integer frequency sample."""
    # Eight scalars, one geometry per detector, the node matrix, then amplitude and phase variances.
    start = 8 + 13 * nd
    c = header[start : start + 100].reshape(10, 10)
    start += 100 + 20 * nd
    boundaries = header[start : start + 10]
    if boundaries[0] != 0 or boundaries[-1] != len(basis) or np.any(np.diff(boundaries) < 0):
        raise ValueError("invalid SEOBNR calibration intervals")
    intervals = np.searchsorted(boundaries, midpoint, side="right") - 1
    ranges = np.searchsorted(intervals, np.arange(10))
    phi = basis[midpoint]

    # As in gwsl.kernels.precessing._spline_tables, in upper-triangle order.
    eye = np.eye(10)
    k1 = np.stack((eye[:-1], eye[1:], c[:-1], c[1:]), axis=1)
    i, j = np.triu_indices(4)
    g, l = np.triu_indices(10)
    left, right = k1[:, i], k1[:, j]
    kk = left[..., g] * right[..., l] + (i != j)[:, None] * right[..., g] * left[..., l]
    return np.tile(phi, (nd, 1)), np.tile(ranges, nd), k1, kk


def _curvature_edges(spectra, weight, count):
    """Equidistribute estimated squared interpolation error on a 1 Hz pilot grid.

    Linear interpolation over a bin of width h has squared integral error
    h**5 / 120 times g = sum W |H0 * r''|**2, where r = H/H0. Minimizing
    integral(g / density**4) at fixed bin count gives density ~ g**(1/5).
    Here the sum includes all detectors and all four harmonics. The first
    training point supplies H0. No training spectra are used at sampling time.
    """
    end = spectra.shape[-1] - 1
    if not isinstance(count, (int, np.integer)) or not 1 <= count <= end or end < 2:
        raise ValueError("invalid adaptive bin count")
    ref = spectra[0]
    if not np.isfinite(spectra).all() or not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("invalid adaptive training data")
    # Remove roundoff-sized zero crossings from the pilot metric only.
    # pack_relative checks the actual denominators at every chosen edge.
    good = abs(ref) > 1e-12 * abs(ref).max(axis=(1, 2), keepdims=True)
    ratio = np.divide(spectra, ref, where=good, out=np.zeros_like(spectra))
    curvature = np.diff(ratio, 2, axis=-1) * ref[..., 1:-1]
    g = (abs(curvature) ** 2 * weight[:, None, 1:-1]).mean(axis=(0, 1, 2))
    density = gaussian_filter1d(np.pad(g, 1, mode="edge") ** 0.2, 1.8)
    if density.max() == 0:
        density.fill(1)
    cumulative = np.r_[0.0, np.cumsum((density[1:] + density[:-1]) * 0.5)]
    target = np.linspace(0.0, cumulative[-1], count + 1)
    q = np.rint(np.interp(target, cumulative, np.arange(end + 1))).astype(np.int32)
    # Remove repeated rounded quantiles with room for all remaining bins.
    q[0], q[-1] = 0, end
    i = np.arange(count + 1, dtype=np.int32)
    return 8 * (i + np.minimum(np.maximum.accumulate(q - i), end - count))


def adaptive_edges(full, points, count=60):
    """Project the refit points at zero base phase and return dense frequency offsets."""
    header = full.doubles
    nf, nd = full.n_bins, full.n_detectors
    if (nf - 1) % 8 or header[6] != 0.125 or len(points) < 2:
        raise ValueError("adaptive edges require an 8 second event and multiple training points")
    h = full.spectral_edges(points, 0.0, 8)
    ra, dec, psi, tc = points[:, 10:].T
    phi = ra - (header[0] + header[1] * tc)
    n = np.stack((np.cos(dec) * np.cos(phi), np.cos(dec) * np.sin(phi), np.sin(dec)), axis=1)
    f = header[6] * (full.first_bin + np.arange(0, nf, 8))
    detectors = []
    for det in header[8 : 8 + 13 * nd].reshape(nd, 13):
        fp, fx, _ = _antenna(det[:9].reshape(3, 3), n, psi)
        antenna = (fp + 1j * fx)[:, None, None]
        response = antenna * h[:, :, 0] + antenna.conj() * h[:, :, 1]
        # The common event origin cancels from the per-detector ratio.
        delay = tc - n @ det[9:12] / C
        detectors.append(response * np.exp(-2j * np.pi * f * delay[:, None, None]))
    weight = full.floats[2 * nd * nf : 3 * nd * nf].reshape(nd, nf)[:, ::8]
    return _curvature_edges(np.stack(detectors, axis=1), weight, count)


def pack_relative(reference, floats, doubles, edges):
    """Pack a fixed fiducial for the two passes of the SEOBNR likelihood.

    reference[d,0] is the detector's phase-zero quadrupole. Channels 1..4 are
    the four harmonics at the fitted phase. All five spectra include the time
    shift of the detector and use detector_strain's scaled units.

    For D detectors and E edges, the real arrays are
    widths, A0, A1, B0, B1, B2, phi, ranges, K1, KK, in acct_constants and
    acct_lists order. The remaining complex64 arrays are inverse[D,5,E] and
    seed[D,E]. The unused inverse[0,2] slot holds dense grid offsets.
    """
    h = np.asarray(reference, dtype=np.complex128)
    if h.ndim != 3 or not 1 <= len(h) <= 3 or h.shape[1] != 5:
        raise ValueError("expected one to three detectors and five SEOBNR spectra")
    nd, _, nf = h.shape
    size = nd * nf
    f = np.ascontiguousarray(floats, dtype=np.float32)
    header = np.ascontiguousarray(doubles)
    if header.dtype != np.float64:
        raise ValueError("expected a double-precision SEOBNR header")
    if (f.ndim != 1 or f.size < 7 * size or header.ndim != 1
            or header.size < 108 + 43 * nd or not header[6] > 0):
        raise ValueError("invalid SEOBNR event tables")
    dw = f[: 2 * size].view(np.complex64).reshape(nd, nf).astype(np.complex128)
    w = f[2 * size : 3 * size].reshape(nd, nf).astype(float)
    bases = f[3 * size : 7 * size].reshape(nd, nf, 4)
    if not (bases == bases[0]).all():
        raise NotImplementedError("the edge model takes detectors with the same calibration nodes")
    basis = bases[0]
    edges = np.asarray(edges)
    if (
        edges.ndim != 1
        or len(edges) < 2
        or edges.dtype.kind not in "iu"
        or edges[0] != 0
        or edges[-1] != nf - 1
        or np.any(edges[1:] <= edges[:-1])
    ):
        raise ValueError("explicit edges must increase from zero through the whole band")
    edges = edges.astype(np.int64)
    knots = h[..., edges]
    if not np.isfinite(h).all() or np.any(np.abs(knots) <= 1e-12 * np.abs(h).max(axis=(1, 2), keepdims=True)):
        raise ValueError("choose a fiducial with finite, nonzero harmonics at the bin edges")

    df = float(header[6])
    widths = np.diff(edges) * df
    mid = (edges[:-1] + edges[1:]) // 2
    # The final frequency belongs to the last bin, including its right endpoint.
    centers = (edges[:-1] + edges[1:]) / 2
    x = np.empty(nf)
    x[:-1] = (np.arange(nf - 1) - np.repeat(centers, np.diff(edges))) * df
    x[-1] = widths[-1] / 2

    def integrate(a):
        return np.add.reduceat(a, edges[:-1], axis=-1)

    # acct_kernel multiplies h/h0 by conj(data)*h0, and conj(u_j)*u_k by
    # conj(h0_j)*h0_k. No additional normalization is needed in scaled units.
    slots = [0, 1, 3, 4]
    modes = np.zeros_like(h)
    modes[:, slots] = h[:, 1:]
    inverse = np.zeros_like(knots)
    inverse[:, slots] = 1 / knots[:, 1:]
    inverse[0, 2] = edges
    data = modes * dw[:, None].conj()
    power = modes[:, :, None].conj() * modes[:, None, :] * w[:, None, None]
    a0, a1 = integrate(data), integrate(data * x)
    b0, b1, b2 = integrate(power), integrate(power * x), integrate(power * x**2)

    # best_phase_kernel instead sums conj(h_edge)*seed. Fold each linear
    # ratio's two endpoint weights onto the shared edge before dividing.
    z = h[:, 0].conj() * dw
    half, slope = 0.5 * integrate(z), integrate(z * x) / widths
    seed = np.zeros_like(knots[:, 0])
    seed[:, :-1] = half - slope
    seed[:, 1:] += half + slope
    seed /= knots[:, 0].conj()

    calibration = _calibration(header, basis, mid, nd)
    parts = widths, a0, a1, b0, b1, b2, *calibration, inverse, seed
    packed = np.concatenate(
        [
            np.ascontiguousarray(a, np.complex64 if np.iscomplexobj(a) else np.float32).ravel().view(np.float32)
            for a in parts
        ]
    )
    if not np.isfinite(packed).all():
        raise ValueError("non-finite SEOBNR relative-bin coefficients")
    return packed
