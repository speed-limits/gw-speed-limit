"""Fit symmetric SEOBNR harmonics on the Fourier edges of one sampling stage."""

from itertools import combinations_with_replacement
from math import factorial, sqrt

import numpy as np
from scipy.linalg import cho_factor, cho_solve

_DISTANCE = 1000.0
_DEGREES = {1: {2: 5}, 2: {2: 7, 3: 4}, 3: {3: 6, 4: 4}, 4: {4: 5}}
_SPIN_ORDER = (0, 0, 0, 0, 1, -1, 1, -1)


def _sample(points, n=16384):
    """Cover the chirp mass and spin correlation about the reference binaries."""
    a, b = points[:, :2].T
    mass = a + b
    mc = np.median(mass * (a * b / mass**2) ** 0.6)
    # Center the setup distribution on the measured combination of mass
    # and spin. Broaden the region for the shorter, heavier signals.
    centre = _coordinates(points)[1].real
    wide = np.clip((mc - 35) / 25, 0, 1)
    width = 0.125 + 0.05 * wide
    chi = 0.65 * np.median(centre[:, 2])
    slope = 0.62 - 0.25 * wide
    origin = np.median(centre[:, 0] - slope * centre[:, 1] ** 2 - 0.1 * centre[:, 2])
    rng = np.random.default_rng(13)
    rows = np.tile(points[0], (n, 1))
    start = 0
    for _ in range(8):
        if start == n:
            break
        size = 3 * n
        draw = rng.random((8, size))
        d = draw[0] * (0.49 + 0.185 * wide)
        eff = rng.normal(chi, width, size)
        diff = (2 * draw[1] - 1) * 0.68
        z, w = eff + (1 - d) * diff, eff - (1 + d) * diff
        x, y = rng.normal(size=(2, size)) * 0.38
        u, v = rng.normal(size=(2, size)) * 0.42
        valid = (x * x + y * y + z * z < 0.99) & (u * u + v * v + w * w < 0.99) & (abs(eff - chi) < 2.6 * width)
        spin = ((1 + d) ** 2 * (x + 1j * y) + (1 - d) ** 2 * (u + 1j * v)) / 4
        scale = origin + slope * d**2 + 0.1 * eff + rng.normal(size=size) * (0.037 + 0.016 * wide)
        half = 0.5 * np.exp(scale - 0.57 * d**2 + 0.3 * eff + 0.3 * d * diff + 0.36 * abs(spin) ** 2)
        take = np.flatnonzero(valid)[: n - start]
        rows[start : start + len(take), :8] = np.column_stack((half * (1 + d), half * (1 - d), x, y, z, u, v, w))[take]
        start += len(take)
    if start < n:
        raise ValueError("Cannot place the SEOBNR fit inside the physical spin domain")
    rows[:, 8] = _DISTANCE
    rows[:, 9] = np.pi * rng.random(n)
    return rows


def _coordinates(rows):
    a, b, x, y, z, u, v, w = rows[:, :8].T
    mass = a + b
    d = (a - b) / mass
    mc = mass * ((1 - d * d) / 4) ** 0.6
    eff = (a * z + b * w) / mass
    diff = (z - w) / 2
    one, two = x + 1j * y, u + 1j * v
    spin = ((1 + d) ** 2 * one + (1 - d) ** 2 * two) / 4
    sigma = ((1 + d) * one - (1 - d) * two) / 2
    cross = spin * sigma.conj()
    phase = np.column_stack(
        (mc ** (-5 / 3), d * d, eff, d * diff, diff**2, abs(spin) ** 2, abs(sigma) ** 2, cross.real, cross.imag, d)
    )
    scale = np.log(mass) + 0.57 * d * d - 0.3 * eff - 0.3 * d * diff - 0.36 * abs(spin) ** 2
    envelope = np.column_stack((scale, d, eff, diff, spin, spin.conj(), sigma, sigma.conj()))
    return phase, envelope


def _carrier(z, inclination, h, f):
    """Lift the phase of the dominant helicity at the most coherent edge."""
    terms = [
        t
        for degree in range(4)
        for t in combinations_with_replacement(range(10), degree)
        if sum(i >= 4 for i in t) <= 1 and not (9 in t and 1 in t)
    ]
    codes = [sum((i + 1) << (4 * j) for j, i in enumerate(t)) for t in terms]
    x = np.empty((len(z), len(terms)), order="F")
    x[:, 0] = 1
    index = {t: j for j, t in enumerate(terms)}
    for j, t in enumerate(terms[1:], 1):
        x[:, j] = x[:, index[t[:-1]]] * z[:, t[-1]]
    c = np.cos(inclination)[:, None]
    q = (1 + c) ** 2 * h[:, 1, 1] + (1 - c) ** 2 * h[:, 1, 0]
    unit = q / np.maximum(abs(q), 1e-25)
    mean = unit.mean(0)
    phase = np.unwrap(np.angle(unit * mean.conj()), axis=1)
    anchor = np.argmax(abs(mean))
    period = 2 * np.pi
    phase -= period * np.rint(phase[:, anchor : anchor + 1] / period)
    # Keep the residual in the envelope when the quadrupole decays into the tail.
    amplitude = abs(q).mean(0)
    stop = np.flatnonzero(amplitude > 0.019 * amplitude[0])[-1]
    phase[:, stop + 1 :] = phase[:, stop : stop + 1]
    weighted = x * (0.12 + c**4)
    gram = x.T @ weighted
    gram.flat[:: len(gram) + 1] *= 1.0003
    factor = cho_factor(gram)
    coeff = cho_solve(factor, weighted.T @ phase)
    for _ in range(2):
        estimate = x @ coeff
        err = phase - estimate
        err -= period * np.rint(err / period)
        coeff = cho_solve(factor, weighted.T @ (estimate + err.clip(-0.5, 0.5)))

    # Harmonic m has the orbital frequency of the quadrupole at 2 f / m.
    # Interpolate in the leading inspiral phase coordinate f^(-5/3).
    scale = np.arange(1, 5)[:, None] / 2
    target = np.minimum(f[None] / scale, f[stop])
    k = np.clip(np.searchsorted(f, target) - 1, 0, len(f) - 2)
    freq = f ** (-5 / 3)
    part = (target ** (-5 / 3) - freq[k]) / (freq[k + 1] - freq[k])
    table = scale * (coeff[:, k] + part * (coeff[:, k + 1] - coeff[:, k]))
    table[0] = 0  # Keep the phase common to all training rows in the envelope.
    angle = (x @ table.reshape(len(terms), -1)).reshape(len(z), 4, len(f))
    h *= np.exp(-1j * angle[:, :, None, :])
    return codes, table


def _wigner(ell, n, c, s):
    """Wigner d function with indices n and 2, evaluated at the rotated inclination."""
    value = 0.0
    for k in range(max(0, 2 - n), min(ell + 2, ell - n) + 1):
        den = factorial(ell + 2 - k) * factorial(k) * factorial(n - 2 + k) * factorial(ell - n - k)
        value += (-1) ** (n - 2 + k) / den * c ** (2 * ell + 2 - n - 2 * k) * s ** (n - 2 + 2 * k)
    return value * sqrt(factorial(ell + n) * factorial(ell - n) * factorial(ell + 2) * factorial(ell - 2))


def _angles(inclination, spin):
    c, s = np.cos(inclination / 2), np.sin(inclination / 2)
    # Rotate the inclination basis towards the transverse spin. This
    # coordinate choice reduces the order needed for precession terms.
    b = 0.7j * spin.conj()
    norm = np.sqrt(1 + abs(b) ** 2)
    p, q = (c + s * b) / norm, (s - c * b) / norm
    return abs(p), abs(q), np.exp(1j * np.angle(p)), np.exp(1j * np.angle(q))


def _terms(m):
    for ell, degree in _DEGREES[m].items():
        for size in range(degree + 1):
            for t in combinations_with_replacement(range(8), size):
                n = m + sum(_SPIN_ORDER[i] for i in t)
                cost = size + t.count(3) + t.count(6) + t.count(7) + max(abs(n - m) - 2, 0)
                if abs(n) <= ell and cost <= degree:
                    yield ell, n, t


def _envelope(full, m, z, angles, h):
    """Both helicities share the same intrinsic coefficients."""
    terms = list(_terms(m))
    c, s, g, r = angles
    angular = {}
    for ell, n in {(ell, n) for ell, n, _ in terms}:
        left = (-1) ** (ell + m - n) * _wigner(ell, -n, c, s) * g ** (n - 2) * r ** (n + 2)
        right = _wigner(ell, n, c, s) * g ** (n + 2) * r ** (n - 2)
        angular[ell, n] = np.stack((left, right)).astype(np.complex64)
    values = {(): 1}
    x = np.empty((len(terms), 2, len(z)), np.complex64)
    codes = []
    for j, (ell, n, t) in enumerate(terms):
        if t not in values:
            # A lower degree prefix may have azimuth outside [-ell,ell].
            values[t] = values[t[:-1]] * z[:, t[-1]] if t[:-1] in values else z[:, t].prod(1)
        x[j] = angular[ell, n] * values[t]
        indices = sum(i << (3 * k) for k, i in enumerate(t))
        codes.append(indices | len(t) << 21 | ell << 24 | (n + 4) << 27)
    y = np.ascontiguousarray(h.transpose(1, 0, 2).reshape(2 * len(z), -1))
    gram = full.edge_gram(np.ascontiguousarray(x.reshape(len(terms), -1).T), y).astype(np.complex128)
    k = len(terms)
    diagonal = np.diag_indices(k)
    gram[diagonal] += 3.0e-5 * np.maximum(gram[diagonal].real, 1.0)
    coeff = cho_solve(cho_factor(gram[:, :k]), gram[:, k:])
    return codes, np.stack((coeff.real, coeff.imag, -coeff.imag, coeff.real), axis=1)


def fit_symmetric(full, points, edges):
    """Pack the common carrier and four envelope fits for the CUDA edge evaluator."""
    rows = _sample(points)
    h = full.spectral_edges(rows, None, 8, edges=edges)
    valid = np.isfinite(h).all((1, 2, 3))
    if valid.sum() < 2 * len(list(_terms(2))):
        raise ValueError("Too few finite SEOBNR edge spectra for a symmetric fit")
    rows, h = rows[valid], h[valid].astype(np.complex64, copy=False)
    f = (full.first_bin + edges) * full.doubles[6]
    phase, envelope = _coordinates(rows)
    header = np.zeros(64, np.float32)
    header[:8] = envelope.mean(0).real
    header[4:8] = 0
    header[8:16] = np.sqrt(np.mean(abs(envelope - header[:8]) ** 2, axis=0))
    header[16:18] = _DISTANCE, 1
    header[18:28], header[28:38] = phase.mean(0), phase.std(0)
    z = np.asfortranarray((envelope - header[:8]) / header[8:16], dtype=np.complex64)
    angles = _angles(rows[:, 9], envelope[:, 4])
    pitch = (len(f) + 15) // 16 * 16
    packed = [header]

    # The CUDA table has a 64-float header, then the carrier and four
    # harmonic matrices. Each row code specifies the monomial. Envelope
    # codes also specify the Wigner indices and number of spin factors.
    def pack(group, codes, coeff):
        k = (len(codes) + 15) // 16 * 16
        header[38 + group] = k
        words = np.zeros(k, np.uint32)
        words[: len(codes)] = codes
        table = np.zeros((k, 4, pitch), np.float32)
        table[: len(codes), :, : len(f)] = coeff
        packed.extend((words.view(np.float32), table.ravel()))

    pack(0, *_carrier((phase - header[18:28]) / header[28:38], rows[:, 9], h, f))
    for m in range(1, 5):
        pack(m, *_envelope(full, m, z, angles, h[:, m - 1]))
    return np.concatenate(packed)
