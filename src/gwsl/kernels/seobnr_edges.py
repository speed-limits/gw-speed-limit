"""Project time-domain SEOBNR harmonics onto the likelihood edges at setup.
The sampling call uses separate changes in carrier phase and envelope.
"""

import time
from itertools import combinations, combinations_with_replacement, product

import numpy as np
from scipy.special import logsumexp

from ..prior import component_masses
from ..reweight import N_DRAWS, _weights
from .seobnr import EOB
from .seobnr_moments import adaptive_edges, pack_relative

N_REFIT = 64
HARMONICS = np.arange(1, 5)
NTERM = 416  # padded number of coefficients in the CUDA layout
# Use a smaller step for the physical-domain check of individual reference candidates.
REFERENCE_STEPS = np.array([0.005, 0.016, 0.015, 0.04, 0.05, 0.05, 0.05, 0.05])
STEPS = np.array([0.015, 0.016, 0.045, 0.18, 0.28, 0.28, 0.28, 0.28])
INCLINATION = (np.arange(5) + 0.5) * np.pi / 5
ANGLES = np.r_[INCLINATION, INCLINATION + np.pi]
DESIGN = np.column_stack([np.ones(10), *(f(k * ANGLES) for k in range(1, 5) for f in (np.cos, np.sin))])
ANGLE_PROJECT = np.linalg.pinv(DESIGN)


PAIRS = tuple(combinations(range(8), 2))
TERMS = tuple(combinations_with_replacement(range(8), 2))


def coordinates(anchor):
    """Return log chirp mass, signed mass asymmetry, effective spin, spin difference and in-plane spins."""
    a, b, p, q, r, u, v, w = anchor[:8]
    d = (a - b) / (a + b)
    mc = (a + b) * ((1 - d * d) / 4) ** 0.6
    return np.array([np.log(mc), d, (a * r + b * w) / (a + b), (r - w) / 2, p, q, u, v])


def _directions():
    # First the two displacements per axis, then the four mixed corners per pair.
    eye = np.eye(8)
    axes = [s * e for e in eye for s in (-1, 1)]
    corners = [s * eye[i] + t * eye[j] for i, j in PAIRS for s, t in product((-1, 1), repeat=2)]
    return np.stack([np.zeros(8), *axes, *corners])


DIRECTIONS = _directions()


def displaced_points(anchor, steps=STEPS):
    """Hold extrinsics fixed. Submit positive ordered masses to the existing solver."""
    z = coordinates(anchor)
    c, d, e, h, p, q, u, v = (z + DIRECTIONS * steps).T
    total = np.exp(c) / ((1 - d * d) / 4) ** 0.6
    points = np.tile(anchor, (len(c), 1))
    points[:, :8] = np.column_stack(
        (
            total * (1 + d) / 2,
            total * (1 - d) / 2,
            p,
            q,
            e + (1 - d) * h,
            u,
            v,
            e - (1 + d) * h,
        )
    )
    points[0] = anchor
    if (
        not np.isfinite(points).all()
        or (points[:, :2] <= 0).any()
        or (np.linalg.norm(points[:, 2:8].reshape(-1, 3), axis=1) > 1).any()
    ):
        raise ValueError("SEOBNR response stencil outside the physical mass or spin domain")
    swap = points[:, 0] < points[:, 1]
    points[swap, :8] = points[swap][:, [1, 0, 5, 6, 7, 2, 3, 4]]
    return z, points, swap


def coefficients(fields):
    """Rows multiply 1, u_i, u_i u_j for i <= j with u = (z - z0) / STEPS."""
    y0 = fields[0]
    minus, plus = fields[1:17:2], fields[2:17:2]
    diagonal = (plus - 2 * y0 + minus) / 2
    mm, mp, pm, pp = (fields[k::4] for k in range(17, 21))
    mixed = dict(zip(PAIRS, (pp - pm - mp + mm) / 4, strict=True))
    return np.vstack(
        [
            y0,
            (plus - minus) / 2,
            *(diagonal[i] if i == j else mixed[i, j] for i, j in TERMS),
        ]
    )


def angular(h):
    """Use H_±(i+π)=(-1)^m H_∓(i), then the finite spin-weighted harmonics."""
    parity = np.array([-1, 1, -1, 1])[None, None, :, None, None]
    y = np.concatenate([h, parity * h[:, :, :, ::-1]], axis=1)
    return np.einsum("ab,nbmhe->namhe", ANGLE_PROJECT, y, optimize=True)


def orbital_carrier(h, att, f):
    """Lift the quadrupole phase at the attachment then follow the chirp across frequency."""
    q = h[:, :, 1].astype(complex)
    z = np.einsum("rihe,ihe->re", q, q[0].conj(), optimize=True)
    phase = np.unwrap(np.angle(z), axis=-1)
    a = np.argmin(abs(f - 120))
    phase += 2 * np.pi * np.rint((2 * (att - att[0]) - phase[:, a]) / (2 * np.pi))[:, None]
    # At a given orbital frequency the m-th harmonic rotates m times.
    # Cap only the choice of carrier, keeping the measured complex residual.
    out = np.empty((len(phase), 4, len(f)))
    for j, m in enumerate(HARMONICS):
        target = np.minimum(2 * f / m, min(300, f[-1]))
        k = np.clip(np.searchsorted(f, target) - 1, 0, len(f) - 2)
        fraction = (target - f[k]) / (f[k + 1] - f[k])
        out[:, j, :] = m / 2 * (phase[:, k] + fraction * (phase[:, k + 1] - phase[:, k]))
    return out


def real_parts(h):
    return np.stack([h.real, h.imag], axis=-2).reshape(*h.shape[:-3], 16, h.shape[-1])


def transverse(points, state):
    """Mass-weighted spin difference and sum in the coprecessing attachment frame."""
    # Rotate inertial spin vectors by q^{-1}, retaining their complex x+iy projection.
    q = state[:, 7:11]
    w, u = q[:, :1], -q[:, 1:]

    def project(spin):
        v = spin + 2 * np.cross(u, np.cross(u, spin) + w * spin)
        return v[:, 0] + 1j * v[:, 1]

    a, b = (points[:, :2] / points[:, :2].sum(axis=1, keepdims=True)).T
    x, y = project(state[:, 1:4]), project(state[:, 4:7])
    return b * y - a * x, a**2 * x + b**2 * y


def sidebands(z, beta):
    """A sideband at 2j beta carries azimuth 1-2j under a common rotation."""
    phasor = np.divide(z.conj(), z, where=abs(z) > 1.0e-12, out=np.zeros_like(z))
    unit = np.exp(2j * beta[:, None]) * phasor
    harmonics = np.stack([z * x**j for j in range(1, 4) for x in (unit, unit.conj())], axis=-1)
    return np.stack([harmonics.real, harmonics.imag], axis=-1).reshape(len(beta), len(z), 12)


def fit_rotated(full, anchor, edges, steps=STEPS, ns=9):
    """Fit the envelope, carrier phase and spin sidebands at the requested Fourier frequencies."""
    # Keep the phase in the instantaneous frame of the two bodies fixed as
    # intrinsic parameters change. At a given frequency there are two phase
    # shifts, the orbital Fourier phase and the angle of the spins at merger.
    z, points, swap = displaced_points(anchor, steps)
    if swap.any():
        raise ValueError("reference too close to a label exchange")
    state = full.attachment(points)
    phi = state[:, 0]
    sigma, spin = transverse(points, state)
    advance = phi - phi[0]
    beta = np.arange(ns) * (2 * np.pi / ns)
    b = beta[:, None] - advance[None, :]
    x = np.repeat(points, 5, axis=0)
    x[:, 9] = np.tile(INCLINATION, len(points))
    args = (np.tile(x, (ns, 1)), np.repeat(b.ravel(), 5))
    modes = full.spectral_edges(*args, 8, edges=edges)
    if not np.isfinite(modes).all():
        raise ValueError("nonfinite SEOBNR edge on the phase stencil")
    n = modes.shape[-1]
    modes = modes.reshape(ns, len(points), 5, 4, 2, n)
    modes *= np.exp(-1j * HARMONICS[None, None, :] * b[:, :, None])[:, :, None, :, None, None]
    pitch = (n + 15) // 16 * 16
    if pitch == n:
        raise ValueError("phase slot unavailable")
    f = (full.first_bin + edges) * full.doubles[6]
    mean = modes.mean(axis=0)
    phase = orbital_carrier(mean, phi, f)
    rot = np.exp(-1j * phase[:, :, None, :])
    centre = angular(mean) * rot[:, None]
    A = np.zeros((NTERM, 20, pitch), np.float32)
    A[:405, :16, :n] = coefficients(real_parts(centre).reshape(129, -1)).reshape(405, 16, n)
    A[:405:9, 16:, :n] = coefficients(phase.reshape(129, -1)).reshape(45, 4, n)
    A[:405:9, -1, -1] = coefficients(advance[:, None])[:, 0]
    for slot, vector in enumerate((sigma.real, sigma.imag, spin.real, spin.imag)):
        A[:405:9, -2 - slot, -1] = coefficients(vector[:, None])[:, 0]
    # Jointly project the phase and spin azimuth. A Cartesian derivative on
    # the coordinate axes aliases exp(3i xi) into exp(-i xi).
    sig = sidebands(sigma, beta)
    other = sidebands(spin, beta)
    cross = (sig[:, :, :4, None] * DIRECTIONS[None, :, None, :4]).transpose(0, 1, 3, 2).reshape(ns, 129, 16)
    design = np.concatenate([sig, other, cross], axis=2)
    residual = modes - mean[None]
    basis = np.linalg.pinv(design.reshape(-1, 40), rcond=0.002).reshape(40, ns, 129)
    # Demodulate each stencil member before contracting over it.
    residual *= rot[None, :, None]
    projected = (basis.reshape(40, -1).astype(np.complex64) @ residual.reshape(ns * 129, -1)).reshape(40, 5, 4, 2, n)
    B = np.zeros((NTERM, 16, pitch), np.float32)
    B[:360, :, :n] = real_parts(angular(projected)).reshape(360, 16, n)
    mirror = np.stack([2 * np.cos(4 * beta), 2 * np.sin(4 * beta)]) / ns
    leakage = (mirror @ modes[:, 0].reshape(ns, -1)).reshape(2, 5, 4, 2, n)
    B[360:378, :, :n] = real_parts(angular(leakage)).reshape(18, 16, n)
    header = np.zeros(32, np.float32)
    header[:8] = z
    header[8:16] = steps
    header[16] = anchor[8]
    return np.concatenate([header, A.ravel(), B.ravel()])


def reference_rank(points):
    # Require a centred stencil with unchanged body labels.
    z = np.stack([coordinates(p) for p in points])
    scales = np.array([0.035, 0.08, 0.095, 0.22, 0.4, 0.4, 0.4, 0.4])
    score = (((z - np.median(z, axis=0)) / scales) ** 2).sum(1)
    for i in np.argsort(score):
        if z[i, 1] <= STEPS[1] or abs(np.sin(points[i, 9])) < 1.0e-5:
            continue
        try:
            displaced_points(points[i], REFERENCE_STEPS)
            return int(i)
        except ValueError:
            continue
    # A near-equal-mass reference can still supply the data moments. The
    # differentiation origin used below can be displaced independently.
    for i in np.argsort(score):
        if z[i, 1] > 0 and abs(np.sin(points[i, 9])) >= 1.0e-5:
            return int(i)
    raise ValueError("no supported reference in the top 64")


def edge_model(full, points, count=60):
    """Build a fixed proposal from the full spectra and a local fit of the separate phases and amplitudes.

    A count of None selects the uniform 4 Hz grid for validation.
    """
    if count is not None and (
        not isinstance(count, (int, np.integer)) or not 4 <= count <= 428 or (count + 1) % 16 == 0
    ):
        raise ValueError("adaptive grid requires 4 to 428 bins and one spare coefficient slot")
    # The first row is the selected reference. It supplies the phase and the data/mode moments.
    scores, raw = full.reference(points[:1])
    if not np.isfinite(scores[0]):
        raise ValueError("invalid SEOBNR fiducial")
    fd = raw.reshape(full.n_detectors, 5, full.n_bins)
    edges = adaptive_edges(full, points, count) if count else np.arange(0, full.n_bins, 32)
    summary = pack_relative(fd, full.floats, full.doubles, edges)
    if full.doubles[7]:
        from .seobnr_fit import fit_symmetric

        table = fit_symmetric(full, points, edges)
    else:
        origin = points[0].copy()
        # Average over the arbitrary in-plane azimuth for the differentiation
        # point only. Every proposal retains both individual spin vectors.
        origin[[2, 3, 5, 6]] = 0.0
        origin[4] = origin[7] = np.median([coordinates(p)[2] for p in points])
        origin[:2] = points[:, :2].mean(axis=0)
        d = coordinates(origin)[1]
        if d <= STEPS[1]:
            total = origin[0] + origin[1]
            origin[:2] = 0.5 * total * np.array([1.02, 0.98])
        table = fit_rotated(full, origin, edges)
    model = EOB(
        full.lib,
        full.doubles,
        full.floats,
        full.n_bins,
        full.first_bin,
        full.rows,
        summary,
        len(edges) - 1,
        edge_table=table,
        n_detectors=full.n_detectors,
    )
    return model, edges, scores


def refit(full, result, physical, time_bounds, count):
    """Select 64 full-likelihood contributions and freeze the reference and moments for one stage."""
    if physical is None:
        project = lambda index: _aligned_rows(result.samples, index)
    else:
        project = lambda index: physical[index]
    points, record = reweight_rows(full, result, project, align_bounds=time_bounds)
    start = time.perf_counter()
    anchor = reference_rank(points)
    points[[0, anchor]] = points[[anchor, 0]]
    indices = record["indices"]
    indices[0], indices[anchor] = indices[anchor], indices[0]
    proposal, edges, scores = edge_model(full, points, count=count)
    if not np.isfinite(scores[0]):
        raise ValueError("invalid SEOBNR reference")
    record.update(
        fiducial=points[0].tolist(), fiducial_log_likelihood=float(scores[0]), reference_points=points.tolist()
    )
    return proposal, {"refit": record, "edges": edges.tolist(), "grid_seconds": time.perf_counter() - start}


def _aligned_rows(samples, index):
    """Map aligned spins to the 14 physical columns of the SEOBNR likelihood."""
    m1, m2 = component_masses(samples["M_c"][index], samples["q"][index])
    z = np.zeros_like(m1)
    return np.column_stack(
        (
            m1,
            m2,
            z,
            z,
            samples["chi_1"][index],
            z,
            z,
            samples["chi_2"][index],
            *(samples[k][index] for k in ("d_L", "iota", "ra", "dec", "psi", "t_c")),
        )
    )


def posterior_counts(weights, n_draws=N_DRAWS, seed=0):
    """Draw posterior row indices and retain the multiplicity of every sampled index."""
    p = np.asarray(weights, float)
    total = p.sum()
    if p.ndim != 1 or not np.isfinite(total) or total <= 0 or (p < 0).any():
        raise ValueError("expected finite nonnegative posterior weights with positive mass")
    draws = np.random.default_rng(seed).choice(len(p), n_draws, p=p / total)
    return np.unique(draws, return_counts=True)


def reweighting_ess(weights, binned, exact, n_draws=N_DRAWS, seed=0):
    """Replay the catalogue ESS diagnostic when all full likelihoods have already been computed.

    The draws are diagnostic only. Each occurrence contributes one squared likelihood ratio.
    If no draw has a finite full score, the normalized draw weights are undefined.
    """
    if n_draws < 2 or np.shape(weights) != np.shape(binned) or np.shape(weights) != np.shape(exact):
        raise ValueError("expected matching posterior arrays and at least two draws")
    index, count = posterior_counts(weights, n_draws, seed)
    delta = np.asarray(exact, float)[index] - np.asarray(binned, float)[index]
    ok = np.isfinite(delta)
    fraction = _weights(count, delta)[-1] if ok.any() else None
    return {"n_draws": n_draws, "seed": seed, "n_distinct": len(index),
            "n_not_finite": int((~ok).sum()), "n_not_finite_draws": int(count[~ok].sum()),
            "ess_fraction": fraction,
            "ess": None if fraction is None else n_draws * fraction}


def _align_time(full, rows, weights, bounds):
    """Fit one geocentric time translation from PhenomD to the SEOBNR attachment.

    Use the median full score over the 64 highest-weight PhenomD points to avoid selecting
    an offset preferred by only one binary. The common shift has unit Jacobian. Both later
    stages draw from the original prior and never apply this initialization offset.
    """
    started = time.perf_counter()
    probe = rows[np.argsort(weights)[-N_REFIT:]]
    lo, hi = bounds
    center = 0.0
    evaluations = 0
    for grid in (np.arange(-40, 41) * 0.00025, np.arange(-5, 6) * 0.000025):
        offsets = center + grid
        scan = np.repeat(probe[None, :, :], len(grid), axis=0)
        scan[:, :, -1] += offsets[:, None]
        values = full.log_likelihood(scan.reshape(-1, 14)).reshape(scan.shape[:2])
        valid = (scan[:, :, -1] >= lo) & (scan[:, :, -1] <= hi) & np.isfinite(values)
        scores = np.median(np.where(valid, values, -np.inf), axis=1)
        if not np.isfinite(scores).any():
            raise ValueError("no common time offset for the PhenomD candidates")
        center = float(offsets[scores.argmax()])
        evaluations += values.size
    return {
        "offset_seconds": center,
        "median_log_likelihood": float(scores.max()),
        "n_scored": int(evaluations),
        "seconds": time.perf_counter() - started,
    }


def central_row(rows, log_weights):
    """The index of the row nearest to the weighted mean of what an orbit depends on (the total mass, the mass ratio
    and the spins), among the 4096 rows of most weight: where the bins in time are made. (Not the best row, which is
    at an edge of the posterior: the orbits of more rows then do not settle from its edges and are made whole.)"""
    w = np.exp(log_weights - logsumexp(log_weights))
    keep = np.argsort(w)[-4096:]
    rows, w = rows[keep], w[keep]
    x = np.column_stack([rows[:, 0] + rows[:, 1], rows[:, 1] / rows[:, 0], rows[:, 2:8]])
    mean = w @ x / w.sum()
    spread = np.sqrt(w @ (x - mean) ** 2 / w.sum()) + 1e-12
    return int(keep[np.argmin((((x - mean) / spread) ** 2).sum(axis=1))])


def tightest_mass_power(rows, log_weights):
    """The power p, from 0 to 0.6, for which the rows of a posterior agree best on (total mass) nu^p: the total
    mass for a short heavy signal, the chirp mass (0.6) for a long one. The carriers of the bins in time are
    stretched by this combination (seobnr_time_bins.member_stretch), so that rows of the posterior share a carrier."""
    w = np.exp(log_weights - logsumexp(log_weights))
    total = rows[:, 0] + rows[:, 1]
    x, y = np.log(rows[:, 0] * rows[:, 1] / total**2), np.log(total)
    x, y = x - w @ x, y - w @ y
    spread = w @ x**2
    return float(np.clip(-(w @ (x * y)) / spread, 0.0, 0.6)) if spread > 0.0 else 0.6


def reweight_rows(full, result, project, *, final=False, align_bounds=None, draw_seed=None):
    """Compute the full marginal at all contributing points, on the same attachment-time chart.

    The PhenomD correction ranks candidates on its aligned subspace only. The SEOBNR stages
    use the full precessing prior. Only the last run supplies posterior weights and evidence.
    """
    started = time.perf_counter()
    w = np.asarray(result.weights, float)
    if not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError("expected normalized finite nonnegative posterior weights")
    # Nested quadrature weights can underflow hundreds of nats below the peak.
    # Retain their log form through the full correction, including the refits.
    if getattr(result, "log_weights", None) is not None:
        log_base = np.asarray(result.log_weights, float)
        if log_base.shape != w.shape or not np.isclose(logsumexp(log_base), 0, atol=1e-7):
            raise ValueError("invalid log quadrature weights")
        index = np.flatnonzero(np.isfinite(log_base))
        log_base = log_base[index]
    else:
        index = np.flatnonzero(w > 0)
        log_base = np.log(w[index])
    old = np.asarray(result.log_likelihood, float)[index]
    if not len(index) or not np.all(np.isfinite(old)):
        raise ValueError("no posterior support or nonfinite sampling score at positive weight")
    rows = project(index)
    timing = None
    if align_bounds is not None:
        if final or "theta_jn" in result.samples:
            raise ValueError("time registration is only defined for the PhenomD initialization")
        timing = _align_time(full, rows, w[index], align_bounds)
        rows[:, -1] += timing["offset_seconds"]
    if final and draw_seed is not None:
        exact, draws = full.score_and_draw(rows, draw_seed)
        result.posterior_phase = np.full_like(w, np.nan)
        result.posterior_phase[index] = draws
    else:
        exact = np.asarray(full.log_likelihood(rows), float)
    if timing is not None:
        lo, hi = align_bounds
        exact = np.where((rows[:, -1] >= lo) & (rows[:, -1] <= hi), exact, -np.inf)
    if np.isnan(exact).any() or np.isposinf(exact).any():
        raise ValueError("invalid full SEOBNR scores")
    delta = exact - old
    logw = log_base + delta
    shift = float(logsumexp(logw))
    if not np.isfinite(shift):
        raise ValueError("no posterior overlap with full SEOBNR")
    corrected = np.exp(logw - shift)
    # Ratio of moments on the entire log quadrature, including remote tails.
    # Keep its log separate from the catalogue diagnostic on posterior draws.
    log_efficiency = float(2 * shift - logsumexp(log_base + 2 * delta))
    ok = np.flatnonzero(np.isfinite(exact))
    info = {
        "n_scored": len(index),
        "n_invalid": len(index) - len(ok),
        "ess_before": float(1 / np.sum(w**2)),
        "ess_after": float(1 / np.sum(corrected**2)),
        "efficiency": float(np.exp(log_efficiency)),
        "log_efficiency": log_efficiency,
        "log_mean_correction": shift,
        "max_weight": float(corrected.max()),
        "max_abs_delta": float(np.abs(delta[ok]).max()),
        "full_max": float(exact[ok].max()),
    }
    if timing is not None:
        info["time_registration"] = timing
    if final:
        order = np.argsort(np.abs(delta))
        quantiles = np.searchsorted(np.cumsum(corrected[order]), [0.5, 0.95, 0.99])
        info["abs_delta_p50_p95_p99"] = np.abs(delta[order[quantiles]]).tolist()
        result.log_weights = np.full_like(w, -np.inf)
        result.log_weights[index] = logw - shift
        result.weights = np.zeros_like(w)
        result.weights[index] = corrected
        result.log_likelihood = np.full_like(w, -np.inf)
        result.log_likelihood[index] = exact
        info["log_evidence_binned"] = float(result.log_evidence)
        result.log_evidence = float(result.log_evidence) + shift
        info["log_evidence_full"] = result.log_evidence
        candidates = None
    else:
        if len(ok) < N_REFIT:
            raise ValueError(f"need {N_REFIT} finite SEOBNR points for a refit, found {len(ok)}")
        top = ok[np.argsort(logw[ok])[-N_REFIT:]]
        # Order the selected contributions by full score before choosing the central reference.
        top = top[np.argsort(-exact[top])]
        candidates = rows[top]
        info["indices"] = index[top].tolist()
    info["seconds"] = time.perf_counter() - started
    return candidates, info
