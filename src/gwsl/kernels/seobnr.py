"""Synchronous NumPy interface to the SEOBNRv5PHM CUDA kernels."""

import ctypes as ct
import hashlib
import time
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from ..sampler import Result as SamplerResult
from .library import library
from .precessing import PRECESSING_PARAMETERS
from .sampling import CHART_SIZE, MAX_DIMENSIONS

LOG_VOLUME = 3 + 2 * MAX_DIMENSIONS  # Offset in density/chart.h.


class _Input(ct.Structure):
    _fields_ = [
        ("doubles", ct.c_void_p),
        ("floats", ct.c_void_p),
        ("nd", ct.c_int),
        ("nf", ct.c_int),
        ("n_bins", ct.c_int),
        ("first_bin", ct.c_int),
        ("rows", ct.c_int),
        ("relative", ct.c_void_p),
        ("length", ct.c_int),
        ("count", ct.c_int),
        ("edge_table", ct.c_void_p),
        ("edge_size", ct.c_int),
    ]


def _points(x, dtype):
    x = np.ascontiguousarray(x, dtype=dtype)
    if x.ndim != 2 or x.shape[1] != 14 or not len(x):
        raise ValueError("expected a nonempty (n, 14) array")
    return x


def _chart(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.shape != (CHART_SIZE,) or x[1] != 1 or x[2] != MAX_DIMENSIONS:
        raise ValueError("expected 62 floats for the precessing chart")
    return x


class EOB:
    """CUDA SEOBNRv5PHM likelihood, projections and latent sampler of a two-detector event."""

    def __init__(
        self,
        lib,
        doubles,
        floats,
        n_bins,
        first_bin,
        rows=4096,
        relative=(),
        count=0,
        edge_table=(),
    ):
        self.lib = lib
        self.n_bins = int(n_bins)
        self.first_bin = int(first_bin)
        self.rows = int(rows)
        if self.rows < 1:
            raise ValueError("expected a positive number of CUDA workspace rows")
        self.doubles = np.ascontiguousarray(doubles, dtype=np.float64)
        self.floats = np.ascontiguousarray(floats, dtype=np.float32)
        self.relative = np.ascontiguousarray(relative, dtype=np.float32)
        self.edge_table = np.ascontiguousarray(edge_table, dtype=np.float32)
        if self.edge_table.size or self.relative.size or count:
            if not isinstance(count, (int, np.integer)) or not 4 <= count <= 428:
                raise ValueError("expected 4 to 428 frequency bins")
            n_edges = count + 1
            if self.relative.size != 349 * count + 5330 + 24 * n_edges:
                raise ValueError("invalid relative summary length")
            pitch = (n_edges + 15) // 16 * 16
            if (
                self.edge_table.shape != (32 + 416 * 36 * pitch,)
                or not np.isfinite(self.edge_table).all()
                or (self.edge_table[8:17] <= 0).any()
                or n_edges == pitch
            ):
                raise ValueError("invalid spectral projection")
        self.args = _Input(
            self.doubles.ctypes.data,
            self.floats.ctypes.data,
            self.doubles.size,
            self.floats.size,
            self.n_bins,
            self.first_bin,
            self.rows,
            self.relative.ctypes.data,
            self.relative.size,
            int(count),
            self.edge_table.ctypes.data,
            self.edge_table.size,
        )

    @classmethod
    def from_event(cls, event, prior):
        """Prepare the full SEOBNR likelihood for an event and its precessing prior."""
        from .seobnr_tables import prepare

        return cls.from_tables(prepare(event, prior))

    @classmethod
    def from_tables(cls, event, rows=4096):
        """Open the full likelihood with the data and calibration tables of one event."""
        path = library("cuda_eob")
        if not path.is_file():
            raise RuntimeError(f"SEOBNRv5PHM requires the CUDA library {path}. Build it with scripts/build_kernels.sh")
        lib = ct.CDLL(str(path))
        model = cls(lib, event["doubles"], event["floats"], event["n_bins"], event["first_bin"], rows)
        model.tables = event
        return model

    def _call(self, method, *args):
        call = getattr(self.lib, "gwsl_cuda_eob_" + method)
        call.restype = ct.c_char_p
        error = call(
            ct.byref(self.args),
            *(ct.c_void_p(a.ctypes.data) if isinstance(a, np.ndarray) else a for a in args),
        )
        if error is not None:
            raise RuntimeError(error.decode())

    def __call__(self, points):
        """Evaluate a batch of physical parameter rows at the attachment time."""
        return self.log_likelihood(points)

    def log_likelihood(self, points):
        p = _points(points, np.float64)
        if self.edge_table.size and np.any(p[:, 0] < p[:, 1]):
            raise ValueError("edge likelihood requires ordered masses and corresponding spin labels")
        ll = np.empty(len(p), np.float64)
        self._call("likelihood", len(p), p, ll, None)
        return ll

    def reference(self, points):
        """Return full likelihoods and the flattened spectra of the first point."""
        if self.relative.size:
            raise ValueError("reference capture requires the full SEOBNR model")
        p = _points(points, np.float64)
        ll = np.empty(len(p), np.float64)
        raw = np.empty(2 * 5 * self.n_bins, np.complex64)
        self._call("likelihood", len(p), p, ll, raw)
        return ll, raw

    def attachment(self, points):
        """Return the state of each binary at merger attachment in the coprecessing frame."""
        if self.relative.size:
            raise ValueError("state capture requires the full SEOBNR model")
        p = _points(points, np.float64)
        # Columns are the orbital phase, two spin vectors and a unit quaternion.
        fields = np.empty((len(p), 11), np.float64)
        for start in range(0, len(p), self.rows):
            chunk = slice(start, start + self.rows)
            self._call("attachment", len(p[chunk]), p[chunk], fields[chunk])
        if not np.isfinite(fields).all():
            raise ValueError("invalid SEOBNR trajectory at a stencil point")
        return fields

    def physical(self, chart, u):
        """Return phase-zero rows, log prior plus log volume, and 14 source/extrinsic parameters."""
        u = _points(u, np.float32)
        lp = np.empty(len(u), np.float64)
        p = np.empty(u.shape, np.float64)
        samples = np.empty_like(p)
        self._call("project", len(u), _chart(chart), u, p, lp, samples)
        return p, lp, samples

    def density(self, chart, u):
        u = _points(u, np.float32)
        l = np.empty(len(u), np.float32)
        self._call("density", len(u), _chart(chart), u, l)
        return l

    def score_and_draw(self, points, seed):
        """Full marginal and one conditional phase draw per rescore row."""
        if self.relative.size:
            raise ValueError("phase sampling requires the full SEOBNR model")
        p = _points(points, np.float64)
        scores = np.empty(len(p), np.float64)
        draws = np.empty_like(scores)
        self._call("score_and_draw", len(p), p, ct.c_uint64(int(seed)), scores, draws)
        return scores, draws

    def posterior_at_phase(self, points, draws):
        """Recover the peak time using conditional phases drawn at the full rescore."""
        if self.relative.size:
            raise ValueError("phase recovery requires the full SEOBNR model")
        p = _points(points, np.float64)
        d = np.ascontiguousarray(draws, dtype=np.float64)
        if d.shape != (len(p),) or not np.isfinite(d).all():
            raise ValueError("expected one finite phase per physical row")
        phase = np.empty(len(p), np.float32)
        shift = np.empty_like(phase)
        self._call("peak_at_phase", len(p), p, d, phase, shift)
        return phase, shift

    def posterior(self, chart, u, seed):
        if self.relative.size:
            raise ValueError("phase recovery requires the full SEOBNR model")
        u = _points(u, np.float32)
        phase = np.empty(len(u), np.float32)
        shift = np.empty_like(phase)
        self._call("posterior", len(u), _chart(chart), u, ct.c_uint64(int(seed)), phase, shift)
        return phase, shift

    def sample(
        self,
        chart,
        mirrors,
        u0,
        l0,
        log_x0,
        seed,
        n_delete,
        n_candidates=8,
        head="",
        block="I" + "G" * 11,
        n_blocks=2,
        width=2.0,
        dlogz=0.1,
        max_iter=1000,
    ):
        """Return dead points and sorted live points as (cube, log density, iteration count)."""
        u0 = _points(u0, np.float32)
        l0 = np.ascontiguousarray(l0, dtype=np.float32)
        if l0.shape != (len(u0),) or not np.isfinite(l0).all():
            raise ValueError("expected one finite log density per live point")
        planes = np.ascontiguousarray(mirrors, dtype=np.float32).reshape(-1, 4).astype(np.float64)
        if not (
            0 < n_delete <= min(len(u0) - 2, 4096)
            and len(u0) <= 12288
            and 1 <= max_iter <= 100000
            and 1 <= n_candidates <= 16
            and 1 <= n_blocks <= 64
        ):
            raise ValueError("invalid n_delete or max_iter")
        size = len(u0) + int(n_delete) * int(max_iter)
        u = np.empty((size, 14), np.float32)
        l = np.empty(size, np.float32)
        it = ct.c_int()
        ms = ct.c_float()
        self._call(
            "stage",
            len(u0),
            _chart(chart),
            u0,
            l0,
            ct.c_float(log_x0),
            ct.c_uint64(int(seed)),
            int(n_delete),
            int(n_candidates),
            head.encode("ascii"),
            block.encode("ascii"),
            int(n_blocks),
            ct.c_float(width),
            ct.c_float(dlogz),
            int(max_iter),
            len(planes),
            planes,
            ct.byref(it),
            u,
            l,
            ct.byref(ms),
        )
        self.stage_seconds = ms.value / 1000.0
        end = len(u0) + it.value * int(n_delete)
        return u[:end].copy(), l[:end].copy(), it.value

    def spectral_edges(self, points, phases, stride=8, *, edges=None):
        """Conditioned source helicities at fixed phases, with attachment at time zero.

        Returns complex64 [row, harmonic 1..4, helicity, edge]. The two slots
        multiply Fplus + i Fcross and Fplus - i Fcross, respectively. They
        retain the supplied distance, inclination and scaled strain units.
        The detector delay and geocentric arrival time have been removed.
        Invalid SEOBNR solutions produce rows of NaNs.
        """
        p = _points(points, np.float64)
        if (
            not isinstance(stride, (int, np.integer))
            or isinstance(stride, bool)
            or stride < 1
            or (self.n_bins - 1) % stride
        ):
            raise ValueError("stride must span the frequency band exactly")
        if self.relative.size:
            raise ValueError("spectral edge capture requires the full SEOBNR model")
        base = np.ascontiguousarray(np.broadcast_to(phases, (len(p),)), dtype=np.float64)
        if not np.isfinite(base).all():
            raise ValueError("expected finite base phases")
        idx = np.ascontiguousarray([] if edges is None else edges, dtype=np.int32)
        if edges is not None and (
            idx.ndim != 1
            or idx.size < 2
            or idx[0] != 0
            or idx[-1] != self.n_bins - 1
            or np.any(np.diff(idx) <= 0)
            or np.any(idx % stride)
            or not np.array_equal(idx, edges)
        ):
            raise ValueError("invalid capture grid")
        count = len(idx) if len(idx) else 1 + (self.n_bins - 1) // stride
        out = np.empty((len(p), 4, 2, count), np.complex64)
        self._call("spectral_edges", len(p), p, base, int(stride), out, idx, len(idx))
        return out

    def sample_posterior(self, seed=1, log=print, *, direct=False):
        """Use the same full likelihood for each refit, the posterior correction and the direct control."""
        from .cuda_aligned import run_aligned
        from .seobnr_edges import refit, reweight_rows, reweighting_ess

        start = time.perf_counter()
        tables = self.tables
        chart = tables["chart_eob"]
        info = {"seed": seed, "direct": direct, "rows": self.rows, "adaptive": None if direct else 60, "stages": []}
        physical = None
        if not direct:
            t = time.perf_counter()
            result, info["aligned"] = run_aligned(tables, seed)
            info["aligned"]["seconds"] = time.perf_counter() - t
            if log is not None:
                log(f"IMRPhenomD search and three stages in {info['aligned']['seconds']:.2f} s")

        # Each call starts with a fresh prior draw. Only the frozen likelihood depends on the previous stage.
        for offset in ((4000,) if direct else (3000, 4000)):
            model, stage = self, {}
            if not direct:
                window = tables["bounds"].t_c if physical is None else None
                model, stage = refit(self, result, physical, window, info["adaptive"])
            result, physical, stats = cuda_stage(model, chart, tables["mirrors"], PRECESSING_PARAMETERS,
                                                 seed + offset, log=log)
            info["stages"].append({**stage, **stats})

        if not direct:
            result.pre_correction = {"weights": result.weights, "log_weights": result.log_weights,
                                     "log_likelihood": result.log_likelihood, "t_attach": result.samples["t_c"]}
            _, info["correction"] = reweight_rows(self, result, lambda i: physical[i], final=True, draw_seed=seed)
        t = time.perf_counter()
        selected = result.weights >= 1e-12
        if direct:
            phase, shift = self.posterior(chart, result.cube[selected], seed)
        else:
            phase, shift = self.posterior_at_phase(physical[selected], result.posterior_phase[selected])
        w = result.weights[selected]
        phases = np.zeros_like(result.weights)
        shifts = np.full_like(result.weights, w @ shift / w.sum())
        phases[selected], shifts[selected] = phase, shift
        samples = result.samples
        samples["t_attach"] = samples["t_c"]
        samples["t_c"], samples["phase"] = samples["t_attach"] + shifts, phases
        info["peak_seconds"] = time.perf_counter() - t

        settings = result.settings
        counts = live_counts(settings["n_live"], settings["n_delete"], result.n_iterations)
        result.log_evidence_error = volume_error(result.log_weights, counts, settings["seed"] + 1, stats["log_x0_error"])
        result.settings = {**settings, "seed": seed, "waveform": "SEOBNRv5PHM", "full_reweight": not direct, "dlogz": 0.1}
        result.time_sampling = sum(s["time_sampling"] for s in info["stages"])
        if not direct:
            result.time_sampling += sum(s["time_sampling"] for s in info["aligned"]["stages"])
            pre = result.pre_correction
            info["reweighting"] = reweighting_ess(pre["weights"], pre["log_likelihood"], result.log_likelihood)
        info["time_total"] = time.perf_counter() - start
        return result, info


def live_counts(n_live, n_delete, iterations):
    """The live count at each deletion and at each point of the final live set."""
    return np.r_[np.tile(n_live - np.arange(n_delete), iterations), n_live - np.arange(n_live)]


def quadrature(log_density, n_live, n_delete, iterations, log_x0):
    """Return normalized log weights and log evidence, including the initial rejection volume."""
    shrink = -1.0 / live_counts(n_live, n_delete, iterations)
    log_w = np.asarray(log_density, float) + np.cumsum(shrink) - shrink + np.log(-np.expm1(shrink)) + log_x0
    log_z = float(logsumexp(log_w))
    return log_w - log_z, log_z


@dataclass
class Result(SamplerResult):
    """Keep the log quadrature and the coordinates needed for the full likelihood correction."""

    log_weights: np.ndarray = None
    cube: np.ndarray = None
    pre_correction: dict = None
    posterior_phase: np.ndarray = None


def volume_error(log_weights, counts, seed, initial_error, draws=200):
    """Spread of log evidence under the same random shrinkage as de.simulated_log_evidence.

    Perturb the volumes of the final quadrature in deletion order. The likelihood can have
    a full correction at each row. The common normalization cancels in the standard deviation.
    """
    rng = np.random.default_rng(seed)
    mean = -1.0 / counts
    sims = np.empty(draws)
    for first in range(0, draws, 8):
        n = min(8, draws - first)
        t = np.log(rng.random((n, len(counts)))) / counts
        diff = t - mean
        log_ratio = np.cumsum(diff, axis=1) - diff + np.log(np.expm1(t) / np.expm1(mean))
        sims[first:first+n] = logsumexp(log_weights + log_ratio, axis=1)
    return float(np.hypot(sims.std(), initial_error))


def cuda_stage(model, chart, mirrors, keys, seed, n_live=4096, n_delete=1024, log=print):
    """Run the compiled latent sampler on a precessing chart. Each stage starts from the prior."""
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    us, ls, accepted = [], [], 0
    for batch in range(1, 251):
        u = rng.random((4 * n_live, len(keys)), dtype=np.float32)
        density = model.density(chart, u)
        valid = np.isfinite(density)
        us.append(u[valid])
        ls.append(density[valid])
        accepted += int(valid.sum())
        if accepted >= n_live:
            break
    else:
        raise RuntimeError("too few finite points in prior draws")
    initial = np.concatenate(us)[:n_live]
    scores = np.concatenate(ls)[:n_live]
    fraction = accepted / (batch * 4 * n_live)
    log_x0 = float(np.log(fraction))
    initial_seconds = time.perf_counter() - started
    moves = {"n_candidates": 8, "n_blocks": 2, "head": "", "block": "I" + "G" * 11, "width": 2.0}
    u, density, it = model.sample(chart, mirrors, initial, scores, log_x0, seed, n_delete, **moves)
    sampling = time.perf_counter() - started
    logw, logz = quadrature(density, n_live, n_delete, it, log_x0)
    physical, lp, source = model.physical(chart, u)
    if not np.isfinite(lp).all() or not np.isfinite(logz):
        raise RuntimeError("nonfinite prior or evidence in the compiled stage")
    settings = dict(n_live=n_live, n_delete=n_delete, seed=seed, mode_keys=["phi_jl", "cos_theta_jn"], **moves)
    # The GPU density includes both the log prior and the log volume of the chart box.
    result = Result(samples=dict(zip(keys, source.T, strict=True)), weights=np.exp(logw), log_evidence=logz,
                    log_evidence_error=None, n_iterations=it, time_sampling=sampling, time_compile=0.0,
                    settings=settings, log_likelihood=density.astype(float) - lp, log_prior=lp - float(chart[LOG_VOLUME]),
                    log_weights=logw, cube=u)
    stats = {"settings": settings, "iterations": it, "log_evidence": logz, "ess": float(result.ess),
             "initial_sha256": hashlib.sha256(initial.tobytes()).hexdigest(), "initial_seconds": initial_seconds,
             "time_sampling": sampling, "cuda_seconds": model.stage_seconds, "seconds": time.perf_counter() - started,
             "log_x0": log_x0, "log_x0_error": float(np.sqrt((1 - fraction) / accepted))}
    if log is not None:
        log(f"{n_live} live points, {it} iterations, ln Z {logz:.3f}, {sampling:.2f} s")
    return result, physical, stats
