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
# The stages on the bins in time (sample_posterior), as gwsl.rungs has them for a precessing waveform: the rounds of
# sampling, and the points of largest binned likelihood whose full likelihood picks the next fiducial. One round: on
# eight events a second, around the refit of the first, kept no more of the effective sample size against the full
# likelihood (98.2 to 99.9% against 98.5 to 99.9%) and took as long again.
N_STAGES = 1
N_REFIT = 8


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
        ("bins", ct.c_void_p),
        ("bins_size", ct.c_longlong),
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
    """CUDA SEOBNRv5PHM likelihood, projections and latent sampler of one to three detectors."""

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
        n_detectors=2,
        bins=None,
    ):
        self.lib = lib
        if n_detectors not in (1, 2, 3):
            raise ValueError("expected one to three detectors")
        self.n_detectors = n_detectors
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
            size = count + 5310 + n_detectors * (174 * count + 10 + 12 * n_edges)
            if self.relative.size != size:
                raise ValueError("invalid relative summary length")
            pitch = (n_edges + 15) // 16 * 16
            size = 32 + 416 * 36 * pitch
            if self.edge_table.ndim == 1 and self.edge_table.size >= 64 and self.edge_table[17] == 1:
                counts = self.edge_table[38:43]
                if not self.doubles[7] or not np.all((counts >= 16) & (counts <= 4096) & (counts % 16 == 0)):
                    raise ValueError("invalid symmetric SEOBNR basis")
                size = 64 + int(counts.sum()) * (1 + 4 * pitch)
            if (
                self.edge_table.shape != (size,)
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
        if bins is not None:
            # the doubles of the time bins (seobnr_time_bins.time_bins) stay alive with the model; the device makes
            # the tables of the sums from them at the first call and keeps them
            self.bins = np.ascontiguousarray(bins["doubles"], dtype=np.float64)
            self.args.bins, self.args.bins_size = self.bins.ctypes.data, self.bins.size

    @classmethod
    def from_event(cls, event, prior, rows=None, samples=None):
        """Prepare the full SEOBNR likelihood for an event and its precessing prior. rows: of the workspace (a call
        of the sampler has 8192 places: with fewer rows it is made in parts, each a pass of the kernels); by default
        8192 for a segment of up to 8 s and fewer for a longer one, whose rows have more nodes (1024 at least).
        samples: of the segment that the waveform is made on (by default the event's, seobnr_tables.prepare)."""
        from .seobnr_tables import prepare

        tables = prepare(event, prior, samples)
        if rows is None:
            rows = max(1024, min(8192, int(8192 * 8.0 * tables["fd"].df)))
        return cls.from_tables(tables, rows=rows)

    @classmethod
    def from_tables(cls, event, rows=4096):
        """Open the full likelihood with the data and calibration tables of one event."""
        nd = len(event["geometry"])
        path = library("cuda_eob" if nd == 2 else f"cuda_eob_{nd}")
        if not path.is_file():
            raise RuntimeError(f"SEOBNRv5PHM requires the CUDA library {path}. Build it with scripts/build_kernels.sh")
        lib = ct.CDLL(str(path))
        model = cls(lib, event["doubles"], event["floats"], event["n_bins"], event["first_bin"], rows,
                    n_detectors=nd)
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

    def fiducial(self, point, f_min, kind, values):
        """What the time bins are made from, of one physical point whose waveform starts at f_min (fiducial_kernel):
        its orbit at times (kind 0), the equations at points (1), its waveform at samples (2), a header (3)."""
        point = np.ascontiguousarray(point, np.float64)
        values = np.zeros(1) if values is None else np.ascontiguousarray(values, np.float64).ravel()
        n = 1 if kind == 3 else values.size // (5 if kind == 1 else 1)
        out = np.empty((n, (10, 11, 16, 16)[kind]), np.float64)
        self._call("fiducial", point, ct.c_double(f_min), int(kind), n, values, out)
        return out

    def with_time_bins(self, point, arrival_samples=None, stretches=None, log=None, bins=None, member_power=0.0):
        """This likelihood from bins in time around the waveform of one point (seobnr_time_bins): tables for the
        arrival samples and the members given, or for every row of the prior. A row that cannot be binned takes the
        full likelihood. bins: tables made before (time_bins), which are then not made. member_power: which
        carrier a row has (seobnr_time_bins.member_stretch)."""
        from .seobnr_time_bins import time_bins

        if bins is None:
            bins = time_bins(self.fiducial, self.tables, point, arrival_samples, stretches, log=log,
                             member_power=member_power)
        model = type(self)(self.lib, self.doubles, self.floats, self.n_bins, self.first_bin, self.rows,
                           n_detectors=self.n_detectors, bins=bins)
        model.tables = self.tables
        return model

    def bin_tables(self):
        """The tables of the sums of the bins as the device made them (floats; seobnr_time_bins.float_count has
        where each starts), to check them."""
        from .seobnr_time_bins import float_count

        h = self.bins
        size = int(float_count(int(h[9]), self.n_detectors, int(h[7]), int(h[20]), int(h[13]))[-1])
        out = np.empty(size, np.float32)
        self._call("bin_tables", ct.c_longlong(size), out)
        return out

    def bins_state(self, points):
        """ln L of the points from the bins in time (at most the rows of the workspace), and what the kernels left
        of them on the way (gwsl_cuda_eob_bins_state), to check a stage against the tables."""
        from .seobnr_time_bins import PRODUCT_ROWS, SPLIT_ROWS, SPLIT_WIDTH

        p = _points(points, np.float64)
        n, nd, h = len(p), self.n_detectors, self.bins
        padded = (2 * int(h[7]) + 15) // 16 * 16
        members = int(h[9])
        slots = (self.rows + SPLIT_ROWS * members * int(h[20]) + SPLIT_ROWS - 1) // SPLIT_ROWS * SPLIT_ROWS
        pair_slots = (self.rows + PRODUCT_ROWS * members + PRODUCT_ROWS - 1) // PRODUCT_ROWS * PRODUCT_ROWS
        ll, ints = np.empty(n, np.float64), np.empty(n * (4 + 2 * nd), np.int32)
        rest = np.empty((n, nd), np.float32)
        values = np.empty((nd, 4, pair_slots, padded), np.float32)
        terms = np.empty(nd * 10 * 2 * padded * slots, np.float32)
        power = np.empty((nd, 4, slots, SPLIT_WIDTH), np.float32)
        self._call("bins_state", n, p, ll, ints, rest, values, terms, power)
        return {
            "ln_l": ll, "place": ints[:n], "failure": ints[n : 2 * n], "member": ints[2 * n : 3 * n],
            "pair_slot": ints[3 * n : 4 * n], "slot": ints[4 * n : (4 + nd) * n].reshape(n, nd),
            "arrival": ints[(4 + nd) * n :].reshape(n, nd), "rest": rest, "values": values, "terms": terms,
            "power": power, "slots": slots,
        }

    def timed(self, points, repeats=3):
        """ln L of the points (at most the rows of the workspace), the time of a pass on the device [ms] and why
        each point was not binned (0: it was)."""
        p = _points(points, np.float64)
        ll, ms, failures = np.empty(len(p), np.float64), ct.c_double(), np.zeros(len(p), np.int32)
        self._call("likelihood_timed", len(p), p, int(repeats), ll, ct.byref(ms), failures)
        return ll, ms.value, failures

    def reference(self, points):
        """Return full likelihoods and the flattened spectra of the first point."""
        if self.relative.size:
            raise ValueError("reference capture requires the full SEOBNR model")
        p = _points(points, np.float64)
        ll = np.empty(len(p), np.float64)
        # The library writes all five spectra per detector. Check the size before it sees the output pointer.
        from .seobnr_tables import header_size

        nd = self.n_detectors
        if self.doubles.size != header_size(nd) + 7 * nd * self.n_bins:
            raise ValueError("SEOBNR reference and network sizes differ")
        raw = np.empty(nd * 5 * self.n_bins, np.complex64)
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

    def edge_gram(self, x, y):
        """Compute X* [X,Y] for the complex envelope fit on the device."""
        x = np.ascontiguousarray(x, dtype=np.complex64)
        y = np.ascontiguousarray(y, dtype=np.complex64)
        n, k = x.shape
        if y.ndim != 2 or len(y) != n:
            raise ValueError("inconsistent edge fit row counts")
        gram = np.empty((k, k + y.shape[1]), np.complex64)
        self._call("edge_gram", n, k, y.shape[1], x, y, gram)
        return gram

    def spectral_edges(self, points, phases, stride=8, *, edges=None):
        """Conditioned source helicities at fixed phases, with attachment at time zero.

        Returns complex64 [row, harmonic 1..4, helicity, edge]. The two slots
        multiply Fplus + i Fcross and Fplus - i Fcross, respectively. They
        retain the supplied distance, inclination and scaled strain units.
        The detector delay and geocentric arrival time have been removed.
        For symmetric modes, phases=None sets the orbital origin at attachment.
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
        base = None if phases is None else np.ascontiguousarray(np.broadcast_to(phases, (len(p),)), dtype=np.float64)
        if base is not None and not np.isfinite(base).all():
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

    def sample_posterior(self, seed=1, log=print, *, direct=False, time_bins=True, n_stages=N_STAGES, n_refit=N_REFIT):
        """The posterior and the evidence of the event.

        time_bins (the default): the scheme of the precessing rung (gwsl.rungs.precessing_rung2). The aligned-spin
        analysis of IMRPhenomD runs first (run_aligned: the search and its stages), and the central point of its
        posterior, with the spins along the orbital angular momentum, is the first fiducial (the rung takes the
        best point; the bins in time are faster around a central one, see central_row). Then come n_stages stages
        of nested sampling on the likelihood from bins in time around the fiducial (with_time_bins), which is
        refitted after each stage but the last: the full likelihood is computed at the n_refit points of largest
        binned likelihood, and the best becomes the next fiducial. The posterior and the evidence are those of the
        last stage: no other point has its full likelihood (on eight events the full likelihood of every point
        would have moved ln Z by 0.09 at most, under its error, and no posterior by more than 1.6 mbit). The
        aligned-spin analysis, the fiducial of each stage and the stages are timed separately, and their sum is the
        time of the analysis. The time of a sample (t_c) is that of the attachment, which a stage samples: the peak
        of the waveform, the t_c of other codes, is 0.04 to 0.2 ms later (score_and_draw and posterior_at_phase
        give it).

        Without time_bins: two stages on refits of the edge model, then the full likelihood of every point
        (reweight_rows) and the peak time and a phase of each. direct: one stage on the full likelihood itself, the
        control."""
        from .cuda_aligned import run_aligned
        from .seobnr_edges import refit, reweight_rows, reweighting_ess

        if time_bins and not direct:
            return self._sample_time_bins(seed, log, n_stages, n_refit)
        start = time.perf_counter()
        tables = self.tables
        chart = tables["chart_eob"]
        info = {"seed": seed, "direct": direct, "rows": self.rows, "time_bins": False,
                "adaptive": None if direct else 60, "stages": []}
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
            del model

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

    def _sample_time_bins(self, seed, log, n_stages, n_refit):
        """sample_posterior on the bins in time (the scheme is told there)."""
        from .cuda_aligned import run_aligned
        from .seobnr_edges import _align_time, _aligned_rows, central_row, tightest_mass_power

        say = log or (lambda line: None)
        tables = self.tables
        t0 = time.perf_counter()
        found, aligned = run_aligned(tables, seed)
        time_aligned = time.perf_counter() - t0
        say(f"IMRPhenomD search and three stages in {time_aligned:.2f} s")
        # The first fiducial: the central point of the posterior of the aligned-spin analysis, at the time that the
        # full likelihood has it (a stage's time is the attachment's, not IMRPhenomD's t_c: one translation, found
        # for this point).
        t0 = time.perf_counter()
        rows = _aligned_rows(found.samples, slice(None))
        point = rows[central_row(rows, found.log_weights)].copy()
        registration = _align_time(self, point[None, :], np.ones(1), tables["bounds"].t_c)
        point[-1] += registration["offset_seconds"]
        # the carriers follow the mass that the posterior of the stage before holds tightest
        power = tightest_mass_power(rows, found.log_weights)
        stages, times_fiducial = [], []
        for stage in range(n_stages):
            model = self.with_time_bins(point, log=log, member_power=power)
            at_fiducial = float(model.log_likelihood(point[None, :])[0])  # (the device makes the tables at this call)
            times_fiducial.append(time.perf_counter() - t0)
            result, physical, stats = cuda_stage(model, tables["chart_eob"], tables["mirrors"], PRECESSING_PARAMETERS,
                                                 seed + 3000 + 1000 * stage, log=log)
            h = model.bins
            record = {**stats, "fiducial": point.tolist(), "fiducial_log_likelihood": at_fiducial,
                      "member_power": power, "members": int(h[9]), "arrivals": int(h[13]), "radial_edges": int(h[0]),
                      "edges": int(h[7])}
            del model  # (the tables of the bins go with it; how many rows were binned is in the log)
            if stage < n_stages - 1:
                t0 = time.perf_counter()
                top = np.argsort(result.log_likelihood)[-n_refit:]
                values = np.asarray(self.log_likelihood(physical[top]), float)
                values[~np.isfinite(values)] = -np.inf
                if not np.isfinite(values).any():
                    raise ValueError("no point of the refit has a full likelihood")
                point = np.array(physical[top[values.argmax()]], float)
                power = tightest_mass_power(physical, result.log_weights)
                record["refit_log_likelihood"] = float(values.max())
                times_fiducial[-1] += time.perf_counter() - t0
                t0 = time.perf_counter()
            stages.append(record)
            say(f"stage {stage}: {result.n_iterations} iterations in {result.time_sampling:.1f} s, "
                f"ln Z {result.log_evidence:.2f}")

        settings = result.settings
        counts = live_counts(settings["n_live"], settings["n_delete"], result.n_iterations)
        result.log_evidence_error = volume_error(result.log_weights, counts, settings["seed"] + 1, stats["log_x0_error"])
        result.settings = {**settings, "seed": seed, "waveform": "SEOBNRv5PHM", "n_stages": n_stages,
                           "n_refit": n_refit, "dlogz": 0.1}
        time_stages = sum(s["time_sampling"] for s in stages)
        result.time_sampling = time_stages
        info = {"seed": seed, "direct": False, "rows": self.rows, "time_bins": True, "stages": stages,
                "aligned": {**aligned, "seconds": time_aligned}, "registration": registration,
                "time_total": time_aligned + sum(times_fiducial) + time_stages, "time_aligned": time_aligned,
                "time_fiducial": times_fiducial}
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
