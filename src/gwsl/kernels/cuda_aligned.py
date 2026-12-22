"""CUDA PhenomD search, three calibrated DE stages and full refits for the SEOBNR pipeline."""

import ctypes as ct
from functools import cache
from time import perf_counter

import numpy as np
from scipy.fft import ifft

from ..calibration import SHIFT_MAX as CALIBRATION_SHIFT_MAX
from ..calibration import calibrated, spline_basis, variances
from ..coordinates import SHIFT_MAX
from ..relbin import bin_edges
from ..search import WINDOW, template_bank
from .aligned import _edge_weights
from .exact import EXACT_KEYS, EXACT_NODES
from .library import library
from .sampling import CHART_SIZE
from .seobnr import LOG_VOLUME, Result, quadrature

KEYS = EXACT_KEYS["IMRPhenomD"]
MASS_BOUNDS = slice(LOG_VOLUME + 3, LOG_VOLUME + 6)  # M_c limits and minimum q in density/chart.h


def _ptr(a):
    return a.ctypes.data_as(ct.c_void_p)


@cache
def _qnm():
    """Use the same precomputed PhenomD tables as the compiled aligned likelihood."""
    from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD_QNMdata import QNMData_fdamp, QNMData_fRD

    return np.ascontiguousarray(QNMData_fRD, np.float32), np.ascontiguousarray(QNMData_fdamp, np.float32)


class Aligned:
    def __init__(self, lib, event):
        self.lib = lib
        lib.gwsl_cuda_templates.restype = lib.gwsl_cuda_refit_network.restype = None
        self.rd, self.damp = _qnm()
        fd, calibration = event["fd"], event["calibration"]
        self.detectors = tuple(sorted(fd.data))
        if not 1 <= len(self.detectors) <= 3 or any(len(calibration[d]["f"]) != EXACT_NODES for d in self.detectors):
            raise ValueError("the CUDA aligned stage requires one to three detectors with ten calibration nodes each")
        self.chart = event["chart_aligned"]
        self.geometry = np.ascontiguousarray(event["geometry"][:, :12], dtype=float)
        self.gmst, self.fref = float(event["gmst"]), float(event["f_ref"])
        self.trigger = float(event["trigger"] - fd.t_start)
        self.f = np.ascontiguousarray(fd.f, float)
        self.df = fd.df
        # Search the original data. Use the mean calibration for the binned stages and the full refits.
        self.weight = np.stack([4 * self.df / fd.psd[d] for d in self.detectors])
        self.data = np.stack([fd.data[d] for d in self.detectors])
        mean = calibrated(fd, calibration)
        self.w = np.stack([4 * self.df / np.asarray(mean.psd[d], float) for d in self.detectors])
        self.dw = np.ascontiguousarray([np.conj(mean.data[d]) * w for d, w in zip(self.detectors, self.w, strict=True)],
                                       complex)
        self.splines = np.stack([spline_basis(self.f, calibration[d]["f"]) for d in self.detectors])
        self.sigma2 = np.ascontiguousarray(variances(calibration, self.detectors), float)
        self.indices = bin_edges(self.f)
        edges = self.f[self.indices]
        self.centres = 0.5 * (edges[1:] + edges[:-1])
        self.offset = self.f - self.centres[np.searchsorted(edges[1:-1], self.f, side="right")]
        self.bin_splines = np.stack([spline_basis(self.centres, calibration[d]["f"]) for d in self.detectors])

    def templates(self, points, f=None):
        f = self.f if f is None else f
        pts = np.ascontiguousarray(np.atleast_2d(points), dtype=float)
        amp = np.empty((len(pts), len(f)))
        phase = np.empty_like(amp)
        self.lib.gwsl_cuda_templates(
            _ptr(f),
            len(f),
            _ptr(pts),
            len(pts),
            ct.c_double(self.fref),
            ct.c_double(f[1] - f[0]),
            _ptr(self.rd),
            _ptr(self.damp),
            len(self.rd),
            _ptr(amp),
            _ptr(phase),
        )
        return amp, phase

    def search(self):
        """Matched filter over the same bank and independent detector windows as the top rung."""
        # Use the same limits as the compiled density, including the first and last template.
        lo, hi, q_min = self.chart[MASS_BOUNDS]
        mc, q, spin = template_bank((float(lo), float(hi)), q_min)
        bank = np.column_stack((mc, q, spin, spin))
        amp, phase = self.templates(bank)
        h = amp * np.exp(1j * phase)
        norm = abs(h) ** 2 @ self.weight.T
        size = 1 << (len(self.f) - 1).bit_length()
        t = np.arange(size) / (size * self.df)
        inside = abs((t - self.trigger + 0.5 / self.df) % (1 / self.df) - 0.5 / self.df) <= WINDOW
        x = ifft(h[:, None, :].conj() * (self.data * self.weight), n=size, axis=-1) * size
        power = abs(x[:, :, inside]) ** 2
        valid = np.isfinite(norm) & (norm > 0)
        rho2 = np.divide(power, norm[..., None], out=np.zeros_like(power), where=valid[..., None])
        scores = rho2.max(axis=-1).sum(axis=-1)
        scores[~valid.any(axis=1) | ~np.isfinite(scores)] = -np.inf
        if not np.isfinite(scores).any():
            raise ValueError("no valid template in the aligned search bank")
        i = scores.argmax()
        arrivals = t[inside][rho2[i].argmax(axis=-1)]
        trigger = dict(
            zip(KEYS[:4], bank[i].tolist(), strict=True),
            snr=float(np.sqrt(scores[i])),
            n_templates=len(bank),
            t_detectors=dict(zip(self.detectors, (arrivals - self.trigger).tolist(), strict=True)),
        )
        return bank[i], arrivals, trigger

    def arrays(self, fid, arrivals):
        """Full band data summaries and edge fields in the compiled DE stage's table order."""
        f, idx = self.f, self.indices
        edges = f[idx]
        amplitude, phase = self.templates(fid)
        h = amplitude * np.exp(1j * (phase - 2 * np.pi * arrivals[:, None] * f))

        def total(x):
            # Each bin starts at its left edge. The last bin also includes the last frequency.
            return np.add.reduceat(x, idx[:-1], axis=-1)

        a, b = self.dw * h, self.w * np.abs(h) ** 2
        a0, a1, b0 = total(a), total(a * self.offset), total(b)
        bins = np.stack([a0.real, a0.imag, a1.real, a1.imag, b0, total(b * self.offset), total(b * self.offset ** 2)],
                        axis=-1)
        edge_w = _edge_weights({"f_centres": self.centres, "weights": b0.sum(axis=0)})
        amp, phase = self.templates(fid, edges)
        scale = amp.max()
        inverse = np.divide(scale, amp[0], out=np.zeros_like(edges), where=amp[0] > 0)
        fields = np.column_stack([edges, inverse, phase[0], edge_w])
        geometry = np.column_stack([self.geometry, arrivals - self.trigger])
        scalars = [1 / scale, self.fref, edges[1] - edges[0], self.gmst, SHIFT_MAX, CALIBRATION_SHIFT_MAX]
        return [
            np.ascontiguousarray(x, np.float32)
            for x in (
                fields,
                np.diff(edges),
                bins,
                geometry,
                self.bin_splines,
                self.sigma2,
                self.rd,
                self.damp,
                scalars,
            )
        ]

    def refit(self, result):
        """Score the top 64 binned points on every frequency with the exact calibrated kernel."""
        top = np.argsort(result.log_likelihood)[-64:]
        p = np.column_stack([result.samples[key][top] for key in KEYS])
        scores = np.empty(len(p))
        arrivals = np.empty((len(p), len(self.detectors)))
        self.lib.gwsl_cuda_refit_network(
            _ptr(self.f),
            len(self.f),
            _ptr(self.dw),
            _ptr(self.w),
            _ptr(self.splines),
            _ptr(self.geometry),
            _ptr(self.sigma2),
            ct.c_double(self.fref),
            ct.c_double(self.df),
            ct.c_double(self.trigger),
            ct.c_double(self.gmst),
            _ptr(self.rd),
            _ptr(self.damp),
            len(self.rd),
            _ptr(p),
            len(p),
            _ptr(scores),
            _ptr(arrivals),
            len(self.detectors),
        )
        if not np.isfinite(scores).any():
            raise ValueError("no valid exact PhenomD refit")
        i = np.nanargmax(scores)
        return p[i, :4], arrivals[i], float(scores[i])


def _stage(lib, arrays, chart, n_live, n_delete, n_steps, seed, *, max_iter=1000, dlogz=0.1):
    """Run a compiled DE stage and return physical samples, posterior weights and timing."""
    entry = lib.gwsl_cuda_aligned_network
    entry.restype = ct.c_char_p
    ptr, integer = ct.c_void_p, ct.c_int
    entry.argtypes = [
        ptr,
        integer,
        integer,
        integer,
        ptr,
        integer,
        ptr,
        integer,
        integer,
        integer,
        ct.c_uint64,
        integer,
        ct.c_double,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
    ]
    arrays = [np.ascontiguousarray(a, dtype=np.float32) for a in arrays]
    chart = np.ascontiguousarray(chart, dtype=np.float32)
    nb, nq = arrays[1].size, arrays[6].size
    nd = arrays[3].shape[0]
    lengths = [4 * (nb + 1), nb, 7 * nd * nb, 13 * nd, 10 * nd * nb, 20 * nd, nq, nq, 6]
    if not 1 <= nd <= 3 or [a.size for a in arrays] != lengths or chart.shape != (CHART_SIZE,):
        raise ValueError("incorrect aligned chart or summary table size")
    inputs = (ptr * len(arrays))(*(a.ctypes.data for a in arrays))
    rng = np.random.default_rng(seed)
    size = max_iter * n_delete + n_live
    if size < 1 or size * 10 > np.iinfo(np.int32).max:
        raise ValueError("invalid output capacity")
    cube = np.empty((size, 10), np.float32)
    physical = np.empty_like(cube)
    density = np.empty(size, np.float32)
    lp = np.empty_like(density)
    counts = np.zeros(2, np.int32)
    start = perf_counter()
    draws = np.empty((0, 10), np.float32)
    while True:
        draws = np.concatenate((draws, rng.random((4 * n_live, 10), dtype=np.float32)))
        error = entry(
            inputs,
            nb,
            nq,
            nd,
            chart.ctypes.data,
            len(draws),
            draws.ctypes.data,
            n_live,
            n_delete,
            n_steps,
            seed,
            max_iter,
            dlogz,
            counts.ctypes.data,
            cube.ctypes.data,
            density.ctypes.data,
            physical.ctypes.data,
            lp.ctypes.data,
        )
        if error:
            raise RuntimeError(error.decode())
        accepted, it = map(int, counts)
        if accepted >= n_live:
            break
        if len(draws) >= 1000 * n_live:
            raise RuntimeError("insufficient finite aligned live points")
    elapsed = perf_counter() - start
    size = it * n_delete + n_live
    scores = density[:size].astype(float)
    logw, log_z = quadrature(scores, n_live, n_delete, it, np.log(accepted / len(draws)))
    if not np.isfinite(log_z):
        raise RuntimeError("non-finite aligned evidence")
    settings = {"n_live": n_live, "n_delete": n_delete, "n_steps": n_steps, "seed": seed}
    samples = dict(zip(KEYS, physical[:size].astype(float).T, strict=True))
    prior = lp[:size].astype(float)
    result = Result(samples=samples, weights=np.exp(logw), log_evidence=log_z, log_evidence_error=None,
                    n_iterations=it, time_sampling=elapsed, time_compile=0.0, settings=settings,
                    log_likelihood=scores - prior, log_prior=prior - float(chart[LOG_VOLUME]), log_weights=logw)
    info = dict(settings, time_sampling=elapsed, n_iterations=it, log_evidence=log_z, ess=float(result.ess))
    return result, info


def run_aligned(event, seed=1):
    """Run the aligned search and the three PhenomD stages on the prepared event tables."""
    path = library("cuda_aligned")
    if not path.is_file():
        raise RuntimeError(f"IMRPhenomD requires the CUDA library {path}. Build it with scripts/build_kernels.sh")
    lib = ct.CDLL(str(path))
    model = Aligned(lib, event)
    start = perf_counter()
    fid, arrivals, trigger = model.search()
    trigger["seconds"] = perf_counter() - start
    timing = []
    stages = ((1024, 28), (1024, 28), (2048, 112))
    for i, (n_live, n_steps) in enumerate(stages):
        t = perf_counter()
        arrays = model.arrays(fid, arrivals)
        result, info = _stage(lib, arrays, model.chart, n_live, 512, n_steps, seed + 1000 * i)
        if i + 1 < len(stages):
            fid, arrivals, info["refit_log_likelihood"] = model.refit(result)
        info["seconds"] = perf_counter() - t
        timing.append(info)
    return result, {"stages": timing, "trigger": trigger}
