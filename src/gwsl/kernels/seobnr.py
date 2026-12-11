"""The likelihood of SEOBNRv5PHM as compiled kernels for the GPU (``likelihood/seobnr_gpu.cuh`` and
``waveforms/seobnr/``).

SEOBNRv5PHM is a time-domain model, so its likelihood is not binned: for every point the kernels make the waveform
(the dynamics, the merger and ringdown, and the samples of the strain), condition and transform it as the LVK analyses
do (pySEOBNR 0.3.5 with LAL's conditioning), and sum over every frequency of the band. The likelihood is marginalised
over the reference phase and, to first order, over the calibration (see ``seobnr_marginal_gpu.cuh``). The kernels are
those of the density and of the latent stage of the compiled samplers (``gwsl.kernels.density`` and
``latent_nested_sampling``), for the precessing chart of ``gwsl.coordinates`` without a linear-free shift: the time
coordinate is the arrival time of the attachment of the merger and ringdown, which ``peak_times`` turns into that
of the peak of the strain.

The kernels are built for 8192 samples of the segment, two detectors and ten calibration nodes, on a GPU of SM 8.x
(an A100, an L4). A batch goes through them in chunks of rows that fit the memory of the device.
"""
import ctypes
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import lfilter

from ..calibration import _node_matrix, calibrated, within_nodes
from ..detectors import OMEGA_EARTH, detector, sidereal_time
from .library import available, library, register
from .sampling import _static, chart_array

SAMPLES = 8192             # the samples of the segment (kSampCap)
N_DETECTORS, N_NODES = 2, 10
STRAIN_SCALE = 2.0 ** 70   # the factor of the strain in the single-precision sums (kStrainScale)
POSTERIOR_ROWS = 4096      # the points of ``peak_times`` come in multiples of this (seobnr.cu)
WEIGHT_MIN = 1e-12         # the points with a smaller posterior weight get no peak time of their own
EDGE_FOLDS = 12.0          # the e-folds of a mode of the high-pass filter that its sums and its correction reach
EDGE_CONSTANTS = 278       # the doubles of the filter in the header (kEdgeConstants)


def highpass_sections(f_min, dt, order=8, attenuation=0.99):
    """The second-order sections of LAL's high-pass filter of the conditioning of a time-domain waveform
    (``XLALHighPassREAL8TimeSeries(series, f_min, 0.99, 8)``): a Butterworth filter of order 8, designed in the
    w-plane and mapped to the z-plane as LAL does (``XLALWToZCOMPLEX16ZPGFilter``, ``XLALCreateREAL8IIRFilter``).

    Returns:
        (4, 6): the direct coefficients (3) and the recursive coefficients (3) of each section.
    """
    wc = np.tan(np.pi * f_min * dt) * (1.0 / np.sqrt(attenuation) - 1.0) ** (0.5 / order)
    sections = []
    for i in range(order // 2):
        theta = np.pi * (i + 0.5) / order
        ar, ai = wc * np.cos(theta), wc * np.sin(theta)
        factors = [-1j, -1j]                       # the two zeros at w = 0 go to z = 1
        poles = []
        for pr in (ar, -ar):                       # the pair of poles of the section
            if abs(1.0 + ai) > abs(pr):
                ratio = -pr / (1.0 + ai)
                denominator = 1.0 + ai - ratio * pr
                pole = complex((1.0 - ai + ratio * pr) / denominator, (pr - ratio * (1.0 - ai)) / denominator)
            else:
                ratio = -(1.0 + ai) / pr
                denominator = -pr + ratio * (1.0 + ai)
                pole = complex(((1.0 - ai) * ratio + pr) / denominator, (pr * ratio - 1.0 + ai) / denominator)
            poles.append(pole)
            factors.append(complex(ratio / denominator, 1.0 / denominator))
        by_size = sorted(range(4), key=lambda k: abs(factors[k]))      # small with large, as LAL multiplies them
        gain = (factors[by_size[0]] * factors[by_size[3]]) * (factors[by_size[1]] * factors[by_size[2]])
        pole = next(p for p in poles if p.imag > 0)
        sections.append([gain.real, -2.0 * gain.real, gain.real, -1.0, 2.0 * pole.real,
                         -(pole.real * pole.real + pole.imag * pole.imag)])
    return np.array(sections)


def edge_filter(f_min, dt):
    """LAL's high-pass filter in the form the kernels apply it in, without a pass over the series
    (``condition_row_f`` of ``seobnr_marginal_gpu.cuh``).

    On an endless line the forward and reverse passes of the four sections are a product with a real response in
    frequency: k[0] = kappa0 and k[j] = sum_i alpha_i p_i^|j| over the eight poles of the sections. A series is
    finite, and each pass loses what leaves it, which adds decaying modes p_i^n of the sections inside the series at
    its two ends. Their sizes are linear in the sums of the series with the modes from that end: the two maps here,
    which come from LAL's passes on single samples near an end.

    Returns:
        response: a function of the frequency [Hz]: the factor of the filter on an endless line.
        constants: (EDGE_CONSTANTS,) doubles for the header: kappa0, the reach of the mode of each section
            [samples], the pole of each section in the upper half plane (re, im), alpha of these poles, the map
            (8, 8, 2) at the end and that at the start, and a pad. A pole of an odd index is the conjugate of the one
            before it, and so are its alpha and its power.
        powers: p^d of the upper pole of each section for d below its reach, one section after another (complex64).
    """
    sections = highpass_sections(f_min, dt)
    transfer = lambda c, zinv: (c[0] + c[1] * zinv + c[2] * zinv ** 2) / (1.0 - c[4] * zinv - c[5] * zinv ** 2)
    upper = np.array([complex(c[4] / 2, np.sqrt(-c[5] - c[4] ** 2 / 4)) for c in sections])
    poles = np.stack([upper, upper.conj()], 1).ravel()
    alpha = np.ones(8, complex)                           # the residue of each pole of the passes on an endless line
    for i, pole in enumerate(poles):
        for s, c in enumerate(sections):
            if s == i // 2:                               # its own section, without the factor of this pole
                alpha[i] *= (c[0] + c[1] / pole + c[2] / pole ** 2) / (1.0 - poles[i ^ 1] / pole) * transfer(c, pole)
            else:
                alpha[i] *= transfer(c, 1.0 / pole) * transfer(c, pole)
    at_nyquist = np.prod([abs(transfer(c, -1.0)) ** 2 for c in sections])
    kappa0 = float(np.real(at_nyquist + np.sum(2 * alpha * poles / (1 + poles))))
    line = lambda j: np.where(j == 0, kappa0, np.real(np.sum(alpha * poles ** np.abs(j)[..., None], axis=-1)))

    def passes(x):
        for c in sections:
            x = lfilter(c[:3], [1.0, -c[4], -c[5]], x)
            x = lfilter(c[:3], [1.0, -c[4], -c[5]], x[::-1])[::-1]
        return x

    folds = -1.0 / np.log(np.abs(upper))                  # the samples of an e-fold of each section
    reach = np.minimum(np.ceil(EDGE_FOLDS * folds), SAMPLES).astype(int)
    # the passes on single samples at these places from an end: the modes that they leave there, against the sums
    fit = int(30 * folds.max())
    places = np.unique(np.round(folds.max() * np.array([0, .035, .08, .14, .2, .3, .41, .55, .71, .9, 1.1, 1.4, 1.7,
                                                         2.2, 2.75, 3.4])).astype(int))
    n = np.arange(2 * fit)
    maps = []
    for at_end in (True, False):
        where = n[fit:] if at_end else n[:fit]
        modes = poles[None, :] ** (n[-1] - where if at_end else where)[:, None]
        sums, sizes = [], []
        for place in places:
            at = n[-1] - place if at_end else place
            x = np.zeros(len(n))
            x[at] = 1.0
            sizes.append(np.linalg.lstsq(modes, (passes(x)[where] - line(where - at)).astype(complex), rcond=None)[0])
            sums.append(poles ** place)
        maps.append(np.linalg.lstsq(np.array(sums), np.array(sizes), rcond=None)[0].T)

    def response(f):
        zinv = np.exp(-2j * np.pi * np.asarray(f, float) * dt)
        return np.prod([np.abs(transfer(c, zinv)) ** 2 for c in sections], axis=0)

    pairs = lambda z: np.stack([z.real, z.imag], -1).ravel()
    constants = np.concatenate([[kappa0], reach, pairs(upper), pairs(alpha[::2]), pairs(maps[0]), pairs(maps[1]), [0.0]])
    powers = np.concatenate([upper[s] ** np.arange(reach[s]) for s in range(4)]).astype(np.complex64)
    return response, constants, powers


def built():
    """Whether there is a GPU library with the kernels of SEOBNRv5PHM."""
    if not available("CUDA"):
        return False
    try:
        return hasattr(ctypes.cdll.LoadLibrary(str(library("CUDA"))), "gwsl_seobnr_density_cuda")
    except OSError:                                 # no CUDA runtime on this machine
        return False


def chunk_rows(n_bins, share=0.8):
    """The rows of a batch that go through the kernels at once: as many as fit in ``share`` of the free memory of
    the GPU. 0 means the whole batch, where there are no kernels or the memory is not known."""
    if not built() or jax.default_backend() != "gpu":
        return 0
    stats = jax.devices()[0].memory_stats() or {}
    if "bytes_limit" not in stats:
        return 0
    lib = ctypes.cdll.LoadLibrary(str(library("CUDA")))
    lib.gwsl_seobnr_bytes.restype, lib.gwsl_seobnr_bytes.argtypes = ctypes.c_size_t, [ctypes.c_int, ctypes.c_int]
    a_row = lib.gwsl_seobnr_bytes(2, n_bins) - lib.gwsl_seobnr_bytes(1, n_bins)
    return max(1, int(share * (stats["bytes_limit"] - stats.get("bytes_in_use", 0)) // a_row))


@partial(jax.jit, static_argnames=("attributes",))
def _likelihood_call(points, arrays, attributes):
    out = jax.ShapeDtypeStruct((points.shape[0],), jnp.float64)
    return jax.ffi.ffi_call("gwsl_seobnr_likelihood", out)(points, *arrays, **dict(attributes))


class CompiledSeobnrLikelihood:
    """The likelihood of SEOBNRv5PHM for the data of an event, as the compiled density and stages take it (see
    ``seobnr_likelihood``).

    Attributes:
        stage_arrays, stage_attributes: the tables of the event, as arguments and attributes of the custom calls.
        n_bins: the number of frequencies of the band.
    """

    prefix = "gwsl_seobnr"

    def __init__(self, arrays, attributes, n_bins):
        register()
        self.stage_arrays = [jnp.asarray(a) for a in arrays]
        self.stage_attributes, self.n_bins = attributes, n_bins

    def log_likelihood(self, points):
        """The log likelihood of physical points, marginalised over the reference phase and the calibration, in
        double precision (minus infinity where a point has no waveform).

        Args:
            points: (n, 14): m_1, m_2 [solar masses], chi_1 (3) and chi_2 (3) in LAL's frame at the reference phase 0
                (``gwsl.prior.lal_frame_spins``), d_L [Mpc], iota, ra, dec, psi, and the arrival time of the centre
                of the signal at the centre of the Earth, less the trigger time [s].
        """
        with jax.enable_x64(True):
            out = _likelihood_call(jnp.asarray(points, jnp.float64), tuple(self.stage_arrays),
                                   _static(self.stage_attributes))
        return np.asarray(out)


def seobnr_likelihood(fd, detectors, trigger_time, f_ref, calibration, f_min=None, rows=None, antisymmetric=True):
    """The likelihood of SEOBNRv5PHM for the data of one event.

    Args:
        fd: the data in the frequency domain (a ``gwsl.data.FrequencyData``).
        detectors: the names of the two detectors.
        trigger_time: the GPS time of the trigger.
        f_ref: the reference frequency [Hz].
        calibration: the prior on the calibration of each detector (``gwsl.calibration.event_calibration``), with the
            same ten nodes in both detectors.
        f_min: the frequency at which the waveform starts [Hz], by default the start of the band.
        rows: the rows of a batch that go through the kernels at once, by default as many as the memory of the GPU
            holds (``chunk_rows``). The results do not depend on it.
        antisymmetric: whether the model has its antisymmetric modes, those of (2,2), (3,3) and (4,4): the LVK
            analyses of GWTC-5.0 ran it with them, those of GWTC-4.1 without (pySEOBNR's default).

    Returns:
        A ``CompiledSeobnrLikelihood``.
    """
    if len(detectors) != N_DETECTORS:
        # shortcut: the kernels have two detectors at compile time (kDetN), upgrade when another network is analysed
        raise NotImplementedError(f"the kernels of SEOBNRv5PHM are built for {N_DETECTORS} detectors")
    nodes = [np.asarray(calibration[det]["f"], float) for det in detectors]
    if any(len(n) != N_NODES for n in nodes) or not np.allclose(nodes[0], nodes[1], rtol=1e-9, atol=0):
        raise NotImplementedError(f"the kernels of SEOBNRv5PHM are built for the same {N_NODES} calibration nodes in "
                                  "both detectors")
    f, df = np.asarray(fd.f, float), float(fd.df)
    n_bins, first_bin = len(f), round(float(f[0]) / df)
    if not np.allclose(f, (first_bin + np.arange(n_bins)) * df, rtol=0, atol=1e-6 * df):
        raise ValueError("the frequencies are not multiples of the frequency step")
    if first_bin + n_bins > SAMPLES // 2 + 1:
        # shortcut: the transform is in the shared memory of a block, upgrade with a transform in global memory
        raise NotImplementedError(f"the band reaches {f[-1]} Hz, above the Nyquist frequency of the {SAMPLES} samples "
                                  f"of the segment that the kernels of SEOBNRv5PHM are built for ({SAMPLES // 2 * df} Hz)")
    dt = 1.0 / (SAMPLES * df)
    f_min = float(f[0] if f_min is None else f_min)

    # the four functions of the calibration spline of each frequency in its interval, and the first bin of each
    # interval (then the number of bins)
    log_nodes = np.linspace(np.log10(nodes[0][0]), np.log10(nodes[0][-1]), N_NODES)
    if not np.allclose(log_nodes, np.log10(nodes[0]), rtol=0, atol=1e-6):
        raise ValueError("the nodes are not equally spaced in log f")
    x = (np.log10(within_nodes(f, nodes[0])) - log_nodes[0]) / (log_nodes[1] - log_nodes[0])
    interval = np.clip(np.floor(x).astype(int), 0, N_NODES - 2)
    b = x - interval
    a = 1 - b
    spline = np.stack([a, b, (a ** 3 - a) / 6, (b ** 3 - b) / 6], 1)
    first = np.concatenate([np.searchsorted(interval, np.arange(N_NODES - 1)), [n_bins]])

    # the data calibrated with the mean of the prior, and their weights 4 df / S (none where the PSD is infinite)
    mean = calibrated(fd, calibration)
    data = np.stack([np.asarray(mean.data[det], complex) for det in detectors])
    weights = np.stack([np.where(np.isfinite(mean.psd[det]), 4 * df / mean.psd[det], 0.0) for det in detectors])
    geometry = np.stack([np.concatenate([d.tensor.ravel(), d.vertex, [0.0]]) for d in map(detector, detectors)])
    variances = [np.asarray(calibration[det][k], float) ** 2 for k in ("sigma_A", "sigma_phi") for det in detectors]
    # the header of seobnr_gpu.cuh (SEOBNR_HEADER doubles); the last scalar is 1 for the model without its
    # antisymmetric modes
    scalars = [sidereal_time(trigger_time), OMEGA_EARTH, trigger_time - fd.t_start, f_ref, f_min, dt, df,
               0.0 if antisymmetric else 1.0]
    # the high-pass filter of the conditioning: its response is a factor of the waveform at each frequency, so of the
    # single-precision arrays that the sums are made with
    response, filter_constants, powers = edge_filter(f_min, dt)
    gain = response(f)
    header = np.concatenate([scalars, geometry.ravel(), _node_matrix(N_NODES).ravel(), *variances, first,
                             filter_constants])
    pairs = lambda z: np.stack([z.real, z.imag], -1)
    doubles = np.concatenate([header, pairs(data).ravel(), weights.ravel(), spline.ravel()])
    floats = np.concatenate([pairs(data * weights * gain / STRAIN_SCALE).ravel(),
                             (weights * gain ** 2 / STRAIN_SCALE ** 2).ravel(), spline.ravel(), pairs(powers).ravel()])
    arrays = [np.ascontiguousarray(doubles, np.float64).view(np.uint32), np.ascontiguousarray(floats, np.float32)]
    attributes = {"n_bins": np.int32(n_bins), "first_bin": np.int32(first_bin),
                  "rows": np.int32(chunk_rows(n_bins) if rows is None else rows)}
    return CompiledSeobnrLikelihood(arrays, attributes, n_bins)


@partial(jax.jit, static_argnames=("attributes",))
def _posterior_call(u, words, chart, arrays, attributes):
    out = jax.ShapeDtypeStruct((u.shape[0],), jnp.float32)
    return jax.ffi.ffi_call("gwsl_seobnr_posterior", (out, out))(u, words, chart, *arrays, **dict(attributes))


def peak_times(likelihood, coordinates, box, result, seed):
    """Give the samples of a run their reference phase and the time of their peak, in place.

    The sampler has neither: its likelihood is the marginal over the phase, and its time is that of the centre of the
    signal. For each sample with a posterior weight of at least ``WEIGHT_MIN``, the kernel draws a phase from the
    likelihood of the sample on its grid of phases, makes the waveform at that phase, and gives the time of its peak
    less that of its centre, which is added to ``t_c``. The other samples get a phase of zero and the mean shift of
    those, weighted by the posterior.

    Args:
        likelihood: the ``CompiledSeobnrLikelihood`` of the run.
        coordinates, box: its sampling coordinates and their box.
        result: its ``gwsl.sampler.Result``; ``samples`` gains ``phase``, and ``t_c`` becomes the time of the peak.
        seed: the seed of the phases.
    """
    keys = list(coordinates.sampled)
    lo = np.array([box[k][0] for k in keys])
    width = np.array([box[k][1] - box[k][0] for k in keys])
    chosen = np.flatnonzero(result.weights >= WEIGHT_MIN)
    u = ((np.stack([result.samples[k][chosen] for k in keys], 1) - lo) / width).astype(np.float32)
    pad = -len(u) % POSTERIOR_ROWS                 # whole batches, so that the call is compiled for few sizes
    u = np.concatenate([u, np.repeat(u[-1:], pad, 0)])
    words = np.array([seed >> 32, seed & 0xFFFFFFFF], np.uint32)
    with jax.enable_x64(False):
        phase, shift = _posterior_call(jnp.asarray(u), jnp.asarray(words), jnp.asarray(chart_array(coordinates, box)),
                                       tuple(likelihood.stage_arrays), _static(likelihood.stage_attributes))
    phase, shift = (np.asarray(x, float)[:len(chosen)] for x in (phase, shift))
    w = result.weights[chosen]
    phases = np.zeros(len(result.weights))
    shifts = np.full(len(result.weights), np.sum(w * shift) / np.sum(w))
    phases[chosen], shifts[chosen] = phase, shift
    result.samples["phase"] = phases
    result.samples["t_c"] = result.samples["t_c"] + shifts
