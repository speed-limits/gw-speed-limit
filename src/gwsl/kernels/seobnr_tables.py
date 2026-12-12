"""Build the filter and data tables for the SEOBNRv5PHM likelihood on the host."""

import json

import numpy as np
from scipy.signal import lfilter

from ..calibration import _node_matrix, calibrated, calibration_prior, event_calibration, within_nodes
from ..coordinates import SamplingCoordinates, network_weights
from ..data import FrequencyData, frequency_domain, waveform_f_min
from ..detectors import OMEGA_EARTH, detector, sidereal_time
from ..prior import PrecessingPrior, Prior, lvk_bounds
from .sampling import chart_array

DETECTORS = ("H1", "L1")
F_MIN, F_MAX, DF = 20.0, 448.0, 0.125
SAMPLES = 8192             # the samples of the segment (kSampCap)
N_DETECTORS, N_NODES = len(DETECTORS), 10
STRAIN_SCALE = 2.0 ** 70   # the factor of the strain in the single-precision sums (kStrainScale)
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


def _geometry(detectors):
    return np.stack([np.r_[d.tensor.ravel(), d.vertex, 0.0] for d in map(detector, detectors)])


def event_tables(fd, detectors, trigger_time, f_ref, calibration, f_min=None, antisymmetric=True):
    """Pack the SEOBNR header, calibrated data and frequency weights for the CUDA likelihood."""
    if len(detectors) != N_DETECTORS:
        raise NotImplementedError(f"the kernels of SEOBNRv5PHM are built for {N_DETECTORS} detectors")
    nodes = [np.asarray(calibration[det]["f"], float) for det in detectors]
    if any(len(n) != N_NODES for n in nodes) or not np.allclose(nodes[0], nodes[1], rtol=1e-9, atol=0):
        raise NotImplementedError(f"the kernels of SEOBNRv5PHM are built for the same {N_NODES} calibration nodes in "
                                  "both detectors")
    f, df = np.asarray(fd.f, float), float(fd.df)
    if f.ndim != 1 or len(f) < 2 or not np.isfinite(df) or df <= 0 or not np.isfinite(f).all() or f[0] <= 0:
        raise ValueError("expected a positive, finite frequency grid")
    n_bins, first_bin = len(f), round(float(f[0]) / df)
    if not np.allclose(f, (first_bin + np.arange(n_bins)) * df, rtol=0, atol=1e-6 * df):
        raise ValueError("the frequencies are not multiples of the frequency step")
    if first_bin + n_bins > SAMPLES // 2 + 1:
        raise NotImplementedError(f"the band reaches {f[-1]} Hz, above the Nyquist frequency of the {SAMPLES} samples "
                                  f"of the segment that the kernels of SEOBNRv5PHM are built for ({SAMPLES // 2 * df} Hz)")
    dt = 1.0 / (SAMPLES * df)
    f_min = float(f[0] if f_min is None else f_min)
    if not 0 < f_min <= f[0]:
        raise ValueError("the waveform must start at a positive frequency at or below the analysis band")

    # The CUDA kernels need the four spline coefficients and the first bin of each interval.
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
    geometry = _geometry(detectors)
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
    return np.ascontiguousarray(doubles, np.float64), np.ascontiguousarray(floats, np.float32), first_bin


def prepare(event, prior=None):
    """Prepare the aligned and SEOBNR stages from the same catalogue event and prior."""
    if sorted(event.detectors) != list(DETECTORS):
        raise ValueError("the SEOBNR stages require H1 and L1")
    fd = frequency_domain(event)
    return _prepare(fd, event.settings["trigger_time"], event.settings["f_ref"], waveform_f_min(event, fd),
                    event.priors, event_calibration(event), prior)


def prepare_arrays(arrays):
    """Build the tables from frequency data, including spectra saved for replay."""
    event = dict(arrays)
    priors = json.loads(str(event["priors"]))
    grid = np.asarray(event["f"], float)
    band = (grid >= F_MIN) & (grid <= F_MAX)
    if grid.ndim != 1 or not np.array_equal(grid[band], np.arange(F_MIN, F_MAX + DF, DF)):
        raise ValueError("the SEOBNR edge model requires 20 to 448 Hz at 0.125 Hz spacing")
    data, psd = {}, {}
    for det in DETECTORS:
        d, p = event["d_" + det], event["psd_" + det]
        if d.shape != grid.shape or p.shape != grid.shape:
            raise ValueError(f"{det} strain and PSD must match the frequency grid")
        data[det], psd[det] = d[band], p[band]
    fd = FrequencyData(grid[band], DF, data, psd, float(event["t_start"]))
    return _prepare(fd, float(event["trigger"]), float(event["f_ref"]), float(event["f_wave"]), priors,
                    calibration_prior(priors, DETECTORS))


def _prepare(fd, trigger, f_ref, f_wave, priors, calibration, prior=None):
    if fd.df != DF or not np.array_equal(fd.f, np.arange(F_MIN, F_MAX + DF, DF)):
        raise ValueError("the SEOBNR edge model requires 20 to 448 Hz at 0.125 Hz spacing")
    for det in DETECTORS:
        if not np.isfinite(fd.data[det]).all() or not np.all(np.isfinite(fd.psd[det]) & (fd.psd[det] > 0)):
            raise ValueError(f"{det} requires finite strain and positive finite PSD in the analysis band")
    doubles, floats, first = event_tables(fd, DETECTORS, trigger, f_ref, calibration, f_wave)
    bounds = lvk_bounds(priors, trigger) if prior is None else prior.bounds
    gmst = sidereal_time(trigger)
    weights = network_weights(fd, DETECTORS)
    if prior is None or prior.detectors != DETECTORS:
        prior = PrecessingPrior(bounds, DETECTORS, gmst)
    aligned = SamplingCoordinates(Prior(bounds, DETECTORS, gmst), weights, gmst)
    eob = SamplingCoordinates(prior, weights, gmst)
    box = eob.box(2000.0)
    box["tau"] = prior.box["t_det"]  # The attachment time has no linear-free shift.
    # The fixed sampler uses only independence and slice moves, so it has no mirror planes.
    return {"fd": fd, "calibration": calibration, "bounds": bounds, "trigger": trigger, "f_ref": f_ref,
            "chart_aligned": chart_array(aligned, aligned.box(2000.0)), "chart_eob": chart_array(eob, box),
            "mirrors": np.empty((0, 4), np.float32),
            "geometry": _geometry(DETECTORS), "gmst": gmst, "doubles": doubles, "floats": floats,
            "first_bin": first, "n_bins": len(fd.f)}
