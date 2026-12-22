"""The exact likelihood of the refits of the fiducial on the CPU, in double precision (``likelihood/exact.h``)."""
import ctypes
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..calibration import SHIFT_MAX as CALIBRATION_SHIFT_MAX
from .aligned import WAVEFORMS
from .library import available, library
from .precessing import SPINTAYLOR_END, SPINTAYLOR_TOLERANCE


def _pointer(a):
    return a.ctypes.data_as(ctypes.c_void_p)       # keeps the array alive


def _tables(fd, detectors, trigger_time, f_ref, calibration):
    """The arguments that the two exact likelihoods share, as the entry points of ``exact.h`` take them: the
    frequencies, the calibrated data and its weights, the spline basis, the geometry of the detectors and the prior
    variances, then df, f_ref, the trigger time in the data, the sidereal time and the bound of the calibration."""
    from ..calibration import calibrated, spline_basis, variances
    from ..detectors import detector, sidereal_time

    fd = calibrated(fd, calibration)
    f = np.ascontiguousarray(fd.f, float)
    weight = np.stack([4 * fd.df / np.asarray(fd.psd[d], float) for d in detectors])
    data = np.stack([np.conj(np.asarray(fd.data[d])) * w for d, w in zip(detectors, weight, strict=True)])
    data = np.ascontiguousarray(np.stack([data.real, data.imag], axis=-1))
    basis = np.ascontiguousarray(np.stack([spline_basis(fd.f, calibration[d]["f"]) for d in detectors]), float)
    geometry = np.ascontiguousarray(np.stack([np.concatenate([detector(d).tensor.ravel(), detector(d).vertex])
                                              for d in detectors]), float)
    sigma2 = np.ascontiguousarray(variances(calibration, detectors), float)
    return (ctypes.c_int(len(f)), ctypes.c_int(len(detectors)), ctypes.c_int(EXACT_NODES), _pointer(f),
            _pointer(data), _pointer(weight), _pointer(basis), _pointer(geometry), _pointer(sigma2),
            ctypes.c_double(fd.df), ctypes.c_double(f_ref), ctypes.c_double(trigger_time - fd.t_start),
            ctypes.c_double(sidereal_time(trigger_time)), ctypes.c_double(CALIBRATION_SHIFT_MAX))


def exact_likelihood(fd, detectors, trigger_time, f_ref, calibration, waveform="IMRPhenomD"):
    """The likelihood of ``gwsl.likelihood.calibrated_likelihood`` (with the same arguments) on the CPU in double
    precision (``exact.h``), for the refits of the fiducial: a function of a dict of arrays of the parameters of the
    candidates that returns their log likelihoods (a NumPy array). None where the kernel has not been built or the
    calibration splines do not have the number of nodes of the kernel."""
    from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD_QNMdata import QNMData_fdamp, QNMData_fRD

    if waveform not in WAVEFORMS or not available("cpu"):
        return None
    if any(len(calibration[d]["f"]) != EXACT_NODES for d in detectors):
        return None
    qnm = [np.ascontiguousarray(q, np.float32) for q in (QNMData_fRD, QNMData_fdamp)]
    keys = EXACT_KEYS[waveform]
    entry = ctypes.cdll.LoadLibrary(str(library("cpu"))).gwsl_exact_log_likelihood
    entry.restype = ctypes.c_int
    fixed = (*_tables(fd, detectors, trigger_time, f_ref, calibration), _pointer(qnm[0]), _pointer(qnm[1]),
             ctypes.c_int(len(qnm[0])), ctypes.c_int(waveform == "IMRPhenomD_NRTidalv2"))

    def log_likelihood(p):
        candidates = np.ascontiguousarray(np.stack([np.asarray(p[k], float) for k in keys], axis=-1))
        out = np.empty(len(candidates))
        status = entry(*fixed, ctypes.c_int(len(candidates)), ctypes.c_int(len(keys)), _pointer(candidates),
                       _pointer(out))
        if status != 0:
            raise RuntimeError("the exact likelihood kernel failed")
        return out

    return log_likelihood


EXACT_NODES = 10
EXACT_KEYS = {"IMRPhenomD": ["M_c", "q", "chi_1", "chi_2", "d_L", "iota", "ra", "dec", "psi", "t_c"],
              "IMRPhenomD_NRTidalv2": ["M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2", "d_L", "iota", "ra",
                                       "dec", "psi", "t_c"]}


@partial(jax.jit, static_argnames="f_ref")
def _source(p, f_ref):
    """m_1, m_2, the spins in LAL's frame and iota of each candidate, compiled once for each f_ref."""
    from ..prior import component_masses, lal_frame_spins

    iota, chi_1, chi_2 = jax.vmap(lambda q: lal_frame_spins(q, f_ref))(p)
    m_1, m_2 = component_masses(p["M_c"], p["q"])
    return jnp.concatenate([m_1[:, None], m_2[:, None], chi_1, chi_2, iota[:, None]], axis=1)


EXACT_PRUNE = 50.0      # the calibration term of the exact likelihood at the phases within this of the largest ln L


def exact_precessing_likelihood(fd, detectors, trigger_time, f_ref, calibration, waveform="IMRPhenomXPHM",
                                prune=EXACT_PRUNE, f_min=None, spintaylor_end="root"):
    """The likelihood of ``gwsl.likelihood.precessing_likelihood`` with the calibration marginal (the same arguments)
    on the CPU in double precision (``exact.h``), for the refits of the fiducial: the waveform at every frequency of
    the data, with the SpinTaylor angles for ``IMRPhenomXPHM-SpinTaylor`` (or ``IMRPhenomXPHM_SpinTaylor``) and the end
    of their inspiral angles of ``spintaylor_end`` (``gwsl.kernels.SPINTAYLOR_END``), the calibration term at the
    phases within ``prune`` of the largest ln L. A function of a dict of arrays of the
    parameters of ``gwsl.likelihood.precessing_likelihood`` that returns their log likelihoods (a NumPy array); None
    where the kernel has not been built or the calibration splines do not have the number of nodes of the kernel."""
    from ..likelihood import N_PHASE

    if waveform == "SEOBNRv5PHM":  # This CPU kernel would use the SpinTaylor angles.
        return None
    if not available("cpu") or any(len(calibration[d]["f"]) != EXACT_NODES for d in detectors):
        return None
    f_lo, f_top = float(fd.f[0] if f_min is None else f_min), float(fd.f[-1])     # f_min: where the waveform starts
    settings = np.asarray([f_lo, fd.df, f_top, SPINTAYLOR_TOLERANCE, SPINTAYLOR_END[spintaylor_end]], float)
    entry = ctypes.cdll.LoadLibrary(str(library("cpu"))).gwsl_exact_precessing_log_likelihood
    entry.restype = ctypes.c_int
    fixed = (*_tables(fd, detectors, trigger_time, f_ref, calibration), ctypes.c_int(waveform != "IMRPhenomXPHM"),
             _pointer(settings), ctypes.c_int(N_PHASE), ctypes.c_double(prune))

    def log_likelihood(p):
        keys = ("M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "theta_jn")
        frame = np.asarray(_source({k: jnp.asarray(np.asarray(p[k], float)) for k in keys}, float(f_ref)), float)
        extrinsic = np.stack([np.asarray(p[k], float) for k in ("d_L", "ra", "dec", "psi", "t_c")], axis=1)
        candidates = np.ascontiguousarray(np.concatenate([frame, extrinsic], axis=1))
        out = np.empty(len(candidates))
        if entry(*fixed, ctypes.c_int(len(candidates)), _pointer(candidates), _pointer(out)) != 0:
            raise RuntimeError("the exact likelihood kernel failed")
        return out

    return log_likelihood
