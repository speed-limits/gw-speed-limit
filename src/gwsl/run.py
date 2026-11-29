"""Running the analysis of an event, and saving the result.

An analysis is fully set by the event, the rung and the settings of the sampler: everything else (the data, the PSDs,
the band, the prior) comes with the event, from the LVK analysis for an event in the dataset. At present there is a
single rung, IMRPhenomD with the uncompressed likelihood.
"""
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

import jax
import jax.extend
import numpy as np

from . import __version__
from .data import DATASET, REVISION, Event, frequency_domain, load_event, read_event
from .detectors import sidereal_time
from .likelihood import phase_marginalised_likelihood
from .prior import Prior, lvk_bounds
from .sampler import nested_sampling

WAVEFORM = "IMRPhenomD"
RUNG = "rung1"


def get_event(event, revision=REVISION):
    """An event from its name in the dataset, from a local folder with the same layout, or an ``Event`` as it is.

    Returns:
        The ``gwsl.data.Event``, and a record of where its data came from.
    """
    if isinstance(event, Event):
        return event, {"data": "in memory"}
    if Path(event).is_dir():
        return read_event(event), {"data": str(Path(event).resolve())}
    return load_event(event, revision), {"data": DATASET, "revision": revision}


def setup(event, revision=REVISION):
    """Get an event and build its likelihood and prior.

    Args:
        event: the name of an event in the dataset, a local folder with the layout of an event in the dataset, or a
            ``gwsl.data.Event``.
        revision: the revision of the dataset, if the event is read from it.

    Returns:
        The event (a ``gwsl.data.Event``), the log likelihood and the prior (a ``gwsl.prior.Prior``).
    """
    event, _ = get_event(event, revision)
    s = event.settings
    log_likelihood = phase_marginalised_likelihood(frequency_domain(event), event.detectors, s["trigger_time"], s["f_ref"])
    prior = Prior(lvk_bounds(event.priors, s["trigger_time"]), event.detectors, sidereal_time(s["trigger_time"]))
    return event, log_likelihood, prior


def analyse(event, seed=1, revision=REVISION, log=print, **settings):
    """Analyse an event.

    Args:
        event: the name of an event in the dataset, short (``GW150914``) or full (``GW150914_095045``), a local folder
            with the layout of an event in the dataset, or a ``gwsl.data.Event``.
        seed: the random seed of the sampler.
        revision: the revision of the dataset, if the event is read from it.
        log: a function to report progress, or None.
        **settings: settings of the sampler, which override the defaults of ``gwsl.sampler.nested_sampling``.

    Returns:
        The ``gwsl.sampler.Result``, and a dictionary that records what was run: the event, waveform, rung, where the
        data came from, version of the code, hardware (see ``hardware``), and the time taken to load the data and
        build the likelihood.
    """
    t0 = time.perf_counter()
    event, source = get_event(event, revision)
    event, log_likelihood, prior = setup(event)
    time_setup = time.perf_counter() - t0
    result = nested_sampling(log_likelihood, prior, seed=seed, log=log, **settings)
    info = {"event": event.name, "waveform": WAVEFORM, "rung": RUNG, **source,
            "version": __version__, "commit": _commit(), "hardware": hardware(), "time_setup": time_setup}
    return result, info


def hardware():
    """The hardware the analysis runs on.

    Returns:
        A dictionary with the platform (``cpu`` or ``gpu``), the name of the chip (e.g. ``NVIDIA RTX 4500 Ada
        Generation``), the number of CPU threads available, the versions of JAX and of the platform, and a short
        ``label`` (e.g. ``rtx-4500-ada``, or ``intel-core-i9-14900k-16t`` on a CPU with 16 threads) under which the
        results are saved.
    """
    device = jax.devices()[0]
    threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if device.platform == "cpu":
        name = _cpu_name()
        label = f"{_slug(name)}-{threads}t"
    else:
        name = device.device_kind
        label = _slug(name)
    backend = jax.extend.backend.get_backend()
    return {"platform": "cpu" if device.platform == "cpu" else "gpu", "name": name, "label": label, "threads": threads,
            "jax": jax.__version__, "platform_version": backend.platform_version.splitlines()[-1]}


def folder(out, event, seed, waveform=WAVEFORM, rung=RUNG, label=None):
    """The folder of one run: ``<out>/<event>/<waveform>/<rung>/<hardware label>/seed<seed>``."""
    return Path(out) / event / waveform / rung / (label or hardware()["label"]) / f"seed{seed}"


def save(result, info, out):
    """Write ``result.json`` (the evidence, timings, settings and ``info``) and ``samples.npz`` (the dead points and
    their posterior weights) to the folder of the run under ``out`` (see ``folder``), and return the folder."""
    path = folder(out, info["event"], result.settings["seed"], info["waveform"], info["rung"], info["hardware"]["label"])
    path.mkdir(parents=True, exist_ok=True)
    summary = {**info, "log_evidence": result.log_evidence, "log_evidence_error": result.log_evidence_error,
               "n_iterations": result.n_iterations, "ess": float(result.ess), "time_sampling": result.time_sampling,
               "time_compile": result.time_compile, "settings": result.settings}
    (path / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez(path / "samples.npz", weights=result.weights, **result.samples)
    return path


def _cpu_name():
    """The model name of the CPU, from ``/proc/cpuinfo`` on Linux."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _slug(name):
    """A short label for a chip, e.g. ``NVIDIA RTX 4500 Ada Generation`` -> ``rtx-4500-ada``."""
    name = re.sub(r"\((r|tm)\)|\bnvidia\b|\bgeneration\b|\bprocessor\b|\bcpu @.*", "", name.lower())
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-")


def _commit():
    """The git commit of the code, with ``-dirty`` if it has uncommitted changes, or None outside a checkout."""
    root = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True,
                               text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit.strip() + ("-dirty" if dirty.strip() else "")
