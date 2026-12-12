"""Check the host-side CUDA event tables without a GPU."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from gwsl.data import Event, frequency_domain
from gwsl.kernels.cuda_aligned import Aligned
from gwsl.kernels.exact import exact_precessing_likelihood
from gwsl.kernels.seobnr_tables import prepare, prepare_arrays


def event():
    trigger = 1126259462.0
    detectors = ["H1", "L1"]
    priors = {"chirp_mass": "UniformInComponentsChirpMass(minimum=25, maximum=35)",
              "mass_ratio": "UniformInComponentsMassRatio(minimum=0.2, maximum=1.0)",
              "a_1": "Uniform(minimum=0, maximum=0.99)", "a_2": "Uniform(minimum=0, maximum=0.99)",
              "luminosity_distance": "PowerLaw(alpha=2, minimum=100, maximum=2000)",
              "geocent_time": f"Uniform(minimum={trigger - 0.1}, maximum={trigger + 0.1})"}
    for det in detectors:
        for k, f in enumerate(np.geomspace(20, 448, 10)):
            priors[f"recalib_{det}_frequency_{k}"] = f"DeltaFunction(peak={f})"
            priors[f"recalib_{det}_amplitude_{k}"] = "Gaussian(mu=0, sigma=0.01)"
            priors[f"recalib_{det}_phase_{k}"] = "Gaussian(mu=0, sigma=0.01)"
    settings = {"trigger_time": trigger, "duration": 8, "post_trigger_duration": 2, "f_ref": 20,
                "waveform_f_min": 13.33, "tukey_roll_off": 1, "f_min": dict.fromkeys(detectors, 20),
                "f_max": dict.fromkeys(detectors, 448)}
    rng = np.random.default_rng(7)
    strain = {d: (rng.normal(0, 1e-22, 8192), trigger - 6, 1024) for d in detectors}
    psd = {d: (np.array([0, 512]), np.full(2, 1e-46)) for d in detectors}
    return Event("simulation", detectors, strain, psd, settings, priors, {"simulated": True})


def test_event_and_frequency_replay_use_the_same_tables():
    source = event()
    tables = prepare(source)
    fd = frequency_domain(source)
    full = np.arange(4097) / 8
    arrays = {"f": full, "trigger": source.settings["trigger_time"], "t_start": fd.t_start, "f_ref": 20,
              "f_wave": 13.33, "priors": json.dumps(source.priors)}
    for det in source.detectors:
        arrays["d_" + det] = np.pad(fd.data[det], (160, 512))
        arrays["psd_" + det] = np.pad(fd.psd[det], (160, 512))
    replay = prepare_arrays(arrays)
    assert tables["n_bins"] == 3425 and tables["first_bin"] == 160
    assert tables["doubles"].dtype == np.float64 and tables["floats"].dtype == np.float32
    for key in ("chart_aligned", "chart_eob", "doubles", "floats", "geometry", "mirrors"):
        np.testing.assert_array_equal(tables[key], replay[key])
    arrays["psd_H1"][160] = 0.0
    with pytest.raises(ValueError, match="positive finite PSD"):
        prepare_arrays(arrays)


def test_unsupported_band_is_rejected():
    source = event()
    source.settings["f_max"] = dict.fromkeys(source.detectors, 450)
    with pytest.raises(ValueError, match="448 Hz"):
        prepare(source)


def test_aligned_search_skips_zero_power_templates(monkeypatch):
    """A template that ends below the band cannot win the matched filter."""
    monkeypatch.setattr("gwsl.kernels.cuda_aligned._qnm", lambda: (None, None))
    source = event()
    source.priors["chirp_mass"] = "UniformInComponentsChirpMass(minimum=25.0000001, maximum=35)"
    tables = prepare(source)
    model = Aligned(Mock(), tables)

    def templates(bank):
        amplitude = np.zeros((len(bank), len(model.f)))
        amplitude[1] = 1e-22
        return amplitude, np.zeros_like(amplitude)

    monkeypatch.setattr(model, "templates", templates)
    with np.errstate(invalid="raise", divide="raise"):
        point, arrivals, trigger = model.search()
        assert np.isfinite(trigger["snr"]) and trigger["snr"] > 0
        # The first template starts at the lower limit in the compiled chart.
        assert tables["bounds"].M_c[0] > 25
        np.testing.assert_array_equal(point, [25, 1, 0.15, 0.15])
        assert np.all(np.isfinite(arrivals))
        monkeypatch.setattr(model, "templates", lambda bank: np.zeros((2, len(bank), len(model.f))))
        with pytest.raises(ValueError, match="no valid template"):
            model.search()


def test_exact_precessing_kernel_declines_seobnr():
    assert exact_precessing_likelihood(None, None, None, None, None, waveform="SEOBNRv5PHM") is None
