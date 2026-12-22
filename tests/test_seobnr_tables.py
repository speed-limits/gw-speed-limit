"""Check the host-side CUDA event tables without a GPU."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from gwsl.data import Event, frequency_domain
from gwsl.kernels.cuda_aligned import Aligned
from gwsl.kernels.exact import exact_precessing_likelihood
from gwsl.kernels.seobnr_tables import prepare, prepare_arrays


def event(detectors=("H1", "L1")):
    trigger = 1126259462.0
    detectors = list(detectors)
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


@pytest.mark.parametrize("network", [("L1",), ("H1", "L1"), ("L1", "V1"), ("H1", "L1", "V1")])
def test_event_and_frequency_replay_use_the_same_tables(network):
    source = event(network)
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
    assert tables["geometry"].shape == (len(network), 13)
    assert set(tables["calibration"]) == set(network)
    assert np.all(tables["chart_eob"][-3:][: len(network)] > 0)
    arrays["psd_" + network[-1]][160] = 0.0
    with pytest.raises(ValueError, match="positive PSD"):
        prepare_arrays(arrays)


def test_another_segment_and_band():
    """A segment of 4 s to 896 Hz is 8192 samples too: the tables have its own bins."""
    source = event()
    trigger = source.settings["trigger_time"]
    source.settings.update(duration=4, f_max=dict.fromkeys(source.detectors, 896))
    source.strain = {d: (np.random.default_rng(7).normal(0, 1e-22, 8192), trigger - 2, 2048) for d in source.detectors}
    source.psd = {d: (np.array([0, 1024]), np.full(2, 1e-46)) for d in source.detectors}
    for det in source.detectors:
        for k, f in enumerate(np.geomspace(20, 896, 10)):
            source.priors[f"recalib_{det}_frequency_{k}"] = f"DeltaFunction(peak={f})"
    tables = prepare(source)
    assert tables["fd"].df == 0.25 and tables["first_bin"] == 80 and tables["n_bins"] == 3505


def test_a_detector_with_its_own_band_and_nodes():
    """A detector whose band starts higher has its own calibration nodes, and no weight below its band."""
    from gwsl.kernels.seobnr_tables import N_NODES, header_size
    from gwsl.kernels.seobnr_time_bins import event_arrays

    source = event()
    source.settings["f_min"]["H1"] = 40
    for k, f in enumerate(np.geomspace(40, 448, 10)):
        source.priors[f"recalib_H1_frequency_{k}"] = f"DeltaFunction(peak={f})"
    tables = prepare(source)
    nd, nf = 2, tables["n_bins"]
    assert tables["doubles"].size == header_size(nd) + 7 * nd * nf and tables["first_bin"] == 160
    E = event_arrays(tables)
    below = E["f"] < 40
    assert not E["weight"][0][below].any() and E["weight"][0][~below].all() and E["weight"][1].all()
    # the intervals of H1 start at 40 Hz (its bins below are in the first, at the place 0); those of L1 at 20 Hz
    first = [[band.start for band in bands] for bands in E["bands"]]
    assert first[0][1] > first[1][1] and first[0][0] == first[1][0] == 0
    assert not E["place"][0][below].any() and E["place"][1][1:8].all()
    assert E["samples"] == 8192 and len(E["bands"][0]) == N_NODES - 1


def test_the_samples_of_the_segment_are_the_analysis_own():
    """The waveform is made at the sampling frequency of the analysis of the event, where the event has it."""
    source = event()
    assert round(1 / (prepare(source)["doubles"][5] * 0.125)) == 8192
    source.settings["sampling_frequency"] = 2048.0
    assert round(1 / (prepare(source)["doubles"][5] * 0.125)) == 16384
    assert round(1 / (prepare(source, samples=32768)["doubles"][5] * 0.125)) == 32768
    with pytest.raises(NotImplementedError, match="power of two"):
        prepare(source, samples=12000)


def test_a_segment_holds_its_band():
    """A band over the Nyquist frequency of 8192 samples takes a segment of more; fewer than the band needs are
    refused."""
    source = event()
    trigger = source.settings["trigger_time"]
    source.settings["f_max"] = dict.fromkeys(source.detectors, 600)      # 8 s of 8192 samples reach 512 Hz
    source.strain = {d: (np.random.default_rng(7).normal(0, 1e-22, 16384), trigger - 6, 2048) for d in source.detectors}
    source.psd = {d: (np.array([0, 1024]), np.full(2, 1e-46)) for d in source.detectors}
    for det in source.detectors:
        for k, f in enumerate(np.geomspace(20, 600, 10)):
            source.priors[f"recalib_{det}_frequency_{k}"] = f"DeltaFunction(peak={f})"
    assert round(1 / (prepare(source)["doubles"][5] * 0.125)) == 16384
    with pytest.raises(NotImplementedError, match="Nyquist"):
        prepare(source, samples=8192)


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


def test_symmetric_setting_only_changes_the_mode_flag():
    source = event()
    default = prepare(source)
    source.settings["antisymmetric"] = False
    symmetric = prepare(source)
    assert default["doubles"][7] == 0 and symmetric["doubles"][7] == 1
    np.testing.assert_array_equal(np.flatnonzero(default["doubles"] != symmetric["doubles"]), [7])
    for key in ("chart_aligned", "chart_eob", "floats", "geometry", "mirrors"):
        np.testing.assert_array_equal(default[key], symmetric[key])
    source.settings["antisymmetric"] = "False"
    with pytest.raises(TypeError, match="boolean"):
        prepare(source)

def test_third_detector_data_enter_the_likelihood_tables():
    source = event(("H1", "L1", "V1"))
    baseline = prepare(source)
    strain, t0, rate = source.strain["V1"]
    source.strain["V1"] = (-strain, t0, rate)
    changed = prepare(source)
    n = baseline["n_bins"]
    a, b = [e["floats"][: 6 * n].view(np.complex64).reshape(3, n) for e in (baseline, changed)]
    np.testing.assert_array_equal(a[:2], b[:2])
    np.testing.assert_array_equal(a[2], -b[2])
    assert np.linalg.norm(a[2]) > 0
    assert np.all(baseline["floats"][6 * n : 9 * n] > 0)


def test_reference_rejects_wrong_detector_count_before_calling_cuda():
    from gwsl.kernels.seobnr import EOB

    data = prepare(event(("H1", "L1", "V1")))
    model = EOB(None, data["doubles"], data["floats"], data["n_bins"], data["first_bin"], n_detectors=2)
    with pytest.raises(ValueError, match="network sizes"):
        model.reference(np.ones((1, 14)))


def test_mode_times_follow_the_precession():
    from gwsl.kernels.seobnr_time_bins import MODE_TIMES, mode_times

    assert len(mode_times(8190.0)) == 18  # the attachment, sixteen to 6500 samples, one more to the reach
    angle = lambda t: 15.0 * (np.minimum(np.asarray(t, float), 60000.0) / 60000.0) ** 0.375
    times = -mode_times(65534.0, angle, 0.7)
    assert np.all(np.diff(times) > 0) and np.diff(angle(times[1:])).max() <= 0.7 + 1e-9
    assert len(mode_times(65534.0, angle, 0.01)) <= MODE_TIMES  # the turn gives way to the most times


def test_a_light_binary_has_more_spin_steps():
    from gwsl.kernels.seobnr_time_bins import spin_steps_of

    assert spin_steps_of(60.0, 20.0) == (12, 16)
    assert spin_steps_of(19.2, 20.0) == (22, 30)
    assert spin_steps_of(2.0, 20.0) == (48, 64)


def test_members_by_chirp_mass_span_the_chirp_masses():
    from types import SimpleNamespace

    from gwsl.kernels.seobnr_time_bins import member_range, member_stretch

    point, bounds = np.array([30.0, 20.0]), SimpleNamespace(M_c=(8.0, 9.0), q_min=0.05)
    chirp = (30.0 * 20.0) ** 0.6 / 50.0**0.2
    first, ratio, count = member_range(bounds, point, 1.03, 0.6)
    assert first <= 8.0 / chirp and first * ratio ** (count - 1) >= 9.0 / chirp and count <= 6
    assert member_range(bounds, point, 1.03, 0.0)[2] > 30  # by total mass: out to the most unequal masses
    np.testing.assert_allclose(member_stretch(15.0, 10.0, point, 0.6), 0.5)


def test_the_mass_that_a_posterior_holds_tightest():
    from gwsl.kernels.seobnr_edges import tightest_mass_power

    rng = np.random.default_rng(1)
    q = rng.uniform(0.3, 1.0, 2000)
    nu, flat = q / (1 + q) ** 2, np.zeros(2000)
    for power in (0.6, 0.25, 0.0):  # (total mass) nu^power held to two parts in a thousand
        total = 20.0 * nu**-power * np.exp(0.002 * rng.standard_normal(2000))
        rows = np.column_stack([total / (1 + q), total * q / (1 + q)])
        np.testing.assert_allclose(tightest_mass_power(rows, flat), power, atol=0.02)
    equal = np.column_stack([np.full(8, 30.0), np.full(8, 30.0)])
    assert tightest_mass_power(equal, np.zeros(8)) == 0.6  # (no spread of the mass ratio: any power)
