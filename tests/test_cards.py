import csv

import numpy as np

from gwsl.cards import PARAMETERS, build, jsd
from gwsl.run import save
from gwsl.sampler import Result


def write_run(root, seed, chip, label, rng):
    samples = {k: rng.normal(size=500) for k in PARAMETERS}
    settings = {"n_live": 100, "n_delete": 10, "n_inner_per_dim": 1, "seed": seed, "stop": -3.0}
    result = Result(samples, np.full(500, 1 / 500), 261.7 + 0.1 * seed, 0.1, 50, 100.0 * seed, 2.0, settings)
    analysis = {"detectors": ["H1", "L1"], "trigger_time": 1126259462.391, "duration": 4.0,
                "post_trigger_duration": 2.0, "f_min": {"H1": 20.0, "L1": 20.0}, "f_max": {"H1": 896.0, "L1": 896.0},
                "tukey_roll_off": 0.4, "f_ref": 20.0,
                "prior": {"M_c": [21.4, 42.0], "q_min": 0.05, "a_max": 0.99, "d_L": [10.0, 10000.0], "t_c": [-0.1, 0.1]}}
    info = {"event": "GW150914_095045", "waveform": "IMRPhenomD", "rung": "rung1", "data": {"source": "in memory"},
            "analysis": analysis, "code": {"commit": "0123456789abcdef"},
            "hardware": {"name": chip, "label": label}, "finished": "2026-11-29T01:45:37+00:00"}
    save(result, info, root)


def test_the_cards_put_every_run_of_a_setup_together(tmp_path):
    rng = np.random.default_rng(0)
    for seed in (1, 2):
        write_run(tmp_path, seed, "NVIDIA RTX 4500 Ada Generation", "rtx-4500-ada", rng)
    write_run(tmp_path, 1, "NVIDIA A100-SXM4-80GB", "a100-sxm4-80gb", rng)
    build(tmp_path, "speed-limits/test", log=lambda m: None)
    card = (tmp_path / "GW150914_095045" / "IMRPhenomD" / "rung1" / "README.md").read_text()
    assert card.count("| NVIDIA ") == 3 and "[2](rtx-4500-ada/seed2)" in card and "[1](a100-sxm4-80gb/seed1)" in card
    assert (tmp_path / "GW150914_095045" / "IMRPhenomD" / "rung1" / "plots" / "runs.png").exists()
    assert (tmp_path / "GW150914_095045" / "IMRPhenomD" / "rung1" / "plots" / "posterior.png").exists()
    assert "[rung 1](IMRPhenomD/rung1)" in (tmp_path / "GW150914_095045" / "README.md").read_text()
    with open(tmp_path / "runs.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["hardware"], r["seed"]) for r in rows] == [("a100-sxm4-80gb", "1"), ("rtx-4500-ada", "1"),
                                                          ("rtx-4500-ada", "2")]
    assert "configs:" in (tmp_path / "README.md").read_text()


def test_the_jensen_shannon_divergence_is_small_for_the_same_distribution_and_one_bit_for_disjoint_ones():
    rng = np.random.default_rng(1)
    assert jsd(rng.normal(size=5000), rng.normal(size=5000)) < 0.005
    assert jsd(rng.normal(size=5000), 100 + rng.normal(size=5000)) > 0.99
