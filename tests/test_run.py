import json

import numpy as np

from gwsl.run import folder, save
from gwsl.sampler import Result


def test_save_writes_the_summary_and_samples_in_the_folder_of_the_run(tmp_path):
    samples = {"M_c": np.array([30.0, 31.0]), "q": np.array([0.8, 0.9])}
    settings = {"n_live": 2, "n_delete": 1, "n_inner_per_dim": 1, "seed": 3, "stop": -3.0}
    result = Result(samples, np.array([0.25, 0.75]), 261.7, 0.1, 5, 12.0, 1.5, settings)
    info = {"event": "GW150914_095045", "waveform": "IMRPhenomD", "rung": "rung1"}
    path = save(result, info, tmp_path)
    assert path == folder(tmp_path, "GW150914_095045", 3) == tmp_path / "GW150914_095045" / "IMRPhenomD" / "rung1" / "seed3"
    summary = json.loads((path / "result.json").read_text())
    assert summary["log_evidence"] == 261.7 and summary["settings"]["seed"] == 3 and summary["ess"] == 1 / 0.625
    with np.load(path / "samples.npz") as z:
        assert np.array_equal(z["weights"], result.weights) and np.array_equal(z["M_c"], samples["M_c"])
