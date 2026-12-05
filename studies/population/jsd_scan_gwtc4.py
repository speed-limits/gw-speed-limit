"""JSD (mbit) of each run against the published GWTC-4.0 hyperposterior: the median and largest over the 20
hyperparameters, for the runs given (the reference pair r3, r4 sets the floor).

    python jsd_scan_gwtc4.py r3 r4 s512_1 ...
"""
import sys

import numpy as np

from figures_gwtc4 import HERE, KEYS, draws, jsd

rng = np.random.default_rng(0)
lvk = dict(np.load(HERE / "lvk_posterior.npz"))
pub = {k: lvk[k][rng.choice(len(lvk["lamb"]), 4000)] for k in KEYS}
for name in sys.argv[1:]:
    d = draws(name, rng)
    j = np.array([jsd(d[k], pub[k], *np.percentile(np.concatenate([pub[k], d[k]]), [0.5, 99.5])) for k in KEYS])
    print(f"{name:9s} median {np.median(j):5.1f}  max {j.max():5.1f} ({KEYS[j.argmax()]})")
