# Rung 1: GW150914

This page puts together the data, the likelihood, the prior and the sampler of the previous pages into the first rung,
and gives the result for GW150914. This is the unoptimised analysis against which every later rung is compared.

## Running an analysis

An analysis is set entirely by the event, the rung and the settings of the sampler. Everything else (the data, the
PSDs, the band, the reference frequency and the ranges of the prior) comes with the event, from the LVK analysis for an
event in the dataset, so the same command runs on any event in the dataset that the code supports. From the command
line,

```bash
gwsl run GW150914 --seeds 1 2 3 --out results
```

runs three seeds and writes each to `results/<event>/<waveform>/<rung>/seed<N>/`, e.g.
`results/GW150914_095045/IMRPhenomD/rung1/seed1/`. The same can be done from Python:

```python
from gwsl.run import analyse, save

result, info = analyse("GW150914", seed=1)
save(result, info, "results")
```

Each run is saved as two files. `result.json` holds the evidence and its error, the number of iterations, the
effective sample size, the times, the settings of the sampler, and what was run (the event, waveform, rung, where the
data came from, version and commit of the code, and the device). `samples.npz` holds the dead points, in the sampled
coordinates and in the physical parameters, together with their posterior weights.

At present there is only the first rung (`--rung 1`, the default), and the later rungs will be added to the same
command. To analyse data that are not in the dataset, e.g. simulated data, we write them to a folder with the same
layout as an event in the dataset (see [The data](data.md)) and pass the folder in place of the name,

```bash
gwsl run path/to/event --out results
```

and from Python, an `Event` built in memory can be passed directly, which avoids writing anything to disk.

The likelihood and the prior can also be built without running the sampler, e.g. to evaluate them at a few points:

```python
from gwsl.run import setup

event, log_likelihood, prior = setup("GW150914")
```

## GW150914

We ran three seeds on an NVIDIA RTX 4500 Ada, with the settings of the first rung (2000 live points, 200 deleted per
iteration and 10 slice steps per dimension):

| Seed | $\ln Z$ | Iterations | Sampling [s] | Compilation [s] | Effective sample size |
|------|---------|------------|--------------|-----------------|-----------------------|
| 1    | $261.71 \pm 0.12$ | 328 | 2787 | 16.6 | 13 069 |
| 2    | $261.70 \pm 0.12$ | 328 | 2787 | 15.7 | 13 289 |
| 3    | $261.52 \pm 0.13$ | 330 | 2798 | 15.8 | 13 342 |

The three evidences agree within their errors, and each run takes about 47 minutes, i.e. about 8.5 s per iteration.
Loading the data and building the likelihood takes about a second. The posteriors of the three seeds are
indistinguishable, with, e.g., a detector-frame chirp mass of $30.2^{+1.5}_{-1.4}$ solar masses and a mass ratio of
$0.84^{+0.15}_{-0.20}$ (medians and 90% intervals).

The LVK analysis held in the dataset uses IMRPhenomXPHM, which includes precession and higher modes, so we do not expect
exact agreement with it. Even so, the chirp mass ($30.4$ for the LVK), the mass ratio ($0.85$) and the effective spin
($-0.07$ here, $-0.06$ for the LVK) are close. The largest difference is in the luminosity distance, with a median of
406 Mpc here and 463 Mpc for the LVK, which is where we would expect the higher modes to matter most, since they help to
separate the distance from the inclination.

This rung is slow, and deliberately so. The rest of the ladder is about making it fast whilst keeping the posterior and
the evidence the same.
