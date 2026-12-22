# Run and check SEOBNRv5PHM

The [method guide](tb18.md) explains how the likelihood works. The commands below use the repository root as the working directory. They run synchronously. In Colab, keep each cell attached through completion and copy out its files before releasing the GPU.

## Build for an L4

Use Linux, Python 3.11, an NVIDIA driver, the CUDA toolkit with `nvcc`, CMake 3.24 or newer and a C++17 compiler with OpenMP. For the L4, compute capability 8.9 corresponds to `CUDAARCHS=89`. This example uses the package’s CUDA 12 extra.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
export CUDAARCHS=89 GWSL_CUDA=ON CMAKE_BUILD_PARALLEL_LEVEL=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m pip install '.[cuda,cards]' pytest
python -m pytest -q tests/test_seobnr_tables.py tests/test_seobnr_weights.py
python -m pytest -q -rs tests/test_seobnr.py -k time_bins
```

Confirm the last test **passes**. It skips when the CUDA driver, GPU or SEOBNR library is missing. Reinstall after editing compiled code. The catalogue’s Colab environment used the CUDA 13 JAX plugin with JAX 0.10.2 and compiled the standalone EOB kernels with NVCC 12.9. The package also includes a lock file for `uv` users.

## Prepare the inputs

Use a local directory for each event in the [gwsl event format](data.md). The runner reads these files.

- `event.json` supplies the full event name and paths to the detector strain, PSDs and calibration envelopes.
- `lvk_metadata.json` supplies the analysis settings and priors. Verify the detector list, reference frequency, waveform start frequency, time segment, taper and frequency bounds before running.
- Each detector’s strain archive holds `strain`, `gps_start` and `sample_rate`. The PSD files contain frequency and one-sided power spectral density.

Check the actual input against [the 63-event list](https://github.com/Idg772/seobnrv5phm-time-binning/blob/main/catalogue/events.csv). The runner reads the settings from the event folder. It does not silently replace them with the table. Set `settings.antisymmetric` explicitly to a JSON boolean. Omitting the key enables antisymmetric modes. The two bands used here are 20–448 Hz at 1,024 samples/s and 20–1,792 Hz at 4,096 samples/s. The catalogue excluded eight events requiring unavailable glitch-subtracted strain.

The LVK **reference** is the `C00:SEOBNRv5PHM` analysis for the same event. The GWTC-5.0 RIFT comparisons use symmetric modes. The public configurations requested mode asymmetries, but [GWTC-6 §3.5](https://dcc.ligo.org/public/0207/P2600202/006/gwtc-6_results_arxiv.pdf#page=20) and [RIFT’s fix](https://github.com/oshaughn/research-projects-RIT/pull/217) describe a path that lost the switches. The O4b release does not identify the software used by each worker. Keep this assumption explicit when interpreting differences.

## Run two seeds

```bash
event=GW250114_082203
base="results/$event/SEOBNRv5PHM/rung12/l4"
python scripts/run_event.py "events/$event" --out "$base/seed1" --seed 1
python scripts/run_event.py "events/$event" --out "$base/seed2" --seed 2
```

Each invocation requires a new output directory. It saves the binned samples and evidence before the full-likelihood validation. The runner keeps the files and exits with an error if the recovered ESS is at or below 90%.

| File | Contents |
|---|---|
| `result.json` | Settings, input digests, detector network, hardware, log evidence and analysis timing |
| `samples.npz` | Samples, likelihoods and nested-sampling weights. Binned `t_c` is attachment time relative to the trigger, in seconds |
| `validation.json` | Full-row correction, 5,000-draw recovered ESS, phase coverage and validation time |
| `validation.npz` | Full scores and corrected weights, original log weights, phase draws and peak times for valid rows |

For a direct control, use the same event folder and seed with `--direct` in a separate directory. Direct sampling uses the full likelihood from the prior and saves `result.json` and `samples.npz`. It reports peak time in `t_c` and attachment time in `t_attach`.

```bash
python scripts/run_event.py "events/$event" --out "results/direct/$event/seed1" --seed 1 --direct
```

For timing, `result.json` records the binned analysis in `time_total`. Include `validation.json`’s `seconds` when comparing the fully checked procedure. A pass over saved samples measures the cost of validation. A direct inference evaluates the full model at every sampling proposal.

## Compare with LVK and render a card

The offline checker needs two pre-extracted files under `refs/` for the chosen LVK analysis. These, the prepared events and the full campaign results are separate inputs. The commands do not log in to a service or download data.

- `<event>-meta.json` contains `event`, `analysis`, `algorithm`, `release`, `nsamples`, `settings`, `priors`, `config` and available evidence metadata. Bilby uses a dynesty configuration and its released priors. RIFT uses its own settings and an empty prior dictionary. The RIFT comparison assumes a source-frame distance prior on common support and leaves the LVK evidence comparison empty.
- `<event>-ref.npz` holds one column per posterior parameter. Supply `chirp_mass`, `mass_ratio`, `a_1`, `a_2`, `tilt_1`, `tilt_2`, `chi_eff`, `chi_p`, `luminosity_distance`, `theta_jn`, `ra`, `dec`, `log_likelihood`, `geocent_time` and `psi`. The optional `reference_all_eob.csv` index pins the files by SHA-256.

```bash
python catalogue/check_pair.py --seed1 "$base/seed1" --seed2 "$base/seed2" --references refs --save
sh catalogue/reconstruct/build.sh
python catalogue/render_card.py --root results --event "$event" --events events --references refs
```

The checker emits JSON. Exit codes are 0 for pass, 1 for a flagged event and 2 for invalid input. With `--save` it also produces the derived `exact.npz` and `card.npz` inputs. The card command uses CPU reconstruction and the stock renderer. It writes `card.pdf` and `card.png` under the event’s rung directory.

Both seeds must recover more than 90% ESS and have a maximum marginal Jensen–Shannon divergence below 0.05 bits against LVK. The pair must agree to within 0.03 bits and 0.5 in log evidence. The checks include detector coverage, chirp-mass boundaries and the reference effective sample size. The card pools the runs. The gate tests each seed separately.

## Catalogue exceptions

- GW231123_135430 used `--refit` on both seeds. A second stage chooses its fiducial from 8,192 candidates. Only the three central stretches use time bins in the second stage. Other stretches fall back to the full likelihood.
- GW240615_113620 triggered escalation. In a separate clean copy of this repository, run `git apply catalogue/escalation.patch`, rebuild the package in a separate environment and rerun both seeds to `seed1-escalated` and `seed2-escalated`. The patch changes the sampler budget and sky-mode search. Check the new pair with the corresponding paths before rendering all four runs together. This event still failed the right-ascension comparison.

## Rebuild a combined catalogue from the two completed archives

These tools expect the two finished gwsl catalogue trees, including the original selection, gates, validation, workflow and run records. They are for combining existing archives. Two single-event directories alone do not supply those records.

```bash
python catalogue/merge.py --bilby SEOBNRv5PHM-36 --rift SEOBNRv5PHM-RIFT-27 --out combined
python catalogue/plot.py combined --out figures
```

The merge checks all 71 selection decisions, including the eight common exclusions, and reruns the repository’s choice and agreement logic. The plotter needs LaTeX. It writes a runtime and JSD figure for the selected run and another for the larger JSD of the two final seeds. Both include every event. In the original catalogue, 63 selected runs and 62 complete pairs cleared the 50 mbit threshold.
