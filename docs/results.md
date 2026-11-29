# The results

Every run of the ladder is kept, together with the cards that compare the runs, in the Hugging Face dataset
[`speed-limits/gw-speed-limit-ladder`](https://huggingface.co/datasets/speed-limits/gw-speed-limit-ladder). The
dataset is a folder of results as written by `gwsl run` (see [Rung 1](rung1.md)), i.e. one folder per run,

```
<event>/<waveform>/<rung>/<hardware>/seed<N>/{result.json, samples.npz}
```

with the event at the top, as in the dataset of the data, so that new waveforms can be developed on the same events
and compared with the existing ones. We refer to an event, a waveform and a rung together as a *setup*, and the runs of
a setup differ only in their seed, their hardware and possibly the version of the code.

## The cards

The point of the cards is to show every run of a setup together, rather than one summary per run, so that the
scatter between seeds and the differences between hardware can be seen at a glance. A card is written for each setup,
`<event>/<waveform>/<rung>/README.md`, which Hugging Face shows when the folder is opened, and holds the following:

- the data, the analysis settings, the prior and the sampler settings shared by the runs, and a warning if the runs do
  not in fact share them;
- one line per run, with its hardware, seed, evidence, number of iterations, effective sample size, sampling and
  compilation times and the commit of the code, together with a figure of the evidence and the sampling time of each
  run, grouped by hardware;
- the posterior of every run, drawn over the LVK posterior of the event, with the whitened data and the whitened
  signal of draws from the posterior in the top right, as in the plots of the dataset of the data;
- the median and 90% interval of each parameter, for all the runs together and for the LVK, and the largest
  Jensen-Shannon divergence between the one-dimensional marginals of any two runs.

Since the likelihood is marginalised over the phase, the phase of each draw in the reconstruction is drawn from its
conditional posterior given the other parameters, which is a von Mises distribution with a concentration of
$|\langle d | h \rangle|$. Above the setups, each event has a card with one line per setup, and the dataset has a card
with one line per setup and a table of every run, `runs.csv`, which the Hugging Face viewer shows.

The cards are made from the saved runs alone (and the data and LVK posterior of each event, from the dataset of the
data), so adding runs to the folder and rebuilding the cards is all that is needed to update them:

```bash
gwsl run GW150914 --seeds 4 5 --out results
gwsl cards results --repo-id speed-limits/gw-speed-limit-ladder
gwsl publish results --repo-id speed-limits/gw-speed-limit-ladder
```

where `gwsl publish` rebuilds the cards and uploads the folder. The cards need a few packages that the analysis does
not, which are installed with `uv sync --extra cards`.
