# gw-speed-limit

Rapid parameter estimation for gravitational-wave signals, on both CPUs and GPUs. The code uses classical Bayesian
inference, i.e. an explicit likelihood and prior explored with nested sampling, and makes it fast through a series of
optimisations: relative binning of the likelihood, reduced precision, a choice of sampling coordinates, tuned sampler
settings, and dedicated CPU and CUDA kernels. The data for each event (strain, PSDs and the LVK analysis settings) come
from the [`speed-limits/lvk-catalogue`](https://huggingface.co/datasets/speed-limits/lvk-catalogue) dataset.

## Acknowledgements

This code would not exist without the very solid libraries that the gravitational-wave community has built over many
years, which provided both the inspiration for this work and the reference implementations we check against. In
particular, we build on [LALSuite](https://git.ligo.org/lscsoft/lalsuite) (the waveform models and the detector
conventions), [bilby](https://github.com/bilby-dev/bilby) (the structure of the likelihood and the priors used in
parameter estimation), [jim](https://github.com/kazewong/jim) (parameter estimation in JAX on accelerators),
[ripple](https://github.com/tedwards2412/ripple) (the waveforms in JAX that we use directly) and
[gwpy](https://github.com/gwpy/gwpy) (handling of the strain data), as well as
[BlackJAX](https://github.com/blackjax-devs/blackjax) for the nested sampling. The data are those released by the LVK
through [GWOSC](https://gwosc.org) and Zenodo.
