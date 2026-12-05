# GWTC-3 Power Law + Peak with gwsl (dev)

A reproduction of the binary black hole population of GWTC-3 (LVK 2023, Phys. Rev. X 13, 011048): Power Law + Peak in
the primary mass, a power law in the mass ratio, iid Beta spin magnitudes, iid tilts (isotropic + aligned Gaussian)
and a power law in redshift, on the 69 events with FAR < 1/yr, with the likelihood of `gwsl.population` and the
compiled nested sampler of `gwsl.de`.

1. `ref_likelihood.py` (an environment with gwpopulation and gwpopulation_pipe): gwpopulation's likelihood at 50
   points of the published hyperposterior.
2. `prep_data.py`: the LVK's inputs as arrays (the 69 x 3194 samples of the population data release, the O1+O2+O3 BBH
   injections, dV_c/dz); `prep_catalogue.py`: the same with our catalogue's samples.
3. `check_jax.py`: gwsl.population against the reference; `run_sampler.py`: the hyperposterior on the GPU;
   `figures.py`: the comparison.

The inputs come from Zenodo: the population data release (record 11254021, `analyses_PowerLawPeak.tar.gz`) and the
sensitivity estimates (record 5636816, `o1+o2+o3_bbhpop_real+semianalytic-LIGO-T2100377-v2.hdf5`). The paths in the
scripts are those of the machine they were run on.
