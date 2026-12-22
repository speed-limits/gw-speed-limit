# SEOBNRv5PHM with frequency-edge fits

This page documents the earlier `time_bins=False, direct=False` path. Its benchmarks refer to that implementation. The default is [time-domain relative binning](tb18.md). Use `direct=True` for a full-likelihood control.

The CUDA implementation follows [pySEOBNR 0.3.5](https://pypi.org/project/pyseobnr/0.3.5/), `SEOBNRv5PHM_opt` in
`models/SEOBNRv5HM.py`. For GW250114 [relative binning](relbin.md) needs the waveform at only 61 frequencies.
Even a single Fourier coefficient requires us to integrate the equations of motion through merger. To avoid
this integration during sampling we fit the changes in phase and amplitude at the bin edges once per stage.

## The fiducial and the bins

As for [IMRPhenomXPHM](xphm.md#the-second-rung), we start from the IMRPhenomD posterior. In SEOBNRv5PHM we
sample the time of attachment, at the peak of the $(2,2)$ mode. We recover $t_c$, the time of the peak of
$(\sum_{\ell,m}|h_{\ell m}|^2)^{1/2}$, after drawing the reference phase. To align the two models we shift the
IMRPhenomD times to maximise the median SEOBNRv5PHM log likelihood at the 64 points of largest posterior weight.
For GW250114 this puts attachment 4.525 ms earlier.

We reweight the shifted posterior to the full SEOBNRv5PHM likelihood and take the 64 points of largest weight
*after* reweighting. We choose one near the median in masses and spins as the fiducial and use all 64 to place
the bins and fit the waveform at their edges. For the second stage we repeat the fit with the reweighted
posterior of the first SEOBNRv5PHM stage, now with precessing spins and no time shift.

On a 1 Hz grid we take second differences of the ratio $r_m=H_m/H_m^0$ of each detector harmonic to its fiducial.
In a bin of width $w$ the integrated squared error of linear interpolation is $w^5 |r_m''|^2/120$ to leading
order. Averaging $|H_m^0 r_m''|^2/S_n$ over the 64 points, harmonics and detectors gives $g(f)$. At fixed bin
count the spacing that minimises $\int g w^4\,df$ is $w\propto g^{-1/5}$. For GW250114 this gives bins 1 Hz
wide at 20 Hz and 12 Hz wide from 286 to 370 Hz (`gwsl.kernels.seobnr_moments`).

## Heterodyning at the bin edges

### With antisymmetric modes

Changing the chirp mass can shift the Fourier phase at an edge by several cycles. It also changes the
orientation of the binary at merger. The antisymmetric parts of the $(2,2)$, $(3,3)$ and $(4,4)$ modes depend on
the projections of the spins along and across the line joining the two bodies. We must therefore follow the
orbital phase at attachment as well as the Fourier phase.

We expand about an aligned binary with the mean component masses of the 64 points and both spins equal to
their median $\chi_\mathrm{eff}$. Let $a$ be the extra orbital phase accumulated by attachment relative to
this binary. We reduce the reference phase $b$ by $a$ to compare binaries at the same orientation at merger.
For each circular polarisation of harmonic $m$ we form the mean over nine equally spaced values of $\beta=b+a$,

$$
Q_m(f) = \frac{1}{9}\sum_\beta h_m(f,b)\,e^{-imb}.
$$

We take the change in Fourier phase $\Psi(f)$ from the second harmonic. We unwrap the argument of
$\sum Q_2 Q_{2,\mathrm{centre}}^*$ in frequency, summing over five inclinations and both polarisations.
At the edge nearest 120 Hz we choose the branch closest to $2a$. The second harmonic at $2f/m$ and the
$m$th at $f$ correspond to the same orbital frequency. We therefore take out the phase

$$
P_m(f) = \frac{m}{2}\Psi\!\left(\min(2f/m,300\,\mathrm{Hz})\right), \qquad
C_m(f) = Q_m(f)\,e^{-iP_m(f)} .
$$

The 300 Hz limit applies only to the phase we remove. We fit $P_m$ and the real and imaginary parts of $C_m$
separately to second order in $\ln\mathcal M$, $(m_1-m_2)/(m_1+m_2)$, $\chi_\mathrm{eff}$,
$(\chi_{1z}-\chi_{2z})/2$ and the four in-plane spin components. The central differences, including the
mixed derivatives, need $1+2\times8+4\times28=129$ binaries (`gwsl.kernels.seobnr_edges.fit_rotated`).

The remaining amplitude $D_m=(h_m e^{-imb}-Q_m)e^{-iP_m}$ depends on the orientation at merger. We fit it in
harmonics of $\beta$ and the azimuths of the mass-weighted sum and difference of the spins in the orbital plane
at attachment. The same central differences give the two spin vectors and $a$.

During sampling we first use $C_2 e^{iP_2}$ to find the phase $b$ preferred by the second harmonic. At this phase
we restore the dependence on the direction of the spins,

$$
h_m(f,b) \simeq \left[C_m(f)+D_m(f,b+a)\right]e^{i[P_m(f)+mb]} .
$$

We project these four harmonics into each detector to get the ratios for the
[bin sums](relbin.md#the-binned-likelihood). We hold the antisymmetric terms fixed at $b$ while
[marginalising over phase](xphm_st.md#the-likelihood).

### Without antisymmetric modes

Set `antisymmetric` to `false` in the event settings for this model. The default is `true`. The same setting applies
to the full likelihood and to both binned stages.

A shift $b$ of the orbital phase multiplies the positive-frequency part of harmonic $m$ by $e^{imb}$.
For the fit we set the orbital phase at attachment to zero. This removes the accumulated phase from all four
harmonics before the Fourier transform. A common shift of the phase origin drops out of the phase integral.
The fit neglects the change in leakage from the opposite frequency. The final full likelihood retains it.

At each stage we use the 64 reference binaries to place 16,384 trial binaries across the mass and spin range
of the signal (`gwsl.kernels.seobnr_fit`). We evaluate SEOBNRv5PHM at these points once. For each binary we
combine the two circular polarisations of the second harmonic with weights $(1\pm\cos\iota)^2$. We unwrap
the phase relative to the mean unit phasor at each frequency. We select the branch at the frequency where
the magnitude of that mean is largest.

We fit this phase in $\mathcal M^{-5/3}$, mass asymmetry, aligned spins and rotation invariants of the spins in the
orbital plane. We interpolate the fit in $f^{-5/3}$ to get $P_m(f)$ at the orbital frequency of each harmonic.
We hold the phase fixed above the last edge where the mean quadrupole amplitude exceeds 1.9% of its initial value.
We retain the complex residual at every edge, including those above this limit.

For the envelope we fit the two polarisations together. Each product of transverse spin components has an
azimuthal order $k$. Its inclination factors are Wigner functions with indices $m+k$ and $\pm2$.
This fixes the angular dependence of each term and allows a different inclination at each trial point.
During sampling we evaluate $C_m e^{iP_m}$ at the bin edges, apply the detector response and time delay,
then divide by the fiducial harmonic. The sampler uses the same bin sums as above.

## The check on GW250114

On an NVIDIA L4, seed 1 took 36.70 s including both fits and the final reweighting to the full likelihood.
A run from the prior with the full likelihood and the same sampler settings took 296.05 s. Of the eight
[catalogue marginals](catalogue.md), the largest Jensen-Shannon divergence from the LVK posterior was
0.0029 bits for the mass ratio after reweighting and 0.0054 bits for $\chi_p$ in the direct run.

To isolate the error of the fit we kept the same fiducial and 60 bins and changed only the values at the
edges. The table gives the 95th percentile of $|\ln\mathcal L_\mathrm{bin}-\ln\mathcal L_\mathrm{full}|$
for 256 draws from the direct posterior and a further 128 with $\chi_p>0.4$.

| Values at the edges | Whole posterior | $\chi_p>0.4$ |
|---|---|---|
| Full waveform | 0.069 | 0.16 |
| Fit | 0.54 | 15.1 |

For $\chi_p>0.4$ most of the error comes from the fit at the edges. This region contains 2.49% of the
direct posterior and 1.47% of the binned posterior after reweighting.
