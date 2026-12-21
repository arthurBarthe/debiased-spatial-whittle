# Debiased Whittle likelihood

### ::: debiased_spatial_whittle.inference.likelihood
    options:
        members: false

This module provides tools to define the Debiased Whittle Likelihood
and the associated estimator. More specifically, the Debiased Whittle Likelihood
is defined by,
$$
l(\boldsymbol{\theta})
=
\sum_{\mathbf{k}\in\Omega}
\left[
    \log\overline{I}(\mathbf{k}; \boldsymbol{\theta})
    +
    \frac
    {
        I(\mathbf{k})
    }
    {
        \overline{I}(\mathbf{k}; \boldsymbol{\theta})
    }
\right]
$$
where $I(\mathbf{k})$ is the periodogram at space-time frequency $\mathbf{k}$,
$\overline{I}(\mathbf{k}; \boldsymbol{\theta})$ is the expected periodogram and
$\Omega$ is the set of Fourier frequency (one can choose to select a subset of frequencies though).

The Debiased Whittle Likelihood Estimator then uses numerical optimization to approximately solve,

$$
\widehat{\boldsymbol{\theta}} = \argmin_{\boldsymbol{\theta}\in\Theta} l(\boldsymbol{\theta}),
$$
where $\Theta$ is the parameter space, defined within the specified model.

#### ::: debiased_spatial_whittle.inference.likelihood
    options:
        show_root_heading: false
        show_root_toc_entry: false
