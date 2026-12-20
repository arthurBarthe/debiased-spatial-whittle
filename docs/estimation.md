The Debiased Whittle Likelihood estimator is based on the periodogram
of the data and the expected periodogram corresponding to the combination
of a sampling grid and covariance model.

### ::: debiased_spatial_whittle.inference.periodogram
    options:
        members: false

This module provides tools to define a periodogram and to obtain
its expectation, the expected periodogram.

The periodogram is defined according to,
$$
I(\mathbf{k}) =
\frac{1}{|n|}
\left|
    \sum_{\mathbf{s}}
    {
        g_{\mathbf{s}}
        X_{\mathbf{s}}
        \exp(-i\mathbf{k}\cdot\mathbf{s})
    }
\right|^2
$$
where the summation is over grid points, and where $g_{\mathbf{s}}$
is obtained from both the grid mask and the periodogram taper function.
In practice, this is implemented using the Fast Fourier Transform.

#### ::: debiased_spatial_whittle.inference.periodogram
    options:
        show_root_heading: false
        show_root_toc_entry: false


### ::: debiased_spatial_whittle.inference.multivariate_periodogram
    options:
        members: false

This module provides a class for the definition of a multi-variate periodogram.

#### ::: debiased_spatial_whittle.inference.multivariate_periodogram
    options:
        show_root_heading: false
        show_root_toc_entry: false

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

### ::: debiased_spatial_whittle.inference.least_squares
    options:
        members: false

This module provides a method for a least-squares fit of the expected periodogram
to the periodogram. This can be used for instance to obtain an initial guess
before using Debiased Whittle estimation.

#### ::: debiased_spatial_whittle.inference.least_squares
    options:
        show_root_heading: false
        show_root_toc_entry: false

### ::: debiased_spatial_whittle.inference.diagnostics
    options:
        members: false

This module provides some diagnostic tools to assess how a covariance
model fits a sampled random field.

#### ::: debiased_spatial_whittle.inference.diagnostics
    options:
        show_root_heading: false
        show_root_toc_entry: false

### ::: debiased_spatial_whittle.inference.tapers
    options:
        members: false

This module provides taper functions applied to the observations before
the computation of the periodogram.

#### ::: debiased_spatial_whittle.inference.tapers
    options:
        show_root_heading: false
        show_root_toc_entry: false

### ::: debiased_spatial_whittle.inference.sgd_whittle
    options:
        members: false

This module provides a stochastic gradient descent (SGD) implementation
of the Debiased Whittle likelihood, for scaling to very large grids. It provides
``FrequencyIndexDataset``, a PyTorch Dataset of frequency indices,
``StochasticDebiasedWhittle``, a stochastic version of the Debiased Whittle
likelihood extracting values at specific frequency indices, and ``SGDTrainer``,
a training algorithm based on ``torch.optim.SGD``.

#### ::: debiased_spatial_whittle.inference.sgd_whittle
    options:
        show_root_heading: false
        show_root_toc_entry: false

### ::: debiased_spatial_whittle.inference.confidence
    options:
        members: false

This module provides tools to compute the covariance of the parameter
estimates and derive confidence intervals.

#### ::: debiased_spatial_whittle.inference.confidence
    options:
        show_root_heading: false
        show_root_toc_entry: false

### ::: debiased_spatial_whittle.inference.hypothesis_tests
    options:
        members: false

This module provides hypothesis tests to compare covariance models.

#### ::: debiased_spatial_whittle.inference.hypothesis_tests
    options:
        show_root_heading: false
        show_root_toc_entry: false
