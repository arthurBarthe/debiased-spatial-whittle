# Prediction

### ::: debiased_spatial_whittle.inference.prediction
    options:
        members: false

This module provides interfaces and exact implementations for prediction
(kriging) of a spatial field from observations at known locations.

Two predictor interfaces are defined: `UnivariatePredictor` for prediction
of a single field from observations at known locations, and
`BivariatePredictor` for prediction of a latent field observed through two
channels on distinct location sets.

The exact implementations are `ExactGP` (simple kriging for a univariate
field with a known covariance model) and `ExactGPbivariate` (exact GP
regression for a latent field observed through two noisy channels, i.e.
dual remote sensing). Given observations $\mathbf{y}$ at locations
$\mathbf{x}$, both compute the conditional mean at prediction locations
$\mathbf{x}^*$ as

$$
\widehat{y}(\mathbf{x}^*) = \boldsymbol{\sigma}(\mathbf{x}^*)^{\top} \mathbf{C}^{-1} \mathbf{y},
$$

where $\mathbf{C}$ is the covariance matrix of the observations and
$\boldsymbol{\sigma}(\mathbf{x}^*)$ is the covariance vector between the
prediction location and the observations. The linear system is solved
directly rather than via an explicit matrix inverse.

#### ::: debiased_spatial_whittle.inference.prediction
    options:
        show_root_heading: false
        show_root_toc_entry: false
