# User Guide

This guide explains how to use the main tools in `debiased-spatial-whittle` for a typical analysis. It focuses on the practical workflow rather than listing every class and method; the [API reference](../api.md) contains the detailed interface documentation.

## Typical workflow

1. **Describe the sampling grid.** A `RectangularGrid` records the shape and spacing of the observations and can indicate which locations are missing.
2. **Choose a covariance model.** Covariance models describe how the field correlates across space or time. Models can be combined to represent amplitude, nugget effects, or anisotropy.
3. **Prepare the data.** Simulated data can be generated directly on a grid. Observed data can be wrapped in a `SampleOnRectangularGrid` so that it stays associated with the grid.
4. **Fit the model.** The periodogram of the data and the expected periodogram under a model are combined in the debiased Whittle likelihood. An `Estimator` then optimizes the model's free parameters.

## Guide sections

- [Grids](grids.md): define rectangular grids, spacing, masks, and multivariate observations.
- [Covariance models](covariance_models.md): choose, combine, and configure covariance models.
- [Debiased Whittle inference](inference.md): go from data on a grid to fitted model parameters.
- [Gradients with Torch](gradients.md): compute derivatives at the model, expected-periodogram, and likelihood levels.

## Complete examples

The [example notebooks](../france.py) show these tools together on more realistic problems, including incomplete observation regions, anisotropic fields, multivariate data, and interpolation.
