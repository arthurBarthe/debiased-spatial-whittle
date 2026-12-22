# Debiased Whittle inference

The debiased Whittle likelihood compares the periodogram of observed data with the periodogram expected under a covariance model. The expected periodogram accounts for the sampling grid, including its mask, so inference can be performed on rectangular grids with missing observations.

A typical univariate analysis has four steps:

1. Create a `RectangularGrid` and a covariance model.
2. Prepare a `SampleOnRectangularGrid` containing the observations.
3. Create a `Periodogram`, an `ExpectedPeriodogram`, and a `DebiasedWhittle` likelihood.
4. Pass a model and the sample to an `Estimator` to optimize the free parameters.

## Simulate and fit a sample

The following example simulates a field and then fits a new model to it. Simulation is useful for checking that the complete workflow works before applying the estimator to observations.

```python
from debiased_spatial_whittle.api import (
    AmplitudeModel,
    DebiasedWhittle,
    Estimator,
    ExponentialModel,
    ExpectedPeriodogram,
    Periodogram,
    RectangularGrid,
    SamplerOnRectangularGrid,
)

grid = RectangularGrid((64, 64))
true_model = AmplitudeModel(
    ExponentialModel(rho=5.0, name="correlation"),
    sigma=1.5,
    name="amplitude",
)
sample = SamplerOnRectangularGrid(true_model, grid)()

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid, periodogram)
likelihood = DebiasedWhittle(periodogram, expected_periodogram)
estimator = Estimator(likelihood)

fitted_model = AmplitudeModel(
    ExponentialModel(rho=2.0, name="correlation"),
    sigma=1.0,
    name="amplitude",
)
fitted_model.set_parameter_bounds("correlation_rho", (0.5, 20.0))
fitted_model.set_parameter_bounds("amplitude_sigma", (0.1, 5.0))

estimator(fitted_model, sample)
print(fitted_model.free_parameters)
```

The estimator updates `fitted_model` in place and also returns it. The starting values matter because the optimization is local; bounds and fixed parameters can be configured as described in [Covariance models](covariance_models.md).

## Use observed data

Replace the simulated sample with a `SampleOnRectangularGrid` containing your observations. The values must have the same shape as the grid for a univariate field.

```python
from debiased_spatial_whittle.sampling.samples import SampleOnRectangularGrid

sample = SampleOnRectangularGrid(grid, values)
```

Here, `values` is your observed data array. If the grid has a mask, keep the array aligned with that mask and set missing entries to zero, as in the package examples. The same `periodogram`, `expected_periodogram`, `likelihood`, and `estimator` objects can then be used for fitting.

## Next steps

The [France example](../france.py) shows inference on an incomplete observation region, while the [interpolation example](../france_interpolation.py) shows how to use a fitted model for prediction. For derivatives at the model, expected-periodogram, and likelihood levels with Torch, see [Gradients with Torch](gradients.md). For mathematical details and the complete inference interface, see the [debiased Whittle likelihood reference](../inference/likelihood.md).
