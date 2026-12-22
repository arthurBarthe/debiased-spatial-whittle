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

## Gradients with Torch

Torch can be used as the package backend for automatic differentiation. Torch is an optional dependency; install it before selecting the backend, and select the backend before importing other package modules.

```python
import torch

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("torch")
BackendManager.device = "cpu"
BackendManager.get_backend()

from debiased_spatial_whittle.api import ExponentialModel

rho = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
model = ExponentialModel(rho=rho, name="correlation")
```

Use leaf tensors with `requires_grad=True` for parameters you want to differentiate with respect to. After creating the grid, sample, periodogram, expected periodogram, and likelihood with this backend, compute full-batch gradients with `DebiasedWhittle.gradient`.

```python
gradients = likelihood.gradient(
    sample, model, param_names=("correlation_rho",)
)
print(gradients["correlation_rho"])
```

The method returns a dictionary of Torch tensors keyed by the fully qualified parameter names. Use the returned dictionary to access each gradient.

For minibatch optimization, the package provides `StochasticDebiasedWhittle` and `SGDTrainer`, which combine Torch automatic differentiation with `torch.optim.SGD`; see the [stochastic gradient descent reference](../inference/sgd_whittle.md). The standard `Estimator` does not currently support `use_gradients=True`, so use the gradient-aware SGD workflow for Torch optimization.

## Next steps

The [France example](../france.py) shows inference on an incomplete observation region, while the [interpolation example](../france_interpolation.py) shows how to use a fitted model for prediction. For mathematical details and the complete inference interface, see the [debiased Whittle likelihood reference](../inference/likelihood.md).
