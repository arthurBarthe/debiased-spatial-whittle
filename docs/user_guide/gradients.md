# Gradients with Torch

The Torch backend supports automatic differentiation through the package. Derivatives are available at three levels: the covariance model, the expected periodogram, and the debiased Whittle likelihood. This page shows how to compute each level and how they fit together.

## Torch setup

Torch is an optional dependency; install it before selecting the backend. Select the backend before importing other package modules, and use leaf tensors with `requires_grad=True` for parameters you want to differentiate with respect to.

```python
import torch

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("torch")
BackendManager.device = "cpu"
BackendManager.get_backend()

from debiased_spatial_whittle.api import (
    DebiasedWhittle,
    ExponentialModel,
    ExpectedPeriodogram,
    Periodogram,
    RectangularGrid,
    SamplerOnRectangularGrid,
)

rho = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
model = ExponentialModel(rho=rho, name="correlation")
grid = RectangularGrid((16, 16))
periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid, periodogram)
```

The examples below use the fully qualified parameter name `correlation_rho`; see [Covariance models](covariance_models.md) for more about model and parameter names.

## Model-level gradients

At the model level, `model.jacobian` differentiates covariance values at the supplied lags with respect to the selected parameters. It returns a dictionary keyed by fully qualified parameter names.

```python
lags = torch.tensor(
    [[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]], dtype=torch.float64
)
model_derivatives = model.jacobian(
    lags, param_names=("correlation_rho",)
)
print(model_derivatives["correlation_rho"])
```

In this example, the result contains one derivative for each of the three lags. These are derivatives of the covariance function itself, before the grid and Fourier transform are applied. See the [base model reference](../models/base.md) for the complete model interface.

## Expected-periodogram-level gradients

At the expected-periodogram level, `ExpectedPeriodogram.jacobian` propagates the model derivatives through the grid autocovariance and Fourier transform. For univariate data, each returned array has the shape of the Fourier grid.

```python
ep_derivatives = expected_periodogram.jacobian(
    model, param_names=("correlation_rho",)
)
print(ep_derivatives["correlation_rho"].shape)
```

For the `(16, 16)` grid in this example, the derivative array has shape `(16, 16)`. Each entry describes how the expected periodogram at one Fourier frequency changes with the parameter. These arrays are the intermediate quantities used to compute likelihood gradients. See the [periodogram reference](../inference/periodogram.md) for more details.

## Debiased Whittle likelihood-level gradients

At the likelihood level, `DebiasedWhittle.gradient` combines the observed periodogram, expected periodogram, and expected-periodogram derivatives. It returns a scalar gradient for each selected model parameter.

```python
true_model = ExponentialModel(rho=torch.tensor(5.0))
sample = SamplerOnRectangularGrid(true_model, grid)()
likelihood = DebiasedWhittle(periodogram, expected_periodogram)
gradients = likelihood.gradient(
    sample, model, param_names=("correlation_rho",)
)
print(gradients["correlation_rho"])
```

The returned dictionary maps `correlation_rho` to a scalar Torch tensor. Use the returned dictionary to access each likelihood gradient. See the [debiased Whittle likelihood reference](../inference/likelihood.md) for the mathematical definition.

For minibatch optimization, the package provides `StochasticDebiasedWhittle` and `SGDTrainer`, which combine Torch automatic differentiation with `torch.optim.SGD`; see the [stochastic gradient descent reference](../inference/sgd_whittle.md). The standard `Estimator` does not currently support `use_gradients=True`, so use the gradient-aware SGD workflow for Torch optimization.
