# Covariance models

A covariance model describes the correlation between values of a field at different lags. The package provides common univariate models, such as exponential, squared-exponential, and Matérn models, as well as tools for combining them.

## Amplitude and correlation

The basic correlation models have unit variance. Use `AmplitudeModel` to set the variance and `NuggetModel` to add a nugget at zero lag.

```python
import numpy as np

from debiased_spatial_whittle.api import (
    AmplitudeModel,
    ExponentialModel,
    NuggetModel,
)

correlation = ExponentialModel(rho=5.0)
model = AmplitudeModel(correlation, sigma=2.0)
model = NuggetModel(model, nugget=0.1)

lags = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
print(model(lags))
```

The lag array has one row per spatial or spatio-temporal dimension. In this example, the three columns represent lags of 0, 1, and 2 units along the first dimension. The `rho` parameter controls the correlation length scale, `sigma` scales the covariance by `sigma**2`, and `nugget` controls the zero-lag nugget contribution.

## Configuring parameters for estimation

When fitting a model, you can provide starting values, bounds, and fixed parameters. Model and parameter names can be supplied explicitly to make the parameter names used by the estimator easier to read.

```python
from debiased_spatial_whittle.api import AmplitudeModel, ExponentialModel

correlation = ExponentialModel(rho=5.0, name="correlation")
model = AmplitudeModel(correlation, sigma=2.0, name="amplitude")

model.set_parameter_bounds("correlation_rho", (1.0, 20.0))
model.freeze_parameter("amplitude_sigma")

print(model.free_parameter_names)
```

In this example, the estimator will optimize `correlation_rho` within the supplied bounds, while `amplitude_sigma` remains fixed at its starting value. Use `freeze_parameter` for parameters that should not be estimated and `set_parameter_bounds` to restrict the search space.

## Combining models

Models can be wrapped to represent nugget effects, amplitude scaling, and anisotropy. For example, `AnisotropicModel` transforms the lags of a base model to represent different correlation lengths in different directions. The [anisotropic example](../anisotropic.py) shows how this is used in an analysis.

See the [covariance model reference](../models.md) for the available model types and the [base model reference](../models/base.md) for creating custom models.
