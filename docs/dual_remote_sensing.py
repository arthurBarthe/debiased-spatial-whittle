# In this notebook we consider an application to dual remote sensing: a univariate field is remotely-sensed, with
# each measurement having a white noise error of a certain level.
# We therefore jointly estimate the noise level for each sensor in parallel with the parameters of the covariance model
# of the sensed field.
# We then proceed to "map" the field using both measurements.

# ##Imports

# Import numpy, matplotlib and the tools of the package used in this example

import numpy as np
import matplotlib.pyplot as plt

from debiased_spatial_whittle.api import (
    DualRemoteSensingModel,
    ExactGPbivariate,
    Estimator,
    ExpectedPeriodogram,
    MultivariateDebiasedWhittle,
    MultivariatePeriodogram,
    MultivariateSamplerOnRectangularGrid,
    RectangularGrid,
    SquaredExponentialModel,
)

# ##Grid and model specification

# Define the grid for the two sensors and the true dual remote sensing model, and display its parameters

grid = RectangularGrid((64, 64), nvars=2)
latent_model = SquaredExponentialModel(rho=5.0)
model = DualRemoteSensingModel(latent_model, sigma1=0.1, sigma2=0.2)
model

# ##Sample a realization

# Simulate a bivariate sample from the model

sampler = MultivariateSamplerOnRectangularGrid(model, grid, p=2)
s = sampler()

# Display both sensor measurements

plt.figure()
plt.subplot(1, 2, 1)
plt.imshow(s.values[..., 0], cmap="seismic")
plt.subplot(1, 2, 2)
plt.imshow(s.values[..., 1], cmap="seismic")
plt.show()

# ##Parameter inference

# Define the model to estimate, with bounds on the noise levels of both sensors

latent_model_est = SquaredExponentialModel(rho=1.0)
model_est = DualRemoteSensingModel(latent_model_est, sigma1=0.01, sigma2=0.01)
model_est.set_parameter_bounds("sigma1", (0.001, 1.0))
model_est.set_parameter_bounds("sigma2", (0.001, 1.0))

# Set up the multivariate debiased Whittle likelihood and the estimator

periodogram = MultivariatePeriodogram()
dbw = MultivariateDebiasedWhittle(periodogram, ExpectedPeriodogram(grid, periodogram))
estimator = Estimator(dbw)

# Fit the model to the sample and display the fitted model

estimator(model_est, s)
model_est

# ##Mapping

# Prepare the coordinates of the grid points

xs = np.stack(np.mgrid[:64, :64], -1).reshape(-1, 2)

# Predict the field using both sensor measurements

ys = ExactGPbivariate(model_est).predict(
    (xs, xs), (s.values[..., 0].reshape((-1, 1)), s.values[..., 1].reshape((-1, 1))), xs
)
ys = ys.reshape((64, 64))

# Display the mapped field

plt.figure()
plt.imshow(ys, cmap="seismic")
plt.show()
