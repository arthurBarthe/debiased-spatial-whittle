# In this notebook we demonstrate how we can estimate the parameters of a covariance model
# and use the fitted model for interpolation on made-up data.

# ##Imports

# Import numpy, matplotlib and the backend manager, and select the numpy backend

import numpy as np
import matplotlib.pyplot as plt

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")

# Import the tools of the package used in this example

from debiased_spatial_whittle.api import (
    AmplitudeModel,
    DebiasedWhittle,
    Estimator,
    ExpectedPeriodogram,
    NuggetModel,
    Periodogram,
    RectangularGrid,
    SamplerOnRectangularGrid,
    SquaredExponentialModel,
)
from debiased_spatial_whittle.utils import france_mask
from debiased_spatial_whittle.models.base import krige

# Import the goodness-of-fit tools and HTML display helpers

from debiased_spatial_whittle.inference.diagnostics import (
    GoodnessOfFit,
    generate_goodness_of_fit_plots,
)
from IPython.display import HTML, display
from debiased_spatial_whittle.sampling.samples import SampleOnRectangularGrid


# ##Model specification

# Define the true covariance model and display its parameters

model = AmplitudeModel(SquaredExponentialModel(rho=7), sigma=0.9)
model

# ##Grid specification

# Define the sampling grid with the mask of France and create a sampler

shape = (128, 128)
mask_france = france_mask(shape).astype(bool)
grid_france = RectangularGrid(shape, mask=mask_france)
sampler = SamplerOnRectangularGrid(model, grid_france)

# ##Sample generation

# Simulate the full sample and display it

sample = sampler()
sample.show()


# ##Observed sample

# Define a function that removes a circular region from a mask


def add_missing_circle(mask, centre, radius):
    m, n = mask.shape
    xs, ys = np.mgrid[:m, :n]
    sel = (xs - centre[0]) ** 2 + (ys - centre[1]) ** 2 <= radius**2
    mask[sel] = 0
    return xs[sel], ys[sel], sel


# Remove a circular region from the mask to simulate missing observations

xs_pred, ys_pred, sel_pred = add_missing_circle(mask_france, (64, 64), 15)


# Display the partial sample

z_obs = sample * mask_france
plt.figure()
plt.imshow(z_obs, origin="lower", cmap="RdBu")
plt.title("partial sample")
plt.show()

# ##Inference

# Set up the debiased Whittle likelihood and the estimator

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid_france, periodogram)
debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)
estimator = Estimator(debiased_whittle)


# Estimate the parameters from the partial sample and display the fitted model

model_est = AmplitudeModel(SquaredExponentialModel(), sigma=0.9)
model_est.freeze_parameter("AmplitudeModel_sigma")
estimate = estimator(model_est, z_obs)
estimate

# ##Goodness-of-fit

# Assess the goodness of fit of the estimated model on the partial sample

gof = GoodnessOfFit(estimate, grid_france, SampleOnRectangularGrid(grid_france, z_obs))
fig = generate_goodness_of_fit_plots(gof)

# Display the diagnostic plots

display(HTML(fig.to_html(full_html=False, include_plotlyjs="cdn")))


# ##Interpolation

# Add a small nugget to the fitted model for computational stability

model_est = NuggetModel(model_est, nugget=0.001)


# Prepare the observed and prediction coordinates

xs, ys = np.mgrid[: shape[0], : shape[1]]
xs_obs, ys_obs = xs[mask_france], ys[mask_france]
x_obs = np.stack((xs_obs, ys_obs), -1)
x_pred = np.stack((xs_pred, ys_pred), -1)


# Predict the field in the missing region

y_pred = krige(model_est, x_obs, z_obs[mask_france].reshape(-1, 1), x_pred)


# Fill in the missing region and display the mapped sample

z_obs[sel_pred] = y_pred.flatten()
plt.figure()
plt.imshow(z_obs, origin="lower", cmap="RdBu")
plt.title("mapped sample")
plt.show()
