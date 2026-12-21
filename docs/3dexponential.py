# We simulate from a 3d exponential covariance model and estimate its parameters from the simulation

# ##Imports

# Import the tools used in this example

import matplotlib.pyplot as plt
from IPython.display import HTML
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
from debiased_spatial_whittle.utils import video_plot_3d

# ##Grid and model specification

# Define the 3D grid

n = (32, 32, 256)
grid = RectangularGrid(n)

# Define the true covariance model and display its parameters

model = AmplitudeModel(SquaredExponentialModel(rho=8.0), sigma=0.8)
model = NuggetModel(model, nugget=0.0001)
model

# ##Sample generation

# Simulate a 3D realization of the field

sampler = SamplerOnRectangularGrid(model, grid)
z = sampler()

# Display an animation of the sample along the third dimension

anim = video_plot_3d(z.values, get_title=lambda i: "", cmap="Spectral")
plt.close()
HTML(anim.to_jshtml())

# ##Inference

# Set up the debiased Whittle likelihood and the estimator

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid, periodogram)
debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)
estimator = Estimator(debiased_whittle, use_gradients=False)

# Define the model to estimate, fixing the nugget, and fit it to the sample

model_est = AmplitudeModel(SquaredExponentialModel(rho=2.0), sigma=1.0)
model_est = NuggetModel(model_est, nugget=0.0001)
model_est.freeze_parameter("nugget")

estimator(model_est, z)
model_est
