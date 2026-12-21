# In this example, we demonstrate the use of the Spatial Debiased Whittle for inference from data observe within
# a circular region

# ##Imports

# Import the tools used in this example

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")
xp = BackendManager.get_backend()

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

# Import the goodness-of-fit tools and HTML display helpers

from debiased_spatial_whittle.inference.diagnostics import (
    GoodnessOfFit,
    generate_goodness_of_fit_plots,
)
from IPython.display import HTML, display

# ##Model Specification

# Define the true covariance model with a small nugget and display its parameters

model = NuggetModel(
    AmplitudeModel(SquaredExponentialModel(rho=10), sigma=0.9), nugget=0.01
)
model

# ##Grid specification

# Define a circular sampling region on the grid

m = 256
shape = (m * 1, m * 1)
x_0, y_0, diameter = m // 2, m // 2, m
x, y = xp.meshgrid(xp.arange(shape[0]), xp.arange(shape[1]), indexing="ij")
circle = ((x - x_0) ** 2 + (y - y_0) ** 2) <= 1 / 4 * diameter**2
circle = circle * 1.0
grid_circle = RectangularGrid(shape, mask=circle)

# ##Sample generation

# Simulate a sample within the circular region and display it

sampler = SamplerOnRectangularGrid(model, grid_circle)
sample = sampler()
sample.show()

# ##Inference

# Set up the debiased Whittle likelihood and the estimator

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid_circle, periodogram)
debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)
estimator = Estimator(debiased_whittle, use_gradients=False)

# Estimate the range and nugget parameters from the sample and display the fitted model

base_est = AmplitudeModel(SquaredExponentialModel(), sigma=0.9)
base_est.freeze_parameter("AmplitudeModel_sigma")
model_est = NuggetModel(base_est, nugget=0.01)
model_est.set_parameter_bounds("nugget", (1e-3, 1e-1))
estimate = estimator(model_est, sample)
estimate

# ##Goodness-of-fit

# Assess the goodness of fit of the estimated model

gof = GoodnessOfFit(estimate, grid_circle, sample)
fig = generate_goodness_of_fit_plots(gof)

# Display the diagnostic plots

display(HTML(fig.to_html(full_html=False, include_plotlyjs="cdn")))
