# In this notebook we demonstrate the use of the Debiased Spatial Whittle for a simulated random field on an
# incomplete grid, where the sampling region follows the shape of the territory of France.

# ##Imports

# Import the tools used in this example

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")

from debiased_spatial_whittle.api import (
    AmplitudeModel,
    DebiasedWhittle,
    Estimator,
    ExpectedPeriodogram,
    FourierGrid,
    Matern32Model,
    Periodogram,
    RectangularGrid,
    SamplerOnRectangularGrid,
)

from debiased_spatial_whittle.grids.old import ImgGrid
from debiased_spatial_whittle.sampling.samples import FourierValues

# Import the goodness-of-fit tools and HTML display helpers

from debiased_spatial_whittle.inference.diagnostics import (
    GoodnessOfFit,
    generate_goodness_of_fit_plots,
)
from IPython.display import HTML, display


# ##Model specification

# Define the true covariance model and display its parameters

model = Matern32Model(rho=15)
model

# ##Grid specification

# Define the sampling grid with the mask of France and create a sampler

shape = (512, 512)
mask_france = ImgGrid(shape).get_new()
grid_france = RectangularGrid(shape, mask=mask_france)
sampler = SamplerOnRectangularGrid(model, grid_france)

# ##Sample generation

# Simulate a realization of the field and display it

z = sampler()
z.show()

# ##Inference

# Compute the periodogram of the sample and display it in log scale with fftshift

periodogram = Periodogram()
f_grid = FourierGrid(grid_france)
periodogram_values = FourierValues(f_grid, periodogram(z))
periodogram_values.show()

# Set up the expected periodogram, the debiased Whittle likelihood and the estimator

expected_periodogram = ExpectedPeriodogram(grid_france, periodogram)
debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)
estimator = Estimator(debiased_whittle)

# Estimate the parameters of the model from the sample and display the fitted model

model_est = AmplitudeModel(Matern32Model(), sigma=1.0)
model_est.set_parameter_bounds("Matern32Model_rho", (1.0, 100.0))
model_est.set_parameter_bounds("AmplitudeModel_sigma", (0.1, 10.0))
estimate = estimator(model_est, z)
estimate

# ##Goodness-of-fit

# Assess the goodness of fit of the estimated model

gof = GoodnessOfFit(estimate, grid_france, z)
fig = generate_goodness_of_fit_plots(gof)

# Display the diagnostic plots

display(HTML(fig.to_html(full_html=False, include_plotlyjs="cdn")))
