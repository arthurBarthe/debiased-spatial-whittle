# In this example, we estimate the parameters of an anisotropic covariance model from a simulated sample

# ##Imports

# Import the backend manager and select the numpy backend

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")

xp = BackendManager.get_backend()

# Import the tools of the package used in this example

from debiased_spatial_whittle.api import (
    AmplitudeModel,
    AnisotropicModel,
    DebiasedWhittle,
    Estimator,
    ExpectedPeriodogram,
    LeastSquareEstimator,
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


# ##Set up grid and model

# Define the grid and the true anisotropic covariance model, and display its parameters

grid = RectangularGrid((256, 256))
model = SquaredExponentialModel(rho=12.0)
model = AnisotropicModel(model, eta=1.7, phi=xp.pi / 4)
model = NuggetModel(model, nugget=1e-2)
model

# ##Sample from the model

# Simulate a sample from the model and display it

sampler = SamplerOnRectangularGrid(model, grid)
data = sampler()
data.show()

# ##Set up estimation

# Set up the periodogram and the expected periodogram

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid, periodogram)

# Define the model to estimate, with bounds on its parameters

base_est = SquaredExponentialModel(rho=10.0, name="sq")
base_est.set_parameter_bounds("rho", (5, 100))
model_est = AmplitudeModel(base_est, sigma=1.0, name="amp")
model_est.set_parameter_bounds("amp_sigma", (0.1, 10))
model_est = AnisotropicModel(model_est)

model_est_ = NuggetModel(model_est, nugget=1e-3)

# Set up the debiased Whittle likelihood

debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)

# ##Carry out least square fit

# Fit the model using least squares on the periodogram

least_square = LeastSquareEstimator(periodogram, expected_periodogram)
least_square(data, model_est_)

# ##Carry out Debiased Whittle fit

# Fit the model using the debiased Whittle likelihood and display the fitted model

estimator = Estimator(debiased_whittle)
estimator(model_est_, data)
model_est_

# ##Goodness-of-fit

# Assess the goodness of fit of the estimated model

gof = GoodnessOfFit(model_est_, grid, data)
fig = generate_goodness_of_fit_plots(gof)

# Display the diagnostic plots

display(HTML(fig.to_html(full_html=False, include_plotlyjs="cdn")))
