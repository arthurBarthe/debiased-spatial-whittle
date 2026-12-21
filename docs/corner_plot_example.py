"""
Example script demonstrating the corner_plot_variance_of_estimates function.

This script creates a corner plot showing the distribution of parameter estimates
for a BivariateUniformCorrelationModel model applied to a SquaredExponentialModel.
"""

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("torch")
BackendManager.device = "cuda:0"
xp = BackendManager().get_backend()

from debiased_spatial_whittle.api import (
    AmplitudeModel,
    AnisotropicModel,
    BivariateUniformCorrelationModel,
    ExponentialModel,
    Matern32Model,
    RectangularGrid,
    SquaredExponentialModel,
)
from debiased_spatial_whittle.models.base import (
    LogScaleReparameterizedModel,
    SumCovarianceModel,
)
from debiased_spatial_whittle.models.bivariate import BivariateNuggetModel
from debiased_spatial_whittle.models.univariate import RationalQuadraticModel
from debiased_spatial_whittle.inference.diagnostics import (
    corner_plot_variance_of_estimates,
)

# Create grid with nvars=2 for multivariate
grid = RectangularGrid((128, 128), nvars=2)

# Create a RationalQuadraticModel with an amplitude
base = RationalQuadraticModel(rho=8, alpha=1.2)
base.set_parameter_bounds("alpha", (0.1, 10.0))
base.display_subscript = "S"
model = AmplitudeModel(base, sigma=0.8)

model = AnisotropicModel(model, eta=1)
model.set_parameter_bounds("eta", (0.1, 10))
model.freeze_parameter("phi")

# Apply BivariateUniformCorrelationModel
bivariate_model = BivariateUniformCorrelationModel(model, r=0.5, f=1.0)
bivariate_model.freeze_parameter("f")
bivariate_model.display_subscript = "B"

bivariate_model = BivariateNuggetModel(bivariate_model, nugget0=1e-2, nugget1=1e-2)
bivariate_model.freeze_parameter("nugget0")
bivariate_model.freeze_parameter("nugget1")

print(bivariate_model)

# Log Transform on some of the range parameter
bivariate_model_log = LogScaleReparameterizedModel(
    bivariate_model, (True, True, False, False, True, False, True, True, True)
)


# Create the corner plot with larger size
fig = corner_plot_variance_of_estimates(
    bivariate_model_log, grid, width=1200, height=1200, n_sims=100, n_estimates=250
)

# Display the figure
fig.show()
