# In this example, we test the isotropy of an anisotropic covariance model
# using a likelihood ratio hypothesis test.

# ## Imports

# Import the backend manager and select the numpy backend

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")

xp = BackendManager.get_backend()

# Import the tools of the package used in this example

from debiased_spatial_whittle.api import (
    AmplitudeModel,
    AnisotropicModel,
    DebiasedWhittle,
    ExpectedPeriodogram,
    Periodogram,
    RectangularGrid,
    SamplerOnRectangularGrid,
    SquaredExponentialModel,
)

from debiased_spatial_whittle.inference.hypothesis_tests import FixedParametersHT

# ## Set up grid and true model

# Define the grid and the true anisotropic covariance model with eta != 1
# (anisotropic), so that the null hypothesis eta = 1 (isotropy) is false.

grid = RectangularGrid((256, 256))
model = SquaredExponentialModel(rho=12.0, name="sq")
model = AmplitudeModel(model, sigma=1.2, name="amp")
model = AnisotropicModel(model, eta=1.7, phi=xp.pi / 4, name="aniso")

# ## Sample from the model

sampler = SamplerOnRectangularGrid(model, grid)
data = sampler()

# ## Set up the likelihood

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid, periodogram)
debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)

# ## Set up the hypothesis test

# Define the model to be tested. The null hypothesis fixes eta = 1,
# which corresponds to an isotropic model.

base_est = SquaredExponentialModel(rho=10.0, name="sq")
base_est.set_parameter_bounds("sq_rho", (5, 100))
model_est = AmplitudeModel(base_est, sigma=1.0, name="amp")
model_est.set_parameter_bounds("amp_sigma", (0.1, 10))
model_est = AnisotropicModel(model_est, name="aniso")
model_est.set_parameter_bounds("aniso_eta", (0.5, 2.0))
model_est.set_parameter_bounds("aniso_phi", (0, xp.pi / 2))

# The null hypothesis: eta = 1 (isotropy). Note that "aniso_eta" is the
# first parameter of the model, as required by the current implementation.

null_parameters = {"aniso_eta": 1.0}

ht = FixedParametersHT(model_est, null_parameters, debiased_whittle)

# ## Carry out the hypothesis test

result = ht(data, level=0.05)

print(f"Likelihood ratio: {result.lkh_ratio}")
print(f"Max eigenvalue: {result.max_eig}")
print(f"P-value: {result.p_value}")
print(f"Reject null hypothesis (eta = 1)? {result.test_result}")
