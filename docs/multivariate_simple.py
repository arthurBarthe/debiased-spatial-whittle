# Here we demonstrate a simple case of two random fields uniformely correlated and estimation using the
# multivariate version of the Debiased Whittle likelihood

# ##Imports

# Import numpy and matplotlib

import numpy as np
import matplotlib.pyplot as plt

# Import the backend manager and select the numpy backend

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")

# Import the tools of the package used in this example

from debiased_spatial_whittle.api import (
    AmplitudeModel,
    BivariateUniformCorrelationModel,
    Estimator,
    ExpectedPeriodogram,
    Matern32Model,
    MultivariateDebiasedWhittle,
    MultivariatePeriodogram,
    MultivariateSamplerOnRectangularGrid,
    RectangularGrid,
)

# ##Grid specification

# Define a grid for a bivariate random field, using the argument nvars=2

g = RectangularGrid((128, 128), nvars=2)


# ##Model specification

# Define the true model with a correlation of 0.8 between the two components and display it

m = Matern32Model(rho=8)
bvm = BivariateUniformCorrelationModel(m, r=0.8, f=1.5)
bvm

# ##Sample generation

# Simulate a bivariate sample from the model

s = MultivariateSamplerOnRectangularGrid(bvm, g, p=2)
data = s()

# Display both components of the sample

fig = plt.figure()
ax = fig.add_subplot(1, 2, 1)
ax.imshow(data.values[..., 0], cmap="inferno")
ax = fig.add_subplot(1, 2, 2)
ax.imshow(data.values[..., 1], cmap="inferno")
plt.show()

# ##Profile likelihood plot for the correlation parameter

# Set up the multivariate periodogram

p = MultivariatePeriodogram()
p.fold = True

# Set up the expected periodogram and the multivariate debiased Whittle likelihood

ep = ExpectedPeriodogram(g, p)
db = MultivariateDebiasedWhittle(p, ep)

# Define a grid of correlation values and the array to store the likelihoods

rs = np.linspace(-0.95, 0.95, 100)
lkhs = np.zeros_like(rs)

# Evaluate the likelihood for each value of the correlation parameter

for i, r in enumerate(rs):
    bvm.r = r
    lkhs[i] = db(data, bvm)

# Display the profile likelihood

plt.figure()
plt.plot(rs, lkhs, "-")
plt.xlabel("correlation coefficient")
plt.ylabel("profile negative log-likelihood")
plt.show()

# ##Inference

# Set up the estimator

estimator = Estimator(db)

# Define the model to estimate, with bounds on its parameters

base_est = Matern32Model(rho=1, name="matern32")
base_est.set_parameter_bounds("matern32_rho", (0.1, 100))
m_est = AmplitudeModel(base_est, sigma=1.0, name="amp")
m_est.set_parameter_bounds("amp_sigma", (0.1, 10))
bvm_est = BivariateUniformCorrelationModel(m_est, r=0.0, f=1.0)

# Fit the model to the sample and display the fitted model

estimator(bvm_est, data)
bvm_est
