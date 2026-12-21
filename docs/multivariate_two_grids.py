# In this example, the two random fields sampling locations do not overlap. Yet we are able to estimate
# the correlation parameter. Note that we would not be able to do so if the lengthscale parameter were close to zero.

# ##Imports

# Import numpy and matplotlib

import numpy as np
import matplotlib.pyplot as plt

# Import the backend manager and select the numpy backend

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")

# Import the tools of the package used in this example

from debiased_spatial_whittle.api import (
    BivariateUniformCorrelationModel,
    ExpectedPeriodogram,
    MultivariateDebiasedWhittle,
    MultivariatePeriodogram,
    MultivariateSamplerOnRectangularGrid,
    RectangularGrid,
    SquaredExponentialModel,
)

# ##Grid specification

# Define two complementary sampling masks on a bivariate grid

shape = (256, 256)
mask = np.random.rand(*shape, 2) > 0.2
x = np.arange(shape[0])
mask[..., 0] = np.mod(x, 40) <= 20
mask[..., 1] = np.mod(x, 40) > 20
g = RectangularGrid(shape, mask=mask, nvars=2)

# ##Model definition

# Define the true model with a correlation of 0.5 between the two components and display it

m = SquaredExponentialModel(rho=12.0)
bvm = BivariateUniformCorrelationModel(m, r=0.5, f=1.9)
bvm

# ##Sample generation

# Simulate a bivariate sample from the model

s = MultivariateSamplerOnRectangularGrid(bvm, g, p=2)
data = s()

# Display both components of the sample

fig = plt.figure()
ax = fig.add_subplot(1, 2, 1)
ax.imshow(data.values[..., 0], cmap="Spectral")
ax = fig.add_subplot(1, 2, 2)
ax.imshow(data.values[..., 1], cmap="Spectral")
plt.show()

# ##Inference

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

bvm.unfreeze()
for i, r in enumerate(rs):
    bvm.r = r
    lkhs[i] = db(data, bvm)

# Display the profile likelihood of the correlation parameter

plt.figure()
plt.plot(rs, lkhs, "-")
plt.xlabel("correlation coefficient")
plt.ylabel("profile negative log-likelihood")
plt.show()
