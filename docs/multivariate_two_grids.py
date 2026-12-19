# In this example, the two random fields sampling locations do not overlap. Yet we are able to estimate
# the correlation parameter. Note that we would not be able to do so if the lengthscale parameter were close to zero.

# ##Imports

import numpy as np
import matplotlib.pyplot as plt

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")

from debiased_spatial_whittle.models.univariate import SquaredExponentialModel
from debiased_spatial_whittle.models.bivariate import BivariateUniformCorrelation
from debiased_spatial_whittle.inference.multivariate_periodogram import Periodogram
from debiased_spatial_whittle.inference.periodogram import ExpectedPeriodogram
from debiased_spatial_whittle.inference.likelihood import MultivariateDebiasedWhittle
from debiased_spatial_whittle.grids.base import RectangularGrid
from debiased_spatial_whittle.sampling.simulation import (
    MultivariateSamplerOnRectangularGrid,
)

# ##Grid specification

shape = (256, 256)
mask = np.random.rand(*shape, 2) > 0.2
x = np.arange(shape[0])
mask[..., 0] = np.mod(x, 40) <= 20
mask[..., 1] = np.mod(x, 40) > 20
g = RectangularGrid(shape, mask=mask, nvars=2)

# ##Model definition

m = SquaredExponentialModel(rho=12.0)
bvm = BivariateUniformCorrelation(m, r=0.5, f=1.9)
bvm

# ##Sample generation

s = MultivariateSamplerOnRectangularGrid(bvm, g, p=2)
data = s()

fig = plt.figure()
ax = fig.add_subplot(1, 2, 1)
ax.imshow(data.values[..., 0], cmap="Spectral")
ax = fig.add_subplot(1, 2, 2)
ax.imshow(data.values[..., 1], cmap="Spectral")
plt.show()

# ##Inference

p = Periodogram()
p.fold = True

ep = ExpectedPeriodogram(g, p)
db = MultivariateDebiasedWhittle(p, ep)

rs = np.linspace(-0.95, 0.95, 100)
lkhs = np.zeros_like(rs)

bvm.unfreeze()
for i, r in enumerate(rs):
    bvm.r = r
    lkhs[i] = db(data, bvm)

plt.figure()
plt.plot(rs, lkhs, "-")
plt.xlabel("correlation coefficient")
plt.ylabel("profile negative log-likelihood")
plt.show()
