# In this notebook we demonstrate the use of the Debiased Spatial Whittle for a simulated random field on an
# incomplete grid, where the sampling region follows the shape of the territory of France.

# ##Imports

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")
xp = BackendManager.get_backend()

import matplotlib.pyplot as plt
from debiased_spatial_whittle.models.spectral import SpectralMatern
from debiased_spatial_whittle.models.univariate import Matern32Model
from debiased_spatial_whittle.grids.base import RectangularGrid, FourierGrid
from debiased_spatial_whittle.sampling.simulation import SamplerOnRectangularGrid
from debiased_spatial_whittle.inference.periodogram import (
    Periodogram,
    ExpectedPeriodogram,
)
from debiased_spatial_whittle.inference.likelihood import Estimator, DebiasedWhittle
from debiased_spatial_whittle.grids.old import ImgGrid
from debiased_spatial_whittle.sampling.samples import FourierValues


# ##Model specification

model = Matern32Model(rho=15)
lags = xp.zeros((2,))
model(lags)
# ##Grid specification

shape = (512, 512)
mask_france = ImgGrid(shape).get_new()
grid_france = RectangularGrid(shape, mask=mask_france)
sampler = SamplerOnRectangularGrid(model, grid_france)

# ##Sample generation

z = sampler()
plt.figure()
plt.imshow(z, origin="lower", cmap="RdBu")
plt.show()

# ##Inference

periodogram = Periodogram()
f_grid = FourierGrid(grid_france)
periodogram_values = FourierValues(f_grid, periodogram(z))
plt.figure()
plt.imshow(periodogram_values, origin="lower", cmap="RdBu")
plt.show()

expected_periodogram = ExpectedPeriodogram(grid_france, periodogram)
debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)
estimator = Estimator(debiased_whittle)

model_est = Matern32Model()
model_est.set_parameter_bounds("Matern32Model_rho", (1.0, 100.0))
model_est.set_parameter_bounds("Matern32Model_sigma", (0.1, 10.0))
# model_est.set_parameter_bounds("SpectralMatern_nu", (.1, 10.))
estimate = estimator(model_est, z, opt_callback=lambda *args, **kwargs: print(*args))

print(estimate)
