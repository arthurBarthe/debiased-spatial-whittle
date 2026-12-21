# In this notebook we demonstrate the use of the Debiased Spatial Whittle for a simulated random field on an
# incomplete grid, where the sampling region follows the shape of the territory of France.

# ##Imports

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")
xp = BackendManager.get_backend()

from debiased_spatial_whittle.api import (
    AmplitudeModel,
    DebiasedWhittle,
    Estimator,
    ExpectedPeriodogram,
    Periodogram,
    RectangularGrid,
    SamplerOnRectangularGrid,
    SquaredExponentialModel,
)
from debiased_spatial_whittle.grids.old import ImgGrid

import matplotlib.pyplot as plt


# ##Model specification

base_model = SquaredExponentialModel(rho=15)
model = AmplitudeModel(base_model, sigma=0.9)

# ##Grid specification

shape = (512, 512)
mask_france = ImgGrid(shape).get_new()
grid_france = RectangularGrid(shape, mask=mask_france)
sampler = SamplerOnRectangularGrid(model, grid_france)

# ##Sample generation

sample = sampler()
plt.figure()
plt.imshow(sample, origin="lower", cmap="RdBu")
plt.show()

# ##Inference

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid_france, periodogram)
debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)
estimator = Estimator(debiased_whittle)

model_est = AmplitudeModel(SquaredExponentialModel(), sigma=0.9)
model_est.freeze_parameter("AmplitudeModel_sigma")

base_model.rho = xp.arange(5, 20)
print(debiased_whittle(sample, model))
