import matplotlib.pyplot as plt

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")
xp = BackendManager.get_backend()
rand = BackendManager.get_rand()

from debiased_spatial_whittle.api import (
    DebiasedWhittle,
    Estimator,
    ExpectedPeriodogram,
    Periodogram,
    RectangularGrid,
    SamplerOnRectangularGrid,
    SquaredExponentialModel,
)
from debiased_spatial_whittle.grids.old import ImgGrid


shape = (620, 620)

model = SquaredExponentialModel(rho=16, sigma=1)

p_obs = 0.9
mask_bernoulli = rand(*shape) <= p_obs

mask_france = ImgGrid(shape).get_new() * mask_bernoulli
print(f"Number of observations: {xp.sum(mask_france)}")
grid_france = RectangularGrid(shape, mask=mask_france)
sampler = SamplerOnRectangularGrid(model, grid_france)

sample = sampler()

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid_france, periodogram)
debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)
estimator = Estimator(debiased_whittle)

model_est = SquaredExponentialModel()
estimate = estimator(model_est, sample)
print(estimate)

plt.imshow(sample, origin="lower", cmap="Spectral")
plt.show()
