# In this example, we demonstrate the use of the Spatial Debiased Whittle for inference from data observe within
# a circular region

# ##Imports

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")
xp = BackendManager.get_backend()

from debiased_spatial_whittle.api import (
    DebiasedWhittle,
    Estimator,
    ExpectedPeriodogram,
    Periodogram,
    RectangularGrid,
    SamplerOnRectangularGrid,
    SquaredExponentialModel,
)

import matplotlib.pyplot as plt

# ##Model Specification

model = SquaredExponentialModel(rho=10, sigma=0.9)

# ##Grid specification

m = 256
shape = (m * 1, m * 1)
x_0, y_0, diameter = m // 2, m // 2, m
x, y = xp.meshgrid(xp.arange(shape[0]), xp.arange(shape[1]), indexing="ij")
circle = ((x - x_0) ** 2 + (y - y_0) ** 2) <= 1 / 4 * diameter**2
circle = circle * 1.0
grid_circle = RectangularGrid(shape, mask=circle)

# ##Sample generation

sampler = SamplerOnRectangularGrid(model, grid_circle)
sample = sampler()

# ##Inference

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid_circle, periodogram)
debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)
estimator = Estimator(debiased_whittle, use_gradients=False)

model_est = SquaredExponentialModel(sigma=0.9)
model_est.fix_parameter("sigma")
estimate = estimator(model_est, sample)
print("Estimated range parameter:", model_est.rho)

plt.imshow(sample, origin="lower", cmap="Spectral")
plt.show()
