# In this example, we demonstrate the use of the Spatial Debiased Whittle for inference from data observe within
# a circular region

# ##Imports

from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")
xp = BackendManager.get_backend()

from debiased_spatial_whittle.api import (
    AmplitudeModel,
    DebiasedWhittle,
    Estimator,
    ExponentialModel,
    ExpectedPeriodogram,
    NuggetModel,
    Periodogram,
    RectangularGrid,
    SamplerOnRectangularGrid,
    SquaredExponentialModel,
)
from debiased_spatial_whittle.models import TaperedCovarianceModel, WendlandTaper

import matplotlib.pyplot as plt


# ##Model Specification

base_model = SquaredExponentialModel(rho=8, name="basemodel")
model = AmplitudeModel(base_model, sigma=0.9, name="amp")

# ##Grid specification

m = 256
shape = (m * 1, m * 1)
grid = RectangularGrid(shape)

# ##Sample generation

sampler = SamplerOnRectangularGrid(model, grid)
sample = sampler()

# ##Inference

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid, periodogram)
debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)
estimator = Estimator(debiased_whittle, use_gradients=False)

base_est = SquaredExponentialModel(rho=1.0, name="basemodel")
base_est.set_parameter_bounds("rho", (1.0, 100.0))
model_est = AmplitudeModel(base_est, sigma=0.9, name="amp")
model_est.freeze_parameter("amp_sigma")

taper = WendlandTaper(range=64, type="C6")
model_est = TaperedCovarianceModel(model_est, taper=taper)


estimate = estimator(model_est, sample)
print(model)
print(model_est)

plt.imshow(sample, origin="lower", cmap="Spectral")
plt.show()

# plot of taper
x = xp.arange(0, 256, 0.1)
y = taper(x.reshape((1, -1)))
plt.figure()
plt.plot(x, y)
plt.show()

# figure with true expected periodogram and expected periodogram of the tapered covariance
true_ep = expected_periodogram(model)
tapered_ep = expected_periodogram(TaperedCovarianceModel(model, taper=taper))

fftshift, ifftshift = BackendManager.get_fftshift_methods()
plt.figure()
plt.subplot(131)
plt.imshow(10 * xp.log10(fftshift(true_ep)))
plt.subplot(132)
plt.imshow(10 * xp.log10(fftshift(tapered_ep)))
plt.subplot(133)
plt.imshow(fftshift(tapered_ep / true_ep))
plt.show()
