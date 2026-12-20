# We simulate from a 3d exponential covariance model and estimate its parameters from the simulation

# ##Imports

import matplotlib.pyplot as plt
from IPython.display import HTML
from debiased_spatial_whittle.api import (
    DebiasedWhittle,
    Estimator,
    ExpectedPeriodogram,
    NuggetModel,
    Periodogram,
    RectangularGrid,
    SamplerOnRectangularGrid,
    SquaredExponentialModel,
)
from debiased_spatial_whittle.utils import video_plot_3d

# ##Grid and model specification

n = (32, 32, 256)
grid = RectangularGrid(n)

model = SquaredExponentialModel(rho=8.0, sigma=0.8)
model = NuggetModel(model, nugget=0.0001)
model

# ##Sample generation

sampler = SamplerOnRectangularGrid(model, grid)
z = sampler()

anim = video_plot_3d(z.values, get_title=lambda i: "", cmap="Spectral")
plt.close()
HTML(anim.to_jshtml())

# ##Inference

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid, periodogram)
debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)
estimator = Estimator(debiased_whittle, use_gradients=False)

model_est = SquaredExponentialModel(rho=2.0, sigma=1)
model_est = NuggetModel(model_est, nugget=0.0001)
model_est.fix_parameter("nugget")

estimator(model_est, z)
model_est
