from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("cupy")

xp = BackendManager.get_backend()

from debiased_spatial_whittle.api import (
    AmplitudeModel,
    DebiasedWhittle,
    Estimator,
    ExponentialModel,
    ExpectedPeriodogram,
    LeastSquareEstimator,
    NuggetModel,
    Periodogram,
    RectangularGrid,
    SamplerOnRectangularGrid,
    SquaredExponentialModel,
)

import matplotlib.pyplot as plt

# ##Set up grid and model

grid = RectangularGrid((512, 512))
model_1 = AmplitudeModel(ExponentialModel(rho=5.0), sigma=xp.sqrt(1 / 3), name="amp1")
model_2 = AmplitudeModel(
    SquaredExponentialModel(rho=32.0), sigma=xp.sqrt(2 / 3), name="amp2"
)
model = model_1 + model_2
model = NuggetModel(model, nugget=1e-2)
model

# ##Sample from the model

sampler = SamplerOnRectangularGrid(model, grid)
data = sampler()

plt.figure()
plt.pcolor(data.get(), cmap="RdBu")
plt.show()

# ##Inference

model_1 = AmplitudeModel(ExponentialModel(rho=1.0), sigma=1 / 1.41, name="amp1")
model_2 = AmplitudeModel(SquaredExponentialModel(rho=2.0), sigma=1 / 1.41, name="amp2")
model = model_1 + model_2
model = NuggetModel(model, nugget=1e-2)
model.freeze_parameter("nugget")
print(model)

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid, periodogram)
debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)

least_squares = LeastSquareEstimator(periodogram, expected_periodogram, verbose=2)
least_squares(data, model)

estimator = Estimator(debiased_whittle)

estimator(model, data)
