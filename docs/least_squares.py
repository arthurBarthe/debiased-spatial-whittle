from debiased_spatial_whittle.backend import BackendManager

BackendManager.set_backend("numpy")

xp = BackendManager.get_backend()

from debiased_spatial_whittle.api import (
    AmplitudeModel,
    DebiasedWhittle,
    Estimator,
    ExpectedPeriodogram,
    LeastSquareEstimator,
    NuggetModel,
    Periodogram,
    RectangularGrid,
    SamplerOnRectangularGrid,
    SquaredExponentialModel,
)

grid = RectangularGrid((512, 512))
model = AmplitudeModel(SquaredExponentialModel(rho=12.0), sigma=1.2)
model = NuggetModel(model, nugget=1e-2)
sampler = SamplerOnRectangularGrid(model, grid)
data = sampler()

periodogram = Periodogram()
expected_periodogram = ExpectedPeriodogram(grid, periodogram)

base_est = SquaredExponentialModel(rho=10.0, name="sq")
base_est.set_parameter_bounds("sq_rho", (5, 100))
model_est = AmplitudeModel(base_est, sigma=1.0, name="amp")
model_est.set_parameter_bounds("amp_sigma", (0.1, 10))
model_est_ = NuggetModel(model_est, nugget=1e-1)

debiased_whittle = DebiasedWhittle(periodogram, expected_periodogram)

least_square = LeastSquareEstimator(periodogram, expected_periodogram)
least_square(data, model_est_)
print(base_est.rho, model_est.sigma, model_est_.nugget)
print(debiased_whittle(data, model_est_))


estimator = Estimator(debiased_whittle)
estimator(model_est_, data)
print(base_est.rho, model_est.sigma, model_est_.nugget)
print(debiased_whittle(data, model_est_))

model_est.sigma = 1
p = periodogram(data)
ep = expected_periodogram(model_est_)
print(xp.sqrt(xp.mean(p / ep)))

model_est.sigma = xp.sqrt(xp.mean(p / ep))
print(debiased_whittle(data, model_est_))
