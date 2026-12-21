from debiased_spatial_whittle.backend import BackendManager

xp = BackendManager.get_backend()
assert_allclose = BackendManager.get_assert_allclose()

import numpy as np


from debiased_spatial_whittle.sampling.simulation import (
    MultivariateSamplerOnRectangularGrid,
)
from debiased_spatial_whittle.models.univariate import ExponentialModel
from debiased_spatial_whittle.models.bivariate import BivariateUniformCorrelationModel
from debiased_spatial_whittle.grids.base import RectangularGrid
from debiased_spatial_whittle.inference.periodogram import ExpectedPeriodogram
from debiased_spatial_whittle.inference.multivariate_periodogram import Periodogram


class TestEpFullGrid:
    grid = RectangularGrid((64, 64), nvars=2)
    base_model = ExponentialModel(rho=2)
    bvm = BivariateUniformCorrelationModel(base_model, r=0.3, f=2.5)

    def test_compare_to_average_periodiogram(self):
        sampler = MultivariateSamplerOnRectangularGrid(self.bvm, self.grid, p=2)
        p_computer = Periodogram()
        avg_per = 0
        for i in range(10000):
            sample_i = sampler()
            p_value = xp.to_cpu(p_computer(sample_i))
            avg_per = i / (i + 1) * avg_per + 1 / (i + 1) * p_value
        ep_computer = ExpectedPeriodogram(self.grid, p_computer)
        ep = ep_computer(self.bvm)
        # for this model and grid (full grid), the expected periodogram is real-valued
        assert_allclose(np.real(avg_per), np.real(ep), rtol=0.2, atol=1)
