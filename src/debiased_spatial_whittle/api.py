"""Curated imports of the most commonly used tools of the package.

This module provides a single entry point for the tools most often used
in notebooks and examples, so imports can be kept short, e.g.:

    from debiased_spatial_whittle.api import (
        RectangularGrid,
        SamplerOnRectangularGrid,
        Periodogram,
        Estimator,
        ExponentialModel,
    )

Only the core modeling, sampling and inference tools are included;
specialized utilities remain available from their own modules.
"""

from debiased_spatial_whittle.backend import BackendManager
from debiased_spatial_whittle.grids.base import FourierGrid, RectangularGrid
from debiased_spatial_whittle.inference.least_squares import LeastSquareEstimator
from debiased_spatial_whittle.inference.likelihood import (
    DebiasedWhittle,
    Estimator,
    MultivariateDebiasedWhittle,
)
from debiased_spatial_whittle.inference.multivariate_periodogram import (
    Periodogram as MultivariatePeriodogram,
)
from debiased_spatial_whittle.inference.periodogram import (
    ExpectedPeriodogram,
    Periodogram,
)
from debiased_spatial_whittle.inference.prediction import ExactGP, ExactGPbivariate
from debiased_spatial_whittle.models.bivariate import (
    BivariateUniformCorrelationModel,
    BivariateUniformCorrelation,
)
from debiased_spatial_whittle.models.dual_remote_sensing import (
    DualRemoteSensingModel,
    DualRemoteSensing,
)
from debiased_spatial_whittle.models.univariate import (
    AmplitudeModel,
    AnisotropicModel,
    ExponentialModel,
    Matern32Model,
    MaternModel,
    NuggetModel,
    SquaredExponentialModel,
)
from debiased_spatial_whittle.sampling.simulation import (
    MultivariateSamplerOnRectangularGrid,
    SamplerOnRectangularGrid,
)

__all__ = [
    "AmplitudeModel",
    "AnisotropicModel",
    "BackendManager",
    "BivariateUniformCorrelation",
    "BivariateUniformCorrelationModel",
    "DebiasedWhittle",
    "DualRemoteSensing",
    "DualRemoteSensingModel",
    "Estimator",
    "ExactGP",
    "ExactGPbivariate",
    "ExponentialModel",
    "ExpectedPeriodogram",
    "FourierGrid",
    "LeastSquareEstimator",
    "Matern32Model",
    "MaternModel",
    "MultivariateDebiasedWhittle",
    "MultivariatePeriodogram",
    "MultivariateSamplerOnRectangularGrid",
    "NuggetModel",
    "Periodogram",
    "RectangularGrid",
    "SamplerOnRectangularGrid",
    "SquaredExponentialModel",
]
