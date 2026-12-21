from debiased_spatial_whittle.backend import BackendManager

xp = BackendManager.get_backend()
inv = BackendManager.get_inv()
from numpy.linalg import eig

from debiased_spatial_whittle.models.base import CovarianceModel
from debiased_spatial_whittle.inference.likelihood import (
    DebiasedWhittle,
    MultivariateDebiasedWhittle,
    Estimator,
)
from debiased_spatial_whittle.sampling.samples import SampleOnRectangularGrid
from typing import Union
from collections import namedtuple


class TemporaryModel:
    """Context manager that temporarily fixes the parameters of a model,
    restoring their previous values on exit.

    Attributes
    ----------
    model: CovarianceModel
        Model whose parameters are temporarily fixed.
    free_params
        Free parameter names of the model before fixing.
    fixed_parameters: dict
        Mapping of parameter names to the values they are fixed to.
    """

    def __init__(self, model: CovarianceModel, fixed_parameters: dict):
        self.model = model
        self.free_params = model.free_parameter_names
        self.fixed_parameters = fixed_parameters
        self._frozen_params = []

    def __enter__(self):
        for p_name, p_value in self.fixed_parameters.items():
            if not self.model.set_parameter(p_name, p_value):
                raise ValueError(f"Parameter '{p_name}' not found in model.")
            if not self.model.freeze_parameter(p_name):
                raise ValueError(f"Could not freeze parameter '{p_name}'.")
            self._frozen_params.append(p_name)
        return self.model

    def __exit__(self, exc_type, exc_val, exc_tb):
        for p_name in self._frozen_params:
            resolved = self.model._resolve_parameter(p_name)
            if resolved is not None:
                owner, local_name = resolved
                if local_name in owner._frozen_parameters:
                    owner._frozen_parameters.remove(local_name)


HypothesisTestResult = namedtuple(
    "HypothesisTestResult", ("lkh_ratio", "max_eig", "p_value", "test_result")
)


class FixedParametersHT:
    """
    Class for the design of a Hypothesis Test that involves nested models where the null
    hypothesis is obtained by fixing some parameters of a full model.

    The test is based on the likelihood ratio theory of
    Vuong (1989), "Likelihood Ratio Tests for Model Selection and Non-Nested
    Hypotheses", *Econometrica*, 57(2), 307-333, DOI: 10.2307/1912557,
    specifically Theorem 7.2.

    .. warning::
        This implementation is still under development. It is currently only
        correct for the case of a single fixed parameter, and when that
        parameter is the first in the model's parameter ordering.

    Attributes
    ----------
    full_model: CovarianceModel
        Full model under the alternative hypothesis.
    null_parameters: dict
        Mapping of parameter names to the values they are fixed to under the null hypothesis.
    likelihood: DebiasedWhittle or MultivariateDebiasedWhittle
        Likelihood used in the test.
    estimator: Estimator
        Estimator used to fit the full and null models.
    """

    def __init__(
        self,
        full_model: CovarianceModel,
        null_parameters: dict,
        likelihood: Union[DebiasedWhittle, MultivariateDebiasedWhittle],
    ):
        self.full_model = full_model
        self.null_parameters = null_parameters
        self.likelihood = likelihood
        self.estimator = Estimator(likelihood)

    def _sample_generalized_chi_squared(self, lambdas):
        n = lambdas.shape[0]
        zs = xp.random.randn(1000, n)
        lambdas = lambdas.reshape((n, 1))
        sample = xp.matmul(zs**2, lambdas)
        return sample

    def __call__(self, z: xp.array, level=0.05):
        """Perform the hypothesis test on the data ``z`` at the given level.

        Parameters
        ----------
        z: ndarray
            Sampled data.
        level: float, default=0.05
            Significance level of the test.
        """
        if isinstance(z, SampleOnRectangularGrid):
            n_points = xp.prod(xp.array(z.grid.n))
        else:
            n_points = xp.prod(xp.array(z.shape))
        params = self.full_model.free_parameter_names
        with TemporaryModel(self.full_model, dict()) as full_model:
            self.estimator(full_model, z)
            lkh_full = self.likelihood(z, full_model)
        with TemporaryModel(self.full_model, self.null_parameters) as null_model:
            params_null = null_model.free_parameter_names
            self.estimator(null_model, z)
            lkh_null = self.likelihood(z, null_model)
            h_null = self.likelihood.fisher(null_model, params_null)
            h_full = self.likelihood.fisher(null_model, params)
            j_full = self.likelihood.jmatrix_sample(null_model, params)
        lkh_ratio = -(lkh_full - lkh_null) * n_points
        h_full_inv = inv(h_full)
        h_null_inv = xp.pad(inv(h_null), ((1, 0), (1, 0)))
        w_matrix = n_points / 2 * xp.matmul(j_full, -h_null_inv + h_full_inv)
        eigenvalues = eig(w_matrix)[0]
        sample_dist = self._sample_generalized_chi_squared(eigenvalues)
        test = lkh_ratio > xp.quantile(sample_dist, 1 - level)
        p_value = xp.mean(lkh_ratio <= sample_dist)
        return HypothesisTestResult(
            lkh_ratio, xp.max(xp.abs(eigenvalues)), p_value, test
        )
