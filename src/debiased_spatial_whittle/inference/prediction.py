"""Prediction (kriging) interfaces and exact Gaussian process implementations.

This module defines two predictor interfaces:

- :class:`UnivariatePredictor`: prediction of a single field from
  observations at known locations;
- :class:`BivariatePredictor`: prediction of a latent field observed
  through two channels on distinct location sets.

and two exact implementations:

- :class:`ExactGP`: exact GP regression (simple kriging) for a univariate
  field with known covariance model;
- :class:`ExactGPbivariate`: exact GP regression for a latent field
  observed through two noisy channels (dual remote sensing).
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from debiased_spatial_whittle.backend import BackendManager

if TYPE_CHECKING:
    from debiased_spatial_whittle.models.base import CovarianceModel
    from debiased_spatial_whittle.models.dual_remote_sensing import (
        DualRemoteSensingModel,
    )

xp = BackendManager.get_backend()
solve = BackendManager.get_solve()


class UnivariatePredictor(ABC):
    """Interface for univariate prediction from observations at known locations."""

    @abstractmethod
    def predict(
        self,
        x_obs: xp.ndarray,
        y_obs: xp.ndarray,
        x_pred: xp.ndarray,
    ) -> xp.ndarray:
        """Compute the conditional mean at x_pred given observations at x_obs.

        Parameters
        ----------
        x_obs
            shape (n_obs, d), locations where observations are made
        y_obs
            shape (n_obs, 1), observed values
        x_pred
            shape (n_pred, d), locations where predictions are requested

        Returns
        -------
        y_pred
            shape (n_pred, 1), predicted values
        """
        raise NotImplementedError()


class BivariatePredictor(ABC):
    """Interface for bivariate prediction from two channels on distinct location sets."""

    @abstractmethod
    def predict(
        self,
        x_obs: tuple,
        y_obs: tuple,
        x_pred: xp.ndarray,
    ) -> xp.ndarray:
        """Compute the conditional mean at x_pred given two-channel observations.

        Parameters
        ----------
        x_obs
            tuple of two arrays, each of shape (n_obs, d), the observation
            locations of channel 1 and channel 2
        y_obs
            tuple of two arrays, each of shape (n_obs, 1), the observed
            values of channel 1 and channel 2
        x_pred
            shape (n_pred, d), locations where predictions are requested

        Returns
        -------
        y_pred
            shape (n_pred, 1), predicted values of the latent field
        """
        raise NotImplementedError()


class ExactGP(UnivariatePredictor):
    """Exact Gaussian process regression (simple kriging) with a known covariance model.

    Parameters
    ----------
    model
        Covariance model of the observed field.
    """

    def __init__(self, model: "CovarianceModel"):
        self.model = model

    def predict(
        self,
        x_obs: xp.ndarray,
        y_obs: xp.ndarray,
        x_pred: xp.ndarray,
    ) -> xp.ndarray:
        """Compute the conditional mean at x_pred given observations at x_obs.

        Parameters
        ----------
        x_obs
            shape (n_obs, d), locations where observations are made
        y_obs
            shape (n_obs, 1), observed values
        x_pred
            shape (n_pred, d), locations where predictions are requested

        Returns
        -------
        y_pred
            shape (n_pred, 1), predicted values
        """
        x_obs = xp.expand_dims(x_obs, 1)
        # x_obs (n_obs, 1, d)
        lags_xx = x_obs - xp.transpose(x_obs, (1, 0, 2))
        # lags_xx (n_obs, n_obs, d)

        cov_mat_xx = self.model(xp.transpose(lags_xx, (2, 0, 1)))
        # cov_mat_xx (n_obs, n_obs)

        x_pred = xp.expand_dims(x_pred, 1)
        # x_pred (n_pred, 1, d)

        lags_yx = x_pred - xp.transpose(x_obs, (1, 0, 2))
        # lags_yx (n_pred, n_obs, d)

        sigma_yx = self.model(xp.transpose(lags_yx, (2, 0, 1)))
        # sigma_yx (n_pred, n_obs)

        weights = xp.transpose(solve(xp.transpose(cov_mat_xx), xp.transpose(sigma_yx)))
        # weights (n_pred, n_obs)
        y_pred = xp.matmul(weights, y_obs)
        return y_pred


class ExactGPbivariate(BivariatePredictor):
    """Exact GP regression for a latent field observed through two noisy channels.

    Parameters
    ----------
    model
        Dual remote sensing covariance model of the two measurement channels.
    """

    def __init__(self, model: "DualRemoteSensingModel"):
        self.model = model

    def predict(
        self,
        x_obs: tuple,
        y_obs: tuple,
        x_pred: xp.ndarray,
    ) -> xp.ndarray:
        """Compute the conditional mean of the latent field at x_pred.

        Parameters
        ----------
        x_obs
            tuple of two arrays, each of shape (n_obs, d), the observation
            locations of channel 1 and channel 2
        y_obs
            tuple of two arrays, each of shape (n_obs, 1), the observed
            values of channel 1 and channel 2
        x_pred
            shape (n_pred, d), locations where predictions are requested

        Returns
        -------
        y_pred
            shape (n_pred, 1), predicted values of the latent field
        """
        x_obs1, x_obs2 = x_obs
        y_obs1, y_obs2 = y_obs

        # first component
        x_obs1 = xp.expand_dims(x_obs1, 1)
        # x_obs1 (n_obs, 1, d)
        lags_x1x1 = x_obs1 - xp.transpose(x_obs1, (1, 0, 2))
        # lags_x1x1 (n_obs, n_obs, d)
        cov_mat_x1x1 = self.model.compute11(xp.transpose(lags_x1x1, (2, 0, 1)))

        # second component
        x_obs2 = xp.expand_dims(x_obs2, 1)
        # x_obs2 (n_obs, 1, d)
        lags_x2x2 = x_obs2 - xp.transpose(x_obs2, (1, 0, 2))
        # lags_x2x2 (n_obs, n_obs, d)
        cov_mat_x2x2 = self.model.compute22(xp.transpose(lags_x2x2, (2, 0, 1)))

        # cross
        lags_x1x2 = x_obs1 - xp.transpose(x_obs2, (1, 0, 2))
        cov_mat_x1x2 = self.model.base_model(xp.transpose(lags_x1x2, (2, 0, 1)))

        cov_mat_xx = xp.concatenate(
            (
                xp.concatenate((cov_mat_x1x1, cov_mat_x1x2), 1),
                xp.concatenate((xp.transpose(cov_mat_x1x2), cov_mat_x2x2), 1),
            ),
            0,
        )
        # cov_mat_xx (2 * n_obs, 2 * n_obs)

        x_pred = xp.expand_dims(x_pred, 1)
        # x_pred (n_pred, 1, d)

        lags_xpx1 = x_pred - xp.transpose(x_obs1, (1, 0, 2))
        # lags_xpx1 (n_pred, n_obs, d)
        sigma_xpx1 = self.model.base_model(xp.transpose(lags_xpx1, (2, 0, 1)))

        lags_xpx2 = x_pred - xp.transpose(x_obs2, (1, 0, 2))
        # lags_xpx2 (n_pred, n_obs, d)
        sigma_xpx2 = self.model.base_model(xp.transpose(lags_xpx2, (2, 0, 1)))

        sigma_yx = xp.concatenate((sigma_xpx1, sigma_xpx2), 1)
        # sigma_yx (n_pred, 2 * n_obs)

        weights = xp.transpose(solve(xp.transpose(cov_mat_xx), xp.transpose(sigma_yx)))
        # weights (n_pred, 2 * n_obs)
        y_pred = xp.matmul(weights, xp.concatenate((y_obs1, y_obs2), 0))
        return y_pred
