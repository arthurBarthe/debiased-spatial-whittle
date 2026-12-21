"""Covariance model for dual remote sensing data (two variates observed on
two distinct grids)."""

from debiased_spatial_whittle.models.base import CovarianceModel, ModelParameter
from debiased_spatial_whittle.backend import BackendManager

xp = BackendManager.get_backend()
solve = BackendManager.get_solve()


class DualRemoteSensingModel(CovarianceModel):
    """
    Class for the covariance model corresponding to a univariate field measured via two channels.

    This model represents the scenario where a single underlying spatial field is observed
    through two different measurement channels, each with its own independent noise. The
    covariance between the two channels is the covariance of the latent field, while each
    channel's variance additionally includes its own noise variance at zero lag.

    Attributes
    ----------
    base_model : CovarianceModel
        The covariance model of the underlying latent field
    sigma1 : ModelParameter
        Noise variance of channel 1, must be in (0.0, 1.0)
    sigma2 : ModelParameter
        Noise variance of channel 2, must be in (0.0, 1.0)

    Examples
    --------
    >>> from debiased_spatial_whittle.models.univariate import SquaredExponentialModel
    >>> latent_model = SquaredExponentialModel(rho=5.0)
    >>> model = DualRemoteSensingModel(latent_model, sigma1=0.1, sigma2=0.2)
    """

    sigma1 = ModelParameter(
        default=0.1,
        bounds=(0.0, 1.0),
        doc="Noise variance of channel 1",
        latex_display=r"\sigma_1",
    )
    sigma2 = ModelParameter(
        default=0.1,
        bounds=(0.0, 1.0),
        doc="Noise variance of channel 2",
        latex_display=r"\sigma_2",
    )

    def __init__(
        self, base_model: CovarianceModel, sigma1=None, sigma2=None, name=None
    ):
        super().__init__((base_model,), sigma1, sigma2, name=name)

    @property
    def base_model(self):
        return self.children[0]

    @base_model.setter
    def base_model(self, model):
        raise AttributeError("Base model cannot be set")

    def compute(
        self, lags: xp.ndarray, sigma1: xp.ndarray, sigma2: xp.ndarray, *params
    ) -> xp.ndarray:
        """
        Evaluates the covariance model at the passed lags. Since the model is bivariate,
        the returned array has two extra dimensions compared to the array lags, both of size
        two.

        Parameters
        ----------
        lags: ndarray
            lag array with shape (ndim, m1, m2, ..., mk)

        Returns
        -------
            Covariance values with shape (m1, m2, ..., mk, 2, 2)

        """
        acv = self.base_model.compute(lags, *params)
        zero_lag = xp.all(lags == 0, 0)
        column1 = xp.stack((acv + sigma1 * zero_lag, acv), -1)
        column2 = xp.stack((acv, acv + sigma2 * zero_lag), -1)
        return xp.stack((column1, column2), -1)

    def compute11(self, lags: xp.ndarray) -> xp.ndarray:
        """Covariance of the first sensor measurements (latent field plus
        sensor 1 noise)."""
        acv_latent = self.base_model(lags)
        return acv_latent + self.sigma1 * xp.all(lags == 0, 0)

    def compute22(self, lags: xp.ndarray) -> xp.ndarray:
        """Covariance of the second sensor measurements (latent field plus
        sensor 2 noise)."""
        acv_latent = self.base_model(lags)
        return acv_latent + self.sigma2 * xp.all(lags == 0, 0)

    def predict(
        self,
        x_obs: xp.ndarray,
        y_obs: xp.ndarray,
        x_pred: xp.ndarray,
        return_variance: bool = False,
        full_model: CovarianceModel = None,
    ):
        """
        Compute conditional mean at a set of locations x_pred given values y_obs observed at x_obs.

        Parameters
        ----------
        x_obs
            tuple of two arrays, each of shape (n_obs, d), the locations of the observations
            for channel 1 and channel 2
        y_obs
            tuple of two arrays, each of shape (n_obs, 1), the observed values for channel 1
            and channel 2
        x_pred
            shape (n_pred, d), array of locations where predicted values are requested
        return_variance
            If true, return the covariance matrix. Not implemented yet,
            raises NotImplementedError.
        full_model
            Covariance model of the data. Not implemented yet.

        Returns
        -------
        y_pred
            shape (n_pred, 1), array of predicted values
        """
        if return_variance:
            raise NotImplementedError("return_variance is not implemented yet.")
        x_obs1, x_obs2 = x_obs
        y_obs1, y_obs2 = y_obs

        # first component
        x_obs1 = xp.expand_dims(x_obs1, 1)
        # x_obs (n_obs, 1, d)
        lags_x1x1 = x_obs1 - xp.transpose(x_obs1, (1, 0, 2))
        # lags_x1x1 (n_obs, n_obs, d)
        cov_mat_x1x1 = self.compute11(xp.transpose(lags_x1x1, (2, 0, 1)))

        # second component
        x_obs2 = xp.expand_dims(x_obs2, 1)
        # x_obs (n_obs, 1, d)
        lags_x2x2 = x_obs2 - xp.transpose(x_obs2, (1, 0, 2))
        # lags_x2x2 (n_obs, n_obs, d)
        cov_mat_x2x2 = self.compute22(xp.transpose(lags_x2x2, (2, 0, 1)))

        # cross
        lags_x1x2 = x_obs1 - xp.transpose(x_obs2, (1, 0, 2))
        cov_mat_x1x2 = self.base_model(xp.transpose(lags_x1x2, (2, 0, 1)))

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
        sigma_xpx1 = self.base_model(xp.transpose(lags_xpx1, (2, 0, 1)))

        lags_xpx2 = x_pred - xp.transpose(x_obs2, (1, 0, 2))
        # lags_xpx2 (n_pred, n_obs, d)
        sigma_xpx2 = self.base_model(xp.transpose(lags_xpx2, (2, 0, 1)))

        sigma_yx = xp.concatenate((sigma_xpx1, sigma_xpx2), 1)
        # sigma_yx (n_pred, 2 * n_obs)

        weights = xp.transpose(solve(xp.transpose(cov_mat_xx), xp.transpose(sigma_yx)))
        # weights (n_pred, 2 * n_obs)
        y_pred = xp.matmul(weights, xp.concatenate((y_obs1, y_obs2), 0))
        return y_pred


DualRemoteSensing = DualRemoteSensingModel
