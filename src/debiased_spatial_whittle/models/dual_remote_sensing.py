"""Covariance model for dual remote sensing data (two variates observed on
two distinct grids)."""

from debiased_spatial_whittle.models.base import CovarianceModel, ModelParameter
from debiased_spatial_whittle.backend import BackendManager

xp = BackendManager.get_backend()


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
        Compute conditional mean at x_pred given two-channel observations.

        Delegates to
        :class:`~debiased_spatial_whittle.inference.prediction.ExactGPbivariate`;
        kept for backward compatibility.
        """
        if return_variance:
            raise NotImplementedError("return_variance is not implemented yet.")
        if full_model is not None:
            raise NotImplementedError("full_model is not implemented yet.")
        from debiased_spatial_whittle.inference.prediction import ExactGPbivariate

        return ExactGPbivariate(self).predict(x_obs, y_obs, x_pred)


DualRemoteSensing = DualRemoteSensingModel
