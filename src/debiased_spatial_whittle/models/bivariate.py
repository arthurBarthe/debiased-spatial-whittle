import numpy
from debiased_spatial_whittle.models.base import CovarianceModel, ModelParameter
from debiased_spatial_whittle.backend import BackendManager


xp = BackendManager.get_backend()


class BivariateUniformCorrelationModel(CovarianceModel):
    """
    This class defines the simple case of a bivariate covariance model where a given univariate covariance model is
    used in parallel to a uniform correlation parameter.

    Attributes
    ----------
    base_model: CovarianceModel
        Base univariate covariance model

    r: Parameter
        Correlation parameter, float between -1 and 1

    f: Parameter
        Amplitude ratio, float, positive

    Examples
    --------
    >>> from debiased_spatial_whittle.models.univariate import ExponentialModel
    >>> base_model = ExponentialModel(rho=12.)
    >>> bivariate_model = BivariateUniformCorrelationModel(base_model, r=0.3, f=2.)
    """

    r = ModelParameter(
        default=0.0, bounds=(-0.99, 0.99), doc="Correlation", latex_display="r"
    )
    f = ModelParameter(
        default=1.0, bounds=(1e-2, 1e2), doc="Amplitude ratio", latex_display="f"
    )

    def __init__(self, base_model: CovarianceModel, r=None, f=None, name=None):
        super().__init__((base_model,), r, f, name=name)

    @property
    def base_model(self):
        return self.children[0]

    @base_model.setter
    def base_model(self, model):
        raise AttributeError("Base model cannot be set")

    def compute(
        self, lags: xp.ndarray, r: xp.ndarray, f: xp.ndarray, *params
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
        child_params = params
        acv11 = self.base_model.compute(lags, *child_params)
        fill_in = xp.ones_like(r * f)
        column1 = xp.stack((acv11 * fill_in, acv11 * r * f), -1)
        column2 = xp.stack((acv11 * r * f, acv11 * fill_in * f**2), -1)
        return xp.stack((column1, column2), -1)


BivariateUniformCorrelation = BivariateUniformCorrelationModel


class BivariateNuggetModel(CovarianceModel):
    """
    Bivariate version that allows to add a nugget to a base covariance model.
    Each variate has its own nugget parameter, and the nuggets of the two
    variates can be correlated.

    The observed field is modelled as
    Y_i(x) = sqrt(1 - nugget_i) * S_i(x) + eps_i(x), where S is the base
    (smooth) bivariate field and eps is a white-noise vector, independent of
    S and across locations, with Var(eps_i) = nugget_i * Var(S_i) and
    Corr(eps_0, eps_1) = nugget_cor. The resulting covariance is:

    - diagonal: (1 - nugget_i) * C_ii(h) + nugget_i * var_i * 1{h = 0}
    - cross: sqrt((1 - nugget0) * (1 - nugget1)) * C_01(h)
      + nugget_cor * sqrt(nugget0 * nugget1 * var_0 * var_1) * 1{h = 0}

    nugget_cor = 0 corresponds to independent measurement errors (no zero-lag
    cross term), and nugget_cor = 1 to a nugget fully shared between the two
    variates.

    Properties
    ----------
    nugget0 : ModelParameter
        Proportion of variance explained by the nugget for variate 0
    nugget1 : ModelParameter
        Proportion of variance explained by the nugget for variate 1
    nugget_cor : ModelParameter
        Correlation between the nuggets of the two variates, between -1 and 1

    Examples
    --------
    >>> from debiased_spatial_whittle.models.univariate import ExponentialModel
    >>> from debiased_spatial_whittle.models.bivariate import BivariateUniformCorrelationModel
    >>> base_model = ExponentialModel(rho=25.)
    >>> bivariate_model = BivariateUniformCorrelationModel(base_model, r=0.2, f=1.)
    >>> model = BivariateNuggetModel(bivariate_model, nugget0=0.1, nugget1=0.2)
    >>> from debiased_spatial_whittle.backend import BackendManager
    >>> xp = BackendManager.get_backend()
    >>> print(model)
    >>> model(xp.array([[0., 1., 2.], [0., 0., 0.]]))
    """

    nugget0 = ModelParameter(
        default=0.0,
        bounds=(0, 1),
        doc="Nugget amplitude variate 0",
        latex_display=r"\delta_0",
    )
    nugget1 = ModelParameter(
        default=0.0,
        bounds=(0, 1),
        doc="Nugget amplitude variate 1",
        latex_display=r"\delta_1",
    )
    nugget_cor = ModelParameter(
        default=0.0,
        bounds=(-1, 1),
        doc="Correlation between the nuggets of the two variates",
        latex_display=r"\rho_\delta",
    )

    def __init__(
        self, base_model, nugget0=None, nugget1=None, nugget_cor=None, name=None
    ):
        super().__init__((base_model,), nugget0, nugget1, nugget_cor, name=name)

    @property
    def base_model(self):
        return self.children[0]

    def compute(
        self,
        lags: xp.ndarray,
        nugget0: xp.ndarray,
        nugget1: xp.ndarray,
        nugget_cor: xp.ndarray,
        *params,
    ) -> xp.ndarray:
        """Evaluate the bivariate base model covariance, adding the nuggets
        at zero lag for each component."""
        child_params = params
        n_spatial_dim = lags.shape[0]
        zero_lag = xp.zeros((n_spatial_dim, lags.shape[-1]))

        # Compute base model covariance
        cov = self.children[0].compute(lags, *child_params)

        # Add nugget to diagonal for each variate
        # cov shape: (..., 2, 2)
        # We need to add nugget_i * variance at zero lag to the (i, i) element
        variance_0 = self.children[0].compute(zero_lag, *child_params)[..., 0, 0]
        variance_1 = self.children[0].compute(zero_lag, *child_params)[..., 1, 1]

        # Create nugget matrix
        nugget_matrix = xp.zeros_like(cov)
        is_zero_lag = xp.all(lags == 0, 0)
        nugget_matrix[..., 0, 0] = is_zero_lag * nugget0 * variance_0
        nugget_matrix[..., 1, 1] = is_zero_lag * nugget1 * variance_1
        cross_nugget = (
            is_zero_lag
            * nugget_cor
            * xp.sqrt(nugget0 * nugget1 * variance_0 * variance_1)
        )
        nugget_matrix[..., 0, 1] = cross_nugget
        nugget_matrix[..., 1, 0] = cross_nugget

        # matrix applied to base covariance
        cross_scaling = xp.sqrt((1 - nugget0) * (1 - nugget1))
        mat = xp.array(
            [
                [1 - nugget0, cross_scaling],
                [cross_scaling, 1 - nugget1],
            ]
        )

        # Apply nugget and scale
        return mat * cov + nugget_matrix


class BivariateAmplitudeModel(CovarianceModel):
    """
    Bivariate version that applies amplitude scaling to a base covariance model.
    Each variate has its own sigma parameter.

    Properties
    ----------
    sigma_0 : ModelParameter
        Amplitude scaling parameter for variate 0
    sigma_1 : ModelParameter
        Amplitude scaling parameter for variate 1

    Examples
    --------
    >>> from debiased_spatial_whittle.models.univariate import ExponentialModel
    >>> from debiased_spatial_whittle.models.bivariate import BivariateUniformCorrelationModel
    >>> base_model = ExponentialModel(rho=12.)
    >>> bivariate_model = BivariateUniformCorrelationModel(base_model, r=0.3, f=2.)
    >>> model = BivariateAmplitudeModel(bivariate_model, sigma_0=2.0, sigma_1=1.5)
    """

    sigma_0 = ModelParameter(
        default=1.0, bounds=(0, xp.inf), doc="Amplitude parameter variate 0"
    )
    sigma_1 = ModelParameter(
        default=1.0, bounds=(0, xp.inf), doc="Amplitude parameter variate 1"
    )

    def __init__(self, base_model, sigma_0=None, sigma_1=None, name=None):
        super().__init__((base_model,), sigma_0, sigma_1, name=name)

    @property
    def base_model(self):
        return self.children[0]

    def compute(
        self, lags: xp.ndarray, sigma_0: xp.ndarray, sigma_1: xp.ndarray, *params
    ) -> xp.ndarray:
        """Evaluate the base model covariance scaled by the amplitudes of
        each component.

        The scaling is D @ cov @ D with D = diag(sigma_0, sigma_1), so the
        (i, j) entry is multiplied by sigma_i * sigma_j and correlations are
        preserved.
        """
        cov = self.children[0].compute(lags, *params)
        scaling = xp.array(
            [
                [sigma_0**2, sigma_0 * sigma_1],
                [sigma_0 * sigma_1, sigma_1**2],
            ]
        )
        scaling_expanded = xp.reshape(scaling, (1,) * (cov.ndim - 2) + (2, 2))
        return cov * scaling_expanded
