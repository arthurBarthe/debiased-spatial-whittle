import numpy
from debiased_spatial_whittle.models.base import (
    CovarianceModel,
    LeafCovarianceModel,
    ModelParameter,
)
from debiased_spatial_whittle.backend import BackendManager


xp = BackendManager.get_backend()


class ExponentialModel(LeafCovarianceModel):
    """
    Implements the unit-variance Exponential covariance model (Matern with nu = 1/2).

    The variance is 1; use AmplitudeModel to scale the covariance.

    Attributes
    ----------
    rho: ModelParameter
        length scale parameter

    Examples
    --------
    >>> model = ExponentialModel(rho=5)
    >>> model(xp.array([[0., 1.], [0., 0.]]))
    array([1.        , 0.81873075])
    >>> model.rho = 3
    >>> model.rho
    3
    >>> model.rho.bounds
    (0, inf)
    >>> model.free_parameter_names
    ('ExponentialModel_rho',)
    """

    rho = ModelParameter(
        default=1.0, bounds=(0, numpy.inf), doc="Range parameter", latex_display=r"\rho"
    )

    def __init__(self, rho=None, name=None):
        super().__init__(rho, name=name)

    def compute(self, lags: xp.ndarray, rho: xp.ndarray) -> xp.ndarray:
        """Evaluate the exponential covariance function at the given lags."""
        d = xp.sqrt(xp.sum(lags**2, 0)) / rho
        return xp.exp(-d)


class SquaredExponentialModel(LeafCovarianceModel):
    """
    Implements the unit-variance Squared Exponential covariance model, or Gaussian covariance model.

    The variance is 1; use AmplitudeModel to scale the covariance.

    Attributes
    ----------
    rho: ModelParameter
        length scale parameter

    Examples
    --------
    >>> model = SquaredExponentialModel(rho=5)
    >>> model(xp.array([[0., 1.], [0., 0.]]))
    array([1.        , 0.98019867])
    """

    rho = ModelParameter(
        default=1.0, bounds=(0, xp.inf), doc="Range parameter", latex_display=r"\rho"
    )

    def __init__(self, rho=None, name=None):
        super().__init__(rho, name=name)

    def compute(self, lags: xp.ndarray, rho: xp.ndarray) -> xp.ndarray:
        """Evaluate the squared exponential (Gaussian) covariance function at
        the given lags."""
        d = xp.sum(lags**2, 0) / (2 * rho**2)
        return xp.exp(-d)


class MaternModel(LeafCovarianceModel):
    """
    Implements the unit-variance Matern covariance model.

    The variance is 1; use AmplitudeModel to scale the covariance.
    Closed forms are available for nu in {1/2, 3/2, 5/2}; for other values
    of nu, use SpectralMaternModel.

    The smoothness parameter nu is structural: it is fixed at construction
    and is not an optimizable model parameter, since the closed form is
    selected based on its value.

    Attributes
    ----------
    rho: ModelParameter
        length scale parameter of the kernel

    nu: float
        smoothness parameter, one of {1/2, 3/2, 5/2}

    Examples
    --------
    >>> model = MaternModel(rho=5, nu=1.5)
    >>> model = MaternModel(rho=10, nu=2.5)
    """

    _NUS = (0.5, 1.5, 2.5)

    rho = ModelParameter(
        default=1.0, bounds=(0, xp.inf), doc="Range parameter", latex_display=r"\rho"
    )

    def __init__(self, rho=None, nu=None, name=None):
        if nu is None:
            raise ValueError(
                f"nu must be one of {self._NUS}; for other values use SpectralMaternModel."
            )
        match = [n for n in self._NUS if abs(float(nu) - n) < 1e-8]
        if not match:
            raise ValueError(
                f"nu must be one of {self._NUS}; for other values use SpectralMaternModel."
            )
        super().__init__(rho, name=name)
        self.nu = match[0]

    def compute(self, lags: xp.ndarray, rho: xp.ndarray) -> xp.ndarray:
        """Evaluate the Matern covariance function at the given lags."""
        d = xp.sqrt(xp.sum(lags**2, 0))
        if self.nu == 0.5:
            return xp.exp(-d / rho)
        if self.nu == 1.5:
            temp = numpy.sqrt(3) * d / rho
            return (1 + temp) * xp.exp(-temp)
        temp = numpy.sqrt(5) * d / rho
        return (1 + temp + temp**2 / 3) * xp.exp(-temp)


class Matern32Model(MaternModel):
    """
    Implements the unit-variance Matern covariance kernel with smoothness parameter 3/2.

    Alias of MaternModel(nu=1.5). The variance is 1; use AmplitudeModel to
    scale the covariance.

    Examples
    --------
    >>> model = Matern32Model(rho=5)
    """

    def __init__(self, rho=None, name=None):
        super().__init__(rho, nu=1.5, name=name)


class Matern52Model(MaternModel):
    """
    Implements the unit-variance Matern covariance kernel with smoothness parameter 5/2.

    Alias of MaternModel(nu=2.5). The variance is 1; use AmplitudeModel to
    scale the covariance.

    Examples
    --------
    >>> model = Matern52Model(rho=10)
    """

    def __init__(self, rho=None, name=None):
        super().__init__(rho, nu=2.5, name=name)


class RationalQuadraticModel(LeafCovarianceModel):
    """
    Implements the unit-variance Rational Quadratic Covariance Kernel.

    The variance is 1; use AmplitudeModel to scale the covariance.

    Attributes
    ----------
    rho: ModelParameter
        length scale parameter of the kernel

    alpha: ModelParameter
        alpha parameter of the kernel

    Examples
    --------
    >>> model = RationalQuadraticModel(rho=20, alpha=1.5)
    """

    rho = ModelParameter(
        default=1.0, bounds=(0.0, xp.inf), doc="Range parameter", latex_display=r"\rho"
    )
    alpha = ModelParameter(
        default=1.0, bounds=(0, xp.inf), doc="Alpha parameter", latex_display=r"\alpha"
    )

    def __init__(self, rho=None, alpha=None, name=None):
        super().__init__(rho, alpha, name=name)

    def compute(self, lags: xp.array, rho: xp.ndarray, alpha: xp.ndarray) -> xp.ndarray:
        """Evaluate the rational quadratic covariance function at the given
        lags."""
        d2 = xp.sum(lags**2, 0) / (2 * rho**2)
        return (1 + d2 / alpha) ** (-alpha)


class NuggetModel(CovarianceModel):
    """
    Allows to add a nugget to a base covariance model. The nugget parameter is between 0 and 1 and characterises the
    proportion of the variance due to the nugget. For instance, if the base model has variance 2, using a Nugget model
    on top with nugget parameter 0.1 will result in a model whose variance is still 2, but with a nugget of 0.2.

    Properties
    ----------
    nugget: ModelParameter
        Proportion of variance explained by the nugget

    Examples
    --------
    >>> model = SquaredExponentialModel(rho=12)
    >>> model(xp.array([[0., 1., 2.]]))
    array([1.        , 0.9965338 , 0.98620712])
    >>> model = NuggetModel(model, nugget=0.1)
    >>> model(xp.array([[0., 1., 2.]]))
    array([1.        , 0.89688042, 0.88758641])
    """

    nugget = ModelParameter(
        default=0.0, bounds=(0, 1), doc="Nugget amplitude", latex_display=r"\delta"
    )

    def __init__(self, base_model, nugget=None, name=None):
        super().__init__((base_model,), nugget, name=name)

    @property
    def base_model(self):
        return self.children[0]

    def compute(self, lags: xp.ndarray, nugget: xp.ndarray, *params) -> xp.ndarray:
        """Evaluate the covariance function of the base model, adding the
        nugget at zero lag."""
        child_params = params
        n_spatial_dim = lags.shape[0]
        zero_lag = xp.zeros((n_spatial_dim,))
        variance = self.children[0].compute(zero_lag, *child_params)
        return xp.all(lags == 0, 0) * nugget * variance + (1 - nugget) * self.children[
            0
        ].compute(lags, *child_params)


class AnisotropicModel(CovarianceModel):
    """
    Allows to define an anisotropic model based on a base isotropic model via a scaling + rotation transform.
    Dimension 2.

    Attributes
    ----------
    base_model: ModelInterface
        Underlying covariance modelCovariance model

    eta: ModelParameter
        Scaling factor

    phi: ModelParameter
        Rotation angle

    Examples
    --------
    >>> base_model = SquaredExponentialModel(rho=10)
    >>> model = AnisotropicModel(base_model, eta=1.5, phi=xp.pi / 3)
    """

    eta = ModelParameter(default=1, bounds=(0, xp.inf), latex_display=r"\eta")
    phi = ModelParameter(default=0, bounds=(0, xp.pi / 2), latex_display=r"\phi")

    def __init__(self, base_model, eta=None, phi=None, name=None):
        super().__init__((base_model,), eta, phi, name=name)

    @property
    def base_model(self):
        return self.children[0]

    def _scaling_matrix(self, eta):
        row_1 = xp.stack((eta, xp.array(0.0)))
        row_2 = xp.stack((xp.array(0.0), 1 / eta))
        return xp.stack((row_1, row_2), axis=0)

    def _rotation_matrix(self, phi):
        row_1 = xp.stack((xp.cos(phi), -xp.sin(phi)))
        row_2 = xp.stack((xp.sin(phi), xp.cos(phi)))
        return xp.stack((row_1, row_2), axis=0)

    def compute(
        self, lags: xp.ndarray, eta: xp.ndarray, phi: xp.ndarray, *params
    ) -> xp.ndarray:
        """Evaluate the anisotropic covariance function obtained by scaling
        and rotating the lags of the base model.

        Exact zero lags are perturbed by a tiny amount so that the transformed
        norm remains differentiable with respect to eta and phi under
        automatic differentiation; non-zero lags are left unchanged.
        """
        zero_lag = xp.all(lags == 0, axis=0)
        lags = lags + zero_lag * 1e-8
        child_params = params
        lags = xp.swapaxes(lags, 0, -1)
        lags = xp.expand_dims(lags, -1)
        lags = xp.matmul(self._rotation_matrix(phi), lags)
        lags = xp.matmul(self._scaling_matrix(eta), lags)
        lags = xp.squeeze(lags, -1)
        lags = xp.swapaxes(lags, 0, -1)
        return self.children[0].compute(lags, *child_params)


class AmplitudeModel(CovarianceModel):
    """
    A model that applies an amplitude scaling to a base covariance model.
    The covariance is scaled by sigma^2.

    Leaf covariance models are unit-variance, so this is the way to set the
    variance of a model.

    Attributes
    ----------
    sigma : ModelParameter
        Amplitude scaling parameter

    base_model : CovarianceModel
        The base covariance model to scale

    Examples
    --------
    >>> base_model = ExponentialModel(rho=5)
    >>> model = AmplitudeModel(base_model, sigma=2.0)
    """

    sigma = ModelParameter(
        default=1.0,
        bounds=(0, xp.inf),
        doc="Amplitude parameter",
        latex_display=r"\sigma",
    )

    def __init__(self, base_model, sigma=None, name=None):
        super().__init__((base_model,), sigma, name=name)

    @property
    def base_model(self):
        return self.children[0]

    def compute(self, lags: xp.ndarray, sigma: xp.ndarray, *params) -> xp.ndarray:
        """Evaluate the base model covariance scaled by the amplitude sigma."""
        return sigma**2 * self.children[0].compute(lags, *params)
