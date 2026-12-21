import sys, warnings
from typing import Tuple

from functools import lru_cache
from scipy.stats import multivariate_normal

from debiased_spatial_whittle.caching import Freezable, ban_if_frozen, lru_cache_frozen
from debiased_spatial_whittle.models.tapers import CovarianceTaper
from debiased_spatial_whittle.models.base import CovarianceModel, SeparableModel
from debiased_spatial_whittle.models.bivariate import BivariateUniformCorrelationModel
from debiased_spatial_whittle.models.tapered import TaperedCovarianceModel
from debiased_spatial_whittle.grids.base import RectangularGrid
from debiased_spatial_whittle.backend import BackendManager
from debiased_spatial_whittle.sampling.samples import SampleOnRectangularGrid

xp = BackendManager.get_backend()
fftn, ifftn = BackendManager.get_fft_methods()
randn = BackendManager.get_randn()
arange = BackendManager.get_arange()


def prod_list(l: Tuple[int]):
    """Return the product of the elements of a sequence (1 for an empty sequence)."""
    l = list(l)
    if l == []:
        return 1
    else:
        return l[0] * prod_list(l[1:])


class SamplerOnRectangularGrid(Freezable):
    """
    Class that allows to define efficient samplers on rectangular grids for fixed models.

    Attributes
    ----------
    model: CovarianceModel
        Covariance model used for sampling.

    grid: RectangularGrid
        Grid on which we wish to sample

    n_sims: int
        Simulations can be carried out in 'blocks'. This parameter allows to choose how many
        i.i.d. samples are generated in each block computation.

    f: ndarray
        Spectral amplitudes

    Notes
    -----
    This sampler accounts for the grid's mask by setting missing values to zero.

    Examples
    --------
    >>> from debiased_spatial_whittle.models.univariate import ExponentialModel
    >>> from debiased_spatial_whittle.grids.base import RectangularGrid
    >>> model = ExponentialModel(rho=12., sigma=1.)
    >>> grid = RectangularGrid((256, 128))
    >>> sampler = SamplerOnRectangularGrid(model, grid)
    >>> sample = sampler()
    >>> sample.shape
    (256, 128)
    """

    def __init__(
        self, model: CovarianceModel, grid: RectangularGrid, tol: float = 0.01
    ):
        """
        Parameters
        ----------
        model: CovarianceModel
            Model from which we wish to sample

        grid: RectangularGrid
            Grid on which we wish to sample
        tol: float
            Tolerance level. The circulant embedding method embeds the covariance matrix into a circulant matrix, which
            is then diagonal in the Fourier domain. However, the circulant embedding might not be non-negative definite.
            This results in negative values on the diagonal. We compute the absolute value of the sum of negative values,
            and the sum of positive values. If the ratio of the two is greater than the tolerance level, we raise
            an error.
        """
        if grid.nvars > 1:
            raise ValueError(
                f"This sampler is for univariate grids. This grid has {grid.nvars} variates."
            )
        self.model = model
        self.grid = grid
        self.sampling_grid = grid
        self._f = None
        self._n_sims = 1
        self._i_sim = 0
        self._z = None
        self.tol = tol
        try:
            self.spectral_amplitudes
        except:
            print("up-sampling")
            n = tuple(2 * n for n in self.grid.n)
            self.sampling_grid = RectangularGrid(n, grid.delta)
        super().__init__()
        self.freeze()

    @property
    def model(self) -> CovarianceModel:
        """Model from which we sample"""
        return self._model

    @model.setter
    @ban_if_frozen
    def model(self, value: CovarianceModel):
        self._model = value
        self._f = None
        self._i_sim = 0

    @property
    def grid(self) -> RectangularGrid:
        """Sampling grid"""
        return self._grid

    @grid.setter
    @ban_if_frozen
    def grid(self, value: RectangularGrid):
        self._grid = value
        self._f = None
        self._i_sim = 0

    @property
    def n_sims(self):
        """number of simulations in each block computation. By increasing this value, one allows parallel simulation,
        at the expense of increased memory usage."""
        return self._n_sims

    @n_sims.setter
    def n_sims(self, value: int):
        self._n_sims = value

    @property
    @lru_cache_frozen
    def spectral_amplitudes(self):
        """Spectral amplitudes of the covariance matrix on the circulant embedded grid."""
        if self._f is None:
            cov = self.sampling_grid.autocov(self.model)
            f = prod_list(self.sampling_grid.n) * ifftn(cov)
            f = xp.real(f)
            if self._get_level(f) > self.tol:
                raise ValueError(
                    f"Embedding is not positive definite, {self._get_level(f)} > {self.tol}"
                )
            self._f = xp.maximum(f, xp.zeros_like(f))
        return self._f

    def _get_level(self, amplitudes: xp.ndarray):
        negative = xp.sum(xp.abs(amplitudes[amplitudes < 0]))
        positive = xp.sum(amplitudes[amplitudes > 0])
        return negative / positive

    def __call__(self) -> SampleOnRectangularGrid:
        """
        Samples a realization of a Gaussian Process specified by
        the provided covariance model, on the provided rectangular grid.

        Returns
        -------
        sample
            Sample values corresponding to the grid and covariance model. Shape is equal to the n attribute of grid.

        Raises
        ------
        ValueError
            If a non-negative definite circulant embedding could not be achieved. In that case a solution
            is to increase the grid size.
        """
        if self._i_sim % self.n_sims == 0:
            f = self.spectral_amplitudes
            shape = f.shape + (self.n_sims,)
            e = randn(*shape) + 1j * randn(*shape)
            f = xp.expand_dims(f, -1)
            z = xp.sqrt(xp.maximum(f, xp.zeros_like(f))) * e
            z_inv = (
                1
                / xp.sqrt(xp.array(prod_list(self.sampling_grid.n)))
                * xp.real(fftn(z, axes=tuple(range(self.sampling_grid.ndim))))
            )
            for i, n in enumerate(self.grid.n):
                z_inv = xp.take(z_inv, arange(n), i)
            self._z = z_inv * xp.expand_dims(self.grid.mask, -1)
        result = self._z[..., self._i_sim % self._n_sims]
        self._i_sim += 1
        return SampleOnRectangularGrid(self.grid, result)


class MultivariateSamplerOnRectangularGrid:
    """
    Implements circulant embedding for multivariate random fields, as proposed by Chan & Wood (1999).

    Attributes
    ----------
    p: int
        Number of variates of the model.
    sampling_grid: RectangularGrid
        Grid on which the field is sampled.
    tol: float
        Tolerance used in the circulant embedding.
    spatial_axes: tuple
        Spatial axes of the sampling grid.
    """

    def __init__(
        self, model: CovarianceModel, grid: RectangularGrid, p: int, tol: float = 0.001
    ):
        """
        Parameters
        ----------
        model
            Model from which we sample
        grid
            Sampling grid
        p
            Number of variates of the model
        tol
            Tolerance used in the circulant embedding
        """
        self.model = model
        self.grid = grid
        self.p = p
        self.sampling_grid = grid
        self.tol = tol

    @property
    def model(self) -> CovarianceModel:
        """Model from which we sample"""
        return self._model

    @model.setter
    def model(self, value: CovarianceModel):
        self._model = value

    @property
    def grid(self) -> RectangularGrid:
        """Sampling grid"""
        return self._grid

    @grid.setter
    def grid(self, value: RectangularGrid):
        self._grid = value

    @property
    def spatial_axes(self):
        """Spatial axes of the sampling grid."""
        return tuple(range(self.grid.ndim))

    @lru_cache
    def compute_spectral_decomposition(self):
        """Compute the eigenvalue decomposition of the spectral density of
        the sampling grid, used for circulant embedding sampling."""
        # cov shape (2 * n1 - 1, 2 * n2 - 1, p, p)
        cov = self.sampling_grid.autocov(self.model)
        f = prod_list(self.sampling_grid.n) * ifftn(cov, axes=self.spatial_axes)
        return xp.linalg.eigh(f)

    def _get_level(self, amplitudes: xp.ndarray):
        negative = xp.sum(xp.abs(amplitudes[amplitudes < 0]))
        positive = xp.sum(amplitudes[amplitudes > 0])
        return negative / positive

    def _sample(self):
        # lambdas shape (p, ), r_matrix shape (p, p)
        lambdas, r_matrix = self.compute_spectral_decomposition()
        if self._get_level(lambdas) > self.tol:
            raise ValueError(
                "Embedding is not positive definite within the tolerance level."
            )
        lambdas = xp.maximum(lambdas, xp.array(0.0))
        shape = self.sampling_grid.n + (1, self.p)
        # e shape (n1, ..., nd, p, 1)
        e = randn(*lambdas.shape) + 1j * randn(*lambdas.shape)
        y = xp.expand_dims(xp.sqrt(lambdas) * e, -1)
        y = xp.matmul(r_matrix, y)
        w = (
            1
            / xp.sqrt(xp.array(prod_list(self.sampling_grid.n)))
            * xp.real(fftn(y, axes=self.spatial_axes))
        )
        for i, n in enumerate(self.grid.n):
            w = xp.take(w, arange(n), i)
        # remove extra dimensions
        # TODO dirty, clean this somehow
        w = xp.squeeze(w, -1)
        return w * self.grid.mask

    def __call__(self) -> xp.ndarray:
        """
        Generate a realization from the specified covariance model on the grid.

        Returns
        -------
        sample
            Simulated sample.
        """
        sample = self._sample()
        return SampleOnRectangularGrid(self.grid, sample)


class SamplerOnRectangularGridTapered(SamplerOnRectangularGrid):
    """
    Class that allows to define efficient samplers on rectangular grids for tapered covariance models.

    This sampler automatically converts a base covariance model into a tapered covariance model
    using the specified taper function. This is useful for creating sparse covariance matrices
    while preserving the overall structure of the base model.

    Attributes
    ----------
    model: CovarianceModel
        Original covariance model (before tapering)

    tapered_model: TaperedCovarianceModel
        The tapered version of the original model

    taper: CovarianceTaper
        The taper function used to modify the covariance

    grid: RectangularGrid
        Grid on which we wish to sample

    tol: float
        Tolerance level for circulant embedding

    Notes
    -----
    This sampler accounts for the grid's mask by setting missing values to zero.
    The tapering is applied to the covariance model before sampling.

    Examples
    --------
    >>> from debiased_spatial_whittle.models.univariate import ExponentialModel
    >>> from debiased_spatial_whittle.models.tapers import WendlandTaper
    >>> from debiased_spatial_whittle.grids.base import RectangularGrid
    >>> model = ExponentialModel(rho=12., sigma=1.)
    >>> grid = RectangularGrid((256, 128))
    >>> taper = WendlandTaper(range=10.0)
    >>> sampler = SamplerOnRectangularGridTapered(model, grid, taper)
    >>> sample = sampler()
    >>> sample.shape
    (256, 128)
    """

    def __init__(
        self,
        model: CovarianceModel,
        grid: RectangularGrid,
        taper: CovarianceTaper = None,
        taper_range: float = None,
        tol: float = 0.01,
    ):
        """
        Parameters
        ----------
        model: CovarianceModel
            Original covariance model from which we wish to sample

        grid: RectangularGrid
            Grid on which we wish to sample

        taper: CovarianceTaper, optional
            Taper function to apply to the covariance model. If None,
            a default WendlandTaper is used.

        taper_range: float, optional
            Range parameter for the taper function. Required if taper is None.

        tol: float
            Tolerance level for circulant embedding. The circulant embedding method
            embeds the covariance matrix into a circulant matrix, which is then
            diagonal in the Fourier domain. However, the circulant embedding might
            not be non-negative definite. This results in negative values on the
            diagonal. We compute the absolute value of the sum of negative values,
            and the sum of positive values. If the ratio of the two is greater than
            the tolerance level, we raise an error.
        """
        # Import taper classes if needed
        if taper is None:
            if taper_range is None:
                raise ValueError("taper_range must be specified when taper is None")
            from debiased_spatial_whittle.models.tapers import WendlandTaper

            taper = WendlandTaper(range=taper_range)

        # Create tapered model
        self._original_model = model
        self._taper = taper
        tapered_model = TaperedCovarianceModel(model, taper)

        # Initialize parent class with tapered model
        super().__init__(tapered_model, grid, tol)

    @property
    def original_model(self) -> CovarianceModel:
        """Original covariance model (before tapering)"""
        return self._original_model

    @property
    def taper(self) -> CovarianceTaper:
        """Taper function used for the covariance model"""
        return self._taper

    @property
    def tapered_model(self) -> TaperedCovarianceModel:
        """Tapered covariance model used for sampling"""
        return self.model
