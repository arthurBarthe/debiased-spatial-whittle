# Grids

Most analyses start with a `RectangularGrid`. It describes a regular spatial or spatio-temporal grid and provides the information needed to compute covariances, Fourier frequencies, and expected periodograms.

## Shape and spacing

The `shape` argument gives the number of points along each dimension. The optional `delta` argument gives the distance between adjacent points along each dimension. If `delta` is omitted, the spacing is one in every dimension.

```python
from debiased_spatial_whittle.api import RectangularGrid

grid = RectangularGrid(shape=(64, 32), delta=(2.0, 0.5))

print(grid.n)
print(grid.delta)
print(grid.extent)
```

Here, the grid has 64 points in the first dimension and 32 in the second. The spacing is 2 units in the first dimension and 0.5 units in the second, so the extent is `(128.0, 16.0)`. Use the same units for grid spacing and covariance-model range parameters.

## Missing observations

A rectangular grid can represent an irregular observation region with a `mask`. The mask has the same shape as the grid: `1` marks an observed location and `0` marks a missing location.

```python
import numpy as np

from debiased_spatial_whittle.api import RectangularGrid

shape = (64, 32)
mask = np.ones(shape)
mask[:8, :] = 0

grid = RectangularGrid(shape=shape, delta=(2.0, 0.5), mask=mask)
```

For one observed variable, the data array has shape `grid.n`. Follow the package examples and set data values at missing locations to zero when preparing data for inference; the grid mask tells the likelihood which locations were observed.

## Multiple variables

Set `nvars` when several variables are observed on the same grid. For example, `RectangularGrid((64, 32), nvars=2)` describes a bivariate field. Its data array has shape `(64, 32, 2)`, and a multivariate mask has an additional variable dimension.

Multivariate inference uses `MultivariateSamplerOnRectangularGrid` for simulation and `MultivariatePeriodogram` for the observed periodogram. The [multivariate example](../multivariate_simple.py) shows the complete workflow.

For the full grid interface, see the [grids reference](../grids.md).
