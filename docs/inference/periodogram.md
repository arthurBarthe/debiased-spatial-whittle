# Periodogram

### ::: debiased_spatial_whittle.inference.periodogram
    options:
        members: false

This module provides tools to define a periodogram and to obtain
its expectation, the expected periodogram.

The periodogram is defined according to,
$$
I(\mathbf{k}) =
\frac{1}{|n|}
\left|
    \sum_{\mathbf{s}}
    {
        g_{\mathbf{s}}
        X_{\mathbf{s}}
        \exp(-i\mathbf{k}\cdot\mathbf{s})
    }
\right|^2
$$
where the summation is over grid points, and where $g_{\mathbf{s}}$
is obtained from both the grid mask and the periodogram taper function.
In practice, this is implemented using the Fast Fourier Transform.

#### ::: debiased_spatial_whittle.inference.periodogram
    options:
        show_root_heading: false
        show_root_toc_entry: false
