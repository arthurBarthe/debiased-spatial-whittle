"""Additional utility functions, such as 3D visualization of samples."""

import numpy as np
from matplotlib import pyplot as plt
import matplotlib.animation as animation


def prod_list(l):
    """Return the product of the elements of a sequence (1 for an empty sequence)."""
    if len(l) == 0:
        return 1
    else:
        return l[0] * prod_list(l[1:])


def video_plot_3d(
    y: np.ndarray,
    interval=100,
    repeat_delay=1000,
    get_title=None,
    xlabel="",
    ylabel="",
    **imshow_kwargs,
):
    """
    Produces an animated plot to show the 3 dimensional array
    Parameters
    ----------
    y
        3d data to be plotted.
    """

    fig, ax = plt.subplots()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    # ims is a list of lists, each row is a list of artists to draw in the
    # current frame; here we are just animating one artist, the image, in
    # each frame
    ims = []
    for i in range(y.shape[-1]):
        im = ax.imshow(y[..., i], animated=True, **imshow_kwargs)
        if get_title is not None:
            ttl = plt.text(
                0.0,
                1.01,
                get_title(i),
                horizontalalignment="left",
                verticalalignment="bottom",
                transform=ax.transAxes,
            )
        if i == 0:
            ax.imshow(y[..., 0], **imshow_kwargs)  # show an initial one first
        ims.append([im, ttl])
    ani = animation.ArtistAnimation(
        fig, ims, interval=interval, blit=True, repeat_delay=repeat_delay
    )

    return ani


from importlib.resources import files

PATH_TO_FRANCE_IMG = str(files("debiased_spatial_whittle") / "france.jpg")


def france_mask(shape, img_path=None):
    """Return the France mask interpolated to the given shape.

    The mask equals 1 inside France and 0 outside. It is derived from the
    france.jpg image shipped with the package: the image is cropped,
    thresholded on its first channel and flipped vertically, then
    nearest-neighbor interpolated to the requested shape.

    Parameters
    ----------
    shape
        (m, n) shape of the returned mask.
    img_path
        Optional path to a custom image; defaults to the packaged france.jpg.

    Returns
    -------
    mask
        Array of shape (m, n) with values in {0.0, 1.0}.
    """
    img_path = img_path if img_path is not None else PATH_TO_FRANCE_IMG
    img = np.array(plt.imread(img_path))
    img = np.flipud((img[110:-110, 110:-110, 0] == 0) * 1.0)
    m_0, n_0 = img.shape
    m, n = shape
    x = np.asarray(np.arange(n) / n * n_0, dtype=np.int64)
    y = np.asarray(np.arange(m) / m * m_0, dtype=np.int64)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    return img[yy, xx]
