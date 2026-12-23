import marimo

__generated_with = "0.20.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    from debiased_spatial_whittle.api import (
        SquaredExponentialModel,
        RectangularGrid,
        SamplerOnRectangularGrid,
        Periodogram,
        ExpectedPeriodogram,
        DebiasedWhittle,
        Estimator,
        NuggetModel,
    )

    return (
        mo,
        np,
        plt,
        SquaredExponentialModel,
        RectangularGrid,
        SamplerOnRectangularGrid,
        Periodogram,
        ExpectedPeriodogram,
        DebiasedWhittle,
        Estimator,
        NuggetModel,
    )


@app.cell
def _(mo):
    mo.md("""
    # Debiased Whittle Estimation Explorer

    Interactive exploration of the Debiased Whittle likelihood for a Squared Exponential covariance model.

    Use the controls below to set the true `rho` parameter and grid size, generate a sample,
    and run debiased Whittle estimation to recover the parameter.
    """)
    return


@app.cell
def _(mo):
    rho_slider = mo.ui.slider(
        start=1.0,
        stop=50.0,
        step=0.5,
        value=10.0,
        label="rho (length scale)",
    )
    rho_slider
    return rho_slider


@app.cell
def _(mo):
    grid_size_radio = mo.ui.radio(
        options={"64": 64, "128": 128, "256": 256, "512": 512},
        value="256",
        label="Grid size",
    )
    grid_size_radio
    return grid_size_radio


@app.cell
def _(RectangularGrid, grid_size_radio):
    grid_size = grid_size_radio.value
    grid = RectangularGrid((grid_size, grid_size))
    return grid_size, grid


@app.cell
def _(
    grid, grid_size, mo, plt, rho_slider, NuggetModel, SquaredExponentialModel, SamplerOnRectangularGrid
):
    true_rho = rho_slider.value
    true_model = NuggetModel(SquaredExponentialModel(rho=true_rho), nugget=0.005)
    sampler = SamplerOnRectangularGrid(true_model, grid)
    sample = sampler()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im = axes[0].imshow(sample.values, cmap="viridis")
    axes[0].set_title(f"Sample ({grid_size}×{grid_size}, true rho = {true_rho:.1f})")
    plt.colorbar(im, ax=axes[0])

    axes[1].plot(sample.values[grid_size // 2, :], label="Center row")
    axes[1].set_title("Center row cross-section")
    axes[1].set_xlabel("x")
    axes[1].legend()
    plt.tight_layout()
    mo.vstack([fig, sample])
    return true_rho, true_model, sampler, sample


@app.cell
def _(
    DebiasedWhittle,
    Estimator,
    ExpectedPeriodogram,
    NuggetModel,
    Periodogram,
    SquaredExponentialModel,
    grid,
    grid_size,
    mo,
    plt,
    sample,
    true_rho,
):
    periodogram = Periodogram()
    expected_periodogram = ExpectedPeriodogram(grid, periodogram)
    dbw = DebiasedWhittle(periodogram, expected_periodogram)

    # Model to fit: same nugget as the true model, held fixed; rho is free
    # with bounds (1, 2 x grid size)
    est_base = SquaredExponentialModel(rho=5.0)
    est_base.set_parameter_bounds("rho", (1.0, 2 * grid_size))
    est_model = NuggetModel(est_base, nugget=0.005)
    est_model.freeze_parameter("nugget")
    estimator = Estimator(dbw)
    fitted_model = estimator(est_model, sample)
    fitted_rho = float(fitted_model.base_model.rho)

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    bars = ax2.bar([0, 1], [true_rho, fitted_rho], color=["steelblue", "coral"])
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["True rho", "Estimated rho"])
    ax2.set_ylabel("rho")
    ax2.set_title("Parameter Estimation")
    for bar, val in zip(bars, [true_rho, fitted_rho]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{val:.2f}",
            ha="center",
            va="bottom",
        )
    rel_error = abs(fitted_rho - true_rho) / true_rho * 100
    mo.vstack([fig2, mo.md(f"""
    ### Results
    - **Grid size**: {grid_size}×{grid_size}
    - **True rho**: {true_rho:.2f}
    - **Estimated rho**: {fitted_rho:.2f}
    - **Relative error**: {rel_error:.1f}%
    """)])
    return (
        periodogram,
        expected_periodogram,
        dbw,
        est_model,
        estimator,
        fitted_model,
        fitted_rho,
    )


if __name__ == "__main__":
    app.run()
