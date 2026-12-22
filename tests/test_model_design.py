import math
import pytest

from debiased_spatial_whittle.backend import BackendManager

np = BackendManager.get_backend()
assert_allclose = BackendManager.get_assert_allclose()

from debiased_spatial_whittle.inference.prediction import (
    BivariatePredictor,
    ExactGP,
    ExactGPbivariate,
    UnivariatePredictor,
)
from debiased_spatial_whittle.models.base import (
    ModelParameter,
    TransformedModel,
)
from debiased_spatial_whittle.models.univariate import (
    AmplitudeModel,
    AnisotropicModel,
    ExponentialModel,
    Matern32Model,
    Matern52Model,
    MaternModel,
    SquaredExponentialModel,
)


def test_parameter_names_with_underscores():
    model = ExponentialModel(rho=2.0, name="my_model")
    assert float(model.get_parameter("my_model_rho")) == 2.0
    assert model.set_parameter("my_model_rho", 5.0)
    assert float(model.rho) == 5.0
    assert model.set_parameter_bounds("my_model_rho", (1.0, 10.0))
    assert model._parameter_bounds["rho"] == (1.0, 10.0)
    assert model.freeze_parameter("my_model_rho")
    assert "my_model_rho" not in model.free_parameter_names


def test_parameter_names_with_underscores_in_tree():
    tree = AmplitudeModel(
        ExponentialModel(rho=2.0, name="inner_model"), sigma=4.0, name="outer_model"
    )
    assert set(tree.parameter_names) == {"outer_model_sigma", "inner_model_rho"}
    assert float(tree.get_parameter("inner_model_rho")) == 2.0
    assert tree.set_parameter("inner_model_rho", 7.0)
    assert float(tree.children[0].rho) == 7.0
    assert tree.set_parameter_bounds("inner_model_rho", (1.0, 9.0))
    assert tree.children[0]._parameter_bounds["rho"] == (1.0, 9.0)
    assert tree.freeze_parameter("inner_model_rho")
    assert "inner_model_rho" not in tree.free_parameter_names


def test_unknown_parameter_names():
    model = ExponentialModel(rho=2.0, name="my_model")
    assert model.get_parameter("unknown_rho") is None
    assert model.set_parameter("unknown_rho", 1.0) is False
    assert model.freeze_parameter("unknown_rho") is False
    assert model.set_parameter_bounds("unknown_rho", (0.0, 1.0)) is False


def test_unprefixed_parameter_shorthand():
    model = ExponentialModel(rho=2.0)
    assert float(model.get_parameter("rho")) == 2.0
    assert model.set_parameter("rho", 3.0)
    assert float(model.rho) == 3.0
    assert model.freeze_parameter("rho")
    assert model.set_parameter_bounds("rho", (1.0, 5.0))


def test_unprefixed_shorthand_does_not_recurse():
    tree = AmplitudeModel(ExponentialModel(rho=2.0), sigma=4.0)
    assert tree.get_parameter("rho") is None
    assert tree.set_parameter("rho", 3.0) is False
    assert tree.freeze_parameter("rho") is False


def test_reparameterized_model_unknown_names():
    base = ExponentialModel(rho=2.0, name="base")
    wrapped = TransformedModel(base, transforms=("log",), name="wrapped")
    assert wrapped.get_parameter("unknown") is None
    assert wrapped.set_parameter("unknown", 1.0) is False


def test_mixed_tree_with_reparameterized_child():
    base = ExponentialModel(rho=2.0, name="base")
    wrapped = TransformedModel(base, transforms=("log",), name="wrapped")
    root = AmplitudeModel(wrapped, sigma=1.0, name="root")
    assert set(root.parameter_names) == {"root_sigma", "base_rho"}
    assert root.get_parameter("base_rho") is not None
    assert root.get_parameter("root_unknown") is None
    assert root.set_parameter("base_rho", math.log(3.0))
    assert_allclose(float(base.rho), 3.0)
    assert root.set_parameter_bounds("base_rho", (-5.0, 5.0))
    assert wrapped._parameter_bounds["base_rho"] == (-5.0, 5.0)


def test_parameters_list_not_shared_between_classes():
    assert Matern32Model._parameters is not MaternModel._parameters
    assert Matern52Model._parameters is not MaternModel._parameters
    assert Matern32Model._parameters is not Matern52Model._parameters
    assert Matern32Model._parameters == ["rho"]
    assert Matern52Model._parameters == ["rho"]


def test_subclass_parameters_keep_inherited_names():
    class ExtendedModel(ExponentialModel):
        extra = ModelParameter(default=1.0, bounds=(0, 1))

    assert ExtendedModel._parameters == ["rho", "extra"]
    assert ExponentialModel._parameters == ["rho"]
    model = ExtendedModel(rho=2.0)
    assert set(model.parameter_names) == {
        "ExtendedModel_rho",
        "ExtendedModel_extra",
    }


def test_anisotropic_nonzero_lags_unbiased():
    base = SquaredExponentialModel(rho=10.0)
    model = AnisotropicModel(base, eta=1.5, phi=0.3)
    lags = np.array([[0.0, 1.0, 2.0, 0.0, -1.5], [0.0, 0.5, -1.0, 0.0, 2.0]])
    eta, phi, rho = 1.5, 0.3, 10.0
    cos_phi = np.array(math.cos(phi))
    sin_phi = np.array(math.sin(phi))
    rotation = np.stack(
        (
            np.stack((cos_phi, -sin_phi)),
            np.stack((sin_phi, cos_phi)),
        ),
        0,
    )
    scaling = np.stack(
        (
            np.stack((np.array(eta), np.array(0.0))),
            np.stack((np.array(0.0), np.array(1 / eta))),
        ),
        0,
    )
    transformed = np.swapaxes(lags, 0, -1)[..., None]
    transformed = np.matmul(scaling, np.matmul(rotation, transformed))[..., 0]
    transformed = np.swapaxes(transformed, 0, -1)
    reference = np.exp(-np.sum(transformed**2, 0) / (2 * rho**2))

    values = model(lags)
    nonzero = ~np.all(lags == 0, axis=0)
    assert_allclose(values[..., nonzero], reference[..., nonzero], rtol=1e-12)
    assert abs(float(values[..., ~nonzero][0]) - 1.0) < 1e-7


def test_anisotropic_jacobian_finite_at_zero_lag():
    base = SquaredExponentialModel(rho=10.0)
    model = AnisotropicModel(base, eta=1.5, phi=0.3)
    lags = np.array([[0.0, 1.0, 0.0], [0.0, 0.5, 0.0]])
    jacobian = model.jacobian(lags)
    for value in jacobian.values():
        assert bool(np.all(np.isfinite(value)))


def test_predict_return_variance_not_implemented():
    model = AmplitudeModel(ExponentialModel(rho=3.0), sigma=2.0)
    x_obs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y_obs = np.array([[1.0], [2.0], [3.0]])
    x_pred = np.array([[0.5, 0.5]])
    with pytest.raises(NotImplementedError):
        model.predict(x_obs, y_obs, x_pred, return_variance=True)


def test_exact_gp_matches_explicit_inverse():
    model = AmplitudeModel(ExponentialModel(rho=3.0), sigma=2.0)
    x_obs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y_obs = np.array([[1.0], [2.0], [3.0], [4.0]])
    x_pred = np.array([[0.5, 0.5], [2.0, 2.0]])

    x_obs_expanded = np.expand_dims(x_obs, 1)
    lags_xx = x_obs_expanded - np.transpose(x_obs_expanded, (1, 0, 2))
    cov_mat_xx = model(np.transpose(lags_xx, (2, 0, 1)))
    x_pred_expanded = np.expand_dims(x_pred, 1)
    lags_yx = x_pred_expanded - np.transpose(x_obs_expanded, (1, 0, 2))
    sigma_yx = model(np.transpose(lags_yx, (2, 0, 1)))
    reference = np.matmul(np.dot(sigma_yx, np.linalg.inv(cov_mat_xx)), y_obs)

    assert_allclose(ExactGP(model).predict(x_obs, y_obs, x_pred), reference, rtol=1e-10)


def test_predict_delegates_to_exact_gp():
    model = AmplitudeModel(ExponentialModel(rho=3.0), sigma=2.0)
    x_obs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y_obs = np.array([[1.0], [2.0], [3.0]])
    x_pred = np.array([[0.5, 0.5]])
    assert_allclose(
        model.predict(x_obs, y_obs, x_pred),
        ExactGP(model).predict(x_obs, y_obs, x_pred),
    )


def test_predictor_interfaces():
    model = AmplitudeModel(ExponentialModel(rho=3.0), sigma=2.0)
    assert isinstance(ExactGP(model), UnivariatePredictor)

    from debiased_spatial_whittle.models.dual_remote_sensing import (
        DualRemoteSensingModel,
    )
    from debiased_spatial_whittle.models.univariate import SquaredExponentialModel

    drs_model = DualRemoteSensingModel(SquaredExponentialModel(rho=5.0))
    assert isinstance(ExactGPbivariate(drs_model), BivariatePredictor)


def _drs_model():
    from debiased_spatial_whittle.models.dual_remote_sensing import (
        DualRemoteSensingModel,
    )
    from debiased_spatial_whittle.models.univariate import SquaredExponentialModel

    return DualRemoteSensingModel(
        SquaredExponentialModel(rho=5.0), sigma1=0.1, sigma2=0.2
    )


def test_exact_gp_bivariate_matches_explicit_inverse():
    model = _drs_model()
    x_obs1 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    x_obs2 = np.array([[0.5, 0.5], [1.5, 0.5]])
    y_obs1 = np.array([[1.0], [2.0], [3.0]])
    y_obs2 = np.array([[4.0], [5.0]])
    x_pred = np.array([[0.5, 0.5], [2.0, 2.0]])

    def lags(a, b):
        a_e = np.expand_dims(a, 1)
        b_e = np.expand_dims(b, 1)
        return np.transpose(a_e - np.transpose(b_e, (1, 0, 2)), (2, 0, 1))

    cov_x1x1 = model.compute11(lags(x_obs1, x_obs1))
    cov_x2x2 = model.compute22(lags(x_obs2, x_obs2))
    cov_x1x2 = model.base_model(lags(x_obs1, x_obs2))
    cov_mat_xx = np.concatenate(
        (
            np.concatenate((cov_x1x1, cov_x1x2), 1),
            np.concatenate((np.transpose(cov_x1x2), cov_x2x2), 1),
        ),
        0,
    )
    sigma_yx = np.concatenate(
        (
            model.base_model(lags(x_pred, x_obs1)),
            model.base_model(lags(x_pred, x_obs2)),
        ),
        1,
    )
    y_obs = np.concatenate((y_obs1, y_obs2), 0)
    reference = np.matmul(np.dot(sigma_yx, np.linalg.inv(cov_mat_xx)), y_obs)

    assert_allclose(
        ExactGPbivariate(model).predict((x_obs1, x_obs2), (y_obs1, y_obs2), x_pred),
        reference,
        rtol=1e-10,
    )


def test_drs_predict_delegates_to_exact_gp_bivariate():
    model = _drs_model()
    x_obs1 = np.array([[0.0, 0.0], [1.0, 0.0]])
    x_obs2 = np.array([[0.5, 0.5]])
    y_obs1 = np.array([[1.0], [2.0]])
    y_obs2 = np.array([[3.0]])
    x_pred = np.array([[0.5, 0.5]])
    assert_allclose(
        model.predict((x_obs1, x_obs2), (y_obs1, y_obs2), x_pred),
        ExactGPbivariate(model).predict((x_obs1, x_obs2), (y_obs1, y_obs2), x_pred),
    )


def test_drs_predict_unimplemented_arguments():
    model = _drs_model()
    x_obs1 = np.array([[0.0, 0.0]])
    x_obs2 = np.array([[0.5, 0.5]])
    y_obs1 = np.array([[1.0]])
    y_obs2 = np.array([[2.0]])
    x_pred = np.array([[0.5, 0.5]])
    with pytest.raises(NotImplementedError):
        model.predict((x_obs1, x_obs2), (y_obs1, y_obs2), x_pred, return_variance=True)
    with pytest.raises(NotImplementedError):
        model.predict((x_obs1, x_obs2), (y_obs1, y_obs2), x_pred, full_model=model)


def _bivariate_nugget(nugget0=0.1, nugget1=0.2, nugget_cor=0.0):
    from debiased_spatial_whittle.models.bivariate import (
        BivariateNuggetModel,
        BivariateUniformCorrelationModel,
    )

    base = BivariateUniformCorrelationModel(ExponentialModel(rho=25.0), r=0.2, f=1.5)
    model = BivariateNuggetModel(
        base, nugget0=nugget0, nugget1=nugget1, nugget_cor=nugget_cor
    )
    return base, model


def test_bivariate_nugget_structured_cross_scaling():
    base, model = _bivariate_nugget(nugget0=0.1, nugget1=0.2)
    lags = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    base_cov = base(lags)
    model_cov = model(lags)
    expected_scaling = math.sqrt((1 - 0.1) * (1 - 0.2))
    assert_allclose(
        model_cov[1:, 0, 1], expected_scaling * base_cov[1:, 0, 1], rtol=1e-12
    )
    assert_allclose(
        model_cov[1:, 1, 0], expected_scaling * base_cov[1:, 1, 0], rtol=1e-12
    )


def test_bivariate_nugget_diagonal_and_variance_preserved():
    base, model = _bivariate_nugget(nugget0=0.1, nugget1=0.2)
    lags = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    base_cov = base(lags)
    model_cov = model(lags)
    assert_allclose(model_cov[1:, 0, 0], 0.9 * base_cov[1:, 0, 0], rtol=1e-12)
    assert_allclose(model_cov[1:, 1, 1], 0.8 * base_cov[1:, 1, 1], rtol=1e-12)
    assert_allclose(model_cov[0, 0, 0], base_cov[0, 0, 0], rtol=1e-12)
    assert_allclose(model_cov[0, 1, 1], base_cov[0, 1, 1], rtol=1e-12)


def test_bivariate_nugget_cor_zero_means_no_cross_nugget():
    base, model = _bivariate_nugget(nugget0=0.1, nugget1=0.2, nugget_cor=0.0)
    lags = np.array([[0.0, 1.0], [0.0, 0.0]])
    base_cov = base(lags)
    model_cov = model(lags)
    expected_scaling = math.sqrt((1 - 0.1) * (1 - 0.2))
    assert_allclose(
        model_cov[0, 0, 1], expected_scaling * base_cov[0, 0, 1], rtol=1e-12
    )


def test_bivariate_nugget_cor_adds_zero_lag_cross_term():
    base, model = _bivariate_nugget(nugget0=0.1, nugget1=0.2, nugget_cor=0.5)
    lags = np.array([[0.0, 1.0], [0.0, 0.0]])
    base_cov = base(lags)
    model_cov = model(lags)
    var0 = base_cov[0, 0, 0]
    var1 = base_cov[0, 1, 1]
    expected_scaling = math.sqrt((1 - 0.1) * (1 - 0.2))
    expected_cross_zero = expected_scaling * base_cov[0, 0, 1] + 0.5 * np.sqrt(
        0.1 * 0.2 * var0 * var1
    )
    assert_allclose(model_cov[0, 0, 1], expected_cross_zero, rtol=1e-12)
    assert_allclose(model_cov[0, 1, 0], expected_cross_zero, rtol=1e-12)
    assert_allclose(
        model_cov[1, 0, 1], expected_scaling * base_cov[1, 0, 1], rtol=1e-12
    )


def test_bivariate_nugget_cor_valid_covariance():
    lags = np.array([[0.0, 1.0], [0.0, 0.0]])
    for nugget_cor in (-1.0, -0.5, 0.0, 0.5, 1.0):
        _, model = _bivariate_nugget(nugget_cor=nugget_cor)
        model_cov = model(lags)
        for cov_mat in model_cov:
            eigenvalues = np.linalg.eigvalsh(cov_mat)
            assert bool(np.all(eigenvalues >= -1e-12))


def test_bivariate_nugget_cor_parameter_registration():
    base, model = _bivariate_nugget()
    assert "BivariateNuggetModel_nugget_cor" in model.parameter_names
    assert model.n_parameters == base.n_parameters + 3
    assert float(model.nugget_cor) == 0.0
    assert type(model).nugget_cor.bounds == (-1, 1)


def test_split_children_params_validates_count():
    m1 = ExponentialModel(rho=1.0, name="m1")
    m2 = ExponentialModel(rho=2.0, name="m2")
    model = m1 + m2
    lags = np.zeros((2, 3))
    with pytest.raises(ValueError):
        model.compute(lags, 1.0)  # too few child params
    with pytest.raises(ValueError):
        model.compute(lags, 1.0, 2.0, 3.0)  # too many
    assert model.compute(lags, 1.0, 2.0).shape == (3,)


def test_spectral_matern_robust_lag_heuristic():
    from debiased_spatial_whittle.models.spectral import SpectralMaternModel

    model = SpectralMaternModel(rho=2.0, nu=1.2)
    # no column with all-positive entries: the old heuristic selected an
    # empty slice and crashed in xp.min
    lags = np.array([[1.0, -1.0, 0.0, 2.0], [0.0, 1.0, -1.0, -2.0]])
    out = model(lags)
    assert out.shape == (4,)
    assert bool(np.all(np.isfinite(out)))
    # canonical symmetric grid lags still work
    grid_lags = np.array([[0.0, 1.0, 0.0, 1.0, -1.0], [0.0, 0.0, 1.0, 1.0, -1.0]])
    assert bool(np.all(np.isfinite(model(grid_lags))))
    # a dimension with no nonzero lag raises a clear error
    with pytest.raises(ValueError):
        model(np.array([[0.0, 0.0], [1.0, -1.0]]))


def test_safe_norm_values():
    from debiased_spatial_whittle.models.base import safe_norm

    lags = np.array([[0.0, 1.0, 2.0], [0.0, 0.5, -1.0]])
    norms = safe_norm(lags)
    # zero lag: sqrt(eps) = 1e-12 instead of 0
    assert_allclose(float(norms[0]), 1e-12, rtol=1e-6)
    # practical nonzero lags: bit-exact vs plain norm (s + eps rounds to s)
    plain = np.sqrt(np.sum(lags**2, 0))
    assert bool(np.all(np.asarray(norms)[1:] == np.asarray(plain)[1:]))


def test_safe_norm_zero_lag_covariance_bias():
    # zero-lag covariance stays within sqrt(eps)/rho of the unit variance
    for model in [ExponentialModel(rho=3.0), MaternModel(rho=3.0, nu=1.5)]:
        value = float(model(np.zeros((2, 1)))[0])
        assert abs(value - 1.0) < 1e-11


def test_anisotropic_jacobian_finite_at_zero_lag_torch():
    """Under the torch backend, AD gradients at exact zero lag must be finite
    (regression test for the sqrt-at-zero NaN; requires the safe_norm eps)."""
    if BackendManager.backend_name != "torch":
        pytest.skip("torch backend only")
    import torch

    base = ExponentialModel(rho=3.0)
    model = AnisotropicModel(base, eta=1.5, phi=0.3)
    lags = np.array([[0.0, 1.0, 0.0], [0.0, 0.5, 0.0]])
    jacobian = model.jacobian(lags)
    for value in jacobian.values():
        assert bool(torch.all(torch.isfinite(value)))
