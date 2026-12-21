import logging
import copy
from abc import ABC, abstractmethod

import numpy as np

from debiased_spatial_whittle.backend import BackendManager
from debiased_spatial_whittle.caching import Freezable, ban_if_frozen

xp = BackendManager.get_backend()
solve = BackendManager.get_solve()

from copy import deepcopy

try:
    import torch
    from torch.autograd.functional import jacobian

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

try:
    from rich import print
    from rich.panel import Panel
    from rich.tree import Tree
    from rich.text import Text
    from rich.style import Style

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


class ModelParameter:
    """Descriptor defining a model parameter, with its default value, bounds
    and documentation."""

    def __init__(self, default, bounds=(None, None), doc="", latex_display: str = None):
        self.default = BackendManager.to_device(
            xp.squeeze(xp.asarray(default)).astype(xp.float64)
        )
        self.bounds = bounds
        self.doc = doc
        self.latex_display = latex_display

    def __set_name__(self, owner, name):
        self.name = name
        if not "_parameters" in owner.__dict__:
            owner._parameters = []
        owner._parameters.append(name)

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return obj.__dict__.get(f"_{self.name}", self.default)

    def __set__(self, obj, value):
        if hasattr(obj, "_frozen_parameters") and self.name in obj._frozen_parameters:
            raise ValueError(f"Parameter {self.name} is frozen and cannot be set.")
        if hasattr(obj, "frozen") and obj.frozen:
            raise ValueError(
                f"Parameter {self.name} cannot be set as the model is frozen."
            )
        if value is not None:
            # If the value is already a torch tensor with requires_grad, preserve it
            if (
                BackendManager.backend_name == "torch"
                and TORCH_AVAILABLE
                and isinstance(value, torch.Tensor)
            ):
                # If it's a leaf tensor with requires_grad, keep it as is
                if value.is_leaf and value.requires_grad:
                    obj.__dict__[f"_{self.name}"] = value
                else:
                    # Otherwise, convert but preserve requires_grad if it's a tensor
                    converted = BackendManager.to_device(
                        xp.squeeze(xp.asarray(value)).astype(xp.float64)
                    )
                    if isinstance(value, torch.Tensor) and value.requires_grad:
                        converted.requires_grad_(True)
                    obj.__dict__[f"_{self.name}"] = converted
            else:
                obj.__dict__[f"_{self.name}"] = BackendManager.to_device(
                    xp.squeeze(xp.asarray(value)).astype(xp.float64)
                )


class ModelInterface(ABC):
    """Abstract interface for named model objects."""

    def __init__(self):
        super().__init__()

    @property
    @abstractmethod
    def name(self):
        raise NotImplementedError()

    @name.setter
    @abstractmethod
    def name(self, value):
        raise NotImplementedError()

    @abstractmethod
    def copy(self):
        """Return a copy of the model."""
        raise NotImplementedError()

    @abstractmethod
    def frozen_copy(self):
        """Return a frozen copy of the model."""
        raise NotImplementedError()

    @property
    def parameters(self) -> tuple:
        return self.get_parameters(self.parameter_names)

    @property
    def n_parameters(self):
        return len(self.parameters)

    @property
    def free_parameters(self) -> tuple:
        return self.get_parameters(self.free_parameter_names)

    @property
    def n_free_parameters(self):
        return len(self.free_parameters)

    @property
    @abstractmethod
    def free_parameter_bounds(self):
        raise NotImplementedError()

    @property
    @abstractmethod
    def parameter_names(self) -> tuple:
        raise NotImplementedError()

    @property
    @abstractmethod
    def free_parameter_names(self) -> tuple:
        raise NotImplementedError()

    @property
    @abstractmethod
    def parameters_repr(self):
        raise NotImplementedError()

    @property
    @abstractmethod
    def free_parameters_repr(self):
        raise NotImplementedError()

    @abstractmethod
    def get_parameter(self, name: str):
        """Return the value of the named parameter."""
        raise NotImplementedError()

    @abstractmethod
    def set_parameter(self, name, value) -> bool:
        """Set the value of the named parameter. Returns True if the parameter was found."""
        raise NotImplementedError()

    def get_parameters(self, names: list[str]) -> tuple:
        """Return the values of the named parameters as a tuple."""
        return tuple([self.get_parameter(name) for name in names])

    def set_parameters(self, name_values: dict[str, object]):
        """Set the values of the parameters from a name-to-value dictionary."""
        for param_name, param_value in name_values.items():
            self.set_parameter(param_name, param_value)

    @abstractmethod
    def set_parameter_bounds(self, name: str, bounds: tuple[float, float]) -> None:
        """Set the bounds of the named parameter."""
        raise NotImplementedError()

    # methods useful for optimizers --------------------

    def update_free_parameters(self, values):
        """Update the free parameters from an array of values (used by optimizers)."""
        free_parameter_names = self.free_parameter_names
        self.set_parameters(dict(zip(free_parameter_names, values)))

    def free_parameter_values_to_array(self):
        """Return the free parameter values as an array."""
        return xp.array(self.free_parameters)

    def free_parameter_bounds_to_list(self):
        """Return the free parameter bounds as a list."""
        return self.free_parameter_bounds

    def free_parameter_values_to_array_deep(self):
        """Deprecated alias of free_parameter_values_to_array."""
        return self.free_parameter_values_to_array()

    def free_parameter_bounds_to_list_deep(self):
        """Deprecated alias of free_parameter_bounds_to_list."""
        return self.free_parameter_bounds_to_list()

    # --------------------------------------------------

    @abstractmethod
    def freeze_parameter(self, name, value) -> bool:
        """Freeze the named parameter (exclude it from estimation)."""
        raise NotImplementedError()

    @abstractmethod
    def compute(self, lags: xp.ndarray, *params) -> xp.ndarray:
        """
        Here we expect the model parameters to be passed via param_args.
        param_args: can be a tuple (should have size n_parameters) or a named tuple (not implemented yet)
        """
        raise NotImplementedError()

    def __call__(self, lags: xp.ndarray) -> xp.ndarray:
        ndim = lags.ndim
        lags = xp.expand_dims(lags, -1)
        params = self.parameters
        out = self.compute(lags, *params)
        if out.shape[ndim - 1] == 1:
            out = xp.squeeze(out, ndim - 1)
        return out

    def cov_mat_x1_x2(self, x1: xp.ndarray, x2: xp.ndarray = None):
        """
        Compute the covariance matrix between between points in x1 and points in x2.

        Parameters
        ----------
        x1
            shape (n1, d), first set of locations
        x2
            shape (n2, d), second set of locations

        Returns
        -------
        covmat
            shape (n1, n2), covariance matrix
        """
        if x2 is None:
            x2 = x1
        x1 = xp.expand_dims(x1, axis=1)
        x2 = xp.expand_dims(x2, axis=0)
        lags = x1 - x2
        lags = xp.transpose(lags, (2, 0, 1))
        return self(lags)

    def jacobian(self, lags: xp.ndarray, param_names: tuple[str] = None) -> xp.ndarray:
        """Compute the Jacobian of the model output with respect to the named parameters."""
        if BackendManager.backend_name != "torch":
            return self.jacobian_scipy(lags, param_names)
        if param_names is None:
            param_names = self.parameter_names
        param_values = self.get_parameters(param_names)

        def func(*args):
            full_args = []
            for param_name in self.parameter_names:
                if param_name in param_names:
                    full_args.append(args[param_names.index(param_name)])
                else:
                    full_args.append(
                        self.parameters[self.parameter_names.index(param_name)]
                    )
            return self.compute(lags, *full_args)

        out = jacobian(func, param_values, strategy="forward-mode", vectorize=True)
        return dict(zip(param_names, out))

    def jacobian_scipy(
        self, lags: xp.ndarray, param_names: tuple[str] = None
    ) -> xp.ndarray:
        """
        Examples
        --------
        >>> from debiased_spatial_whittle.models.univariate import SquaredExponentialModel
        >>> model = SquaredExponentialModel(rho=32, name="model")
        >>> import numpy as np
        >>> lags = np.array([[0., 0.], [0., 1.]])
        >>> model.jacobian_scipy(lags)
        """
        from scipy.differentiate import jacobian

        if param_names is None:
            param_names = self.parameter_names
        param_values = self.get_parameters(param_names)

        def func(x):
            full_args = []
            for param_name in self.parameter_names:
                if param_name in param_names:
                    full_args.append(x[param_names.index(param_name)])
                else:
                    full_args.append(
                        self.parameters[self.parameter_names.index(param_name)]
                    )
            return self.compute(np.expand_dims(lags, -1), *full_args)

        def func2(x):
            shape = x.shape[1:]
            return np.apply_along_axis(func, axis=0, arr=x).reshape((-1,) + shape)

        out = jacobian(func2, param_values)
        acv_shape = self.compute(lags, *self.parameters).shape
        return dict(zip(param_names, out.df.T.reshape((len(param_names),) + acv_shape)))

    @abstractmethod
    def __add__(self, other):
        raise NotImplementedError()

    @abstractmethod
    def __mul__(self, other):
        raise NotImplementedError()


class CovarianceModel(ModelInterface, Freezable):
    """Base class for covariance models, combining a tuple of child models
    and their parameters."""

    def __init__(self, children: tuple[ModelInterface], *params, name: str = None):
        self.name = name
        self._frozen_parameters = []
        self.children = children
        self._check_name_uniqueness()
        self.assign_params(*params)
        super().__init__()
        self._parameter_bounds = self._init_parameter_bounds()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        own = cls.__dict__.get("_parameters")
        inherited = []
        for base in cls.__mro__[1:]:
            for param_name in base.__dict__.get("_parameters", []):
                if param_name not in inherited:
                    inherited.append(param_name)
        if own is None:
            cls._parameters = inherited
        else:
            cls._parameters = inherited + [p for p in own if p not in inherited]

    def _init_parameter_bounds(self):
        bounds = dict()
        for pname in self._parameters:
            bounds[pname] = getattr(self.__class__, pname).bounds
        return bounds

    def assign_params(self, *params):
        """Assign parameter values positionally to this model's own parameters."""
        for param_name, param_value in zip(self._parameters, params):
            setattr(self, param_name, param_value)

    def _model_names(self) -> list[str]:
        """
        Names of this model and of all models in its subtree. For a reparameterized
        model, the name of its base model is used since that is the name appearing
        in the parameter names.
        """
        names = [self.name]
        for child in self.children:
            if isinstance(child, CovarianceModel):
                names.extend(child._model_names())
            elif isinstance(child, ReparameterizedModel):
                names.append(child.base_model.name)
            else:
                names.append(child.name)
        return names

    def _check_name_uniqueness(self) -> None:
        """
        Check that all models in the tree have distinct names, so that parameter
        names of the form {model_name}_{param_name} are unambiguous.
        """
        names = self._model_names()
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"Duplicate model name(s) {duplicates} in the model tree rooted at "
                f"'{self.name}'. Model names must be unique, otherwise parameter "
                f"names such as 'model_name_param_name' are ambiguous. Please "
                f"provide distinct names via the name argument."
            )

    @property
    def name(self):
        return self._name

    @name.setter
    @ban_if_frozen
    def name(self, value):
        self._name = value if value else self.__class__.__name__

    def copy(self):
        """Return a copy of the model."""
        return Freezable.copy(self)

    def frozen_copy(self):
        """Return a frozen copy of the model."""
        return Freezable.frozen_copy(self)

    @property
    def display_subscript(self) -> str:
        if not hasattr(self, "_display_subscript"):
            return None
        return self._display_subscript

    @display_subscript.setter
    def display_subscript(self, value: str):
        self._display_subscript = value

    @property
    def free_parameter_bounds(self):
        out = []
        for param_name in self._parameters:
            if not param_name in self._frozen_parameters:
                out.append(self._parameter_bounds[param_name])
        for child in self.children:
            out.extend(child.free_parameter_bounds)
        return out

    @ban_if_frozen
    def set_parameter_bounds(self, name: str, bounds: tuple[float, float]) -> None:
        """
        Set the parameter bounds.

        Unprefixed names are matched against this model's own parameters only.
        Returns True if the parameter was found, False otherwise.
        """
        if name.count("_") == 0:
            if name in self._parameters:
                self._parameter_bounds[name] = bounds
                return True
            return False
        resolved = self._resolve_parameter(name)
        if resolved is None:
            return False
        owner, local_name = resolved
        if owner is self:
            self._parameter_bounds[local_name] = bounds
            return True
        owner.set_parameter_bounds(name, bounds)
        return True

    @property
    def parameter_names(self) -> tuple[str]:
        out = []
        for param_name in self._parameters:
            out.append(f"{self.name}_{param_name}")
        for child in self.children:
            out.extend(child.parameter_names)
        return out

    @property
    def free_parameter_names(self) -> tuple[str]:
        out = []
        for param_name in self._parameters:
            if not param_name in self._frozen_parameters:
                out.append(f"{self.name}_{param_name}")
        for child in self.children:
            out.extend(child.free_parameter_names)
        return tuple(out)

    @property
    def parameters_repr(self) -> tuple[str]:
        out = []
        for pname in self._parameters:
            if self.display_subscript is not None:
                out.append(
                    rf"{getattr(self.__class__, pname).latex_display}_{self.display_subscript}"
                )
            else:
                out.append(getattr(self.__class__, pname).latex_display)
        for child in self.children:
            out.extend(child.parameters_repr)
        return out

    @property
    def free_parameters_repr(self) -> tuple[str]:
        out = []
        parameters_rep = self.parameters_repr
        parameter_names = self.parameter_names
        free_parameter_names = self.free_parameter_names
        for pname, prepr in zip(parameter_names, parameters_rep):
            if pname in free_parameter_names:
                out.append(prepr)
        return out

    def _resolve_parameter(self, name: str):
        """Return the (owner, local_name) pair responsible for a full parameter
        name within this model tree, or None if the name matches no parameter.

        Matching is done on the exact constructed parameter names, so model
        names containing underscores are supported.
        """
        for param_name in self._parameters:
            if name == f"{self.name}_{param_name}":
                return self, param_name
        for child in self.children:
            if isinstance(child, CovarianceModel):
                resolved = child._resolve_parameter(name)
                if resolved is not None:
                    return resolved
            elif name in child.parameter_names:
                return child, name
        return None

    def get_parameter(self, name: str):
        """Return the value of the named parameter, searching child models if needed.

        Unprefixed names are matched against this model's own parameters only.
        Returns None if the name matches no parameter of the model tree.
        """
        if name in self._parameters:
            return getattr(self, name)
        resolved = self._resolve_parameter(name)
        if resolved is None:
            return None
        owner, local_name = resolved
        if owner is self:
            return getattr(self, local_name)
        return owner.get_parameter(name)

    @ban_if_frozen
    def set_parameter(self, name, value) -> bool:
        """Set the value of the named parameter, searching child models if needed.

        Unprefixed names are matched against this model's own parameters only.
        Returns True if the parameter was found and set, False otherwise.
        """
        if name in self._parameters:
            setattr(self, name, value)
            return True
        resolved = self._resolve_parameter(name)
        if resolved is None:
            return False
        owner, local_name = resolved
        if owner is self:
            setattr(self, local_name, value)
            logging.debug(f"Set {local_name} to: {value} in {self.name}")
            return True
        owner.set_parameter(name, value)
        return True

    @ban_if_frozen
    def freeze_parameter(self, name):
        """Freeze the named parameter (exclude it from estimation).

        Unprefixed names are matched against this model's own parameters only.
        Returns True if the parameter was found and frozen, False otherwise.
        """
        if name.count("_") == 0:
            if name in self._parameters:
                self._frozen_parameters.append(name)
                return True
            return False
        resolved = self._resolve_parameter(name)
        if resolved is None:
            return False
        owner, local_name = resolved
        if owner is self:
            self._frozen_parameters.append(local_name)
            return True
        owner.freeze_parameter(name)
        return True

    def __add__(self, other):
        return SumCovarianceModel(self, other)

    def __mul__(self, other):
        return ProductCovarianceModel(self, other)

    def _split_children_params(self, *params):
        out = []
        for child in self.children:
            n_params = child.n_parameters
            temp, params = params[:n_params], params[n_params:]
            out.append(temp)
        return out

    def __repr__(self):
        """Text representation of the model showing tree structure, parameter names, values, and fixed status."""
        return self._repr_tree()

    def __rich__(self):
        """Rich terminal representation for use with rich library."""
        if RICH_AVAILABLE:
            from rich.tree import Tree

            class_name = self.__class__.__name__
            tree = Tree(f"[bold blue]{self.name}[/bold blue] ([dim]{class_name}[/dim])")
            self._build_rich_tree(tree)
            return tree
        return self._repr_tree()

    def _build_rich_tree(self, parent_tree):
        """Recursively build rich tree structure."""
        if not RICH_AVAILABLE:
            return

        # Add parameters
        if self._parameters:
            params_tree = parent_tree.add("[bold]Parameters[/bold]")
            for param_name in self._parameters:
                param_value = getattr(self, param_name)
                is_fixed = param_name in self._frozen_parameters
                fixed_text = " [red](frozen)[/red]" if is_fixed else ""
                # Add bounds if not frozen
                bounds_text = ""
                if not is_fixed and param_name in self._parameter_bounds:
                    bounds = self._parameter_bounds[param_name]
                    bounds_text = f" [dim](bounds: [{bounds[0]}, {bounds[1]}])[/dim]"
                params_tree.add(f"{param_name}: {param_value}{fixed_text}{bounds_text}")

        # Add children recursively
        for child in self.children:
            child_class_name = child.__class__.__name__
            child_tree = parent_tree.add(
                f"[bold cyan]{child.name}[/bold cyan] ([dim]{child_class_name}[/dim])"
            )
            child._build_rich_tree(child_tree)

    def _repr_tree(self, prefix="", is_last=True):
        """Recursive helper for text representation."""
        lines = []
        connector = "└── " if is_last else "├── "
        class_name = self.__class__.__name__
        lines.append(f"{prefix}{connector}{self.name} ({class_name})")

        new_prefix = prefix + ("    " if is_last else "│   ")

        # Parameters
        if self._parameters:
            for idx, param_name in enumerate(self._parameters):
                param_value = getattr(self, param_name)
                is_fixed = param_name in self._frozen_parameters
                fixed_marker = " (frozen)" if is_fixed else ""
                # Add bounds if not frozen
                bounds_info = ""
                if not is_fixed and param_name in self._parameter_bounds:
                    bounds = self._parameter_bounds[param_name]
                    bounds_info = f" [{bounds[0]}, {bounds[1]}]"
                is_last_param = (idx == len(self._parameters) - 1) and (
                    not self.children
                )
                param_connector = "└── " if is_last_param else "├── "
                lines.append(
                    f"{new_prefix}{param_connector}{param_name}: {param_value}{fixed_marker}{bounds_info}"
                )

        # Children
        for idx, child in enumerate(self.children):
            is_last_child = idx == len(self.children) - 1
            lines.append(child._repr_tree(new_prefix, is_last_child))

        return "\n".join(lines)

    def _repr_html_(self):
        """HTML representation of the model showing tree structure, parameter names, values, and fixed status."""
        html = []
        html.append(
            '<div style="margin-left:15px;padding-left:10px;border-left:solid gray 2px;">'
        )
        class_name = self.__class__.__name__
        html.append(f"<b>{self.name} ({class_name})</b>")

        # Parameters table
        if self._parameters:
            html.append('<table style="margin-left:15px;">')
            html.append(
                '<tr><th style="text-align:left;">Parameter</th><th style="text-align:left;">Value</th><th>Fixed</th><th style="text-align:left;">Bounds</th></tr>'
            )
            for param_name in self._parameters:
                param_obj = getattr(self.__class__, param_name)
                param_value = getattr(self, param_name)
                is_fixed = param_name in self._frozen_parameters
                fixed_str = "Yes" if is_fixed else "No"
                fixed_style = "color:orange;" if is_fixed else ""
                # Add bounds column
                bounds_str = (
                    "-"
                    if is_fixed
                    else f"[{self._parameter_bounds[param_name][0]}, {self._parameter_bounds[param_name][1]}]"
                )
                html.append(
                    f'<tr><td>{param_name}</td><td>{param_value}</td><td style="{fixed_style}">{fixed_str}</td><td>{bounds_str}</td></tr>'
                )
            html.append("</table>")

        # Children
        for child in self.children:
            html.append(child._repr_html_())

        html.append("</div>")
        return "\n".join(html)

    def predict(
        self,
        x_obs: xp.ndarray,
        y_obs: xp.ndarray,
        x_pred: xp.ndarray,
        return_variance: bool = False,
    ):
        """Compute conditional mean at x_pred given values y_obs observed at x_obs.

        Delegates to the standalone :func:`krige` function; kept for
        backward compatibility.
        """
        if return_variance:
            raise NotImplementedError("return_variance is not implemented yet.")
        return krige(self, x_obs, y_obs, x_pred)


def krige(
    model: CovarianceModel,
    x_obs: xp.ndarray,
    y_obs: xp.ndarray,
    x_pred: xp.ndarray,
) -> xp.ndarray:
    """Compute the conditional mean at locations x_pred given values y_obs
    observed at x_obs (simple kriging).

    Parameters
    ----------
    model
        Covariance model of the observed field.
    x_obs
        shape (n_obs, d), array of locations where observations are made
    y_obs
        shape (n_obs, 1), observed values
    x_pred
        shape (n_pred, d), array of locations where predicted values are requested

    Returns
    -------
    y_pred
        shape (n_pred, 1), array of predicted values
    """
    x_obs = xp.expand_dims(x_obs, 1)
    # x_obs (n_obs, 1, d)
    lags_xx = x_obs - xp.transpose(x_obs, (1, 0, 2))
    # lags_xx (n_obs, n_obs, d)

    cov_mat_xx = model(xp.transpose(lags_xx, (2, 0, 1)))
    # cov_mat_xx (n_obs, n_obs)

    x_pred = xp.expand_dims(x_pred, 1)
    # x_pred (n_pred, 1, d)

    lags_yx = x_pred - xp.transpose(x_obs, (1, 0, 2))
    # lags_yx (n_pred, n_obs, d)

    sigma_yx = model(xp.transpose(lags_yx, (2, 0, 1)))
    # sigma_yx (n_pred, n_obs)

    weights = xp.transpose(solve(xp.transpose(cov_mat_xx), xp.transpose(sigma_yx)))
    # weights (n_pred, n_obs)
    y_pred = xp.matmul(weights, y_obs)
    return y_pred


class LeafCovarianceModel(CovarianceModel):
    """Leaf class for covariance models without child models, such as the
    univariate models."""

    def __init__(self, *params, name=None):
        super().__init__((), *params, name=name)


class SumCovarianceModel(CovarianceModel):
    """
    A covariance model that represents the sum of multiple covariance models.
    The compute method returns the sum of the covariances of the children.
    """

    _parameters = []

    def __init__(self, *models, name: str = None):
        # SumCovarianceModel itself has no parameters, only children
        children = []
        for child in models:
            if isinstance(child, SumCovarianceModel):
                children.extend(child.children)
            else:
                children.append(child)
        super().__init__(children, name=name)

    def compute(self, lags: xp.ndarray, *params) -> xp.ndarray:
        """
        Compute the sum of covariances from all child models.
        """
        child_params = self._split_children_params(*params)
        result = self.children[0].compute(lags, *child_params[0])
        for child, child_param in zip(self.children[1:], child_params[1:]):
            result += child.compute(lags, *child_param)
        return result


class WeightedSumModel(CovarianceModel):
    """Combine two covariance models into a single model weighted by a
    mixing parameter theta."""

    theta = ModelParameter(
        default=xp.pi / 4, bounds=(0, xp.pi / 2), latex_display=r"\theta"
    )

    def __init__(
        self,
        model1: CovarianceModel,
        model2: CovarianceModel,
        theta: float = None,
        name: str = None,
    ):
        super().__init__((model1, model2), theta, name=name)

    def compute(self, lags: xp.ndarray, theta, *params) -> xp.ndarray:
        """Compute the rotated sum of the two child models."""
        children_params = self._split_children_params(*params)
        acv1 = self.children[0].compute(lags, *children_params[0])
        acv2 = self.children[1].compute(lags, *children_params[1])
        return xp.cos(theta) * acv1 + xp.sin(theta) * acv2


class ProductCovarianceModel(CovarianceModel):
    """
    A covariance model that represents the product of multiple covariance models.
    The compute method returns the product of the covariances of the children.
    """

    _parameters = []

    def __init__(self, *models, name: str = None):
        # ProductCovarianceModel itself has no parameters, only children
        children = []
        for child in models:
            if isinstance(child, ProductCovarianceModel):
                children.extend(child.children)
            else:
                children.append(child)
        super().__init__(children, name=name)

    def compute(self, lags: xp.ndarray, *params) -> xp.ndarray:
        """
        Compute the product of covariances from all child models.
        """
        child_params = self._split_children_params(*params)
        result = self.children[0].compute(lags, *child_params[0])
        for child, child_param in zip(self.children[1:], child_params[1:]):
            result *= child.compute(lags, *child_param)
        return result


class ReparameterizedModel(ModelInterface, ABC, Freezable):
    """
    Class that allows to use an alternative parameterization of a base model.
    """

    def __init__(self, base_model: ModelInterface, name: str = None):
        self.base_model = base_model
        self._parameter_bounds = {}
        self._frozen_parameters = []
        self.name = name
        super().__init__()

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, name):
        name = name if name else self.__class__.__name__
        self._name = name

    def copy(self):
        """Return a copy of the model."""
        duplicate = Freezable.copy(self)
        duplicate.base_model.unfreeze()
        return duplicate

    def frozen_copy(self):
        """Return a frozen copy of the model."""
        return Freezable.frozen_copy(self)

    @abstractmethod
    def map_parameters(self, *params):
        """Map free parameters to the base model's parameter space."""
        raise NotImplementedError()

    @abstractmethod
    def imap_parameters(self, *base_model_params):
        """Map base model parameters to the free parameter space (inverse of map_parameters)."""
        raise NotImplementedError()

    @property
    def parameters(self):
        return self.imap_parameters(*self.base_model.parameters)

    @property
    def n_parameters(self):
        return len(self.parameters)

    def get_parameter(self, name: str) -> xp.ndarray:
        """Return the value of the named parameter in the free parameter space.

        Returns None if the name matches no parameter of the base model.
        """
        if name not in self.parameter_names:
            return None
        return self.parameters[self.parameter_names.index(name)]

    def set_parameter(self, name: str, value: xp.ndarray) -> bool:
        """Set the value of the named parameter (given in the free parameter space).

        Returns True if the parameter was found and set, False otherwise.
        """
        if name not in self.parameter_names:
            return False
        current_parameters = self.parameters
        new_parameters = [
            current_parameters[i] if name != pname else value
            for i, pname in enumerate(self.parameter_names)
        ]
        mapped_parameters = self.map_parameters(*new_parameters)
        mapped_parameter = mapped_parameters[self.parameter_names.index(name)]
        self.base_model.set_parameter(name, mapped_parameter)
        return True

    def set_parameter_bounds(self, name: str, bounds: tuple[float, float]) -> None:
        """Set the bounds of the named (free) parameter."""
        self._parameter_bounds[name] = bounds

    @property
    def free_parameter_bounds(self):
        return [self._parameter_bounds[pname] for pname in self.free_parameter_names]

    @property
    def n_free_parameters(self):
        return len(self.free_parameters)

    @property
    def parameter_names(self):
        raise NotImplementedError()

    @property
    def free_parameter_names(self) -> tuple:
        return tuple(
            filter(
                lambda pname: pname not in self._frozen_parameters, self.parameter_names
            )
        )

    def compute(self, lags: xp.ndarray, *params) -> xp.ndarray:
        """Compute the base model after mapping the parameters."""
        base_model_params = self.map_parameters(*params)
        return self.base_model.compute(lags, *base_model_params)

    def __add__(self, other):
        return SumCovarianceModel(self, other)

    def __mul__(self, other):
        return ProductCovarianceModel(self, other)


def _all_parameter_bounds(model):
    """Bounds of every parameter of a model tree, aligned with parameter_names.

    For reparameterized models, the bounds of the innermost plain model are used.
    """
    if isinstance(model, CovarianceModel):
        bounds = [model._parameter_bounds[pname] for pname in model._parameters]
        for child in model.children:
            bounds.extend(_all_parameter_bounds(child))
        return bounds
    if isinstance(model, ReparameterizedModel):
        return _all_parameter_bounds(model.base_model)
    raise TypeError(f"Cannot determine parameter bounds for {type(model).__name__}")


def _as_float(value):
    return value.item() if hasattr(value, "item") else float(value)


class TransformedModel(ReparameterizedModel):
    """Alternative parameterization of a base model via per-parameter transforms.

    Each parameter of the base model is assigned one transform:
      - "identity": no transformation (default);
      - "log": the parameter is optimized in log space (map: exp, imap: log);
      - "sigmoid": the parameter is optimized unbounded and mapped to its
        bounds (map: lower + (upper - lower) * sigmoid(x), imap: logit).

    Parameters
    ----------
    base_model : ModelInterface
        The model to reparameterize.
    transforms : tuple[str], optional
        One transform per parameter of the base model, in the order of
        parameter_names. Defaults to "identity" for every parameter.
    name : str, optional
        Name for the model.
    """

    _TRANSFORMS = ("identity", "log", "sigmoid")
    _REPR_PREFIX = {"identity": "", "log": "log ", "sigmoid": "sigmoid "}

    def __init__(
        self,
        base_model: ModelInterface,
        transforms: tuple[str] = None,
        name: str = None,
    ):
        super().__init__(base_model, name=name)
        if transforms is None:
            transforms = ("identity",) * base_model.n_parameters
        if len(transforms) != base_model.n_parameters:
            raise ValueError(
                "The transforms tuple needs to have one entry per parameter of the base model."
            )
        invalid = sorted(set(transforms) - set(self._TRANSFORMS))
        if invalid:
            raise ValueError(
                f"Unknown transform(s) {invalid}; expected one of {list(self._TRANSFORMS)}."
            )
        self.transforms = tuple(transforms)
        self._sigmoid_bounds = None

    def _get_sigmoid_bounds(self):
        if self._sigmoid_bounds is None:
            self._sigmoid_bounds = _all_parameter_bounds(self.base_model)
        return self._sigmoid_bounds

    def map_parameters(self, *params):
        """Map optimized parameters to the base model's parameter space."""
        mapped = []
        bounds = None
        for i, (transform, param) in enumerate(zip(self.transforms, params)):
            param = xp.asarray(param)
            if transform == "log":
                mapped.append(xp.exp(param))
            elif transform == "sigmoid":
                if bounds is None:
                    bounds = self._get_sigmoid_bounds()
                lower, upper = bounds[i]
                sigmoid = 1.0 / (1.0 + xp.exp(-param))
                mapped.append(lower + (upper - lower) * sigmoid)
            else:
                mapped.append(param)
        return tuple(mapped)

    def imap_parameters(self, *params):
        """Map base model parameters to the optimized space (inverse of map_parameters)."""
        mapped = []
        bounds = None
        for i, (transform, param) in enumerate(zip(self.transforms, params)):
            param = xp.asarray(param)
            if transform == "log":
                mapped.append(xp.log(param))
            elif transform == "sigmoid":
                if bounds is None:
                    bounds = self._get_sigmoid_bounds()
                lower, upper = bounds[i]
                normalized = xp.clip(
                    (param - lower) / (upper - lower), 1e-10, 1 - 1e-10
                )
                mapped.append(xp.log(normalized / (1.0 - normalized)))
            else:
                mapped.append(param)
        return tuple(mapped)

    @property
    def parameter_names(self):
        return self.base_model.parameter_names

    @property
    def free_parameter_names(self):
        return self.base_model.free_parameter_names

    def freeze_parameter(self, name):
        """Freeze the named parameter of the base model."""
        self.base_model.freeze_parameter(name)

    def _transform_of(self, name):
        return self.transforms[self.parameter_names.index(name)]

    @property
    def parameters_repr(self):
        return tuple(
            self._REPR_PREFIX[transform] + repr_
            for transform, repr_ in zip(
                self.transforms, self.base_model.parameters_repr
            )
        )

    @property
    def free_parameters_repr(self):
        return tuple(
            self._REPR_PREFIX[self._transform_of(name)] + repr_
            for name, repr_ in zip(
                self.free_parameter_names, self.base_model.free_parameters_repr
            )
        )

    @property
    def free_parameter_bounds(self):
        base_bounds = dict(
            zip(
                self.base_model.free_parameter_names,
                self.base_model.free_parameter_bounds,
            )
        )
        bounds = []
        for name in self.free_parameter_names:
            if name in self._parameter_bounds:
                bounds.append(self._parameter_bounds[name])
                continue
            lower, upper = base_bounds[name]
            transform = self._transform_of(name)
            if transform == "log":
                bounds.append(
                    (
                        _as_float(xp.log(xp.asarray(lower))),
                        _as_float(xp.log(xp.asarray(upper))),
                    )
                )
            elif transform == "sigmoid":
                bounds.append((-float("inf"), float("inf")))
            else:
                bounds.append((lower, upper))
        return bounds


class LogScaleReparameterizedModel(TransformedModel):
    """Log-scale parameterization of a base model.

    Thin alias of TransformedModel: parameters selected by ``sel`` use the
    "log" transform, the others the "identity" transform. ``sel`` defaults to
    all parameters.
    """

    def __init__(self, base_model: ModelInterface, sel: tuple[bool] = None):
        if sel is None:
            sel = (True,) * base_model.n_parameters
        if len(sel) != base_model.n_parameters:
            raise ValueError(
                "The sel tuple needs to have one boolean value per parameter of the base model."
            )
        super().__init__(base_model, tuple("log" if s else "identity" for s in sel))

    @property
    def sel(self):
        return xp.array([t == "log" for t in self.transforms]).astype(bool)


class SigmoidReparameterizedModel(TransformedModel):
    """Sigmoid parameterization mapping unbounded parameters to the base model bounds.

    Thin alias of TransformedModel: parameters selected by ``sel`` use the
    "sigmoid" transform, the others the "identity" transform. ``sel`` defaults
    to all parameters. The sigmoid maps to the bounds of the innermost plain
    model, captured on first use.
    """

    def __init__(self, base_model: ModelInterface, sel: tuple[bool] = None):
        if sel is None:
            sel = (True,) * base_model.n_parameters
        if len(sel) != base_model.n_parameters:
            raise ValueError(
                "The sel tuple needs to have one boolean value per parameter of the base model."
            )
        super().__init__(base_model, tuple("sigmoid" if s else "identity" for s in sel))

    @property
    def sel(self):
        return xp.array([t == "sigmoid" for t in self.transforms]).astype(bool)


# ------------ backward compatibility aliases for renamed classes ---------
BaseCovarianceModel = LeafCovarianceModel
SumModel = SumCovarianceModel
ProductModel = ProductCovarianceModel
Sum2Models = WeightedSumModel


if __name__ == "__main__":
    from rich import print
    from debiased_spatial_whittle.models.univariate import SquaredExponentialModel

    model = SquaredExponentialModel(rho=32)
    print(model)
    lags = xp.array([[0.0, 0.0, 0.0], [0.0, 1.0, 2.0]])
    print(model(lags))

    model2 = LogScaleReparameterizedModel(model)
    print(model2.free_parameter_bounds)
