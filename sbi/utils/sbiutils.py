# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import logging
import os
import random
import warnings
from inspect import currentframe
from math import pi
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
)

import nflows.transforms as nflows_tf
import numpy as np
import torch
import torch.distributions.transforms as torch_tf
import zuko
from torch import Tensor, ones, zeros
from torch import nn as nn
from torch.distributions import (
    AffineTransform,
    Distribution,
    Independent,
    biject_to,
    constraints,
)
from torch.optim.adam import Adam

from sbi import __version__
from sbi.sbi_types import TorchTransform
from sbi.utils.pbar import end_progress_line, print_progress
from sbi.utils.torchutils import canonical_device, unwrap_mixture_support

_T = TypeVar("_T")
logger = logging.getLogger(__name__)


_SBI_ROOT = str(Path(__file__).parents[1]) + os.sep


def _stacklevel_to_caller(default: int = 2) -> int:
    """Return the `warnings.warn` stacklevel of the first frame outside sbi.

    Callers reach the warning through a different number of internal frames each
    (trainers, potential subclasses), so no constant is right for all of them. A
    constant also makes Python's "once per location" filter collapse every call in a
    process into one warning. (`warn(skip_file_prefixes=...)` would do this, but
    needs Python 3.12.)

    Args:
        default: Stacklevel to fall back to if every frame is inside sbi.

    Returns:
        Stacklevel that attributes the warning to the caller's own code.
    """
    frame = currentframe()
    frame = frame.f_back if frame is not None else None
    level = 1
    while frame is not None:
        if not frame.f_code.co_filename.startswith(_SBI_ROOT):
            return level
        frame = frame.f_back
        level += 1
    return default


def _split_train_validation(
    num_examples: int, validation_fraction: float, append_method: str
) -> Tuple[Tensor, Tensor]:
    """Return random training and validation indices; raise if either is empty.

    `append_method` names the method that adds data, for the error message.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError(
            f"`validation_fraction` must be strictly between 0 and 1, got "
            f"{validation_fraction}."
        )
    num_training_examples = int((1 - validation_fraction) * num_examples)
    num_validation_examples = num_examples - num_training_examples
    if num_training_examples == 0 or num_validation_examples == 0:
        raise ValueError(
            f"Splitting {num_examples} rows with "
            f"validation_fraction={validation_fraction} gives "
            f"{num_training_examples} training and {num_validation_examples} "
            f"validation rows, but both need at least one. Add more data with "
            f"`{append_method}` or change `validation_fraction`."
        )
    permuted_indices = torch.randperm(num_examples)
    return (
        permuted_indices[:num_training_examples],
        permuted_indices[num_training_examples:],
    )


def save_with_version(obj: Any, filename: Union[str, Path]) -> None:
    """Save an object with `torch.save()`, tagged with the current sbi version."""
    torch.save({"sbi_version": __version__, "object": obj}, filename)


def load_with_version(
    filename: Union[str, Path],
    expected_type: Type[_T],
    map_location: Optional[Union[str, torch.device]] = None,
) -> _T:
    """Load an object saved with `save_with_version()`.

    The file is unpickled, which can execute arbitrary code. Only load trusted files.

    Args:
        filename: Path to the file.
        expected_type: Class that the loaded object must be an instance of.
        map_location: Device to load the tensors on, see `torch.load()`.

    Returns:
        The loaded object.

    Raises:
        TypeError: If the file was not saved with `save()` or the loaded object is
            not an instance of `expected_type`.
    """
    payload = torch.load(filename, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or payload.keys() != {"sbi_version", "object"}:
        raise TypeError(f"{filename} was not saved with `save()`.")
    if payload["sbi_version"] != __version__:
        warnings.warn(
            f"{filename} was saved with sbi {payload['sbi_version']}, but the "
            f"installed version is {__version__}. Loading can fail or give a "
            "different behavior.",
            stacklevel=3,
        )
    obj = payload["object"]
    if not isinstance(obj, expected_type):
        raise TypeError(
            f"{filename} contains a `{type(obj).__name__}`, not a "
            f"`{expected_type.__name__}`."
        )
    return obj


def warn_if_invalid_for_zscoring(
    x: Tensor,
    outlier_iqr_factor: float = 10.0,
) -> None:
    """Warn if data has properties that may cause issues during z-scoring.

    This function checks for:
    1. Constant features (zero standard deviation) which would cause NaN
    2. Extreme outliers which may cause precision loss during z-scoring

    Extreme outliers are detected using a robust IQR-based method: values more than
    `outlier_iqr_factor * IQR` away from the quartiles are considered extreme.
    This is robust because IQR is not affected by the outliers themselves.

    Args:
        x: Data tensor of shape (num_samples, *features). For >2D tensors, features
            are flattened for checking.
        outlier_iqr_factor: Factor for IQR-based outlier detection. Values beyond
            Q1 - factor*IQR or Q3 + factor*IQR are considered extreme outliers.
            Default 10.0 (very conservative; standard is 1.5-3.0).

    Example:
        >>> x_normal = torch.randn(1000, 2)
        >>> warn_if_invalid_for_zscoring(x_normal)  # No warning
        >>> x_outlier = torch.randn(1000, 2)
        >>> x_outlier[0, 0] = 1000.0  # Add extreme outlier
        >>> warn_if_invalid_for_zscoring(x_outlier)  # Warns about dimension 0
    """
    # Flatten to 2D (N, D) for tensors with >2 dimensions (e.g., images)
    if x.ndim > 2:
        x = x.flatten(start_dim=1)

    # Handle edge case of single sample
    if x.shape[0] <= 1:
        warnings.warn(
            "Only one data sample provided. Z-scoring requires multiple samples "
            "to compute meaningful statistics. Consider adding more simulations.",
            UserWarning,
            stacklevel=2,
        )
        return

    constant_dims = torch.where(_is_constant(x))[0]
    if len(constant_dims) > 0:
        warnings.warn(
            f"Data has constant values in dimension(s) {constant_dims.tolist()}. "
            "These dimensions carry no information. Consider removing constant "
            "features from your data.",
            UserWarning,
            stacklevel=2,
        )
        return  # Skip outlier check if there are constant features

    # Check for extreme outliers using IQR-based detection (robust to outliers)
    q1, q3 = torch.quantile(
        x, torch.tensor([0.25, 0.75], device=x.device, dtype=x.dtype), dim=0
    )
    iqr = q3 - q1

    # For dimensions with zero IQR (e.g., discrete data), skip outlier check
    valid_iqr = iqr > 0
    if not valid_iqr.any():
        return

    lower_bound = q1 - outlier_iqr_factor * iqr
    upper_bound = q3 + outlier_iqr_factor * iqr

    # Vectorized outlier detection across all dimensions
    is_outlier = (x < lower_bound) | (x > upper_bound)  # (N, D)
    has_outlier_per_dim = is_outlier.any(dim=0)  # (D,)
    outlier_dims = torch.where(has_outlier_per_dim & valid_iqr)[0].tolist()

    if outlier_dims:
        warnings.warn(
            f"Data has extreme outliers in dimension(s) {outlier_dims} "
            f"(beyond {outlier_iqr_factor}x IQR from quartiles). "
            "This may cause precision loss during z-scoring, where distinct values "
            "become indistinguishable. Consider removing outliers from your data "
            "or setting `z_score_x='none'` (though this may affect training).",
            UserWarning,
            stacklevel=2,
        )


def x_shape_from_simulation(batch_x: Tensor) -> torch.Size:
    ndims = batch_x.ndim
    assert ndims >= 2, "Simulated data must be a batch with at least two dimensions."

    return batch_x[0].unsqueeze(0).shape


def del_entries(dic: Dict[str, Any], entries: Sequence = ()):
    """Delete entries from a dictionary.

    This is typically used to forward arguments to a method selectively, e.g. ignore
    'self' and '__class__' from `locals()`.
    """
    return {k: v for k, v in dic.items() if k not in entries}


def clamp_and_warn(name: str, value: float, min_val: float, max_val: float) -> float:
    """Return clamped value, logging an informative warning if different from value."""
    clamped_val = max(min_val, min(value, max_val))
    if clamped_val != value:
        logger.warning(
            f"{name}={value} was clamped to {clamped_val}; "
            f"must be in [{min_val},{max_val}] range"
        )

    return clamped_val


def z_score_parser(
    z_score_flag: Optional[str] = None,
) -> Tuple[bool, bool]:
    """Parses string z-score flag into booleans.

    Converts string flag into booleans denoting whether to z-score or not, and whether
    data dimensions are structured or independent.

    Args:
        z_score_flag: str flag for z-scoring method stating whether the data
            dimensions are "structured" or "independent", or does not require z-scoring
            ("none" or None). "transform_to_unconstrained" also returns no
            z-scoring: on the modeled variable, the caller replaces z-scoring with a
            transform to unconstrained space, derived from the support of a
            distribution such as the prior. Callers that do not implement this
            transform must reject the flag.

    Returns:
        Flag for whether or not to z-score, and whether data is structured
    """
    if (z_score_flag is None) or (z_score_flag == "none"):
        # Return Falses if "none" or None was passed.
        z_score_bool, structured_data = False, False

    elif (z_score_flag == "independent") or (z_score_flag == "structured"):
        # Got one of two valid z-scoring methods.
        z_score_bool = True
        structured_data = z_score_flag == "structured"
    elif z_score_flag == "transform_to_unconstrained":
        # Dependent on the distribution, the biject_to function
        # will provide e.g., a logit, exponential of z-scored distribution.
        z_score_bool, structured_data = False, False
    else:
        # Return warning due to invalid option, defaults to not z-scoring.
        raise ValueError(
            "Invalid z-scoring option. Use 'none', 'independent' "
            "'structured' or 'transform_to_unconstrained'."
        )

    return z_score_bool, structured_data


def assert_transform_to_unconstrained_supported(
    z_score_x: Optional[str],
    builder_name: str,
    suggestion: str,
) -> None:
    """Raise whenever ``z_score_x == "transform_to_unconstrained"``.

    This is a guard to be called from builders that do *not* implement the
    ``transform_to_unconstrained`` option; it unconditionally raises when the flag is
    set, so the caller is responsible for only invoking it from such builders.

    The ``transform_to_unconstrained`` z-scoring option derives a bijection from the
    prior's support (rather than batch statistics). It is implemented for the
    conditional Zuko and nflows builders and for ``build_mdn``. For the other builders,
    ``z_score_parser`` returns ``(False, False)`` for this flag, which would otherwise
    make the option a silent no-op (the model is built with no reparametrization at
    all). This guard turns that silent no-op into a clear error.

    Args:
        z_score_x: The z-scoring option passed by the user.
        builder_name: Name of the calling builder, for the error message.
        suggestion: Builder-specific hint on what to use instead.

    Raises:
        ValueError: If ``z_score_x == "transform_to_unconstrained"``.
    """
    if z_score_x == "transform_to_unconstrained":
        raise ValueError(
            f"`z_score_x='transform_to_unconstrained'` is not supported by "
            f"`{builder_name}`. {suggestion}"
        )


def standardizing_transform(
    batch_t: Tensor,
    structured_dims: bool = False,
    min_std: Optional[float] = None,
) -> "StandardizingTransform":
    """Builds standardizing transform for nflows

    Args:
        batch_t: Batched tensor from which mean and std deviation are computed,
            across the first dimension or, for structured data, over all values.
        structured_dims: Whether data dimensions are structured (e.g., time-series,
            images), which uses one mean and one std over all values of the batch, or
            independent (default), which z-scores dimensions independently.
        min_std: Minimum of the standard deviation, to avoid division by zero. If
            None, 1e-14 times the data's largest absolute value, so that data at a
            tiny scale (e.g. ~1e-22) is standardized too.

    Returns:
        Affine transform for z-scoring
    """
    return StandardizingTransform(*z_standardization(batch_t, structured_dims, min_std))


def standardizing_transform_zuko(
    batch_t: Tensor,
    structured_dims: bool = False,
    min_std: Optional[float] = None,
) -> "ZukoStandardizingTransform":
    """Builds standardizing transform for Zuko flows

    Args:
        batch_t: Batched tensor from which mean and std deviation are computed,
            across the first dimension or, for structured data, over all values.
        structured_dims: Whether data dimensions are structured (e.g., time-series,
            images), which uses one mean and one std over all values of the batch, or
            independent (default), which z-scores dimensions independently.
        min_std: Minimum of the standard deviation, to avoid division by zero. If
            None, 1e-14 times the data's largest absolute value, so that data at a
            tiny scale (e.g. ~1e-22) is standardized too.

    Returns:
        Affine transform for z-scoring
    """
    return ZukoStandardizingTransform(
        *z_standardization(batch_t, structured_dims, min_std)
    )


def _patch_inverse_transform_pickling() -> None:
    """Keep ``_inv`` when pickling ``_InverseTransform`` (pytorch/pytorch#191197).

    ``Transform.__getstate__`` clears ``_inv`` as a reciprocal cache, but
    ``_InverseTransform`` stores its wrapped transform there, so pickling it yields
    ``Inverse(None)``. Applied at import since ``__getstate__`` runs when writing.
    """
    if "__getstate__" in torch_tf._InverseTransform.__dict__:
        return

    def __getstate__(self) -> Dict[str, Any]:
        return self.__dict__.copy()  # Keep `_inv`: wrapped transform, not a cache.

    torch_tf._InverseTransform.__getstate__ = __getstate__


_patch_inverse_transform_pickling()


class CallableTransform(nn.Module):
    """Own a PyTorch transform as a movable, picklable module.

    Transform tensors are intentionally absent from ``state_dict``; callers rebuild
    the transform before loading estimator weights.
    """

    def __init__(self, transform: TorchTransform):
        super().__init__()
        if not isinstance(transform, TorchTransform):
            raise ValueError(
                f"CallableTransform requires a torch Transform, got {type(transform)}."
            )
        # Store an inverse as its forward, so a forward that is an `nn.Module` stays
        # a registered submodule.
        self._is_inverse = isinstance(transform, torch_tf._InverseTransform)
        self._transform = transform.inv if self._is_inverse else transform

    @property
    def transform(self) -> TorchTransform:
        """Return the transform in the orientation supplied at construction."""
        return self._transform.inv if self._is_inverse else self._transform

    def forward(self) -> TorchTransform:
        return self.transform

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        _apply_to_transform(self._transform, fn)
        return self


def biject_transform_zuko(
    transform: TorchTransform,
) -> zuko.flows.UnconditionalTransform:
    """
    Wraps a pytorch transform in a Zuko unconditional transform on a bounded interval.

    Args:
        transform: a bijective transformation for Zuko, depending on the input
        (e.g., logit, exponential or z-scored)

    Returns:
        Zuko bijective transformation
    """
    return zuko.flows.UnconditionalTransform(
        CallableTransform(transform),
        buffer=True,
    )


def _z_score_std(
    centered: Tensor,
    mean: Tensor,
    dims: Union[int, Tuple[int, ...]],
    count: Union[int, Tensor],
    largest: Tensor,
    skip: Tensor,
    min_std: Optional[float],
    unit_std_for_constant: bool = True,
) -> Tensor:
    """Standard deviation for z-scoring, shared by all z-scoring statistics.

    Args:
        centered: Deviations from the mean, zero where a value is missing.
            Overwritten, to save memory.
        mean: Mean of each feature, to detect spreads that are only rounding.
        dims: Dimensions to reduce over.
        count: Number of values per feature.
        largest: Largest absolute value per feature, for the units and the floor.
        skip: Features without a usable spread, e.g. constant ones.
        min_std: Absolute floor of the std. If None, 1e-14 times `largest`.
        unit_std_for_constant: Whether skipped features, and those whose spread is
            below the float resolution of their mean, get std one. If False, they
            get std zero, raised to the floor.
    """
    # Square in power-of-two units, so ~1e-22 values don't underflow.
    # Compute at least in float32, so float16 neither overflows nor underflows.
    dtype = centered.dtype
    wide = torch.promote_types(dtype, torch.float32)
    largest = largest.detach().to(wide)
    unit = torch.exp2(torch.floor(torch.log2(largest)) - 1)
    # All-zero data, or a unit that underflows for subnormal data.
    unit = unit.clamp(min=torch.finfo(wide).tiny)
    num_minus_one = torch.as_tensor(count, device=unit.device) - 1
    # In place: both callers own `centered`, which is as large as the data.
    var = centered.to(wide).div_(unit).pow_(2).sum(dim=dims)
    var = var / num_minus_one.clamp(min=1)
    if min_std is None:
        floor = 1e-14 * torch.where(largest > 0, largest, torch.ones_like(largest))
    else:
        floor = torch.full_like(unit, min_std)
    floor = floor.clamp(min=torch.finfo(dtype).tiny).to(dtype)

    if unit_std_for_constant:
        # A spread below the float resolution of the mean is rounding, not data.
        resolution = torch.finfo(dtype).eps * mean.to(wide) / unit
        skip = skip | (var <= resolution**2)
    # Replace the variance before the sqrt, whose gradient at zero is infinite.
    std = (torch.where(skip, torch.ones_like(var), var).sqrt() * unit).to(dtype)
    _warn_if_below_resolution(mean, std, skip)
    fallback = torch.ones_like(std) if unit_std_for_constant else floor
    return torch.where(skip, fallback, torch.maximum(std, floor))


def _is_constant(values: Tensor) -> Tensor:
    """Return whether each feature of `values` (batch, features) has one value."""
    return values.amax(dim=0) == values.amin(dim=0)


def z_standardization(
    batch_t: Tensor,
    structured_dims: bool = False,
    min_std: Optional[float] = None,
    unit_std_for_constant: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Computes mean and standard deviation for z-scoring

    Args:
        batch_t: Batched tensor from which mean and std deviation are computed,
            across the first dimension or, for structured data, over all values.
        structured_dims: Whether data dimensions are structured (e.g., time-series,
            images), which uses one mean and one std over all values of the batch, or
            independent (default), which z-scores dimensions independently.
        min_std: Minimum of the standard deviation, to avoid division by zero. If
            None, 1e-14 times the data's largest absolute value, so that data at a
            tiny scale (e.g. ~1e-22) is standardized too. With
            `unit_std_for_constant`, constant features get std one even if
            `min_std` is larger.
        unit_std_for_constant: Whether constant features, also those that vary only
            by rounding, get std one, as in scikit-learn's `StandardScaler`, so they
            are centred but not rescaled. If False, they keep their own spread,
            floored by `min_std`, for estimators that use the std as the spread of
            the data and not only to rescale it.

    Returns:
        Mean and standard deviation for z-scoring. From a single valid row, the
        mean is that row and the std is one, so a net built from one row can load
        trained weights.
    """
    is_valid_t, *_ = handle_invalid_x(batch_t, True)
    valid_t = batch_t[is_valid_t]
    values = valid_t.reshape(-1) if structured_dims else valid_t
    t_mean = values.mean(dim=0)

    if len(valid_t) == 1:
        warnings.warn(
            "z-scoring from a single valid row: the mean is that row and the std is "
            "one, which does not represent your data. This is only useful to rebuild "
            "a net and then load trained weights with `load_state_dict()`. To train, "
            "pass more than one valid row. To save and load a whole trainer or "
            "posterior, use their `save()` and `load()` methods.",
            UserWarning,
            stacklevel=2,
        )
        return t_mean, torch.ones_like(t_mean)

    # From the extremes, without a copy of the data as `values.abs()` would make.
    highest, lowest = values.amax(dim=0), values.amin(dim=0)
    equal = highest == lowest
    largest = torch.maximum(highest.abs(), lowest.abs())
    # The float32 mean of equal values is off by rounding, so take the value itself.
    t_mean = torch.where(equal, values[0], t_mean)
    values.sub_(t_mean)  # `valid_t` is a copy of the batch
    residual = values.mean(dim=0)
    values.sub_(residual)
    t_mean = t_mean + residual
    t_std = _z_score_std(
        values,
        t_mean,
        0,
        len(values),
        largest,
        equal,
        min_std,
        unit_std_for_constant,
    )
    return t_mean, t_std


def _warn_if_below_resolution(mean: Tensor, std: Tensor, skip: Tensor) -> None:
    """Warn about features whose std spans fewer than about 100 representable
    values at their mean: the data lost precision before z-scoring.

    Args:
        mean: Mean of each feature, or one pooled mean.
        std: Standard deviation of each feature, or one pooled std.
        skip: Features not to check, e.g. constant ones.
    """
    eps = torch.finfo(std.dtype).eps
    low = ~skip & (std < 100 * eps * mean.abs())
    if low.any():
        where = (
            f"Dimension(s) {low.flatten().nonzero().flatten().tolist()}"
            if low.ndim
            else "The data"
        )
        warnings.warn(
            f"{where} have a std below {100 * eps:.1e} "
            f"of their mean, so {std.dtype} resolves fewer than about 100 values "
            "per std. Subtract an offset before training (and from the prior, for "
            "parameters).",
            UserWarning,
            stacklevel=_stacklevel_to_caller(),
        )


class _MeanStdBuffers(nn.Module):
    """Holds `mean` and `std` as buffers, so `.to()` moves and casts them."""

    def __init__(self, mean: Union[Tensor, float], std: Union[Tensor, float]):
        super().__init__()
        mean, std = map(torch.as_tensor, (mean, std))
        self.register_buffer("_mean", mean)
        self.register_buffer("_std", std)

    @property
    def mean(self) -> Tensor:
        return self._mean

    @property
    def std(self) -> Tensor:
        return self._std

    def __setstate__(self, state: Dict[str, Any]) -> None:
        # Older pickles carry plain `mean`/`std` attributes; drop them so only the
        # buffers remain.
        state.pop("mean", None)
        state.pop("std", None)
        super().__setstate__(state)


def _shift_scale_to_mean_std(
    state_dict: Dict[str, Tensor], prefix: str, shift: str, scale: str
) -> None:
    """Converts the z-scoring buffers of older sbi, `x * scale + shift`, in place to
    `_mean` and `_std`, so that their state dicts still load."""
    if prefix + shift in state_dict and prefix + scale in state_dict:
        scale_t = state_dict.pop(prefix + scale)
        state_dict[prefix + "_mean"] = -state_dict.pop(prefix + shift) / scale_t
        state_dict[prefix + "_std"] = 1 / scale_t


class StandardizingTransform(_MeanStdBuffers, nflows_tf.Transform):
    """nflows z-scoring `(x - mean) / std`, inverse `z * std + mean`.

    Subtracting first keeps neighbouring float32 values apart; nflows'
    `x * scale + shift` rounds a term of size mean / std before it cancels.
    """

    def _logabsdet(self, inputs: Tensor) -> Tensor:
        logabsdet = -self._std.log().expand(inputs.shape[1:]).sum()
        return logabsdet.expand(inputs.shape[0])

    def forward(
        self, inputs: Tensor, context: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        return (inputs - self._mean) / self._std, self._logabsdet(inputs)

    def inverse(
        self, inputs: Tensor, context: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        return inputs * self._std + self._mean, -self._logabsdet(inputs)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        _shift_scale_to_mean_std(state_dict, prefix, "_shift", "_scale")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class NFlowsTorchTransform(nflows_tf.Transform):
    """nflows wrapper of a PyTorch bijection, e.g. the map to unconstrained space.

    The bijection is owned by a `CallableTransform`, so it follows `.to()`, dtype
    casts and pickling. As with `CallableTransform`, its tensors are not in
    `state_dict`: rebuild the estimator from the same distribution before loading
    weights.
    """

    def __init__(self, transform: TorchTransform):
        super().__init__()
        self._callable_transform = CallableTransform(transform)

    def forward(
        self, inputs: Tensor, context: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        transform = self._callable_transform.transform
        outputs = transform(inputs)
        return outputs, transform.log_abs_det_jacobian(inputs, outputs)

    def inverse(
        self, inputs: Tensor, context: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        transform = self._callable_transform.transform
        outputs = transform.inv(inputs)
        return outputs, -transform.log_abs_det_jacobian(outputs, inputs)


class ZukoStandardizingTransform(_MeanStdBuffers, zuko.lazy.LazyTransform):
    """zuko z-scoring `(x - mean) / std`, inverse `z * std + mean`, see
    `StandardizingTransform`."""

    def forward(self, c: Optional[Tensor] = None) -> TorchTransform:
        return AffineTransform(loc=self._mean, scale=self._std).inv

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        _shift_scale_to_mean_std(state_dict, prefix, "loc", "scale")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class Standardize(_MeanStdBuffers):
    """Z-scores its input: `(input - mean) / std`."""

    def forward(self, tensor):
        return (tensor - self._mean) / self._std


def nan_tolerant_input_net(net: Optional[nn.Module]) -> Optional[nn.Module]:
    """Return the module that consumes the raw `x` if it declares
    `accepts_nan_input`, else None.

    Only `net` itself or, for an `nn.Sequential`, its first layer after leading
    `Standardize` layers counts, so NaN cannot reach an unmarked module first.
    """
    if isinstance(net, nn.Sequential):
        first = next((m for m in net if not isinstance(m, Standardize)), None)
        return nan_tolerant_input_net(first)
    return net if getattr(net, "accepts_nan_input", False) else None


def standardizing_net(
    batch_t: Tensor,
    structured_dims: bool = False,
    min_std: Optional[float] = None,
) -> nn.Module:
    """Builds standardizing network

    Args:
        batch_t: Batched tensor from which mean and std deviation are computed,
            across the first dimension or, for structured data, over all values.
        structured_dims: Whether data dimensions are structured (e.g., time-series,
            images), which uses one mean and one std over all values of the batch, or
            independent (default), which z-scores dimensions independently.
        min_std: Minimum of the standard deviation, to avoid division by zero. If
            None, 1e-14 times the data's largest absolute value, so that data at a
            tiny scale (e.g. ~1e-22) is standardized too.

    Returns:
        Neural network module for z-scoring
    """

    t_mean, t_std = z_standardization(batch_t, structured_dims, min_std)

    nan_in_stats = torch.logical_or(torch.isnan(t_mean).any(), torch.isnan(t_std).any())
    assert not nan_in_stats, """Training data mean or std for standardizing net must not
                            contain NaNs. In case you are encoding missing trials with
                            NaNs, use a `PermutationInvariantEmbedding`, which z-scores
                            over the real trials, or set z_score_x='none'."""

    return Standardize(t_mean, t_std)


def _first_input_module(embedding_net: nn.Module) -> Optional[nn.Module]:
    """Return the first non-`Standardize` module receiving raw input."""
    if isinstance(embedding_net, nn.Sequential):
        first = next((m for m in embedding_net if not isinstance(m, Standardize)), None)
        return _first_input_module(first) if first is not None else None
    return embedding_net


def _is_spectral_conv_with_positions(batch: Tensor, embedding_net: nn.Module) -> bool:
    """Return whether a `SpectralConvEmbedding` gets 4D `(signal, positions)`."""
    from sbi.neural_nets.embedding_nets.SC_embedding import SpectralConvEmbedding

    return (
        isinstance(_first_input_module(embedding_net), SpectralConvEmbedding)
        and batch.ndim == 4
        and batch.shape[1] == 2
    )


def _spectral_signal_standardizing_net(
    batch: Tensor, structured_dims: bool = False, min_std: Optional[float] = None
) -> Standardize:
    """Build a z-scoring layer that standardizes signal and leaves positions raw."""
    t_mean, t_std = z_standardization(batch[:, :1], structured_dims, min_std)

    nan_in_stats = torch.logical_or(torch.isnan(t_mean).any(), torch.isnan(t_std).any())
    assert not nan_in_stats, (
        "Training data mean or std for standardizing net must not contain NaNs."
    )

    if structured_dims:
        full_mean = torch.stack([t_mean, torch.zeros_like(t_mean)]).reshape(2, 1, 1)
        full_std = torch.stack([t_std, torch.ones_like(t_std)]).reshape(2, 1, 1)
    else:
        full_mean = torch.cat([t_mean, torch.zeros_like(t_mean)], dim=0)
        full_std = torch.cat([t_std, torch.ones_like(t_std)], dim=0)
    return Standardize(full_mean, full_std)


def build_z_scored_embedding_net(
    batch: Tensor,
    z_score: Optional[str] = "independent",
    embedding_net: nn.Module = nn.Identity(),
) -> nn.Module:
    """Prepends a z-scoring layer to an embedding net if z-scoring is requested.

    Args:
        batch: Batch of inputs to the embedding net, used to compute the z-score
            statistics.
        z_score: Whether to z-score the inputs, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
            For a `PermutationInvariantEmbedding`, the statistics come from all real
            trials pooled over the trial axis, and trials with NaN or Inf, e.g.,
            padded trials, are left out. The z-scoring then does not depend on
            the order or the number of the trials.
        embedding_net: Embedding net that receives the (z-scored) inputs.

    Returns:
        `nn.Sequential(standardizing_net, embedding_net)` if z-scoring is requested,
        otherwise `embedding_net` itself.

    Raises:
        ValueError: If `z_score` is `transform_to_unconstrained`. It needs the
            distribution of the variable it transforms, which an input of an
            embedding net does not have.
    """
    if z_score == "transform_to_unconstrained":
        raise ValueError(
            "`transform_to_unconstrained` is not supported for the condition or "
            "for classifier inputs. It is only implemented for the modeled "
            "variable of the Zuko flows and the MDN. Use 'none', 'independent' "
            "or 'structured' instead."
        )
    z_score_bool, structured = z_score_parser(z_score)
    if z_score_bool:
        if _receives_trials(embedding_net):
            standardize = _trial_standardizing_net(batch, structured)
        elif _is_spectral_conv_with_positions(batch, embedding_net):
            standardize = _spectral_signal_standardizing_net(batch, structured)
        else:
            standardize = standardizing_net(batch, structured)
        embedding_net = nn.Sequential(standardize, embedding_net)
    return embedding_net


def _receives_trials(embedding_net: nn.Module) -> bool:
    """Return whether a `PermutationInvariantEmbedding` receives the raw input,
    also inside an `nn.Sequential`."""
    # Imported here: the embedding nets import this module.
    from sbi.neural_nets.embedding_nets import PermutationInvariantEmbedding

    net = nan_tolerant_input_net(embedding_net)
    return isinstance(net, PermutationInvariantEmbedding)


def _trial_standardizing_net(batch: Tensor, structured_dims: bool) -> Standardize:
    """Z-scoring layer for iid trials along axis 1 of `batch`.

    The statistics come from all real trials pooled over the trial axis, so they
    broadcast over any number and order of trials. Trials with NaN or Inf, e.g.,
    padded trials, are left out, so the statistics also exist when no simulation
    is complete.
    """
    t_mean, t_std = z_standardization(batch.flatten(0, 1), structured_dims)
    if not structured_dims:
        # Add the trial axis to broadcast over the trials.
        t_mean, t_std = t_mean.unsqueeze(0), t_std.unsqueeze(0)
    return Standardize(t_mean, t_std)


def handle_invalid_x(
    x: Tensor, exclude_invalid_x: bool = True
) -> Tuple[Tensor, int, int]:
    """Return Tensor mask that is True where simulations `x` are valid.

    Additionally return number of NaNs and Infs that were found.

    Note: If `exclude_invalid_x` is False, then mask will be True everywhere, ignoring
        potential NaNs and Infs.

    Raises:
        ValueError: If no valid simulation is left.
    """

    batch_size = x.shape[0]

    # Squeeze to cover all dimensions in case of multidimensional x.
    x = x.reshape(batch_size, -1)

    # TODO: add option to allow for NaNs in certain dimensions, e.g., to encode varying
    # numbers of trials.
    x_is_nan = torch.isnan(x).any(dim=1)
    x_is_inf = torch.isinf(x).any(dim=1)
    num_nans = int(x_is_nan.sum().item())
    num_infs = int(x_is_inf.sum().item())

    if exclude_invalid_x:
        is_valid_x = ~x_is_nan & ~x_is_inf
    else:
        is_valid_x = ones(batch_size, dtype=torch.bool, device=x.device)

    if is_valid_x.sum() == 0:
        raise ValueError(
            "No valid data entries left after excluding NaNs and Infs. In case you "
            "are encoding missing trials with NaNs, set exclude_invalid_x=False and "
            "use a `PermutationInvariantEmbedding`, which z-scores over the real "
            "trials."
        )

    return is_valid_x, num_nans, num_infs


def handle_invalid_inputs_for_simformer(
    inputs: Tensor,
    condition_masks: Optional[Tensor] = None,
    exclude_invalid_x: bool = True,
) -> Tuple[Tensor, Optional[Tensor], Tensor]:
    """Prepare inputs with invalid (NaN or Inf) entries for a masked loss.

    Invalid entries are set to zero and marked latent in the condition mask (a
    variable with any invalid feature is latent), and the returned validity mask
    excludes them from the loss, so that the network is never trained to reproduce
    the placeholder values.

    Note: If `exclude_invalid_x` is False, the tensors are returned as is and every
    entry counts as valid.

    Args:
        inputs: Batch of inputs, `(B, T)` or `(B, T, F)`.
        condition_masks: Optional condition masks, `(B, T)`.
        exclude_invalid_x: Whether to exclude invalid entries.

    Returns:
        The cleaned inputs, the updated condition masks, and the boolean validity
        mask of the shape of `inputs`.
    """
    if not exclude_invalid_x:
        return inputs, condition_masks, torch.ones_like(inputs, dtype=torch.bool)

    valid = torch.isfinite(inputs)
    if bool(valid.all()):
        return inputs, condition_masks, valid
    if not bool(valid.any()):
        raise ValueError(
            "No valid data entries left after excluding NaNs and Infs. In case you "
            "are encoding missing trials with NaNs consider setting "
            "exclude_invalid_x=False and z_score_x=None to disable z-scoring."
        )

    # The value is irrelevant: these entries are latent and excluded from the loss.
    inputs = torch.where(valid, inputs, torch.zeros_like(inputs))
    if condition_masks is not None:
        node_valid = valid if valid.shape == condition_masks.shape else valid.all(-1)
        condition_masks = condition_masks.bool() & node_valid
    return inputs, condition_masks, valid


def npe_msg_on_invalid_x(
    num_nans: int,
    num_infs: int,
    exclude_invalid_x: bool,
    algorithm: str,
    nan_padding: bool = False,
) -> None:
    """Warn if there are NaNs or Infs, appropriate to single-round NPE.

    NPE allows to discard invalid simulations. Thus, we simply warn if invalid
    simulations are found (and they are removed from the dataset in
    `append_simulations()`.

    With `nan_padding=True`, the embedding net of `x` accepts NaN input, e.g.,
    NaN-padded trials. Simulations with NaN are then valid input: keeping them
    with `exclude_invalid_x=False` is not warned about, and excluding them is.
    """

    if num_nans + num_infs > 0:
        if nan_padding and num_infs == 0:
            if exclude_invalid_x:
                logger.warning(
                    f"Found {num_nans} simulations with NaN. They will be excluded "
                    "from training, although the embedding net accepts NaN, e.g., "
                    "as padded trials. Pass `exclude_invalid_x=False` to train on "
                    "them."
                )
            else:
                logger.info(
                    f"Found {num_nans} simulations with NaN. They are kept, because "
                    "the embedding net accepts NaN, e.g., as padded trials."
                )
        elif exclude_invalid_x:
            logger.warning(
                f"Found {num_nans} NaN simulations and {num_infs} Inf simulations. "
                "They will be excluded from training."
            )
        else:
            logger.warning(
                f"Found {num_nans} NaN simulations and {num_infs} Inf simulations. "
                "They are not excluded from training due to `exclude_invalid_x=False`. "
                "Training will likely fail, we strongly recommend "
                f"`exclude_invalid_x=True` for {algorithm}."
            )


def nle_nre_apt_msg_on_invalid_x(
    num_nans: int, num_infs: int, exclude_invalid_x: bool, algorithm: str
) -> None:
    """Warn or raise on NaNs or Infs, for NLE, NRE, or atomic NPE-C.

    This will raise an error in the default case of `exclude_invalid_x=False` since
    NLE/NRE/atomic NPE-C do not allow to discard invalid simulations (Glöckler et al.
    2021). If `exclude_invalid_x` has explicitly been set to `True` by the user, this
    function will give a warning about the systematic error.
    """

    if num_nans + num_infs > 0:
        if exclude_invalid_x:
            logger.warning(
                f"Found {num_nans} NaN simulations and {num_infs} Inf simulations. "
                f"These will be discarded from training due to "
                f"`exclude_invalid_x=True`. Please be aware that this gives "
                f"systematically wrong results for {algorithm} and is only recommended "
                f"for expert users."
            )
        else:
            raise ValueError(
                f"Found {num_nans} NaN simulations and {num_infs} Inf simulations. "
                f"{algorithm} does not allow invalid simulations. "
                f"Replace the invalid values with an unreasonably low or high value."
            )


def simformer_msg_on_invalid_x(
    num_nans: int, num_infs: int, exclude_invalid_x: bool, algorithm: str
) -> None:
    if num_nans + num_infs > 0:
        if exclude_invalid_x:
            logging.warning(
                f"Found {num_nans} NaN simulations and {num_infs} Inf simulations. "
                "Samples presenting invalid entries will be forced to be latent in "
                "the condition mask."
            )
        else:
            logging.warning(
                f"Found {num_nans} NaN simulations and {num_infs} Inf simulations. "
                "They are not excluded from training due to `exclude_invalid_x=False`."
                "Training will likely fail, we strongly recommend "
                f"`exclude_invalid_x=True` for {algorithm}."
            )


def get_simulations_since_round(
    data: List, data_round_indices: List, starting_round_index: int
) -> Tensor:
    """
    Returns tensor with all data coming from a round >= `starting_round`.

    Args:
        data: Each list entry contains a set of data (either parameters, simulation
            outputs, or prior masks).
        data_round_indices: List with same length as data, each entry is an integer that
            indicates which round the data is from.
        starting_round_index: From which round onwards to return the data. We start
            counting from 0.

    Raises:
        ValueError: If the selected entries are stored on different devices.
    """
    selected = [
        t
        for t, r in zip(data, data_round_indices, strict=False)
        if r >= starting_round_index
    ]
    devices = sorted({canonical_device(t.device) for t in selected})
    if len(devices) > 1:
        raise ValueError(
            "The selected simulations are stored on different devices: "
            f"{', '.join(devices)}. Store all simulations on one device."
        )
    return torch.cat(selected)


def mask_sims_from_prior(round_: int, num_simulations: int) -> Tensor:
    """Returns Tensor True where simulated from prior parameters.

    Args:
        round_: Current training round, starting at 0.
        num_simulations: Actually performed simulations. This number can be below
            the one fixed for the round if leakage correction through sampling is
            active and `patience` is not enough to reach it.
    """

    prior_mask_values = ones if round_ == 0 else zeros
    return prior_mask_values((num_simulations, 1), dtype=torch.bool)


def batched_mixture_vmv(matrix: Tensor, vector: Tensor) -> Tensor:
    """
    Returns (vector.T * matrix * vector).

    Doing this with einsum() allows for vector and matrix to be batched and have
    several mixture components. In other words, we deal with cases where the matrix and
    vector have two leading dimensions (batch_dim, num_components, **).

    Args:
        matrix: Matrix of shape
            (batch_dim, num_components, parameter_dim, parameter_dim).
        vector: Vector of shape (batch_dim, num_components, parameter_dim).

    Returns:
        Product (vector.T * matrix * vector) of shape (batch_dim, num_components).
    """
    return torch.einsum("bci, bci -> bc", vector, batched_mixture_mv(matrix, vector))


def batched_mixture_mv(matrix: Tensor, vector: Tensor) -> Tensor:
    """
    Returns (matrix * vector).

    Doing this with einsum() allows for vector and matrix to be batched and have
    several mixture components. In other words, we deal with cases where the matrix and
    vector have two leading dimensions (batch_dim, num_components, **).

    Args:
        matrix: Matrix of shape
            (batch_dim, num_components, parameter_dim, parameter_dim).
        vector: Vector of shape (batch_dim, num_components, parameter_dim).

    Returns:
        Product (matrix * vector) of shape (batch_dim, num_components, parameter_dim).
    """
    return torch.einsum("bcij,bcj -> bci", matrix, vector)


def expit(theta_t: Tensor, lower_bound: Tensor, upper_bound: Tensor) -> Tensor:
    """
    Return the expit() of an input.

    The `expit` transforms an unbounded input to the interval
    `[lower_bound, upper_bound]`.

    Args:
        theta_t: Input to be transformed.
        lower_bound: Lower bound of the transformation.
        upper_bound: Upper bound of the transformation.

    Returns: theta that is bounded between `lower_bound` and `upper_bound`.
    """
    range_ = upper_bound - lower_bound
    return range_ / (1 + torch.exp(-theta_t)) + lower_bound


def logit(theta: Tensor, lower_bound: Tensor, upper_bound: Tensor) -> Tensor:
    """
    Return the logit() of an input.

    The `logit` maps the interval `[lower_bound, upper_bound]` to an unbounded space.

    Args:
        theta: Input to be transformed.
        lower_bound: Lower bound of the transformation.
        upper_bound: Upper bound of the transformation.

    Returns: theta_t that is unbounded.
    """
    range_ = upper_bound - lower_bound
    theta_01 = (theta - lower_bound) / range_

    return torch.log(theta_01 / (1 - theta_01))


def check_dist_class(
    dist, class_to_check: Union[Type[Distribution], Tuple[Type[Distribution], ...]]
) -> Tuple[bool, Optional[Distribution]]:
    """Returns whether the `dist` is instance of `class_to_check`.

    The dist can be hidden in an Independent distribution, a Boxuniform or in a wrapper.
    E.g., when the user called `process_prior`, the distribution will in fact be a
    `PytorchReturnTypeWrapper`. Thus, we need additional checks.

    Args:
        dist: Distribution to be checked.
        class_to_check: Class or tuple of classes to check against.

    Returns:
        Whether the `dist` is `class_to_check` and the `dist` itself.
    """

    # Direct check.
    if isinstance(dist, class_to_check):
        return True, dist
    # Reveal prior dist wrapped by user input checks or BoxUniform / Independent.
    else:
        if hasattr(dist, "prior"):
            dist = dist.prior
        if isinstance(dist, Independent):
            dist = dist.base_dist

        # Check dist.
        if isinstance(dist, class_to_check):
            is_instance = True
            return_dist = dist
        else:
            is_instance = False
            return_dist = None

        return is_instance, return_dist


def prior_support_is_bounded(prior: Any) -> Optional[bool]:
    """Return whether the support of a continuous prior is bounded.

    Args:
        prior: Prior distribution.

    Returns:
        False if the support is the real space, True otherwise, and None if the prior
        does not define a `support`.
    """
    if prior is None:
        return False
    try:
        support = prior.support
    except (NotImplementedError, AttributeError):
        return None
    return not _constraint_is_real(support)


def _constraint_is_real(constraint: constraints.Constraint) -> bool:
    """Return whether a constraint is the real space.

    The `cat` support of a `MultipleIndependent` prior is real only if every part is.
    """
    while hasattr(constraint, "base_constraint"):
        constraint = constraint.base_constraint
    if isinstance(constraint, constraints._Cat):
        return all(_constraint_is_real(c) for c in constraint.cseq)
    return isinstance(constraint, constraints._Real)


def has_prior_restriction(prior: Any) -> bool:
    """Whether a prior is a `RestrictedPrior`, also inside sbi's prior wrappers."""
    from sbi.utils.restriction_estimator import RestrictedPrior
    from sbi.utils.user_input_checks_utils import (
        MultipleIndependent,
        PytorchReturnTypeWrapper,
    )

    if isinstance(prior, PytorchReturnTypeWrapper):
        return has_prior_restriction(prior.prior)
    if isinstance(prior, MultipleIndependent):
        return any(has_prior_restriction(dist) for dist in prior.dists)
    return isinstance(prior, RestrictedPrior)


def within_support(distribution: Any, samples: Tensor) -> Tensor:
    """
    Return whether the samples are within the support or not.

    If first checks whether the `distribution` has a `support` attribute (as is the
    case for `torch.distribution`). If it does not, it evaluates the log-probabilty and
    returns whether it is finite or not (this handles e.g. `NeuralPosterior`). Only
    checking whether the log-probabilty is not `-inf` will not work because, as of
    torch v1.8.0, a `torch.distribution` will throw an error at `log_prob()` when the
    sample is out of the support (see #451). In `process_prior()`, we set
    `validate_args=False`. This would take care of this, but requires running
    `process_prior()` and otherwise throws a cryptic error.

    Args:
        distribution: Distribution under which to evaluate the `samples`, e.g., a
            PyTorch distribution or NeuralPosterior.
        samples: Samples at which to evaluate.

    Returns:
        Tensor of bools indicating whether each sample was within the support.
    """
    if distribution is None:
        return torch.ones(samples.shape[:-1], dtype=torch.bool, device=samples.device)

    # Their `support` describes the base prior, for the parameter transforms.
    if has_prior_restriction(distribution):
        from sbi.utils.restriction_estimator import RestrictedPrior
        from sbi.utils.user_input_checks_utils import PytorchReturnTypeWrapper

        if isinstance(distribution, RestrictedPrior):
            return distribution._within_restriction(samples)
        if isinstance(distribution, PytorchReturnTypeWrapper):
            return within_support(distribution.prior, samples)
        parts = samples.split(distribution.dims_per_dist, dim=-1)
        masks = [
            within_support(dist, part).reshape(samples.shape[:-1])
            for dist, part in zip(distribution.dists, parts, strict=True)
        ]
        return torch.stack(masks).all(dim=0)
    return _within_base_support(distribution, samples)


def _within_base_support(distribution: Any, samples: Tensor) -> Tensor:
    """Like `within_support()`, but ignores the restriction of a `RestrictedPrior`."""
    # Try to check using the support property, use log prob method otherwise.
    # Before torch v1.7.0, `support.check()` returned bools for every element.
    # From v1.8.0 on, it directly considers all dimensions of a sample. E.g.,
    # for a single sample in 3D, v1.7.0 would return [[True, True, True]] and
    # v1.8.0 would return [True]. However, Pyro distributions would still
    # return [[True, True, True]]. This is relevant for `ImproperEmpirical`
    # distributions in SBI, which are used in SNPE.
    try:
        sample_check = distribution.support.check(samples)
        if sample_check.shape == samples.shape:
            sample_check = torch.all(sample_check, dim=-1)
        return sample_check

    # Falling back to log prob method of either the NeuralPosterior's net, or of a
    # custom wrapper distribution's.
    except (NotImplementedError, AttributeError):
        return torch.isfinite(distribution.log_prob(samples))


def log_prob_within_support(distribution: Any, samples: Tensor) -> Tensor:
    r"""Return one log probability per sample, $-\infty$ outside of the support.

    sbi turns off the argument validation of priors. Without it, the `log_prob()` of
    some PyTorch distributions (e.g., `Exponential` or `Weibull`) is finite outside of
    the support, and that of others (e.g., `LogNormal`) is NaN.

    Args:
        distribution: Distribution under which to evaluate the `samples`.
        samples: Samples of shape `(batch_dim, event_dim)`.

    Returns:
        Log probabilities of shape `(batch_dim,)`.
    """
    log_probs = distribution.log_prob(samples)
    # Distributions with batch_shape [1] return one log prob per dimension.
    if log_probs.dim() > 1:
        log_probs = log_probs.sum(-1)
    in_support = within_support(distribution, samples).to(log_probs.device)
    return log_probs.masked_fill(~in_support.reshape(log_probs.shape), float("-inf"))


def warn_if_outside_prior_support(
    prior: Any,
    samples: Tensor,
    threshold: float = 0.05,
    stacklevel: int = 3,
) -> None:
    """Warn if a significant fraction of samples lie outside prior support.

    This is useful when rejection sampling is bypassed (e.g., with
    `reject_outside_prior=False`) to alert users that samples may not respect
    prior constraints.

    Args:
        prior: Prior distribution to check support against.
        samples: Samples to check, will be reshaped to (-1, event_dim).
        threshold: Fraction of out-of-support samples above which to trigger
            the warning. Default is 0.05 (5%).
        stacklevel: Stack level for the warning. Default is 3, which accounts
            for this function being called from a posterior's sample method.
    """
    flat_samples = samples.reshape(-1, samples.shape[-1])
    in_support = within_support(prior, flat_samples)
    frac_outside = 1.0 - in_support.float().mean().item()
    if frac_outside > threshold:
        warnings.warn(
            f"{frac_outside:.1%} of samples drawn with reject_outside_prior="
            f"False lie outside the prior support. This may lead to incorrect "
            f"inference.",
            stacklevel=stacklevel,
        )


def match_theta_and_x_batch_shapes(theta: Tensor, x: Tensor) -> Tuple[Tensor, Tensor]:
    r"""Return $\theta$ and `x` with batch shape matched to each other.
    When `x` is just a single observation it is repeated for all entries in the
    batch of $\theta$s. When there is a batch of multiple `x`, i.e., iid `x`, then
    individual `x` are repeated in the pattern AABBCC and individual $\theta$ are
    repeated in the pattern ABCABC to cover all combinations.
    This is needed in nflows in order to have matching shapes of theta and context
    `x` when evaluating the neural network.
    Args:
        x: (a batch of iid) data
        theta: a batch of parameters
    Returns:
        theta: with shape (theta_batch_size * x_batch_size, *theta_shape)
        x: with shape (theta_batch_size * x_batch_size, *x_shape)
    """

    # Theta and x are ensured to have a batch dim, get the shape.
    theta_batch_size, *theta_shape = theta.shape
    x_batch_size, *x_shape = x.shape

    # Repeat iid trials as AABBCC.
    x_repeated = x.repeat_interleave(theta_batch_size, dim=0)
    # Repeat theta as ABCABC.
    theta_repeated = theta.repeat(x_batch_size, 1)

    # Double check: batch size for log prob evaluation must match.
    assert x_repeated.shape == torch.Size([theta_batch_size * x_batch_size, *x_shape])
    assert theta_repeated.shape == torch.Size([
        theta_batch_size * x_batch_size,
        *theta_shape,
    ])

    return theta_repeated, x_repeated


def _apply_to_transform(
    transform: TorchTransform, fn: Callable[[Tensor], Tensor]
) -> None:
    """Apply fn to all tensors in a transform tree.

    Walks ComposeTransform.parts, IndependentTransform.base_transform, the
    distribution of a CumulativeDistributionTransform, etc., so .to() calls propagate
    into the transform. A transform that is also
    an `nn.Module` (e.g. a Pyro `TransformModule`) gets `fn` applied to its
    parameters and buffers as well.

    Args:
        transform: Root of the transform tree.
        fn: Callable applied to each tensor (e.g. ``lambda t: t.to(device)``).
    """
    seen = set()

    def _apply_to_tensor(val: Tensor) -> Tensor:
        moved = fn(val)
        if not (val.is_leaf and val.requires_grad) or moved.is_leaf:
            return moved
        # A moved parameter stays a leaf; a non-leaf breaks `copy.deepcopy`.
        if isinstance(val, nn.Parameter):
            return nn.Parameter(moved.detach())
        return moved.detach().requires_grad_(True)

    def _walk(t):
        if id(t) in seen:
            return
        seen.add(id(t))
        if isinstance(t, nn.Module):
            t._apply(fn)
        for key, val in list(t.__dict__.items()):
            if isinstance(val, Tensor):
                object.__setattr__(t, key, _apply_to_tensor(val))
            elif isinstance(val, (list, tuple)):
                for item in val:
                    if isinstance(item, (TorchTransform, Distribution)):
                        _walk(item)
            elif isinstance(val, (TorchTransform, Distribution)):
                _walk(val)

    _walk(transform)


def mcmc_transform(
    prior: Distribution,
    num_prior_samples_for_zscoring: int = 1000,
    enable_transform: bool = True,
    device: Union[str, torch.device] = "cpu",
    **kwargs,
) -> TorchTransform:
    """
    Builds a transform that is applied to parameters during MCMC.

    The resulting transform is defined such that the forward mapping maps from
    constrained to unconstrained space.

    It does two things:
    1) When the prior support is bounded, it transforms the parameters into unbounded
    space.
    2) It z-scores the parameters such that MCMC is performed in a z-scored space.
    Priors without a finite mean and a positive, finite standard deviation (e.g.
    Cauchy) are not z-scored.

    Args:
        prior: The prior distribution.
        num_prior_samples_for_zscoring: The number of samples drawn from the prior
            to infer the `mean` and `stddev` of the prior used for z-scoring. Unused if
            the prior has bounded support or when the prior has `mean` and `stddev`
            attributes.
        enable_transform: Whether to transform parameters to unconstrained space.
            When False, an identity transform will be returned for `theta_transform`.

    Returns: A transformation whose `forward()` maps from constrained (or
        non-z-scored) to unconstrained (or z-scored) space.
    """
    if enable_transform:

        def prior_mean_std_transform():
            try:
                # On the prior's device for `check_transform`; moved to `device` below.
                prior_mean = prior.mean
                prior_std = prior.stddev
            except (NotImplementedError, AttributeError):
                warnings.warn(
                    "The prior has no mean or stddev attribute, so they are "
                    "estimated from prior samples for z-scoring.",
                    stacklevel=2,
                )
                # A fixed seed gives the same transform on every build, so saved
                # weights still fit after a rebuild; the fork keeps the global RNG.
                # Uninitialized CUDA means a CPU prior, so only the CPU RNG is seeded.
                cuda_devices = (
                    list(range(torch.cuda.device_count()))
                    if torch.cuda.is_initialized()
                    else []
                )
                with torch.random.fork_rng(devices=cuda_devices):
                    torch.default_generator.manual_seed(0)
                    if cuda_devices:
                        torch.cuda.manual_seed_all(0)
                    theta = prior.sample(torch.Size((num_prior_samples_for_zscoring,)))
                prior_mean = theta.mean(dim=0)
                prior_std = theta.std(dim=0)
            prior_mean, prior_std = prior_mean.detach(), prior_std.detach()
            if isinstance(prior, ImproperEmpirical):
                # A parameter constant in all simulations keeps its scale, so the
                # transform inverts. A real prior without spread is a point mass.
                prior_std = torch.where(
                    prior_std == 0, torch.ones_like(prior_std), prior_std
                )
            if not (
                prior_mean.isfinite().all()
                and prior_std.isfinite().all()
                and (prior_std > 0).all()
            ):
                warnings.warn(
                    "The prior has no finite mean and positive, finite standard "
                    "deviation, so the parameters are not z-scored.",
                    stacklevel=2,
                )
                return torch_tf.identity_transform
            return torch_tf.AffineTransform(loc=prior_mean, scale=prior_std)

        support_is_bounded = prior_support_is_bounded(prior)
        if support_is_bounded is None:
            warnings.warn(
                "The passed prior has no support property, transform will be "
                "constructed from mean and std. If the passed prior is supposed to be "
                "bounded consider implementing the prior.support property.",
                stacklevel=2,
            )
        # Unbounded and discrete supports are z-scored, which `biject_to()` does not do.
        if support_is_bounded and not getattr(prior.support, "is_discrete", False):
            support = unwrap_mixture_support(prior.support, prior.event_shape, device)
            transform = biject_to(support)
        else:
            transform = prior_mean_std_transform()
    else:
        transform = torch_tf.identity_transform

    # Pytorch `transforms` do not sum the determinant over the parameters. However, if
    # the `transform` explicitly is an `IndependentTransform`, it does. Since our
    # `BoxUniform` is a `Independent` distribution, it will also automatically get a
    # `IndependentTransform` wrapper in `biject_to`. Our solution here is to wrap all
    # transforms as `IndependentTransform`.
    if not isinstance(transform, torch_tf.IndependentTransform):
        transform = torch_tf.IndependentTransform(
            transform, reinterpreted_batch_ndims=1
        )

    check_transform(prior, transform)  # type: ignore

    if enable_transform:
        _apply_to_transform(transform, lambda t: t.to(device))

    return transform.inv  # type: ignore


def check_transform(
    prior: Distribution, transform: TorchTransform, atol: float = 1e-3
) -> None:
    """Check validity of transformed and re-transformed samples."""

    # check transform with prior samples
    try:
        theta = prior.sample(torch.Size((2,)))
    except NotImplementedError:
        # Prior has no sampling method, use the prior mean instead
        theta = prior.mean.repeat(2, *[1] * prior.mean.dim())

    theta_unconstrained = transform.inv(theta)
    assert (
        theta_unconstrained.shape == theta.shape  # type: ignore
    ), """Mismatch between transformed and untransformed space. Note that you cannot
    use a transforms when using a MultipleIndependent prior with a Dirichlet prior."""

    assert torch.allclose(
        theta,
        transform(theta_unconstrained),  # type: ignore
        atol=atol,
    ), "Original and re-transformed parameters must be close to each other."


class ImproperEmpirical(Distribution):
    """Improper flat prior over all real vectors, built from simulated parameters.

    NPE, FMPE, NPSE and NPE_PFN use it when no prior is passed. Its support is all
    real numbers and its `log_prob()` is zero everywhere, so it rejects no samples
    and does not correct for leakage. Its event shape, mean and variance come from
    the parameters it is built from. It cannot be sampled.
    """

    @property
    def support(self) -> constraints.Constraint:
        return constraints.real_vector

    def __init__(self, values: Tensor, log_weights: Optional[Tensor] = None):
        super().__init__(event_shape=values.shape[1:])
        self._mean = self._compute_mean(values, log_weights)
        self._variance = self._compute_variance(values, log_weights)

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if "_mean" not in state:
            # sbi 0.25 and older pickled a Pyro `Empirical` of the samples.
            samples = self.__dict__.pop("_samples")
            log_weights = self.__dict__.pop("_log_weights")
            for key in ("_categorical", "_aggregation_dim"):
                self.__dict__.pop(key, None)
            self._mean = self._compute_mean(samples, log_weights)
            self._variance = self._compute_variance(samples, log_weights)
        elif not self._event_shape:
            # sbi 0.26 and 0.27 pickled an empty event shape.
            self._event_shape = self._mean.shape

    def sample(self, sample_shape=torch.Size()):
        raise NotImplementedError(
            "Sampling from ImproperEmpirical is not supported. If you are using "
            "likelihood or ratio estimation, or multi-round inference, you need to "
            "define a prior distribution."
        )

    def log_prob(self, value: Tensor) -> Tensor:
        """
        Return a log-probability of zero for each parameter set.

        Args:
            value: The parameters at which to evaluate the log-probability.

        Returns:
            Zeros, one per parameter set.
        """
        return torch.zeros(value.shape[:-1], device=value.device, dtype=value.dtype)

    def _compute_mean(self, values: Tensor, weights: Optional[Tensor] = None) -> Tensor:
        """
        Return the mean of the empirical distribution.

        Args:
            values: The empirical samples.
            weights: Optional weights for the samples.

        Returns:
            The mean of the empirical distribution.
        """
        if weights is None:
            mean = torch.mean(values, dim=0)
        else:
            normalized_weights = torch.nn.functional.softmax(weights, dim=0)
            mean = torch.sum(normalized_weights.unsqueeze(-1) * values, dim=0)
        # The float mean of equal values is off by rounding, so take the value itself.
        return torch.where(_is_constant(values), values[0], mean)

    def _compute_variance(
        self, values: Tensor, weights: Optional[Tensor] = None
    ) -> Tensor:
        """
        Return the variance of the empirical distribution.

        Args:
            values: The empirical samples.
            weights: Optional weights for the samples.

        Returns:
            The variance of the empirical distribution, zero for constant features.
        """
        if weights is None:
            # A single sample has no spread: skip the bias correction, which warns.
            variance = torch.var(values, dim=0, correction=min(1, len(values) - 1))
        else:
            normalized_weights = torch.nn.functional.softmax(weights, dim=0)
            variance = torch.sum(
                normalized_weights.unsqueeze(-1) * (values - self._mean) ** 2,
                dim=0,
            )
            # bias correction
            variance = variance / (1 - torch.sum(normalized_weights**2))
        return torch.where(_is_constant(values), torch.zeros_like(variance), variance)

    @property
    def mean(self) -> Tensor:
        return self._mean

    @property
    def variance(self) -> Tensor:
        return self._variance

    @property
    def stddev(self) -> Tensor:
        return torch.sqrt(self._variance)

    def to(self, device: Union[str, torch.device]) -> "ImproperEmpirical":
        """
        Move the distribution to a different device.

        Args:
            device: The device to move the distribution to.

        Returns:
            The distribution on the specified device.
        """
        self._mean = self._mean.to(device)
        self._variance = self._variance.to(device)
        return self


def mog_log_prob(
    theta: Tensor, logits_pp: Tensor, means_pp: Tensor, precisions_pp: Tensor
) -> Tensor:
    r"""
    Returns the log-probability of parameter sets $\theta$ under a mixture of Gaussians.

    Note that the mixture can have different logits, means, covariances for any theta in
    the batch. This is because these values were computed from a batch of $x$ (and the
    $x$ in the batch are not the same).

    This code is similar to the MDN implementation in sbi, but it does not use
    log(det(Cov)) = -2*sum(log(diag(L))), L being Cholesky of Precision. Instead, it
    just computes log(det(Cov)). Also, it uses the above-defined helper
    `_batched_vmv()`.

    Args:
        theta: Parameters at which to evaluate the mixture.
        logits_pp: (Unnormalized) mixture components.
        means_pp: Means of all mixture components. Shape
            (batch_dim, num_components, theta_dim).
        precisions_pp: Precisions of all mixtures. Shape
            (batch_dim, num_components, theta_dim, theta_dim).

    Returns: The log-probability.
    """

    _, _, output_dim = means_pp.size()
    theta = theta.view(-1, 1, output_dim)

    # Split up evaluation into parts.
    weights = logits_pp - torch.logsumexp(logits_pp, dim=-1, keepdim=True)
    constant = -(output_dim / 2.0) * torch.log(
        torch.tensor([2 * pi], device=theta.device)
    )
    log_det = 0.5 * torch.log(torch.det(precisions_pp))
    theta_minus_mean = theta.expand_as(means_pp) - means_pp
    exponent = -0.5 * batched_mixture_vmv(precisions_pp, theta_minus_mean)

    return torch.logsumexp(weights + constant + log_det + exponent, dim=-1)


def gradient_ascent(
    potential_fn: Callable,
    inits: Tensor,
    theta_transform: Optional[torch_tf.Transform] = None,
    num_iter: int = 1_000,
    num_to_optimize: int = 100,
    learning_rate: float = 0.01,
    save_best_every: int = 10,
    show_progress_bars: bool = False,
    interruption_note: str = "",
) -> Tuple[Tensor, Tensor]:
    """Returns the `argmax` and `max` of a `potential_fn` via gradient ascent.

    The method can be interrupted (Ctrl-C) when the user sees that the potential_fn
    converges. The currently best estimate will be returned.

    The maximum is obtained by running gradient ascent from given starting parameters.
    After the optimization is done, we select the parameter set that has the highest
    `potential_fn` value after the optimization.

    Warning: The default values used by this function are not well-tested. They might
    require hand-tuning for the problem at hand.

    TODO: find a way to tell pyright that transform(...) does not return None.

    Args:
        potential_fn: The function on which to optimize.
        inits: The initial parameters at which to start the gradient ascent steps.
        theta_transform: If passed, this transformation will be applied during the
            optimization.
        num_iter: Number of optimization steps that the algorithm takes
            to find the MAP.
        num_to_optimize: From the drawn `num_init_samples`, use the `num_to_optimize`
            with highest log-probability as the initial points for the optimization.
        learning_rate: Learning rate of the optimizer.
        save_best_every: The best log-probability is computed, saved in the
            `map`-attribute, and printed every `save_best_every`-th iteration.
            Computing the best log-probability creates a significant overhead (thus,
            the default is `10`.)
        show_progress_bars: Whether to show a progressbar for the optimization.
        interruption_note: The message printed when the user interrupts the
            optimization.

    Returns:
        The `argmax` and `max` of the `potential_fn`.
    """

    if theta_transform is None:
        theta_transform = torch_tf.IndependentTransform(
            torch_tf.identity_transform, reinterpreted_batch_ndims=1
        )
    else:
        theta_transform = theta_transform

    with torch.no_grad():
        init_probs = potential_fn(inits).detach()
    inits = inits.to(init_probs.device)

    # Pick the `num_to_optimize` best init locations.
    sort_indices = torch.argsort(init_probs, dim=0)
    sorted_inits = inits[sort_indices]
    optimize_inits = sorted_inits[-num_to_optimize:]

    # The `_overall` variables store data across the iterations, whereas the
    # `_iter` variables contain data exclusively extracted from the current
    # iteration. Slicing keeps the batch dim, so `argmax` is `(1, D)` and `max`
    # is `(1,)` on every return path, as in the loop below.
    best_log_prob_iter = init_probs[sort_indices[-1:]]
    best_theta_iter = sorted_inits[-1:]
    # Without gradients: a transform with parameters would attach its graph to the
    # returned MAP, which the posterior caches.
    with torch.no_grad():
        best_theta_overall = theta_transform(best_theta_iter.detach().clone())
        argmax_ = theta_transform.inv(best_theta_overall)
    best_log_prob_overall = best_log_prob_iter.detach().clone()
    max_val = best_log_prob_overall

    # Detached: a transform with parameters would make the inits non-leaf tensors.
    optimize_inits = theta_transform(optimize_inits).detach()  # type: ignore
    optimize_inits.requires_grad_(True)  # type: ignore
    optimizer = Adam([optimize_inits], lr=learning_rate)  # type: ignore

    iter_ = 0

    # Try-except block in case the user interrupts the program and wants to fall
    # back on the last saved `.map_`. We want to avoid a long error-message here.
    try:
        while iter_ < num_iter:
            optimizer.zero_grad()
            # Also when the caller runs inside `torch.no_grad()`.
            with torch.enable_grad():
                probs = potential_fn(theta_transform.inv(optimize_inits)).squeeze()
                loss = -probs.sum()
                # Only theta gets a gradient, not the parameters of the potential.
                (optimize_inits.grad,) = torch.autograd.grad(
                    loss, [optimize_inits], allow_unused=True
                )
            optimizer.step()

            with torch.no_grad():
                if iter_ % save_best_every == 0 or iter_ == num_iter - 1:
                    # Evaluate the optimized locations and pick the best one.
                    log_probs_of_optimized = potential_fn(
                        theta_transform.inv(optimize_inits)
                    )
                    best_theta_iter = optimize_inits[  # type: ignore
                        torch.argmax(log_probs_of_optimized)
                    ].unsqueeze(0)  # add batch dim
                    best_log_prob_iter = potential_fn(
                        theta_transform.inv(best_theta_iter)
                    )
                    if best_log_prob_iter > best_log_prob_overall:
                        best_theta_overall = best_theta_iter.detach().clone()
                        best_log_prob_overall = best_log_prob_iter.detach().clone()

                if show_progress_bars:
                    print_progress(
                        f"Optimizing MAP estimate. Iterations: {iter_ + 1} / "
                        f"{num_iter}. Performance in iteration "
                        f"{divmod(iter_ + 1, save_best_every)[0] * save_best_every}: "
                        f"{best_log_prob_iter.item():.2f} (= unnormalized log-prob). "
                        "Press Ctrl-C to interrupt.",
                    )
                argmax_ = theta_transform.inv(best_theta_overall)
                max_val = best_log_prob_overall

            iter_ += 1

    except KeyboardInterrupt:
        end_progress_line()
        interruption = f"Optimization was interrupted after {iter_} iterations. "
        print(interruption + interruption_note)
        return argmax_, max_val  # type: ignore

    end_progress_line()
    with torch.no_grad():
        argmax_ = theta_transform.inv(best_theta_overall)
    return argmax_, max_val  # type: ignore


def seed_random_states(seed: Optional[Union[int, Tensor]] = None) -> None:
    """Seeds the global random states of Python, numpy and PyTorch.

    The cuDNN flags are left untouched, see `seed_all_backends` for the variant that
    also requests deterministic algorithms.

    Args:
        seed: Seed in [0, 2**64). PyTorch's CPU generator reads only its lowest 32
            bits. If None, PyTorch is not reseeded and Python and numpy are seeded
            from a PyTorch draw, so an upstream `torch.manual_seed` keeps the call
            reproducible.
    """
    if seed is None:
        # Reseeding PyTorch from its own draw would make repeated calls cycle.
        _seed_python_and_numpy(int(torch.randint(2**62, size=(1,))))
        return

    # Cast Tensor to int (required by math.random since Python 3.11)
    seed = int(seed)
    _seed_python_and_numpy(seed)
    torch.manual_seed(seed)  # Seeds all devices.


def seed_all_backends(seed: Optional[Union[int, Tensor]] = None) -> None:
    """Seeds the global random states of Python, numpy and PyTorch.

    It also makes cuDNN use deterministic convolution algorithms for the rest of the
    session, which can slow down convolutions on a GPU.

    Args:
        seed: Seed for all random states. If None, see `seed_random_states`.
    """
    seed_random_states(seed)

    torch.backends.cudnn.deterministic = True  # type: ignore
    torch.backends.cudnn.benchmark = False  # type: ignore


def _seed_python_and_numpy(seed: int) -> None:
    """Seeds Python's `random` and numpy with all bits of a non-negative seed."""
    random.seed(seed)
    # Hashed, as numpy and `random` given the same words draw the same numbers.
    np.random.seed(np.random.SeedSequence(seed).generate_state(2))


def log_prob_or_potential(
    density: Any, theta: Tensor, track_gradients: bool = False
) -> Tensor:
    """Returns the log-density of `theta`, up to a constant for some posteriors.

    Samplers and analysis tools take any object with a `log_prob()`, such as a prior
    or an sbi posterior. MCMC and rejection posteriors only know their density up to
    a constant, so their `log_prob()` is deprecated; this uses their `potential()`,
    also for an ensemble of them.

    Args:
        density: Object with a `log_prob()`, or an MCMC or rejection posterior or an
            ensemble of them.
        theta: Parameters to evaluate.
        track_gradients: Whether the result of an sbi posterior supports gradients.
            Other densities, such as a prior, track gradients anyway.

    Returns:
        Log-density of `theta`, up to a constant for MCMC and rejection posteriors.
    """
    from sbi.inference.posteriors.base_posterior import NeuralPosterior
    from sbi.inference.posteriors.ensemble_posterior import EnsemblePosterior
    from sbi.inference.posteriors.mcmc_posterior import MCMCPosterior
    from sbi.inference.posteriors.rejection_posterior import RejectionPosterior

    unnormalized = (MCMCPosterior, RejectionPosterior)
    if isinstance(density, unnormalized) or (
        isinstance(density, EnsemblePosterior)
        and all(isinstance(p, unnormalized) for p in density.posteriors)
    ):
        return density.potential(theta, track_gradients=track_gradients)
    if isinstance(density, NeuralPosterior):
        return density.log_prob(theta, track_gradients=track_gradients)
    return density.log_prob(theta)
