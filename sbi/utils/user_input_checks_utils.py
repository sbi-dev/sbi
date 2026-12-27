# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import inspect
import warnings
from contextlib import suppress
from copy import deepcopy
from typing import Any, Dict, Optional, Self, Sequence, Union

import torch
from torch import Tensor, float32
from torch.distributions import (
    Bernoulli,
    Binomial,
    Categorical,
    Distribution,
    Independent,
    MultivariateNormal,
    constraints,
)

from sbi.utils.torchutils import (
    all_tensors_on_device,
    canonical_device,
    infer_tensor_device,
    move_all_tensor_to_device,
    process_device,
    set_validate_args,
    unwrap_mixture_support,
)


def _constructor_matches_arg_constraints(dist: Distribution) -> bool:
    """Return whether `dist` can be rebuilt from its `arg_constraints` parameters.

    A rebuild passes only these parameters, so any other constructor argument would
    silently fall back to its default.

    Args:
        dist: The distribution to check.

    Returns:
        True if the constructor takes exactly the `arg_constraints` parameters, apart
        from `validate_args`. False if there are none, if the constructor takes
        `*args` or `**kwargs`, or if either cannot be inspected.
    """
    try:
        signature = inspect.signature(type(dist).__init__)
        arg_constraint_names = set(dist.arg_constraints)
    except (TypeError, ValueError, NotImplementedError):
        return False

    # `*args` and `**kwargs` count by their names, so they never match.
    constructor_names = set(signature.parameters) - {"self", "validate_args"}
    return bool(arg_constraint_names) and constructor_names == arg_constraint_names


def get_distribution_parameters(
    dist: Distribution,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
) -> Dict[str, Optional[Tensor]]:
    """Return the parameters that rebuild a torch distribution.

    Args:
        dist: The distribution.
        device: Device to move the parameters to. None keeps their device.
        dtype: Dtype to cast floating point parameters to. None keeps their dtype.

    Returns:
        The `arg_constraints` parameters, to pass to the distribution's constructor.
        Alternative parametrizations of the same quantity are None.
    """
    params = {}
    for name in dist.arg_constraints:
        value = getattr(dist, name)
        params[name] = value.to(
            device=device, dtype=dtype if value.is_floating_point() else None
        )
    # MultivariateNormal stores all parametrizations of the covariance in
    # `arg_constraints`, but its constructor accepts only one of them. Pass the
    # Cholesky factor it computes with: a rebuild from the covariance loses precision.
    if isinstance(dist, MultivariateNormal):
        params["covariance_matrix"] = None
        params["precision_matrix"] = None
    # Same for probs and logits. Keep the one the distribution was built with:
    # converting probs to logits clamps them.
    elif isinstance(dist, (Binomial, Bernoulli, Categorical)):
        params["probs" if dist._param is dist.logits else "logits"] = None
    return params


def move_distribution_to_device(dist: Any, device: Union[str, torch.device]) -> Any:
    """Move a distribution, or any object with a `to()` method, to `device`.

    If the object has a `.to()` method (e.g. a posterior or sbi prior wrappers like
    ``PytorchReturnTypeWrapper`` or ``BoxUniform``), it is called directly. Any other
    object that is not a torch `Distribution`, e.g. a plain function, is returned
    unchanged. Otherwise, if its constructor takes only its ``arg_constraints``
    parameters, the distribution is rebuilt on the target device. Else its tensors are
    moved in place, so that its other constructor arguments are kept.

    Args:
        dist: The distribution or object to move.
        device: The target device.

    Returns:
        The object on the target device. If it moved in place, is already on `device`
        or cannot move, this is the same object; otherwise it is a new instance.
    """
    if hasattr(dist, "to"):
        # sbi priors move in place; a user prior may return a moved copy instead.
        moved = dist.to(device)
        if moved is None or moved is dist:
            return dist
        # Only torch distributions carry a validation flag.
        if isinstance(dist, Distribution) and isinstance(moved, Distribution):
            set_validate_args(moved, dist._validate_args)
        return moved
    if not isinstance(dist, Distribution):
        return dist
    if isinstance(dist, Independent):
        dist.base_dist = move_distribution_to_device(dist.base_dist, device)
        return dist
    if all_tensors_on_device(dist, device):
        return dist
    if not _constructor_matches_arg_constraints(dist):
        move_all_tensor_to_device(dist, device)
        return dist
    try:
        params = get_distribution_parameters(dist, device)
        rebuilt = type(dist)(**params)
    except Exception:
        move_all_tensor_to_device(dist, device)
        return dist
    # Not a constructor argument: a user subclass need not accept `validate_args`.
    set_validate_args(rebuilt, dist._validate_args)
    return rebuilt


def copy_distribution_to_device(dist: Any, device: Union[str, torch.device]) -> Any:
    """Return a distribution on `device`; the original stays where it is.

    If all its tensors are on `device`, this is the same object, else a copy. A
    distribution that cannot be copied, e.g. because it holds a Python module, is
    moved with `move_distribution_to_device()`, which can move it in place.

    Args:
        dist: The distribution to copy.
        device: The target device.

    Returns:
        The distribution on the target device.
    """
    has_tensors = infer_tensor_device(dist) is not None
    if not (has_tensors and all_tensors_on_device(dist, device)):
        with suppress(Exception):
            dist = deepcopy(dist)
    # Also without a copy: after `torch.load(map_location=...)`, the tensors are on
    # `device`, but a `BoxUniform` still names the old one.
    return move_distribution_to_device(dist, device)


def match_prior_to_device(prior: Any, device: Union[str, torch.device]) -> Any:
    """Return `prior` if its tensors are on `device`, else a copy that is.

    A prior that works only on the CPU, e.g. a wrapped scipy prior, is returned as it
    is: the posterior can still move to the CPU.

    Args:
        prior: The prior, or None.
        device: Device of the posterior that evaluates the prior.

    Returns:
        The prior on `device`. The passed prior stays where it is, see
        `copy_distribution_to_device()` for the exception.
    """
    if all_tensors_on_device(prior, device):
        return prior
    try:
        return copy_distribution_to_device(prior, device)
    except NotImplementedError:
        return prior


def convert_distribution_to_float32(dist: Distribution) -> Distribution:
    """Return the distribution with float32 samples.

    Rebuilds the distribution from its parameters cast to float32, so that its
    support, mean and variance are float32 as well. A distribution that cannot be
    rebuilt this way is wrapped in a `PytorchReturnTypeWrapper`, which casts its
    samples, log probs, mean and variance, but not its support.

    Args:
        dist: The distribution to convert.

    Returns:
        The rebuilt distribution, or the distribution in a `PytorchReturnTypeWrapper`.
    """
    # Exact type: a subclass might take other constructor arguments.
    if type(dist) is Independent:
        return Independent(
            convert_distribution_to_float32(dist.base_dist),
            dist.reinterpreted_batch_ndims,
            validate_args=dist._validate_args,
        )
    if _constructor_matches_arg_constraints(dist):
        try:
            rebuilt = type(dist)(**get_distribution_parameters(dist, dtype=float32))
            # Not a constructor argument: a user subclass need not accept it.
            set_validate_args(rebuilt, dist._validate_args)
            if rebuilt.sample().dtype == float32:
                return rebuilt
        except Exception:
            pass
    return PytorchReturnTypeWrapper(dist, return_type=float32, validate_args=False)


class CustomPriorWrapper(Distribution):
    def __init__(
        self,
        custom_prior,
        return_type: Optional[torch.dtype] = float32,
        batch_shape=torch.Size(),
        event_shape=torch.Size(),
        validate_args=None,
        arg_constraints: Optional[Dict[str, constraints.Constraint]] = None,
        lower_bound: Optional[Tensor] = None,
        upper_bound: Optional[Tensor] = None,
    ):
        self.custom_arg_constraints = arg_constraints or {}
        self.custom_prior = custom_prior
        self.return_type = return_type

        self.custom_support = build_support(lower_bound, upper_bound)

        self._set_mean_and_variance()

        super().__init__(
            batch_shape=batch_shape,
            event_shape=event_shape,
            validate_args=validate_args,
        )

    def log_prob(self, value) -> Tensor:
        return torch.as_tensor(
            self.custom_prior.log_prob(value),
            dtype=self.return_type,  # type: ignore
        )

    def sample(self, sample_shape=torch.Size()) -> Tensor:
        return torch.as_tensor(
            self.custom_prior.sample(sample_shape),
            dtype=self.return_type,  # type: ignore
        )

    @property
    def arg_constraints(self) -> Dict[str, constraints.Constraint]:
        return self.custom_arg_constraints

    @property
    def support(self) -> constraints.Constraint:
        return self.custom_support

    def _set_mean_and_variance(self):
        """Set mean and variance if available, else estimate from samples."""

        if hasattr(self.custom_prior, "mean"):
            pass
        else:
            self.custom_prior.mean = torch.mean(
                torch.as_tensor(self.custom_prior.sample((1000,))), dim=0
            )
            warnings.warn(
                "Prior is lacking mean attribute, estimating prior mean from samples.",
                UserWarning,
                stacklevel=2,
            )
        if hasattr(self.custom_prior, "variance"):
            pass
        else:
            self.custom_prior.variance = (
                torch.std(torch.as_tensor(self.custom_prior.sample((1000,))), dim=0)
                ** 2
            )
            warnings.warn(
                "Prior is lacking variance attribute, estimating prior variance from "
                "samples.",
                UserWarning,
                stacklevel=2,
            )

    def to(self, device: Union[str, torch.device]) -> Self:
        """Keep the distribution on the CPU, the only device it supports.

        Args:
            device: Target device.

        Returns:
            The distribution itself, for the CPU.

        Raises:
            NotImplementedError: For any other device.
        """
        if canonical_device(device) == "cpu":
            return self
        raise NotImplementedError(
            "This class is not supported on the GPU. Use on cpu or use "
            "any of `PytorchReturnTypeWrapper`, `BoxUniform`, or `MultipleIndependent`."
        )

    @property
    def mean(self):
        return torch.as_tensor(
            self.custom_prior.mean,
            dtype=self.return_type,  # type: ignore
        )

    @property
    def variance(self):
        return torch.as_tensor(
            self.custom_prior.variance,
            dtype=self.return_type,  # type: ignore
        )


class PytorchReturnTypeWrapper(Distribution):
    """Wrap PyTorch Distribution to return a given return type.

    Args:
        prior: Distribution to wrap.
        return_type: dtype of the samples, log probs, mean and variance.
        batch_shape: Batch shape of the wrapper. Defaults to the one of `prior`.
        event_shape: Event shape of the wrapper. Defaults to the one of `prior`.
        validate_args: Whether to validate arguments. Defaults to the setting of
            `prior`.
    """

    def __init__(
        self,
        prior: Distribution,  # type: ignore
        return_type: Optional[torch.dtype] = float32,
        batch_shape: Optional[torch.Size] = None,
        event_shape: Optional[torch.Size] = None,
        validate_args=None,
    ):
        self.prior = prior
        if validate_args is not None:
            set_validate_args(prior, validate_args)

        batch_shape = prior.batch_shape if batch_shape is None else batch_shape
        event_shape = prior.event_shape if event_shape is None else event_shape

        self.device = None
        self.return_type = return_type
        super().__init__(
            batch_shape=batch_shape,
            event_shape=event_shape,
            validate_args=(
                prior._validate_args if validate_args is None else validate_args
            ),
        )

    def log_prob(self, value) -> Tensor:
        return torch.as_tensor(
            self.prior.log_prob(value),
            dtype=self.return_type,  # type: ignore
        )

    def sample(self, sample_shape=torch.Size()) -> Tensor:
        return torch.as_tensor(
            self.prior.sample(sample_shape),
            dtype=self.return_type,  # type: ignore
        )

    @property
    def mean(self):
        return torch.as_tensor(
            self.prior.mean,
            dtype=self.return_type,  # type: ignore
        )

    @property
    def variance(self):
        return torch.as_tensor(
            self.prior.variance,
            dtype=self.return_type,  # type: ignore
        )

    @property
    def arg_constraints(self) -> Dict[str, constraints.Constraint]:
        # Torch looks up a same-named attribute per constraint; this wrapper has none.
        return {}

    @property
    def support(self):
        return self.prior.support

    def to(self, device: Union[str, torch.device]) -> None:
        """
        Move the distribution to the specified device.

        Moves the distribution parameters to the specific device
        and updates the device attribute.

        Args:
            device: device to move the distribution to.
        """
        device = process_device(device)
        self.prior = move_distribution_to_device(self.prior, device)
        self.device = device


class MultipleIndependent(Distribution):
    """Wrap a sequence of PyTorch distributions into a joint PyTorch distribution."""

    def __init__(
        self,
        dists: list[Distribution],
        validate_args: Optional[bool] = None,
        arg_constraints: Optional[Dict[str, constraints.Constraint]] = None,
        device: Optional[str] = None,
    ):
        """Joint distribution of multiple independent :class:`torch.distributions`.

        Every element of the sequence is treated as independent from the \
        other elements. Single elements can be multivariate with dependent dimensions.

        Args:
            dists: Sequence of PyTorch distributions.
            validate_args (Optional): If True, the distribution checks its parameters.
            arg_constraints (Optional): Dictionary of constraints for the parameters \
                of the distribution.
            device (Optional): Device to move the distribution to. If None, \
                the distribution is moved to the CPU.

        Example
        --------

        ::

            import torch
            from torch.distributions import Gamma, Beta, MultivariateNormal
            from sbi.utils.user_input_checks_utils import MultipleIndependent

            prior = MultipleIndependent([
                Gamma(torch.ones(1), torch.ones(1)),
                Beta(2 * torch.ones(1), 2 * torch.ones(1)),
                MultivariateNormal(torch.ones(2), torch.tensor([[1, .1], [.1, 1.]]))
            ])
        """
        self._check_distributions(dists)
        if validate_args is not None:
            for d in dists:
                set_validate_args(d, validate_args)

        self.dists = dists
        self.device = process_device(device or "cpu")
        self.to(self.device)
        # A component can carry its dimensions in batch_shape [1] or in event_shape.
        self.dims_per_dist = [
            (d.batch_shape + d.event_shape).numel() for d in self.dists
        ]

        self.ndims = int(torch.sum(torch.as_tensor(self.dims_per_dist)).item())
        self.custom_arg_constraints = arg_constraints or {}
        self.validate_args = validate_args

        super().__init__(
            batch_shape=torch.Size([]),  # batch size was ensured to be <= 1 above.
            event_shape=torch.Size([
                self.ndims
            ]),  # Event shape is the sum of all ndims.
            validate_args=validate_args,
        )

    @property
    def arg_constraints(self) -> Dict[str, constraints.Constraint]:
        """Return argument constraints."""
        return self.custom_arg_constraints

    def _check_distributions(self, dists):
        """Check if dists is Sequence and longer 1 and check every member."""
        assert isinstance(
            dists, Sequence
        ), f"""The combination of independent priors must be of type Sequence, is
               {type(dists)}."""
        assert len(dists) > 1, "Provide at least 2 distributions to combine."
        # Check every element of the sequence.
        [self._check_distribution(d) for d in dists]

    def _check_distribution(self, dist: Distribution):
        """Check type and shape of a single input distribution."""

        assert not isinstance(dist, (MultipleIndependent, Sequence)), (
            "Nesting of combined distributions is not possible."
        )
        assert isinstance(
            dist, Distribution
        ), """priors passed to MultipleIndependent must be PyTorch distributions. Make \
            sure to process custom priors individually using :func:`process_prior` \
            before passing them in a list to :func:`process_prior`."""
        assert dist.batch_shape in (
            torch.Size([1]),
            torch.Size([]),
        ), "The batch shape of every distribution must be [] or [1]."

        assert len(dist.event_shape) <= 1, (
            f"The event shape of every distribution must have at most one dimension, "
            f"but one is {tuple(dist.event_shape)}. Define the distribution over a "
            f"flat parameter vector instead."
        )

        assert (
            len(dist.batch_shape) > 0 or len(dist.event_shape) > 0
        ), """One of the distributions you passed is defined over a scalar only. Make
        sure pass distributions with one of event_shape or batch_shape > 0: For example
            - instead of Uniform(0.0, 1.0) pass Uniform(torch.zeros(1), torch.ones(1))
            - instead of Beta(1.0, 2.0) pass Beta(tensor([1.0]), tensor([2.0])).
        """

    def sample(self, sample_shape=torch.Size()) -> Tensor:
        sample_shape = torch.Size(sample_shape)
        samples = [
            d.sample(sample_shape).reshape(*sample_shape, ndims)
            for d, ndims in zip(self.dists, self.dims_per_dist, strict=True)
        ]
        return torch.cat(samples, dim=-1)

    def log_prob(self, value) -> Tensor:
        value = self._prepare_value(value)
        batch_shape = value.shape[:-1]

        log_probs = []
        dims_covered = 0
        for d, ndims in zip(self.dists, self.dims_per_dist, strict=True):
            v = value[..., dims_covered : dims_covered + ndims]
            log_probs.append(d.log_prob(v).reshape(batch_shape))
            dims_covered += ndims

        return torch.stack(log_probs, dim=-1).sum(-1)

    def _prepare_value(self, value) -> Tensor:
        """Return input value with at least one batch dimension.

        Raises:
            AssertionError: if the last dimension does not match the dimensions of
                this joint.
        """

        if value.ndim < 2:
            value = value.unsqueeze(0)

        assert value.shape[-1] == self.ndims, (
            f"Number of dimensions must match dimensions of this joint: {self.ndims}."
        )

        return value

    @property
    def mean(self) -> Tensor:
        return torch.cat([d.mean.reshape(-1) for d in self.dists])

    @property
    def variance(self) -> Tensor:
        return torch.cat([d.variance.reshape(-1) for d in self.dists])

    @property
    def support(self):
        # First, we remove all `independent` constraints. This applies to e.g.
        # `MultivariateNormal`. An `independent` constraint returns a 1D `[True]`
        # when `.support.check(sample)` is called, whereas distributions that are
        # not `independent` (e.g. `Gamma`), return a 2D `[[True]]`. When such
        # constraints would be combined with the `constraint.cat(..., dim=1)`, it
        # fails because the `independent` constraint returned only a 1D `[True]`.
        supports = []
        for d in self.dists:
            support = unwrap_mixture_support(d.support, d.event_shape, self.device)
            if isinstance(support, constraints.independent):
                supports.append(support.base_constraint)
            else:
                supports.append(support)
        # Wrap as `independent` in order to have the correct shape of the
        # `log_abs_det`, i.e. summed over the parameter dimensions.
        return constraints.independent(
            constraints.cat(supports, dim=-1, lengths=self.dims_per_dist),
            reinterpreted_batch_ndims=1,
        )

    def to(self, device: Union[str, torch.device]) -> Self:
        """Move the distribution to the specified device.

        If the distribution has the `to` method, it is used. Otherwise, the
        parameters of the distribution are moved to the specified device.

        Args:
            device: device to move the distribution to.

        Returns:
            The distribution itself.
        """
        device = process_device(device)
        originals = list(self.dists)
        try:
            for i in range(len(self.dists)):
                self.dists[i] = move_distribution_to_device(self.dists[i], device)
        except Exception:
            # A component that cannot move (e.g. a custom prior) must not leave the
            # others on `device`: move them back, so that the prior stays usable.
            for i, dist in enumerate(originals):
                self.dists[i] = move_distribution_to_device(dist, self.device)
            raise
        self.device = device
        return self


def build_support(
    lower_bound: Optional[Tensor] = None, upper_bound: Optional[Tensor] = None
) -> constraints.Constraint:
    """Return support for prior distribution, depending on available bounds.

    Args:
        lower_bound: lower bound of the prior support, can be None
        upper_bound: upper bound of the prior support, can be None

    Returns:
        support: Pytorch constraint object.
    """

    # Support is real if no bounds are passed.
    if lower_bound is None and upper_bound is None:
        support = constraints.real
        warnings.warn(
            "No prior bounds were passed, consider passing lower_bound "
            "and / or upper_bound if your prior has bounded support.",
            stacklevel=2,
        )
    # Only lower bound is specified.
    elif upper_bound is None:
        num_dimensions = lower_bound.numel()  # type: ignore
        if num_dimensions > 1:
            support = constraints._IndependentConstraint(
                constraints.greater_than(lower_bound),
                1,
            )
        else:
            support = constraints.greater_than(lower_bound)
    # Only upper bound is specified.
    elif lower_bound is None:
        num_dimensions = upper_bound.numel()
        if num_dimensions > 1:
            support = constraints._IndependentConstraint(
                constraints.less_than(upper_bound),
                1,
            )
        else:
            support = constraints.less_than(upper_bound)

    # Both are specified.
    else:
        num_dimensions = lower_bound.numel()
        assert num_dimensions == upper_bound.numel(), (
            "There must be an equal number of independent bounds."
        )
        if num_dimensions > 1:
            support = constraints._IndependentConstraint(
                constraints.interval(lower_bound, upper_bound),
                1,
            )
        else:
            support = constraints.interval(lower_bound, upper_bound)

    return support


class OneDimPriorWrapper(Distribution):
    """Wrap batched 1D distributions to get rid of the batch dim of `.log_prob()`.

    1D pytorch distributions such as `torch.distributions.Exponential`, `.Uniform`, or
    `.Normal` do not, by default return __any__ sample or batch dimension. E.g.:
    ```python
    dist = torch.distributions.Exponential(torch.tensor(3.0))
    dist.sample((10,)).shape  # (10,)
    ```

    `sbi` will raise an error that the sample dimension is missing. A simple solution is
    to add a batch dimension to `dist` as follows:
    ```python
    dist = torch.distributions.Exponential(torch.tensor([3.0]))
    dist.sample((10,)).shape  # (10, 1)
    ```

    Unfortunately, this `dist` will return the batch dimension also for `.log_prob():
    ```python
    dist = torch.distributions.Exponential(torch.tensor([3.0]))
    samples = dist.sample((10,))
    dist.log_prob(samples).shape  # (10, 1)
    ```

    This will lead to unexpected errors in `sbi`. `process_prior` folds such a batch
    dimension with torch's `Independent`, which the vector field methods recognise. It
    uses this wrapper only for priors without that batch dimension whose `.log_prob()`
    still returns shape `(N, 1)`, e.g. custom priors.
    """

    def __init__(self, prior: Distribution, validate_args=None) -> None:
        self.prior = prior
        if validate_args is not None:
            set_validate_args(prior, validate_args)
        super().__init__(
            batch_shape=prior.batch_shape,
            event_shape=prior.event_shape,
            validate_args=(
                prior._validate_args if validate_args is None else validate_args
            ),
        )
        self.device = None

    def to(self, device: Union[str, torch.device]) -> None:
        """
        Move the distribution to the specified device.

        Moves the distribution parameters to the specific device
        and updates the device attribute.

        Args:
            device: device to move the distribution to.
        """
        device = process_device(device)
        self.prior = move_distribution_to_device(self.prior, device)
        self.device = device

    def sample(self, *args, **kwargs) -> Tensor:
        return self.prior.sample(*args, **kwargs)

    def log_prob(self, *args, **kwargs) -> Tensor:
        """Override the log_prob method to get rid of the additional batch dimension."""
        return self.prior.log_prob(*args, **kwargs)[..., 0]

    @property
    def arg_constraints(self) -> Dict[str, constraints.Constraint]:
        # Torch looks up a same-named attribute per constraint; this wrapper has none.
        return {}

    @property
    def support(self):
        return self.prior.support

    @property
    def mean(self) -> Tensor:
        return self.prior.mean

    @property
    def variance(self) -> Tensor:
        return self.prior.variance
