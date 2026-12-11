# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import copy
import warnings
from abc import ABCMeta, abstractmethod
from enum import Enum
from typing import Literal, Optional, Protocol, Self, Union

import torch
from torch import Tensor, nn
from torch.distributions import Distribution

from sbi.utils.sbiutils import _stacklevel_to_caller
from sbi.utils.torchutils import process_device
from sbi.utils.user_input_checks import maybe_wrap_batched_1d_prior, process_x
from sbi.utils.user_input_checks_utils import move_distribution_to_device


def resolve_track_gradients(track_gradients: Optional[bool]) -> bool:
    """Return `track_gradients`, or the current grad mode if it is `None`."""
    return torch.is_grad_enabled() if track_gradients is None else track_gradients


class _Unset(Enum):
    """Default of the deprecated `x_o` argument, so that an explicit `None` warns."""

    UNSET = "UNSET"


_UNSET = _Unset.UNSET
_DeprecatedXo = Union[Tensor, None, Literal[_Unset.UNSET]]


class BasePotential(metaclass=ABCMeta):
    def __init__(
        self,
        prior: Optional[Distribution],
        x_o: _DeprecatedXo = _UNSET,
        device: Union[str, torch.device] = "cpu",
    ):
        """Initialize potential function.

        Args:
            prior: Prior distribution. A 1-D prior with batch shape (1,) is stored as
                `Independent(prior, 1)`, so that its log prob has one value per sample.
            x_o: Deprecated, will be removed in sbi 0.29. Use `bind(x_o)` instead.
            device: Device on which to evaluate the potential function.
        """
        self.device = process_device(device)
        self.prior = maybe_wrap_batched_1d_prior(prior)
        if x_o is _UNSET:
            x_o = None
        else:
            # Also for `None`: once `x_o` is removed, a positional `None` would shift
            # into the next argument.
            warnings.warn(
                "Passing `x_o` to a potential's constructor is deprecated and will be "
                "removed in sbi 0.29. Build the potential without `x_o`, passing the "
                "arguments after `prior` by keyword, and call `potential.bind(x_o)`, "
                "which returns the bound potential.",
                FutureWarning,
                stacklevel=_stacklevel_to_caller(),
            )
        self._x_o = self._prepare_x_o(x_o)
        self._x_is_iid = True

    @abstractmethod
    def __call__(self, theta: Tensor, track_gradients: Optional[bool] = None) -> Tensor:
        """Return the potential at `theta`.

        Args:
            theta: The parameters at which to evaluate the potential.
            track_gradients: Whether to track gradients. `None` keeps the caller's
                grad mode, so the potential tracks no gradients inside
                `torch.no_grad()`.
        """
        raise NotImplementedError

    def gradient(
        self, theta: Tensor, time: Optional[Tensor] = None, track_gradients: bool = True
    ) -> Tensor:
        raise NotImplementedError

    @property
    def x_embedding_net(self) -> Optional[nn.Module]:
        """Return the net that embeds `x`; `None` (default) means no net is
        known to consume `x`, so posteriors validate `x_o` strictly."""
        return None

    @property
    def warns_on_implicit_iid(self) -> bool:
        """Whether posteriors warn when they combine several observations as iid.

        Posteriors bind several observations as iid trials. For estimators that are
        mostly used with one observation (NPE), this can be unintended.
        """
        return False

    @property
    def iid_breaks_normalization(self) -> bool:
        """Whether the potential is normalized for one observation, but not for
        several observations bound as iid trials.

        A weighted mixture of such potentials would count each component's
        normalizing constant as part of its weight. Likelihood and ratio potentials
        are unnormalized for any number of observations and return False.
        """
        return False

    @torch.no_grad()
    def log_normalization_constant(self, num_samples: int) -> Optional[Tensor]:
        r"""Return the log constant that the potential misses, or None if unknown.

        An ensemble divides each component by this constant before it mixes the
        components, so that their weights are not skewed by it. A normalized
        potential misses nothing and returns zero. A potential that knows its own
        constant returns it, one value per observation if it pairs `theta` with
        several observations. Return None to have the ensemble estimate the
        constant by importance sampling from the prior. Without a prior, the
        ensemble can only count the component as normalized.

        The default is None, because a custom potential can be unnormalized. The
        likelihood and ratio potentials return None, because they miss the evidence.
        The posterior and vector field potentials return their truncated mass, and
        None for several observations, whose product the ensemble estimates instead.

        Args:
            num_samples: Number of draws the potential may use for the estimate.
        """
        return None

    @property
    def x_event_shape(self) -> Optional[torch.Size]:
        """Shape of one observation `x`, without batch dimension.

        `None` (default) means the shape is unknown and `x_o` is not checked.
        `__init__` reads it to bind `x_o`, so a subclass that derives it from its
        estimator sets the estimator before calling `super().__init__()`.
        """
        return None

    def _prepare_x_o(self, x_o: Optional[Tensor]) -> Optional[Tensor]:
        """Return `x_o` with shape `(num_observations, *x_event_shape)`.

        An `x_o` of shape `x_event_shape` is one observation, also if it has several
        dimensions (e.g. trials that a permutation-invariant embedding net combines).
        """
        if x_o is None:
            return None
        return process_x(x_o, x_event_shape=self.x_event_shape).to(self.device)

    @property
    def x_is_iid(self) -> bool:
        """If x has batch dimension greater than 1, whether to interpret the batch as
        iid samples or batch of data points."""
        if self._x_is_iid is not None:
            return self._x_is_iid
        else:
            raise ValueError(
                "No observed data is available. Use `potential_fn.bind(x_o)`."
            )

    def set_x(self, x_o: Optional[Tensor], x_is_iid: Optional[bool] = True):
        """Check the shape of the observed data and, if valid, set it.

        DEPRECATED: Use bind() instead. This method delegates to bind() internally.
        """
        warnings.warn(
            "`set_x()` is deprecated and will be removed in sbi 0.29. Use `bind()`.",
            FutureWarning,
            stacklevel=2,
        )
        bound = self.bind(x_o, x_is_iid=x_is_iid)
        self._x_o = bound._x_o
        self._x_is_iid = bound._x_is_iid

    @property
    def x_o(self) -> Tensor:
        """Return the observed data at which the potential is evaluated."""
        if self._x_o is not None:
            return self._x_o
        else:
            raise ValueError(
                "No observed data is available. Use `potential_fn.bind(x_o)`."
            )

    def bind(self, x_o: Optional[Tensor], x_is_iid: bool = True) -> "BasePotential":
        """Create new potential with x bound, without mutable state.

        Use it when you evaluate a potential yourself or pass it to your own
        sampler. A posterior binds its potential itself: give it `x` with
        `sample(x=...)` or `set_default_x()`.

        `bind()` does not modify the original potential. A reference to the
        original keeps the old state; always use the returned potential.

        The default returns a shallow copy, so the bound potential shares the
        estimator, prior, and every other attribute with the original.
        Subclasses override this only to rebuild state derived from `x_o`.

        Args:
            x_o: Observed data to bind.
            x_is_iid: Whether x represents iid observations.

        Returns:
            New potential instance with x bound.
        """
        bound = copy.copy(self)
        bound._x_o = self._prepare_x_o(x_o)
        bound._x_is_iid = x_is_iid
        return bound

    def return_x_o(self) -> Optional[Tensor]:
        """Return the observed data at which the potential is evaluated.

        Difference to the `x_o` property is that it will not raise an error if
        `self._x_o` is `None`.
        """
        return self._x_o

    def to(self, device: Union[str, torch.device]) -> Self:
        """Move prior and x_o to the given device.

        It also sets the device attribute to the given device.

        Args:
            device: Device to move the prior and x_o to.

        Returns:
            Self for method chaining.
        """

        device = process_device(device)
        # The prior moves first: if it cannot, the potential keeps its old device.
        if self.prior is not None:
            self.prior = move_distribution_to_device(self.prior, device)
        self.device = device
        if self._x_o is not None:
            self._x_o = self._x_o.to(device)
        return self


def unpaired_batch_error(num_theta: int, num_x: int) -> ValueError:
    """Return the error for a theta batch that does not pair with the x batch."""
    observations = "observation" if num_x == 1 else "observations"
    return ValueError(
        f"theta has {num_theta} rows and x has {num_x} {observations}. Without iid "
        "trials, each theta pairs with one observation, so x needs one observation "
        "or as many as theta has rows. "
        "To combine the observations as iid trials of one theta, bind x with "
        "`x_is_iid=True`."
    )


class CustomPotential(Protocol):
    """Protocol for custom potential functions."""

    def __call__(self, theta: Tensor, x_o: Tensor) -> Tensor:
        """Call the potential function on given theta and observed data."""
        ...


class CustomPotentialWrapper(BasePotential):
    """If `potential_fn` is a callable it gets wrapped as this."""

    def __init__(
        self,
        potential_fn: CustomPotential,  # type: ignore
        prior: Optional[Distribution],  # type: ignore
        x_o: _DeprecatedXo = _UNSET,
        device: Union[str, torch.device] = "cpu",
    ):
        """Wraps a callable potential function.

        Args:
            potential_fn: Custom potential function following the CustomPotential
                protocol, i.e., the function must have exactly two positional arguments
                where the first is theta and the second is the x_o.
            prior: Prior distribution, optional at init, but needed at inference time.
            x_o: Deprecated, will be removed in sbi 0.29. Use `bind(x_o)` instead.
            device: Device on which to evaluate the potential function.

        """
        super().__init__(prior, x_o, device)

        self.potential_fn = potential_fn

    def to(self, device: Union[str, torch.device]) -> "CustomPotentialWrapper":
        """Move prior and x_o to the given device.

        Args:
            device: Device to move the prior and x_o to.

        Returns:
            Self for method chaining.
        """
        super().to(device)
        return self

    def __call__(self, theta, track_gradients: Optional[bool] = None):
        """Calls the custom potential function on given theta.

        Note, x_o is the observation bound with `bind()`.
        """
        with torch.set_grad_enabled(resolve_track_gradients(track_gradients)):
            return self.potential_fn(theta, self.x_o)
