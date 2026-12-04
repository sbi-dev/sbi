# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn
from torch.distributions import Distribution

from sbi.inference.potentials.base_potential import (
    _UNSET,
    BasePotential,
    _DeprecatedXo,
    resolve_track_gradients,
    unpaired_batch_error,
)
from sbi.sbi_types import TorchTransform
from sbi.utils.sbiutils import match_theta_and_x_batch_shapes, mcmc_transform
from sbi.utils.torchutils import atleast_2d


def ratio_estimator_based_potential(
    ratio_estimator: nn.Module,
    prior: Distribution,
    x_o: _DeprecatedXo = _UNSET,
    enable_transform: bool = True,
) -> Tuple["RatioBasedPotential", TorchTransform]:
    r"""Returns the potential for ratio-based methods.

    It also returns a transformation that can be used to transform the potential into
    unconstrained space.

    Args:
        ratio_estimator: The neural network modelling likelihood-to-evidence ratio.
        prior: The prior distribution.
        x_o: Deprecated, will be removed in sbi 0.29. Use `potential_fn.bind(x_o)`.
        enable_transform: Whether to transform parameters to unconstrained space.
            When False, an identity transform will be returned for `theta_transform`.

    Returns:
        The potential function and a transformation that maps
        to unconstrained space.
    """

    device = str(next(ratio_estimator.parameters()).device)

    potential_fn = RatioBasedPotential(ratio_estimator, prior, x_o, device=device)
    theta_transform = mcmc_transform(
        prior, device=device, enable_transform=enable_transform
    )

    return potential_fn, theta_transform


class RatioBasedPotential(BasePotential):
    def __init__(
        self,
        ratio_estimator: nn.Module,
        prior: Distribution,  # type: ignore
        x_o: _DeprecatedXo = _UNSET,
        device: Union[str, torch.device] = "cpu",
    ):
        r"""Returns the potential for ratio-based methods.

        Args:
            ratio_estimator: The neural network modelling likelihood-to-evidence ratio.
            prior: The prior distribution.
            x_o: Deprecated, will be removed in sbi 0.29. Use `bind(x_o)` instead.
            device: Device on which to evaluate the potential function.

        Returns:
            The potential function.
        """
        self.ratio_estimator = ratio_estimator
        self.ratio_estimator.eval()
        super().__init__(prior, x_o, device)

    @property
    def x_embedding_net(self) -> Optional[nn.Module]:
        """Return the net embedding `x` in the ratio estimator."""
        return getattr(self.ratio_estimator, "embedding_net_x", None)

    @property
    def x_event_shape(self) -> Optional[torch.Size]:
        """Shape of one observation, if the ratio estimator saves it."""
        return getattr(self.ratio_estimator, "x_shape", None)

    def to(self, device: Union[str, torch.device]) -> "RatioBasedPotential":
        """Move ratio estimator, prior and x_o to the given device.

        Args:
            device: Device to move the ratio_estimator, prior and x_o to.

        Returns:
            Self for method chaining.
        """
        super().to(device)
        self.ratio_estimator.to(device)
        return self

    def bind(
        self, x_o: Optional[Tensor], x_is_iid: bool = True
    ) -> "RatioBasedPotential":
        """Create new potential with x bound, without mutable state."""
        bound = RatioBasedPotential(
            ratio_estimator=self.ratio_estimator,
            prior=self.prior,
            device=self.device,
        )
        bound._x_o = self._prepare_x_o(x_o)
        bound._x_is_iid = x_is_iid
        return bound

    def __call__(self, theta: Tensor, track_gradients: Optional[bool] = None) -> Tensor:
        r"""Returns the potential for likelihood-ratio-based methods.

        Args:
            theta: The parameter set at which to evaluate the potential function.
            track_gradients: Whether to track the gradients. `None` keeps the
                caller's grad mode.

        Returns:
            The potential.
        """
        track_gradients = resolve_track_gradients(track_gradients)
        with torch.set_grad_enabled(track_gradients):
            if self.x_is_iid:
                # For each theta, calculate likelihood ratio sum over all x in batch.
                log_ratio_trial_sum = _log_ratios_over_trials(
                    x=self.x_o,
                    theta=theta.to(self.device),
                    net=self.ratio_estimator,
                    track_gradients=track_gradients,
                )

                # Move to cpu for comparison with prior.
                return log_ratio_trial_sum + self.prior.log_prob(theta)  # type: ignore
            else:
                # Calculate likelihood ratio for each (theta,x) pair separately. A
                # single x pairs with every theta.
                theta_batch_size = theta.shape[0]
                x_batch_size = self.x_o.shape[0]
                if x_batch_size not in (1, theta_batch_size):
                    raise unpaired_batch_error(theta_batch_size, x_batch_size)
                x = self.x_o.expand(theta_batch_size, *self.x_o.shape[1:])
                log_ratio_batches = self.ratio_estimator(theta, x).reshape(-1)
                return log_ratio_batches + self.prior.log_prob(theta)  # type: ignore


def _log_ratios_over_trials(
    x: Tensor, theta: Tensor, net: nn.Module, track_gradients: bool = False
) -> Tensor:
    r"""Return log ratios summed over iid trials of `x`.

    Note: `x` can be a batch with batch size larger 1. Batches in x are assumed to
    be iid trials, i.e., data generated based on the same parameters / experimental
    conditions.

    Repeats `x` and $\theta$ to cover all their combinations of batch entries.

    Args:
        x: Batch of iid data of shape `(iid_dim, *event_shape)`.
        theta: Batch of parameters of shape `(batch_dim, *event_shape)`.
        net: neural net representing the classifier to approximate the ratio.
        track_gradients: Whether to track gradients.

    Returns:
        log_ratio_trial_sum: log ratio for each parameter, summed over all
            batch entries (iid trials) in `x`.
    """
    theta_repeated, x_repeated = match_theta_and_x_batch_shapes(
        theta=atleast_2d(theta), x=atleast_2d(x)
    )
    assert x_repeated.shape[0] == theta_repeated.shape[0], (
        "x and theta must match in batch shape."
    )
    assert (
        next(net.parameters()).device == x.device and x.device == theta.device
    ), f"""device mismatch: net, x, theta: {next(net.parameters()).device}, {x.device},
        {theta.device}."""

    # Calculate ratios in one batch.
    with torch.set_grad_enabled(track_gradients):
        log_ratio_trial_batch = net(theta_repeated, x_repeated)
        # Reshape to (x-trials x parameters), sum over trial-log likelihoods.
        log_ratio_trial_sum = log_ratio_trial_batch.reshape(x.shape[0], -1).sum(0)

    return log_ratio_trial_sum
