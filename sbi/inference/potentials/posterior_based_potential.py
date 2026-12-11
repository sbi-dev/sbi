# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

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
from sbi.neural_nets.estimators import ConditionalDensityEstimator
from sbi.neural_nets.estimators.shape_handling import (
    reshape_to_batch_event,
    reshape_to_sample_batch_event,
)
from sbi.samplers.rejection.rejection import count_accepted
from sbi.sbi_types import TorchTransform
from sbi.utils.sbiutils import (
    mcmc_transform,
    prior_support_is_bounded,
    within_support,
)
from sbi.utils.torchutils import ensure_theta_batched, infer_module_device


def posterior_estimator_based_potential(
    posterior_estimator: ConditionalDensityEstimator,
    prior: Distribution,
    x_o: _DeprecatedXo = _UNSET,
    enable_transform: bool = True,
) -> Tuple[PosteriorBasedPotential, TorchTransform]:
    r"""Returns the potential for posterior-based methods.

    It also returns a transformation that can be used to transform the potential into
    unconstrained space.

    The potential is the same as the log-probability of the `posterior_estimator`, but
    it is set to $-\inf$ outside of the prior bounds.

    Args:
        posterior_estimator: The neural network modelling the posterior.
        prior: The prior distribution.
        x_o: Deprecated, will be removed in sbi 0.29. Use `potential_fn.bind(x_o)`.
        enable_transform: Whether to transform parameters to unconstrained space.
            When False, an identity transform will be returned for `theta_transform`.

    Returns:
        The potential function and a transformation that maps
        to unconstrained space.
    """

    device = infer_module_device(posterior_estimator, fallback="cpu")

    potential_fn = PosteriorBasedPotential(
        posterior_estimator, prior, x_o, device=device
    )

    theta_transform = mcmc_transform(
        prior, device=device, enable_transform=enable_transform
    )

    return potential_fn, theta_transform


class PosteriorBasedPotential(BasePotential):
    def __init__(
        self,
        posterior_estimator: ConditionalDensityEstimator,
        prior: Distribution,  # type: ignore
        x_o: _DeprecatedXo = _UNSET,
        device: Union[str, torch.device] = "cpu",
    ):
        r"""Returns the potential for posterior-based methods.

        The potential is the same as the log-probability of the `posterior_estimator`,
        but it is set to $-\inf$ outside of the prior bounds.

        Args:
            posterior_estimator: The neural network modelling the posterior.
            prior: The prior distribution.
            x_o: Deprecated, will be removed in sbi 0.29. Use `bind(x_o)` instead.
            device: Device on which to evaluate the potential function.

        Returns:
            The potential function.
        """
        self.posterior_estimator = posterior_estimator
        self.posterior_estimator.eval()
        super().__init__(prior, x_o, device)
        self._x_is_iid = False

    @property
    def x_embedding_net(self) -> Optional[nn.Module]:
        """Return the net embedding `x`: the estimator's condition is `x`."""
        return self.posterior_estimator.embedding_net

    @property
    def warns_on_implicit_iid(self) -> bool:
        """NPE is mostly used with one observation, so iid trials can be unintended."""
        return True

    @property
    def iid_breaks_normalization(self) -> bool:
        """The product of NPE posteriors for several observations is unnormalized."""
        return True

    @torch.no_grad()
    def log_normalization_constant(self, num_samples: int) -> Optional[Tensor]:
        """Return the log mass of the potential inside the prior support.

        The estimator density is normalized, but `__call__` masks it to the prior
        support, which leaves the truncated mass. Drawing from the estimator gives
        that mass directly, and stays accurate when the posterior is much narrower
        than a bounded prior. Returns one mass per observation, because the
        potential then pairs `theta` with one observation per row. Returns None for
        several iid observations, whose product the ensemble estimates from the
        prior instead, and if no estimator draw reaches the support.
        """
        if self._x_o is None or (self.x_is_iid and self._x_o.shape[0] > 1):
            return None
        if prior_support_is_bounded(self.prior) is False:
            return torch.zeros((), device=self.device)

        condition = reshape_to_batch_event(
            self.x_o, event_shape=self.posterior_estimator.condition_shape
        )
        accepted, drawn = count_accepted(
            proposal=lambda num_draws, indices: self.posterior_estimator.sample(
                torch.Size((num_draws,)),
                condition=condition[indices.to(condition.device)],
            ),
            accept_reject_fn=lambda theta: within_support(self.prior, theta),
            num_xos=condition.shape[0],
            target_accepted=num_samples,
            max_num_draws=max(num_samples, 1_000_000),
        )
        mass = accepted.float() / drawn.float()
        if not (mass > 0).all():
            return None
        return mass.log().to(self.device)

    @property
    def x_event_shape(self) -> torch.Size:
        """Shape of one observation: the condition shape of the estimator."""
        return self.posterior_estimator.condition_shape

    def to(self, device: Union[str, torch.device]) -> "PosteriorBasedPotential":
        """Move posterior estimator, prior and x_o to the given device.

        Args:
            device: Device to move the posterior_estimator, prior and x_o to.

        Returns:
            Self for method chaining.
        """
        super().to(device)
        self.posterior_estimator.to(device)
        return self

    def bind(
        self, x_o: Optional[Tensor], x_is_iid: bool = False
    ) -> "PosteriorBasedPotential":
        """Create new potential with x bound, without mutable state."""
        bound = PosteriorBasedPotential(
            posterior_estimator=self.posterior_estimator,
            prior=self.prior,
            device=self.device,
        )
        bound._x_o = self._prepare_x_o(x_o)
        bound._x_is_iid = x_is_iid
        return bound

    def set_x(self, x_o: Optional[Tensor], x_is_iid: Optional[bool] = False):
        """Check the shape of the observed data and, if valid, set it.

        DEPRECATED: Use bind() instead. This method delegates to bind() internally.
        """
        import warnings

        warnings.warn(
            "`set_x()` is deprecated and will be removed in sbi 0.29. Use `bind()`.",
            FutureWarning,
            stacklevel=2,
        )
        bound = self.bind(x_o, x_is_iid=x_is_iid)
        self._x_o = bound._x_o
        self._x_is_iid = bound._x_is_iid

    def __call__(self, theta: Tensor, track_gradients: Optional[bool] = None) -> Tensor:
        r"""Returns the potential for posterior-based methods.

        Args:
            theta: The parameter set at which to evaluate the potential function.
            track_gradients: Whether to track the gradients. `None` keeps the
                caller's grad mode.

        Returns:
            The potential.
        """
        with torch.set_grad_enabled(resolve_track_gradients(track_gradients)):
            # Force probability to be zero outside prior support.
            in_prior_support = within_support(self.prior, theta)
            theta = ensure_theta_batched(torch.as_tensor(theta)).to(self.device)

            if self.x_is_iid and self.x_o.shape[0] > 1:
                if self.prior is None:
                    raise ValueError(
                        "A proper prior is required for evaluating the "
                        "posterior potential with iid observations."
                    )
                num_iid = self.x_o.shape[0]
                theta_sbe = reshape_to_sample_batch_event(
                    theta, event_shape=theta.shape[1:], leading_is_sample=True
                )
                x_iid = reshape_to_batch_event(
                    self.x_o,
                    event_shape=self.posterior_estimator.condition_shape,
                )
                theta_expanded = theta_sbe.expand(-1, num_iid, *theta_sbe.shape[2:])
                iid_log_probs = self.posterior_estimator.log_prob(
                    theta_expanded, condition=x_iid
                )
                posterior_log_prob = iid_log_probs.sum(dim=1)
                posterior_log_prob = posterior_log_prob - (
                    num_iid - 1
                ) * self.prior.log_prob(theta)
            else:
                x = reshape_to_batch_event(
                    self.x_o,
                    event_shape=self.posterior_estimator.condition_shape,
                )
                theta_batch_size = theta.shape[0]
                x_batch_size = x.shape[0]
                if theta_batch_size != x_batch_size and x_batch_size != 1:
                    raise unpaired_batch_error(theta_batch_size, x_batch_size)

                if x_batch_size == 1:
                    # If a single `x` is passed (i.e. batchsize==1), we squeeze
                    # the batch dimension of the log-prob with `.squeeze(dim=1)`.
                    theta = reshape_to_sample_batch_event(
                        theta, event_shape=theta.shape[1:], leading_is_sample=True
                    )

                    posterior_log_prob = self.posterior_estimator.log_prob(
                        theta, condition=x
                    )
                    posterior_log_prob = posterior_log_prob.squeeze(1)
                else:
                    # If multiple `x` are passed, we return the log-probs for each
                    # (x,theta) pair, and do not squeeze the batch dimension.
                    theta = theta.unsqueeze(0)
                    posterior_log_prob = self.posterior_estimator.log_prob(
                        theta, condition=x
                    )
            posterior_log_prob = torch.where(
                in_prior_support,
                posterior_log_prob,
                torch.tensor(float("-inf"), dtype=torch.float32, device=self.device),
            )

        return posterior_log_prob
