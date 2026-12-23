# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from typing import Callable, List, Optional, Tuple, Union

import torch
from torch import Tensor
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
    reshape_to_sample_batch_event,
)
from sbi.sbi_types import TorchTransform
from sbi.utils.sbiutils import log_prob_within_support, mcmc_transform
from sbi.utils.torchutils import BoxUniform
from sbi.utils.user_input_checks import reject_scalar_prior
from sbi.utils.user_input_checks_utils import (
    MultipleIndependent,
    move_distribution_to_device,
)


def likelihood_estimator_based_potential(
    likelihood_estimator: ConditionalDensityEstimator,
    prior: Distribution,  # type: ignore
    x_o: _DeprecatedXo = _UNSET,
    enable_transform: bool = True,
) -> Tuple["LikelihoodBasedPotential", TorchTransform]:
    r"""Returns potential :math:`\log(p(x_o|\theta)p(\theta))` for likelihood estimator.

    It also returns a transformation that can be used to transform the potential into
    unconstrained space.

    Args:
        likelihood_estimator: The density estimator modelling the likelihood.
        prior: The prior distribution.
        x_o: Deprecated, will be removed in sbi 0.29. Use `potential_fn.bind(x_o)`.
        enable_transform: Whether to transform parameters to unconstrained space.
             When False, an identity transform will be returned for `theta_transform`.

    Returns:
        The potential function $p(x_o|\theta)p(\theta)$ and a transformation that maps
        to unconstrained space.
    """

    device = str(next(likelihood_estimator.parameters()).device)

    potential_fn = LikelihoodBasedPotential(
        likelihood_estimator, prior, x_o, device=device
    )
    theta_transform = mcmc_transform(
        prior, device=device, enable_transform=enable_transform
    )

    return potential_fn, theta_transform


class LikelihoodBasedPotential(BasePotential):
    def __init__(
        self,
        likelihood_estimator: ConditionalDensityEstimator,
        prior: Distribution,
        x_o: _DeprecatedXo = _UNSET,
        device: str = "cpu",
    ):
        r"""Returns the potential function for likelihood-based methods.

        Args:
            likelihood_estimator: The density estimator modelling the likelihood.
            prior: The prior distribution.
            x_o: Deprecated, will be removed in sbi 0.29. Use `bind(x_o)` instead.
            device: The device to which parameters and data are moved before evaluating
                the `likelihood_nn`.

        Returns:
            The potential function $p(x_o|\theta)p(\theta)$.
        """

        self.likelihood_estimator = likelihood_estimator
        self.likelihood_estimator.eval()
        reject_scalar_prior(prior)
        super().__init__(prior, x_o, device)

    @property
    def x_event_shape(self) -> torch.Size:
        """Shape of one observation: the input shape of the likelihood estimator."""
        return self.likelihood_estimator.input_shape

    def to(self, device: Union[str, torch.device]) -> "LikelihoodBasedPotential":
        """Move likelihood estimator, prior and x_o to the given device.

        Args:
            device: Device to move the likelihood_estimator, prior and x_o to.

        Returns:
            Self for method chaining.
        """
        super().to(device)
        self.likelihood_estimator.to(device)
        return self

    def bind(
        self, x_o: Optional[Tensor], x_is_iid: bool = True
    ) -> "LikelihoodBasedPotential":
        """Create new potential with x bound, without mutable state.

        Args:
            x_o: Observed data to bind.
            x_is_iid: Whether x_o is a batch of iid observations.

        Returns:
            A new LikelihoodBasedPotential with x_o bound.
        """
        bound = LikelihoodBasedPotential(
            likelihood_estimator=self.likelihood_estimator,
            prior=self.prior,
            device=self.device,
        )
        bound._x_o = self._prepare_x_o(x_o)
        bound._x_is_iid = x_is_iid
        return bound

    def __call__(self, theta: Tensor, track_gradients: Optional[bool] = None) -> Tensor:
        r"""Returns the potential $\log(p(x_o|\theta)p(\theta))$.

        Args:
            theta: The parameter set at which to evaluate the potential function.
            track_gradients: Whether to track the gradients. `None` keeps the
                caller's grad mode.

        Returns:
            The potential $\log(p(x_o|\theta)p(\theta))$.
        """
        if theta.dim() != len(self.likelihood_estimator.condition_shape) + 1:
            raise ValueError(
                "`theta` must have one batch dimension, `(batch_dim, *theta_shape)`, "
                f"got shape {tuple(theta.shape)}."
            )
        with torch.set_grad_enabled(resolve_track_gradients(track_gradients)):
            log_prior = log_prob_within_support(self.prior, theta)
            if self.x_is_iid:
                # For each theta, calculate the likelihood sum over all x in batch.
                log_likelihood_trial_sum = _log_likelihoods_over_trials(
                    x=self.x_o,
                    theta=theta.to(self.device),
                    estimator=self.likelihood_estimator,
                )
                return log_likelihood_trial_sum + log_prior
            else:
                # Calculate likelihood for each (theta,x) pair separately. A single x
                # pairs with every theta.
                theta_batch_size = theta.shape[0]
                x_batch_size = self.x_o.shape[0]
                if x_batch_size not in (1, theta_batch_size):
                    raise unpaired_batch_error(theta_batch_size, x_batch_size)
                x = self.x_o.expand(theta_batch_size, *self.x_o.shape[1:]).unsqueeze(0)
                log_likelihood_batches = self.likelihood_estimator.log_prob(
                    x, condition=theta
                )
                return log_likelihood_batches.squeeze(0) + log_prior

    def condition_on_theta(
        self,
        local_theta: Tensor,
        dims_global_theta: List[int],
        prior: Optional[Distribution] = None,
    ) -> Callable:
        r"""Returns a potential function conditioned on a subset of theta dimensions.

        The goal of this function is to divide the original `theta` into a
        `global_theta` $\theta_g$ we do inference over, and a `local_theta`
        $\theta_{l,i}$ per trial that we condition on (in addition to conditioning on
        `x_o`). Thus, the returned potential function will calculate
        $\log p(\theta_g) + \sum_{i=1}^{N} \log p(x_i \mid \theta_g, \theta_{l,i})$,
        where `x_i` and $\theta_{l,i}$ are fixed and $\theta_g$ varies at inference
        time.

        Args:
            local_theta: The values of the conditioned parameters, one row per iid
                trial in `x_o`. Its columns are the parameters not in
                `dims_global_theta`, in increasing order.
            dims_global_theta: The indices in the original `theta` of the parameters
                that will be sampled, i.e., that are *not* conditioned. Column `j` of
                the input of the returned potential is parameter
                `dims_global_theta[j]`. For example, if original theta has shape
                `(batch_dim, 3)` and `dims_global_theta=[2, 0]`, then the potential
                evaluates the estimator at `theta[:, [2, 0]] = global_theta` and
                `theta[:, 1] = local_theta`.
            prior: Prior over the `global_theta`, with its columns in the order of
                `dims_global_theta`. If None, the marginal of the prior of this
                potential over `dims_global_theta` is used. This requires a
                `BoxUniform` prior, or a `MultipleIndependent` prior whose components
                cover exactly these dimensions, given in increasing order. The prior
                is moved to the device of this potential.

        Returns:
            A potential function conditioned on the `local_theta`. It returns the log
            likelihood summed over the trials plus the log prior of `global_theta`.

        Raises:
            ValueError: If `dims_global_theta` has duplicate or out-of-range indices, or
                `local_theta` does not have one column for each other parameter.
            ValueError: If `prior` is None and the prior of this potential has no
                marginal over `dims_global_theta`.
        """

        assert self.x_is_iid, "Conditioning is only supported for iid data."
        # Plain ints, also for a tensor or tuple of indices.
        dims_global_theta = [int(dim) for dim in dims_global_theta]
        num_parameters = self.likelihood_estimator.condition_shape[0]
        dims_local_theta = set(range(num_parameters)) - set(dims_global_theta)
        num_local = local_theta.shape[-1]
        if (
            len(dims_local_theta) != num_local
            or len(dims_global_theta) + num_local != num_parameters
        ):
            raise ValueError(
                f"dims_global_theta={dims_global_theta} must hold distinct indices in "
                f"[0, {num_parameters}), and `local_theta` one column for each of the "
                f"other parameters, but it has {num_local}."
            )
        global_prior = (
            _marginal_prior(self.prior, dims_global_theta) if prior is None else prior
        )
        global_prior_device = None

        def conditioned_potential(
            theta: Tensor,
            x_o: Optional[Tensor] = None,
            track_gradients: Optional[bool] = None,
        ) -> Tensor:
            nonlocal global_prior, global_prior_device
            with torch.set_grad_enabled(resolve_track_gradients(track_gradients)):
                assert len(dims_global_theta) == theta.shape[-1], (
                    "dims_global_theta must match the number of parameters to sample."
                )
                if theta.dim() > 2:
                    assert theta.shape[0] == 1, (
                        "condition_on_theta does not support sample shape for theta."
                    )
                    theta = theta.squeeze(0)
                global_theta = theta.to(self.device)
                x_o = x_o if x_o is not None else self.x_o
                # x needs shape (sample_dim (iid), batch_dim (xs), *event_shape)
                if x_o.dim() < 3:
                    x_o = reshape_to_sample_batch_event(
                        x_o, event_shape=x_o.shape[1:], leading_is_sample=self.x_is_iid
                    )

                log_likelihood = _log_likelihood_over_iid_trials_and_local_theta(
                    x=x_o.to(self.device),
                    global_theta=global_theta,
                    local_theta=local_theta.to(self.device),
                    dims_global_theta=dims_global_theta,
                    estimator=self.likelihood_estimator,
                )
                # Follow the device of this potential, also after `.to()`.
                if global_prior_device != self.device:
                    global_prior = move_distribution_to_device(
                        global_prior, self.device
                    )
                    global_prior_device = self.device
                return log_likelihood + log_prob_within_support(
                    global_prior, global_theta
                )

        return conditioned_potential


def _marginal_prior(prior: Distribution, dims: List[int]) -> Distribution:
    """Return the marginal of a `BoxUniform` or `MultipleIndependent` prior over `dims`.

    Args:
        prior: Prior over all dimensions of `theta`.
        dims: Dimensions of the marginal, in the order of its columns. A
            `MultipleIndependent` prior needs them in increasing order.

    Raises:
        ValueError: If `prior` is neither a `BoxUniform` nor a `MultipleIndependent`
            whose components cover exactly `dims`.
    """
    if isinstance(prior, BoxUniform) and prior.base_dist.low.dim() == 1:
        # `prior.low` and `prior.high` keep their input shapes; the base
        # distribution holds the broadcast bounds.
        low, high = prior.base_dist.low, prior.base_dist.high
        return BoxUniform(low[dims], high[dims], device=prior.device)
    if isinstance(prior, MultipleIndependent):
        components, covered_dims, start = [], [], 0
        for dist, num_dims in zip(prior.dists, prior.dims_per_dist, strict=True):
            component_dims = list(range(start, start + num_dims))
            start += num_dims
            if set(component_dims) <= set(dims):
                components.append(dist)
                covered_dims += component_dims
        if covered_dims == list(dims):
            if len(components) > 1:
                return MultipleIndependent(components, device=prior.device)
            return components[0]
    raise ValueError(
        f"condition_on_theta needs the prior of the parameters {list(dims)}. It "
        "derives it only from a BoxUniform prior, or a MultipleIndependent prior "
        "whose components cover exactly these dimensions in increasing order. This "
        f"potential has a {type(prior).__name__} prior. Pass `prior` with the prior "
        "of these parameters."
    )


def _log_likelihoods_over_trials(
    x: Tensor,
    theta: Tensor,
    estimator: ConditionalDensityEstimator,
) -> Tensor:
    r"""Return log likelihoods summed over iid trials of `x`.

    Note: `x` can be a batch with batch size larger 1. Batches in `x` are assumed
    to be iid trials, i.e., data generated based on the same parameters /
    experimental conditions.

    Repeats `x` and $\theta$ to cover all their combinations of batch entries.

    Args:
        x: Batch of iid data of shape `(iid_dim, *event_shape)`.
        theta: Batch of parameters of shape `(batch_dim, *event_shape)`.
        estimator: DensityEstimator.

    Returns:
        log_likelihood_trial_sum: log likelihood for each parameter, summed over all
            batch entries (iid trials) in `x`.
    """
    # Shape of `x` is (iid_dim, *event_shape).
    x = reshape_to_sample_batch_event(
        x, event_shape=x.shape[1:], leading_is_sample=True
    )

    # Match the number of `x` to the number of conditions (`theta`). This is important
    # if the potential is simultaneously evaluated at multiple `theta` (e.g.
    # multi-chain MCMC).
    theta_batch_size = theta.shape[0]
    trailing_minus_ones = [-1 for _ in range(x.dim() - 2)]
    x = x.expand(-1, theta_batch_size, *trailing_minus_ones)

    assert (
        next(estimator.parameters()).device == x.device and x.device == theta.device
    ), f"""device mismatch: estimator, x, theta: \
        {next(estimator.parameters()).device}, {x.device},
        {theta.device}."""

    # Calculate likelihood in one batch, then sum over trial-log likelihoods.
    return estimator.log_prob(x, condition=theta).sum(0)


def _log_likelihood_over_iid_trials_and_local_theta(
    x: Tensor,
    global_theta: Tensor,
    local_theta: Tensor,
    dims_global_theta: List[int],
    estimator: ConditionalDensityEstimator,
) -> Tensor:
    """Returns $\\prod_{i=1}^N \\log(p(x_i|\theta, local_theta_i)$.

    `x` is a batch of iid data, and `local_theta` is a matching batch of condition
    values that were part of `theta` but are treated as local iid variables at inference
    time.

    This function is different from `_log_likelihoods_over_trials` in that it moves the
    iid batch dimension of `x` onto the batch dimension of `theta`. This is needed when
    the likelihood estimator is conditioned on a batch of conditions that are iid with
    the batch of `x`. It avoids the evaluation of the likelihood for every combination
    of `x` and `local_theta`.

    Args:
        x: data with shape `(sample_dim, x_batch_dim, *x_event_shape)`, where sample_dim
            holds the i.i.d. trials and batch_dim holds a batch of xs, e.g., non-iid
            observations.
        global_theta: Batch of parameters `(theta_batch_dim,
            num_parameters)`.
        local_theta: Batch of conditions of shape `(sample_dim, num_local_thetas)`, must
            match x's `sample_dim`.
        dims_global_theta: Positions of the columns of `global_theta` in the theta the
            estimator is conditioned on. `local_theta` fills the other positions in
            increasing order.
        estimator: DensityEstimator.

    Returns:
        log_likelihood: log likelihood for each x in x_batch_dim, for each theta in
            theta_batch_dim, summed over all iid trials. Shape `(x_batch_dim,
            theta_batch_dim)`.
    """
    assert x.dim() > 2, "x must have shape (sample_dim, batch_dim, *event_shape)."
    assert local_theta.dim() == 2, (
        "condition must have shape (sample_dim, num_conditions)."
    )
    assert global_theta.dim() == 2, "theta must have shape (batch_dim, num_parameters)."
    num_trials, num_xs = x.shape[:2]
    num_thetas = global_theta.shape[0]
    assert local_theta.shape[0] == num_trials, (
        "Condition batch size must match the number of iid trials in x."
    )
    if num_xs > 1:
        raise NotImplementedError(
            "Batched sampling for multiple `x` is not supported for iid conditions."
        )

    # move the iid batch dimension onto the batch dimension of theta and repeat it there
    x_repeated = torch.transpose(x, 0, 1).repeat_interleave(num_thetas, dim=1)

    # construct theta and condition to cover all trial-theta combinations
    theta_with_condition = torch.cat(
        [
            global_theta.repeat(num_trials, 1),  # repeat ABAB
            local_theta.repeat_interleave(num_thetas, dim=0),  # repeat AABB
        ],
        dim=-1,
    )
    num_parameters = theta_with_condition.shape[-1]
    dims_local_theta = [d for d in range(num_parameters) if d not in dims_global_theta]
    # Column k of the concatenation is parameter (dims_global + dims_local)[k].
    positions = torch.tensor([*dims_global_theta, *dims_local_theta]).argsort()
    theta_with_condition = theta_with_condition[:, positions]

    # Calculate likelihood in one batch. Returns (1, num_trials * num_theta)
    log_likelihood_trial_batch = estimator.log_prob(
        x_repeated, condition=theta_with_condition
    )
    # Reshape to (x-trials x parameters), sum over trial-log likelihoods.
    log_likelihood_trial_sum = log_likelihood_trial_batch.reshape(
        num_xs, num_trials, num_thetas
    ).sum(1)

    # remove xs batch dimension
    return log_likelihood_trial_sum.squeeze(0)
