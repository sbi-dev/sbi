# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import math
from typing import Callable, Dict, Literal, Optional, Self, Tuple, Union

import torch
from torch import Tensor

from sbi.inference.posteriors.base_posterior import NeuralPosterior
from sbi.inference.potentials.base_potential import BasePotential
from sbi.samplers.importance.importance_sampling import importance_sample
from sbi.samplers.importance.sir import sampling_importance_resampling
from sbi.sbi_types import Proposal, Shape, TorchTransform
from sbi.utils.torchutils import move_tensors


class ImportanceSamplingPosterior(NeuralPosterior):
    r"""Provides importance sampling to sample from the posterior.

    SNLE or SNRE train neural networks to approximate the likelihood(-ratios).
    `ImportanceSamplingPosterior` estimates the posterior log-probability by
    estimating the normalization constant with importance sampling. `.sample()` draws
    approximate samples with sampling-importance-resampling (SIR) by default, or returns
    samples and their log importance weights with `method="importance"`.
    """

    def __init__(
        self,
        potential_fn: Union[Callable, BasePotential],
        proposal: Proposal,
        theta_transform: Optional[TorchTransform] = None,
        method: Literal["sir", "importance"] = "sir",
        oversampling_factor: int = 32,
        max_sampling_batch_size: int = 10_000,
        device: Optional[Union[str, torch.device]] = None,
    ):
        """
        Args:
            potential_fn: The potential function from which to draw samples. Must be a
                `BasePotential` or a `Callable` which takes `theta` and `x_o` as inputs.
            proposal: The proposal distribution.
            theta_transform: Transformation that is applied to parameters. Is not used
                during but only when calling `.map()`.
            method: Either of [`sir`|`importance`]. This sets the behavior of the
                `.sample()` method. With `sir`, approximate posterior samples are
                generated with sampling importance resampling (SIR). With
                `importance`, the `.sample()` method returns a tuple of samples and
                corresponding log importance weights.
            oversampling_factor: Number of proposed samples from which only one is
                selected based on its importance weight.
            max_sampling_batch_size: The batch size of samples being drawn from the
                proposal at every iteration.
            device: Device on which to sample, e.g., "cpu", "cuda" or "cuda:0". If
                None, `potential_fn.device` is used.
        """
        super().__init__(
            potential_fn,
            theta_transform=theta_transform,
            device=device,
        )

        self.proposal = proposal
        # The x and number of samples of the last estimate, and its log normalization
        # constant.
        self._log_normalization_cache: Optional[Tuple[Tensor, int, Tensor]] = None
        self.method = method

        self.oversampling_factor = oversampling_factor
        self.max_sampling_batch_size = max_sampling_batch_size

        self._purpose = (
            "It provides sampling-importance resampling (SIR) to .sample() from the "
            "posterior and can evaluate the posterior density with .log_prob(), "
            "normalized by an importance sampling estimate."
        )

    def to(self, device: Union[str, torch.device]) -> Self:
        super().to(device)
        self._log_normalization_cache = move_tensors(
            self._log_normalization_cache, self._device
        )
        return self

    def _log_prob_is_normalized(self, num_observations: int) -> bool:
        """`log_prob()` subtracts an importance sampling estimate of the constant."""
        return True

    def log_prob(
        self,
        theta: Tensor,
        x: Optional[Tensor] = None,
        track_gradients: bool = False,
        normalization_constant_params: Optional[dict] = None,
    ) -> Tensor:
        r"""Returns the log-probability of theta under the posterior.

        The normalization constant is estimated with importance sampling.

        Args:
            theta: Parameters $\theta$.
            x: Observation. If not provided, uses the default `x`. Several
                observations are combined as iid trials.
            track_gradients: Whether the returned tensor supports tracking gradients.
                This can be helpful for e.g. sensitivity analysis, but increases memory
                consumption.
            normalization_constant_params: Parameters passed on to
                `estimate_normalization_constant()`.

        Returns:
            `len($\theta$)`-shaped log-probability.

        Raises:
            RuntimeError: If the normalization constant cannot be estimated, see
                `estimate_normalization_constant()`.
        """
        x = self._x_else_default_x(x)
        self.potential_fn = self._bind_iid(x)

        theta = self._theta_batched(theta)

        with torch.set_grad_enabled(track_gradients):
            potential_values = self.potential_fn(
                theta.to(self._device), track_gradients=track_gradients
            ).reshape(theta.shape[:-1])

            if normalization_constant_params is None:
                normalization_constant_params = dict()  # use defaults
            log_normalization_constant = self._estimate_log_normalization_constant(
                x, **normalization_constant_params
            )

            return (potential_values - log_normalization_constant).to(self._device)

    @torch.no_grad()
    def estimate_normalization_constant(
        self, x: Tensor, num_samples: int = 10_000, force_update: bool = False
    ) -> Tensor:
        """Returns the normalization constant via importance sampling.

        Args:
            x: Observation at which to estimate the normalization constant.
            num_samples: Number of importance samples used for the estimate.
            force_update: Whether to re-calculate the normalization constant even if
                it is cached for this x and `num_samples`.

        Returns:
            The normalization constant as a scalar tensor.

        Raises:
            RuntimeError: If the potential is -inf for all importance samples or NaN
                for any.
        """
        x = self._x_else_default_x(x)
        self.potential_fn = self._bind_iid(x)
        return torch.exp(
            self._estimate_log_normalization_constant(x, num_samples, force_update)
        )

    @torch.no_grad()
    def _estimate_log_normalization_constant(
        self, x: Tensor, num_samples: int = 10_000, force_update: bool = False
    ) -> Tensor:
        """Returns the log normalization constant, cached per x and sample count.

        The estimate is computed in log space, because the importance weights of
        e.g. many iid observations underflow when exponentiated. The caller binds
        `self.potential_fn` to `x`.
        """
        log_normalization_constant = None
        if not force_update:
            log_normalization_constant = self._cached_value(
                self._log_normalization_cache, x, num_samples
            )
        # sbi 0.28 also saved estimates that are not finite, e.g. in a pickle.
        if (
            log_normalization_constant is None
            or not log_normalization_constant.isfinite()
        ):
            _, log_importance_weights = importance_sample(
                self.potential_fn,
                proposal=self.proposal,
                num_samples=num_samples,
            )
            log_normalization_constant = torch.logsumexp(
                log_importance_weights, dim=0
            ) - math.log(log_importance_weights.shape[0])
            if not log_normalization_constant.isfinite():
                raise RuntimeError(
                    f"The log normalization constant, estimated with {num_samples} "
                    f"samples of the proposal, is {log_normalization_constant.item()}. "
                    "It is -inf if the potential is -inf for all samples, and NaN if "
                    "it is NaN for any. Check that the proposal overlaps with the "
                    "support of the target."
                )
            self._log_normalization_cache = (
                x.clone(),
                num_samples,
                log_normalization_constant,
            )

        return log_normalization_constant.to(self._device)

    def __setstate__(self, state_dict: Dict):
        """Sets the state when being loaded from pickle.

        Args:
            state_dict: State to be restored.
        """
        # Posteriors pickled by sbi 0.27 saved Z at the default x under another name.
        state_dict.pop("_normalization_constant", None)
        state_dict.setdefault("_log_normalization_cache", None)
        super().__setstate__(state_dict)

    def sample(
        self,
        sample_shape: Shape = torch.Size(),
        x: Optional[Tensor] = None,
        method: Optional[str] = None,
        oversampling_factor: Optional[int] = None,
        max_sampling_batch_size: Optional[int] = None,
        show_progress_bars: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """Draw samples from the approximate posterior distribution $p(\theta|x)$.

        Args:
            sample_shape: Shape of samples that are drawn from posterior.
            x: Conditioning observation $x_o$. If not provided, uses the default `x`
                set via `.set_default_x()`. Several observations are combined as iid
                trials.
            method: Either of [`sir`|`importance`]. This sets the behavior of the
                `.sample()` method. With `sir`, approximate posterior samples are
                generated with sampling importance resampling (SIR). With
                `importance`, the `.sample()` method returns a tuple of samples and
                corresponding log importance weights.
            oversampling_factor: Number of proposed samples from which only one is
                selected based on its importance weight. If not provided, uses the
                value specified at initialization.
            max_sampling_batch_size: The batch size of samples being drawn from the
                proposal at every iteration. If not provided, uses the value
                specified at initialization.
            show_progress_bars: Whether to show a progressbar during sampling.
        """

        method = self.method if method is None else method

        self.potential_fn = self._bind_iid(self._x_else_default_x(x))

        if method == "sir":
            return self._sir_sample(
                sample_shape,
                oversampling_factor=oversampling_factor,
                max_sampling_batch_size=max_sampling_batch_size,
                show_progress_bars=show_progress_bars,
            )
        elif method == "importance":
            return self._importance_sample(sample_shape)
        else:
            raise NameError

    def sample_batched(
        self,
        sample_shape: Shape,
        x: Tensor,
        max_sampling_batch_size: int = 10000,
        show_progress_bars: bool = True,
    ) -> Tensor:
        raise NotImplementedError(
            "Batched sampling is not implemented for ImportanceSamplingPosterior. \
           Alternatively you can use `sample` in a loop \
           [posterior.sample(sample_shape, x=x_o) for x_o in x]."
        )

    def _importance_sample(
        self,
        sample_shape: Shape = torch.Size(),
        show_progress_bars: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """Returns samples from the proposal and log of their importance weights.

        Args:
            sample_shape: Desired shape of samples that are drawn from posterior.
            show_progress_bars: Whether to show sampling progress monitor.

        Returns:
            Samples and logarithm of corresponding importance weights.
        """
        num_samples = torch.Size(sample_shape).numel()
        samples, log_importance_weights = importance_sample(
            self.potential_fn,
            proposal=self.proposal,
            num_samples=num_samples,
            show_progress_bars=show_progress_bars,
        )

        samples = samples.reshape((*sample_shape, -1)).to(self._device)
        return samples, log_importance_weights.to(self._device)

    def _sir_sample(
        self,
        sample_shape: Shape = torch.Size(),
        oversampling_factor: Optional[int] = None,
        max_sampling_batch_size: Optional[int] = None,
        show_progress_bars: bool = False,
    ):
        r"""Returns approximate samples from posterior $p(\theta|x)$ via SIR.

        Args:
            sample_shape: Desired shape of samples that are drawn from posterior. If
                sample_shape is multidimensional we simply draw `sample_shape.numel()`
                samples and then reshape into the desired shape.
            oversampling_factor: Number of proposed samples from which only one is
                selected based on its importance weight. If not provided, uses the
                value specified at initialization.
            max_sampling_batch_size: The batch size of samples being drawn from
                the proposal at every iteration. If not provided, uses the value
                specified at initialization.
            show_progress_bars: Whether to show sampling progress monitor.

        Returns:
            Samples from posterior.
        """
        # Replace arguments that were not passed with their default.
        oversampling_factor = (
            self.oversampling_factor
            if oversampling_factor is None
            else oversampling_factor
        )
        max_sampling_batch_size = (
            self.max_sampling_batch_size
            if max_sampling_batch_size is None
            else max_sampling_batch_size
        )

        num_samples = torch.Size(sample_shape).numel()
        if num_samples == 0:
            # Not every proposal can draw zero samples: one draw gives the width.
            one = self.proposal.sample((1,))
            return one.new_empty((*sample_shape, one.numel())).to(self._device)
        samples = sampling_importance_resampling(
            self.potential_fn,
            proposal=self.proposal,
            num_samples=num_samples,
            num_candidate_samples=oversampling_factor,
            show_progress_bars=show_progress_bars,
            max_sampling_batch_size=max_sampling_batch_size,
        )

        return samples.reshape((*sample_shape, -1)).to(self._device)

    def _map_inits(
        self,
        init_method: Union[str, Tensor],
        num_init_samples: int,
        x: Optional[Tensor] = None,
        show_progress_bars: bool = False,
    ) -> Tensor:
        # With method="importance", `.sample()` returns weighted proposal samples.
        if init_method == "posterior":
            return self._sir_sample(
                (num_init_samples,), show_progress_bars=show_progress_bars
            )
        return super()._map_inits(init_method, num_init_samples, x, show_progress_bars)

    def map(
        self,
        x: Optional[Tensor] = None,
        num_iter: int = 1_000,
        num_to_optimize: int = 100,
        learning_rate: float = 0.01,
        init_method: Union[str, Tensor] = "proposal",
        num_init_samples: int = 1_000,
        save_best_every: int = 10,
        show_progress_bars: bool = False,
        force_update: bool = False,
    ) -> Tensor:
        r"""Returns the maximum-a-posteriori estimate (MAP).

        The method can be interrupted (Ctrl-C) when the user sees that the
        log-probability converges. The best estimate will be saved in `self._map` and
        can be accessed with `self.map()`. The MAP is obtained by running gradient
        ascent from a given number of starting positions (samples from the posterior
        with the highest log-probability). After the optimization is done, we select the
        parameter set that has the highest log-probability after the optimization.

        Warning: The default values used by this function are not well-tested. They
        might require hand-tuning for the problem at hand.

        For developers: if the prior is a `BoxUniform`, we carry out the optimization
        in unbounded space and transform the result back into bounded space.

        Args:
            x: No longer supported; use `.set_default_x()` before `.map()`.
            num_iter: Number of optimization steps that the algorithm takes
                to find the MAP.
            learning_rate: Learning rate of the optimizer.
            init_method: How to select the starting parameters for the optimization. If
                it is a string, it can be either `posterior` or `proposal`, which
                samples the respective distribution `num_init_samples` times (the
                proposal is the prior for posteriors from `build_posterior()`).
                `posterior` draws the samples with SIR, whatever `method` is set. If it
                is a tensor, the tensor is used as the initial locations, so
                prior-based initialization can be done by passing prior samples.
            num_init_samples: Draw this number of samples from the posterior and
                evaluate the log-probability of all of them.
            num_to_optimize: From the drawn `num_init_samples`, use the
                `num_to_optimize` with highest log-probability as the initial points
                for the optimization.
            save_best_every: The best log-probability is computed, saved in the
                `map`-attribute, and printed every `save_best_every`-th iteration.
                Computing the best log-probability creates a significant overhead
                (thus, the default is `10`.)
            show_progress_bars: Whether to show a progressbar during sampling from the
                posterior.
            force_update: Whether to re-calculate the MAP when x is unchanged and
                have a cached value.

        Returns:
            The MAP estimate.
        """
        return super().map(
            x=x,
            num_iter=num_iter,
            num_to_optimize=num_to_optimize,
            learning_rate=learning_rate,
            init_method=init_method,
            num_init_samples=num_init_samples,
            save_best_every=save_best_every,
            show_progress_bars=show_progress_bars,
            force_update=force_update,
        )
