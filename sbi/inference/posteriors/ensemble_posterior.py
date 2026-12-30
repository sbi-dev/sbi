# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from typing import Any, Dict, List, Optional, Self, Tuple, Union

import torch
from torch import Tensor
from torch.distributions import Distribution

from sbi.inference.posteriors.base_posterior import NeuralPosterior
from sbi.inference.posteriors.importance_posterior import ImportanceSamplingPosterior
from sbi.inference.posteriors.vi_posterior import _same_support
from sbi.sbi_types import Shape, TorchTransform
from sbi.utils.sbiutils import _apply_to_transform, gradient_ascent, mcmc_transform
from sbi.utils.torchutils import process_device
from sbi.utils.user_input_checks import process_x


class EnsemblePosterior(NeuralPosterior):
    r"""Weighted mixture of trained posteriors.

    The ensemble combines :math:`N` trained posteriors :math:`p_{i}(\theta \mid x_o)`
    with weights :math:`w_i` into :math:`\sum_i w_i p_i(\theta \mid x_o)`. The
    posteriors can be of any type in ``sbi``, also of different types, e.g. obtained
    with NPE and NLE, and can be ensembles themselves. They must have the same prior,
    the same shape of one observation and the same device.

    The ensemble holds only its posteriors and their weights. It reads the prior, the
    device and the default ``x`` from the posteriors.

    ``sample()`` works for all posteriors. ``log_prob()``, ``potential()`` and the
    joint ``map()`` evaluate the mixture density, which needs posteriors with a
    normalized ``log_prob()``. They raise for MCMC and rejection posteriors, and for
    vector field posteriors with several observations. For a mixture density of NLE
    or NRE posteriors, build them with ``sample_with="importance"``.

    Example
    --------

    ::

        import torch
        from sbi.inference import NPE, EnsemblePosterior

        theta = prior.sample((100,))
        x = simulate(theta)

        n_ensembles = 10
        posteriors = []
        for _ in range(n_ensembles):
            inference = NPE()
            inference.append_simulations(theta, x).train()
            posteriors.append(inference.build_posterior())

        ensemble = EnsemblePosterior(posteriors)
        ensemble.set_default_x(torch.zeros((3,)))
        ensemble.sample((1,))

    Attributes:
        posteriors: List of the posteriors making up the ensemble.
        theta_transform: Transformation given for the optimization of the joint MAP,
            or None for the transform of the prior.
    """

    _purpose = "It samples and evaluates the weighted mixture of its posteriors."

    def __init__(
        self,
        posteriors: List[NeuralPosterior],
        weights: Optional[Union[List[float], Tensor]] = None,
        theta_transform: Optional[TorchTransform] = None,
        device: Optional[Union[str, torch.device]] = None,
    ):
        r"""
        Args:
            posteriors: List containing the trained posterior instances that will make
                up the ensemble.
            weights: Assign weights to posteriors manually, otherwise they will be
                weighted with 1/N.
            theta_transform: Transformation applied during the optimization of the
                joint MAP. If None, the MAP is optimized in the unconstrained space
                of the prior, or without a transform when the posteriors have no
                prior. It does not affect the `.sample()` and `.log_prob()` methods.
            device: Device of the posteriors, which is checked. To move an ensemble,
                call `.to(device)`.

        Raises:
            ValueError: If the posteriors are on different devices or not on
                `device`, or if they differ in their prior or in the shape of one
                observation.
        """
        # No `super().__init__()`: the ensemble has no potential and no state of the
        # base class.
        self.posteriors = posteriors
        self.weights = weights
        self.theta_transform = theta_transform

        # Both properties raise if the posteriors disagree.
        posterior_device, _ = self.device, self._x_event_shape
        if device is not None and process_device(device) != posterior_device:
            raise ValueError(
                f"The posteriors of the ensemble are on {posterior_device}, not on "
                f"{process_device(device)}. Construct the ensemble without device, "
                "then call ensemble.to(device) to move it."
            )
        _check_posteriors_share_prior([p._theta_prior for p in posteriors])

    @property
    def potential_fn(self):
        raise AttributeError(
            "`EnsemblePosterior` has no `potential_fn` since sbi 0.29. Use "
            "`ensemble.potential(theta, x)` or `ensemble.log_prob(theta, x)` for the "
            "mixture, and `ensemble.posteriors[i].potential_fn` for the potential of "
            "one posterior."
        )

    @property
    def num_components(self) -> int:
        """Number of posteriors in the ensemble."""
        return len(self.posteriors)

    @property
    def device(self) -> str:
        """Device of the posteriors.

        Raises:
            ValueError: If the posteriors are on different devices.
        """
        devices = {posterior._device for posterior in self.posteriors}
        if len(devices) > 1:
            raise ValueError(
                f"The posteriors of the ensemble are on different devices: "
                f"{sorted(devices)}. Move them with `ensemble.to(device)`."
            )
        return devices.pop()

    _device = device

    @property
    def prior(self) -> Optional[Distribution]:
        """Prior that the posteriors share."""
        return self.posteriors[0]._theta_prior

    _theta_prior = prior

    @property
    def _x_event_shape(self) -> Optional[torch.Size]:
        """Shape of one observation that the posteriors agree on.

        Posteriors that declare no shape are skipped, so the result does not depend
        on their order. None if no posterior declares a shape.

        Raises:
            ValueError: If two posteriors declare different shapes.
        """
        shapes = {
            tuple(shape)
            for shape in (posterior._x_event_shape for posterior in self.posteriors)
            if shape is not None
        }
        if len(shapes) > 1:
            raise ValueError(
                "Components of the ensemble disagree on the shape of one observation: "
                f"{sorted(shapes)}."
            )
        return torch.Size(shapes.pop()) if shapes else None

    @property
    def weights(self) -> Tensor:
        """Normalized weight of each posterior, on the device of the ensemble."""
        return self._weights.to(self.device)

    @weights.setter
    def weights(self, weights: Optional[Union[List[float], Tensor]]) -> None:
        """Set relative weight for each posterior in the ensemble.

        Weights are normalised.

        Raises:
            TypeError if weights are provided in an unsupported format.
            ValueError if the weights are not one finite, non-negative value per
                posterior with a positive sum.

        Args:
            weights: Assigns weight to each posterior distribution.
        """
        if weights is None:
            weights = torch.ones(self.num_components)
        elif not isinstance(weights, (Tensor, List)):
            raise TypeError
        weights = torch.as_tensor(weights, dtype=torch.float32).cpu()
        if (
            weights.shape != (self.num_components,)
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or weights.sum() <= 0
        ):
            raise ValueError(
                f"Expected {self.num_components} finite, non-negative weights with a "
                f"positive sum, one per posterior, got {weights}."
            )
        self._weights = weights / weights.sum()

    @property
    def default_x(self) -> Optional[Tensor]:
        """The `x` that all posteriors of the ensemble use when they get none (their
        default `x`, or for VI the `x` q was fit to), or None.

        Raises:
            ValueError: If the posteriors do not all use the same observation,
                since their mixture would mix posteriors of different observations.
        """
        return _shared_x([posterior._resolve_x() for posterior in self.posteriors])

    @default_x.setter
    def default_x(self, x: Tensor) -> None:
        """See `set_default_x`."""
        self.set_default_x(x)

    def set_default_x(self, x: Tensor) -> Self:
        r"""Set a new default `x` for all posteriors of the ensemble.

        The ensemble has no default `x` of its own: `.sample()`, `.log_prob()` and
        `.map()` use the one that its posteriors share. If any posterior rejects the
        shape of `x`, no default changes.

        NOTE: this method is chainable, i.e. will return the EnsemblePosterior
        object so that calls like
        `posterior_ensemble.set_default_x(my_x).sample((1000,))` are possible.

        Args:
            x: The default observation to set for every posterior $p_i(\theta|x)$ in
                the ensemble.
        Returns:
            `EnsemblePosterior` that will use a default `x` when not explicitly
            passed.
        """
        x = self._process_x(x)
        for posterior in self.posteriors:
            posterior.set_default_x(x)
        return self

    def _process_x(self, x: Optional[Tensor]) -> Tensor:
        """Return `x` with shape `(num_observations, *x_event_shape)` on the device.

        Raises if `x` is None or if any posterior rejects it.
        """
        if x is None:
            raise ValueError("x is None. Pass an observation.")
        x = process_x(x, x_event_shape=self._x_event_shape)
        for posterior in self.posteriors:
            posterior._process_x(x)
        return x.to(self.device)

    def _check_x(self, x: Tensor, **kwargs: Any) -> None:
        """Raise unless every posterior can sample for `x`, before any of them does."""
        for posterior in self.posteriors:
            posterior._check_num_observations(x.shape[0])
            posterior._check_x(x, **kwargs)

    def to(self, device: Union[str, torch.device]) -> Self:
        """Move the posteriors of the ensemble to `device` in place.

        Args:
            device: The device to move the ensemble posterior to.

        Returns:
            The ensemble posterior itself.
        """
        device = process_device(device)
        for posterior in self.posteriors:
            posterior.to(device)
        if self.theta_transform is not None:
            _apply_to_transform(self.theta_transform, lambda t: t.to(device))
        return self

    def _draw_posteriors(self, shape: Tuple[int, ...]) -> Tensor:
        """Return the index of the posterior that each sample comes from."""
        num_draws = torch.Size(shape).numel()
        if num_draws == 0:  # `torch.multinomial` rejects zero draws.
            return self._weights.new_empty(shape, dtype=torch.long)
        return torch.multinomial(self._weights, num_draws, replacement=True).reshape(
            shape
        )

    def _active(self) -> List[int]:
        """Indices of the posteriors with a positive weight.

        A posterior of weight zero is never drawn and adds nothing to the density,
        so it is never called: it may not even be able to answer, e.g., a VI
        posterior trained on another `x`.
        """
        return self._weights.nonzero().flatten().tolist()

    def sample(
        self, sample_shape: Shape = torch.Size(), x: Optional[Tensor] = None, **kwargs
    ) -> Tensor:
        r"""Return samples from posterior ensemble.

        All posteriors check `x` before any of them samples. The posterior of each
        sample is drawn according to the weights, and every posterior with a positive
        weight is asked for its number of samples, also when it is zero.

        All kwargs are passed directly through to `posterior.sample()`.

        Args:
            sample_shape: Desired shape of samples that are drawn from posterior
                ensemble. If sample_shape is multidimensional we simply draw
                `sample_shape.numel()` samples and then reshape into the desired shape.
            x: Conditioning context. If None, the default `x` that all posteriors of
                the ensemble share.

        Returns:
            Samples drawn from the ensemble distribution.

        Raises:
            ValueError: If any posterior cannot take `x`, if an importance sampling
                posterior uses `method='importance'`, or if a posterior returns
                fewer samples than requested, e.g., with
                `return_partial_on_timeout=True`.
        """
        sample_shape = torch.Size(sample_shape)
        x = self._x_else_default_x(x)
        self._check_x(x, **kwargs)
        for k in self._active():
            posterior = self.posteriors[k]
            if (
                isinstance(posterior, ImportanceSamplingPosterior)
                and kwargs.get("method", posterior.method) == "importance"
            ):
                raise ValueError(
                    "Importance sampling with method='importance' returns weighted "
                    "samples, which the ensemble cannot mix. Use method='sir'."
                )
        counts = torch.bincount(
            self._draw_posteriors((sample_shape.numel(),)),
            minlength=self.num_components,
        ).tolist()
        samples = []
        for k in self._active():
            samples.append(self.posteriors[k].sample((counts[k],), x=x, **kwargs))
            _require_all_samples(samples[-1].shape[0], counts[k])
        samples = torch.cat(samples)
        # The samples are sorted by posterior, so any slice would be biased.
        samples = samples[torch.randperm(samples.shape[0], device=samples.device)]
        return samples.reshape(sample_shape + samples.shape[1:])

    def sample_batched(
        self,
        sample_shape: Shape,
        x: Tensor,
        **kwargs,
    ) -> Tensor:
        r"""Return samples from the posterior ensemble for a batch of observations.

        The posterior of each sample is drawn for every observation separately. Each
        posterior with a positive weight is asked once: for the observations that
        need samples from it, and
        for the largest number of samples that one of them needs.

        All kwargs are passed directly through to `posterior.sample_batched()`.

        Args:
            sample_shape: Shape of samples to draw for each observation.
            x: Batch of observations with shape `(batch_dim, *event_shape_x)`.

        Returns:
            Samples with shape `(*sample_shape, batch_dim, *theta_shape)`.

        Raises:
            ValueError: If a posterior returns fewer samples than requested, or if an
                MCMC posterior uses `init_strategy="latest_sample"`.
        """
        sample_shape = torch.Size(sample_shape)
        x = self._process_x(x)
        for k in self._active():
            strategy = kwargs.get("init_strategy") or getattr(
                self.posteriors[k], "init_strategy", None
            )
            if strategy == "latest_sample":
                raise ValueError(
                    "`init_strategy='latest_sample'` continues the chains of the last "
                    "call, but `sample_batched()` of an ensemble asks each posterior "
                    "for other observations in every call. Use another strategy."
                )
        num_obs, num_samples = x.shape[0], sample_shape.numel()
        # By observation first, so that the masks below walk both tensors in the
        # same order.
        index = self._draw_posteriors((num_obs, num_samples))
        samples = []
        for k in self._active():
            posterior = self.posteriors[k]
            counts = (index == k).sum(dim=1)
            num_draws = int(counts.max())
            # Without any draw, the posterior gets a request for zero samples.
            needed = counts > 0 if num_draws else counts == 0
            draws = posterior.sample_batched((num_draws,), x=x[needed], **kwargs)
            _require_all_samples(draws.shape[0], num_draws)
            # Observation b keeps the first `counts[b]` draws.
            keep = torch.arange(num_draws, device=counts.device) < counts[needed, None]
            samples.append(draws.transpose(0, 1)[keep])
        # The samples are sorted by posterior: move each to its place in `index`.
        order = torch.argsort(index.flatten(), stable=True)
        samples = torch.cat(samples)[torch.argsort(order)]
        samples = samples.reshape(num_obs, num_samples, *samples.shape[1:])
        samples = samples.transpose(0, 1)
        return samples.reshape(sample_shape + samples.shape[1:])

    def _log_prob_is_normalized(self, num_observations: int) -> bool:
        """The mixture is normalized if every posterior with a positive weight is."""
        return all(
            self.posteriors[k]._log_prob_is_normalized(num_observations)
            for k in self._active()
        )

    def _require_normalized(
        self, num_observations: int, norm_posterior: bool = True, **kwargs: Any
    ) -> None:
        """Raise unless the `log_prob()` of every posterior with a positive weight is
        normalized."""
        if not norm_posterior:
            raise ValueError(
                "The mixture density of an ensemble needs normalized posteriors, "
                "so it does not support `norm_posterior=False`. Use "
                "`log_prob(individually=True)` for the unnormalized values."
            )
        names = sorted({
            type(self.posteriors[k]).__name__
            for k in self._active()
            if not self.posteriors[k]._log_prob_is_normalized(num_observations)
        })
        if names:
            raise ValueError(
                f"The mixture density of this ensemble is not defined for "
                f"{num_observations} observation(s): its posteriors of type "
                f"{' and '.join(names)} know their density only up to a constant, "
                "which would skew the ensemble weights (`sample()` is not affected). "
                "Evaluate the posteriors one by one with "
                "`ensemble.posteriors[i].potential(theta, x)`, or build them with "
                "`sample_with='importance'`, whose `log_prob()` estimates the constant."
            )

    def log_prob(
        self,
        theta: Tensor,
        x: Optional[Tensor] = None,
        individually: bool = False,
        **kwargs,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        r"""Returns the log-probability of the posterior ensemble

        $\log \sum_{i}^{N} w_{i} p_i(\theta|x)$.

        All kwargs are passed directly through to `posterior.log_prob()`.

        Args:
            theta: Parameters $\theta$.
            x: Conditioning context. If None, the default `x` that all posteriors of
                the ensemble share.
            individually: If true, returns log weights and log_probs individually.

        Raises:
            ValueError: If the `log_prob()` of a posterior is not normalized for `x`
                (MCMC and rejection posteriors, and vector field posteriors with
                several observations), or with `norm_posterior=False`,
                unless `individually=True`.

        Returns:
            `(len(θ),)`-shaped log posterior probability $\log p(\theta|x)$ for θ in
            the support of the prior, -∞ (corresponding to 0 probability) outside.
        """
        x = self._x_else_default_x(x)
        if not individually:
            self._require_normalized(x.shape[0], **kwargs)

        if individually:
            log_probs = [
                posterior.log_prob(theta, x=x, **kwargs)
                for posterior in self.posteriors
            ]
            log_weights = torch.log(self.weights).reshape(-1, *[1] * log_probs[0].ndim)
            return log_weights, torch.stack(log_probs)
        return self._mix([
            self.posteriors[k].log_prob(theta, x=x, **kwargs) for k in self._active()
        ])

    def log_prob_batched(self, theta: Tensor, x: Tensor, **kwargs) -> Tensor:
        r"""Returns the log-probability of the ensemble for a batch of observations.

        Each $\theta$ is evaluated under the observation at its batch position, as in
        `sample_batched()`. All kwargs are passed to the `log_prob_batched()` of the
        posteriors, which all need to have this method.

        Args:
            theta: Parameters of shape `(*sample_shape, batch_dim, *theta_shape)`.
            x: Batch of observations of shape `(batch_dim, *x_shape)`.

        Raises:
            ValueError: If the `log_prob()` of a posterior is not normalized (MCMC
                and rejection posteriors), or with `norm_posterior=False`.

        Returns:
            Log-probabilities of shape `(*sample_shape, batch_dim)`.
        """
        self._require_normalized(1, **kwargs)
        return self._mix([
            self.posteriors[k].log_prob_batched(theta, x=x, **kwargs)
            for k in self._active()
        ])

    def _mix(self, log_probs: List[Tensor]) -> Tensor:
        """Return the log of the weighted sum of the densities of the posteriors with
        a positive weight, given in the order of `_active()`."""
        # A posterior with weight zero stays out of the sum and of its gradient: its
        # density can be +inf, and the gradient of its density NaN.
        log_weights = torch.log(self.weights[self._active()])
        return torch.logsumexp(
            torch.stack([w + lp for w, lp in zip(log_weights, log_probs, strict=True)]),
            dim=0,
        )

    def potential(
        self, theta: Tensor, x: Optional[Tensor] = None, track_gradients: bool = False
    ) -> Tensor:
        r"""Evaluates $\theta$ under the mixture density of the ensemble.

        The ensemble has no potential of its own: this returns `log_prob()`.

        Args:
            theta: Parameters $\theta$.
            x: Observation. If None, the default `x` that all posteriors of the
                ensemble share.
            track_gradients: Whether the returned tensor supports tracking gradients.
                This can be helpful for e.g. sensitivity analysis, but increases memory
                consumption.

        Raises:
            ValueError: If the `log_prob()` of a posterior is not normalized for `x`.
        """
        log_prob = self.log_prob(theta, x=x, track_gradients=track_gradients)
        assert isinstance(log_prob, Tensor)
        return log_prob

    def map(
        self,
        x: Optional[Tensor] = None,
        num_iter: int = 1_000,
        num_to_optimize: int = 100,
        learning_rate: float = 0.01,
        init_method: Union[str, Tensor] = "posterior",
        num_init_samples: int = 1_000,
        save_best_every: int = 10,
        show_progress_bars: bool = False,
        individually: bool = False,
        force_update: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        r"""Returns the maximum-a-posteriori estimate (MAP).

        Computes the MAP of the mixture density of the ensemble, or the MAP of each
        posterior individually. The joint MAP is obtained with `gradient_ascent`
        on the mixture `log_prob()`.

        The routine can be interrupted (individually) with [Ctrl-C], when the user sees
        that the log-probability converges. The best estimate will be saved in `self.
        posteriors[idx].map_`.

        For more details of how the MAP estimate is obtained see `.map()` docstring of
        self.posteriors[idx].

        Args:
            x: No longer supported; use `.set_default_x()` before `.map()`. The MAP
                uses the default `x` that all posteriors of the ensemble share.
            num_iter: Number of optimization steps that the algorithm takes
                to find the MAP.
            num_to_optimize: From the drawn `num_init_samples`, use the
                `num_to_optimize` with highest log-probability as the initial points
            learning_rate: Learning rate of the optimizer.
            init_method: How to select the starting parameters for the optimization.
                For the joint ensemble MAP it must be `posterior`, which samples the
                posterior `num_init_samples` times. With `individually=True` it is
                passed to each component, so the supported strings depend on the
                component (for example `MCMCPosterior` also accepts `proposal`). If it
                is a tensor, the tensor is used as the initial locations, so
                prior-based initialization can be done by passing prior samples.
            num_init_samples: Draw this number of samples from the posterior and
                evaluate the log-probability of all of them.
                for the optimization.
            save_best_every: The best log-probability is computed, saved in the
                `map`-attribute, and printed every `save_best_every`-th iteration.
                Computing the best log-probability creates a significant overhead
                (thus, the default is `10`.)
            show_progress_bars: Whether to show a progressbar during sampling from
                the posterior.
            individually: If true, returns log weights and MAPs individually.
            force_update: Whether to re-calculate the MAPs of the component
                posteriors when `x` is unchanged and they have a cached value. It is
                passed to each component when `individually=True`. The joint MAP is
                computed on every call, so it has no effect otherwise.

        Raises:
            ValueError: For the joint MAP, if the `log_prob()` of a posterior is not
                normalized for the default `x`.

        Returns:
            The ensemble MAP estimate or individual log_weigths and component MAP
            estimate if individually == True.
        """

        if x is not None:
            raise ValueError(
                "Passing `x` to `.map()` is no longer supported. "
                "Use `.set_default_x()` to set `x`, and then run `.map()`."
            )
        x = self._x_else_default_x(None)

        if individually:
            maps = torch.stack([
                posterior.map(
                    num_iter=num_iter,
                    num_to_optimize=num_to_optimize,
                    learning_rate=learning_rate,
                    init_method=init_method,
                    num_init_samples=num_init_samples,
                    save_best_every=save_best_every,
                    show_progress_bars=show_progress_bars,
                    force_update=force_update,
                )
                for posterior in self.posteriors
            ])
            return torch.log(self.weights).reshape(-1, 1), maps

        self._require_normalized(x.shape[0])
        theta_transform = self.theta_transform
        if theta_transform is None and self.prior is not None:
            theta_transform = mcmc_transform(self.prior, device=self.device)
        return gradient_ascent(
            potential_fn=lambda theta: self.potential(
                theta, x=x, track_gradients=torch.is_grad_enabled()
            ),
            inits=self._map_inits(init_method, num_init_samples, x, show_progress_bars),
            theta_transform=theta_transform,
            num_iter=num_iter,
            num_to_optimize=num_to_optimize,
            learning_rate=learning_rate,
            save_best_every=save_best_every,
            show_progress_bars=show_progress_bars,
        )[0]

    def __repr__(self) -> str:
        names = ", ".join(type(posterior).__name__ for posterior in self.posteriors)
        return f"EnsemblePosterior of {self.num_components} posteriors ({names})"

    def __setstate__(self, state_dict: Dict) -> None:
        """Sets the state when being loaded from pickle.

        The posteriors restore their own state and device. The weights go back to
        the CPU, because `torch.load(..., map_location=...)` moves every tensor.
        """
        self.__dict__ = state_dict
        self._weights = self._weights.cpu()


def _shared_x(xs: List[Optional[Tensor]]) -> Optional[Tensor]:
    """Return the observation that all posteriors of an ensemble use, or None if none
    of them has one.

    Raises:
        ValueError: If the posteriors use different observations, or only some of
            them have one.
    """
    known = [x for x in xs if x is not None]
    if not known:
        return None
    # NaN entries pad sets of trials for permutation-invariant embeddings.
    if len(known) < len(xs) or any(
        x.shape != known[0].shape
        or not torch.allclose(x, known[0], rtol=0, atol=0, equal_nan=True)
        for x in known[1:]
    ):
        raise ValueError(
            "The posteriors of the ensemble do not all use the same observation "
            "(their default x, or for VI the x q was fit to). Set one observation "
            "for all of them with `set_default_x()` of the ensemble."
        )
    return known[0]


def _check_posteriors_share_prior(priors: List[Optional[Distribution]]) -> None:
    """Raise unless the priors have the type, shape and support of the first one."""
    for prior in priors[1:]:
        if not _is_same_prior(priors[0], prior):
            raise ValueError(
                "All posteriors in ensemble must have the same prior: "
                f"{prior} {priors[0]}"
            )


def _is_same_prior(first: Optional[Distribution], prior: Any) -> bool:
    """Return whether `prior` has the type, shape and support of `first`.

    A support without a map to the real space, e.g. a discrete one, is not compared:
    the joint `map()` cannot move in it.
    """
    if not isinstance(first, Distribution):
        return isinstance(prior, type(first))
    if not isinstance(prior, type(first)):
        return False
    if prior.batch_shape + prior.event_shape != first.batch_shape + first.event_shape:
        return False
    try:
        return _same_support(first, prior)
    except (NotImplementedError, ValueError):
        return True


def _require_all_samples(num_returned: int, num_requested: int) -> None:
    """Raise if a posterior returned fewer samples than requested."""
    if num_returned != num_requested:
        raise ValueError(
            f"A posterior of the ensemble returned {num_returned} of {num_requested} "
            "samples, e.g., after a sampling timeout. Partial samples would not "
            "follow the ensemble weights, so ensembles do not support them."
        )
