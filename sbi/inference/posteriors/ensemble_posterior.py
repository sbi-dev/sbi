# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import math
import warnings
from typing import Any, List, Optional, Self, Sequence, Tuple, Union

import torch
from torch import Tensor
from torch.distributions import Distribution

from sbi.inference.posteriors.base_posterior import (
    _IID_SAMPLERS,
    _ONE_AT_A_TIME,
    NeuralPosterior,
    _require_one_observation,
)
from sbi.inference.potentials.base_potential import (
    _UNSET,
    BasePotential,
    _DeprecatedXo,
    resolve_track_gradients,
)
from sbi.samplers.importance.importance_sampling import importance_sample
from sbi.sbi_types import Shape, TorchTransform
from sbi.utils.sbiutils import gradient_ascent, mcmc_transform
from sbi.utils.torchutils import ensure_theta_batched, move_tensors, process_device


class EnsemblePosterior(NeuralPosterior):
    r"""Wrapper for bundling together different posterior instances into an ensemble.

    This class creates a posterior ensemble from a set of :math:`N` different, already
    trained posterior estimators :math:`p_{i}(\theta \mid x_o)`, where
    :math:`i \in \{1, \ldots, N\}`.

    It can wrap all posterior classes available in ``sbi`` and even a mixture of
    different posteriors, i.e. obtained via SNLE and SNPE at the same time, since it
    only provides a pass-through to the class methods of each posterior in the
    ensemble. The only constraint is that the individual posteriors have the same
    prior.

    So far, ``log_prob()``, ``sample()`` and ``map()`` functionality are supported.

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
        posteriors: List of the posterior estimators making up the ensemble.
        num_components: Number of posterior estimators.
        weights: Weight of each posterior distribution. If none are provided each
            posterior is weighted with 1/N.
        priors: Prior distributions of all posterior components.
        theta_transform: Transformation applied during the optimization performed
            when obtaining the map. It does not affect the .sample() and .log_prob()
            methods.
        device: device to host the posterior distribution.
    """

    def __init__(
        self,
        posteriors: List,
        weights: Optional[Union[List[float], Tensor]] = None,
        theta_transform: Optional[TorchTransform] = None,
        device: Optional[Union[str, torch.device]] = None,
        num_normalization_samples: int = 10_000,
    ):
        r"""
        Args:
            posteriors: List containing the trained posterior instances that will make
                up the ensemble.
            weights: Assign weights to posteriors manually, otherwise they will be
                weighted with 1/N.
            theta_transform: Transformation applied during the optimization performed
                when obtaining the map. If None, the map is optimized in the
                unconstrained space of the prior, or without a transform when the
                components have no prior. It does not affect the `.sample()`
                and `.log_prob()` methods.
            device: Device of the component posteriors. If None, infer it from them.
                To move an ensemble, construct it on its components' device and then
                call `.to(device)`.
            num_normalization_samples: Number of samples used to estimate the
                normalization constant of a component whose potential is known only up
                to a constant, e.g. an SNLE or SNRE potential. The estimate is cached
                per observation.

        Raises:
            ValueError: If device differs from the component posteriors' device.
            AssertionError: If component posteriors are on different devices.
        """
        self.posteriors = posteriors
        self.num_components = len(posteriors)
        self.num_normalization_samples = num_normalization_samples
        # Take first prior as reference
        self.prior = posteriors[0].potential_fn.prior
        component_device = self.ensure_same_device(posteriors)
        self.device = process_device(component_device if device is None else device)
        if self.device != component_device:
            raise ValueError(
                f"Ensemble device {self.device} does not match component device "
                f"{component_device}. Construct the ensemble without device, then "
                "call ensemble.to(device) to move it."
            )
        if theta_transform is None and self.prior is not None:
            theta_transform = mcmc_transform(self.prior, device=self.device)
        self.theta_transform = theta_transform

        self.weights = weights
        self._build_potential_fns()

    def to(self, device: Union[str, torch.device]) -> Self:
        """Move the ensemble and its component posteriors to `device` in place.

        Args:
            device: The device to move the ensemble posterior to.

        Returns:
            The ensemble posterior itself.
        """
        # The members move first: they keep their prior shared with their
        # potential, and the ensemble potential then finds them on `device`.
        for posterior in self.posteriors:
            posterior.to(device)
        super().to(device)
        self._weights = self.potential_fn._weights
        return self

    def _build_potential_fns(self):
        potential_fns = []
        for posterior in self.posteriors:
            potential = posterior.potential_fn
            potential_fns.append(potential)
            # make sure all prior are the same
            assert isinstance(potential.prior, type(self.prior)), (
                "All posteriors in ensemble must have the same prior: "
                f"{potential.prior} {self.prior}"
            )

        potential_fn = EnsemblePotential(
            potential_fns,
            self._weights,
            self.prior,
            device=self.device,
            num_normalization_samples=self.num_normalization_samples,
        )

        super().__init__(
            potential_fn=potential_fn,
            theta_transform=self.theta_transform,
            device=self.device,
        )

    def _assert_finite_x(self, x: Tensor) -> None:
        """Raise unless every component accepts `x`."""
        for posterior in self.posteriors:
            posterior._assert_finite_x(x)

    def ensure_same_device(self, posteriors: List) -> str:
        """Ensures that all posteriors in the ensemble are on the same device.

        Args:
            posteriors: List containing the trained posterior instances that will make
                up the ensemble.

        Raises:
            AssertionError if ensemble components have different device variables.

        Returns:
            A device string, that is the same for all posteriors.
        """
        devices = [posterior._device for posterior in posteriors]
        assert all(device == devices[0] for device in devices), (
            "Only supported if all posteriors are on the same device."
        )
        return devices[0]

    @property
    def _one_observation_hint(self) -> Optional[str]:
        """The ensemble takes one observation if any of its posteriors does."""
        names = sorted({
            type(p).__name__
            for p in self.posteriors
            if p._one_observation_hint is not None
        })
        if not names:
            return None
        return (
            f"Its posteriors of type {' and '.join(names)} take one observation. "
            f"{_ONE_AT_A_TIME}. To combine them as iid trials, build the ensemble "
            f"from posteriors with {_IID_SAMPLERS}."
        )

    def _resolve_x(self) -> Optional[Tensor]:
        """Return the default `x` of the ensemble, else the `x` all its posteriors
        use, else None.

        Raises:
            ValueError: If the posteriors do not all use the same observation,
                since their mixture would mix posteriors of different observations.
        """
        x = self.default_x
        if x is not None:
            return x
        component_xs = [posterior._resolve_x() for posterior in self.posteriors]
        if all(x is None for x in component_xs):
            return None
        _check_posteriors_share_x(component_xs[0], component_xs)
        return component_xs[0]

    @property
    def weights(self) -> Tensor:
        return self._weights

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
        weights = torch.as_tensor(weights, dtype=torch.float32)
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
        self._weights = (weights / weights.sum()).to(self.device)

        # `__init__` sets the weights before it builds the potential.
        if hasattr(self, "potential_fn"):
            self.potential_fn._weights = self._weights

    def sample(
        self, sample_shape: Shape = torch.Size(), x: Optional[Tensor] = None, **kwargs
    ) -> Tensor:
        r"""Return samples from posterior ensemble.

        The samples are drawn according to their assigned weight. The number of samples
        for each distribution is drawn from a corresponding multinomial distribution.
        Then each component posterior is sampled individually and all samples are
        aggregated and shuffled afterwards.

        All kwargs are passed directly through to `posterior.sample()`.

        Args:
            sample_shape: Desired shape of samples that are drawn from posterior
                ensemble. If sample_shape is multidimensional we simply draw
                `sample_shape.numel()` samples and then reshape into the desired shape.
            x: Conditioning context. If None, the default `x` of the ensemble, else
                the `x` that all its posteriors use.

        Returns:
            Samples drawn from the ensemble distribution.

        Raises:
            ValueError: If any component cannot take `x`, even when it is not drawn,
                or if the components return fewer samples than requested, e.g., with
                `return_partial_on_timeout=True`.
        """
        # Components are drawn randomly; validate `x` here so that errors do not
        # depend on the draw.
        x = self._x_else_default_x(x)
        self._check_num_observations(x.shape[0])
        self._check_x(x, **kwargs)
        sample_shape = torch.Size(sample_shape)
        num_samples = sample_shape.numel()
        if num_samples == 0:
            return self.posteriors[0].sample(sample_shape, x=x, **kwargs)

        posterior_indices = torch.multinomial(
            self._weights, num_samples, replacement=True
        )
        samples = []
        for posterior_index, sample_size in torch.vstack(
            posterior_indices.unique(return_counts=True)
        ).T:
            sample_shape_c = torch.Size((int(sample_size),))
            samples.append(
                self.posteriors[posterior_index].sample(sample_shape_c, x=x, **kwargs)
            )
        samples = self._stack_and_shuffle(samples, num_samples)
        return samples.reshape(sample_shape + samples.shape[1:])

    def sample_batched(
        self,
        sample_shape: Shape,
        x: Tensor,
        **kwargs,
    ) -> Tensor:
        # Guard here so validation of `x` does not depend on the component draw.
        x = self._process_x(x)
        sample_shape = torch.Size(sample_shape)
        num_samples = sample_shape.numel()
        if num_samples == 0:
            return self.posteriors[0].sample_batched(sample_shape, x=x, **kwargs)

        posterior_indices = torch.multinomial(
            self._weights, num_samples, replacement=True
        )
        samples = []
        for posterior_index, sample_size in torch.vstack(
            posterior_indices.unique(return_counts=True)
        ).T:
            sample_shape_c = torch.Size((int(sample_size),))
            samples.append(
                self.posteriors[posterior_index].sample_batched(
                    sample_shape_c, x=x, **kwargs
                )
            )
        samples = self._stack_and_shuffle(samples, num_samples)
        return samples.reshape(sample_shape + samples.shape[1:])

    @staticmethod
    def _stack_and_shuffle(samples: List[Tensor], num_samples: int) -> Tensor:
        """Return the component samples stacked and in random order.

        Raises:
            ValueError: If the components returned fewer samples than requested,
                e.g., with `return_partial_on_timeout=True`. Such partial samples
                would no longer follow the ensemble weights.
        """
        stacked = torch.vstack(samples)
        if stacked.shape[0] != num_samples:
            raise ValueError(
                f"The ensemble components returned {stacked.shape[0]} of "
                f"{num_samples} samples, e.g., after a sampling timeout. Partial "
                "samples would not follow the ensemble weights, so ensembles do "
                "not support them."
            )
        # The samples are sorted by component, so any slice would be biased.
        return stacked[torch.randperm(num_samples, device=stacked.device)]

    def log_prob(
        self,
        theta: Tensor,
        x: Optional[Tensor] = None,
        individually: bool = False,
        **kwargs,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        r"""Returns the log-probability of the posterior ensemble

        $\log \sum_{i}^{N} w_{i} p_i(\theta|x)$.

        The components are normalized before they are mixed: a component whose
        density is known only up to a constant is divided by an estimate of that
        constant, so that its weight is not skewed by it (issue #2135). This makes
        `log_prob()` agree with `potential()` and `sample()`.

        Each component contributes the density its own `log_prob()` returns, so a
        fitted `q` of a `VIPosterior` or a filtered NPE-PFN context is preserved.
        A component whose `log_prob()` is not a normalized density, e.g. an
        `MCMCPosterior`, is evaluated through its potential, which is divided by
        its normalization constant.

        Args:
            theta: Parameters $\theta$.
            x: Conditioning context. If None, the default `x` of the ensemble, else
                the `x` that all its posteriors use. The mixture of an ensemble with
                NPE or vector field posteriors takes one observation, unless
                `individually=True`.
            individually: If true, returns log weights and the normalized log-probs of
                the components individually.
            kwargs: Only `track_gradients` is used, because the ensemble evaluates the
                component densities. Other arguments are ignored with a warning.

        Returns:
            `(len(θ),)`-shaped log posterior probability $\log p(\theta|x)$ for θ in
            the support of the prior, -∞ (corresponding to 0 probability) outside.
        """
        x = self._bind_mixture(x, "log_prob", check_mixture=not individually)

        theta = self._theta_batched(theta)
        track_gradients = kwargs.pop("track_gradients", False)
        if kwargs:
            warnings.warn(
                "The ensemble mixes the component densities, so these arguments are "
                f"ignored: {sorted(kwargs)}.",
                stacklevel=2,
            )

        normalized = [
            posterior.log_prob_is_normalized(x) for posterior in self.posteriors
        ]
        log_probs = []
        for posterior, is_normalized in zip(self.posteriors, normalized, strict=True):
            if is_normalized:
                log_prob = posterior.log_prob(
                    theta, x=x, track_gradients=track_gradients
                )
            else:
                log_prob = posterior.potential(
                    theta, x=x, track_gradients=track_gradients
                )
            log_probs.append(log_prob)
        log_probs = torch.stack(log_probs)
        component_axis = (self.num_components,) + (1,) * (log_probs.ndim - 1)
        log_probs = log_probs - self.potential_fn.log_normalizers(
            estimate_for=[not is_normalized for is_normalized in normalized]
        ).reshape(component_axis)

        log_weights = torch.log(self._weights).reshape(-1, 1)
        if individually:
            return log_weights, log_probs
        weights = log_weights.reshape(component_axis).expand_as(log_probs)
        return torch.logsumexp(weights + log_probs, dim=0)

    def set_default_x(self, x: Tensor) -> "NeuralPosterior":
        r"""Set new default x for `.sample(), .log_prob()` as conditioning context.

        This is a pure convenience to avoid having to repeatedly specify `x` in calls to
        `.sample()` and `.log_prob()` - only θ needs to be passed.

        This convenience is particularly useful when the posterior ensemble is focused,
        i.e. has been trained over multiple rounds to be accurate in the vicinity of a
        particular `x=x_o` (you can check if your posterior object is focused by
        printing one exemplary component of the ensemble).

        NOTE: this method is chainable, i.e. will return the EnsemblePosterior
        object so that calls like
        `posterior_ensemble.set_default_x(my_x).sample((1000,))` are possible.

        Args:
            x: The default observation to set for every posterior $p_i(theta|x)$ in the
            ensemble.
        Returns:
            `EnsemblePosterior` that will use a default `x` when not explicitly
            passed.
        """
        super().set_default_x(x)
        for posterior in self.posteriors:
            posterior.set_default_x(self._x)

        return self

    def _check_x(self, x: Tensor, **kwargs: Any) -> None:
        """Raise unless every component, including nested ensembles, can take `x`."""
        for posterior in self.posteriors:
            posterior._check_x(posterior._process_x(x), **kwargs)

    def _check_mixture_observations(self, num_observations: int, method: str) -> None:
        """Raise if a weighted mixture of NPE or vector field components gets several
        observations.

        For several observations, the iid potential of each such component has its
        own normalizing constant, which the mixture would count as part of its
        weight. Components that take one observation are left to their own check.
        """
        if any(
            posterior.potential_fn.iid_breaks_normalization
            and posterior._one_observation_hint is None
            for posterior in self.posteriors
        ):
            _require_one_observation(
                num_observations,
                f"`{method}()` of an ensemble with NPE or vector field posteriors",
                "The normalizing constants of the components would skew the ensemble "
                "weights (issue #2135). Use `sample()`, or `individually=True` where "
                "available (see the how-to guide on iid sampling).",
            )

    def _bind_mixture(
        self, x: Optional[Tensor], method: str, check_mixture: bool = True
    ) -> Tensor:
        """Bind the mixture of component potentials to `x`, else the default `x`."""
        x = self._x_else_default_x(x)
        self._check_num_observations(x.shape[0])
        if check_mixture:
            self._check_mixture_observations(x.shape[0], method)
        self.potential_fn = self._bind_iid(x)
        return x

    def potential(
        self, theta: Tensor, x: Optional[Tensor] = None, track_gradients: bool = False
    ) -> Tensor:
        r"""Evaluates $\theta$ under the potential that is used to sample the posterior.

        The potential is the log-probability of the posterior ensemble. Components
        whose potential is known only up to a normalization constant are divided by
        an estimate of it before they are mixed, so the weights are not skewed by that
        constant (issue #2135).

        Args:
            theta: Parameters $\theta$, each evaluated given all of `x`.
            x: Observation. If None, the default `x` of the ensemble, else the `x`
                that all its posteriors use. Several observations are combined as
                iid trials; an ensemble with NPE or vector field posteriors
                raises.
            track_gradients: Whether the returned tensor supports tracking gradients.
                This can be helpful for e.g. sensitivity analysis, but increases memory
                consumption.
        """
        self._bind_mixture(x, "potential")

        theta = self._theta_batched(theta)

        return self.potential_fn(
            theta.to(self._device), track_gradients=track_gradients
        )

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
        r"""Returns the average maximum-a-posteriori estimate (MAP).

        Computes MAP estimate across the whole ensemble or for each component
        individually. All args and kwargs are passed directly through to
        `gradient_ascent`.

        The routine can be interrupted (individually) with [Ctrl-C], when the user sees
        that the log-probability converges. The best estimate will be saved in `self.
        posteriors[idx].map_`.

        For more details of how the MAP estimate is obtained see `.map()` docstring of
        self.posteriors[idx].

        Args:
            x: No longer supported; use `.set_default_x()` before `.map()`. The
                joint MAP uses the default `x` of the ensemble, else the `x` that all
                its posteriors use. The joint MAP of an ensemble with NPE or vector
                field posteriors takes one observation. With `individually=True`,
                each posterior uses its default `x`, which must be the same for all
                of them.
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

        Returns:
            The ensemble MAP estimate or individual log_weigths and component MAP
            estimate if individually == True.
        """

        if x is not None:
            raise ValueError(
                "Passing `x` to `.map()` is no longer supported. "
                "Use `.set_default_x()` to set `x`, and then run `.map()`."
            )

        if individually:
            _check_posteriors_share_x(
                self._x_else_default_x(None),
                [posterior._resolve_x() for posterior in self.posteriors],
            )
            maps = []
            log_weights = torch.log(self._weights).reshape(-1, 1)

            for posterior in self.posteriors:
                maps.append(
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
                )
            maps = torch.stack(maps)
            return log_weights, maps

        else:
            x = self._bind_mixture(None, "map")
            inits = self._map_inits(
                init_method, num_init_samples, x, show_progress_bars
            )
            # Read after `_map_inits()`, whose `sample()` may rebind the potential.
            return gradient_ascent(
                potential_fn=self.potential_fn,
                inits=inits,
                theta_transform=self.theta_transform,
                num_iter=num_iter,
                num_to_optimize=num_to_optimize,
                learning_rate=learning_rate,
                save_best_every=save_best_every,
                show_progress_bars=show_progress_bars,
            )[0]


def _check_posteriors_share_x(x: Tensor, component_xs: List[Optional[Tensor]]) -> None:
    """Raise unless every posterior of the ensemble uses `x` when it gets none."""
    for implicit_x in component_xs:
        # NaN entries pad sets of trials for permutation-invariant embeddings.
        if (
            implicit_x is None
            or implicit_x.shape != x.shape
            or not torch.allclose(implicit_x, x, rtol=0, atol=0, equal_nan=True)
        ):
            raise ValueError(
                "The posteriors of the ensemble do not all use the same "
                "observation (their default x, or for VI the x q was fit to). Set "
                "one observation for all of them with `set_default_x()` of the "
                "ensemble."
            )


def _resolve_x_event_shape(potentials: List) -> Optional[torch.Size]:
    """Return the observation shape declared by the components of an ensemble.

    Components with an unknown shape are skipped, so the result does not depend on
    component order. Known shapes must agree. When none is known, the shape remains
    unknown and observation processing keeps its existing behavior.
    """
    known_shapes = {
        tuple(shape)
        for shape in (potential.x_event_shape for potential in potentials)
        if shape is not None
    }
    if not known_shapes:
        return None
    if len(known_shapes) > 1:
        raise ValueError(
            "Components of the ensemble disagree on the shape of one observation: "
            f"{sorted(known_shapes)}."
        )
    return torch.Size(known_shapes.pop())


def _estimate_log_normalization_constant(
    potential: BasePotential, prior: Distribution, num_samples: int
) -> Tensor:
    r"""Return the log normalizing constant of `potential` by importance sampling.

    Args:
        potential: Potential bound to the observation, which is not normalized.
        prior: Prior of the potential, used as the proposal.
        num_samples: Number of samples drawn from the prior.

    Returns:
        The log normalizing constant of the potential.
    """
    _, log_weights = importance_sample(potential, prior, num_samples)
    return torch.logsumexp(log_weights, dim=0) - math.log(num_samples)


class EnsemblePotential(BasePotential):
    r"""Provides `EnsemblePosterior` with a `potential_fn` attribute.

    The potential is the log-sum-exp of the weighted log-probabilities of each
    component posterior. A component whose potential is known only up to a
    normalization constant is divided by an estimate of that constant before it is
    mixed, so that the mixture weights are not skewed by it (issue #2135).

    This class was modelled off of `PosteriorBasedPotential` and should provide similar
    functionality.

    Attributes:
        potential_fns: List of the potential_fns from each posterior component.
        weights: Weights of each posterior distribution.
    """

    def __init__(
        self,
        potential_fns: List,
        weights: Tensor,
        prior: Distribution,
        x_o: _DeprecatedXo = _UNSET,
        device: Union[str, torch.device] = "cpu",
        num_normalization_samples: int = 10_000,
    ):
        r"""
        Args:
            potential_fns: List of the potential_fns from each posterior component.
            weights: Weights of each posterior distribution.
            prior: Prior distribution.
            x_o: Deprecated, will be removed in sbi 0.29. Use `bind(x_o)` instead.
            device: Device which the component distributions sit on.
            num_normalization_samples: Number of samples used to estimate the
                normalization constant of a component whose potential is known only
                up to a constant.
        """
        self._weights = weights
        self.potential_fns = potential_fns
        self.num_normalization_samples = num_normalization_samples
        self._log_normalizer_cache: Optional[
            Tuple[Tensor, Any, List[Optional[Tensor]]]
        ] = None
        self._normalization_iid: Optional[bool] = None
        _resolve_x_event_shape(potential_fns)
        super().__init__(prior, x_o, device)
        if self._x_o is not None:  # Deprecated `x_o`, removed in sbi 0.29.
            self.potential_fns = [p.bind(self._x_o) for p in self.potential_fns]

    def to(self, device: Union[str, torch.device]) -> Self:
        """Move the component potentials, the prior, the weights and x_o to `device`.

        Args:
            device: The device to move the ensemble potential to.

        Returns:
            Self for method chaining.
        """
        super().to(device)
        for potential_fn in self.potential_fns:
            potential_fn.to(self.device)
        self._weights = self._weights.to(self.device)
        self._log_normalizer_cache = move_tensors(
            self._log_normalizer_cache, self.device
        )
        return self

    @property
    def x_event_shape(self) -> Optional[torch.Size]:
        """Shape of one observation, as agreed on by all components."""
        return _resolve_x_event_shape(self.potential_fns)

    @property
    def warns_on_implicit_iid(self) -> bool:
        """Whether any component warns on iid observations."""
        return any(p.warns_on_implicit_iid for p in self.potential_fns)

    @property
    def iid_breaks_normalization(self) -> bool:
        """The ensemble normalizes its components before it mixes them."""
        return False

    @torch.no_grad()
    def log_normalization_constant(self, num_samples: int) -> Tensor:
        """Return zero: the ensemble normalizes its components before it mixes."""
        return torch.zeros((), device=self.device)

    def set_x(self, x_o: Optional[Tensor]):
        """Check the shape of the observed data and, if valid, set it.

        DEPRECATED: Use bind() instead. This method delegates to bind() internally.
        """

        warnings.warn(
            "`set_x()` is deprecated and will be removed in sbi 0.29. Use `bind()`.",
            FutureWarning,
            stacklevel=2,
        )
        bound = self.bind(x_o)
        self._x_o = bound._x_o
        self.potential_fns = bound.potential_fns

    def bind(
        self,
        x_o: Optional[Tensor],
        x_is_iid: Optional[bool] = None,
        **kwargs,
    ) -> "EnsemblePotential":
        """Return a new EnsemblePotential with x_o bound to all component potentials.

        Args:
            x_o: Observed data to bind.
            x_is_iid: Whether x_o is a batch of iid observations. With None,
                every component keeps its own iid default.
            kwargs: Forwarded to each component's bind().

        Returns:
            A new EnsemblePotential with bound components.
        """
        x_o = self._prepare_x_o(x_o)

        iid_kwargs = {} if x_is_iid is None else {"x_is_iid": x_is_iid}
        bound_potentials = [
            p.bind(x_o, **iid_kwargs, **kwargs) for p in self.potential_fns
        ]

        bound = EnsemblePotential(
            potential_fns=bound_potentials,
            weights=self._weights,
            prior=self.prior,
            device=self.device,
            num_normalization_samples=self.num_normalization_samples,
        )
        bound._x_o = x_o
        bound._normalization_iid = x_is_iid
        bound._log_normalizer_cache = self._log_normalizer_cache
        return bound

    @torch.no_grad()
    def log_normalizers(self, estimate_for: Optional[Sequence[bool]] = None) -> Tensor:
        """Returns the log constant that each component's potential misses.

        A normalized component adds zero. The others are known only up to a
        constant, which a mixture would otherwise add to their weights (issue
        #2135). A component that cannot estimate its own constant gets it estimated
        by importance sampling from the prior. The estimates are cached for the
        bound observation and `num_normalization_samples`, one entry per component,
        so a later call that needs other components reuses them.

        Args:
            estimate_for: One flag per component. A `False` component adds zero and
                is not estimated here, but a cached estimate of it is kept for later
                calls. Defaults to estimating every component.

        A component that reports `None` without a prior counts as normalized, because
        the ensemble has nothing to estimate from.

        Raises:
            ValueError: If a constant must be estimated by importance sampling, but
                the ensemble has no bound observation.
            ValueError: If an estimate is not finite, e.g. because all prior draws
                miss a component's support. The estimate is not cached then.

        Returns:
            One log normalizing constant per component, or one per observation for a
            component that pairs `theta` with several observations.
        """
        num_components = len(self.potential_fns)
        if estimate_for is None:
            estimate_for = (True,) * num_components
        else:
            estimate_for = tuple(bool(needed) for needed in estimate_for)
            if len(estimate_for) != num_components:
                raise ValueError(
                    f"`estimate_for` has {len(estimate_for)} entries, but the "
                    f"ensemble potential has {num_components} components."
                )

        x_o = self.return_x_o()
        key = (self.num_normalization_samples, self._normalization_iid)
        cached = None
        if x_o is not None:
            cached = NeuralPosterior._cached_value(self._log_normalizer_cache, x_o, key)
        estimates = [None] * num_components if cached is None else list(cached)

        for index, potential in enumerate(self.potential_fns):
            if not estimate_for[index] or estimates[index] is not None:
                continue
            constant = potential.log_normalization_constant(
                self.num_normalization_samples
            )
            if constant is None:
                if self.prior is None:
                    continue
                if x_o is None:
                    raise ValueError(
                        "Cannot estimate the normalizing constants of the "
                        "ensemble components without an observation bound with "
                        "`bind()`."
                    )
                constant = _estimate_log_normalization_constant(
                    potential, self.prior, self.num_normalization_samples
                )
            estimates[index] = constant

        zero = torch.zeros((), device=self.device)
        constants = [
            estimate if needed and estimate is not None else zero
            for estimate, needed in zip(estimates, estimate_for, strict=True)
        ]
        num_observations = max(
            torch.atleast_1d(constant).numel() for constant in constants
        )
        normalizers = torch.stack([
            torch.atleast_1d(constant).to(self.device).expand(num_observations)
            for constant in constants
        ])
        if num_observations == 1:
            normalizers = normalizers.squeeze(1)
        if not torch.isfinite(normalizers).all():
            bad = torch.nonzero(~torch.isfinite(normalizers)).flatten().tolist()
            raise ValueError(
                "Could not estimate a finite log normalizing constant for ensemble "
                f"component(s) {bad}. All importance samples from the prior may miss "
                "the component's support. Increase `num_normalization_samples`, or "
                "make the component's potential normalized."
            )
        if x_o is not None:
            self._log_normalizer_cache = (x_o.clone(), key, estimates)
        return normalizers

    def component_log_probs(
        self, theta: Tensor, track_gradients: Optional[bool] = None
    ) -> Tensor:
        """Return the normalized log-probability of each component at `theta`.

        Args:
            theta: The parameter set at which to evaluate the components.
            track_gradients: Whether to track the gradients. `None` keeps the
                caller's grad mode.

        Returns:
            One row of log-probabilities per component.
        """
        track_gradients = resolve_track_gradients(track_gradients)
        with torch.set_grad_enabled(track_gradients):
            theta = ensure_theta_batched(torch.as_tensor(theta))
            theta = theta.to(self.device)
            log_probs = [
                fn(theta, track_gradients=track_gradients) for fn in self.potential_fns
            ]
            log_probs = torch.vstack(log_probs)
            return log_probs - self.log_normalizers().reshape(log_probs.shape[0], -1)

    def __call__(self, theta: Tensor, track_gradients: Optional[bool] = None) -> Tensor:
        r"""Returns the potential for posterior-based methods.

        Args:
            theta: The parameter set at which to evaluate the potential function.
            track_gradients: Whether to track the gradients. `None` keeps the
                caller's grad mode.

        Returns:
            The potential.
        """
        track_gradients = resolve_track_gradients(track_gradients)
        with torch.set_grad_enabled(track_gradients):
            log_probs = self.component_log_probs(theta, track_gradients=track_gradients)
            log_weights = torch.log(self._weights.reshape(-1)).reshape(
                (-1,) + (1,) * (log_probs.ndim - 1)
            )
            return torch.logsumexp(log_weights + log_probs, dim=0)
