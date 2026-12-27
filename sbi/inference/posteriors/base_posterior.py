# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from abc import abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, Hashable, Optional, Self, Tuple, Union
from warnings import warn

import torch
import torch.distributions.transforms as torch_tf
from torch import Tensor
from torch.distributions import Distribution

from sbi.inference.potentials.base_potential import (
    BasePotential,
    CustomPotential,
    CustomPotentialWrapper,
)
from sbi.sbi_types import Array, Shape, TorchTransform
from sbi.utils.sbiutils import (
    _apply_to_transform,
    _stacklevel_to_caller,
    gradient_ascent,
    has_prior_restriction,
    load_with_version,
    nan_tolerant_input_net,
    prior_support_is_bounded,
    save_with_version,
)
from sbi.utils.torchutils import (
    assert_all_finite,
    canonical_device,
    ensure_theta_batched,
    infer_tensor_device,
    move_tensors,
    process_device,
)
from sbi.utils.user_input_checks import process_x
from sbi.utils.user_input_checks_utils import copy_distribution_to_device


class NeuralPosterior:
    r"""Posterior :math:`p(\theta|x)` with `log_prob()` and `sample()` methods.

    All inference methods in sbi train a neural network which is then used to obtain
    the posterior distribution. The `NeuralPosterior` class wraps the trained network
    such that one can directly evaluate the (unnormalized) log probability and draw
    samples from the posterior.
    """

    # Deprecated, removed in sbi 0.29: the default `x` was taken from a bound potential.
    _x_from_potential = False

    def __init__(
        self,
        potential_fn: Union[BasePotential, CustomPotential],
        theta_transform: Optional[TorchTransform] = None,
        device: Optional[Union[str, torch.device]] = None,
    ):
        """
        Args:
            potential_fn: The potential function from which to draw samples. Must be a
                `BasePotential` or a `Callable` which takes `theta` and `x_o` as inputs.
            theta_transform: Transformation that will be applied during sampling.
                Allows to perform, e.g. MCMC in unconstrained space.
            device: Training device, e.g., "cpu", "cuda" or "cuda:0". If None,
                `potential_fn.device` is used.
        """
        # Wrap custom potential functions to adhere to the `BasePotential` interface.
        if not isinstance(potential_fn, BasePotential):
            potential_device = "cpu" if device is None else device
            potential_fn = CustomPotentialWrapper(
                potential_fn, prior=None, device=potential_device
            )

        self._device = process_device(potential_fn.device if device is None else device)

        self.potential_fn = potential_fn

        if theta_transform is None:
            self.theta_transform = torch_tf.IndependentTransform(
                torch_tf.identity_transform, reinterpreted_batch_ndims=1
            )
        else:
            self.theta_transform = theta_transform

        self._map = None
        self._leakage_cache: Optional[Tuple[Tensor, Hashable, Any]] = None
        self._purpose = ""

        x_o = self.potential_fn.return_x_o()
        if x_o is not None:
            self._assert_finite_x(x_o)
        self._x = x_o
        self._x_from_potential = x_o is not None

    def _assert_finite_x(self, x: Tensor) -> None:
        """Raise if `x` contains Inf, or NaN that the net embedding `x` does not
        accept (e.g., a NaN-padding-aware `PermutationInvariantEmbedding`)."""
        x = torch.as_tensor(x)
        net = nan_tolerant_input_net(self.potential_fn.x_embedding_net)
        assert_all_finite(x, "Observed data x_o", allow_nan=net is not None)
        validate_nan_input = getattr(net, "validate_nan_input", None)
        if validate_nan_input is not None and torch.isnan(x).any():
            validate_nan_input(x)

    def to(self, device: Union[str, torch.device]) -> Self:
        """Move the posterior to `device` in place and keep its state.

        Moves the potential (with the estimator and the prior), the parameter
        transform, the default `x`, the cached MAP and the leakage correction cache.
        It moves copies of the prior and of a proposal that is a `Distribution`, so the
        objects that were passed to sbi stay on their device. The estimator moves in
        place, also for other posteriors that hold the same potential.

        A prior or proposal that is the potential's prior keeps pointing to it, and a
        proposal that is a posterior moves with its own `to()`. A proposal that is
        neither a posterior nor a torch `Distribution` is left as it is. Subclasses
        with more state extend this method.

        Args:
            device: Device to move the posterior to, e.g. `"cpu"` or `"cuda"`.

        Returns:
            The posterior itself.
        """
        device = process_device(device)
        shared_prior = getattr(self.potential_fn, "prior", None)
        self.potential_fn.to(device)  # type: ignore[union-attr]
        # Attributes that hold one object keep holding one object.
        moved = {id(shared_prior): getattr(self.potential_fn, "prior", None)}
        for attr in ("prior", "_prior", "proposal"):
            value = getattr(self, attr, None)
            if value is None:
                continue
            if id(value) not in moved:
                if isinstance(value, NeuralPosterior):
                    moved[id(value)] = value.to(device)
                elif isinstance(value, Distribution):
                    moved[id(value)] = copy_distribution_to_device(value, device)
                else:
                    continue
            setattr(self, attr, moved[id(value)])

        if self.theta_transform is not None:
            _apply_to_transform(self.theta_transform, lambda t: t.to(device))
        self._x, self._map, self._leakage_cache = move_tensors(
            (self._x, self._map, self._leakage_cache), device
        )

        self._device = device
        self.device = device
        return self

    def potential(
        self, theta: Tensor, x: Optional[Tensor] = None, track_gradients: bool = False
    ) -> Tensor:
        r"""Evaluates $\theta$ under the potential that is used to sample the posterior.

        The potential is the unnormalized log-probability of $\theta$ under the
        posterior.

        Args:
            theta: Parameters $\theta$, each evaluated given all of `x`.
            x: Observation. If None, the default `x`. Several observations, of shape
                `(num_observations, *x_event_shape)`, are combined as iid trials;
                posteriors that take one observation (e.g. direct) raise.
            track_gradients: Whether the returned tensor supports tracking gradients.
                This can be helpful for e.g. sensitivity analysis, but increases memory
                consumption.
        """
        self.potential_fn = self._bind_iid(self._x_else_default_x(x))

        theta = self._theta_batched(theta)
        return self.potential_fn(
            theta.to(self._device), track_gradients=track_gradients
        )

    @abstractmethod
    def sample(
        self,
        sample_shape: Shape = torch.Size(),
        x: Optional[Tensor] = None,
        show_progress_bars: bool = True,
        **kwargs: Any,
    ) -> Tensor:
        r"""Draw samples from the approximate posterior distribution $p(\theta|x)$.

        Args:
            sample_shape: Shape of samples to draw.
            x: Conditioning observation $x_o$. If not provided, uses the default
                `x` set via `.set_default_x()`.
            show_progress_bars: Whether to show a progress bar during sampling.
            **kwargs: Additional keyword arguments passed to the specific
                posterior's sampling method. See the docstring of the specific
                posterior class for available options.

        Returns:
            Samples from the posterior with shape `(*sample_shape, *theta_shape)`.
        """
        pass

    @abstractmethod
    def sample_batched(
        self,
        sample_shape: Shape,
        x: Tensor,
        show_progress_bars: bool = True,
        **kwargs: Any,
    ) -> Tensor:
        r"""Draw samples from the posteriors for a batch of different xs.

        Given a batch of observations `[x_1, ..., x_B]`, this method samples from
        posteriors $p(\theta|x_1), \ldots, p(\theta|x_B)$ in a vectorized manner.

        Args:
            sample_shape: Shape of samples to draw for each observation.
            x: Batch of observations with shape `(batch_dim, *event_shape_x)`.
            show_progress_bars: Whether to show a progress bar during sampling.
            **kwargs: Additional keyword arguments passed to the specific
                posterior's sampling method.

        Returns:
            Samples with shape `(*sample_shape, batch_dim, *theta_shape)`.
        """
        pass

    def _log_prob_is_normalized(self, num_observations: int) -> bool:
        """Whether `log_prob()` is a normalized density of the parameters.

        A weighted mixture of posteriors (`EnsemblePosterior`) needs normalized
        components. Posteriors that know their density only up to a constant, e.g.
        MCMC and rejection posteriors, return False (default).

        Args:
            num_observations: Number of observations in `x`. Some posteriors are
                normalized for one observation, but not for several iid ones.
        """
        return False

    @property
    def default_x(self) -> Optional[Tensor]:
        """Return default x used by `.sample(), .log_prob` as conditioning context."""
        # Can warn, so read it once per call.
        if self._x_from_potential:
            warn(
                "This posterior has no default `x`, so it uses the `x` bound to its "
                "potential (by `bind()` or by an earlier posterior call). sbi 0.29 "
                "removes this fallback: call `set_default_x(x)` or pass `x` to "
                "`sample()`.",
                FutureWarning,
                stacklevel=_stacklevel_to_caller(),
            )
        return self._x

    @default_x.setter
    def default_x(self, x: Tensor) -> None:
        """See `set_default_x`."""
        self.set_default_x(x)

    def set_default_x(self, x: Tensor) -> "NeuralPosterior":
        """Set new default x for `.sample(), .log_prob` to use as conditioning context.

        Reset the MAP stored for the old default x if applicable.

        This is a pure convenience to avoid having to repeatedly specify `x` in calls to
        `.sample()` and `.log_prob()` - only $\theta$ needs to be passed. The posterior
        binds its potential to this `x` (with `potential_fn.bind()`) at each call.

        This convenience is particularly useful when the posterior is focused, i.e.
        has been trained over multiple rounds to be accurate in the vicinity of a
        particular `x=x_o` (you can check if your posterior object is focused by
        printing it).

        NOTE: this method is chainable, i.e. will return the NeuralPosterior object so
        that calls like `posterior.set_default_x(my_x).sample((1000,))` are possible.

        Several observations, of shape `(num_observations, *x_event_shape)`, are iid
        trials (see the how-to guide on iid observations).

        Args:
            x: The default observation to set for the posterior $p(\theta|x)$.
        Returns:
            `NeuralPosterior` that will use a default `x` when not explicitly passed.
        """
        self._x = self._process_x(x)
        self._x_from_potential = False
        self._map = None
        return self

    def _process_x(self, x: Optional[Array]) -> Tensor:
        """Return `x` with shape `(num_observations, *x_event_shape)` on the device.

        Raises if `x` does not match the shape of one observation of the potential,
        or holds NaN or Inf values that the net embedding `x` does not accept.
        """
        if x is None:
            raise ValueError("x is None. Pass an observation.")
        x = process_x(x, x_event_shape=self._x_event_shape)
        self._assert_finite_x(x)
        return x.to(self._device)

    @property
    def _x_event_shape(self) -> Optional[torch.Size]:
        """Shape of one observation, or None if the potential does not declare it."""
        return self.potential_fn.x_event_shape

    @property
    def _one_observation_hint(self) -> Optional[str]:
        """What to do instead, if this posterior takes exactly one observation `x`.

        `None` (default) means the posterior combines several observations as iid
        trials. A posterior that evaluates its estimator directly cannot, and
        returns the alternatives for the error message.
        """
        return None

    def _check_num_observations(self, num_observations: int) -> None:
        """Raise if this posterior takes one observation and gets several."""
        hint = self._one_observation_hint
        if hint is not None:
            _require_one_observation(num_observations, type(self).__name__, hint)

    def _check_x(self, x: Tensor, **kwargs: Any) -> None:
        """Raise if this posterior cannot answer for the processed `x`.

        The default accepts any `x`. Posteriors with further conditions on `x` override
        it. `kwargs` holds the options of `sample()`.
        """

    def _bind_iid(
        self, x: Tensor, check_num_observations: bool = True
    ) -> BasePotential:
        """Return the potential bound to `x`, with its observations as iid trials.

        Warns if the potential marks iid trials as possibly unintended (NPE).

        Args:
            x: Observations, of shape `(num_observations, *x_event_shape)`.
            check_num_observations: Whether to raise if this posterior takes one
                observation and `x` holds several. VI `train()` skips the check,
                because the single-x q it fits combines observations.
        """
        bound = self.potential_fn.bind(x, x_is_iid=True)
        num_observations = bound.x_o.shape[0]
        if check_num_observations:
            self._check_num_observations(num_observations)
        if num_observations > 1 and bound.warns_on_implicit_iid:
            # One location for all callers: Python's default filter shows it once.
            warn(
                f"x holds {num_observations} observations, which are combined as iid "
                "trials of one parameter set. For a separate posterior of each "
                "observation, pass one observation at a time, or use "
                "`sample_batched()` of a posterior that supports it (e.g. direct "
                "or MCMC). With many observations, the product amplifies errors in "
                "the tails of the NPE posteriors; prefer NLE or NRE, or train NPE "
                "with a permutation-invariant embedding net on sets of trials.",
                stacklevel=1,
            )
        return bound

    def _resolve_x(self) -> Optional[Tensor]:
        """Return the `x` that methods use when they get none: the default `x`."""
        return self.default_x

    def _theta_batched(self, theta: Array) -> Tensor:
        """Return `theta` as a tensor with a batch dimension.

        Args:
            theta: Parameters.

        Raises:
            ValueError: If the last axis of `theta` does not hold one value per
                parameter of the prior.
        """
        theta = torch.as_tensor(theta)
        if theta.dim() == 0:
            theta = theta.reshape(1)
        prior = self._theta_prior
        if isinstance(prior, Distribution):
            # A prior of one parameter can have batch and event shape `()` or `(1,)`.
            num_parameters = (prior.batch_shape + prior.event_shape).numel()
            if theta.shape[-1] != num_parameters:
                raise ValueError(
                    f"theta has shape {tuple(theta.shape)}, but the prior has "
                    f"{num_parameters} parameter(s): the last axis of theta must "
                    f"have size {num_parameters}."
                )
        return ensure_theta_batched(theta)

    @property
    def _theta_prior(self) -> Optional[Distribution]:
        """The prior that `_theta_batched` checks the width of theta against."""
        return getattr(self.potential_fn, "prior", None)

    def _x_else_default_x(self, x: Optional[Array]) -> Tensor:
        if x is not None:
            # New x, reset posterior sampler.
            self._posterior_sampler = None
            return self._process_x(x)
        implicit_x = self._resolve_x()
        if implicit_x is None:
            raise ValueError(
                "Context `x` needed when a default has not been set. "
                "If you'd like to have a default, use the `.set_default_x()` method."
            )
        return implicit_x

    def _cached_leakage_factor(
        self,
        x: Tensor,
        key: Hashable,
        prior: Any,
        count_fn: Callable[[], Tuple[Tensor, Tensor]],
        hint: str,
        force_update: bool = False,
        use_cache: bool = True,
    ) -> Tensor:
        """Return the leakage correction factor for `x`, from saved or new counts.

        The factor is the share of the draws of `count_fn` inside the prior support,
        or 1 if the prior supports the whole parameter space. The counts are saved
        for the last `x` and `key`, unless `use_cache=False`.
        """
        restricted = has_prior_restriction(prior)
        if prior_support_is_bounded(prior) is False and not restricted:
            return torch.ones((), device=self._device)
        counts = None
        if use_cache and not force_update:
            counts = self._cached_value(self._leakage_cache, x, key)
        if counts is None:
            counts = count_fn()
            if use_cache:
                self._leakage_cache = (x.detach().clone(), key, counts)
        return _support_mass(*counts, hint).to(self._device)

    @staticmethod
    def _cached_value(
        cache: Optional[Tuple[Tensor, Hashable, Any]], x: Tensor, key: Hashable
    ) -> Any:
        """Return the value of an `(x, key, value)` cache for these arguments.

        `key` holds the settings of the estimate, e.g. its number of samples. `x`
        matches on any device and with NaN entries. Returns None on a miss.
        """
        if cache is None:
            return None
        cached_x, cached_key, value = cache
        if cached_key != key or cached_x.shape != x.shape:
            return None
        same_x = torch.allclose(
            cached_x, x.to(cached_x.device), rtol=0, atol=0, equal_nan=True
        )
        return value if same_x else None

    def _map_inits(
        self,
        init_method: Union[str, Tensor],
        num_init_samples: int,
        x: Optional[Tensor] = None,
        show_progress_bars: bool = False,
    ) -> Tensor:
        """Returns the starting points of the MAP optimization.

        Args:
            init_method: `posterior`, `proposal` or a tensor of starting points, see
                `map()` of the child classes.
            num_init_samples: Number of samples to draw for a string `init_method`.
            x: Observation for `posterior` samples. If None, the default `x`.
            show_progress_bars: Whether to show a progress bar while sampling.
        """
        has_proposal = getattr(self, "proposal", None) is not None
        if init_method == "posterior":
            return self.sample(
                (num_init_samples,), x=x, show_progress_bars=show_progress_bars
            )
        elif init_method == "proposal":
            if not has_proposal:
                raise ValueError(
                    f"init_method='proposal' is not available for "
                    f"{type(self).__name__}, which has no proposal distribution. "
                    "Use 'posterior', or pass initial locations as a tensor "
                    "(for example prior samples)."
                )
            return self.proposal.sample((num_init_samples,))
        elif isinstance(init_method, Tensor):
            return init_method.to(self._device)
        valid = "'posterior', 'proposal'" if has_proposal else "'posterior'"
        raise ValueError(
            f"Invalid init_method '{init_method}'. Use {valid}, or pass "
            "initial locations as a tensor (for example prior samples)."
        )

    def _calculate_map(
        self,
        num_iter: int = 1_000,
        num_to_optimize: int = 100,
        learning_rate: float = 0.01,
        init_method: Union[str, Tensor] = "posterior",
        num_init_samples: int = 1_000,
        save_best_every: int = 10,
        show_progress_bars: bool = False,
    ) -> Tensor:
        """Calculates the maximum-a-posteriori estimate (MAP).
        See `map()` method of child classes for docstring.
        """
        inits = self._map_inits(
            init_method, num_init_samples, show_progress_bars=show_progress_bars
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
        force_update: bool = False,
    ) -> Tensor:
        r"""Returns the maximum-a-posteriori estimate (MAP).

        The MAP is obtained by running gradient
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
            num_to_optimize: From the drawn `num_init_samples`, use the
                `num_to_optimize` with highest log-probability as the initial points
                for the optimization.
            learning_rate: Learning rate of the optimizer.
            init_method: How to select the starting parameters for the optimization. If
                it is a string, it can be `posterior` or, for posteriors that
                have a proposal, `proposal`, which samples the respective
                distribution `num_init_samples` times. If it is a tensor, the tensor
                is used as the initial locations, so prior-based initialization can
                be done by passing prior samples.
            num_init_samples: Draw this number of samples from the posterior and
                evaluate the log-probability of all of them.
            save_best_every: The best log-probability is computed, saved in the
                `map`-attribute, and printed every `save_best_every`-th iteration.
                Computing the best log-probability creates a significant overhead
                (thus, the default is `10`.)
            show_progress_bars: Whether to show a progressbar during sampling from
                the posterior.
            force_update: Whether to re-calculate the MAP when x is unchanged and
                have a cached value.
        Returns:
            The MAP estimate.
        """
        if x is not None:
            raise ValueError(
                "Passing `x` to `.map()` is no longer supported. "
                "Use `.set_default_x()` to set `x`, and then run `.map()`."
            )

        x_o = self._x_else_default_x(None)
        if self._map is None or force_update:
            self.potential_fn = self._bind_iid(x_o)
            self._map = self._calculate_map(
                num_iter=num_iter,
                num_to_optimize=num_to_optimize,
                learning_rate=learning_rate,
                init_method=init_method,
                num_init_samples=num_init_samples,
                save_best_every=save_best_every,
                show_progress_bars=show_progress_bars,
            )
        return self._map

    def __repr__(self):
        desc = f"""{self.__class__.__name__} sampler for potential_fn=<{
            self.potential_fn.__class__.__name__
        }>"""
        return desc

    def __str__(self):
        desc = f"Posterior p(θ|x) of type {self.__class__.__name__}. {self._purpose}"
        return desc

    def save(self, filename: Union[str, Path]) -> None:
        """Save the posterior to a file. Load it with `load()`.

        Args:
            filename: Path to the file.
        """
        save_with_version(self, filename)

    @classmethod
    def load(
        cls,
        filename: Union[str, Path],
        map_location: Optional[Union[str, torch.device]] = None,
    ) -> Self:
        """Load a posterior saved with `save()`.

        The file is unpickled, which can execute arbitrary code. Only load trusted
        files.

        Args:
            filename: Path to the file.
            map_location: Device to load the posterior on, e.g. `"cpu"` for a
                posterior saved on a GPU. By default, the device it was saved on.

        Returns:
            The loaded posterior.
        """
        return load_with_version(filename, cls, map_location)

    def __getstate__(self) -> Dict:
        """Returns the state of the object that is supposed to be pickled.

        Returns:
            Dictionary containing the state.
        """
        return self.__dict__

    def __setstate__(self, state_dict: Dict):
        """Sets the state when being loaded from pickle.

        `torch.load(..., map_location=...)` remaps the tensors but not the stored device
        strings. If the restored tensors live on another device than `_device` claims,
        the posterior is moved there with `to()`, which updates the device strings of
        the posterior, its potential and its prior.

        Args:
            state_dict: State to be restored.
        """
        # Posteriors pickled by older sbi versions can miss this key, or save it
        # without the number of samples.
        if len(state_dict.get("_leakage_cache") or ()) != 3:
            state_dict["_leakage_cache"] = None
        self.__dict__ = state_dict

        actual_device = infer_tensor_device(self)
        if actual_device is None or canonical_device(actual_device) == canonical_device(
            self._device
        ):
            return
        self.to(actual_device)


# Explains the low-acceptance warning of rejection sampling within the prior support.
_LEAKAGE_HINT = (
    "A low acceptance rate means that most of the posterior estimate lies outside "
    "the prior bounds (leakage)."
)


def _support_mass(num_accepted: Tensor, num_drawn: Tensor, hint: str) -> Tensor:
    """Return the share of draws inside the prior support, one per observation.

    Warns for observations with less than 1% of their draws inside, and gives the
    bound for those without any draw inside, whose mass is then 0.
    """
    mass = num_accepted.float() / num_drawn.float()
    low, empty = mass < 0.01, num_accepted == 0
    if low.any():
        message = (
            f"{int(low.sum())} of {low.numel()} observation(s) have less than 1% of "
            f"their posterior draws inside the prior support. {hint}"
        )
        if empty.any():
            num_draws = int(num_drawn[empty].min())
            # Rule of three: with 0 hits in n draws, 3 / n is the 95% upper bound.
            message += (
                f" {int(empty.sum())} have none in {num_draws} draws: their mass is "
                f"below about {3 / num_draws:.1e}, and `log_prob()` returns NaN "
                "inside the support. Raise `max_num_draws` in "
                "`leakage_correction_params` to resolve a smaller mass."
            )
        warn(message, stacklevel=5)
    return mass


def _normalize_by_support_mass(log_prob: Tensor, mass: Tensor) -> Tensor:
    """Divide a density that is -inf outside the prior support by its mass inside.

    Where the mass is 0, the result is NaN inside the support and stays -inf
    outside, instead of +inf and NaN from dividing by 0.
    """
    undefined = log_prob.masked_fill(log_prob > float("-inf"), float("nan"))
    return torch.where(mass > 0, log_prob - mass.log(), undefined)


_ONE_AT_A_TIME = (
    "For a separate posterior of each observation, pass one observation at a time"
)
_IID_SAMPLERS = (
    "`sample_with='mcmc'`, `'importance'`, `'rejection'` or `'vi'` (trained with "
    "`train()`)"
)


def _require_one_observation(num_observations: int, subject: str, hint: str) -> None:
    """Raise a ValueError if `subject`, which takes one observation, gets another
    number of observations.

    Args:
        num_observations: Number of observations in `x`.
        subject: What takes one observation, e.g. a posterior class or a method.
        hint: What to do instead.
    """
    if num_observations != 1:
        raise ValueError(
            f"{subject} takes one observation, but x holds {num_observations}. {hint}"
        )
