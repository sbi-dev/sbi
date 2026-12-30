# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>
import inspect
import warnings
from collections.abc import Mapping
from functools import partial
from math import ceil
from typing import Any, Callable, Dict, Literal, Optional, Self, Union
from warnings import warn

import torch
import torch.distributions.transforms as torch_tf
from joblib import Parallel, delayed
from torch import Tensor
from torch import multiprocessing as mp

from sbi.inference.posteriors.base_posterior import NeuralPosterior
from sbi.inference.potentials.base_potential import BasePotential
from sbi.samplers.mcmc import (
    IterateParameters,
    SliceSamplerSerial,
    SliceSamplerVectorized,
    proposal_init,
    resample_given_potential_fn,
    sir_init,
)
from sbi.samplers.mcmc.slice_numpy import validate_bracket_arguments
from sbi.sbi_types import Proposal, Shape, TorchTransform
from sbi.utils import mcmc_transform
from sbi.utils.pbar import progress_disabled, sampling_desc, tqdm
from sbi.utils.potentialutils import pyro_potential_wrapper, transformed_potential
from sbi.utils.torchutils import (
    tensor2numpy,
)
from sbi.utils.typechecks import validate_target_accept

_SLICE_NP_METHODS = ("slice_np", "slice_np_vectorized")
# Keyword arguments of the numpy slice samplers that `method_parameters` may set.
_SLICE_NP_PARAMETERS = ("init_width", "max_width", "tuning")
# Backend arguments that `method_parameters` must not set, because `MCMCPosterior`
# sets them itself or they only act together with a Pyro or PyMC model.
_PYRO_RESERVED = ("model", "potential_fn", "transforms", "init_strategy")
_PYMC_RESERVED = ("vars", "model", "initial_point", "logp_dlogp_func")
_RESERVED_METHOD_PARAMETERS = dict(
    hmc_pyro=_PYRO_RESERVED,
    nuts_pyro=_PYRO_RESERVED,
    slice_pymc=_PYMC_RESERVED,
    hmc_pymc=_PYMC_RESERVED,
    nuts_pymc=_PYMC_RESERVED,
)


class MCMCPosterior(NeuralPosterior):
    r"""Provides MCMC to sample from the posterior.

    SNLE or SNRE train neural networks to approximate the likelihood(-ratios).
    `MCMCPosterior` allows to sample from the posterior with MCMC.
    """

    def __init__(
        self,
        potential_fn: Union[Callable, BasePotential],
        proposal: Proposal,
        theta_transform: Optional[TorchTransform] = None,
        method: Literal[
            "slice_np",
            "slice_np_vectorized",
            "hmc_pyro",
            "nuts_pyro",
            "slice_pymc",
            "hmc_pymc",
            "nuts_pymc",
        ] = "slice_np_vectorized",
        thin: int = -1,
        warmup_steps: int = 200,
        num_chains: int = 20,
        init_strategy: Literal["proposal", "sir", "resample"] = "resample",
        init_strategy_parameters: Optional[Dict[str, Any]] = None,
        num_workers: int = 1,
        mp_context: Literal["fork", "spawn"] = "spawn",
        device: Optional[Union[str, torch.device]] = None,
        *,
        target_accept: Optional[float] = None,
        method_parameters: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            potential_fn: The potential function from which to draw samples. Must be a
                `BasePotential` or a `Callable` which takes `theta` and `x_o` as inputs.
            proposal: Proposal distribution that is used to initialize the MCMC chain.
            theta_transform: Transformation that will be applied during sampling.
                Allows to perform MCMC in unconstrained space.
            method: Method used for MCMC sampling, one of `slice_np`,
                `slice_np_vectorized`, `hmc_pyro`, `nuts_pyro`, `slice_pymc`,
                `hmc_pymc`, `nuts_pymc`. `slice_np` is a custom
                numpy implementation of slice sampling. `slice_np_vectorized` is
                identical to `slice_np`, but if `num_chains>1`, the chains are
                vectorized for `slice_np_vectorized` whereas they are run sequentially
                for `slice_np`. The samplers ending on `_pyro` are using Pyro, and
                likewise the samplers ending on `_pymc` are using PyMC.
            thin: The thinning factor for the chain, default 1 (no thinning).
            warmup_steps: The initial number of samples to discard.
            num_chains: The number of chains. Should generally be at most
                `num_workers - 1`.
            init_strategy: The initialisation strategy for chains; `proposal` will draw
                init locations from `proposal`, whereas `sir` will use Sequential-
                Importance-Resampling (SIR). SIR initially samples
                `num_candidate_samples` from the `proposal`, evaluates all of
                them under the `potential_fn` and `proposal`, and then resamples the
                initial locations with weights proportional to `exp(potential_fn -
                proposal.log_prob`. `resample` is the same as `sir` but
                uses `exp(potential_fn)` as weights.
            init_strategy_parameters: Dictionary of keyword arguments passed to the
                init strategy, e.g., for `init_strategy=sir` this could be
                `num_candidate_samples`, i.e., the number of candidates to find init
                locations (internal default is `10000`), or `device`.
            num_workers: number of cpu cores used to parallelize mcmc
            mp_context: Multiprocessing start method, either `"fork"` or `"spawn"`
                (default), used by Pyro and PyMC samplers. `"fork"` can be significantly
                faster than `"spawn"` but is only supported on POSIX-based systems
                (e.g. Linux and macOS, not Windows).
            device: Training device, e.g., "cpu", "cuda" or "cuda:0". If None,
                `potential_fn.device` is used.
            target_accept: Target acceptance probability used only by the PyMC
                samplers `hmc_pymc` and `nuts_pymc`; it is ignored by `slice_pymc`,
                the Pyro samplers (`hmc_pyro`, `nuts_pyro`) and the numpy slice
                samplers. If `None`, `hmc_pymc` uses `0.9` and `nuts_pymc` keeps
                PyMC's backend default. See `MCMCPosteriorParameters` for details.
            method_parameters: Keyword arguments for the sampler backend of
                `method`, under the backend's own names:

                - `slice_np`, `slice_np_vectorized` (`SliceSamplerSerial`,
                  `SliceSamplerVectorized`): `init_width` (default 0.01),
                  `max_width` (default inf) and `tuning` (default 50).
                - `hmc_pyro`, `nuts_pyro` (Pyro `HMC`, `NUTS` kernels): e.g.
                  `step_size`, `target_accept_prob`, `max_tree_depth`.
                - `slice_pymc`, `hmc_pymc`, `nuts_pymc` (PyMC `Slice`,
                  `HamiltonianMC`, `NUTS` steps): e.g. `w`, `path_length`,
                  `max_treedepth`.

                The numpy slice samplers accept only the keys listed; `max_width`
                is the maximum total bracket width in the transformed
                (unconstrained) space. A finite value bounds the stepping-out on
                heavy-tailed or flat potentials as in Neal (2003), so sampling
                stays unbiased. Pyro and PyMC keys are forwarded unchanged; an
                invalid one fails when the sampler is built. Arguments that
                `MCMCPosterior` sets itself are rejected: `potential_fn`, `model`
                and `target_accept` (use the argument above) right away, others
                such as `num_chains` when the sampler is built. The options
                belong to `method`: `sample()` with another method does not use
                them (except between `slice_np` and `slice_np_vectorized`), and
                `set_mcmc_method()` switches method and options together.
        """
        thin = _process_thin_default(thin)

        super().__init__(
            potential_fn,
            theta_transform=theta_transform,
            device=device,
        )

        self.proposal = proposal
        self.method = method
        self.thin = thin
        self.warmup_steps = warmup_steps
        self.num_chains = num_chains
        self.init_strategy = init_strategy
        self.init_strategy_parameters = init_strategy_parameters or {}
        self.num_workers = num_workers
        self.mp_context = mp_context
        validate_target_accept(target_accept)
        self.target_accept = target_accept
        method_parameters = {} if method_parameters is None else method_parameters
        _check_method_parameters(method, method_parameters)
        self.method_parameters = dict(method_parameters)
        self._posterior_sampler = None
        self._mcmc_init_params: Optional[Tensor] = None

        # Hardcode parameter name to reduce clutter kwargs.
        self.param_name = "theta"

        self.potential_ = self._prepare_potential(method)

        self._purpose = (
            "It provides MCMC to .sample() from the posterior and "
            "can evaluate the _unnormalized_ posterior density with .potential()."
        )

    def to(self, device: Union[str, torch.device]) -> Self:
        """Move the posterior to `device` in place, see `NeuralPosterior.to()`.

        The chain states stored for `init_strategy="latest_sample"` move as well. The
        sampler of the last run stays for its diagnostics; `sample()` builds a new one.

        Args:
            device: Device to move the posterior to.

        Returns:
            The posterior itself.
        """
        super().to(device)
        init_params = getattr(self, "_mcmc_init_params", None)
        if init_params is not None:
            self._mcmc_init_params = init_params.to(self._device)
        self.potential_ = self._prepare_potential(self.method)
        return self

    @property
    def mcmc_method(self) -> str:
        """Returns MCMC method."""
        return self.method

    @mcmc_method.setter
    def mcmc_method(self, method: str) -> None:
        """See `set_mcmc_method`."""
        self.set_mcmc_method(method)

    @property
    def posterior_sampler(self):
        """Returns sampler created by `sample`."""
        return self._posterior_sampler

    def set_mcmc_method(
        self, method: str, method_parameters: Optional[Dict[str, Any]] = None
    ) -> "MCMCPosterior":
        """Sets sampling method for MCMC and returns `MCMCPosterior`.

        Args:
            method: Method to use.
            method_parameters: Keyword arguments for the sampler backend of
                `method`, see `__init__`. If `None`, the stored ones are kept when
                `method` uses the same sampler (`slice_np` and
                `slice_np_vectorized` count as the same), and cleared otherwise.

        Returns:
            `MCMCPosterior` for chainable calls.

        Raises:
            NotImplementedError: If `method` is not an MCMC method of sbi.
        """
        potential = self._prepare_potential(method)
        method_parameters = self._resolve_method_parameters(method, method_parameters)
        self.potential_ = potential
        self.method = method
        self.method_parameters = method_parameters
        return self

    def log_prob(
        self, theta: Tensor, x: Optional[Tensor] = None, track_gradients: bool = False
    ) -> Tensor:
        r"""Returns the log-probability of theta under the posterior.

        Args:
            theta: Parameters $\theta$.
            x: Observation. If not provided, uses the default `x`. Several
                observations are combined as iid trials.
            track_gradients: Whether the returned tensor supports tracking gradients.
                This can be helpful for e.g. sensitivity analysis, but increases memory
                consumption.

        Returns:
            `len($\theta$)`-shaped log-probability.
        """
        warn(
            f"`{type(self).__name__}.log_prob()` is deprecated and will be removed in "
            "sbi v0.29.0, because this posterior can only evaluate the log-probability "
            "up to a normalizing constant. Use `.potential(theta, x)`, which returns "
            "the same values.",
            FutureWarning,
            stacklevel=2,
        )

        return self.potential(theta, x=x, track_gradients=track_gradients)

    def sample(
        self,
        sample_shape: Shape = torch.Size(),
        x: Optional[Tensor] = None,
        method: Optional[str] = None,
        thin: Optional[int] = None,
        warmup_steps: Optional[int] = None,
        num_chains: Optional[int] = None,
        init_strategy: Optional[str] = None,
        init_strategy_parameters: Optional[Dict[str, Any]] = None,
        num_workers: Optional[int] = None,
        mp_context: Optional[str] = None,
        show_progress_bars: bool = True,
        target_accept: Optional[float] = None,
        method_parameters: Optional[Dict[str, Any]] = None,
    ) -> Tensor:
        r"""Draw samples from the approximate posterior distribution $p(\theta|x)$.

        Args:
            sample_shape: Desired shape of samples that are drawn from posterior. If
                sample_shape is multidimensional we simply draw `sample_shape.numel()`
                samples and then reshape into the desired shape.
            x: Conditioning observation $x_o$. If not provided, uses the default `x`
                set via `.set_default_x()`. Several observations are combined as iid
                trials.
            method: MCMC method to use. One of `slice_np`, `slice_np_vectorized`,
                `hmc_pyro`, `nuts_pyro`, `slice_pymc`, `hmc_pymc`, `nuts_pymc`.
                If not provided, uses the method specified at initialization.
            thin: Thinning factor for the chain. If not provided, uses the value
                specified at initialization.
            warmup_steps: Number of warmup steps to discard. If not provided, uses
                the value specified at initialization.
            num_chains: Number of MCMC chains to run. If not provided, uses the
                value specified at initialization.
            init_strategy: Initialization strategy for chains (`proposal`, `sir`,
                or `resample`). If not provided, uses the value specified at
                initialization.
            init_strategy_parameters: Parameters for the initialization strategy.
                If not provided, uses the value specified at initialization.
            num_workers: Number of CPU cores for parallelization. If not provided,
                uses the value specified at initialization.
            mp_context: Multiprocessing context (`fork` or `spawn`). If not provided,
                uses the value specified at initialization.
            show_progress_bars: Whether to show sampling progress monitor.
            target_accept: Target acceptance probability used only by the PyMC
                samplers `hmc_pymc` and `nuts_pymc`; it is ignored by `slice_pymc`,
                the Pyro samplers (`hmc_pyro`, `nuts_pyro`) and the numpy slice
                samplers. If not provided, uses the value specified at initialization.
            method_parameters: Keyword arguments for the sampler backend of
                `method`, see `__init__`. They replace the stored ones for this call;
                `{}` uses the backend defaults. If not provided, uses the stored
                ones when `method` uses the same sampler as the configured method.

        Returns:
            Samples from posterior.
        """

        # Replace arguments that were not passed with their default.
        method = self.method if method is None else method
        method_parameters = self._resolve_method_parameters(method, method_parameters)

        sampler = self._posterior_sampler
        x = self._x_else_default_x(x)
        if torch.Size(sample_shape).numel() == 0:
            self._posterior_sampler = sampler  # No chain runs: keep the last one.
            return self._no_samples(sample_shape)
        self.potential_fn = self._bind_iid(x)
        thin = self.thin if thin is None else thin
        warmup_steps = self.warmup_steps if warmup_steps is None else warmup_steps
        num_chains = self.num_chains if num_chains is None else num_chains
        init_strategy = self.init_strategy if init_strategy is None else init_strategy
        num_workers = self.num_workers if num_workers is None else num_workers
        mp_context = self.mp_context if mp_context is None else mp_context
        if target_accept is None:
            target_accept = self.target_accept  # already validated in `__init__`.
        else:
            validate_target_accept(target_accept)
        init_strategy_parameters = (
            self.init_strategy_parameters
            if init_strategy_parameters is None
            else init_strategy_parameters
        )
        self.potential_ = self._prepare_potential(method)  # type: ignore

        initial_params = self._get_initial_params(
            init_strategy,  # type: ignore
            num_chains,  # type: ignore
            num_workers,
            show_progress_bars,
            **init_strategy_parameters,
        )
        num_samples = torch.Size(sample_shape).numel()

        track_gradients = method in ("hmc_pyro", "nuts_pyro", "hmc_pymc", "nuts_pymc")
        with torch.set_grad_enabled(track_gradients):
            if method in ("slice_np", "slice_np_vectorized"):
                transformed_samples = self._slice_np_mcmc(
                    num_samples=num_samples,
                    potential_function=self.potential_,
                    initial_params=initial_params,
                    thin=thin,  # type: ignore
                    warmup_steps=warmup_steps,  # type: ignore
                    vectorized=(method == "slice_np_vectorized"),
                    interchangeable_chains=True,
                    num_workers=num_workers,
                    show_progress_bars=show_progress_bars,
                    method_parameters=method_parameters,
                )
            elif method in ("hmc_pyro", "nuts_pyro"):
                transformed_samples = self._pyro_mcmc(
                    num_samples=num_samples,
                    potential_function=self.potential_,
                    initial_params=initial_params,
                    mcmc_method=method,  # type: ignore
                    thin=thin,  # type: ignore
                    warmup_steps=warmup_steps,  # type: ignore
                    num_chains=num_chains,
                    show_progress_bars=show_progress_bars,
                    mp_context=mp_context,
                    method_parameters=method_parameters,
                )
            elif method in ("hmc_pymc", "nuts_pymc", "slice_pymc"):
                transformed_samples = self._pymc_mcmc(
                    num_samples=num_samples,
                    potential_function=self.potential_,
                    initial_params=initial_params,
                    mcmc_method=method,  # type: ignore
                    thin=thin,  # type: ignore
                    warmup_steps=warmup_steps,  # type: ignore
                    num_chains=num_chains,
                    show_progress_bars=show_progress_bars,
                    mp_context=mp_context,
                    target_accept=target_accept,
                    method_parameters=method_parameters,
                )
            else:
                raise NameError(f"The sampling method {method} is not implemented!")

        samples = self.theta_transform.inv(transformed_samples)
        # NOTE: Currently MCMCPosteriors will require a single dimension for the
        # parameter dimension. With recent ConditionalDensity(Ratio) estimators, we
        # can have multiple dimensions for the parameter dimension.
        samples = samples.reshape((*sample_shape, -1))  # type: ignore

        return samples

    def sample_batched(
        self,
        sample_shape: Shape,
        x: Tensor,
        method: Optional[str] = None,
        thin: Optional[int] = None,
        warmup_steps: Optional[int] = None,
        num_chains: Optional[int] = None,
        init_strategy: Optional[str] = None,
        init_strategy_parameters: Optional[Dict[str, Any]] = None,
        num_workers: Optional[int] = None,
        mp_context: Optional[str] = None,
        show_progress_bars: bool = True,
        method_parameters: Optional[Dict[str, Any]] = None,
    ) -> Tensor:
        r"""Draw samples from the posteriors for a batch of different xs.

        Given a batch of observations `[x_1, ..., x_B]`, this method samples from
        posteriors $p(\theta|x_1), \ldots, p(\theta|x_B)$ in a vectorized manner.

        Check the `__init__()` method for a description of all arguments as well as
        their default values.

        Args:
            sample_shape: Desired shape of samples that are drawn from the posterior
                given every observation.
            x: A batch of observations, of shape `(batch_dim, event_shape_x)`.
                `batch_dim` corresponds to the number of observations to be
                drawn.
            method: Method used for MCMC sampling, e.g., "slice_np_vectorized".
            thin: The thinning factor for the chain, default 1 (no thinning).
            warmup_steps: The initial number of samples to discard.
            num_chains: The number of chains used for each `x` passed in the batch.
            init_strategy: The initialisation strategy for chains.
            init_strategy_parameters: Dictionary of keyword arguments passed to
                the init strategy.
            num_workers: number of cpu cores used to parallelize initial
                parameter generation and mcmc sampling.
            mp_context: Multiprocessing start method, either `"fork"` or `"spawn"`
            show_progress_bars: Whether to show sampling progress monitor.
            method_parameters: Keyword arguments for the slice sampler, see
                `sample()`.

        Returns:
            Samples from the posteriors of shape (*sample_shape, B, *input_shape)

        Raises:
            NotImplementedError: If `method` is not `slice_np_vectorized`.
        """
        x = self._process_x(x)

        # Replace arguments that were not passed with their default.
        method = self.method if method is None else method
        if method != "slice_np_vectorized":
            # `NotImplementedError`: `get_posterior_samples_on_batch` falls back to
            # non-batched sampling on it.
            raise NotImplementedError(
                "Batched sampling is only supported for method "
                f"'slice_np_vectorized', got '{method}'."
            )
        method_parameters = self._resolve_method_parameters(method, method_parameters)
        thin = self.thin if thin is None else thin
        warmup_steps = self.warmup_steps if warmup_steps is None else warmup_steps
        num_chains = self.num_chains if num_chains is None else num_chains
        init_strategy = self.init_strategy if init_strategy is None else init_strategy
        num_workers = self.num_workers if num_workers is None else num_workers
        mp_context = self.mp_context if mp_context is None else mp_context
        init_strategy_parameters = (
            self.init_strategy_parameters
            if init_strategy_parameters is None
            else init_strategy_parameters
        )

        if torch.Size(sample_shape).numel() == 0:
            return self._no_samples((*sample_shape, x.shape[0]))

        # warn if num_chains is larger than num requested samples
        if num_chains > torch.Size(sample_shape).numel():
            warnings.warn(
                "The passed number of MCMC chains is larger than the number of "
                f"requested samples: {num_chains} > {torch.Size(sample_shape).numel()},"
                f" resetting it to {torch.Size(sample_shape).numel()}.",
                stacklevel=2,
            )
            num_chains = torch.Size(sample_shape).numel()

        batch_size = x.shape[0]

        # For batched sampling, we want `num_chains` for each observation in the batch.
        # Here we repeat the observations ABC -> AAABBBCCC, so that the chains are
        # in the order of the observations.
        x_ = x.repeat_interleave(num_chains, dim=0)

        self.potential_fn = self.potential_fn.bind(x_, x_is_iid=False)
        self.potential_ = self._prepare_potential(method)  # type: ignore

        # For each observation in the batch, we have num_chains independent chains.
        num_chains_extended = batch_size * num_chains
        if num_chains_extended > 100:
            warnings.warn(
                "Note that for batched sampling, we use num_chains many chains "
                "for each x in the batch. With the given settings, this results "
                f"in a large number of chains ({num_chains_extended}), which can "
                "be slow and memory-intensive for vectorized MCMC. Consider "
                "reducing the number of chains or batch size.",
                stacklevel=2,
            )
        init_strategy_parameters["num_return_samples"] = num_chains_extended
        initial_params = self._get_initial_params_batched(
            x,
            init_strategy,  # type: ignore
            num_chains,  # type: ignore
            num_workers,
            show_progress_bars,
            **init_strategy_parameters,
        )
        # We need num_samples from each posterior in the batch
        num_samples = torch.Size(sample_shape).numel() * batch_size

        with torch.set_grad_enabled(False):
            transformed_samples = self._slice_np_mcmc(
                num_samples=num_samples,
                potential_function=self.potential_,
                initial_params=initial_params,
                thin=thin,  # type: ignore
                warmup_steps=warmup_steps,  # type: ignore
                vectorized=(method == "slice_np_vectorized"),
                interchangeable_chains=False,
                num_workers=num_workers,
                show_progress_bars=show_progress_bars,
                num_xos=batch_size,
                method_parameters=method_parameters,
            )

        # (num_chains_extended, samples_per_chain, *input_shape)
        samples_per_chain: Tensor = self.theta_transform.inv(transformed_samples)  # type: ignore
        dim_theta = samples_per_chain.shape[-1]
        # We need to collect samples for each x from the respective chains.
        # However, using samples.reshape(*sample_shape, batch_size, dim_theta)
        # does not combine the samples in the right order, since this mixes
        # samples that belong to different `x`. The following permute is a
        # workaround to reshape the samples in the right order.
        samples_per_x = samples_per_chain.reshape((
            batch_size,
            # We are flattening the sample shape here using -1 because we might have
            # generated more samples than requested (more chains, or multiple of
            # chains not matching sample_shape)
            -1,
            dim_theta,
        )).permute(1, 0, -1)

        # Shape is now (-1, batch_size, dim_theta)
        # We can now select the number of requested samples
        samples = samples_per_x[: torch.Size(sample_shape).numel()]
        # and reshape into (*sample_shape, batch_size, dim_theta)
        samples = samples.reshape((*sample_shape, batch_size, dim_theta))
        return samples

    def _no_samples(self, shape: Shape) -> Tensor:
        """Return the empty result of a request for zero samples, without a chain."""
        # One draw from the proposal gives the number of parameters.
        num_parameters = self.proposal.sample((1,)).numel()
        return torch.empty(
            (*shape, num_parameters), dtype=torch.float32, device=self._device
        )

    def _build_mcmc_init_fn(
        self,
        proposal: Proposal,
        potential_fn: Callable,
        transform: torch_tf.Transform,
        init_strategy: str,
        **kwargs,
    ) -> Callable:
        """Return function that, when called, creates an initial parameter set for MCMC.

        Args:
            proposal: Proposal distribution.
            potential_fn: Potential function that the candidate samples are weighted
                with.
            init_strategy: Specifies the initialization method. Either of
                [`proposal`|`sir`|`resample`|`latest_sample`].
            kwargs: Passed on to init function. This way, init specific keywords can
                be set through `mcmc_parameters`. Unused arguments will be absorbed by
                the initialization method.

        Returns: Initialization function.
        """
        if init_strategy == "proposal":
            return lambda: proposal_init(proposal, transform=transform, **kwargs)
        elif init_strategy == "sir":
            return lambda: sir_init(
                proposal, potential_fn, transform=transform, **kwargs
            )
        elif init_strategy == "resample":
            return lambda: resample_given_potential_fn(
                proposal, potential_fn, transform=transform, **kwargs
            )
        elif init_strategy == "latest_sample":
            # `getattr`: posteriors unpickled from older sbi versions lack the
            # attribute entirely.
            stored_params = getattr(self, "_mcmc_init_params", None)
            if stored_params is None:
                raise ValueError(
                    "`init_strategy='latest_sample'` continues the chains of an "
                    "earlier `sample()` call, but this posterior holds no chain "
                    "states. Only `method='slice_np'` and "
                    "`method='slice_np_vectorized'` record them, and only after a "
                    "`sample()` or `sample_batched()` call. Use another init "
                    "strategy, for example 'proposal' or 'sir'."
                )
            return IterateParameters(stored_params, **kwargs)
        else:
            raise NotImplementedError(
                f"Init strategy {init_strategy} is not implemented."
            )

    def _check_latest_sample_supply(
        self, init_strategy: str, num_needed: int, num_xos: int = 1
    ) -> None:
        """Fail before sampling if `latest_sample` cannot supply enough chain states.

        Args:
            init_strategy: The requested init strategy.
            num_needed: Number of initial parameters this call draws.
            num_xos: Number of observations this call samples for.

        Raises:
            ValueError: If the last run sampled another number of observations, or
                stored fewer states than this call needs.
        """
        stored_params = getattr(self, "_mcmc_init_params", None)
        if init_strategy != "latest_sample" or stored_params is None:
            return

        stored_num_xos = getattr(self, "_mcmc_init_num_xos", 1)
        if stored_num_xos != num_xos:
            raise ValueError(
                "`init_strategy='latest_sample'` continues the chains of each x "
                f"from the last run, which sampled {stored_num_xos} x, but this "
                f"call samples {num_xos}. Pass the same batch of x, or use another "
                "init strategy."
            )
        stored = len(stored_params)
        if num_needed > stored:
            raise ValueError(
                f"`init_strategy='latest_sample'` has {stored} chain state(s) from "
                f"the last run, but this call needs {num_needed}. Run at most "
                f"{stored} chain(s), or use another init strategy."
            )

    def _get_initial_params(
        self,
        init_strategy: str,
        num_chains: int,
        num_workers: int,
        show_progress_bars: bool,
        **kwargs,
    ) -> Tensor:
        """Return initial parameters for MCMC obtained with given init strategy.

        Parallelizes across CPU cores only for resample and SIR.

        Args:
            init_strategy: Specifies the initialization method. Either of
                [`proposal`|`sir`|`resample`|`latest_sample`].
            num_chains: number of MCMC chains, generates initial params for each
            num_workers: number of CPU cores for parallelization
            show_progress_bars: whether to show progress bars for SIR init
            kwargs: Passed on to `_build_mcmc_init_fn`.

        Returns:
            Tensor: initial parameters, one for each chain
        """
        self._check_latest_sample_supply(init_strategy, num_chains)

        # Build init function
        init_fn = self._build_mcmc_init_fn(
            self.proposal,
            self.potential_fn,
            transform=self.theta_transform,
            init_strategy=init_strategy,  # type: ignore
            **kwargs,
        )

        # Parallelize inits for resampling only.
        if num_workers > 1 and (init_strategy == "resample" or init_strategy == "sir"):

            def seeded_init_fn(seed):
                torch.manual_seed(seed)
                return init_fn()

            seeds = torch.randint(high=2**31, size=(num_chains,))

            # Generate initial params parallelized over num_workers.
            initial_params = list(
                tqdm(
                    Parallel(return_as="generator", n_jobs=num_workers)(
                        delayed(seeded_init_fn)(seed) for seed in seeds
                    ),
                    total=len(seeds),
                    desc=f"Generating {num_chains} MCMC inits via {init_strategy} "
                    "strategy",
                    disable=not show_progress_bars,
                )
            )
            initial_params = torch.cat(initial_params)  # type: ignore
        else:
            initial_params = torch.cat(
                [
                    init_fn()
                    for _ in tqdm(
                        range(num_chains),
                        desc=f"Generating {num_chains} MCMC inits via {init_strategy} "
                        "strategy",
                        disable=not show_progress_bars,
                    )
                ]  # type: ignore
            )
        assert initial_params.shape[0] == num_chains, "Initial params shape mismatch."
        return initial_params

    def _get_initial_params_batched(
        self,
        x: torch.Tensor,
        init_strategy: str,
        num_chains_per_x: int,
        num_workers: int,
        show_progress_bars: bool,
        **kwargs,
    ) -> Tensor:
        """Return initial parameters for MCMC for a batch of `x`, obtained with given
           init strategy.

        Parallelizes across CPU cores only for resample and SIR.

        Args:
            x: Batch of observations to create different initial parameters for.
            init_strategy: Specifies the initialization method. Either of
                [`proposal`|`sir`|`resample`|`latest_sample`].
            num_chains_per_x: number of MCMC chains for each x, generates initial params
                for each x
            num_workers: number of CPU cores for parallelization
            show_progress_bars: whether to show progress bars for SIR init
            kwargs: Passed on to `_build_mcmc_init_fn`.

        Returns:
            Tensor: initial parameters, one for each chain
        """

        self._check_latest_sample_supply(
            init_strategy, len(x) * num_chains_per_x, num_xos=len(x)
        )

        stored = getattr(self, "_mcmc_init_params", None)
        if init_strategy == "latest_sample" and stored is not None:
            # The last run stored its chains grouped by x; each x continues its own.
            stored = stored.reshape(len(x), -1, stored.shape[-1])
            return stored[:, :num_chains_per_x].reshape(-1, stored.shape[-1])
        # Without stored states, `_build_mcmc_init_fn` raises for `latest_sample`.

        potential_ = self.potential_fn
        initial_params = []
        for xi in x:
            # Build init function with bound potential for this specific xi
            potential_bound = potential_.bind(xi)
            init_fn = self._build_mcmc_init_fn(
                self.proposal,
                potential_fn=potential_bound,
                transform=self.theta_transform,
                init_strategy=init_strategy,  # type: ignore
                **kwargs,
            )

            # Parallelize inits for resampling or sir.
            if num_workers > 1 and (
                init_strategy == "resample" or init_strategy == "sir"
            ):

                def seeded_init_fn(seed, init_fn=init_fn):
                    torch.manual_seed(seed)
                    return init_fn()

                seeds = torch.randint(high=2**31, size=(num_chains_per_x,))

                # Generate initial params parallelized over num_workers.
                initial_params = initial_params + list(
                    tqdm(
                        Parallel(return_as="generator", n_jobs=num_workers)(
                            delayed(seeded_init_fn)(seed) for seed in seeds
                        ),
                        total=len(seeds),
                        desc=f"Generating {num_chains_per_x} MCMC inits via "
                        f"{init_strategy} strategy",
                        disable=not show_progress_bars,
                    )
                )

            else:
                initial_params = initial_params + [
                    init_fn() for _ in range(num_chains_per_x)
                ]  # type: ignore

        initial_params = torch.cat(initial_params)
        return initial_params

    def _resolve_method_parameters(
        self, method: str, method_parameters: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Return checked `method_parameters` for `method`, falling back to the stored.

        The stored parameters are used only if `method` uses the same sampler as the
        configured method; otherwise they are dropped with a warning.

        Args:
            method: MCMC method to sample with.
            method_parameters: Parameters passed by the user, or `None`.

        Returns:
            A copy of the parameters to use.
        """
        if method_parameters is None:
            # `getattr`: posteriors unpickled from older sbi versions lack it.
            method_parameters = getattr(self, "method_parameters", {})
            if not _same_sampler(method, self.method):
                if method_parameters:
                    warnings.warn(
                        f"method_parameters {method_parameters} were set for "
                        f"'{self.method}' and are not used for '{method}'.",
                        UserWarning,
                        stacklevel=3,
                    )
                method_parameters = {}
        _check_method_parameters(method, method_parameters)
        return dict(method_parameters)

    def _slice_np_mcmc(
        self,
        num_samples: int,
        potential_function: Callable,
        initial_params: Tensor,
        thin: int,
        warmup_steps: int,
        vectorized: bool = False,
        interchangeable_chains=True,
        num_workers: int = 1,
        show_progress_bars: bool = True,
        num_xos: int = 1,
        method_parameters: Optional[Dict[str, Any]] = None,
    ) -> Tensor:
        """Custom implementation of slice sampling using Numpy.

        Args:
            num_samples: Desired number of samples, summed over all observations.
            potential_function: A callable **class**.
            initial_params: Initial parameters for MCMC chain.
            thin: Thinning (subsampling) factor, default 1 (no thinning).
            warmup_steps: Initial number of samples to discard.
            vectorized: Whether to use a vectorized implementation of the
                `SliceSampler`.
            interchangeable_chains: Whether chains are interchangeable, i.e., whether
                we can mix samples between chains.
            num_workers: Number of CPU cores to use.
            show_progress_bars: Whether to show a progressbar during sampling;
                can only be turned off for vectorized sampler.
            num_xos: Number of observations. Chains and samples are split evenly
                across them.
            method_parameters: Further keyword arguments of the slice sampler,
                e.g. `max_width`, see `__init__`.

        Returns:
            Tensor of shape (num_samples, shape_of_single_theta).
        """

        num_chains, dim_samples = initial_params.shape

        if not vectorized:
            SliceSamplerMultiChain = SliceSamplerSerial
        else:
            SliceSamplerMultiChain = SliceSamplerVectorized

        def multi_obs_potential(params):
            # Params are of shape (num_chains * num_obs, event).
            all_potentials = potential_function(params)  # Shape: (num_chains, num_obs)
            return all_potentials.flatten()

        posterior_sampler = SliceSamplerMultiChain(
            init_params=tensor2numpy(initial_params),
            log_prob_fn=multi_obs_potential,
            num_chains=num_chains,
            thin=thin,
            verbose=show_progress_bars,
            num_workers=num_workers,
            **(method_parameters or {}),
        )
        warmup_ = warmup_steps * thin
        num_samples_ = ceil((num_samples * thin) / num_chains)
        desc = sampling_desc(
            num_samples // num_xos,
            "slice_np_vectorized" if vectorized else "slice_np",
            num_xos=num_xos,
            num_chains=num_chains // num_xos,
            num_workers=None if vectorized else num_workers,
        )
        # Run mcmc including warmup
        samples = posterior_sampler.run(warmup_ + num_samples_, desc=desc)
        samples = samples[:, warmup_steps:, :]  # discard warmup steps
        samples = torch.from_numpy(samples)  # chains x samples x dim

        # Save posterior sampler.
        self._posterior_sampler = posterior_sampler

        # Save sample as potential next init (if init_strategy == 'latest_sample').
        # A float32 copy: a view would keep the whole trace alive and in pickles.
        self._mcmc_init_params = samples[:, -1, :].to(torch.float32, copy=True)
        self._mcmc_init_num_xos = num_xos

        # Update: If chains are interchangeable, return concatenated samples. Otherwise
        # return samples per chain.
        if interchangeable_chains:
            # Collect samples from all chains.
            samples = samples.reshape(-1, dim_samples)[:num_samples]

        return samples.type(torch.float32).to(self._device)

    def _pyro_mcmc(
        self,
        num_samples: int,
        potential_function: Callable,
        initial_params: Tensor,
        mcmc_method: str = "nuts_pyro",
        thin: int = -1,
        warmup_steps: int = 200,
        num_chains: Optional[int] = 1,
        show_progress_bars: bool = True,
        mp_context: str = "spawn",
        method_parameters: Optional[Dict[str, Any]] = None,
    ) -> Tensor:
        r"""Return samples obtained using Pyro's HMC or NUTS sampler.

        Args:
            num_samples: Desired number of samples.
            potential_function: A callable **class**. A class, but not a function,
                is picklable for Pyro MCMC to use it across chains in parallel,
                even when the potential function requires evaluating a neural network.
            initial_params: Initial parameters for MCMC chain.
            mcmc_method: Pyro MCMC method to use, either `"hmc_pyro"` or
                `"nuts_pyro"` (default).
            thin: Thinning (subsampling) factor, default 1 (no thinning).
            warmup_steps: Initial number of samples to discard.
            num_chains: Whether to sample in parallel. If None, use all but one CPU.
            show_progress_bars: Whether to show a progressbar during sampling.
            mp_context: Multiprocessing start method, `"fork"` or `"spawn"`.
            method_parameters: Further keyword arguments of the Pyro kernel, e.g.
                `step_size` or `max_tree_depth`.

        Returns:
            Tensor of shape (num_samples, shape_of_single_theta).
        """
        try:
            from pyro.infer.mcmc import HMC, NUTS
            from pyro.infer.mcmc.api import MCMC
        except ImportError as e:
            raise ImportError(
                "Failed to import the Pyro sampler. If pyro-ppl is not installed, "
                "install it with `pip install 'sbi[pyro]'`. If pyro-ppl is "
                "installed, the import failed for another reason (e.g. an "
                f"incompatible dependency): {e}"
            ) from e

        thin = _process_thin_default(thin)
        num_chains = mp.cpu_count() - 1 if num_chains is None else num_chains
        kernels = dict(hmc_pyro=HMC, nuts_pyro=NUTS)
        method_parameters = method_parameters or {}
        try:
            kernel = kernels[mcmc_method](
                potential_fn=potential_function, **method_parameters
            )
        except TypeError as e:
            raise ValueError(
                f"Could not build the '{mcmc_method}' sampler with "
                f"method_parameters={method_parameters}: {e}"
            ) from e

        sampler = MCMC(
            kernel=kernel,
            num_samples=ceil((thin * num_samples) / num_chains),
            warmup_steps=warmup_steps,
            initial_params={self.param_name: initial_params},
            num_chains=num_chains,
            mp_context=mp_context,
            disable_progbar=not show_progress_bars or progress_disabled(),
            transforms={},
        )
        sampler.run()
        samples = next(iter(sampler.get_samples().values())).reshape(
            -1,
            initial_params.shape[1],  # .shape[1] = dim of theta
        )

        # Save posterior sampler.
        self._posterior_sampler = sampler

        samples = samples[::thin][:num_samples]

        return samples.detach()

    def _pymc_mcmc(
        self,
        num_samples: int,
        potential_function: Callable,
        initial_params: Tensor,
        mcmc_method: str = "nuts_pymc",
        thin: int = -1,
        warmup_steps: int = 200,
        num_chains: Optional[int] = 1,
        show_progress_bars: bool = True,
        mp_context: str = "spawn",
        target_accept: Optional[float] = None,
        method_parameters: Optional[Dict[str, Any]] = None,
    ) -> Tensor:
        r"""Return samples obtained using PyMC's HMC, NUTS or slice samplers.

        Args:
            num_samples: Desired number of samples.
            potential_function: A callable **class**. A class, but not a function,
                is picklable for PyMC MCMC to use it across chains in parallel,
                even when the potential function requires evaluating a neural network.
            initial_params: Initial parameters for MCMC chain.
            mcmc_method: PyMC MCMC method to use, either `"hmc_pymc"`,
                `"slice_pymc"`, or `"nuts_pymc"` (default).
            thin: Thinning (subsampling) factor, default 1 (no thinning).
            warmup_steps: Initial number of samples to discard.
            num_chains: Whether to sample in parallel. If None, use all but one CPU.
            show_progress_bars: Whether to show a progressbar during sampling.
            target_accept: Target acceptance probability for HMC/NUTS. If `None`,
                HMC uses `0.9` and NUTS keeps PyMC's default. Ignored by the slice
                sampler.
            method_parameters: Further keyword arguments of the PyMC step method,
                e.g. `max_treedepth` for NUTS or `w` for slice sampling.

        Returns:
            Tensor of shape (num_samples, shape_of_single_theta).
        """
        try:
            from sbi.samplers.mcmc.pymc_wrapper import PyMCSampler
        except ImportError as e:
            raise ImportError(
                "Failed to import the PyMC sampler. If pymc is not installed, "
                "install it with `pip install 'sbi[pymc]'`. If pymc is installed, "
                "the import failed for another reason (e.g. an incompatible "
                f"dependency): {e}"
            ) from e

        thin = _process_thin_default(thin)
        num_chains = mp.cpu_count() - 1 if num_chains is None else num_chains
        steps = dict(slice_pymc="slice", hmc_pymc="hmc", nuts_pymc="nuts")

        sampler = PyMCSampler(
            potential_fn=potential_function,
            step=steps[mcmc_method],
            initvals=tensor2numpy(initial_params),
            draws=ceil((thin * num_samples) / num_chains),
            tune=warmup_steps,
            chains=num_chains,
            mp_ctx=mp_context,
            progressbar=show_progress_bars and not progress_disabled(),
            param_name=self.param_name,
            device=self._device,
            target_accept=target_accept,
            step_kwargs=method_parameters,
        )
        samples = sampler.run()
        samples = torch.from_numpy(samples).to(dtype=torch.float32, device=self._device)
        samples = samples.reshape(-1, initial_params.shape[1])

        # Save posterior sampler.
        self._posterior_sampler = sampler

        samples = samples[::thin][:num_samples]

        return samples

    def _prepare_potential(self, method: str) -> Callable:
        """Combines potential and transform and takes care of gradients and pyro.

        Args:
            method: Which MCMC method to use.

        Returns:
            A potential function that is ready to be used in MCMC.
        """
        if method in ("hmc_pyro", "nuts_pyro"):
            track_gradients = True
            pyro = True
        elif method in ("hmc_pymc", "nuts_pymc"):
            track_gradients = True
            pyro = False
        elif method in ("slice_np", "slice_np_vectorized", "slice_pymc"):
            track_gradients = False
            pyro = False
        else:
            raise NotImplementedError(f"MCMC method {method} is not implemented.")

        prepared_potential = partial(
            transformed_potential,
            potential_fn=self.potential_fn,
            theta_transform=self.theta_transform,
            device=self._device,
            track_gradients=track_gradients,
        )
        if pyro:
            prepared_potential = partial(
                pyro_potential_wrapper, potential=prepared_potential
            )

        return prepared_potential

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
                proposal is the prior for posteriors from `build_posterior()`). If it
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
            show_progress_bars: Whether to show a progressbar during sampling from
                the posterior.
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

    def __getstate__(self) -> Dict:
        """Get state of MCMCPosterior.

        Removes the posterior sampler from the state, as it may not be picklable.

        Returns:
            Dict: State of MCMCPosterior.
        """
        state = self.__dict__.copy()
        state["_posterior_sampler"] = None

        return state


def _same_sampler(method: str, other_method: str) -> bool:
    """Return whether two MCMC methods take the same `method_parameters`."""
    return method == other_method or {method, other_method} == set(_SLICE_NP_METHODS)


def _check_method_parameters(method: str, method_parameters: Any) -> None:
    """Raise if `method_parameters` cannot be passed to the sampler of `method`.

    Checks the keys and, for the numpy slice samplers, the values. Pyro and PyMC
    keys that are not reserved are left to the backend.

    Args:
        method: MCMC method the parameters are passed to.
        method_parameters: Keyword arguments for the sampler backend.

    Raises:
        TypeError: If `method_parameters` is not a mapping with str keys.
        ValueError: If a key is not supported, reserved, or a slice value invalid.
    """
    # Any mapping, e.g. an OmegaConf `DictConfig` from a config file.
    if not isinstance(method_parameters, Mapping) or not all(
        isinstance(key, str) for key in method_parameters
    ):
        raise TypeError(
            "method_parameters must be a dict with str keys, got "
            f"{method_parameters!r}."
        )
    if method in _SLICE_NP_METHODS:
        unsupported = sorted(method_parameters.keys() - set(_SLICE_NP_PARAMETERS))
        if unsupported:
            raise ValueError(
                f"method_parameters {unsupported} are not supported by '{method}', "
                f"which accepts {list(_SLICE_NP_PARAMETERS)}. Set `thin`, "
                "`num_chains` and `num_workers` with MCMCPosterior's own arguments."
            )
        validate_bracket_arguments(**method_parameters)
        return
    if "target_accept" in method_parameters:
        raise ValueError(
            "target_accept cannot be set in method_parameters; pass it as the "
            "`target_accept` argument instead (Pyro's kernels take "
            "`target_accept_prob`)."
        )
    reserved = sorted(
        method_parameters.keys() & set(_RESERVED_METHOD_PARAMETERS.get(method, ()))
    )
    if reserved:
        raise ValueError(
            f"method_parameters {reserved} cannot be passed to '{method}': "
            "MCMCPosterior sets them itself."
        )


def _process_thin_default(thin: int) -> int:
    """
    Check if the user did use the default thinning value and raise a warning if so.

    Args:
        thin: Thinning (subsampling) factor, setting 1 disables thinning.

    Returns:
        The corrected thinning factor.
    """
    if thin == -1:
        thin = 1

    return thin


def _num_required_args(func):
    """
    Utility for counting the number of positional args in a function.

    This function counts each parameter in the signature that are positional -- ie.
        (1) cannot only be passed in as keyword arguments
        (2) do not have a default value

    Args:
        func: A callable function.

    Returns:
        Number of required positional arguments.
    """
    sig = inspect.signature(func)
    return sum(
        1
        for param in sig.parameters.values()
        if param.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and param.default is inspect._empty
    )


def build_from_potential(
    potential_fn: Callable, prior: Any, x: Optional[Tensor] = None, **kwargs
) -> MCMCPosterior:
    """
    Returns a sampler from a MCMCPosterior object, given user-defined potential
    function and prior.

    The user-defined potential can be conditional (accepts theta and x as positional
    arguments) or unconditional (accepting only theta).

    Args:
        potential_fn: User defined potential function. Must be of type Callable.
        prior: Prior distribution for parameter transformation and initialization.
        x: Conditional x value. Provided if using a conditional potential function.

    Returns:
        Callable sampling function from MCMCPosterior object.
    """
    # build transformation to unrestricted space for sampling
    transform = mcmc_transform(prior)

    # potential_fn must take 1 or 2 required arguments: (theta) or (theta, x)
    num_args = _num_required_args(potential_fn)
    assert num_args > 0 and num_args < 3, (
        "potential_fn must take 1-2 required arguments"
    )
    is_conditional = num_args == 2

    if is_conditional:
        # you could remove this and require use to set x before calling sample
        assert x is not None, "x must be provided if potential_fn is conditional"
        posterior = MCMCPosterior(potential_fn, prior, theta_transform=transform)
        posterior.set_default_x(x)

    else:
        warn(
            "x has not been provided. Using unconditional potential function.",
            UserWarning,
            stacklevel=2,
        )

        # define an unconditional potential function (ignores x)
        def unconditional_potential_fn(theta, x):
            return potential_fn(theta)

        posterior = MCMCPosterior(
            unconditional_potential_fn, prior, theta_transform=transform, **kwargs
        )
        posterior.set_default_x(torch.zeros(1))  # set default_x to dummy value

    return posterior
