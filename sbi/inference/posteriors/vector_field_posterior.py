# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import math
import warnings
from typing import Any, Dict, Literal, Optional, Tuple, Union

import torch
from torch import Tensor
from torch.distributions import Distribution

from sbi.inference.posteriors.base_posterior import (
    _LEAKAGE_HINT,
    NeuralPosterior,
    _normalize_by_support_mass,
    _require_one_observation,
)
from sbi.inference.potentials.vector_field_potential import (
    CallableDifferentiablePotentialFunction,
    VectorFieldBasedPotential,
    vector_field_estimator_based_potential,
)
from sbi.neural_nets.estimators.base import ConditionalVectorFieldEstimator
from sbi.samplers.rejection import rejection
from sbi.samplers.score.correctors import Corrector
from sbi.samplers.score.diffuser import Diffuser
from sbi.samplers.score.predictors import Predictor
from sbi.sbi_types import Shape
from sbi.utils import check_prior
from sbi.utils.sbiutils import (
    gradient_ascent,
    has_prior_restriction,
    prior_support_is_bounded,
    warn_if_outside_prior_support,
    within_support,
)
from sbi.utils.torchutils import reshape_to_sample_shape


class VectorFieldPosterior(NeuralPosterior):
    r"""Posterior based on flow- or score-matching estimators.

    This posterior samples from the vector field model - typically a score-based or a
    flow matching model - given the `vector_field_estimator` and rejects samples that
    lie outside of the prior bounds.

    The posterior is defined by a vector field estimator and a prior. The vector field
    estimator defines a continuous transformation from a base distribution to the
    approximated posterior distribution. Sampling is done by running either
    an ordinary differential equation (ODE) or a stochastic differential equation
    (SDE) defined by the vector field estimator with the starting points sampled from
    the base distribution.

    Log probabilities are obtained by calling the potential function, which in turn uses
    the ODE to compute the log-probability.
    """

    def __init__(
        self,
        vector_field_estimator: ConditionalVectorFieldEstimator,
        prior: Distribution,  # type: ignore
        max_sampling_batch_size: int = 10_000,
        device: Optional[Union[str, torch.device]] = None,
        enable_transform: bool = True,
        sample_with: Literal["ode", "sde"] = "sde",
        **kwargs,
    ):
        """
        Args:
            prior: Prior distribution with `.log_prob()` and `.sample()`.
            vector_field_estimator: The trained vector field estimator.
            max_sampling_batch_size: Batchsize of samples being drawn from
                the proposal at every iteration.
            device: Training device, e.g., "cpu", "cuda" or "cuda:0". If None,
                `potential_fn.device` is used.
            enable_transform: Whether to transform parameters to unconstrained space
                during MAP optimization. When False, an identity transform will be
                returned for `theta_transform`. True is not supported yet.
            sample_with: Whether to sample from the posterior using the ODE-based
                sampler or the SDE-based sampler.
            **kwargs: Additional keyword arguments passed to
                `VectorFieldBasedPotential`.
        """

        check_prior(prior)
        potential_fn, theta_transform = vector_field_estimator_based_potential(
            vector_field_estimator,
            prior,
            enable_transform=enable_transform,
            **kwargs,
        )
        super().__init__(
            potential_fn=potential_fn,
            theta_transform=theta_transform,
            device=device,
        )
        # Set the potential function type.
        self.potential_fn: VectorFieldBasedPotential = potential_fn
        self._initial_iid_method = potential_fn.iid_method
        self._initial_iid_params = potential_fn.iid_params

        self.prior = prior
        self.enable_transform = enable_transform
        self.vector_field_estimator = vector_field_estimator
        self.device = device

        self.sample_with = sample_with
        assert self.sample_with in [
            "ode",
            "sde",
        ], f"sample_with must be 'ode' or 'sde', but is {self.sample_with}."
        self.max_sampling_batch_size = max_sampling_batch_size

        self._purpose = """It samples from the vector field model given the \
            vector_field_estimator."""

    def __setstate__(self, state_dict: Dict):
        """Sets the state when being loaded from pickle.

        Posteriors saved by sbi 0.28.0 or earlier lack the `_initial_iid_*` fields;
        they are taken from the saved potential, which holds the config of the last
        `sample()` call.

        Args:
            state_dict: State to be restored.
        """
        potential_fn = state_dict["potential_fn"]
        state_dict.setdefault("_initial_iid_method", potential_fn.iid_method)
        state_dict.setdefault("_initial_iid_params", potential_fn.iid_params)
        super().__setstate__(state_dict)

    def _check_x(
        self, x: Tensor, guidance_method: Optional[str] = None, **kwargs: Any
    ) -> None:
        """Raise if this posterior cannot sample `x`, with guidance if requested.

        Iid trials and guidance need the SDE sampler, and composed standardization does
        not support them yet.
        """
        is_iid = x.shape[0] > 1
        if self.vector_field_estimator.compose_enabled and (
            is_iid or guidance_method is not None
        ):
            raise NotImplementedError(
                "compose_standardization does not yet support iid (x with batch>1) "
                "or guided sampling. Use a single observation without guidance, or "
                "disable compose_standardization."
            )
        if self.sample_with != "ode":
            return
        reasons = []
        if is_iid:
            reasons.append(
                "The ODE sampler draws one posterior per observation. Use "
                "sample_with='sde' to sample several observations as iid trials, or "
                "`sample_batched()` for one posterior per observation."
            )
        if guidance_method is not None:
            reasons.append(
                f"The ODE sampler ignores guidance ('{guidance_method}'), which "
                "adjusts the score. Use sample_with='sde' for guided sampling."
            )
        if reasons:
            raise ValueError(" ".join(reasons))

    def sample(
        self,
        sample_shape: Shape = torch.Size(),
        x: Optional[Tensor] = None,
        predictor: Union[str, Predictor] = "euler_maruyama",
        corrector: Optional[Union[str, Corrector]] = None,
        predictor_params: Optional[Dict] = None,
        corrector_params: Optional[Dict] = None,
        steps: int = 500,
        ts: Optional[Tensor] = None,
        iid_method: Optional[
            Literal["fnpe", "gauss", "auto_gauss", "jac_gauss"]
        ] = None,
        iid_params: Optional[Dict] = None,
        guidance_method: Optional[str] = None,
        guidance_params: Optional[Dict] = None,
        max_sampling_batch_size: Optional[int] = None,
        show_progress_bars: bool = True,
        reject_outside_prior: bool = True,
        max_sampling_time: Optional[float] = None,
        return_partial_on_timeout: bool = False,
    ) -> Tensor:
        r"""Return samples from posterior distribution $p(\theta|x)$.

        Args:
            sample_shape: Shape of the samples to be drawn.
            predictor: The predictor for the vector field sampler. Can be a string or
                a custom predictor following the API in `sbi.samplers.score.predictors`.
                Currently, `euler_maruyama` and `heun` are implemented.
            corrector: The corrector for the vector field sampler: None, `langevin` or
                `gibbs`.
            predictor_params: Additional parameters passed to predictor.
            corrector_params: Additional parameters passed to corrector.
            steps: Number of points of the time grid, so the predictor takes
                `steps - 1` steps. Each step costs one network evaluation for
                `euler_maruyama` and two for `heun`; correctors add `num_steps`
                (default 5) calls per step. If `sample_with` is "ode", this is ignored.
            ts: Time points at which to evaluate the vector field process. If None, the
                estimator's `solve_schedule` with `steps` points is used. If
                `sample_with` is "ode", this is ignored.
            iid_method: Which method to use for computing the score in the iid setting.
                We currently support "fnpe", "gauss", "auto_gauss", "jac_gauss". The
                fnpe method is simple and generally applicable. However, it can become
                inaccurate already for quite a few iid samples (as it based on heuristic
                approximations), and should be used at best only with a `corrector`. The
                "gauss" methods are more accurate, by aiming for an efficient
                approximation of the correct marginal score in the iid case. This
                however requires estimating some hyperparamters, which is done in a
                systematic way in the "auto_gauss" (initial overhead) and "jac_gauss"
                (iterative jacobian computations are expensive). We default to
                "auto_gauss" for these reasons. Note that in order to use the iid
                method, the vector field estimator must support it and have
                SCORE_DEFINED and MARGINALS_DEFINED class attributes set to True.
                iid methods need a posterior built with `sample_with="sde"`. An override
                applies to this call only; without it, the constructor method is used.
            iid_params: Additional parameters passed to the iid method. An override
                applies to this call only; without it, the constructor configuration is
                used, unless `iid_method` switches to another method, which then runs
                with its defaults. See the specific `IIDScoreFunction` child class for
                details.
            guidance_method: Method to guide the diffusion process. If None, no guidance
                is used. `affine_classifier_free` scales and shifts the "likelihood" or
                "prior" score contribution, e.g. to shrink the variance of the
                likelihood ("super" conditioning). `universal` guides the diffusion
                process with a general guidance function. `interval` is an instance of
                that, which constrains the parameters to given bounds. `prior_guide`
                replaces the training prior with another prior. Guidance needs a
                posterior built with `sample_with="sde"`.
            guidance_params: Additional parameters passed to the guidance method, as
                a dict of the fields of the method's config class:
                `AffineClassifierFreeGuidanceConfig`, `UniversalGuidanceConfig`,
                `IntervalGuidanceConfig` or `PriorGuideConfig`.
            max_sampling_batch_size: Maximum batch size for sampling.
                If not provided, uses the value specified at initialization.
            show_progress_bars: Whether to show a progress bar during sampling.
            reject_outside_prior: If True (default), rejection sampling is used to
                ensure samples lie within the prior support. If False, samples are drawn
                directly from the ODE/SDE sampler without rejection, which is faster but
                may include samples outside the prior support.
            max_sampling_time: Optional maximum allowed sampling time in seconds.
                If exceeded, sampling is aborted and a RuntimeError is raised. The
                limit is checked between sampling batches, so a running batch is not
                interrupted. Only applies when `reject_outside_prior=True` (no
                effect otherwise since direct sampling does not use rejection).
            return_partial_on_timeout: If True and `max_sampling_time` is exceeded,
                return the samples collected so far instead of raising a RuntimeError.
                A warning will be issued. Only applies when `reject_outside_prior=True`
                (default).
        """

        x = self._x_else_default_x(x)
        self._check_x(x, guidance_method=guidance_method)
        is_iid = x.shape[0] > 1
        effective_iid_method = (
            iid_method if iid_method is not None else self._initial_iid_method
        )
        if iid_params is not None:
            effective_iid_params = iid_params
        elif effective_iid_method != self._initial_iid_method:
            effective_iid_params = {}
        else:
            effective_iid_params = self._initial_iid_params or {}
        self.potential_fn = self.potential_fn.bind(
            x,
            x_is_iid=is_iid,
            iid_method=effective_iid_method,
            iid_params=effective_iid_params,
            guidance_method=guidance_method,
            guidance_params=guidance_params,
        )

        num_samples = torch.Size(sample_shape).numel()
        if num_samples == 0:
            return torch.empty(
                (*sample_shape, *self.vector_field_estimator.input_shape),
                device=self._device,
            )

        max_sampling_batch_size = (
            self.max_sampling_batch_size
            if max_sampling_batch_size is None
            else max_sampling_batch_size
        )

        if self.sample_with == "ode":
            if reject_outside_prior:
                samples, _ = rejection.accept_reject_sample(
                    proposal=self.sample_via_ode,
                    accept_reject_fn=lambda theta: within_support(self.prior, theta),
                    num_samples=num_samples,
                    show_progress_bars=show_progress_bars,
                    max_sampling_batch_size=max_sampling_batch_size,
                    max_sampling_time=max_sampling_time,
                    return_partial_on_timeout=return_partial_on_timeout,
                    low_acceptance_hint=_LEAKAGE_HINT,
                )
            else:
                # Bypass rejection sampling entirely.
                samples = self.sample_via_ode(torch.Size([num_samples]))
        elif self.sample_with == "sde":
            proposal_sampling_kwargs = {
                "predictor": predictor,
                "corrector": corrector,
                "predictor_params": predictor_params,
                "corrector_params": corrector_params,
                "steps": steps,
                "ts": ts,
                "max_sampling_batch_size": max_sampling_batch_size,
                "show_progress_bars": show_progress_bars,
            }
            if reject_outside_prior:
                samples, _ = rejection.accept_reject_sample(
                    proposal=self._sample_via_diffusion,
                    accept_reject_fn=lambda theta: within_support(self.prior, theta),
                    num_samples=num_samples,
                    show_progress_bars=show_progress_bars,
                    max_sampling_batch_size=max_sampling_batch_size,
                    proposal_sampling_kwargs=proposal_sampling_kwargs,
                    max_sampling_time=max_sampling_time,
                    return_partial_on_timeout=return_partial_on_timeout,
                    low_acceptance_hint=_LEAKAGE_HINT,
                )
            else:
                # Bypass rejection sampling entirely.
                samples = self._sample_via_diffusion(
                    (num_samples,),
                    **proposal_sampling_kwargs,
                )
        else:
            raise ValueError(
                "Expected sample_with to be 'ode' or 'sde', but got "
                f"{self.sample_with}."
            )

        if not reject_outside_prior:
            warn_if_outside_prior_support(self.prior, samples)

        if (
            samples.ndim == len(self.vector_field_estimator.input_shape) + 2
            and samples.shape[1] == 1
        ):
            samples = samples[:, 0]
        return reshape_to_sample_shape(samples, sample_shape)

    def _sample_via_diffusion(
        self,
        sample_shape: Shape = torch.Size(),
        predictor: Union[str, Predictor] = "euler_maruyama",
        corrector: Optional[Union[str, Corrector]] = None,
        predictor_params: Optional[Dict] = None,
        corrector_params: Optional[Dict] = None,
        steps: int = 500,
        ts: Optional[Tensor] = None,
        max_sampling_batch_size: Optional[int] = None,
        show_progress_bars: bool = True,
        save_intermediate: bool = False,
        **kwargs,
    ) -> Tensor:
        r"""Return samples from posterior distribution $p(\theta|x)$.

        NOTE: this method can be unsupported for some vector field estimators, e.g.,
        if the vector field estimator was trained with a custom flow matching routine
        for which the corresponding score is not defined.

        Args:
            sample_shape: Shape of the samples to be drawn.
            predictor: The predictor for the diffusion-based sampler. Can be a string or
                a custom predictor following the API in `sbi.samplers.score.predictors`.
                Currently, `euler_maruyama` and `heun` are implemented.
            corrector: The corrector for the diffusion-based sampler: None, `langevin`
                or `gibbs`.
            steps: Number of points of the time grid, so the predictor takes
                `steps - 1` steps. Each step costs one network evaluation for
                `euler_maruyama` and two for `heun`; correctors add `num_steps`
                (default 5) calls per step.
            ts: Time points at which to evaluate the diffusion process. If None,
                uses the solve_schedule() specific to the estimator.
            max_sampling_batch_size: Maximum batch size for sampling.
                If not provided, uses the value specified at initialization.
            show_progress_bars: Whether to show a progress bar during sampling.
            save_intermediate: Whether to save intermediate results of the diffusion
                process. If True, the returned tensor has shape
                `(*sample_shape, steps, *input_shape)`.
        """

        if not self.vector_field_estimator.SCORE_DEFINED:
            raise ValueError(
                "The vector field estimator does not support the 'sde' sampling method."
            )

        total_samples_needed = torch.Size(sample_shape).numel()

        # Determine effective batch size for sampling
        effective_batch_size = (
            self.max_sampling_batch_size
            if max_sampling_batch_size is None
            else max_sampling_batch_size
        )
        # Ensure we don't use larger batches than total samples needed
        effective_batch_size = min(effective_batch_size, total_samples_needed)

        if ts is None:
            ts = self.vector_field_estimator.solve_schedule(steps)
        ts = ts.to(self.device)

        # Initialize the diffusion sampler
        diffuser = Diffuser(
            self.potential_fn,
            predictor=predictor,
            corrector=corrector,
            predictor_params=predictor_params,
            corrector_params=corrector_params,
        )

        # Calculate how many batches we need
        num_batches = math.ceil(total_samples_needed / effective_batch_size)

        # Generate samples in batches
        all_samples = []
        samples_generated = 0

        for _ in range(num_batches):
            # Calculate how many samples to generate in this batch
            remaining_samples = total_samples_needed - samples_generated
            current_batch_size = min(effective_batch_size, remaining_samples)

            # Generate samples for this batch
            batch_samples = diffuser.run(
                num_samples=current_batch_size,
                ts=ts,
                show_progress_bars=show_progress_bars,
                save_intermediate=save_intermediate,
            )

            all_samples.append(batch_samples)
            samples_generated += current_batch_size

        # Concatenate all batches and ensure we return exactly the requested number
        samples = torch.cat(all_samples, dim=0)[:total_samples_needed]

        # The final step is in the last `num_xos` entries, also with save_intermediate.
        final_samples = samples[:, -diffuser.num_xos :]
        finite_samples = torch.isfinite(final_samples).flatten(2).all(-1)
        if not finite_samples.any(0).all():
            message = (
                "No finite sample after diffusion sampling: for at least one "
                "observation, every sample has NaN or infinite entries. This may "
                "indicate numerical instability in the vector field."
            )
            num_iid = self.potential_fn.num_iid_observations
            if self.potential_fn.iid_method == "fnpe" and num_iid > 1:
                message += (
                    " With iid_method='fnpe', the sampler steps become unstable for "
                    f"many iid observations ({num_iid} here). Use "
                    "iid_method='auto_gauss', or increase `steps` (or use a finer "
                    "`ts`); the number of steps needed grows with the number of "
                    "observations."
                )
            raise RuntimeError(message)

        if self.vector_field_estimator.compose_enabled:
            samples = self.vector_field_estimator.from_z(samples)

        return samples

    def sample_via_ode(
        self,
        sample_shape: Shape = torch.Size(),
        **kwargs,
    ) -> Tensor:
        r"""
        Return samples from posterior distribution with probability flow ODE.

        This builds the probability flow ODE and then samples from the corresponding
        flow.

        Args:
            sample_shape: The shape of the samples to be returned.
            **kwargs: Additional keyword arguments for the ODE solver that
                depend on the used ODE backend.

        Returns:
            Samples from the approximated posterior distribution
                :math:`\theta \sim p(\theta|x)`.
        """
        num_samples = torch.Size(sample_shape).numel()

        samples = self.potential_fn.neural_ode(self.potential_fn.x_o, **kwargs).sample(
            torch.Size((num_samples,))
        )

        if self.vector_field_estimator.compose_enabled:
            samples = self.vector_field_estimator.from_z(samples)

        return samples

    def log_prob(
        self,
        theta: Tensor,
        x: Optional[Tensor] = None,
        track_gradients: bool = False,
        ode_kwargs: Optional[Dict] = None,
        norm_posterior: bool = True,
        leakage_correction_params: Optional[dict] = None,
    ) -> Tensor:
        r"""Returns the log-probability of the posterior $p(\theta|x)$.

        This requires building and evaluating the probability flow ODE.

        For iid `x` (batch size > 1), the log-probability is only defined up to a
        constant: it combines the single-observation posteriors as
        $p(\theta)^{1-n} \prod_i p(\theta|x_i)$ and drops the evidence ratio.

        Args:
            theta: Parameters $\theta$.
            x: Observed data $x_o$. If None, the default $x_o$ is used.
            track_gradients: Whether the returned tensor supports tracking gradients.
                This can be helpful for e.g. sensitivity analysis, but increases memory
                consumption.
            ode_kwargs: Additional keyword arguments for the ODE solver.
            norm_posterior: Whether to divide by the probability mass of the ODE
                density inside the prior support, estimated with ODE samples. Has
                no effect for unbounded priors or iid `x`.
            leakage_correction_params: A `dict` of keyword arguments to override the
                default values of `leakage_correction()`.

        Returns:
            `(len(θ),)`-shaped log posterior probability $\log p(\theta|x)$ for θ in the
            support of the prior, -∞ (corresponding to 0 probability) outside.
        """
        x = self._x_else_default_x(x)
        is_iid = x.shape[0] > 1
        if self.vector_field_estimator.compose_enabled and is_iid:
            raise NotImplementedError(
                "compose_standardization does not yet support iid (x with batch>1) "
                "log_prob. Use a single observation, or disable "
                "compose_standardization."
            )
        self.potential_fn = self.potential_fn.bind(
            x, x_is_iid=is_iid, **(ode_kwargs or {})
        )

        theta = self._theta_batched(theta)
        log_prob = self.potential_fn(
            theta.to(self._device),
            track_gradients=track_gradients,
        )
        if is_iid:
            warnings.warn("The log-probability is unnormalized!", stacklevel=2)
        elif norm_posterior:
            mass = self.leakage_correction(
                x=x, ode_kwargs=ode_kwargs, **(leakage_correction_params or {})
            )
            log_prob = _normalize_by_support_mass(log_prob, mass)
        return log_prob

    def sample_and_log_prob(
        self,
        sample_shape: Shape = torch.Size(),
        x: Optional[Tensor] = None,
        reject_outside_prior: bool = True,
        norm_posterior: bool = True,
        ode_kwargs: Optional[Dict] = None,
        leakage_correction_params: Optional[dict] = None,
        max_sampling_batch_size: Optional[int] = None,
        show_progress_bars: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        r"""Return samples from the probability flow ODE and their log-probability.

        If no sample can be rejected, i.e. for a prior with unbounded support or
        with `reject_outside_prior=False`, one ODE solve gives both: it integrates
        the divergence of the vector field alongside the samples. Otherwise, as
        `sample()` followed by `log_prob()`, the samples are drawn and rejected with
        the cheaper solve without the divergence, and only the accepted ones get a
        log-probability. The samples always come from the probability flow ODE,
        also for a posterior built with `sample_with="sde"`.

        Args:
            sample_shape: Shape of the samples to be drawn.
            x: Observed data $x_o$, a single observation. If None, the default $x_o$
                is used.
            reject_outside_prior: If True (default), samples outside the prior
                support are rejected and redrawn. If False, they are returned with
                log-probability -∞.
            norm_posterior: Whether to divide by the probability mass of the ODE
                density inside the prior support, as in `log_prob()`.
            ode_kwargs: Additional keyword arguments for the ODE solver.
            leakage_correction_params: A `dict` of keyword arguments to override the
                default values of `leakage_correction()`.
            max_sampling_batch_size: Maximum batch size for sampling. If not
                provided, uses the value specified at initialization.
            show_progress_bars: Whether to show a progress bar during rejection
                sampling.

        Returns:
            Samples of shape `(*sample_shape, *input_shape)` and their log posterior
            probability of shape `sample_shape`.
        """
        x = self._x_else_default_x(x)
        if x.shape[0] > 1:
            raise ValueError(
                "sample_and_log_prob() supports a single observation. For iid "
                "observations, the log-probability is only defined up to a constant; "
                "use sample() and log_prob() instead."
            )
        ode_kwargs = ode_kwargs or {}
        self.potential_fn = self.potential_fn.bind(x, **ode_kwargs)
        estimator = self.vector_field_estimator
        input_shape = estimator.input_shape
        num_samples = torch.Size(sample_shape).numel()
        if num_samples == 0:
            return (
                torch.empty((*sample_shape, *input_shape), device=self._device),
                torch.empty(sample_shape, device=self._device),
            )
        batch_size = max_sampling_batch_size or self.max_sampling_batch_size
        log_prob_kwargs = dict(
            x=x,
            ode_kwargs=ode_kwargs or None,
            norm_posterior=norm_posterior,
            leakage_correction_params=leakage_correction_params,
        )

        can_reject = reject_outside_prior and (
            prior_support_is_bounded(self.prior) is not False
            or has_prior_restriction(self.prior)
        )
        if can_reject:
            # The solve with the divergence costs several times the one without, so
            # rejected samples must not get it.
            theta, _ = rejection.accept_reject_sample(
                proposal=self.sample_via_ode,
                accept_reject_fn=lambda theta: within_support(self.prior, theta),
                num_samples=num_samples,
                show_progress_bars=show_progress_bars,
                max_sampling_batch_size=batch_size,
                proposal_sampling_kwargs=ode_kwargs,
                low_acceptance_hint=_LEAKAGE_HINT,
            )
            theta = theta[:, 0]
            log_prob = self.log_prob(theta, **log_prob_kwargs)
        else:
            flow = self.potential_fn.neural_ode(self.potential_fn.x_o, **ode_kwargs)
            thetas, log_probs = [], []
            for start in range(0, num_samples, batch_size):
                batch_shape = torch.Size([min(batch_size, num_samples - start)])
                with torch.no_grad():
                    theta, log_prob = flow.rsample_and_log_prob(batch_shape)
                thetas.append(theta[:, 0])
                log_probs.append(log_prob[:, 0])
            theta, log_prob = torch.cat(thetas), torch.cat(log_probs)
            if estimator.compose_enabled:
                theta = estimator.from_z(theta)
                log_prob = log_prob - estimator.log_abs_det()
            log_prob = log_prob.masked_fill(
                ~within_support(self.prior, theta), -math.inf
            )
            if norm_posterior:
                mass = self.leakage_correction(
                    x=x,
                    ode_kwargs=ode_kwargs or None,
                    **(leakage_correction_params or {}),
                )
                log_prob = _normalize_by_support_mass(log_prob, mass)

        theta = theta.reshape(*sample_shape, *input_shape)
        return theta, log_prob.reshape(sample_shape)

    def log_prob_batched(
        self,
        theta: Tensor,
        x: Optional[Tensor] = None,
        norm_posterior: bool = True,
        track_gradients: bool = False,
        leakage_correction_params: Optional[dict] = None,
        ode_kwargs: Optional[Dict] = None,
    ) -> Tensor:
        r"""Return $\log p(\theta_i|x_i)$ for each pair of parameters and observation.

        Args:
            theta: Parameters of shape `(*sample_shape, batch_dim, *theta_shape)`. A
                `(batch_dim, *theta_shape)` theta is one sample. An observation axis
                of length one broadcasts over `x`.
            x: Observations of shape `(batch_dim, *condition_shape)`. If None, the
                default $x_o$ is used.
            norm_posterior: Whether to divide each value by the mass of its own ODE
                density inside the prior support, estimated with ODE samples (see
                `leakage_correction()`).
            track_gradients: Whether the returned tensor supports tracking gradients.
            leakage_correction_params: A `dict` of keyword arguments to override the
                default values of `leakage_correction()`.
            ode_kwargs: Additional keyword arguments for the ODE solver.

        Returns:
            `(*sample_shape, batch_dim)`-shaped log posterior probability, with
            `sample_shape = (1,)` for a theta without sample axis. It is -inf outside
            the prior support.
        """
        x = self._x_else_default_x(x)
        if self.vector_field_estimator.compose_enabled:
            raise NotImplementedError(
                "compose_standardization does not yet support log_prob_batched. Use "
                "a single observation via log_prob(), or disable "
                "compose_standardization."
            )
        theta = self._theta_batched(theta).to(self._device)
        if theta.ndim == 2:
            theta = theta[None]
        if theta.shape[-2] == 1:
            theta = theta.expand(*theta.shape[:-2], x.shape[0], theta.shape[-1])
        if theta.numel() == 0:
            return torch.empty(theta.shape[:-1], device=self._device, dtype=theta.dtype)
        self.potential_fn = self.potential_fn.bind(x, **(ode_kwargs or {}))

        log_prob = self.potential_fn(theta, track_gradients=track_gradients)

        if norm_posterior:
            mass = self.leakage_correction(
                x=x, ode_kwargs=ode_kwargs, **(leakage_correction_params or {})
            )
            log_prob = _normalize_by_support_mass(log_prob, mass)
        return log_prob

    def leakage_correction(
        self,
        x: Tensor,
        num_rejection_samples: int = 10_000,
        force_update: bool = False,
        ode_kwargs: Optional[Dict] = None,
        max_num_draws: Optional[int] = None,
    ) -> Tensor:
        r"""Return the probability mass of the ODE density inside the prior support.

        The mass is the share of probability flow ODE samples inside the prior
        support. It draws until `num_rejection_samples` samples are inside or
        `max_num_draws` samples are drawn. Without any sample inside, the mass is 0,
        with a warning, and `log_prob()` is NaN inside the prior support. It is 1 for
        unbounded priors. With several observations, each gets its own mass. The
        factors are saved for the last `x` and re-estimated whenever `x`,
        `num_rejection_samples` or `max_num_draws` changes, or for any call with
        `ode_kwargs`.

        Args:
            x: Observations of shape `(num_observations, *condition_shape)`, or a
                single observation.
            num_rejection_samples: Number of ODE samples inside the prior support
                after which the estimate stops.
            force_update: Whether to re-estimate the factor even if it is saved.
            ode_kwargs: Additional keyword arguments for the ODE solver. Must match
                the ones used for the density that is corrected.
            max_num_draws: Number of ODE samples after which the estimate stops,
                whatever it found inside. Defaults to the larger of
                `num_rejection_samples` and 10_000.

        Returns:
            Saved or newly-estimated correction factor: a scalar `Tensor` for one
            observation, a `Tensor` of shape `(num_observations,)` for several.
        """
        x = self._x_else_default_x(x)
        if max_num_draws is None:
            max_num_draws = max(num_rejection_samples, 10_000)
        num_observations = x.shape[0]

        def counts() -> Tuple[Tensor, Tensor]:
            all_observations = self.potential_fn.bind(x, **(ode_kwargs or {}))

            def proposal(num_draws, indices):
                self.potential_fn = all_observations.bind(
                    x[indices], **(ode_kwargs or {})
                )
                return self.sample_via_ode((num_draws,), **(ode_kwargs or {}))

            try:
                return rejection.count_accepted(
                    proposal=proposal,
                    accept_reject_fn=lambda theta: within_support(self.prior, theta),
                    num_xos=num_observations,
                    target_accepted=num_rejection_samples,
                    max_num_draws=max_num_draws,
                    max_sampling_batch_size=self.max_sampling_batch_size,
                )
            finally:
                # Leave all observations bound, not the last chunk.
                self.potential_fn = all_observations

        result = self._cached_leakage_factor(
            x,
            (num_rejection_samples, max_num_draws),
            self.prior,
            counts,
            _LEAKAGE_HINT,
            force_update,
            use_cache=not ode_kwargs,
        )
        return result.expand(num_observations).squeeze(0)

    def sample_batched(
        self,
        sample_shape: torch.Size,
        x: Tensor,
        predictor: Union[str, Predictor] = "euler_maruyama",
        corrector: Optional[Union[str, Corrector]] = None,
        predictor_params: Optional[Dict] = None,
        corrector_params: Optional[Dict] = None,
        steps: int = 500,
        ts: Optional[Tensor] = None,
        max_sampling_batch_size: Optional[int] = None,
        show_progress_bars: bool = True,
        reject_outside_prior: bool = True,
        max_sampling_time: Optional[float] = None,
        return_partial_on_timeout: bool = False,
    ) -> Tensor:
        r"""Given a batch of observations [x_1, ..., x_B] this function samples from
        posteriors $p(\theta|x_1)$, ... ,$p(\theta|x_B)$, in a batched (i.e. vectorized)
        manner.

        Args:
            sample_shape: Desired shape of samples that are drawn from the posterior
                given every observation.
            x: A batch of observations, of shape `(batch_dim, event_shape_x)`.
                `batch_dim` corresponds to the number of observations to be
                drawn.
            predictor: The predictor for the diffusion-based sampler. Can be a string or
                a custom predictor following the API in `sbi.samplers.score.predictors`.
                Currently, `euler_maruyama` and `heun` are implemented.
            corrector: The corrector for the diffusion-based sampler: None, `langevin`
                or `gibbs`.
            predictor_params: Additional parameters passed to predictor.
            corrector_params: Additional parameters passed to corrector.
            steps: Number of points of the time grid, so the predictor takes
                `steps - 1` steps. Each step costs one network evaluation for
                `euler_maruyama` and two for `heun`; correctors add `num_steps`
                (default 5) calls per step.
            ts: Time points at which to evaluate the diffusion process. If None, the
                estimator's `solve_schedule` with `steps` points is used.
            max_sampling_batch_size: Maximum batch size for sampling.
                If not provided, uses the value specified at initialization.
            show_progress_bars: Whether to show sampling progress monitor.
            reject_outside_prior: If True (default), rejection sampling is used to
                ensure samples lie within the prior support. If False, samples are drawn
                directly from the ODE/SDE sampler without rejection, which is faster but
                may include samples outside the prior support.
            max_sampling_time: Optional maximum allowed sampling time in seconds.
                If exceeded, sampling is aborted and a RuntimeError is raised. The
                limit is checked between sampling batches, so a running batch is not
                interrupted. Only applies when `reject_outside_prior=True`.
            return_partial_on_timeout: If True and `max_sampling_time` is exceeded,
                return the samples collected so far instead of raising a RuntimeError.
                A warning will be issued. Only applies when `reject_outside_prior=True`.

        Returns:
            Samples from the posteriors of shape (*sample_shape, B, *input_shape)
        """
        x = self._process_x(x)
        if self.vector_field_estimator.compose_enabled:
            raise NotImplementedError(
                "compose_standardization does not yet support sample_batched "
                "(batched / multi-observation sampling). Use a single observation "
                "via sample(), or disable compose_standardization."
            )
        num_samples = torch.Size(sample_shape).numel()
        condition_dim = len(self.vector_field_estimator.condition_shape)
        batch_shape = x.shape[:-condition_dim]
        batch_size = batch_shape.numel()
        if num_samples == 0:
            return torch.empty(
                (*sample_shape, *batch_shape, *self.vector_field_estimator.input_shape),
                device=self._device,
            )
        self.potential_fn = self.potential_fn.bind(x)

        max_sampling_batch_size = (
            self.max_sampling_batch_size
            if max_sampling_batch_size is None
            else max_sampling_batch_size
        )

        # Adjust max_sampling_batch_size to avoid excessive memory usage
        if max_sampling_batch_size * batch_size > 100_000:
            capped = max(1, 100_000 // batch_size)
            warnings.warn(
                f"Capping max_sampling_batch_size from {max_sampling_batch_size} "
                f"to {capped} to avoid excessive memory usage.",
                stacklevel=2,
            )
            max_sampling_batch_size = capped

        if self.sample_with == "ode":
            if reject_outside_prior:
                samples, _ = rejection.accept_reject_sample(
                    proposal=self.sample_via_ode,
                    accept_reject_fn=lambda theta: within_support(self.prior, theta),
                    num_samples=num_samples,
                    num_xos=batch_size,
                    show_progress_bars=show_progress_bars,
                    max_sampling_batch_size=max_sampling_batch_size,
                    max_sampling_time=max_sampling_time,
                    return_partial_on_timeout=return_partial_on_timeout,
                    low_acceptance_hint=_LEAKAGE_HINT,
                )
            else:
                # Bypass rejection sampling.
                samples = self.sample_via_ode(torch.Size([num_samples]))
            samples = reshape_to_sample_shape(samples, sample_shape)
        elif self.sample_with == "sde":
            proposal_sampling_kwargs = {
                "predictor": predictor,
                "corrector": corrector,
                "predictor_params": predictor_params,
                "corrector_params": corrector_params,
                "steps": steps,
                "ts": ts,
                "max_sampling_batch_size": max_sampling_batch_size,
                "show_progress_bars": show_progress_bars,
            }
            if reject_outside_prior:
                samples, _ = rejection.accept_reject_sample(
                    proposal=self._sample_via_diffusion,
                    accept_reject_fn=lambda theta: within_support(self.prior, theta),
                    num_samples=num_samples,
                    num_xos=batch_size,
                    show_progress_bars=show_progress_bars,
                    max_sampling_batch_size=max_sampling_batch_size,
                    proposal_sampling_kwargs=proposal_sampling_kwargs,
                    max_sampling_time=max_sampling_time,
                    return_partial_on_timeout=return_partial_on_timeout,
                    low_acceptance_hint=_LEAKAGE_HINT,
                )
            else:
                # Bypass rejection sampling.
                samples = self._sample_via_diffusion(
                    (num_samples,), **proposal_sampling_kwargs
                )
            samples = reshape_to_sample_shape(samples, sample_shape)

        if not reject_outside_prior:
            warn_if_outside_prior_support(self.prior, samples)

        return samples

    def map(
        self,
        x: Optional[Tensor] = None,
        num_iter: int = 1000,
        num_to_optimize: int = 1000,
        learning_rate: float = 0.01,
        init_method: Union[str, Tensor] = "posterior",
        num_init_samples: int = 1000,
        save_best_every: int = 1000,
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
            num_to_optimize: From the drawn `num_init_samples`, use the
                `num_to_optimize` with highest log-probability as the initial points
                for the optimization.
            learning_rate: Learning rate of the optimizer.
            init_method: How to select the starting parameters for the optimization. If
                it is a string, it must be `posterior`, which samples the
                posterior `num_init_samples` times. If it is a tensor, the tensor is
                used as the initial locations, so prior-based initialization can be
                done by passing prior samples.
            num_init_samples: Draw this number of samples from the posterior and
                evaluate the log-probability of all of them.
            save_best_every: The best log-probability is computed, saved in the
                `map`-attribute, and printed every `save_best_every`-th iteration.
                Computing the best log-probability creates a significant overhead
                for score-based estimators (thus, the default is `1000`.)
            show_progress_bars: Whether to show a progressbar during sampling from
                the posterior.
            force_update: Whether to re-calculate the MAP when x is unchanged and
                have a cached value.

        Returns:
            The MAP estimate.
        """
        if self.vector_field_estimator.compose_enabled:
            raise NotImplementedError(
                "MAP is not yet supported with compose_standardization. "
                "The potential gradient is computed in standardized z-space, so "
                "gradient ascent in theta-space would be incorrect."
            )

        if x is not None:
            raise ValueError(
                "Passing `x` to `.map()` is no longer supported. "
                "Use `.set_default_x()` to set `x`, and then run `.map()`."
            )

        if self.default_x is None:
            raise ValueError(
                "Default `x` has not been set. "
                "To set the default, use the `.set_default_x()` method."
            )
        _require_one_observation(
            self.default_x.shape[0],
            "`map()` of a vector field posterior",
            "Set one observation with `set_default_x()`.",
        )

        if self._map is None or force_update:
            # rebuild coarse flow fast for MAP optimization.
            self.potential_fn = self.potential_fn.bind(
                self.default_x, atol=1e-2, rtol=1e-3, exact=True
            )
            callable_potential_fn = CallableDifferentiablePotentialFunction(
                self.potential_fn
            )
            self._map = gradient_ascent(
                potential_fn=callable_potential_fn,
                inits=self._map_inits(
                    init_method,
                    num_init_samples,
                    show_progress_bars=show_progress_bars,
                ),
                theta_transform=self.theta_transform,
                num_iter=num_iter,
                num_to_optimize=num_to_optimize,
                learning_rate=learning_rate,
                save_best_every=save_best_every,
                show_progress_bars=show_progress_bars,
            )[0]

        return self._map
