# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import warnings
from typing import Any, Dict, List, Literal, Optional, Self, Tuple, Union

import torch
from torch import Tensor, nn
from torch.distributions import Distribution
from zuko.distributions import NormalizingFlow

from sbi.inference.potentials.base_potential import (
    _UNSET,
    BasePotential,
    _DeprecatedXo,
    resolve_track_gradients,
    unpaired_batch_error,
)
from sbi.inference.potentials.vector_field_adaptor import (
    CombinedIIDScore,
    get_guidance_method,
    get_iid_method,
)
from sbi.neural_nets.estimators import ConditionalVectorFieldEstimator
from sbi.neural_nets.estimators.shape_handling import (
    reshape_to_batch_event,
    reshape_to_sample_batch_event,
)
from sbi.samplers.ode_solvers import build_neural_ode
from sbi.samplers.rejection.rejection import count_accepted
from sbi.sbi_types import TorchTransform
from sbi.utils.sbiutils import (
    ImproperEmpirical,
    mcmc_transform,
    prior_support_is_bounded,
    within_support,
)
from sbi.utils.torchutils import ensure_theta_batched


class VectorFieldBasedPotential(BasePotential):
    def __init__(
        self,
        vector_field_estimator: ConditionalVectorFieldEstimator,
        prior: Optional[Distribution],  # type: ignore
        x_o: _DeprecatedXo = _UNSET,
        device: Union[str, torch.device] = "cpu",
        iid_method: Literal["fnpe", "gauss", "auto_gauss", "jac_gauss"] = "auto_gauss",
        iid_params: Optional[Dict[str, Any]] = None,
        neural_ode_backend: Literal["zuko"] = "zuko",
        neural_ode_kwargs: Optional[Dict[str, Any]] = None,
    ):
        r"""
        Potential class for vector field estimators. Implements the potential function
        via the probability flow ODE and the gradient via the score estimator. If
        the vector field estimator does not define the score (SCORE_DEFINED = False),
        the gradient is not available and an error is raised.

        For iid observations, the potential is unnormalized: it combines the
        single-observation posteriors as $p(\theta)^{1-n} \prod_i p(\theta|x_i)$.

        Args:
            vector_field_estimator: The neural network modelling the vector field.
            prior: The prior distribution.
            x_o: Deprecated, will be removed in sbi 0.29. Use `bind(x_o)` instead.
            device: The device on which to evaluate the potential.
            iid_method: Which method to use for computing the score in the iid setting.
                We currently support "fnpe", "gauss", "auto_gauss", "jac_gauss".
            iid_params: Parameters for the iid method, for arguments see
                `IIDScoreFunction`.
            neural_ode_backend: The backend to use for the neural ODE. Currently,
                only "zuko" is supported.
            neural_ode_kwargs: Additional keyword arguments for the neural ODE.
        """
        self.vector_field_estimator = vector_field_estimator
        self.vector_field_estimator.eval()
        self.iid_method = iid_method
        self.iid_params = iid_params
        self.guidance_method: Optional[str] = None
        self.guidance_params: Optional[Dict[str, Any]] = None
        self.neural_ode_backend = neural_ode_backend

        neural_ode_kwargs = neural_ode_kwargs or {}
        self.neural_ode = build_neural_ode(
            self.vector_field_estimator.ode_fn,
            self.vector_field_estimator.net,
            self.vector_field_estimator.mean_base,
            self.vector_field_estimator.std_base,
            self.vector_field_estimator.condition_shape,
            backend=neural_ode_backend,
            t_min=self.vector_field_estimator.t_min,
            t_max=self.vector_field_estimator.t_max,
            **neural_ode_kwargs,
        )

        super().__init__(prior, x_o, device=device)
        self._x_is_iid = False
        if self._x_o is not None:  # Deprecated `x_o`, removed in sbi 0.29.
            self.flow = self.rebuild_flow()

    @property
    def x_embedding_net(self) -> nn.Module:
        """Return the net embedding `x`: the estimator's condition is `x`."""
        return self.vector_field_estimator.embedding_net

    @property
    def iid_breaks_normalization(self) -> bool:
        """The density combined from the iid scores of several observations is
        unnormalized."""
        return True

    @torch.no_grad()
    def log_normalization_constant(self, num_samples: int) -> Optional[Tensor]:
        """Return the log mass of the potential inside the prior support.

        The flow density is normalized, but `__call__` masks it to the prior
        support, which leaves the truncated mass. Drawing from the flow gives that
        mass directly, and stays accurate when the flow is much narrower than a
        bounded prior. Returns None for several observations, whose product the
        ensemble estimates from the prior instead, and if no flow draw reaches the
        support.
        """
        if self._x_o is None or self.num_iid_observations > 1:
            return None
        if prior_support_is_bounded(self.prior) is False:
            return torch.zeros((), device=self.device)

        def proposal(num_draws: int, indices: Tensor) -> Tensor:
            draws = self.flow.sample((num_draws,))
            if self.vector_field_estimator.compose_enabled:
                draws = self.vector_field_estimator.from_z(draws)
            return draws[:, None, :].expand(-1, indices.numel(), -1)

        accepted, drawn = count_accepted(
            proposal=proposal,
            accept_reject_fn=lambda theta: within_support(self.prior, theta),
            num_xos=1,
            target_accepted=num_samples,
            max_num_draws=max(num_samples, 1_000_000),
        )
        mass = accepted.float() / drawn.float()
        if not (mass > 0).all():
            return None
        return mass.log().mean().to(self.device)

    @property
    def x_event_shape(self) -> torch.Size:
        """Shape of one observation: the condition shape of the estimator."""
        return self.vector_field_estimator.condition_shape

    @property
    def num_iid_observations(self) -> int:
        """Number of iid observations combined: batch size of `x_o` if iid, else 1."""
        if self._x_o is None or not self.x_is_iid:
            return 1
        return self._x_o.shape[0]

    @property
    def init_std_scale(self) -> float:
        """Initial noise scale: 1/sqrt(N) for fnpe with N iid observations, else 1.

        Assumes the default fnpe prior weight, which is zero at `t_max`.
        """
        if self.iid_method == "fnpe":
            return self.num_iid_observations**-0.5
        return 1.0

    def to(self, device: Union[str, torch.device]) -> Self:
        """Move the vector field estimator, its ODE, the prior and x_o to `device`.

        Args:
            device: Device to move the potential to.

        Returns:
            Self for method chaining.
        """
        super().to(device)
        self.__dict__.pop("_guided_estimators", None)
        self.vector_field_estimator.to(self.device)
        self.neural_ode.to(self.device)
        # Cached flows hold x_o and the ODE's base distribution of the old device.
        flow_kwargs = getattr(self, "_flow_kwargs", {})
        if self._x_o is not None:
            if getattr(self, "flow", None) is not None:
                self.flow = self.rebuild_flow(**flow_kwargs)
            if getattr(self, "flows", None) is not None:
                self.flows = self.rebuild_flows_for_batch(**flow_kwargs)
        return self

    def set_x(
        self,
        x_o: Optional[Tensor],
        x_is_iid: Optional[bool] = False,
        iid_method: Optional[str] = None,
        iid_params: Optional[Dict[str, Any]] = None,
        guidance_method: Optional[str] = None,
        guidance_params: Optional[Dict[str, Any]] = None,
        **ode_kwargs,
    ):
        """
        Set the observed data and whether it is IID.

        Rebuilds the continuous normalizing flow if the observed data is set.

        DEPRECATED: Use bind() instead. This method delegates to bind() internally.
        It will be removed in a future release.
        Args:
            x_o: The observed data.
            x_is_iid: Whether the observed data is IID (if batch_dim>1).
            iid_method: Which method to use for computing the score in the iid setting.
                We currently support "fnpe", "gauss", "auto_gauss", "jac_gauss".
            iid_params: Parameters for the iid method, for arguments see
                `IIDScoreFunction`.
            ode_kwargs: Additional keyword arguments for the neural ODE.
        """

        warnings.warn(
            "`set_x()` is deprecated and will be removed in sbi 0.29. Use `bind()`.",
            FutureWarning,
            stacklevel=2,
        )
        bound = self.bind(
            x_o,
            x_is_iid=x_is_iid,
            iid_method=iid_method,
            iid_params=iid_params,
            guidance_method=guidance_method,
            guidance_params=guidance_params,
            **ode_kwargs,
        )
        self._x_o = bound._x_o
        self._x_is_iid = bound._x_is_iid
        self.iid_method = bound.iid_method
        self.iid_params = bound.iid_params
        self.guidance_method = bound.guidance_method
        self.guidance_params = bound.guidance_params
        self.__dict__.pop("_guided_estimators", None)
        self._flow_kwargs = bound._flow_kwargs
        if not bound._x_is_iid and (bound._x_o is not None):
            self.flow = bound.flow
        elif bound._x_o is not None:
            self.flows = bound.flows

    def bind(
        self,
        x_o: Optional[Tensor],
        x_is_iid: bool = False,
        iid_method: Optional[str] = None,
        iid_params: Optional[Dict[str, Any]] = None,
        guidance_method: Optional[str] = None,
        guidance_params: Optional[Dict[str, Any]] = None,
        **ode_kwargs,
    ) -> "VectorFieldBasedPotential":
        """Create new potential with x bound, without mutable state.

        With a single observation, `x_is_iid=True` is the same as `False`.
        Without `iid_params`, the configured ones are kept unless `iid_method`
        switches to another method, which then runs with its defaults.
        """
        x_o = self._prepare_x_o(x_o)
        if iid_params is None and iid_method in (None, self.iid_method):
            iid_params = self.iid_params
        if x_o is not None and x_o.shape[0] == 1:
            x_is_iid = False
        improper_prior = isinstance(self.prior, ImproperEmpirical)
        if improper_prior and x_o is not None and x_is_iid:
            raise ValueError(
                "Several iid observations need the prior that the parameters were "
                "simulated from, not the improper prior. Pass it at initialization "
                "or to `build_posterior(prior=prior)`."
            )
        if improper_prior and guidance_method == "affine_classifier_free":
            raise ValueError(
                "Classifier-free guidance needs the prior that the parameters were "
                "simulated from, not the improper prior. Pass it at initialization "
                "or to `build_posterior(prior=prior)`."
            )
        # IID and guidance require transforming the prior to standardized space.
        if self.vector_field_estimator.compose_enabled:
            if x_is_iid:
                raise NotImplementedError(
                    "compose_standardization does not yet support iid (x with "
                    "batch>1). Use a single observation, or disable "
                    "compose_standardization."
                )
            if guidance_method is not None:
                raise NotImplementedError(
                    "compose_standardization does not yet support guided sampling. "
                    "Disable guidance, or disable compose_standardization."
                )
        bound = VectorFieldBasedPotential(
            vector_field_estimator=self.vector_field_estimator,
            prior=self.prior,
            device=self.device,
            iid_method=iid_method if iid_method is not None else self.iid_method,
            iid_params=iid_params,
            neural_ode_backend=self.neural_ode_backend,
        )
        bound.neural_ode.params.update(self.neural_ode.params)
        bound._x_o = x_o
        bound._x_is_iid = x_is_iid
        bound.guidance_method = guidance_method
        bound.guidance_params = guidance_params
        # Kept so that `to()` rebuilds the flows with the same ODE options.
        bound._flow_kwargs = ode_kwargs
        if not x_is_iid and (bound._x_o is not None):
            bound.flow = bound.rebuild_flow(**ode_kwargs)
        elif bound._x_o is not None:
            bound.flows = bound.rebuild_flows_for_batch(**ode_kwargs)
        return bound

    def __call__(
        self,
        theta: Tensor,
        track_gradients: Optional[bool] = None,
    ) -> Tensor:
        """
        Return the potential (posterior log prob) via probability flow ODE.

        Args:
            theta: The parameters at which to evaluate the potential. Without iid
                `x_o`, the second to last axis pairs with the observations.
            track_gradients: Whether to track gradients. `None` keeps the caller's
                grad mode.

        Returns:
            The potential function, i.e., the log probability of the posterior.
        """

        if self.guidance_method is not None:
            raise NotImplementedError(
                "Potential evaluation for guidance is not supported yet."
            )
        x_o = self.x_o  # Raises if no `x_o` is bound.

        with torch.set_grad_enabled(resolve_track_gradients(track_gradients)):
            theta = ensure_theta_batched(torch.as_tensor(theta))
            if self.x_is_iid:
                theta_density_estimator = reshape_to_sample_batch_event(
                    theta, theta.shape[1:], leading_is_sample=True
                )
            else:
                # theta `(*sample_shape, num_observations, d)` pairs rows with x_o.
                if x_o.shape[0] != 1 and theta.shape[-2] != x_o.shape[0]:
                    raise unpaired_batch_error(theta.shape[-2], x_o.shape[0])
                theta_density_estimator = theta
            self.vector_field_estimator.eval()

            compose = self.vector_field_estimator.compose_enabled
            if compose:
                flow_input = self.vector_field_estimator.to_z(theta_density_estimator)
                log_abs_det = self.vector_field_estimator.log_abs_det()
            else:
                flow_input = theta_density_estimator

            if self.x_is_iid:
                assert self.prior is not None, (
                    "Prior is required for evaluating log_prob with iid observations."
                )
                assert self.flows is not None, (
                    "Flows for each iid x are required for evaluating log_prob."
                )
                num_iid = x_o.shape[0]  # number of iid samples
                iid_posteriors_prob = torch.sum(
                    torch.stack(
                        [flow.log_prob(flow_input).squeeze(-1) for flow in self.flows],
                        dim=0,
                    ),
                    dim=0,
                )
                # Apply the adjustment for iid observations i.e. we have to subtract
                # (num_iid-1) times the log prior.
                log_probs = iid_posteriors_prob - (num_iid - 1) * self.prior.log_prob(
                    theta_density_estimator
                ).squeeze(-1)
            else:
                log_probs = self.flow.log_prob(flow_input)
                if compose:
                    log_probs = log_probs - log_abs_det
            # Force probability to be zero outside prior support.
            in_prior_support = within_support(self.prior, theta)

            masked_log_prob = torch.where(
                in_prior_support,
                log_probs,
                torch.tensor(float("-inf"), dtype=torch.float32, device=self.device),
            )
            return masked_log_prob

    def __getstate__(self) -> Dict[str, Any]:
        # Guided estimators may hold local functions; they are rebuilt on first use.
        state = self.__dict__.copy()
        state.pop("_guided_estimators", None)
        return state

    def gradient(
        self,
        theta: Tensor,
        time: Optional[Tensor] = None,
        track_gradients: bool = False,
    ) -> Tensor:
        r"""Returns the potential function gradient for score-based methods.

        Args:
            theta: The parameters at which to evaluate the potential gradient.
            time: The diffusion time. If None, then `t_min` of the
                self.vector_field_estimator is used
                (i.e. we evaluate the gradient of the actual data distribution).
            track_gradients: Whether to track gradients. Default is False.

        Returns:
            The gradient of the potential function.

        Raises:
            ValueError: If the score is not defined for this vector field estimator.
        """
        if not self.vector_field_estimator.SCORE_DEFINED:
            raise ValueError(
                "Gradient is not available since the score "
                "is not defined for this vector field estimator."
            )

        device = theta.device

        if time is None:
            time = torch.tensor([self.vector_field_estimator.t_min])
        time = time.to(device)

        if self.guidance_method is None:
            vf_estimator = self._combined_estimator(device)
        else:
            # Reused at every step, so that auto_gauss and prior_guide keep their
            # estimates.
            guided = self.__dict__.setdefault("_guided_estimators", {})
            if device not in guided:
                score_wrapper, config_cls = get_guidance_method(self.guidance_method)
                guided[device] = score_wrapper(
                    self._combined_estimator(device),
                    self.prior,
                    config=config_cls(**(self.guidance_params or {})),
                    device=device,
                )
            vf_estimator = guided[device]

        with torch.set_grad_enabled(track_gradients):
            return vf_estimator.score(input=theta, condition=self.x_o, t=time)

    def _combined_estimator(
        self, device: Union[str, torch.device]
    ) -> Union[ConditionalVectorFieldEstimator, CombinedIIDScore]:
        """Return the estimator, or for several iid observations their combined score,
        which guidance then adjusts once."""
        if self.num_iid_observations == 1:
            return self.vector_field_estimator
        assert self.prior is not None, "Prior is required for iid methods."
        iid_method = get_iid_method(self.iid_method)
        return CombinedIIDScore(
            self.vector_field_estimator,
            iid_method(
                self.vector_field_estimator,
                self.prior,
                device=device,
                **(self.iid_params or {}),
            ),
        )

    def rebuild_flow(self, **kwargs) -> NormalizingFlow:
        """
        Rebuilds the continuous normalizing flow. This is used when
        a new default x is set, or to evaluate the log probs at higher precision.
        """
        x_density_estimator = reshape_to_batch_event(
            self.x_o, event_shape=self.vector_field_estimator.condition_shape
        )

        flow = self.neural_ode(x_density_estimator, **kwargs)
        return flow

    def rebuild_flows_for_batch(self, **kwargs) -> List[NormalizingFlow]:
        """
        Rebuilds the continuous normalizing flows for each iid in x_o. This is used when
        a new default x_o is set, or to evaluate the log probs at higher precision.
        """
        flows = []
        for i in range(self.x_o.shape[0]):
            iid_x = self.x_o[i]
            x_density_estimator = reshape_to_batch_event(
                iid_x, event_shape=self.vector_field_estimator.condition_shape
            )

            flow = self.neural_ode(x_density_estimator, **kwargs)
            flows.append(flow)
        return flows


def vector_field_estimator_based_potential(
    vector_field_estimator: ConditionalVectorFieldEstimator,
    prior: Optional[Distribution],
    x_o: _DeprecatedXo = _UNSET,
    enable_transform: bool = True,
    **kwargs,
) -> Tuple[VectorFieldBasedPotential, TorchTransform]:
    r"""Returns the potential function gradient for vector field estimators.

    Args:
        vector_field_estimator: The neural network modelling the vector field.
        prior: The prior distribution.
        x_o: Deprecated, will be removed in sbi 0.29. Use `potential_fn.bind(x_o)`.
        enable_transform: Whether to enable transforms. Not supported yet.
        **kwargs: Additional keyword arguments passed to
            `VectorFieldBasedPotential`.
    Returns:
        The potential function and a transformation that maps
        to unconstrained space.
    """
    device = str(next(vector_field_estimator.parameters()).device)

    potential_fn = VectorFieldBasedPotential(
        vector_field_estimator, prior, x_o, device=device, **kwargs
    )

    if prior is not None:
        theta_transform = mcmc_transform(
            prior, device=device, enable_transform=enable_transform
        )
    else:
        theta_transform = torch.distributions.transforms.identity_transform

    return potential_fn, theta_transform


class DifferentiablePotentialFunction(torch.autograd.Function):
    """
    A wrapper of `VectorFieldBasedPotential` with a custom autograd function
    to compute the gradient of log_prob with respect to theta. Instead of
    backpropagating through the continuous normalizing flow, we use the gradient
    of the score estimator.

    """

    @staticmethod
    def forward(ctx, input, call_function, gradient_function):
        """
        Computes the potential normally.
        """
        # Save the methods as callables
        ctx.call_function = call_function
        ctx.gradient_function = gradient_function
        ctx.save_for_backward(input)

        # Perform the forward computation
        output = call_function(input)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        grad = ctx.gradient_function(input)
        # Match dims
        while len(grad_output.shape) < len(grad.shape):
            grad_output = grad_output.unsqueeze(-1)
        grad_input = grad_output * grad
        return grad_input, None, None


class CallableDifferentiablePotentialFunction:
    """
    This class handles the forward and backward functions from the potential function
    that can be passed to DifferentiablePotentialFunction, as torch.autograd.Function
    only supports static methods, and so it can't be given the potential class directly.
    """

    def __init__(self, vector_field_based_potential: VectorFieldBasedPotential):
        self.vector_field_based_potential = vector_field_based_potential

    def __call__(self, input):
        return DifferentiablePotentialFunction.apply(
            input,
            self.vector_field_based_potential.__call__,
            self.vector_field_based_potential.gradient,
        )
