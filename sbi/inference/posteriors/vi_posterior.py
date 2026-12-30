# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import warnings
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Literal,
    Optional,
    Self,
    Sequence,
    Union,
)

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Distribution, biject_to
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR

from sbi.inference.posteriors.base_posterior import (
    _ONE_AT_A_TIME,
    NeuralPosterior,
    _normalize_by_support_mass,
)
from sbi.utils.pbar import tqdm

if TYPE_CHECKING:
    from sbi.inference.posteriors.posterior_parameters import VIPosteriorParameters
from sbi.inference.potentials.base_potential import BasePotential, CustomPotential
from sbi.neural_nets.estimators.zuko_flow import ZukoUnconditionalFlow
from sbi.neural_nets.factory import ZukoFlowType
from sbi.neural_nets.net_builders.flow import (
    _zuko_hidden_layers,
    build_zuko_flow,
    build_zuko_unconditional_flow,
)
from sbi.samplers.rejection.rejection import accept_reject_sample, count_accepted
from sbi.samplers.vi.vi_divergence_optimizers import (
    get_VI_method,
    raise_if_outside_support,
)
from sbi.samplers.vi.vi_quality_control import (
    QualityControlError,
    get_quality_metric,
)
from sbi.samplers.vi.vi_utils import (
    AdaptedVariationalDistribution,
    LearnableGaussian,
    TransformedConditionalZukoFlow,
    TransformedZukoFlow,
    check_variational_distribution,
    detach_and_deepcopy,
)
from sbi.sbi_types import (
    Shape,
    TorchDistribution,
    TorchTensor,
    TorchTransform,
)
from sbi.utils.restriction_estimator import RestrictedPrior
from sbi.utils.sbiutils import (
    _apply_to_transform,
    _within_base_support,
    has_prior_restriction,
    mcmc_transform,
    prior_support_is_bounded,
    within_support,
)
from sbi.utils.torchutils import (
    atleast_2d_float32_tensor,
    canonical_device,
    infer_tensor_device,
    move_tensors,
    unwrap_mixture_support,
)
from sbi.utils.user_input_checks import maybe_wrap_batched_1d_prior, process_x
from sbi.utils.user_input_checks_utils import move_distribution_to_device

# Supported Zuko flow types for VI (lowercase names)
_ZUKO_FLOW_TYPES = {"maf", "nsf", "naf", "unaf", "nice", "sospf", "gf"}

# Type for supported variational family strings
VariationalFamily = Literal[
    "maf", "nsf", "naf", "unaf", "nice", "sospf", "gf", "gaussian", "gaussian_diag"
]

# Type for the q parameter in VIPosterior
QType = Union[VariationalFamily, Distribution, "VIPosterior", Callable]


def _same_support(prior: Distribution, other: Distribution) -> bool:
    """Return whether two priors have the same support.

    Bounded supports are compared through their bijection from the real space, the
    map that `mcmc_transform()` builds, on a grid of points.
    """
    if prior.event_shape != other.event_shape:
        return False
    bounded = [prior_support_is_bounded(p) for p in (prior, other)]
    if not any(bounded):
        return True
    if not all(bounded):
        return False
    num_dims = prior.event_shape.numel()
    z = torch.linspace(-5.0, 5.0, 11).unsqueeze(-1).expand(-1, num_dims)
    mapped = []
    for p in (prior, other):
        device = infer_tensor_device(p) or "cpu"
        support = unwrap_mixture_support(p.support, p.event_shape, device)
        mapped.append(biject_to(support)(z.to(device)).cpu().double())
    return torch.allclose(*mapped, rtol=1e-6, atol=0.0)


@dataclass
class _QSpec:
    """Stores how to rebuild the variational distribution.

    Attributes:
        kind: Which variational family `q` was built from.
        flow_type: Zuko flow name, for `kind="flow"`.
        full_covariance: Whether the Gaussian is full-rank, for `kind="gaussian"`.
        builder: The user's own builder function, for `kind="callable"`.
        init_snapshot: Copy of the user's distribution before training, for
            `kind="distribution"`.
    """

    kind: Literal["flow", "gaussian", "callable", "distribution", "instance"]
    flow_type: Optional[str] = None
    full_covariance: Optional[bool] = None
    builder: Optional[Callable] = None
    init_snapshot: Optional[Distribution] = None


class VIPosterior(NeuralPosterior):
    r"""Provides VI (Variational Inference) to sample from the posterior.

    SNLE or SNRE train neural networks to approximate the likelihood (or likelihood
    ratios). ``VIPosterior`` allows learning a tractable variational posterior
    :math:`q(\theta)` which approximates the true posterior
    :math:`p(\theta|x_o)`. After this second training stage, we can produce
    approximate posterior samples by sampling from :math:`q` at no additional cost.

    For additional information, see [1]_ and [2]_.

    References
    ----------

    .. [1] Glöckler, M., Deistler, M., & Macke, J. (2022).
        Variational methods for simulation-based inference.
        https://openreview.net/forum?id=kZ0UYdhqkNY

    .. [2] Wiqvist, S., Frellsen, J., & Picchini, U. (2021).
        Sequential Neural Posterior and Likelihood Approximation.
        https://arxiv.org/abs/2102.06522
    """

    def __init__(
        self,
        potential_fn: Union[BasePotential, CustomPotential],
        prior: Optional[TorchDistribution] = None,  # type: ignore
        q: Optional[QType] = None,
        theta_transform: Optional[TorchTransform] = None,
        vi_method: Optional[Literal["rKL", "fKL", "IW", "alpha"]] = None,
        device: Union[str, torch.device] = "cpu",
        *,
        parameters: Optional[Iterable] = None,
        modules: Optional[Iterable] = None,
        num_transforms: int = 5,
        hidden_features: Union[int, Sequence[int]] = 50,
        z_score_theta: Literal["none", "independent", "structured"] = "independent",
        z_score_x: Literal["none", "independent", "structured"] = "independent",
    ):
        """
        Args:
            potential_fn: The potential function from which to draw samples. Must be a
                `BasePotential` or a `CustomPotential`.
            prior: This is the prior distribution. Note that this is only
                used to check/construct the variational distribution or within some
                quality metrics. Please make sure that this matches with the prior
                within the potential_fn. If `None` is given, we will try to infer it
                from potential_fn or q, if this fails we raise an Error. A copy
                (q is a `VIPosterior`) falls back to the prior of its source. A
                prior with batch shape `(1,)` and no event shape is wrapped to
                return one log-prob per sample.
            q: Variational distribution, either string, `Distribution`, or a
                `VIPosterior` object. This specifies a parametric class of distribution
                over which the best possible posterior approximation is searched. For
                string input, we support normalizing flows [maf, nsf, naf, unaf, nice,
                sospf, gf] via Zuko, and Gaussian families [gaussian, gaussian_diag].
                Note: For 1D problems, prefer "gf" (mixture of Gaussians) or "gaussian"
                as autoregressive flows may be unstable. A flow given here is also
                the flow that `train_amortized()` builds; with "gf", a Gaussian or a
                custom q, pass `flow_type` there. `None` means "nsf".
                You can also specify your own variational family by passing a
                `torch.distributions.Distribution`. Additionally, we allow a `Callable`
                with signature `(event_shape: torch.Size, link_transform:
                TorchTransform, device: str) -> Distribution` for custom flow
                configurations. The
                callable should return a distribution with `sample()` and `log_prob()`
                methods, and should be a module-level function: the posterior keeps it
                in order to rebuild `q`, and a local function or lambda cannot be
                pickled. If q is already a `VIPosterior`, then the arguments will be
                copied from it (relevant for multi-round training).
            theta_transform: Maps form prior support to unconstrained space. The
                inverse is used here to ensure that the posterior support is equal to
                that of the prior. If q is a `VIPosterior`, q keeps the transform of
                its source, and `theta_transform` only sets the space of `map()`.
            vi_method: This specifies the variational methods which are used to fit q to
                the posterior. We currently support [rKL, fKL, IW, alpha]. Note that
                some of the divergences are `mode seeking` i.e. they underestimate
                variance and collapse on multimodal targets (`rKL`, `alpha` for alpha >
                1) and some are `mass covering` i.e. they overestimate variance but
                typically cover all modes (`fKL`, `IW`, `alpha` for alpha < 1).
                Amortized training (train_amortized) supports only `rKL`. Defaults
                to the method of `q` if `q` is a `VIPosterior`, else `rKL`.
            device: Training device, e.g., `cpu`, `cuda` or `cuda:0`. We will ensure
                that all other objects are also on this device.
            parameters: List of parameters of the variational posterior. This is only
                required for user-defined q i.e. if q does not have a `parameters`
                attribute.
            modules: List of modules of the variational posterior. This is only
                required for user-defined q i.e. if q does not have a `modules`
                attribute.
            num_transforms: Number of transforms in the normalizing flow. Used for
                both single-x VI (when q is a string flow type) and amortized VI.
            hidden_features: Hidden-layer widths of each transform's network (an
                int gives two layers). Used for both single-x VI and amortized
                VI. Single-x VI with `q="gf"` builds no such network and ignores
                it.
            z_score_theta: Method for z-scoring θ (parameters). One of "none",
                "independent", "structured". Used for both single-x VI and amortized
                VI. Use "structured" for parameters with correlations.
            z_score_x: Method for z-scoring x (conditioning observation). One of
                "none", "independent", "structured". Only used for amortized VI
                (train_amortized). Use "structured" for structured data like images.
        """
        super().__init__(potential_fn, theta_transform, device)
        if q is None:
            q = "nsf"

        # Especially the prior may be on another device -> move it...
        device = self._device
        # A copy takes its source's link transform in `set_q()`.
        is_copy = isinstance(q, VIPosterior)
        if is_copy:
            # The potential (estimator, prior) and `prior` may be the source's, and
            # moving them to `device` moves them in place.
            potential_prior = getattr(self.potential_fn, "prior", None)
            if canonical_device(self.potential_fn.device) != canonical_device(device):
                self.potential_fn = detach_and_deepcopy(self.potential_fn)
            else:
                self.potential_fn = copy(self.potential_fn)
                if isinstance(potential_prior, Distribution):
                    self.potential_fn.prior = detach_and_deepcopy(potential_prior)
            if prior is potential_prior:
                prior = None
            elif prior is not None:
                prior = detach_and_deepcopy(prior)
        self.potential_fn.device = device
        self.potential_fn.to(device)

        if prior is None:
            potential_prior = getattr(self.potential_fn, "prior", None)
            if isinstance(potential_prior, Distribution):
                prior = potential_prior
            elif is_copy:
                prior = detach_and_deepcopy(q._prior)

        prior = maybe_wrap_batched_1d_prior(prior)
        if prior is None:
            raise ValueError(
                "We could not find a suitable prior distribution within "
                "`potential_fn`. Please explicitly specify a prior."
            )

        if isinstance(prior, RestrictedPrior):
            theta = prior.sample((2,), print_rejected_frac=False)
            log_probs = prior.log_prob(theta, norm_restricted_prior=False)
        else:
            theta = prior.sample((2,))
            log_probs = prior.log_prob(theta) if theta.ndim == 2 else None
        if theta.ndim != 2 or log_probs is None or log_probs.shape != (2,):
            raise ValueError(
                "VIPosterior needs a prior with samples of shape (num_samples, "
                "num_parameters) and one log-prob per sample. For a scalar prior, "
                "give its parameters a length-one axis, e.g. "
                "`Normal(zeros(1), ones(1))`. For multiple independent parameters, "
                "wrap the distribution in `torch.distributions.Independent`."
            )

        self._prior = move_distribution_to_device(prior, device)
        self._optimizer = None

        # Mode tracking: None (not trained), "single_x", or "amortized"
        self._mode: Optional[Literal["single_x", "amortized"]] = None

        # Amortized mode: conditional flow q(θ|x)
        self._amortized_q: Optional[TransformedConditionalZukoFlow] = None

        self._num_transforms: int = num_transforms
        self._hidden_features: Union[int, Sequence[int]] = hidden_features
        self._z_score_theta: Literal["none", "independent", "structured"] = (
            z_score_theta
        )
        self._z_score_x: Literal["none", "independent", "structured"] = z_score_x

        if not is_copy:
            # In contrast to MCMC we want to project into constrained space.
            if theta_transform is None:
                self.link_transform = mcmc_transform(self._prior, device=device).inv
            else:
                self.link_transform = theta_transform.inv

        if parameters is None:
            parameters = []
        if modules is None:
            modules = []
        default_method = q.vi_method if isinstance(q, VIPosterior) else "rKL"
        # MAP follows the link, unless a copy was given a `theta_transform` for it.
        self._map_follows_link = not (is_copy and theta_transform is not None)
        self.set_q(
            q,
            parameters=parameters,
            modules=modules,
        )
        self.set_vi_method(vi_method if vi_method is not None else default_method)
        # MAP optimizes in the unconstrained space in which q is learned.
        if theta_transform is None:
            theta_transform = self.link_transform.inv
        self.theta_transform = theta_transform

        self._purpose = (
            "It provides Variational inference to .sample() from the posterior and "
            "can evaluate the _normalized_ posterior density with .log_prob()."
        )

    def to(self, device: Union[str, torch.device]) -> Self:
        """Move the posterior and its variational distributions to `device` in place.

        The optimizer is reset; `train()` builds a new one.

        Args:
            device: The device to move the posterior to.

        Returns:
            The posterior itself.
        """
        super().to(device)
        device = self._device
        _apply_to_transform(self.link_transform, lambda t: t.to(device))
        self._trained_on = move_tensors(self._trained_on, device)

        if hasattr(self, "_q") and hasattr(self._q, "to"):
            self._q.to(device)  # type: ignore[union-attr]
        if self._amortized_q is not None:
            self._amortized_q.to(device)
        q_spec = getattr(self, "_q_spec", None)
        if q_spec is not None and q_spec.init_snapshot is not None:
            q_spec.init_snapshot = move_distribution_to_device(
                q_spec.init_snapshot, device
            )
        self._optimizer = None
        return self

    def _build_unconditional_flow(
        self,
        flow_type: str,
        num_transforms: Optional[int] = None,
        hidden_features: Optional[Union[int, Sequence[int]]] = None,
        z_score_theta: Optional[Literal["none", "independent", "structured"]] = None,
    ) -> TransformedZukoFlow:
        """Build a Zuko unconditional flow for variational inference.

        The flow is wrapped with TransformedZukoFlow to handle the transformation
        between unconstrained (flow) space and constrained (prior) space. This ensures
        that samples from the flow match the prior's support and log_prob accounts
        for the Jacobian of the transformation.

        Args:
            flow_type: Type of flow, one of ["maf", "nsf", "naf", "unaf", "nice",
                "sospf", "gf"]. For "gaussian"/"gaussian_diag", use LearnableGaussian.
            num_transforms: Number of flow transforms. If None, uses instance default.
            hidden_features: Hidden-layer widths of each transform's network (an
                int gives two layers), ignored by "gf". If None, uses instance
                default.
            z_score_theta: Method for z-scoring theta (parameters). One of
                "independent", "structured", or "none". If None, uses instance default.
                Use "structured" for parameters with correlations.

        Returns:
            TransformedZukoFlow: The constructed flow wrapped with link_transform.

        Raises:
            ValueError: If flow_type is not supported.
        """
        # Fall back to instance attributes
        if num_transforms is None:
            num_transforms = self._num_transforms
        if hidden_features is None:
            hidden_features = self._hidden_features
        if z_score_theta is None:
            z_score_theta = self._z_score_theta

        if flow_type not in _ZUKO_FLOW_TYPES:
            raise ValueError(
                f"Unknown flow type '{flow_type}'. "
                f"Supported types: {sorted(_ZUKO_FLOW_TYPES)} + "
                f"['gaussian', 'gaussian_diag']."
            )

        zuko_flow_type = flow_type.upper()

        # Get prior dimensionality
        prior_dim = self._prior.event_shape[0] if self._prior.event_shape else 1

        # Warn about 1D limitation for autoregressive flows (GF excluded: uses mixtures)
        if prior_dim == 1 and flow_type != "gf":
            warnings.warn(
                f"Using {flow_type.upper()} flow for 1D parameter space. "
                f"Autoregressive normalizing flows may be unstable for 1D VI "
                f"optimization. Consider using q='gaussian' or q='gf' for 1D.",
                UserWarning,
                stacklevel=3,
            )

        # Sample from prior to get batch for dimensionality inference and z-scoring
        # We apply link_transform.inv to map constrained prior samples to unconstrained
        # space (link_transform.forward maps unconstrained -> constrained)
        with torch.no_grad():
            prior_samples = self._prior.sample((1000,))
            batch_theta = self.link_transform.inv(prior_samples)
            assert isinstance(batch_theta, Tensor)  # Type narrowing for pyright

        flow = build_zuko_unconditional_flow(
            which_nf=zuko_flow_type,
            batch_x=batch_theta,
            z_score_x=z_score_theta,  # theta z-scoring passed to Zuko's x parameter
            hidden_features=hidden_features,
            num_transforms=num_transforms,
        )

        # Wrap flow with link_transform to ensure samples are in constrained space
        # The flow operates in unconstrained space, but we want samples/log_probs
        # in constrained space (matching the prior's support)
        transformed_flow = TransformedZukoFlow(
            flow=flow.to(self._device),
            link_transform=self.link_transform,
        )

        return transformed_flow.to(self._device)

    def _build_q_from_spec(self) -> Distribution:
        """Build a fresh variational distribution from `self._q_spec`.

        Returns:
            An untrained `q` of the family originally requested.

        Raises:
            ValueError: If `q` was supplied as an already-built distribution, which does
                not say how to build a new one.
        """
        spec = self._q_spec
        if spec.kind == "flow":
            assert spec.flow_type is not None
            return self._build_unconditional_flow(spec.flow_type)
        if spec.kind == "gaussian":
            return LearnableGaussian(
                dim=self._prior.event_shape[0] if self._prior.event_shape else 1,
                full_covariance=bool(spec.full_covariance),
                link_transform=self.link_transform,
                device=self._device,
            )
        if spec.kind == "callable":
            assert spec.builder is not None
            return spec.builder(
                self._prior.event_shape, self.link_transform, device=self._device
            )
        if spec.kind == "distribution":
            assert spec.init_snapshot is not None
            return detach_and_deepcopy(spec.init_snapshot)
        raise ValueError(
            "Cannot rebuild `q`: it was passed as an already-built distribution, which "
            "does not say how to build a new one. To use `retrain_from_scratch`, pass "
            "`q` as a variational family name, a `Callable`, or a `Distribution`."
        )

    def _build_conditional_flow(
        self,
        theta: Tensor,
        x: Tensor,
        flow_type: ZukoFlowType = ZukoFlowType.NSF,
        num_transforms: int = 2,
        hidden_features: Union[int, Sequence[int]] = 32,
        z_score_theta: Literal["none", "independent", "structured"] = "independent",
        z_score_x: Literal["none", "independent", "structured"] = "independent",
    ) -> TransformedConditionalZukoFlow:
        """Build a conditional Zuko flow for amortized variational inference.

        Args:
            theta: Sample of θ values for z-scoring (batch_size, θ_dim).
            x: Sample of x values for z-scoring (batch_size, x_dim).
            flow_type: Type of flow.
            num_transforms: Number of flow transforms.
            hidden_features: Hidden-layer widths of each transform's network (an
                int gives two layers).
            z_score_theta: Method for z-scoring θ (the parameters being modeled).
                One of "none", "independent", "structured".
            z_score_x: Method for z-scoring x (the conditioning variable).
                One of "none", "independent", "structured". Use "structured" for
                structured data like images.

        Returns:
            TransformedConditionalZukoFlow: The conditional flow q(θ|x) in prior space.
        """
        # The flow models θ in unconstrained space; the wrapper maps it to the prior
        # support so that bounded priors are not evaluated outside their support.
        flow = build_zuko_flow(
            flow_type.value.upper(),
            batch_x=self.link_transform.inv(theta),  # unconstrained θ is modelled
            batch_y=x,  # x is the condition
            z_score_x=z_score_theta,  # z-score for θ (naming mismatch)
            z_score_y=z_score_x,  # z-score for x condition
            num_transforms=num_transforms,
            hidden_features=hidden_features,
        )
        return TransformedConditionalZukoFlow(flow, self.link_transform).to(
            self._device
        )

    @property
    def _theta_prior(self) -> Distribution:
        """The prior given to the constructor, which a callable potential lacks."""
        return self._prior

    @property
    def q(
        self,
    ) -> Union[
        Distribution, ZukoUnconditionalFlow, TransformedZukoFlow, LearnableGaussian
    ]:
        """Returns the variational posterior."""
        return self._q

    @q.setter
    def q(self, q: QType) -> None:
        """Sets the variational distribution.

        If the distribution does not admit access through `parameters` and `modules`
        function, please use `set_q` to explicitly specify the parameters and modules.
        """
        self.set_q(q)

    def set_q(
        self,
        q: QType,
        parameters: Optional[Iterable] = None,
        modules: Optional[Iterable] = None,
    ) -> None:
        """Defines the variational family.

        You can specify over which parameters/modules we optimize. This is required for
        custom distributions which e.g. do not inherit nn.Modules or has the function
        `parameters` or `modules` to give direct access to trainable parameters.
        Further, you can pass a function, which constructs a variational distribution
        if called.

        Args:
            q: Variational distribution, either string, distribution, or a VIPosterior
                object. This specifies a parametric class of distribution over which
                the best possible posterior approximation is searched. For string input,
                we support normalizing flows [maf, nsf, naf, unaf, nice, sospf] via
                Zuko, and simple Gaussian families [gaussian, gaussian_diag] via pure
                PyTorch. You can also specify your own variational family by passing a
                `parameterized` distribution object i.e. a torch.distributions
                Distribution with methods `parameters` returning an iterable of all
                parameters (you can pass them within the parameters/modules attribute).
                Additionally, we allow a `Callable` with signature
                `(event_shape: torch.Size, link_transform: TorchTransform, device: str)
                -> Distribution`, which builds a custom distribution. It should be a
                module-level function: the posterior keeps it in order to rebuild `q`,
                and a local function or lambda cannot be pickled. If q is already
                a `VIPosterior`, then the arguments will be copied from it (relevant
                for multi-round training).

                Note: For 1D parameter spaces, autoregressive normalizing flows
                may be unstable. Consider using `q='gaussian'` or `q='gf'` for 1D.
            parameters: List of parameters associated with the distribution object.
            modules: List of modules associated with the distribution object.

        """
        if parameters is None:
            parameters = []
        if modules is None:
            modules = []
        _flow_types = (ZukoUnconditionalFlow, TransformedZukoFlow, LearnableGaussian)
        if isinstance(q, _flow_types):
            # Nothing records how to build another one, so retraining will refuse.
            self._q_spec = _QSpec(kind="instance")
            self._trained_on = None
        elif isinstance(q, Distribution):
            # Wrapping an already-wrapped `q`, as `retrain_from_scratch` hands back,
            # would apply the link transform twice and break sampling.
            if not isinstance(q, AdaptedVariationalDistribution):
                q = AdaptedVariationalDistribution(
                    q,
                    self._prior,
                    self.link_transform,
                    parameters=parameters,
                    modules=modules,
                )
            self._q_spec = _QSpec(
                kind="distribution", init_snapshot=detach_and_deepcopy(q)
            )
            self._trained_on = None
        elif isinstance(q, (str, Callable)):
            if isinstance(q, str):
                if q in _ZUKO_FLOW_TYPES:
                    self._q_spec = _QSpec(kind="flow", flow_type=q)
                    q = self._build_unconditional_flow(q)
                elif q in ("gaussian", "gaussian_diag"):
                    self._q_spec = _QSpec(
                        kind="gaussian", full_covariance=q == "gaussian"
                    )
                    q = self._build_q_from_spec()
                else:
                    supported = sorted(_ZUKO_FLOW_TYPES) + ["gaussian", "gaussian_diag"]
                    raise ValueError(
                        f"Unknown variational family '{q}'. "
                        f"Supported options: {supported}"
                    )
            else:
                # Callable provided - use as-is
                self._q_spec = _QSpec(kind="callable", builder=q)
                q = self._build_q_from_spec()
            self._trained_on = None
        elif isinstance(q, VIPosterior):
            if not _same_support(self._prior, q._prior):
                raise ValueError(
                    "q is a VIPosterior, whose q and link transform fit its prior's "
                    "support, but this posterior's prior has another support. Start "
                    "with a new q, e.g. q='nsf', instead of copying it."
                )
            # A copy, so that later `set_q` or `to` calls on one posterior stay local
            # to it.
            snapshot = q._q_spec.init_snapshot
            if snapshot is not None:
                snapshot = move_distribution_to_device(
                    detach_and_deepcopy(snapshot), self._device
                )
            self._q_spec = replace(q._q_spec, init_snapshot=snapshot)
            self._trained_on = (
                None if q._trained_on is None else q._trained_on.to(self._device)
            )
            self._mode = getattr(q, "_mode", None)  # Copy mode from source
            self._amortized_q = deepcopy(getattr(q, "_amortized_q", None))
            if self._amortized_q is not None:
                self._amortized_q.to(self._device)
            self.vi_method = q.vi_method  # type: ignore
            self._x = None if q._x is None else q._x.to(self._device)
            self._x_from_potential = q._x_from_potential
            self._map = None
            # `retrain_from_scratch` and `train_amortized` rebuild q from these.
            self._num_transforms = q._num_transforms
            self._hidden_features = q._hidden_features
            self._z_score_theta = q._z_score_theta
            self._z_score_x = q._z_score_x
            self.link_transform = detach_and_deepcopy(q.link_transform)
            _apply_to_transform(self.link_transform, lambda t: t.to(self._device))
            if getattr(self, "_map_follows_link", True):
                self.theta_transform = self.link_transform.inv
            q = detach_and_deepcopy(q.q)
            # Move copied q to self's device (source may be on a different device).
            if hasattr(q, "to"):
                q.to(self._device)  # type: ignore[union-attr]
        # Validate the variational distribution
        if isinstance(q, _flow_types):
            pass  # These are validated during construction
        elif isinstance(q, Distribution):
            check_variational_distribution(q, self._prior)
        else:
            raise ValueError(
                f"Variational distribution must be a Distribution, got {type(q)}. "
                "Please create an issue on github https://github.com/mackelab/sbi/issues"
            )
        self._q = q
        self._leakage_cache = None

    @property
    def vi_method(self) -> str:
        """Variational inference method e.g. one of [rKL, fKL, IW, alpha]."""
        return self._vi_method

    @vi_method.setter
    def vi_method(self, method: str) -> None:
        """See `set_vi_method`."""
        self.set_vi_method(method)

    def set_vi_method(self, method: str) -> "VIPosterior":
        """Sets variational inference method.

        Args:
            method: One of [rKL, fKL, IW, alpha].

        Returns:
            `VIPosterior` for chainable calls.
        """
        self._vi_method = method
        self._optimizer_builder = get_VI_method(method)
        return self

    def _check_x(self, x: Tensor, **kwargs: Any) -> None:
        """Raise if `x` is not the one observation this q answers for."""
        if self._mode == "amortized":
            self._check_num_observations(x.shape[0])
            self._check_condition_shape(x)
        elif not self._is_trained_on(x):
            raise ValueError(
                f"The variational posterior was not fit on the specified "
                f"observation {x}. Please train using posterior.train()."
            )

    def _check_condition_shape(self, x: Tensor) -> None:
        """Raise unless `x` matches the observation shape q was trained on.

        A hand-written potential may declare no shape, and a default `x` may be set
        before training, so `x` is checked where q uses it.
        """
        assert self._amortized_q is not None
        process_x(x, x_event_shape=self._amortized_q.condition_shape)

    def sample(
        self,
        sample_shape: Shape = torch.Size(),
        x: Optional[Tensor] = None,
        show_progress_bars: bool = True,
    ) -> Tensor:
        r"""Draw samples from the variational posterior distribution $p(\theta|x)$.

        For single-x mode (trained via `train()`): samples from q(θ) fit to the training
        context, which may combine several iid observations. For amortized mode (trained
        via `train_amortized()`): samples from q(θ|x) for one observation. Use
        `sample_batched()` to sample one posterior per observation.

        Args:
            sample_shape: Desired shape of samples that are drawn from the posterior.
            x: Conditioning observation. In single-x mode, must match the trained x_o
                (or be None to use the default x, else the trained x_o). In amortized
                mode, one observation, or None to use the default set with
                `set_default_x()`. Use `sample_batched()` for several observations.
            show_progress_bars: Whether to show progress during rejection sampling
                with a `RestrictedPrior`.

        Returns:
            Samples from posterior with shape `(*sample_shape, θ_dim)`.

        Raises:
            ValueError: If mode requirements are not met, or `x` holds several
                observations in amortized mode.
        """
        x = self._x_else_default_x(x)
        self._check_x(x)
        if self._mode == "amortized":
            assert self._amortized_q is not None
            samples = self._amortized_q.sample(torch.Size(sample_shape), condition=x)
            return samples.squeeze(-2)
        samples = self._sample_within_prior(sample_shape, show_progress_bars)
        return samples.reshape((*sample_shape, samples.shape[-1]))

    def _sample_within_prior(
        self, sample_shape: Shape, show_progress_bars: bool
    ) -> Tensor:
        """Draw from q, applying any restriction left out by the link transform."""
        sample_shape = torch.Size(sample_shape)
        if not has_prior_restriction(self._prior):
            return self.q.sample(sample_shape)
        samples, _ = accept_reject_sample(
            proposal=self.q.sample,
            accept_reject_fn=lambda theta: within_support(self._prior, theta),
            num_samples=sample_shape.numel(),
            suggest_sampling_options=False,
            show_progress_bars=show_progress_bars,
        )
        return samples

    def sample_batched(
        self,
        sample_shape: Shape,
        x: Tensor,
        max_sampling_batch_size: int = 10000,
        show_progress_bars: bool = True,
    ) -> Tensor:
        """Sample one posterior for each observation in a batch.

        Amortized mode processes all observations in parallel through the conditional
        flow. Single-x mode raises NotImplementedError because q(θ) is fit to one
        observed data set.

        Args:
            sample_shape: Number of samples per observation.
            x: Batch of observations of shape `(num_observations, *x_event_shape)`.
            max_sampling_batch_size: Unused for amortized mode (no batching needed).
            show_progress_bars: Unused for amortized mode.

        Returns:
            Samples of shape `(*sample_shape, num_observations, θ_dim)`, one posterior
            per observation.

        Raises:
            NotImplementedError: If called in single-x mode.
        """
        if self._mode == "amortized":
            assert self._amortized_q is not None
            x = self._process_x(x)
            self._check_condition_shape(x)
            return self._amortized_q.sample(torch.Size(sample_shape), condition=x)
        raise NotImplementedError(
            "Batched sampling is not implemented for single-x VI mode, because q "
            "is fit to one observed data set. Use train_amortized() to train an "
            "amortized posterior, or train a posterior for each observation."
        )

    def log_prob(
        self,
        theta: Tensor,
        x: Optional[Tensor] = None,
        track_gradients: bool = False,
        leakage_correction_params: Optional[Dict[str, int]] = None,
    ) -> Tensor:
        r"""Return the log-probability of θ under the variational posterior.

        For single-x mode: returns log q(θ) for the fit context, which may combine
        several iid observations. For amortized mode: returns log q(θ|x) for one
        observation, using `x` or the default set with `set_default_x()`. Use
        `log_prob_batched()` to evaluate several observations.
        In single-x mode with a `RestrictedPrior`, the mass of q inside the
        restriction is estimated from draws and cached for the current observation.

        Args:
            theta: Parameters to evaluate, shape `(*sample_shape, θ_dim)`.
            x: Observation. In single-x mode, must match the trained x_o (or be None).
                In amortized mode, one observation, or None to use the default set with
                `set_default_x()`. Use `log_prob_batched()` for several observations.
            track_gradients: Whether the returned tensor supports tracking gradients.
                This can be helpful for e.g. sensitivity analysis but increases memory
                consumption.
            leakage_correction_params: In single-x mode, settings for estimating q's
                mass inside a `RestrictedPrior`: `num_rejection_samples` and
                `max_num_draws`.

        Returns:
            Log-probability of shape `sample_shape`. In amortized mode, every θ is
            evaluated under the one observation rather than paired with it. `-inf` for
            θ outside the prior support.

        Raises:
            ValueError: If mode requirements are not met, or `x` holds several
                observations in amortized mode.
        """
        with torch.set_grad_enabled(track_gradients):
            theta = self._theta_batched(theta).to(self._device)
            x = self._x_else_default_x(x)
            self._check_x(x)
            if self._mode == "amortized":
                return self.log_prob_batched(
                    theta.unsqueeze(-2), x, track_gradients=track_gradients
                ).squeeze(-1)
            if theta.numel() == 0:
                return theta.to(next(iter(self.q.parameters())).dtype).sum(-1)
            log_probs = self.q.log_prob(theta)
            # The inverse link clamps θ outside the support onto its boundary, which
            # would give such θ a finite density.
            log_probs = log_probs.masked_fill(
                ~within_support(self._prior, theta), float("-inf")
            )
            return self._normalize_restricted_log_prob(
                log_probs, x, **(leakage_correction_params or {})
            )

    def log_prob_batched(
        self,
        theta: Tensor,
        x: Tensor,
        track_gradients: bool = False,
    ) -> Tensor:
        """Evaluate log q(θ|x) for a batch of observations in amortized mode.

        Mirrors `DirectPosterior.log_prob_batched()`: each θ is evaluated under the
        observation at the matching batch position, giving one value per sample and
        observation.

        Args:
            theta: Parameters of shape `(*sample_shape, num_observations, θ_dim)`. An
                observation axis of length one broadcasts over `x`.
            x: Batch of observations of shape `(num_observations, *x_event_shape)`.
            track_gradients: Whether the returned tensor supports tracking gradients.

        Returns:
            Log-probabilities of shape `(*sample_shape, num_observations)`, `-inf` for
            θ outside the prior support.

        Raises:
            NotImplementedError: If called in single-x mode.
        """
        if self._mode != "amortized":
            raise NotImplementedError(
                "Batched log-prob evaluation is not implemented for single-x VI mode, "
                "because q is fit to one observed data set. Use train_amortized() to "
                "train an amortized posterior."
            )
        assert self._amortized_q is not None
        with torch.set_grad_enabled(track_gradients):
            x = self._process_x(x)
            self._check_condition_shape(x)
            theta = self._theta_batched(theta).to(self._device)
            *sample_shape, num_observations, theta_dim = theta.shape
            if num_observations not in (1, x.shape[0]):
                raise ValueError(
                    f"theta holds {num_observations} observations along its "
                    f"second-last axis, but x holds {x.shape[0]}."
                )
            # Like `DirectPosterior.log_prob_batched()`: a `(num_observations, θ_dim)`
            # theta is one sample.
            sample_shape = sample_shape or [1]
            theta = theta.expand(*sample_shape, x.shape[0], theta_dim)
            dtype = next(self._amortized_q.parameters()).dtype
            if theta.numel() == 0:
                return theta.to(dtype).sum(-1)
            # The inverse link clamps θ outside the support onto its boundary, which
            # would give such θ a finite density. Check before casting to the flow's
            # dtype, which could round θ onto the boundary. Amortized sample() does
            # not reject outside a `RestrictedPrior`'s restriction, so neither does
            # the density.
            in_support = _within_base_support(self._prior, theta.reshape(-1, theta_dim))
            num_samples = torch.Size(sample_shape).numel()
            log_probs = self._amortized_q.log_prob(
                theta.to(dtype).reshape(num_samples, x.shape[0], theta_dim), condition=x
            ).reshape(*sample_shape, x.shape[0])
            return torch.where(
                in_support.reshape(log_probs.shape),
                log_probs,
                torch.tensor(float("-inf"), device=log_probs.device),
            )

    def _normalize_restricted_log_prob(
        self,
        log_prob: Tensor,
        x: Tensor,
        num_rejection_samples: int = 10_000,
        max_num_draws: Optional[int] = None,
    ) -> Tensor:
        if not has_prior_restriction(self._prior):
            return log_prob
        if max_num_draws is None:
            max_num_draws = max(num_rejection_samples, 1_000_000)

        mass = self._cached_leakage_factor(
            x,
            (num_rejection_samples, max_num_draws),
            self._prior,
            lambda: count_accepted(
                proposal=lambda num_draws, _: self.q.sample(torch.Size((num_draws,))),
                accept_reject_fn=lambda theta: within_support(self._prior, theta),
                num_xos=1,
                target_accepted=num_rejection_samples,
                max_num_draws=max_num_draws,
            ),
            "Check whether the variational distribution covers the restriction.",
        )
        return _normalize_by_support_mass(log_prob, mass)

    def _log_prob_is_normalized(self, num_observations: int) -> bool:
        """`log_prob()` is the density of the variational distribution q."""
        return True

    @property
    def _one_observation_hint(self) -> Optional[str]:
        """The amortized q(θ|x), like a direct posterior, takes one observation."""
        if self._mode != "amortized":
            return None
        return (
            f"{_ONE_AT_A_TIME}, or use `sample_batched()` and `log_prob_batched()`. "
            "To combine them as iid trials, fit q to all of them with `train(x=x)`."
        )

    def _resolve_x(self) -> Optional[Tensor]:
        """Return the default `x`, else the `x` the single-x q was fit to.

        A single-x q answers for one observation only, so `sample()`, `log_prob()`,
        `potential()` and `map()` fall back to it when no `x` is given.
        """
        x = self.default_x
        if x is None and self._mode == "single_x":
            return self._trained_on
        return x

    def _is_trained_on(self, x: Tensor) -> bool:
        """Whether q was trained on `x`: the same shape and the same values.

        Comparing values alone would broadcast, so that a q trained on one observation
        would pass for several copies of it. NaN entries pad sets of trials for
        permutation-invariant embeddings, so matching NaNs count as equal.
        """
        trained_on = self._trained_on
        return (
            trained_on is not None
            and trained_on.shape == x.shape
            and torch.allclose(x, trained_on, rtol=0, atol=0, equal_nan=True)
        )

    def train(
        self,
        x: Optional[TorchTensor] = None,
        n_particles: int = 256,
        learning_rate: float = 1e-3,
        gamma: float = 0.999,
        max_num_iters: int = 2000,
        min_num_iters: int = 10,
        clip_value: float = 10.0,
        warm_up_rounds: int = 100,
        retrain_from_scratch: bool = False,
        reset_optimizer: bool = False,
        show_progress_bar: bool = True,
        check_for_convergence: bool = True,
        quality_control: bool = True,
        quality_control_metric: str = "psis",
        **kwargs,
    ) -> "VIPosterior":
        """This method trains the variational posterior for one observed data set.

        Args:
            x: The observation, optional, defaults to self._x. Several observations
                are combined as iid trials.
            n_particles: Number of samples to approximate expectations within the
                variational bounds. The larger the more accurate are gradient
                estimates, but the computational cost per iteration increases.
            learning_rate: Learning rate of the optimizer.
            gamma: Learning rate decay per iteration. We use an exponential decay
                scheduler.
            max_num_iters: Maximum number of iterations.
            min_num_iters: Minimum number of iterations.
            clip_value: Gradient clipping value, decreasing may help if you see invalid
                values.
            warm_up_rounds: Initialize the posterior as the prior.
            retrain_from_scratch: Rebuild the variational distribution before training.
                For a family name or a `Callable` builder this re-initialises with fresh
                random weights. For a user-supplied `Distribution` it restores the copy
                taken when `q` was set, since sbi cannot re-randomize an opaque object.
                Raises `ValueError` if `q` was given as an already-built distribution,
                which does not say how to build a new one.
            reset_optimizer: Reset the divergence optimizer
            show_progress_bar: If any progress report should be displayed.
            quality_control: If False quality control is skipped.
            quality_control_metric: Which metric to use for evaluating the quality.
            kwargs: Hyperparameters check corresponding `DivergenceOptimizer` for detail
                eps: Determines sensitivity of convergence check.
                retain_graph: Boolean which decides whether to retain the computation
                    graph. This may be required for some `exotic` user-specified q's.
                optimizer: A PyTorch Optimizer class e.g. Adam or SGD. See
                    `DivergenceOptimizer` for details.
                scheduler: A PyTorch learning rate scheduler. See
                    `DivergenceOptimizer` for details.
                alpha: Only used if vi_method=`alpha`. Determines the alpha divergence.
                    Use alpha < 1 with a `RestrictedPrior`.
                K: Only used if vi_method=`IW`. Determines the number of importance
                    weighted particles.
                stick_the_landing: If one should use the STL estimator (only for rKL,
                    IW, alpha).
                dreg: If one should use the DREG estimator (only for rKL, IW, alpha).
                weight_transform: Callable applied to importance weights (only for
                    fKL), scaled so that the largest weight is 1.
        Returns:
            VIPosterior: `VIPosterior` (can be used to chain calls).

        Raises:
            ValueError: If hyperparameters are invalid, or if, for `rKL` or `alpha`
                with alpha >= 1 and a `RestrictedPrior`, q draws a parameter where the
                potential is -inf.
        """
        # Validate hyperparameters
        if n_particles <= 0:
            raise ValueError(f"n_particles must be positive, got {n_particles}")
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if not 0 < gamma <= 1:
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        if max_num_iters <= 0:
            raise ValueError(f"max_num_iters must be positive, got {max_num_iters}")
        if min_num_iters < 0:
            raise ValueError(f"min_num_iters must be non-negative, got {min_num_iters}")
        if clip_value <= 0:
            raise ValueError(f"clip_value must be positive, got {clip_value}")

        # Update optimizer with current arguments.
        if self._optimizer is not None:
            self._optimizer.update({**locals(), **kwargs})

        # Init q and the optimizer if necessary
        if retrain_from_scratch:
            # Setting `q` forgets how to rebuild it, so keep our own copy.
            spec = self._q_spec
            self.q = self._build_q_from_spec()
            self._q_spec = spec
            self._optimizer = self._optimizer_builder(
                self.potential_fn,
                self.q,
                lr=learning_rate,
                clip_value=clip_value,
                gamma=gamma,
                n_particles=n_particles,
                prior=self._prior,
                **kwargs,
            )

        if (
            reset_optimizer
            or self._optimizer is None
            or type(self._optimizer) is not self._optimizer_builder
        ):
            self._optimizer = self._optimizer_builder(
                self.potential_fn,
                self.q,
                lr=learning_rate,
                clip_value=clip_value,
                gamma=gamma,
                n_particles=n_particles,
                prior=self._prior,
                **kwargs,
            )

        # Check context. Training does not fall back to the x of an earlier fit.
        x = self._process_x(x) if x is not None else self.default_x
        if x is None:
            raise ValueError(
                "Pass `x` to `train()`, or set a default with `.set_default_x()`."
            )
        # The single-x q combines observations, also while an amortized q is in place.
        bound_potential = self._bind_iid(x, check_num_observations=False)

        already_trained = self._is_trained_on(x)
        # Until training ends, q is fit to no x: a failed run may have changed it.
        self._trained_on = None

        # Optimize
        optimizer = self._optimizer
        optimizer.to(self._device)
        optimizer.reset_loss_stats()
        self._leakage_cache = None

        if show_progress_bar:
            iters = tqdm(range(max_num_iters))
        else:
            iters = range(max_num_iters)

        # Warmup before training
        if reset_optimizer or (not optimizer.warm_up_was_done and not already_trained):
            if show_progress_bar:
                iters.set_description(  # type: ignore
                    "Warmup phase, this may take a few seconds..."
                )
            optimizer.warm_up(warm_up_rounds)

        for i in iters:
            optimizer.step(x)
            mean_loss, std_loss = optimizer.get_loss_stats()
            # Update progress bar
            if show_progress_bar:
                assert isinstance(iters, tqdm)
                iters.set_description(  # type: ignore
                    f"Loss: {np.round(float(mean_loss), 2)}, "
                    f"Std: {np.round(float(std_loss), 2)}"
                )
            # Check for convergence
            if check_for_convergence and i > min_num_iters and optimizer.converged():
                if show_progress_bar:
                    print(f"\nConverged with loss: {np.round(float(mean_loss), 2)}")
                break
        # Training finished:
        self._trained_on = x
        self.potential_fn = bound_potential
        self._map = None

        if self._mode == "amortized":
            warnings.warn(
                "Switching from amortized to single-x mode. "
                "The previously trained amortized model will be discarded.",
                UserWarning,
                stacklevel=2,
            )
            self._amortized_q = None
        self._mode = "single_x"

        # Evaluate quality; retrain once if q fails it and can be rebuilt.
        if quality_control:
            error = self._quality_control_error(quality_control_metric)
            if error is not None and self._q_spec.kind != "instance":
                warnings.warn(
                    f"Quality control failed: {error} Retraining the variational "
                    "posterior from scratch, once, with a 10 times smaller learning "
                    "rate. To skip quality control, pass `quality_control=False`.",
                    UserWarning,
                    stacklevel=2,
                )
                self.train(
                    x=x,
                    n_particles=n_particles,
                    learning_rate=learning_rate * 0.1,
                    gamma=gamma,
                    max_num_iters=max_num_iters,
                    min_num_iters=min_num_iters,
                    clip_value=clip_value,
                    warm_up_rounds=warm_up_rounds,
                    retrain_from_scratch=True,
                    reset_optimizer=True,
                    show_progress_bar=show_progress_bar,
                    check_for_convergence=check_for_convergence,
                    quality_control=False,
                    **kwargs,
                )
                error = self._quality_control_error(quality_control_metric)
            if error is not None:
                warnings.warn(
                    f"Quality control failed: {error} The variational posterior may "
                    "be unreliable.",
                    UserWarning,
                    stacklevel=2,
                )

        return self

    def _quality_control_error(
        self, quality_control_metric: str
    ) -> Optional[QualityControlError]:
        """Return the error of the quality control's basic checks, if any."""
        try:
            self.evaluate(quality_control_metric=quality_control_metric)
        except QualityControlError as error:
            return error
        return None

    def _resolve_amortized_flow_type(
        self,
        flow_type: Optional[Union[ZukoFlowType, str]],
        params: Optional["VIPosteriorParameters"],
    ) -> ZukoFlowType:
        """Return the conditional flow that `train_amortized()` builds.

        `flow_type` wins, else `params.q` when set, else the posterior's `q`. A
        Gaussian or custom `q` has no conditional version, and a conditional GF goes
        NaN within a few iterations, so these raise instead of training another flow.
        """
        if flow_type is not None:
            requested = flow_type
        elif params is not None and params.q is not None:
            requested = params.q
        elif self._q_spec.kind == "flow":
            requested = self._q_spec.flow_type
        else:
            requested = None
        name = requested.value if isinstance(requested, ZukoFlowType) else requested
        if isinstance(name, str) and name.lower() not in (
            "gf",
            "gaussian",
            "gaussian_diag",
        ):
            try:
                return ZukoFlowType(name.lower())
            except ValueError:
                raise ValueError(
                    f"Unknown flow type '{name}'. "
                    f"Supported types: {[t.name for t in ZukoFlowType]}."
                ) from None
        if isinstance(name, str):
            what = f"{'flow_type' if flow_type is not None else 'q'}={name!r}"
        elif requested is None:
            what = f"a {self._q_spec.kind} q"
        else:
            what = f"a q of type {type(requested).__name__}"
        raise ValueError(
            f"train_amortized() builds a conditional flow, and {what} has none that "
            "trains. Pass the flow to build, e.g. flow_type='nsf'."
        )

    def train_amortized(
        self,
        theta: Tensor,
        x: Tensor,
        n_particles: int = 128,
        learning_rate: float = 1e-3,
        gamma: float = 0.999,
        max_num_iters: int = 5000,
        clip_value: float = 5.0,
        batch_size: int = 64,
        validation_fraction: float = 0.1,
        validation_batch_size: Optional[int] = None,
        validation_n_particles: Optional[int] = None,
        stop_after_iters: int = 100,
        show_progress_bar: bool = True,
        retrain_from_scratch: bool = False,
        flow_type: Optional[Union[ZukoFlowType, str]] = None,
        num_transforms: Optional[int] = None,
        hidden_features: Optional[Union[int, Sequence[int]]] = None,
        z_score_theta: Optional[Literal["none", "independent", "structured"]] = None,
        z_score_x: Optional[Literal["none", "independent", "structured"]] = None,
        params: Optional["VIPosteriorParameters"] = None,
    ) -> "VIPosterior":
        """Train a conditional flow q(θ|x) for amortized variational inference.

        This allows sampling from q(θ|x) for any observation x without retraining.
        Uses the reverse-KL ELBO (Evidence Lower Bound) objective with early stopping
        based on validation loss.

        Args:
            theta: Training θ values from simulations (num_sims, θ_dim).
            x: Training x values from simulations (num_sims, x_dim).
            n_particles: Number of samples to estimate ELBO per x.
            learning_rate: Learning rate for Adam optimizer.
            gamma: Learning rate decay per iteration.
            max_num_iters: Maximum training iterations.
            clip_value: Gradient clipping threshold.
            batch_size: Number of x values per training batch.
            validation_fraction: Largest fraction of data to hold out for
                validation.
            validation_batch_size: Number of observations held out for the
                validation loss, drawn once so that every iteration is compared on
                the same observations. Defaults to `batch_size`, at most
                `validation_fraction` of the data.
            validation_n_particles: Number of particles for validation loss.
                Defaults to `n_particles`.
            stop_after_iters: Stop training after this many iterations without
                improvement in validation loss.
            show_progress_bar: Whether to show progress.
            retrain_from_scratch: If True, rebuild the flow from scratch. If False, a
                second call trains the existing flow further, and raises if
                `flow_type`, `num_transforms`, `hidden_features`, `z_score_theta` or
                `z_score_x`, passed directly or in `params`, differ from the settings
                that flow was built with.
            flow_type: Flow architecture for the variational distribution.
                Use ZukoFlowType.NSF, ZukoFlowType.MAF, etc., or a string.
                If None, uses `params.q`, else the flow passed as `q` to the
                posterior. Raises for "gf", a Gaussian or a custom `q`, which have
                no conditional flow that trains.
            num_transforms: Number of transforms in the flow. If None, uses value
                from params or instance default.
            hidden_features: Hidden-layer widths of each transform's network (an
                int gives two layers). If None, uses value from params or
                instance default.
            z_score_theta: Method for z-scoring θ (the parameters being modeled).
                One of "none", "independent", "structured". If None, uses value
                from params or instance default.
            z_score_x: Method for z-scoring x (the conditioning variable).
                One of "none", "independent", "structured". Use "structured" for
                structured data like images with spatial correlations. If None,
                uses value from params or instance default.
            params: Optional VIPosteriorParameters dataclass. Values are used as
                fallbacks when explicit arguments are None. Priority order:
                explicit args > params > instance attributes (from __init__).
                `params.q` replaces the posterior's `q` as the flow to build only
                when it is set.

        Returns:
            self for method chaining.

        Raises:
            NotImplementedError: If the VI method is not `"rKL"`: `params.vi_method`
                when given, else the posterior's `vi_method`. `params.vi_method`
                applies to this call only.
            ValueError: If, with a `RestrictedPrior`, q draws a parameter where the
                potential is -inf, or if a further call asks for another flow than the
                existing one without `retrain_from_scratch=True`.
        """
        vi_method = self.vi_method
        if params is not None and params.vi_method is not None:
            vi_method = params.vi_method
        if vi_method != "rKL":
            raise NotImplementedError(
                "train_amortized() supports only vi_method='rKL', got "
                f"vi_method='{vi_method}'. Use train() to fit a single observation "
                "with this method, or switch to vi_method='rKL'."
            )

        builds_q = self._amortized_q is None or retrain_from_scratch
        settings: Dict[str, Any] = dict(
            num_transforms=num_transforms,
            hidden_features=hidden_features,
            z_score_theta=z_score_theta,
            z_score_x=z_score_x,
        )
        # Explicit args > params dataclass > instance attrs. An existing q has its own
        # settings, so only the ones asked for in this call are compared with it.
        for name in settings:
            if settings[name] is None and params is not None:
                settings[name] = getattr(params, name)
            if settings[name] is None and builds_q:
                settings[name] = getattr(self, f"_{name}")
        if settings["hidden_features"] is not None:
            settings["hidden_features"] = _zuko_hidden_layers(
                settings["hidden_features"]
            )
        if builds_q or flow_type is not None or (params is not None and params.q):
            settings["flow_type"] = self._resolve_amortized_flow_type(flow_type, params)
        if not builds_q:
            assert self._amortized_q is not None
            built = self._amortized_q.build_settings
            changed = [
                f"{name}={value} (built with {built.get(name, 'an unknown value')})"
                for name, value in settings.items()
                if value is not None and value != built.get(name)
            ]
            if changed:
                raise ValueError(
                    "The amortized q is already built, and training it further cannot "
                    f"change {', '.join(changed)}. Pass retrain_from_scratch=True to "
                    "build a new q, or leave these settings (or `params`) out to keep "
                    "the existing one."
                )

        # Detached: a simulator's autograd graph would break the second backward pass.
        theta = atleast_2d_float32_tensor(theta).detach().to(self._device)
        x = atleast_2d_float32_tensor(x).detach().to(self._device)

        # Validate inputs
        if x.ndim != 2:
            raise ValueError(
                "train_amortized() takes x of shape (num_simulations, x_dim), but got "
                f"{tuple(x.shape)}. Flatten each observation into one feature axis."
            )
        if theta.shape[0] != x.shape[0]:
            raise ValueError(
                f"Batch size mismatch: theta has {theta.shape[0]} samples, "
                f"x has {x.shape[0]} samples. They must match."
            )
        if len(theta) == 0:
            raise ValueError("Training data cannot be empty.")
        if not torch.isfinite(theta).all():
            raise ValueError("theta contains NaN or Inf values.")
        if not torch.isfinite(x).all():
            raise ValueError("x contains NaN or Inf values.")

        # Validate theta dimension matches prior
        prior_event_shape = self._prior.event_shape
        if len(prior_event_shape) > 0:
            expected_theta_dim = prior_event_shape[0]
            if theta.shape[1] != expected_theta_dim:
                raise ValueError(
                    f"theta dimension {theta.shape[1]} does not match prior "
                    f"event shape {expected_theta_dim}."
                )

        # Validate hyperparameters
        if not 0 < validation_fraction < 1:
            raise ValueError(
                f"validation_fraction must be in (0, 1), got {validation_fraction}"
            )
        if n_particles <= 0:
            raise ValueError(f"n_particles must be positive, got {n_particles}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if max_num_iters <= 0:
            raise ValueError(f"max_num_iters must be positive, got {max_num_iters}")
        if clip_value <= 0:
            raise ValueError(f"clip_value must be positive, got {clip_value}")
        if stop_after_iters <= 0:
            raise ValueError(
                f"stop_after_iters must be positive, got {stop_after_iters}"
            )
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if not 0 < gamma <= 1:
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")

        if validation_batch_size is None:
            validation_batch_size = batch_size
        if validation_n_particles is None:
            validation_n_particles = n_particles

        if validation_batch_size <= 0:
            raise ValueError(
                f"validation_batch_size must be positive, got {validation_batch_size}"
            )
        if validation_n_particles <= 0:
            raise ValueError(
                f"validation_n_particles must be positive, got {validation_n_particles}"
            )

        # Split into training and validation sets
        num_examples = len(theta)
        # Hold out only the observations that the validation loss uses.
        num_val = min(int(validation_fraction * num_examples), validation_batch_size)
        num_train = num_examples - num_val

        if num_val == 0:
            raise ValueError(
                "Validation set is empty. Increase validation_fraction or provide more "
                "training data."
            )
        if num_train < batch_size:
            raise ValueError(
                f"Training set size ({num_train}) is smaller than batch_size "
                f"({batch_size}). Reduce validation_fraction or batch_size."
            )

        permuted_indices = torch.randperm(num_examples, device=self._device)
        train_indices = permuted_indices[:num_train]
        val_indices = permuted_indices[num_train:]

        theta_train, x_train = theta[train_indices], x[train_indices]
        # One fixed subset, so that validation losses compare across iterations.
        x_val = x[val_indices]

        # A separate flow (z-scored on training data), so a failed fit changes nothing.
        if builds_q:
            q = self._build_conditional_flow(theta_train, x_train, **settings)
            q.build_settings = settings
        else:
            assert self._amortized_q is not None
            if x.shape[1:] != self._amortized_q.condition_shape:
                raise ValueError(
                    f"x has shape {tuple(x.shape)}, but the amortized q was trained "
                    "on observations of shape "
                    f"{tuple(self._amortized_q.condition_shape)}. Pass "
                    "retrain_from_scratch=True to fit a new q."
                )
            q = deepcopy(self._amortized_q)

        # Ensure potential_fn is on the correct device for amortized training
        self.potential_fn.to(self._device)

        # Setup optimizer
        optimizer = Adam(q.parameters(), lr=learning_rate)
        scheduler = ExponentialLR(optimizer, gamma=gamma)

        # Training loop with validation-based early stopping
        best_val_loss = float("inf")
        iters_since_improvement = 0
        best_state_dict = None

        if show_progress_bar:
            iters = tqdm(range(max_num_iters), desc="Amortized VI (ELBO)")
        else:
            iters = range(max_num_iters)

        for iteration in iters:
            # Training step
            q.train()
            optimizer.zero_grad()

            # Sample batch from training set
            idx = torch.randint(0, num_train, (batch_size,), device=self._device)
            x_batch = x_train[idx]

            train_loss = self._compute_amortized_elbo_loss(q, x_batch, n_particles)

            if not torch.isfinite(train_loss):
                raise RuntimeError(
                    f"Training loss became non-finite at iteration {iteration}: "
                    f"{train_loss.item()}. This indicates numerical instability. Try:\n"
                    f"  - Reducing learning_rate (currently {learning_rate})\n"
                    f"  - Reducing n_particles (currently {n_particles})\n"
                    f"  - Checking your potential_fn for numerical issues"
                )

            # Gradients for q only, not for parameters of the potential.
            train_loss.backward(inputs=[p for p in q.parameters() if p.requires_grad])
            nn.utils.clip_grad_norm_(q.parameters(), clip_value)
            optimizer.step()
            scheduler.step()

            # Compute validation loss
            q.eval()
            with torch.no_grad():
                val_loss = self._compute_amortized_elbo_loss(
                    q, x_val, validation_n_particles
                ).item()

            # Check for improvement
            if np.isfinite(val_loss) and val_loss < best_val_loss:
                best_val_loss = val_loss
                iters_since_improvement = 0
                best_state_dict = deepcopy(q.state_dict())
            else:
                iters_since_improvement += 1

            if show_progress_bar:
                assert isinstance(iters, tqdm)
                iters.set_postfix({
                    "train": f"{train_loss.item():.3f}",
                    "val": f"{val_loss:.3f}",
                })

            # Early stopping
            if iters_since_improvement >= stop_after_iters:
                if show_progress_bar:
                    print(f"\nConverged at iteration {iteration}")
                break

        if best_state_dict is None:
            raise RuntimeError(
                "The validation loss was not finite in any iteration, so there are no "
                "trained weights to keep. Check that potential_fn is finite for the "
                "theta that q proposes for the validation observations."
            )
        # Restore best model
        q.load_state_dict(best_state_dict)
        q.eval()
        if self._mode == "single_x":
            warnings.warn(
                "Switching from single-x to amortized mode. "
                "The previously trained single-x model will not be usable.",
                UserWarning,
                stacklevel=2,
            )
        self._amortized_q = q
        self._mode = "amortized"
        self._map = None

        return self

    def _compute_amortized_elbo_loss(
        self, q: TransformedConditionalZukoFlow, x_batch: Tensor, n_particles: int
    ) -> Tensor:
        """Compute negative ELBO loss for a batch of x values.

        Args:
            q: The conditional flow q(θ|x) being trained.
            x_batch: Batch of observations (batch_size, x_dim).
            n_particles: Number of θ samples per x.

        Returns:
            Negative ELBO (scalar tensor).
        """
        batch_size = x_batch.shape[0]

        # Reparameterized samples from q(θ|x) with their log probabilities
        # theta_samples shape: (n_particles, batch_size, θ_dim)
        # log_q shape: (n_particles, batch_size)
        theta_samples, log_q = q.sample_and_log_prob(
            torch.Size((n_particles,)), condition=x_batch
        )

        # Vectorized evaluation of potential log p(θ|x) for all (θ, x) pairs
        # Flatten: (n_particles, batch_size, θ_dim) -> (n_particles * batch_size, θ_dim)
        theta_dim = theta_samples.shape[-1]
        theta_flat = theta_samples.reshape(n_particles * batch_size, theta_dim)

        # Tile x to match: (batch_size, x_dim) -> (n_particles * batch_size, x_dim)
        # Each block of batch_size rows corresponds to one particle.
        x_expanded = x_batch.repeat(n_particles, 1)

        # Set x_o for batched evaluation (x_is_iid=False: each θ paired with its x)
        potential_fn = self.potential_fn.bind(x_expanded, x_is_iid=False)
        log_potential_flat = potential_fn(theta_flat)

        # Reshape: (n_particles * batch_size,) -> (n_particles, batch_size)
        log_potential = log_potential_flat.reshape(n_particles, batch_size)
        raise_if_outside_support(
            log_potential, "amortized reverse KL (rKL)", self._prior
        )

        # ELBO = E_q[log p(θ|x) - log q(θ|x)]
        elbo = (log_potential - log_q).mean()
        return -elbo

    def evaluate(self, quality_control_metric: str = "psis", N: int = int(5e4)) -> None:
        """This function will evaluate the quality of the variational posterior
        distribution. We currently support two different metrics of type `psis`, which
        checks the quality based on the tails of importance weights (there should not be
        much with a large one), or `prop` which checks the proportionality between q
        and potential_fn.

        NOTE: In our experience `prop` is sensitive to distinguish ``good`` from ``ok``
        whereas `psis` is more sensitive in distinguishing `very bad` from `ok`.

        Args:
            quality_control_metric: The metric of choice, we currently support [psis,
                prop, prop_prior].
            N: Number of samples which is used to evaluate the metric.

        Raises:
            NotImplementedError: For an amortized posterior, since the metrics score
                a q fit to one observation.
            QualityControlError: If `q` fails a basic check, or if the metric cannot
                be computed, e.g. for too few finite or very uneven importance
                weights.
        """
        if self._mode == "amortized":
            raise NotImplementedError(
                "evaluate() scores a q fit to one observation, not an amortized q. "
                "Check an amortized posterior on held-out observations, e.g. with "
                "expected coverage or SBC."
            )
        quality_control_fn, quality_control_msg = get_quality_metric(
            quality_control_metric
        )
        if self._mode == "single_x" and self._trained_on is not None:
            # Score q against the x it was fit to, not the x bound last.
            self.potential_fn = self._bind_iid(self._trained_on)
        metric = round(float(quality_control_fn(self, N=N)), 3)
        print(f"Quality Score: {metric} " + quality_control_msg)

    def _map_inits(
        self,
        init_method: Union[str, TorchTensor],
        num_init_samples: int,
        x: Optional[TorchTensor] = None,
        show_progress_bars: bool = False,
    ) -> Tensor:
        # Amortized training leaves `q` untouched, so draw from q(θ|x).
        if self._mode == "amortized" and init_method in ("posterior", "proposal"):
            return self.sample(
                (num_init_samples,), x=x, show_progress_bars=show_progress_bars
            )
        return super()._map_inits(init_method, num_init_samples, x, show_progress_bars)

    def map(
        self,
        x: Optional[TorchTensor] = None,
        num_iter: int = 1_000,
        num_to_optimize: int = 100,
        learning_rate: float = 0.01,
        init_method: Union[str, TorchTensor] = "proposal",
        num_init_samples: int = 10_000,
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
                it is a string, it can be either `posterior` or `proposal`. For
                `VIPosterior` both draw `num_init_samples` samples from the variational
                distribution, not the prior (in amortized mode, from q(θ|x) for the
                default `x`). If it is a tensor, the tensor is used
                as the initial locations, so prior-based initialization can be done by
                passing prior samples.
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
        self.proposal = self.q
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
        """Returns the state of the object that is supposed to be pickled.

        Also used by `copy.deepcopy`. Must clear entries on the copy and not on `self`,
        so that saving a posterior leaves it unchanged. The optimizer is left out
        because `train()` builds a new one when it is missing.

        Returns:
            The attributes to be pickled.
        """
        state = self.__dict__.copy()
        state["_optimizer"] = None
        return state

    def __setstate__(self, state_dict: Dict) -> None:
        """Sets the state when being loaded from pickle.

        Args:
            state_dict: State produced by `__getstate__`.
        """
        super().__setstate__(state_dict)
