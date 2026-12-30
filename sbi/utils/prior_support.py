# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

"""Support, log probability and unconstraining transform of a prior.

sbi never evaluates a prior outside of its support: `within_support()` decides which
parameters are inside, `log_prob_within_support()` evaluates the prior only there, and
`support_bijection()` builds the transform for MCMC and VI from the same support.
"""

import warnings
from typing import Any, Optional

import torch
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    MixtureSameFamily,
    TransformedDistribution,
    biject_to,
    constraints,
)
from torch.distributions import transforms as torch_tf

from sbi.utils.torchutils import infer_tensor_device, unwrap_mixture_support


def _is_hand_transformed(dist: Any) -> bool:
    """Whether `dist` is a `TransformedDistribution` without a support of its own.

    Torch reports the codomain of the last transform as the support of such a
    distribution, e.g. the real line for a shifted `Exponential`. The families that
    torch builds this way (`LogNormal`, `HalfNormal`, `Pareto`, ...) declare their own
    support; Pyro's `TransformedDistribution` and plain subclasses do not.
    """
    return (
        isinstance(dist, TransformedDistribution)
        and type(dist).support is TransformedDistribution.support
    )


def _wrapped_prior(dist: Any) -> Optional[Distribution]:
    """Return the prior that an sbi wrapper or `Independent` delegates to."""
    from sbi.utils.user_input_checks_utils import (
        OneDimPriorWrapper,
        PytorchReturnTypeWrapper,
    )

    if isinstance(dist, (PytorchReturnTypeWrapper, OneDimPriorWrapper)):
        return dist.prior
    if isinstance(dist, Independent):
        return dist.base_dist
    return None


def _has_unknown_support(dist: Any) -> bool:
    """Whether the support of `dist` is not declared, e.g. a custom prior."""
    from sbi.utils.user_input_checks_utils import CustomPriorWrapper

    if isinstance(dist, CustomPriorWrapper):
        # `build_support()` returns the real line when the user passed no bounds.
        return dist.custom_support is constraints.real
    try:
        _ = dist.support
    except (NotImplementedError, AttributeError):
        return True
    return False


def _rows(values: Tensor) -> Tensor:
    """Flatten all but the first axis; `reshape(n, -1)` fails for an empty batch."""
    return values.flatten(1) if values.dim() > 1 else values.unsqueeze(-1)


def _within_support_flat(
    dist: Any, theta: Tensor, apply_restriction: bool = True
) -> Tensor:
    """Return one bool per row of `theta`, of shape (N, D), or (N,) for a scalar.

    With `apply_restriction=False`, a `RestrictedPrior` counts as its base prior.
    """
    from sbi.utils.restriction_estimator import RestrictedPrior
    from sbi.utils.user_input_checks_utils import MultipleIndependent

    # The support checks of some PyTorch constraints fail for an empty batch.
    if theta.shape[0] == 0:
        return torch.zeros(0, dtype=torch.bool, device=theta.device)
    if isinstance(dist, RestrictedPrior):
        if apply_restriction:
            return dist._within_restriction(theta)
        return _within_support_flat(dist._prior, theta, apply_restriction)
    if isinstance(dist, MultipleIndependent):
        parts = theta.split(dist.dims_per_dist, dim=-1)
        masks = [
            _within_support_flat(d, part, apply_restriction)
            for d, part in zip(dist.dists, parts, strict=True)
        ]
        return torch.stack(masks).all(dim=0)
    wrapped = _wrapped_prior(dist)
    if wrapped is not None:
        return _within_support_flat(wrapped, theta, apply_restriction)
    if _has_unknown_support(dist):
        return _rows(torch.isfinite(dist.log_prob(theta))).all(-1)
    if not _is_hand_transformed(dist):
        return _rows(dist.support.check(theta)).all(-1)
    # Walk the chain backwards: the value must lie in the range of each transform,
    # and what remains in the support of the base distribution.
    inside = torch.ones(theta.shape[0], dtype=torch.bool, device=theta.device)
    value = theta
    for transform in reversed(dist.transforms):
        codomain = getattr(transform, "codomain", None)
        if codomain is not None:
            inside = inside & _rows(codomain.check(value)).all(-1)
        value = transform.inv(value)
    return inside & _within_support_flat(dist.base_dist, value)


def _flatten(distribution: Any, samples: Tensor) -> tuple[Tensor, torch.Size]:
    """Return the samples as rows of shape (N, D), and their batch shape.

    The last axis holds the parameters. The exception are samples of shape (N,) for a
    scalar distribution, e.g. `Exponential(1.0)`: they are N draws and stay as is.
    """
    shape = getattr(distribution, "batch_shape", None)
    is_scalar = shape is not None and len(shape) + len(distribution.event_shape) == 0
    if samples.dim() == 0 or (samples.dim() == 1 and is_scalar):
        return samples.reshape(-1), samples.shape
    batch_shape = samples.shape[:-1]
    return samples.reshape(batch_shape.numel(), samples.shape[-1]), batch_shape


def within_base_support(distribution: Any, samples: Tensor) -> Tensor:
    """Like `within_support()`, but ignores the restriction of a `RestrictedPrior`."""
    flat, batch_shape = _flatten(distribution, samples)
    return _within_support_flat(distribution, flat, apply_restriction=False).reshape(
        batch_shape
    )


def within_support(distribution: Any, samples: Tensor) -> Tensor:
    """Return whether the samples are within the support of the distribution.

    The support is the one that the distribution declares, with these exceptions: a
    distribution built with `TransformedDistribution` is also checked against the
    support of its base distribution, a `MultipleIndependent` is checked per
    component, a `RestrictedPrior` also applies its restriction, and a distribution
    without a declared support (e.g. a custom prior without bounds) is inside where
    its log probability is finite.

    Args:
        distribution: Distribution, e.g. a prior.
        samples: Samples of shape `(*batch_shape, event_dim)`, or of shape
            `(num_samples,)` for a scalar distribution.

    Returns:
        Bools of shape `batch_shape`, or `(num_samples,)`.
    """
    flat, batch_shape = _flatten(distribution, samples)
    if distribution is None:
        return torch.ones(batch_shape, dtype=torch.bool, device=samples.device)
    return _within_support_flat(distribution, flat).reshape(batch_shape)


def log_prob_within_support(distribution: Any, samples: Tensor) -> Tensor:
    r"""Return one log probability per sample, $-\infty$ outside of the support.

    The distribution is evaluated only at the samples within its support. Outside of
    it, the `log_prob()` of a PyTorch distribution raises with argument validation and
    is arbitrary without it (finite for `Exponential`, NaN for `LogNormal`).

    Args:
        distribution: Distribution under which to evaluate the `samples`.
        samples: Samples of shape `(*batch_shape, event_dim)`, or of shape
            `(num_samples,)` for a scalar distribution.

    Returns:
        Log probabilities of shape `batch_shape`, or `(num_samples,)`.
    """
    flat, batch_shape = _flatten(distribution, samples)
    num_rows = flat.shape[0]
    inside = _within_support_flat(distribution, flat).to(flat.device)

    def evaluate(values: Tensor) -> Tensor:
        # Distributions with batch_shape [1] return one log prob per dimension.
        return _rows(distribution.log_prob(values)).sum(-1)

    # PyTorch's `Independent` cannot evaluate an empty batch.
    if num_rows > 0 and inside.all():
        return evaluate(flat).reshape(batch_shape)
    # Integer parameters cannot hold -inf.
    dtype = flat.dtype if flat.is_floating_point() else None
    log_probs = torch.full((num_rows,), float("-inf"), dtype=dtype, device=flat.device)
    if inside.any():
        log_probs_inside = evaluate(flat[inside])
        log_probs = log_probs.to(log_probs_inside.dtype).masked_scatter(
            inside.to(log_probs_inside.device), log_probs_inside
        )
    return log_probs.reshape(batch_shape)


def _constraint_is_real(constraint: constraints.Constraint) -> bool:
    """Return whether a constraint is the real space.

    The `cat` support of a `MultipleIndependent` prior is real only if every part is.
    """
    while hasattr(constraint, "base_constraint"):
        constraint = constraint.base_constraint
    if isinstance(constraint, constraints._Cat):
        return all(_constraint_is_real(c) for c in constraint.cseq)
    return isinstance(constraint, constraints._Real)


def support_is_bounded(prior: Any) -> Optional[bool]:
    """Return whether the support of a prior is smaller than the real space.

    Returns:
        False if the support is the real space, True otherwise, and None if the prior
        does not declare a support.
    """
    from sbi.utils.restriction_estimator import RestrictedPrior
    from sbi.utils.user_input_checks_utils import MultipleIndependent

    if prior is None:
        return False
    if isinstance(prior, RestrictedPrior):
        return support_is_bounded(prior._prior)
    if isinstance(prior, MultipleIndependent):
        answers = [support_is_bounded(d) for d in prior.dists]
        return None if None in answers else any(answers)
    wrapped = _wrapped_prior(prior)
    if wrapped is not None:
        return support_is_bounded(wrapped)
    if _is_hand_transformed(prior):
        base = support_is_bounded(prior.base_dist)
        if base is None:
            return None
        return base or not all(
            _constraint_is_real(transform.codomain) for transform in prior.transforms
        )
    try:
        support = prior.support
    except (NotImplementedError, AttributeError):
        return None
    return not _constraint_is_real(support)


def support_is_discrete(prior: Any) -> bool:
    """Return whether any parameter of the prior is discrete."""
    from sbi.utils.restriction_estimator import RestrictedPrior
    from sbi.utils.user_input_checks_utils import MultipleIndependent

    if isinstance(prior, RestrictedPrior):
        return support_is_discrete(prior._prior)
    if isinstance(prior, MultipleIndependent):
        return any(support_is_discrete(d) for d in prior.dists)
    wrapped = _wrapped_prior(prior)
    if wrapped is not None:
        return support_is_discrete(wrapped)
    if _is_hand_transformed(prior):
        return support_is_discrete(prior.base_dist)
    if _has_unknown_support(prior):
        return False
    return bool(getattr(prior.support, "is_discrete", False))


def support_bijection(prior: Any, device: Any = "cpu") -> Optional[torch_tf.Transform]:
    """Return a map from the real space onto the support of a bounded prior.

    It follows the same rules as `within_support()`, so that MCMC and VI move in the
    space that the support check accepts.

    Returns:
        The transform, acting on each parameter, or None if the prior needs no special
        treatment, i.e. `biject_to(prior.support)` is correct, or if it has a discrete
        parameter, which has no such map.

    Raises:
        ValueError: If a `TransformedDistribution` prior has a bounded support and a
            transform that is not invertible, or that does not act on each parameter
            separately.
    """
    from sbi.utils.restriction_estimator import RestrictedPrior
    from sbi.utils.user_input_checks_utils import MultipleIndependent

    if prior is None or support_is_discrete(prior):
        return None
    if isinstance(prior, RestrictedPrior):
        return support_bijection(prior._prior, device)
    if isinstance(prior, MultipleIndependent):
        parts = [support_bijection(d, device) for d in prior.dists]
        if all(part is None for part in parts):
            return None
        parts = [
            _elementwise_biject_to(d, device) if part is None else part
            for d, part in zip(prior.dists, parts, strict=True)
        ]
        return torch_tf.CatTransform(parts, dim=-1, lengths=prior.dims_per_dist)
    wrapped = _wrapped_prior(prior)
    if wrapped is not None:
        return support_bijection(wrapped, device)
    if not _is_hand_transformed(prior) or not support_is_bounded(prior):
        return None
    transforms = []
    for transform in prior.transforms:
        while isinstance(transform, torch_tf.IndependentTransform):
            transform = transform.base_transform
        if not transform.bijective:
            problem = "is not invertible"
        elif transform.domain.event_dim > 0:
            problem = "does not act on each parameter separately"
        else:
            transforms.append(transform)
            continue
        raise ValueError(
            "The prior is a `TransformedDistribution` with bounded support, and its "
            f"transform {type(transform).__name__} {problem}. sbi cannot map such "
            "a prior to an unconstrained space for MCMC and VI. Use transforms that "
            "act on each parameter, such as `AffineTransform`, `ExpTransform` or "
            "`SigmoidTransform`, or pass a custom prior with `lower_bound` and "
            "`upper_bound`."
        )
    # Each step is invertible, so the chain maps the real space onto the support.
    base = support_bijection(prior.base_dist, device)
    if base is None:
        base = _elementwise_biject_to(prior.base_dist, device)
    return torch_tf.ComposeTransform([base, *transforms])


def _elementwise_biject_to(dist: Distribution, device: Any) -> torch_tf.Transform:
    support = unwrap_mixture_support(dist.support, dist.event_shape, device)
    if isinstance(support, constraints.independent):
        support = support.base_constraint
    return biject_to(support)


def _leaves(prior: Any):
    """Yield the distributions that a prior is built from, and the prior itself."""
    from sbi.utils.restriction_estimator import RestrictedPrior
    from sbi.utils.user_input_checks_utils import MultipleIndependent

    yield prior
    if isinstance(prior, MultipleIndependent):
        for dist in prior.dists:
            yield from _leaves(dist)
    elif isinstance(prior, RestrictedPrior):
        yield from _leaves(prior._prior)
    elif isinstance(prior, MixtureSameFamily):
        yield from _leaves(prior.component_distribution)
    elif isinstance(prior, TransformedDistribution):
        yield from _leaves(prior.base_dist)
    else:
        wrapped = _wrapped_prior(prior)
        if wrapped is not None:
            yield from _leaves(wrapped)


def _check_parameters(dist: Distribution) -> None:
    """Raise if a parameter of a PyTorch distribution violates its constraint.

    PyTorch runs this check only with argument validation, which other libraries
    switch off or on for the whole process.
    """
    try:
        arg_constraints = dist.arg_constraints
    except NotImplementedError:
        return
    for name, constraint in arg_constraints.items():
        if constraints.is_dependent(constraint) or name not in dist.__dict__:
            continue
        value = getattr(dist, name)
        if isinstance(value, Tensor) and not constraint.check(value).all():
            raise ValueError(
                f"The parameter `{name}` of the {type(dist).__name__} prior must "
                f"satisfy the constraint {constraint!r}, but is {value}."
            )


def validate_prior_support(prior: Any, num_samples: int = 100) -> None:
    """Raise if sbi cannot decide which parameters a prior allows.

    Raises:
        ValueError: For invalid parameters of the prior, for a prior on a simplex
            (e.g. `Dirichlet`), for a mixture whose components differ in their
            support, and for a prior whose own samples lie outside of its support.
    """
    from sbi.utils.restriction_estimator import RestrictedPrior
    from sbi.utils.sbiutils import ImproperEmpirical

    if prior is None or isinstance(prior, ImproperEmpirical):
        return
    event_shape = getattr(prior, "event_shape", torch.Size())
    if len(event_shape) > 1:
        raise ValueError(
            f"The prior has event shape {tuple(event_shape)}. sbi needs a prior over "
            "a vector of parameters, i.e. samples of shape (num_samples, num_params)."
        )
    restricted = False
    for dist in _leaves(prior):
        restricted = restricted or isinstance(dist, RestrictedPrior)
        if not isinstance(dist, Distribution) or _has_unknown_support(dist):
            continue
        _check_parameters(dist)
        support = dist.support
        while isinstance(support, constraints.independent):
            support = support.base_constraint
        if support is constraints.simplex:
            raise ValueError(
                f"sbi does not support a {type(dist).__name__} prior. Its samples "
                "lie on a simplex (they sum to 1), which a density estimator over "
                "all parameters does not hit exactly, and which MCMC and VI cannot "
                "transform to an unconstrained space of the same dimension. Use one "
                "free parameter less (e.g. with a `BoxUniform` or `Normal` prior) "
                "and map the parameters to proportions in your simulator."
            )
        if isinstance(dist, MixtureSameFamily):
            component = dist.component_distribution
            component = _wrapped_prior(component) or component
            if _is_hand_transformed(component):
                raise ValueError(
                    "The prior is a mixture of `TransformedDistribution` components. "
                    "sbi cannot tell whether such components share one support. Use "
                    "components with a fixed support, e.g. Gaussian, LogNormal or "
                    "Gamma, or pass a custom prior with `lower_bound` and "
                    "`upper_bound`."
                )
            # Raises for components whose support depends on their parameters.
            unwrap_mixture_support(
                dist.support, dist.event_shape, infer_tensor_device(dist) or "cpu"
            )
    # Raises for a bounded prior that MCMC and VI could not transform.
    support_bijection(prior, infer_tensor_device(prior) or "cpu")
    if restricted:
        # Sampling a restricted prior can be expensive.
        return
    # The check must not change the random numbers of the user's script.
    cuda_devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    )
    with torch.random.fork_rng(devices=cuda_devices):
        samples = prior.sample(torch.Size((num_samples,)))
    num_outside = int((~within_support(prior, samples)).sum())
    if num_outside == num_samples:
        raise ValueError(
            f"All {num_samples} samples drawn from the prior lie outside of the "
            "prior's own support. This usually means that the parameters of the "
            "prior are invalid, or that its bounds do not match its samples. Check "
            "how the prior is defined."
        )
    if num_outside > 0:
        warnings.warn(
            f"{num_outside} of {num_samples} samples drawn from the prior lie outside "
            "of the prior's own support, e.g. on its boundary after rounding, or "
            "because its bounds do not match its samples. sbi treats such "
            "parameters as impossible.",
            stacklevel=3,
        )
