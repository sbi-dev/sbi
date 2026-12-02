# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
from torch import Size
from torch.distributions import Distribution

from sbi.samplers.importance.importance_sampling import (
    exponentiate_weights,
    gpdfit,
    importance_sample,
    largest_weight_indices,
)

_QUALITY_METRIC = {}
_METRIC_MESSAGE = {}
# Fewest tail weights for a Pareto fit; 25 finite importance weights give five.
_MIN_PARETO_TAIL = 5


class QualityControlError(Exception):
    """The variational posterior failed a basic check of the quality control."""


def register_quality_metric(
    cls: Optional[Callable] = None,
    name: Optional[str] = None,
    msg: Optional[str] = None,
) -> Callable:
    """This method will register a given metric for cheap quality evaluation of
    variational posteriors.

    Args:
        cls: Function to compute the metric.
        name: Associated name.
        msg: Short description on how to interpret the metric.

    """

    def _register(cls: Callable) -> Callable:
        cls_name = cls.__name__ if name is None else name
        if cls_name in _QUALITY_METRIC:
            raise ValueError(f"The metric {cls_name} is already registered")
        else:
            _QUALITY_METRIC[cls_name] = cls
            _METRIC_MESSAGE[cls_name] = msg
        return cls

    if cls is None:
        return _register
    else:
        return _register(cls)


def get_quality_metric(name: str) -> Tuple[Callable, str]:
    """Returns the quality, metric as well as a short description."""
    return _QUALITY_METRIC[name], _METRIC_MESSAGE[name]


def basic_checks(posterior, N: int = int(5e4)):
    """Makes some basic checks to ensure the distribution is well defined.

    Args:
        posterior: Variational posterior object to check. Of type `VIPosterior`. No
            typing due to circular imports.
        N: Number of samples that are checked.
    """
    prior = posterior._prior
    # Check at the observation `q` was trained on, which can differ from the default.
    x = posterior._trained_on
    prior_samples = prior.sample(Size((N,)))
    samples = posterior.sample(Size((N,)), x=x)
    if not torch.isfinite(samples).all():
        raise QualityControlError("Some of the samples are not finite.")
    try:
        _ = prior.support
        has_support = True
    except (NotImplementedError, AttributeError):
        has_support = False
    if has_support and not prior.support.check(samples).all():  # type: ignore
        raise QualityControlError(
            "Some of the samples are not within the prior support."
        )
    if not torch.isfinite(posterior.log_prob(samples, x=x)).all():
        raise QualityControlError("The log probability is not finite for some samples.")
    if not torch.isfinite(posterior.log_prob(prior_samples, x=x)).all():
        raise QualityControlError(
            "The log probability is not finite for some prior samples."
        )


def psis_diagnostics(
    potential_fn: Callable,
    q: Distribution,
    N: int = int(5e4),
) -> float:
    r"""This will evaluate the posteriors quality by investigating its importance
    weights. If q is a perfect posterior approximation then $q(\theta) \propto
    p(\theta, x_o)$ thus $\log w(\theta) = \log \frac{p(\theta, x_o)}{q(\theta)} =
    \log p(x_o)$ is constant. This function will fit a Generalized Pareto
    distribution to the tails of w. The shape parameter k serves as metric as detailed
    in [1]. In short it is related to the variance of an importance sampling estimate,
    especially for k > 1 the variance will be infinite.

    NOTE: In our experience this metric does distinguish "very bad" from "ok", but
    becomes less sensitive to distinguish "ok" from "good".

    Args:
        potential_fn: Log-potential function of the target (unnormalized log
            posterior).
        q: Variational distribution, should be proportional to
            `exp(potential_fn(theta))`.
        N: Number of samples involved in the test.

    Returns:
        float: Quality metric

    Raises:
        QualityControlError: If too few importance weights are finite to fit the
            tail, or if the fit fails.

    References:
        [1] _Yes, but Did It Work?: Evaluating Variational Inference_, Yuling Yao, Aki
        Vehtari, Daniel Simpson, Andrew Gelman, 2018, https://arxiv.org/abs/1802.02538

        [2] _Pareto Smoothed Importance Sampling_, Aki Vehtari, Daniel Simpson, Andrew
        Gelman, Yuling Yao, Jonah Gabry, 2015, https://arxiv.org/abs/1507.02646
    """
    _, log_importance_weights = importance_sample(
        potential_fn=potential_fn, proposal=q, num_samples=N
    )
    finite_log_weights = log_importance_weights[log_importance_weights.isfinite()]
    # Log weights are only exact up to the rounding of their dtype at their
    # magnitude, which is large e.g. for a potential of many iid trials.
    log_weight_resolution = 8 * torch.finfo(finite_log_weights.dtype).eps
    if len(finite_log_weights) > 0:
        log_weight_resolution *= max(1.0, finite_log_weights.max().abs().item())
    # Double precision, so that tail weights far below the largest do not underflow;
    # on the CPU, as MPS has no float64.
    importance_weights = exponentiate_weights(log_importance_weights.cpu().double())
    importance_weights, _ = importance_weights.sort()
    tail_length = len(largest_weight_indices(importance_weights))
    if tail_length < _MIN_PARETO_TAIL:
        raise QualityControlError(
            f"Only {len(importance_weights)} of the {N} importance weights are "
            "finite, too few to fit the Pareto tail of the PSIS diagnostic, which "
            f"needs at least {5 * _MIN_PARETO_TAIL}."
        )
    # The Pareto distribution is fit to the excesses over the largest weight below
    # the tail, as in [2].
    cutoff = importance_weights[-tail_length - 1]
    excesses = importance_weights[-tail_length:] - cutoff
    # gpdfit scales by the first-quartile excess, so ties at the cutoff leave the fit
    # undefined.
    if excesses[int(tail_length / 4 + 0.5) - 1] == 0:
        # A tied tail can sit on a plateau above most weights, so check all of them.
        if -torch.log(importance_weights[0]) <= max(1e-4, log_weight_resolution):
            # All weights are equal up to rounding, e.g. for q equal to the target:
            # no tail at all. The largest weight is 1.
            return float("-inf")
        raise QualityControlError(
            "Too many importance weights are tied or underflow for the Pareto fit of "
            "the PSIS diagnostic, which indicates very uneven importance weights."
        )
    k, sigma = gpdfit(excesses)
    if not (torch.isfinite(k) and torch.isfinite(sigma) and sigma > 0):
        raise QualityControlError(
            "The Pareto fit of the PSIS diagnostic failed, which indicates "
            "extremely uneven importance weights."
        )
    return float(k)


def proportional_to_joint_diagnostics(
    potential_function: Callable,
    q: Distribution,
    proposal: Optional[Distribution] = None,
    N: int = int(5e4),
) -> float:
    r"""This will evaluate the posteriors quality by investigating its importance
    weights. If q is a perfect posterior approximation then $q(\theta) \propto
    p(\theta, x_o)$. Thus we should be able to fit a line to $(q(\theta),
    p(\theta, x_o))$, whereas the slope will be proportional to the normalizing
    constant. The quality of a linear fit is hence a direct metric for the quality of q.
    We use R2 statistic.

    NOTE: In our experience this metric does distinguish "good" from "ok", but
    becomes less sensitive to distinguish "very bad" from "ok".

    Args:
        potential_function: Log-potential function of the target (unnormalized log
            posterior).
        q: Variational distribution, should be proportional to
            `exp(potential_function(theta))`.
        proposal: Proposal for samples. Typically this is q.
        N: Number of samples involved in the test.

    Returns:
        float: Quality metric

    """

    with torch.no_grad():
        if proposal is None:
            samples = q.sample(Size((N,)))
        else:
            samples = proposal.sample(Size((N,)))
        log_q = q.log_prob(samples)
        log_potential = potential_function(samples)

        X = log_q.exp().unsqueeze(-1)
        Y = log_potential.exp().unsqueeze(-1)
        w = torch.linalg.solve(X.T @ X, X.T @ Y)  # Linear regression

        residuals = Y - w * X
        var_res = torch.sum(residuals**2)
        var_tot = torch.sum((Y - Y.mean()) ** 2)
        r2 = 1 - var_res / var_tot  # R2 statistic to evaluate fit
    return r2.item()


@register_quality_metric(
    name="psis",
    msg="\t Good: Smaller than 0.5  Bad: Larger than 1.0 \t\
         NOTE: Less sensitive to mode collapse.",
)
def psis_q(posterior, N: int = int(5e4)):
    """
    Args:
        posterior: Of type `VIPosterior`. No typing due to circular imports.
    """
    basic_checks(posterior)
    return psis_diagnostics(posterior.potential_fn, posterior.q, N=N)


assert psis_diagnostics.__doc__ is not None
psis_q.__doc__ = psis_diagnostics.__doc__.split("Args:")[0]


@register_quality_metric(
    name="prop",
    msg="\t Good: Larger than 0.5, best is 1.0  Bad: Smaller than 0.5",
)
def proportionality(posterior, N: int = int(5e4)):
    """
    Args:
        posterior: Of type `VIPosterior`. No typing due to circular imports.
    """
    basic_checks(posterior)
    return proportional_to_joint_diagnostics(posterior.potential_fn, posterior.q, N=N)


@register_quality_metric(
    name="prop_prior",
    msg="\t Good: Larger than 0.5, best is 1.0  Bad: Smaller than 0.5",
)
def proportionality_prior(posterior, N: int = int(5e4)):
    """
    Args:
        posterior: Of type `VIPosterior`. No typing due to circular imports.
    """
    basic_checks(posterior)
    return proportional_to_joint_diagnostics(
        posterior.potential_fn, posterior.q, proposal=posterior._prior, N=N
    )


assert proportional_to_joint_diagnostics.__doc__ is not None
proportionality.__doc__ = proportional_to_joint_diagnostics.__doc__.split("Args:")[0]
proportionality_prior.__doc__ = proportional_to_joint_diagnostics.__doc__.split(
    "Args:"
)[0]
