# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture
from torch import Tensor, nn
from torch.distributions import (
    Categorical,
    Distribution,
    Independent,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    Uniform,
    constraints,
)

from sbi.utils.user_input_checks_utils import move_distribution_to_device


class VectorFieldNet(nn.Module, ABC):
    """Abstract base class for vector field estimation networks.

    Used by both flow matching and score matching approaches.
    """

    @abstractmethod
    def forward(self, theta: Tensor, x: Tensor, t: Tensor) -> Tensor:
        """Forward pass to compute the vector field.

        Args:
            theta: Parameters
            x: Conditioning information
            t: Time parameter (scalar or batched)

        Returns:
            Vector field evaluation at the provided points
        """
        pass


class MaskedVectorFieldNet(nn.Module, ABC):
    """Abstract base class for vector field networks with masking support.

    Used by models that require conditioning and edge masking, such as Siformer.
    """

    @abstractmethod
    def forward(
        self,
        inputs: Tensor,
        t: Tensor,
        condition_mask: Tensor,
        edge_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute the vector field with support for conditioning and edge masks.

        Args:
            inputs: Input tensor containing parameters or states.
            t: Time parameter (scalar or batched).
            condition_mask: Mask indicating which parts of the input
            are conditioned (v. latent).
            edge_mask: Optional mask specifying dependencies between inputs
            (edges in the DAG). If None, it defaults to a mask of ones.

        Returns:
            Tensor representing the vector field evaluated at the provided points.
        """
        pass


def _diag_gaussian_log_prob(x: Tensor, mean: Tensor, var: Tensor) -> Tensor:
    """Log-probability of a diagonal Gaussian evaluated at x."""
    diff = x[:, None, :] - mean[None, :, :]
    log_det = torch.log(var).sum(-1)
    quad = (diff**2 / var).sum(-1)
    d = diff.shape[-1]
    return -0.5 * (d * math.log(2 * math.pi) + log_det + quad)


def _full_gaussian_log_prob(x: Tensor, mean: Tensor, cov: Tensor) -> Tensor:
    """Log-probability of a full-covariance Gaussian evaluated at x."""
    diff = x[:, None, :] - mean[None, :, :]
    chol = torch.linalg.cholesky(cov)
    diff_col = diff[..., None]
    solve = torch.cholesky_solve(diff_col, chol[None, ...])
    quad = (diff_col * solve).sum(-2).squeeze(-1)
    log_det = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
    d = diff.shape[-1]
    return -0.5 * (d * math.log(2 * math.pi) + log_det + quad)


def _gmm_density(
    x: Tensor,
    weights: Tensor,
    means: Tensor,
    cov: Tensor,
    covariance_type: str,
) -> Tensor:
    """Evaluate a generalized GMM density (unnormalized weights allowed)."""
    if covariance_type == "diag":
        log_probs = _diag_gaussian_log_prob(x, means, cov)
    elif covariance_type == "full":
        log_probs = _full_gaussian_log_prob(x, means, cov)
    else:
        raise ValueError(f"Unsupported covariance_type: {covariance_type}")
    return torch.sum(weights[None, :] * torch.exp(log_probs), dim=1)


def _fit_gmm_ratio_impl(
    train_prior: Distribution,
    test_prior: Distribution,
    num_components: int,
    num_steps: int = 10_000,
    batch_size: int = 1_000,
    lr: float = 1e-2,
    covariance_type: str = "diag",
    min_cov: float = 1e-4,
    max_log_ratio: float = 50.0,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[Tensor, Tensor, Tensor]:
    """Fit a generalized GMM to the prior ratio q(theta) / p(theta)."""
    num_components = int(num_components)
    device = torch.device(device)
    train_prior = move_distribution_to_device(train_prior, device)
    test_prior = move_distribution_to_device(test_prior, device)
    with torch.no_grad():
        init_means = test_prior.sample((num_components,)).to(device)
        init_means = init_means.reshape(num_components, -1)

    d = init_means.shape[-1]
    raw_weights = torch.ones(num_components, device=device, requires_grad=True)
    means = init_means.clone().detach().requires_grad_(True)

    if covariance_type == "diag":
        raw_cov = torch.full(
            (num_components, d),
            math.log(math.exp(1.0) - 1.0),
            device=device,
            requires_grad=True,
        )
    elif covariance_type == "full":
        raw_cov = torch.zeros(num_components, d, d, device=device, requires_grad=True)
        raw_cov.data.copy_(torch.eye(d, device=device)[None, ...])
    else:
        raise ValueError(f"Unsupported covariance_type: {covariance_type}")

    optimizer = torch.optim.Adam([raw_weights, means, raw_cov], lr=lr)

    with torch.enable_grad():
        for _ in range(num_steps):
            theta = train_prior.sample((batch_size,)).to(device)
            theta = theta.reshape(batch_size, -1)
            log_p = train_prior.log_prob(theta).reshape(batch_size, -1).sum(-1)
            log_q = test_prior.log_prob(theta).reshape(batch_size, -1).sum(-1)
            log_p = torch.where(
                torch.isfinite(log_p), log_p, torch.full_like(log_p, -1e8)
            )
            log_q = torch.where(
                torch.isfinite(log_q), log_q, torch.full_like(log_q, -1e8)
            )
            log_ratio = log_q - log_p
            log_ratio = torch.where(
                torch.isfinite(log_ratio), log_ratio, torch.full_like(log_ratio, -1e8)
            )
            log_ratio = torch.clamp(log_ratio, max=max_log_ratio)
            ratio = torch.exp(log_ratio)

            weights = raw_weights
            if covariance_type == "diag":
                cov = F.softplus(raw_cov) + min_cov
            else:
                cov = raw_cov
                cov = cov @ cov.transpose(-1, -2)
                cov = cov + min_cov * torch.eye(d, device=device)[None, ...]

            gmm_val = _gmm_density(theta, weights, means, cov, covariance_type)
            loss = torch.mean((gmm_val - ratio) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    weights = raw_weights.detach()
    means = means.detach()
    if covariance_type == "diag":
        cov = F.softplus(raw_cov).detach() + min_cov
    else:
        cov = raw_cov.detach()
        cov = cov @ cov.transpose(-1, -2)
        cov = cov + min_cov * torch.eye(d, device=device)[None, ...]

    return weights, means, cov


class _HashableById:
    __slots__ = ("obj", "_id")

    def __init__(self, obj: Distribution):
        """Wraps a non-hashable Distribution to make it cache-key compatible."""
        self.obj = obj
        self._id = id(obj)

    def __hash__(self) -> int:
        return self._id

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _HashableById) and self._id == other._id


def _ensure_hashable(dist: Distribution) -> Distribution | _HashableById:
    """Return a hashable object for caching, wrapping when needed."""
    try:
        hash(dist)
        return dist
    except TypeError:
        return _HashableById(dist)


@lru_cache(maxsize=32)
def _fit_gmm_ratio_cached(
    train_prior_h: Distribution | _HashableById,
    test_prior_h: Distribution | _HashableById,
    num_components: int,
    num_steps: int = 10_000,
    batch_size: int = 1_000,
    lr: float = 1e-2,
    covariance_type: str = "diag",
    min_cov: float = 1e-4,
    max_log_ratio: float = 50.0,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[Tensor, Tensor, Tensor]:
    """Cached wrapper for GMM ratio fitting.

    This avoids re-running the costly optimization when the same priors and
    hyperparameters are used repeatedly (e.g. when a guidance adaptor is
    constructed per potential call).
    """
    train_prior = (
        train_prior_h.obj if isinstance(train_prior_h, _HashableById) else train_prior_h
    )
    test_prior = (
        test_prior_h.obj if isinstance(test_prior_h, _HashableById) else test_prior_h
    )
    return _fit_gmm_ratio_impl(
        train_prior,
        test_prior,
        num_components,
        num_steps=num_steps,
        batch_size=batch_size,
        lr=lr,
        covariance_type=covariance_type,
        min_cov=min_cov,
        max_log_ratio=max_log_ratio,
        device=device,
    )


def fit_gmm_ratio(
    train_prior: Distribution,
    test_prior: Distribution,
    num_components: int,
    num_steps: int = 10_000,
    batch_size: int = 1_000,
    lr: float = 1e-2,
    covariance_type: str = "diag",
    min_cov: float = 1e-4,
    max_log_ratio: float = 50.0,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[Tensor, Tensor, Tensor]:
    """Fits a generalized GMM to the prior ratio q(theta) / p(theta).

    Uses an LRU cache keyed by priors and hyperparameters to avoid re-fitting when
    guidance adapters are repeatedly instantiated with the same settings.

    References:
    - "Prior Guidance for Diffusion Models" (arXiv:2510.13763)
    """
    return _fit_gmm_ratio_cached(
        _ensure_hashable(train_prior),
        _ensure_hashable(test_prior),
        num_components,
        num_steps=num_steps,
        batch_size=batch_size,
        lr=lr,
        covariance_type=covariance_type,
        min_cov=min_cov,
        max_log_ratio=max_log_ratio,
        device=device,
    )


# -----------------------------------------------------------------------------
# Moved from score_utils.py
# -----------------------------------------------------------------------------
# Automatic denoising ------------------------------------------------------


def denoise(p: Distribution, m: Tensor, s: Tensor, x_t: Tensor) -> Distribution:
    """Returns the denoised distribution p(X | X_t = x_t).

    This return the posterior distribution p(X | X_t = x_t) given the prior
    distribution p(X) and the following generative process X_t = m * X + s*ε, where
    ε ~ N(0, 1).

    Args:
        p: The prior distribution p(X).
        m: The scaling factor m.
        s: The standard deviation of the noise s.
        x_t: The observation X_t.

    Returns:
        The posterior distribution p(X | X_t = x_t).
    """
    if isinstance(p, Independent):
        return denoise_independent(p, m, s, x_t)
    elif isinstance(p, MixtureSameFamily):
        return denoise_mixture(p, m, s, x_t)
    elif isinstance(p, Normal):
        return denoise_gaussian(p, m, s, x_t)
    elif isinstance(p, MultivariateNormal):
        return denoise_multivariate_gaussian(p, m, s, x_t)
    elif isinstance(p, Uniform):
        return denoise_uniform(p, m, s, x_t)
    else:
        return denoise_general(p, m, s, x_t)


def denoise_independent(
    p: Independent,
    m: Tensor,
    s: Tensor,
    x_t: Tensor,
    _outer_event_ndim: int = 0,
) -> Independent | Distribution:
    """Denoise an independent distribution.

    Args:
        p: The prior independent distribution.
        m: The scaling factor m.
        s: The standard deviation of the noise s.
        x_t: The observation X_t.

    Returns:
        The posterior independent distribution.
    """
    exact_types = (Independent, MixtureSameFamily, Normal, MultivariateNormal, Uniform)
    if not isinstance(p.base_dist, exact_types):
        # Fit the whole prior: wrapping a fitted base would fold the batch of x_t
        # into the event.
        return denoise_general(p, m, s, x_t)
    event_ndim = _outer_event_ndim + p.reinterpreted_batch_ndims
    if isinstance(p.base_dist, Normal):
        denoised_base_dist = denoise_gaussian(
            p.base_dist, m, s, x_t, event_ndim=event_ndim
        )
    elif isinstance(p.base_dist, Independent):
        denoised_base_dist = denoise_independent(
            p.base_dist, m, s, x_t, _outer_event_ndim=event_ndim
        )
    else:
        denoised_base_dist = denoise(p.base_dist, m, s, x_t)
    batch_shape = denoised_base_dist.batch_shape
    if len(batch_shape) < p.reinterpreted_batch_ndims:
        return denoised_base_dist
    else:
        return Independent(
            denoised_base_dist, p.reinterpreted_batch_ndims, validate_args=False
        )


def _strip_trailing_singletons(t: Tensor, max_axes: int) -> Tensor:
    """Remove up to `max_axes` trailing singleton axes from a scale tensor."""
    for _ in range(max_axes):
        if t.dim() == 0 or t.shape[-1] != 1:
            break
        t = t.squeeze(-1)
    return t


def _align_gaussian_scales(
    m: Tensor,
    s: Tensor,
    mean_0: Tensor,
    x_t: Optional[Tensor] = None,
    event_ndim: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """Align scales with the prior parameter shape and, if given, `x_t`'s batch."""
    if event_ndim is None:
        event_ndim = mean_0.dim()
    leading_ndim = None
    target_shape = None
    if x_t is not None:
        try:
            target_shape = torch.broadcast_shapes(x_t.shape, mean_0.shape)
        except RuntimeError as e:
            raise ValueError(
                f"x_t shape {tuple(x_t.shape)} is not broadcast-compatible with "
                f"prior parameter shape {tuple(mean_0.shape)}."
            ) from e
        leading_ndim = max(0, x_t.dim() - event_ndim)

    def align(t: Tensor) -> Tensor:
        # Leave scales that already broadcast without adding new axes alone.
        # This preserves event-shaped scales and fully aligned batch scales.
        if target_shape is not None:
            try:
                if torch.broadcast_shapes(t.shape, target_shape) == target_shape:
                    return t
            except RuntimeError:
                pass
        else:
            try:
                torch.broadcast_shapes(t.shape, mean_0.shape)
            except RuntimeError:
                pass
            else:
                return t

        if leading_ndim is not None:
            t = _strip_trailing_singletons(
                t, min(event_ndim, max(0, t.dim() - leading_ndim))
            )
        else:
            t = _strip_trailing_singletons(t, event_ndim)
        if leading_ndim is not None and t.dim() < leading_ndim:
            t = t.reshape((1,) * (leading_ndim - t.dim()) + tuple(t.shape))
        if event_ndim:
            t = t.reshape(tuple(t.shape) + (1,) * event_ndim)
        return t

    return align(m), align(s)


def _add_component_axis(t: Tensor, event_ndim: int) -> Tensor:
    """Insert a component singleton axis before the trailing event axes."""
    t = _strip_trailing_singletons(t, event_ndim)
    t = t.unsqueeze(-1)
    if event_ndim:
        t = t.reshape(tuple(t.shape) + (1,) * event_ndim)
    return t


def _is_normal_component(dist: Distribution) -> bool:
    """Return whether `dist` is Normal or nested Independent wrappers of Normal."""
    while isinstance(dist, Independent):
        dist = dist.base_dist
    return isinstance(dist, Normal)


def denoise_gaussian(
    p: Normal,
    m: Tensor,
    s: Tensor,
    x_t: Tensor,
    event_ndim: Optional[int] = None,
) -> Normal:
    """Denoise a Gaussian distribution.

    Args:
        p: The prior Gaussian distribution.
        m: The scaling factor.
        s: The standard deviation of the noise.
        x_t: The observed data.
        event_ndim: Number of trailing event axes in `p.loc`. Defaults to all axes.

    Returns:
        The posterior Gaussian distribution.
    """
    mean_0 = p.loc
    std_0 = p.scale
    m, s = _align_gaussian_scales(m, s, mean_0, x_t, event_ndim)

    # Calculate the posterior mean and variance
    posterior_variance = 1 / (1 / std_0**2 + m**2 / s**2)
    posterior_mean = posterior_variance * (mean_0 / std_0**2 + m * x_t / s**2)
    posterior_std = torch.sqrt(posterior_variance)

    return Normal(posterior_mean, posterior_std, validate_args=False)


def denoise_multivariate_gaussian(
    p: MultivariateNormal, m: Tensor, s: Tensor, x_t: Tensor
) -> MultivariateNormal:
    """Denoise a multivariate Gaussian distribution.

    Args:
        p: The prior multivariate Gaussian distribution.
        m: The scaling factor.
        s: The standard deviation of the noise.
        x_t: The observed data.

    Returns:
        The posterior multivariate Gaussian distribution.
    """
    mean0 = p.loc
    cov0 = p.covariance_matrix
    n = cov0.size(-1)  # type: ignore
    # Support batch dimensions by expanding the identity matrix to match cov0's
    # batch shape
    batch_shape = cov0.shape[:-2]  # type: ignore
    id_matrix = torch.eye(n, dtype=cov0.dtype, device=cov0.device)  # type: ignore
    id_matrix = id_matrix.expand(*batch_shape, n, n)
    precision_prior = torch.linalg.inv(cov0)
    # Reshape m and s so the operation broadcasts correctly over batch dims
    precision_likelihood = (m**2 / s**2)[..., None, None] * id_matrix
    posterior_cov = torch.linalg.inv(precision_prior + precision_likelihood)
    # unsqueeze mean0 and x_t for proper matrix multiplication
    term1 = torch.matmul(precision_prior, mean0.unsqueeze(-1))
    term2 = (m / s**2)[..., None] * x_t.unsqueeze(-1)
    posterior_mean = torch.matmul(posterior_cov, term1 + term2).squeeze(-1)
    return MultivariateNormal(
        posterior_mean, covariance_matrix=posterior_cov, validate_args=False
    )


def denoise_mixture(
    p: MixtureSameFamily, m: Tensor, s: Tensor, x_t: Tensor
) -> MixtureSameFamily:
    """Denoise a MixtureSameFamily distribution.

    Args:
        p: The prior MixtureSameFamily distribution.
        m: The scaling factor m.
        s: The standard deviation of the noise.
        x_t: The observed data.

    Returns:
        The posterior MixtureSameFamily distribution.
    """
    mixture_dist = p.mixture_distribution
    component_dist = p.component_distribution
    event_ndim = len(p.event_shape)
    # The component axis goes between the batch of x_t and the event.
    x_t = x_t.unsqueeze(-1 - event_ndim)
    if _is_normal_component(component_dist):
        m = _add_component_axis(m, event_ndim)
        s = _add_component_axis(s, event_ndim)
    if isinstance(component_dist, Normal):
        denoised_components = denoise_gaussian(component_dist, m, s, x_t, event_ndim=0)
        component_loglikelihood = marginalize_gaussian(
            component_dist, m, s, event_ndim=0
        ).log_prob(x_t)
    else:
        denoised_components = denoise(component_dist, m, s, x_t)
        # Update the logits to reflect the new likelihoods
        component_loglikelihood = marginalize(component_dist, m, s).log_prob(x_t)
    denoised_logits = mixture_dist.logits + component_loglikelihood
    # Normalize the logits
    denoised_logits = denoised_logits - denoised_logits.logsumexp(dim=-1, keepdims=True)
    return MixtureSameFamily(
        Categorical(logits=denoised_logits, validate_args=False),
        denoised_components,
        validate_args=False,
    )


def denoise_uniform(
    p: Uniform, m: Tensor, s: Tensor, x_t: Tensor
) -> 'UniformNormalPosterior':
    """Denoise a uniform distribution.

    Args:
        p: The prior uniform distribution.
        m: The scaling factor m.
        s: The standard deviation of the noise s.
        x_t: The observed data.

    Returns:
        The posterior uniform distribution.
    """
    return UniformNormalPosterior(p.low, p.high, m, s, x_t)  # type: ignore


def denoise_general(
    p: Distribution,
    m: Tensor,
    s: Tensor,
    x_t: Tensor,
) -> MixtureSameFamily:
    """Denoise a general distribution.

    This is an approximate method intended for general distributions. It fits a
    Gaussian Mixture Model (GMM) to the empirical distribution, which can then be
    denoised analytically using the denoise_mixture function.

    NOTE: Why GMM not KDE or MC methods? This is because in one intended use case we
    require access to the score function (i.e. the gradient of the log density), and
    this gradient is rather ill-behave for particle-based approximations.

    Args:
        p: The prior empirical distribution.
        m: The scaling factor m.
        s: The standard deviation of the noise s.
        x_t: The observed data.

    Returns:
        The posterior empirical distribution.
    """
    # `fit_gmm` caches by prior; a prior moved in place keeps its key.
    gmm = move_distribution_to_device(fit_gmm(p), x_t.device)
    return denoise_mixture(gmm, m, s, x_t)


# Automatic marginalization -----------------------------------------------


def marginalize(p: Distribution, m: Tensor, s: Tensor) -> Distribution:
    """Given the prior distribution p(X), scaling factor m, and standard deviation of
    the noise s, return the marginal distribution p(X_t).

    Args:
        p: The prior distribution p(X).
        m: The scaling factor m.
        s: The standard deviation of the noise s.

    Raises:
        NotImplementedError: If the distribution is not supported.

    Returns:
        The marginal distribution p(X_t).
    """
    if isinstance(p, Independent):
        return marginalize_independent(p, m, s)
    elif isinstance(p, Normal):
        return marginalize_gaussian(p, m, s)
    elif isinstance(p, MultivariateNormal):
        return marginalize_multivariate_gaussian(p, m, s)
    elif isinstance(p, Uniform):
        return marginalize_uniform(p, m, s)
    elif isinstance(p, MixtureSameFamily):
        return marginalize_mixture(p, m, s)
    else:
        return marginalize_empirical(p, m, s)


def marginalize_independent(
    p: Independent, m: Tensor, s: Tensor, _outer_event_ndim: int = 0
) -> Independent | Distribution:
    """Marginalize an independent distribution.

    Args:
        p: The prior independent distribution.
        m: The scaling factor m.
        s: The standard deviation of the noise s.

    Returns:
        The marginal independent distribution.
    """
    event_ndim = _outer_event_ndim + p.reinterpreted_batch_ndims
    if isinstance(p.base_dist, Normal):
        marg_base_dist = marginalize_gaussian(p.base_dist, m, s, event_ndim=event_ndim)
    elif isinstance(p.base_dist, Independent):
        marg_base_dist = marginalize_independent(
            p.base_dist, m, s, _outer_event_ndim=event_ndim
        )
    else:
        marg_base_dist = marginalize(p.base_dist, m, s)
    batch_shape = marg_base_dist.batch_shape
    if len(batch_shape) < p.reinterpreted_batch_ndims:
        return marg_base_dist
    else:
        return Independent(
            marg_base_dist, p.reinterpreted_batch_ndims, validate_args=False
        )


def marginalize_mixture(
    p: MixtureSameFamily, m: Tensor, s: Tensor
) -> MixtureSameFamily:
    """Marginalize a MixtureSameFamily distribution.

    Args:
        p: The prior MixtureSameFamily distribution.
        m: The scaling factor m.
        s: The standard deviation of the noise s.

    Returns:
        The marginal MixtureSameFamily distribution.
    """
    event_ndim = len(p.event_shape)
    if _is_normal_component(p.component_distribution):
        m = _add_component_axis(m, event_ndim)
        s = _add_component_axis(s, event_ndim)
    if isinstance(p.component_distribution, Normal):
        marg_components = marginalize_gaussian(
            p.component_distribution, m, s, event_ndim=0
        )
    else:
        marg_components = marginalize(p.component_distribution, m, s)
    mixture_distribution = p.mixture_distribution
    if mixture_distribution.logits.shape != marg_components.batch_shape:
        mixture_distribution = Categorical(
            logits=mixture_distribution.logits.expand(marg_components.batch_shape),
            validate_args=False,
        )
    return MixtureSameFamily(
        mixture_distribution,
        marg_components,
        validate_args=False,
    )


def marginalize_gaussian(
    p: Normal,
    m: Tensor,
    s: Tensor,
    event_ndim: Optional[int] = None,
) -> Normal:
    """Marginalize a Gaussian distribution.

    Args:
        p: The prior Gaussian distribution.
        m: The scaling factor.
        s: The standard deviation of the noise.
        event_ndim: Number of trailing event axes in `p.loc`. Defaults to all axes.

    Returns:
        The marginal Gaussian distribution.
    """
    mean_0 = p.loc
    std_0 = p.scale
    m, s = _align_gaussian_scales(m, s, mean_0, event_ndim=event_ndim)

    # Calculate the marginal mean and variance
    marginal_mean = m * mean_0
    marginal_variance = (m * std_0) ** 2 + s**2
    marginal_std = torch.sqrt(marginal_variance)

    return Normal(marginal_mean, marginal_std, validate_args=False)


def marginalize_multivariate_gaussian(
    p: MultivariateNormal, m: Tensor, s: Tensor
) -> MultivariateNormal:
    """Marginalize a multivariate Gaussian distribution.

    Given an observation model xₜ = m * x + ε with independent noise ε ~ N(0, s² I),
    where x ~ p, return the marginal distribution p(xₜ) as a MultivariateNormal.

    Args:
        p: The prior multivariate Gaussian distribution.
        m: The scaling factor.
        s: The standard deviation of the noise.

    Returns:
        The marginal multivariate Gaussian distribution p(xₜ).
    """
    mean_0 = p.loc
    cov_0 = p.covariance_matrix

    marginal_mean = m * mean_0
    marginal_cov = (m**2) * cov_0 + s**2 * torch.eye(
        mean_0.shape[-1],
        dtype=cov_0.dtype,  # type: ignore
        device=cov_0.device,  # type: ignore
    )

    return MultivariateNormal(
        marginal_mean, covariance_matrix=marginal_cov, validate_args=False
    )


def marginalize_uniform(p: Uniform, m: Tensor, s: Tensor) -> 'UniformNormalConvolution':
    """Marginalize a uniform distribution.

    Args:
        p: The prior uniform distribution.
        m: The scaling factor.
        s: The standard deviation of the noise.

    Returns:
        The marginal uniform distribution.
    """

    return UniformNormalConvolution(p.low, p.high, m, s)  # type: ignore


def marginalize_empirical(
    p: Distribution, m: Tensor, s: Tensor, num_particles: int = 5000
) -> MixtureSameFamily:
    """Marginalize an empirical distribution.

    Args:
        p: The prior empirical distribution.
        m: The scaling factor m.
        s: The standard deviation of the noise s.
        num_particles: Number of particles to sample. Defaults to 5000.

    Returns:
        The marginal empirical distribution.
    """
    # `fit_gmm` caches by prior; a prior moved in place keeps its key.
    gmm_approx = move_distribution_to_device(fit_gmm(p), torch.as_tensor(m).device)
    return marginalize_mixture(gmm_approx, m, s)


# Special distributions:
_GAUSS_LEGENDRE = np.polynomial.legendre.leggauss(32)


class UniformNormalPosterior(Distribution):
    """Posterior distribution for a uniform prior and normal likelihood.

    Only the mean and the variance are implemented: the iid score corrections
    use nothing else.

    Args:
        low: Lower bound of the uniform distribution.
        high: Upper bound of the uniform distribution.
        m: Scaling factor.
        s: Standard deviation of the noise.
        x_t: Observed data.
        validate_args: Whether to validate arguments. Defaults to False: the
            clamps below absorb degenerate intermediates that validation rejects.
    """

    arg_constraints = {
        "low": constraints.real,
        "high": constraints.real,
        "m": constraints.real,
        "s": constraints.positive,
        "x_t": constraints.real,
    }  # type: ignore
    has_rsample: bool = False

    def __init__(
        self,
        low: Tensor | float,
        high: Tensor | float,
        m: Tensor | float,
        s: Tensor | float,
        x_t: Tensor | float,
        validate_args: Optional[bool] = False,
    ) -> None:
        self.low = torch.as_tensor(low)
        self.high = torch.as_tensor(high)
        self.m = torch.as_tensor(m)
        self.s = torch.as_tensor(s)
        self.x_t = torch.as_tensor(x_t)

        # Posterior is a truncated normal with:
        self.mu = self.x_t / self.m
        self.sigma = self.s / torch.abs(self.m)

        # In standard units the box is [alpha, beta]; c is its point closest to the
        # mode.
        alpha = (self.low - self.mu) / self.sigma
        beta = (self.high - self.mu) / self.sigma
        c = torch.maximum(alpha, beta.clamp(max=0))

        # Moments of y = z - c by quadrature: the density of y is proportional to
        # exp(-c y - y**2 / 2) <= 1, so no terms of order c**2 cancel, and beyond
        # `reach` it is below exp(-32) of its peak.
        reach = 64 / (torch.sqrt(c**2 + 64) + c.abs())
        y_lo = (alpha - c).clamp(min=-reach)
        y_hi = (beta - c).clamp(max=reach)
        nodes, weights = (
            torch.as_tensor(t, dtype=y_lo.dtype, device=y_lo.device)
            for t in _GAUSS_LEGENDRE
        )
        half = ((y_hi - y_lo) / 2).unsqueeze(-1)
        y = y_lo.unsqueeze(-1) + half * (nodes + 1)
        density = weights * torch.exp(-c.unsqueeze(-1) * y - y**2 / 2)
        prob = density / density.sum(-1, keepdim=True)
        mean_y = (prob * y).sum(-1)
        var_y = (prob * (y - mean_y.unsqueeze(-1)) ** 2).sum(-1)
        self._mean = self.mu + self.sigma * (c + mean_y)
        self._variance = self.sigma**2 * var_y

        batch_shape = torch.broadcast_shapes(
            self.low.shape, self.high.shape, self.m.shape, self.s.shape, self.x_t.shape
        )
        event_shape = torch.Size()
        super().__init__(batch_shape, event_shape, validate_args=validate_args)

    @property
    def mean(self) -> Tensor:
        return self._mean

    @property
    def variance(self) -> Tensor:
        return self._variance


def _log_normal_upper_tail(z: Tensor) -> Tensor:
    """log(1 - Phi(z)), with the asymptotic series (Abramowitz and Stegun 7.1.23)
    where erfc would underflow or its second derivative overflow in float32.

    Unlike torch.special.log_ndtr, it runs on MPS.
    """
    use_direct = z < 8.0
    z_direct = torch.where(use_direct, z, 8.0)
    z_series = torch.where(use_direct, 8.0, z)
    direct = torch.log(0.5 * torch.erfc(z_direct / math.sqrt(2)))
    inv_sq = z_series.pow(-2)
    series = (
        -0.5 * z_series.pow(2)
        - torch.log(z_series)
        - 0.5 * math.log(2 * math.pi)
        + torch.log1p(inv_sq * (-1 + inv_sq * (3 + inv_sq * (-15 + 105 * inv_sq))))
    )
    return torch.where(use_direct, direct, series)


class UniformNormalConvolution(Distribution):
    """Convolution of a uniform distribution with a normal distribution.

    Args:
        low: Lower bound of the uniform distribution.
        high: Upper bound of the uniform distribution.
        scale: Scaling factor.
        noise: Standard deviation of the noise.
        validate_args: Whether to validate arguments. Defaults to False (see
            UniformNormalPosterior).
    """

    arg_constraints = {
        "low": constraints.real,
        "high": constraints.real,
        "scale": constraints.real,
        "noise": constraints.positive,
    }  # type: ignore
    support = constraints.real  # type: ignore
    has_rsample: bool = False

    def __init__(
        self,
        low: Tensor | float,
        high: Tensor | float,
        scale: Tensor | float,
        noise: Tensor | float,
        validate_args=False,
    ) -> None:
        self.low = torch.as_tensor(low)
        self.high = torch.as_tensor(high)
        self.scale = torch.as_tensor(scale)
        self.noise = torch.as_tensor(noise)

        batch_shape = torch.broadcast_shapes(
            self.low.shape, self.high.shape, self.scale.shape, self.noise.shape
        )

        event_shape = torch.Size()
        super().__init__(batch_shape, event_shape, validate_args=validate_args)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        shape = sample_shape + self.batch_shape  # type: ignore
        # Sample uniformly over [low, high]
        x = torch.rand(shape, device=self.low.device)
        x = x * (self.high - self.low) + self.low
        noise_sample = torch.randn(shape, device=self.noise.device) * self.noise
        return self.scale * x + noise_sample

    def log_prob(self, value: Tensor) -> Tensor:
        """Log density of the scaled box convolved with the Gaussian noise.

        With [u_lo, u_hi] the box [low, high] times scale, the density is
        p(value) = [Phi((value - u_lo)/noise) - Phi((value - u_hi)/noise)]
        / (u_hi - u_lo).

        Args:
            value: Points at which to evaluate the density.

        Returns:
            Log density at each point of `value`.
        """
        u_lo = torch.minimum(self.scale * self.low, self.scale * self.high)
        u_hi = torch.maximum(self.scale * self.low, self.scale * self.high)
        z_lo = (value - u_lo) / self.noise
        z_hi = (value - u_hi) / self.noise
        # The mass Phi(-near) - Phi(-far) from the tail probabilities on value's side
        # of the box, in log space, so it keeps its slope far outside the box.
        right = z_lo + z_hi > 0
        near = torch.where(right, z_hi, -z_lo)
        far = torch.where(right, z_lo, -z_hi)
        # A box much narrower than the noise is a Gaussian up to O(width^2 / noise^2),
        # where the CDF difference would cancel.
        narrow = u_hi - u_lo < 1e-3 * self.noise
        width = torch.where(narrow, 1.0, u_hi - u_lo)
        log_near = _log_normal_upper_tail(near)
        log_ratio = torch.where(narrow, -1.0, _log_normal_upper_tail(far) - log_near)
        # Far out, near and far can round together in float32 just above `narrow`.
        log_ratio = log_ratio.clamp_max(-torch.finfo(log_ratio.dtype).tiny)
        box = log_near + torch.log(-torch.expm1(log_ratio)) - torch.log(width)
        point = Normal((u_lo + u_hi) / 2, self.noise, validate_args=False)
        return torch.where(narrow, point.log_prob(value), box)


# Utility functions --------------------------------------------------------


@lru_cache()
def fit_gmm(
    distribution: Distribution,
    num_components: int = 10,
    num_samples: Optional[int] = None,
    random_state: int = 0,
) -> MixtureSameFamily:
    """Fit a Gaussian Mixture Model (GMM) to a distribution.

    Args:
        distribution: The distribution to fit the GMM to.
        num_components: Number of GMM components. Defaults to 10.
        num_samples: Number of samples to draw from the distribution.
            If None, uses 1000 * d * num_components, where d is the dimension.
        random_state: Random state for reproducibility. Defaults to 0.

    Returns:
        The fitted GMM as a MixtureSameFamily distribution.
    """
    # Sample particles from the distribution
    if num_samples is None:
        d = distribution.event_shape.numel()
        num_samples = 1000 * d * num_components
    samples = distribution.sample((num_samples,))
    # Reshape to 2D array: (num_samples, features)
    samples_np = samples.detach().cpu().numpy().reshape(num_samples, -1)

    # Fit the Gaussian Mixture Model using scikit-learn
    gmm = GaussianMixture(n_components=num_components, random_state=random_state).fit(
        samples_np
    )

    # Convert parameters to torch tensors
    weights = torch.tensor(gmm.weights_, dtype=samples.dtype, device=samples.device)
    means = torch.tensor(gmm.means_, dtype=samples.dtype, device=samples.device)
    covariances = torch.tensor(
        gmm.covariances_, dtype=samples.dtype, device=samples.device
    )

    # Multivariate also in one dimension, so that the GMM keeps the event (1,).
    components = MultivariateNormal(
        means, covariance_matrix=covariances, validate_args=False
    )

    # Construct and return the MixtureSameFamily distribution
    return MixtureSameFamily(
        Categorical(probs=weights, validate_args=False),
        components,
        validate_args=False,
    )


def mv_diag_or_dense(A_diag_or_dense: Tensor, b: Tensor, batch_dims: int = 0) -> Tensor:
    """Dot product for diagonal or dense matrices.

    Args:
        A_diag_or_dense: Diagonal or dense matrix.
        b: Dense matrix/vector.
        batch_dims: Number of batch dimensions. Defaults to 0.

    Returns:
        The result of A * b (or A @ b).
    """
    A_dims = A_diag_or_dense.ndim - batch_dims
    if A_dims == 1:
        return A_diag_or_dense * b
    else:
        return torch.einsum('...ij,...j->...i', A_diag_or_dense, b)


def solve_diag_or_dense(
    A_diag_or_dense: Tensor, b: Tensor, batch_dims: int = 0
) -> Tensor:
    """Solve a linear system with a diagonal or dense matrix.

    Args:
        A_diag_or_dense: Diagonal or dense matrix.
        b: Dense matrix/vector.
        batch_dims: Number of batch dimensions. Defaults to 0.

    Returns:
        The solution to the linear system A x = b.
    """
    A_dim = A_diag_or_dense.ndim - batch_dims
    if A_dim == 1:
        return b / A_diag_or_dense
    else:
        return torch.linalg.solve(A_diag_or_dense, b)


def add_diag_or_dense(
    A_diag_or_dense: Tensor, B_diag_or_dense: Tensor, batch_dims: int = 0
) -> Tensor:
    """Add two diagonal or dense matrices, considering batch dimensions.

    Args:
        A_diag_or_dense: Diagonal or dense matrix.
        B_diag_or_dense: Diagonal or dense matrix.
        batch_dims: Number of batch dimensions. Defaults to 0.

    Returns:
        The sum of the two matrices.
    """
    A_ndim = A_diag_or_dense.ndim - batch_dims
    B_ndim = B_diag_or_dense.ndim - batch_dims

    if (A_ndim == 1 and B_ndim == 1) or (A_ndim == 2 and B_ndim == 2):
        return A_diag_or_dense + B_diag_or_dense
    elif A_ndim == 2 and B_ndim == 1:
        return A_diag_or_dense + torch.diag_embed(B_diag_or_dense)
    elif A_ndim == 1 and B_ndim == 2:
        return torch.diag_embed(A_diag_or_dense) + B_diag_or_dense
    else:
        raise ValueError("Incompatible dimensions for addition")


class _EigenvalueMap(torch.autograd.Function):
    r"""Computes :math:`V \operatorname{diag}(\text{values}) V^T`, where `values` map
    the `eigenvalues` of `matrix`, with eigenvectors `V`.

    The map is piecewise linear: two eigenvalues lie on the same linear piece when
    their `slopes` agree and the boolean mask `pieces`, which separates parts with a
    jump between them, agrees. The backward of `torch.linalg.eigh` divides by
    eigenvalue gaps and is NaN at repeated eigenvalues. This backward uses the divided
    differences of the map instead (Daleckii-Krein): the slope within a piece, which
    is finite.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(
        matrix: Tensor,
        eigenvalues: Tensor,
        eigenvectors: Tensor,
        values: Tensor,
        slopes: Tensor,
        pieces: Tensor,
    ) -> Tensor:
        return (eigenvectors * values[..., None, :]) @ eigenvectors.mT

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        ctx.save_for_backward(*inputs[1:])

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tuple[Optional[Tensor], ...]:
        eigenvalues, eigenvectors, values, slopes, pieces = ctx.saved_tensors
        grad_output = grad_output.to(eigenvectors.dtype)  # autocast in the forward
        rotated = eigenvectors.mT @ grad_output @ eigenvectors
        slope = slopes[..., :, None]
        same_piece = (slope == slopes[..., None, :]) & (
            pieces[..., :, None] == pieces[..., None, :]
        )
        gaps = eigenvalues[..., :, None] - eigenvalues[..., None, :]
        rises = values[..., :, None] - values[..., None, :]
        divided_differences = torch.where(
            same_piece, slope, rises / torch.where(same_piece, 1.0, gaps)
        )
        # The diagonal, along the eigenvalues, flows through `values`.
        divided_differences = divided_differences * (
            1 - torch.eye(values.shape[-1]).to(values)
        )
        symmetric = (rotated + rotated.mT) / 2
        grad_matrix = eigenvectors @ (divided_differences * symmetric) @ eigenvectors.mT
        return grad_matrix, None, None, rotated.diagonal(dim1=-2, dim2=-1), None, None
