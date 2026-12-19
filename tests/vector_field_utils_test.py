# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import pytest
import torch
from torch.distributions import (
    Categorical,
    Independent,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    Uniform,
)
from torch.special import log_ndtr

from sbi.utils.vector_field_utils import (
    UniformNormalConvolution,
    denoise,
    denoise_gaussian,
    marginalize,
    marginalize_gaussian,
)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
def test_uniform_normal_convolution_integrates_to_one(scale: float):
    dist = UniformNormalConvolution(
        torch.tensor(0.5, dtype=torch.float64),
        torch.tensor(2.5, dtype=torch.float64),
        torch.tensor(scale, dtype=torch.float64),
        torch.tensor(0.3, dtype=torch.float64),
    )
    grid = torch.linspace(-5.0, 10.0, 30001, dtype=torch.float64)
    integral = torch.trapezoid(dist.log_prob(grid).exp(), grid)
    assert torch.isclose(integral, torch.tensor(1.0, dtype=torch.float64), atol=1e-4)


@pytest.mark.parametrize(
    "value",
    # 9.5 (just past the switch to the series), 10, 13 and 500 noise stds out.
    [-1.95, 1.95, -2.0, 2.0, -2.3, 2.3, -51.0, 51.0],
)
def test_uniform_normal_convolution_tail_score(value: float):
    """In float32, the score far outside the box must follow the Gaussian tail, and
    its derivative (PriorGuide differentiates the score) must stay finite."""
    low, high, noise = -1.0, 1.0, 0.1
    dist = UniformNormalConvolution(low, high, 1.0, noise)
    theta = torch.tensor(value, requires_grad=True)
    score = torch.autograd.grad(dist.log_prob(theta), theta, create_graph=True)[0]
    assert torch.isfinite(torch.autograd.grad(score, theta)[0])

    # Reference in float64 log space: on the right of the box the CDF difference
    # is Phi(-z_hi) - Phi(-z_lo); the left side follows by symmetry.
    theta64 = torch.tensor(abs(value), dtype=torch.float64, requires_grad=True)
    log_upper_hi = log_ndtr(-(theta64 - high) / noise)
    log_upper_lo = log_ndtr(-(theta64 - low) / noise)
    log_mass = log_upper_hi + torch.log1p(-torch.exp(log_upper_lo - log_upper_hi))
    expected = torch.autograd.grad(log_mass, theta64)[0] * (1 if value > 0 else -1)

    assert torch.isclose(score.detach().double(), expected, rtol=1e-4)


@pytest.mark.parametrize("scale", [0.0, 1e-7])
def test_uniform_normal_convolution_narrow_box_is_gaussian(scale: float):
    """A box much narrower than the noise reduces to a Gaussian at its center."""
    dist = UniformNormalConvolution(-1.0, 1.0, scale, 1.0)
    theta = torch.tensor([0.75, 2.5], requires_grad=True)
    log_prob = dist.log_prob(theta)
    score = torch.autograd.grad(log_prob.sum(), theta)[0]

    expected = Normal(0.0, 1.0).log_prob(theta.detach())
    assert torch.allclose(log_prob.detach(), expected, atol=1e-6)
    assert torch.allclose(score, -theta.detach(), rtol=1e-5)


def test_uniform_normal_convolution_broadcast_batch_shape():
    dist = UniformNormalConvolution(
        low=0.0,
        high=1.0,
        scale=torch.tensor([[0.5], [2.0]]),
        noise=torch.tensor([0.1, 0.2, 0.3]),
    )

    assert dist.batch_shape == (2, 3)
    samples = dist.sample(torch.Size([5]))
    assert samples.shape == (5, 2, 3)
    assert dist.log_prob(samples).shape == samples.shape


# Reference moments from 50-digit quadrature.
@pytest.mark.parametrize(
    "x_t, s, mean, var",
    [
        (2.0, 0.1, 0.990190676604, 9.44537782566e-5),  # issue #2202
        (-1.0, 0.1, 0.00980932339625, 9.44537782566e-5),
        (1.05, 1e-4, 0.999999800002, 3.99990400358e-14),
        (0.2, 2.0, 0.493802499725, 0.0826180845751),
        (0.5, 0.01, 0.5, 1e-4),
    ],
)
def test_uniform_denoise_matches_truncated_normal(x_t, s, mean, var):
    dist = denoise(
        Uniform(torch.tensor(0.0), torch.tensor(1.0)),
        torch.tensor(1.0),
        torch.tensor(s),
        torch.tensor(x_t),
    )

    assert dist.mean.item() == pytest.approx(mean, rel=1e-4, abs=0)
    assert dist.variance.item() == pytest.approx(var, rel=1e-4, abs=0)


@pytest.mark.parametrize("trailing_singleton", [False, True])
def test_denoise_gaussian_broadcast_batched_m_s(trailing_singleton: bool):
    """Batched `m` and `s` broadcast over the parameter axis."""
    prior = Normal(torch.zeros(2), torch.ones(2))
    m = torch.tensor([0.5, 0.8, 0.3])
    s = torch.tensor([0.5, 0.2, 0.7])
    x_t = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    if trailing_singleton:
        m, s = m[:, None], s[:, None]

    denoised = denoise_gaussian(prior, m, s, x_t)

    assert denoised.loc.shape == (3, 2)
    for i in range(3):
        expected = denoise_gaussian(prior, m[i], s[i], x_t[i])
        assert torch.allclose(denoised.loc[i], expected.loc)
        assert torch.allclose(denoised.scale[i], expected.scale)


@pytest.mark.parametrize("trailing_singleton", [False, True])
def test_marginalize_gaussian_broadcast_batched_m_s(trailing_singleton: bool):
    """Batched `m` and `s` broadcast over the parameter axis."""
    prior = Normal(torch.zeros(2), torch.ones(2))
    m = torch.tensor([0.5, 0.8, 0.3])
    s = torch.tensor([0.5, 0.2, 0.7])
    if trailing_singleton:
        m, s = m[:, None], s[:, None]

    marginal = marginalize_gaussian(prior, m, s)

    assert marginal.loc.shape == (3, 2)
    for i in range(3):
        expected = marginalize_gaussian(prior, m[i], s[i])
        assert torch.allclose(marginal.loc[i], expected.loc)
        assert torch.allclose(marginal.scale[i], expected.scale)


def test_gaussian_helpers_keep_singleton_batch_axes():
    """Scales (B, 1, 1) stay aligned with observations (B, N, d)."""
    prior = Normal(torch.zeros(2), torch.ones(2))
    m = torch.tensor([0.2, 0.5, 0.8])[:, None, None]
    s = torch.ones(3, 1, 1)
    x_t = torch.randn(3, 1, 2)

    denoised = denoise_gaussian(prior, m, s, x_t)
    marginal = marginalize_gaussian(prior, m, s)

    assert denoised.loc.shape == (3, 1, 2)
    assert marginal.loc.shape == (3, 1, 2)
    for i in range(3):
        expected = denoise_gaussian(prior, m[i], s[i], x_t[i])
        assert torch.allclose(denoised.loc[i], expected.loc)
        expected_marginal = marginalize_gaussian(prior, m[i], s[i])
        assert torch.allclose(marginal.loc[i], expected_marginal.loc)


def test_gaussian_helpers_preserve_multidimensional_events():
    """Scales broadcast over Independent event dimensions of rank > 1."""
    prior = Independent(Normal(torch.zeros(3, 4), torch.ones(3, 4)), 2)
    m = torch.tensor([0.5, 0.8])[:, None, None]
    s = torch.ones(2, 1, 1)
    x_t = torch.randn(2, 3, 4)

    denoised = denoise(prior, m, s, x_t)
    marginal = marginalize(prior, m, s)

    assert denoised.batch_shape == (2,)
    assert denoised.event_shape == (3, 4)
    assert marginal.batch_shape == (2,)
    assert marginal.event_shape == (3, 4)
    for i in range(2):
        expected = marginalize(prior, m[i], s[i])
        assert torch.allclose(marginal.mean[i], expected.mean)


def test_gaussian_helpers_distinguish_prior_batch_and_event_axes():
    """Row scales broadcast over event axes, not prior batch axes."""
    prior = Independent(Normal(torch.zeros(3, 2), torch.ones(3, 2)), 1)
    m = torch.tensor([[0.5], [0.8], [0.3]])
    s = torch.ones(3, 1)
    x_t = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])

    denoised = denoise(prior, m, s, x_t)
    marginal = marginalize(prior, m, s)

    assert denoised.batch_shape == (3,)
    assert denoised.event_shape == (2,)
    assert denoised.mean.shape == (3, 2)
    assert torch.allclose(denoised.mean, (m / (1 + m**2)) * x_t)
    assert marginal.batch_shape == (3,)
    assert marginal.event_shape == (2,)
    assert marginal.mean.shape == (3, 2)
    assert torch.allclose(marginal.variance, 1 + m**2)


def test_denoise_gaussian_preserves_singleton_batch_axis():
    """Scales (B, 1) preserve the singleton batch axis of observations (B, 1, d)."""
    prior = Normal(torch.zeros(2), torch.ones(2))
    m = torch.tensor([[0.5], [0.8], [0.3]])
    s = torch.ones(3, 1)
    x_t = torch.randn(3, 1, 2)

    denoised = denoise_gaussian(prior, m, s, x_t)

    assert denoised.loc.shape == (3, 1, 2)
    for i in range(3):
        expected = denoise_gaussian(prior, m[i], s[i], x_t[i])
        assert torch.allclose(denoised.loc[i], expected.loc)


def test_nested_independent_matches_flat_independent():
    """Nested Independent wrappers match a flat wrapper with the summed event rank."""
    base = Normal(torch.zeros(3, 4), torch.ones(3, 4))
    nested = Independent(Independent(base, 1), 1)
    flat = Independent(base, 2)
    m = torch.tensor([0.2, 0.5, 0.8])
    s = torch.ones(3)
    x_t = torch.ones(3, 3, 4)

    denoised = denoise(nested, m, s, x_t)
    denoised_flat = denoise(flat, m, s, x_t)
    marginal = marginalize(nested, m, s)
    marginal_flat = marginalize(flat, m, s)

    assert denoised.batch_shape == denoised_flat.batch_shape == (3,)
    assert denoised.event_shape == denoised_flat.event_shape == (3, 4)
    assert torch.allclose(denoised.mean, denoised_flat.mean)
    assert torch.allclose(denoised.variance, denoised_flat.variance)
    assert marginal.batch_shape == marginal_flat.batch_shape == (3,)
    assert marginal.event_shape == marginal_flat.event_shape == (3, 4)
    assert torch.allclose(marginal.mean, marginal_flat.mean)
    assert torch.allclose(marginal.variance, marginal_flat.variance)


def test_scalar_normal_mixture_broadcasts_scales_per_observation():
    """Scalar mixture components keep the component axis when scales are batched."""
    components = Normal(torch.zeros(2, 3), torch.ones(2, 3))
    mixture = MixtureSameFamily(
        Categorical(logits=torch.zeros(2, 3), validate_args=False),
        components,
        validate_args=False,
    )
    m = torch.tensor([0.2, 0.8])
    s = torch.ones(2)
    x_t = torch.ones(2)

    denoised = denoise(mixture, m, s, x_t)
    marginal = marginalize(mixture, m, s)

    assert denoised.batch_shape == (2,)
    assert denoised.component_distribution.batch_shape == (2, 3)
    assert denoised.component_distribution.event_shape == ()
    expected_mean = (m / (1 + m**2))[:, None].expand(2, 3)
    expected_variance = (1 / (1 + m**2))[:, None].expand(2, 3)
    assert torch.allclose(denoised.component_distribution.mean, expected_mean)
    assert torch.allclose(denoised.component_distribution.variance, expected_variance)
    assert denoised.mixture_distribution.logits.shape == (2, 3)
    assert denoised.log_prob(x_t).shape == (2,)
    assert marginal.batch_shape == (2,)
    assert marginal.component_distribution.batch_shape == (2, 3)
    assert marginal.component_distribution.event_shape == ()
    assert marginal.log_prob(x_t).shape == (2,)


def test_scalar_normal_mixture_expands_categorical_batch():
    """Categorical weights expand when batched scales expand scalar components."""
    components = Normal(torch.zeros(3), torch.ones(3))
    mixture = MixtureSameFamily(
        Categorical(logits=torch.zeros(3), validate_args=False),
        components,
        validate_args=False,
    )
    m = torch.tensor([0.2, 0.8])
    s = torch.ones(2)
    x_t = torch.ones(2)

    denoised = denoise(mixture, m, s, x_t)
    marginal = marginalize(mixture, m, s)

    assert denoised.batch_shape == (2,)
    assert denoised.component_distribution.batch_shape == (2, 3)
    assert denoised.mixture_distribution.logits.shape == (2, 3)
    assert denoised.log_prob(x_t).shape == (2,)
    assert marginal.batch_shape == (2,)
    assert marginal.component_distribution.batch_shape == (2, 3)
    assert marginal.mixture_distribution.logits.shape == (2, 3)
    assert marginal.sample().shape == (2,)


def test_scalar_multivariate_mixture_preserves_unbatched_shape():
    """Component-axis insertion keeps scalar batch shape for multivariate mixtures."""
    components = MultivariateNormal(
        torch.zeros(2, 2), covariance_matrix=torch.eye(2).expand(2, 2, 2)
    )
    mixture = MixtureSameFamily(
        Categorical(logits=torch.zeros(2), validate_args=False),
        components,
        validate_args=False,
    )

    denoised = denoise(mixture, torch.tensor(1.0), torch.tensor(1.0), torch.ones(2))
    marginal = marginalize(mixture, torch.tensor(1.0), torch.tensor(1.0))

    assert denoised.batch_shape == ()
    assert denoised.component_distribution.batch_shape == (2,)
    assert marginal.batch_shape == ()
    assert marginal.component_distribution.batch_shape == (2,)


def test_gaussian_helpers_preserve_event_shaped_scales():
    """Scales with existing event dimensions do not get an extra batch axis."""
    prior = Normal(torch.zeros(2), torch.ones(2))
    m = torch.tensor(1.0)
    s = torch.tensor([0.5, 1.0])
    x_t = torch.ones(2)

    denoised = denoise_gaussian(prior, m, s, x_t)
    marginal = marginalize_gaussian(prior, m, s)

    assert denoised.variance.shape == (2,)
    assert torch.allclose(denoised.variance, torch.tensor([0.2, 0.5]))
    assert marginal.variance.shape == (2,)
    assert torch.allclose(marginal.variance, torch.tensor([1.25, 2.0]))


def test_gaussian_helpers_preserve_broadcast_prior_batches():
    """Batched scales that already broadcast with expanded priors stay unchanged."""
    batch, dim = 2, 3
    prior = Normal(torch.zeros(1, 1, dim), torch.ones(1, 1, dim))
    m = torch.ones(batch, 1, 1)
    s = torch.full((batch, 1, 1), 1.1)
    x_t = torch.randn(batch, batch, dim)

    denoised = denoise_gaussian(prior, m, s, x_t)

    assert denoised.mean.shape == (batch, batch, dim)
    assert denoised.variance.shape == (batch, batch, dim)


def test_gaussian_helpers_allow_broadcast_scalar_x_t():
    """Lower-rank observations broadcast with the prior parameters."""
    prior = Normal(torch.zeros(2), torch.ones(2))
    denoised = denoise_gaussian(
        prior, torch.tensor(1.0), torch.tensor(1.0), torch.tensor(0.0)
    )

    assert denoised.loc.shape == (2,)
    assert torch.allclose(denoised.variance, torch.full((2,), 0.5))
