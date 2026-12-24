# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import pytest
import torch
from torch.distributions import MultivariateNormal, Normal, Uniform
from torch.special import log_ndtr

from sbi.utils.vector_field_utils import (
    UniformNormalConvolution,
    denoise,
    marginalize_multivariate_gaussian,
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


@pytest.mark.parametrize("trailing_singleton", [False, True])
def test_marginalize_multivariate_gaussian_broadcast_batched_m_s(
    trailing_singleton: bool,
):
    """Batched `m` and `s` broadcast over the event, matching one call per row."""
    prior = MultivariateNormal(torch.zeros(2), torch.eye(2))
    m = torch.tensor([0.5, 0.8, 0.3])
    s = torch.tensor([0.5, 0.2, 0.7])
    if trailing_singleton:
        m, s = m[:, None], s[:, None]

    marginal = marginalize_multivariate_gaussian(prior, m, s)

    assert marginal.batch_shape == (3,)
    assert marginal.event_shape == (2,)
    for i in range(3):
        expected = marginalize_multivariate_gaussian(prior, m[i], s[i])
        assert torch.allclose(marginal.mean[i], expected.mean)
        assert torch.allclose(marginal.covariance_matrix[i], expected.covariance_matrix)


def test_marginalize_multivariate_gaussian_preserves_singleton_batch():
    """(1,) and (1, 1) scales both keep a batch dimension when B == 1."""
    prior = MultivariateNormal(torch.zeros(2), torch.eye(2))
    m = torch.tensor([0.5])
    s = torch.tensor([0.3])

    marginal = marginalize_multivariate_gaussian(prior, m, s)
    marginal_trailing = marginalize_multivariate_gaussian(prior, m[:, None], s[:, None])

    assert marginal.batch_shape == (1,)
    assert marginal_trailing.batch_shape == (1,)
    assert torch.allclose(marginal.mean, marginal_trailing.mean)
    assert torch.allclose(
        marginal.covariance_matrix, marginal_trailing.covariance_matrix
    )

    scalar = marginalize_multivariate_gaussian(prior, m[0], s[0])
    assert scalar.batch_shape == ()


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
