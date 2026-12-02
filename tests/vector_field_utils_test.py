# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import pytest
import torch
from torch.distributions import Normal, Uniform
from torch.special import log_ndtr

from sbi.utils.vector_field_utils import UniformNormalConvolution, denoise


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


@pytest.mark.parametrize("value", [-51.0, -2.3, -2.0, 2.0, 2.3, 51.0])
def test_uniform_normal_convolution_tail_score(value: float):
    """The score must remain finite far into both Gaussian tails."""
    low, high, noise = -1.0, 1.0, 0.1
    dist = UniformNormalConvolution(low, high, 1.0, noise)
    theta = torch.tensor(value, requires_grad=True)
    score = torch.autograd.grad(dist.log_prob(theta), theta)[0]

    # Reference in float64 log space, using symmetry for the left tail.
    theta64 = torch.tensor(abs(value), dtype=torch.float64, requires_grad=True)
    log_upper_hi = log_ndtr(-(theta64 - high) / noise)
    log_upper_lo = log_ndtr(-(theta64 - low) / noise)
    log_mass = log_upper_hi + torch.log1p(-torch.exp(log_upper_lo - log_upper_hi))
    expected = torch.autograd.grad(log_mass, theta64)[0] * (1 if value > 0 else -1)

    assert torch.isfinite(score)
    assert torch.isclose(score.double(), expected, rtol=1e-4)


def test_uniform_normal_convolution_large_value_has_finite_log_prob_and_score():
    """The log probability and score remain finite for extreme finite inputs."""
    dist = UniformNormalConvolution(-1.0, 1.0, 1.0, 0.1)
    theta = torch.tensor(1e30, dtype=torch.float32, requires_grad=True)

    log_prob = dist.log_prob(theta)
    score = torch.autograd.grad(log_prob, theta)[0]

    assert torch.isfinite(log_prob)
    assert torch.isfinite(score)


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


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS is not available",
)
@pytest.mark.parametrize("value", [-2.0, 2.0])
def test_uniform_normal_convolution_mps_tail_score(value: float):
    """The float64 tail calculation preserves gradients on MPS."""
    device = torch.device("mps")
    low, high, noise = -1.0, 1.0, 0.1

    dist = UniformNormalConvolution(
        torch.tensor(low, device=device),
        torch.tensor(high, device=device),
        torch.tensor(1.0, device=device),
        torch.tensor(noise, device=device),
    )
    theta = torch.tensor(value, device=device, requires_grad=True)
    score = torch.autograd.grad(dist.log_prob(theta), theta)[0]

    theta64 = torch.tensor(abs(value), dtype=torch.float64, requires_grad=True)
    log_upper_hi = log_ndtr(-(theta64 - high) / noise)
    log_upper_lo = log_ndtr(-(theta64 - low) / noise)
    log_mass = log_upper_hi + torch.log1p(-torch.exp(log_upper_lo - log_upper_hi))
    expected = torch.autograd.grad(log_mass, theta64)[0] * (1 if value > 0 else -1)

    assert score.device.type == "mps"
    assert torch.isfinite(score)
    assert torch.isclose(score.cpu().double(), expected, rtol=1e-4)
