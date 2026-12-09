# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import pytest
import torch

from sbi.simulators.linear_gaussian import (
    diagonal_linear_gaussian,
    linear_gaussian,
    samples_true_posterior_linear_gaussian_mvn_prior_different_dims,
)


@pytest.mark.parametrize("D, N", ((1, 10000), (5, 100000)))
def test_standardlinearGaussian_simulator(D: int, N: int):
    """Test linear Gaussian simulator.

    Args:
        D: parameter dimension
        N: number of samples
    """

    true_parameters = torch.zeros(D)
    num_simulations = N
    parameters = true_parameters.repeat(num_simulations).reshape(-1, D)
    xs = diagonal_linear_gaussian(parameters)

    # Check shapes.
    assert parameters.shape == torch.Size((
        N,
        D,
    )), f"wrong shape of parameters: {parameters.shape} != {torch.Size((N, D))}"
    assert xs.shape == torch.Size([N, D])

    # Check mean and std.
    assert torch.allclose(xs.mean(axis=0), true_parameters, atol=5e-2), (
        f"Expected mean of zero, obtained {xs.mean(axis=0)}"
    )
    assert torch.allclose(xs.std(axis=0), torch.ones(D), atol=5e-2), (
        f"Expected std of one, obtained {xs.std(axis=0)}"
    )


@pytest.mark.parametrize("D, N", ((1, 10000), (5, 100000)))
def test_linearGaussian_simulator(D: int, N: int):
    """Test linear Gaussian simulator.

    Args:
        D: parameter dimension
        N: number of samples
    """

    true_parameters = torch.zeros(D)
    num_simulations = N
    parameters = true_parameters.repeat(num_simulations).reshape(-1, D)
    xs = linear_gaussian(parameters, torch.zeros(D), torch.eye(D))

    # Check shapes.
    assert parameters.shape == torch.Size((
        N,
        D,
    )), f"wrong shape of parameters: {parameters.shape} != {torch.Size((N, D))}"
    assert xs.shape == torch.Size([N, D])

    # Check mean and std.
    assert torch.allclose(xs.mean(axis=0), true_parameters, atol=5e-2), (
        f"Expected mean of zero, obtained {xs.mean(axis=0)}"
    )
    assert torch.allclose(xs.std(axis=0), torch.ones(D), atol=5e-2), (
        f"Expected std of one, obtained {xs.std(axis=0)}"
    )


def test_true_posterior_different_dims_with_correlated_prior():
    """The data inform the discarded dimensions through the prior correlation."""
    torch.manual_seed(0)
    prior_mean = torch.tensor([0.5, -1.0, 2.0])
    prior_cov = torch.tensor([[1.0, 0.3, 0.8], [0.3, 1.0, 0.2], [0.8, 0.2, 1.5]])
    likelihood_shift = torch.tensor([1.0, -0.5])
    likelihood_cov = torch.tensor([[0.2, 0.05], [0.05, 0.3]])
    x_o = torch.tensor([[1.0, 0.0], [2.0, -1.0]])  # two iid trials

    samples = samples_true_posterior_linear_gaussian_mvn_prior_different_dims(
        x_o,
        likelihood_shift,
        likelihood_cov,
        prior_mean,
        prior_cov,
        num_discarded_dims=1,
        num_samples=200_000,
    )

    # Reference: condition the joint Gaussian of theta and the mean of x_o on x_o.
    A = torch.eye(2, 3)
    cov_x = A @ prior_cov @ A.T + likelihood_cov / x_o.shape[0]
    gain = prior_cov @ A.T @ torch.linalg.inv(cov_x)
    residual = x_o.mean(0) - likelihood_shift - A @ prior_mean
    expected_mean = prior_mean + gain @ residual
    expected_cov = prior_cov - gain @ A @ prior_cov

    assert samples.shape == (200_000, 3)
    assert torch.allclose(samples.mean(0), expected_mean, atol=1e-2)
    assert torch.allclose(samples.T.cov(), expected_cov, atol=1e-2)
