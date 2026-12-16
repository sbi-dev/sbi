# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import torch

from sbi.simulators.gaussian_mixture import (
    samples_true_posterior_gaussian_mixture_uniform_prior,
)


def test_true_posterior_gaussian_mixture_with_different_locs_factors():
    """Components with different loc factors get scales s / |c| and weights
    w / |c|^dim."""
    torch.manual_seed(0)
    x_o = torch.tensor([3.0, 3.0])
    samples = samples_true_posterior_gaussian_mixture_uniform_prior(
        x_o,
        mixture_locs_factor=[1.0, 3.0],
        mixture_scales=[1.0, 1.0],
        mixture_weights=[0.1, 0.9],
        num_samples=2000,
    )

    # Exact posterior (the prior bound of 10 is far from both components): a mixture
    # of N(3, 1) and N(1, 1/3^2) with weights proportional to 0.1 / 1^2 and 0.9 / 3^2,
    # i.e. 0.5 and 0.5. Mean: 2. Variance: 0.5 * 1 + 0.5 / 9 + 0.25 * 2^2 = 14 / 9.
    # Unscaled component scales would give a variance of 2.
    assert samples.shape == (2000, 2)
    assert torch.allclose(samples.mean(0), torch.full((2,), 2.0), atol=0.1)
    assert torch.allclose(samples.var(0), torch.full((2,), 14 / 9), atol=0.15)
