# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import torch

from sbi.simulators.gaussian_mixture import (
    samples_true_posterior_gaussian_mixture_uniform_prior,
)


def test_true_posterior_gaussian_mixture_with_different_locs_factors():
    """Components with different loc factors get weights w / |c|^dim."""
    torch.manual_seed(0)
    # 1-D x_o, as described in the docstring.
    x_o = torch.tensor([3.0, 3.0])
    samples = samples_true_posterior_gaussian_mixture_uniform_prior(
        x_o,
        mixture_locs_factor=[1.0, 3.0],
        mixture_scales=[1.0, 1.0],
        mixture_weights=[0.5, 0.5],
        num_samples=2000,
    )

    # Exact posterior (the prior bound of 10 is far from both components): a mixture
    # of N(3, 1) and N(1, 1/3) with weights proportional to 0.5 / 1^2 and 0.5 / 3^2,
    # i.e. 0.9 and 0.1, so the mean is 0.9 * 3 + 0.1 * 1 = 2.8 in each dimension.
    assert samples.shape == (2000, 2)
    assert torch.allclose(samples.mean(0), torch.full((2,), 2.8), atol=0.1)
