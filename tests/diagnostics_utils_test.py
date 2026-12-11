# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import pytest
import torch
from torch.distributions import MultivariateNormal

from sbi.inference import VIPosterior
from sbi.utils.diagnostics_utils import get_posterior_samples_on_batch


class DummyPosterior:
    """Posterior returning zeros that follow the documented shape convention."""

    parameter_dim = 2

    def sample(self, sample_shape, x, show_progress_bars=False):
        return torch.zeros((*sample_shape, self.parameter_dim))

    def sample_batched(self, sample_shape, x, show_progress_bars=False):
        return torch.zeros((*sample_shape, len(x), self.parameter_dim))


@pytest.mark.parametrize("use_batched_sampling", [True, False])
@pytest.mark.parametrize("sample_shape", [(5,), (2, 3)])
def test_get_posterior_samples_preserves_sample_shape(
    use_batched_sampling, sample_shape
):
    """Every sample dimension must come before the observation batch dimension."""
    xs = torch.zeros(4, 1)

    samples = get_posterior_samples_on_batch(
        xs, DummyPosterior(), sample_shape, use_batched_sampling=use_batched_sampling
    )

    assert samples.shape == (*sample_shape, len(xs), DummyPosterior.parameter_dim)


def test_get_posterior_samples_leaves_vi_posterior_unchanged():
    """Fitting q to each x must not change the default x or the fit of the caller."""
    prior = MultivariateNormal(torch.zeros(2), torch.eye(2))

    def potential_fn(theta, x_o):
        likelihood = MultivariateNormal(theta, torch.eye(2))
        return likelihood.log_prob(x_o) + prior.log_prob(theta)

    x_o = torch.ones(1, 2)
    posterior = VIPosterior(potential_fn, prior, q="gaussian_diag")
    posterior.set_default_x(x_o)
    posterior.train(max_num_iters=5, quality_control=False, show_progress_bar=False)
    torch.manual_seed(0)
    samples = posterior.sample((10,))

    get_posterior_samples_on_batch(-x_o, posterior, (2,), use_batched_sampling=False)

    assert torch.equal(posterior.default_x, x_o)
    torch.manual_seed(0)
    assert torch.equal(posterior.sample((10,)), samples)


def test_get_posterior_samples_accepts_default_x_with_grad():
    """A default x that requires grad (not a leaf) must not break the copy."""
    prior = MultivariateNormal(torch.zeros(2), torch.eye(2))

    def potential_fn(theta, x_o):
        likelihood = MultivariateNormal(theta, torch.eye(2))
        return likelihood.log_prob(x_o) + prior.log_prob(theta)

    x_o = 2 * torch.ones(1, 2, requires_grad=True)
    posterior = VIPosterior(potential_fn, prior, q="gaussian_diag")
    posterior.set_default_x(x_o)

    samples = get_posterior_samples_on_batch(
        -torch.ones(1, 2), posterior, (2,), use_batched_sampling=False
    )

    assert samples.shape == (2, 1, 2)
    assert posterior.default_x.requires_grad
