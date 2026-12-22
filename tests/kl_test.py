# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import math

import pytest
import torch
from torch import eye, ones, zeros
from torch.distributions import MultivariateNormal, Normal, kl_divergence

from sbi.diagnostics import kl_divergence_mc
from sbi.inference import DirectPosterior, VectorFieldPosterior
from sbi.inference.posteriors.mcmc_posterior import MCMCPosterior
from sbi.neural_nets import posterior_flow_nn, posterior_nn
from sbi.utils import BoxUniform

from .test_utils import PosteriorPotential


@pytest.mark.parametrize(
    "p, q",
    (
        (Normal(1.0, 0.5), Normal(0.0, 1.0)),
        (
            MultivariateNormal(ones(2), 0.5 * eye(2)),
            MultivariateNormal(zeros(2), eye(2)),
        ),
        (
            MultivariateNormal(zeros(3), 0.2 * eye(3)),
            MultivariateNormal(zeros(3), eye(3)),
        ),
    ),
)
def test_kl_divergence_mc_matches_analytic(p, q):
    estimate, sem = kl_divergence_mc(p, q, num_samples=20_000)

    assert sem > 0
    assert torch.abs(estimate - kl_divergence(p, q)) < 5 * sem


def test_kl_divergence_mc_is_zero_for_identical_distributions():
    p = MultivariateNormal(zeros(2), eye(2))
    estimate, sem = kl_divergence_mc(p, p, num_samples=1000)

    assert estimate == 0.0
    assert sem == 0.0


@pytest.mark.parametrize("sample_form", ("drawn", "flat", "column"))
def test_kl_divergence_mc_from_scalar_distribution_to_posterior(sample_form):
    prior = Normal(0.0, 1.0)
    theta = torch.linspace(-2.0, 2.0, 32).unsqueeze(-1)
    posterior = DirectPosterior(
        posterior_nn("mdn", num_components=2)(theta, theta), prior
    )
    x = zeros(1)
    with torch.random.fork_rng(devices=[]):
        samples = prior.sample((16,))

    column_samples = samples.unsqueeze(-1)
    log_ratios = prior.log_prob(samples) - posterior.log_prob(column_samples, x=x)
    if sample_form == "drawn":
        estimate, sem = kl_divergence_mc(
            prior, posterior, x=x, num_samples=len(samples)
        )
    else:
        estimate, sem = kl_divergence_mc(
            prior,
            posterior,
            x=x,
            p_samples=samples if sample_form == "flat" else column_samples,
        )

    torch.testing.assert_close(estimate, log_ratios.mean())
    torch.testing.assert_close(sem, log_ratios.std() / math.sqrt(len(samples)))


def test_kl_divergence_mc_raises_outside_support():
    p = MultivariateNormal(zeros(2), eye(2))
    q = BoxUniform(low=-0.01 * ones(2), high=0.01 * ones(2))

    with pytest.raises(ValueError, match="outside the support"):
        kl_divergence_mc(p, q, num_samples=500)


def test_kl_divergence_mc_refuses_batched_distribution():
    p = Normal(ones(2), 0.5 * ones(2))  # batch_shape (2,), not one joint distribution

    with pytest.raises(ValueError, match="Independent"):
        kl_divergence_mc(p, Normal(zeros(2), ones(2)), num_samples=100)


@pytest.mark.parametrize("unnormalized_arg", ("p", "q"))
def test_kl_divergence_mc_refuses_unnormalized_posterior(unnormalized_arg):
    prior = MultivariateNormal(zeros(2), eye(2))
    target = MultivariateNormal(ones(2), 0.5 * eye(2))
    unnormalized = MCMCPosterior(
        potential_fn=PosteriorPotential(target, prior), proposal=prior
    )
    p, q = (unnormalized, prior) if unnormalized_arg == "p" else (prior, unnormalized)

    with pytest.raises(NotImplementedError, match="c2st"):
        kl_divergence_mc(p, q, x=zeros(1, 2), num_samples=10)


def test_kl_divergence_mc_refuses_vector_field_posterior_with_iid_x():
    prior = MultivariateNormal(zeros(2), eye(2))
    theta = prior.sample((50,))
    posterior = VectorFieldPosterior(posterior_flow_nn()(theta, theta), prior)

    with pytest.raises(NotImplementedError, match="iid"):
        kl_divergence_mc(posterior, prior, x=zeros(3, 2), p_samples=theta)


def test_kl_divergence_mc_refuses_vector_field_posterior_sampling_with_sde():
    prior = MultivariateNormal(zeros(2), eye(2))
    theta = prior.sample((50,))
    posterior = VectorFieldPosterior(
        posterior_flow_nn()(theta, theta), prior, sample_with="sde"
    )

    with pytest.raises(ValueError, match="sample_with"):
        kl_divergence_mc(posterior, prior, x=zeros(1, 2), num_samples=10)
