# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import warnings
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest
import torch
from scipy.stats import gaussian_kde
from torch import eye, ones, zeros
from torch.distributions import MultivariateNormal

from sbi import analysis as analysis
from sbi import utils as utils
from sbi.analysis import ConditionedMDN, conditional_potential
from sbi.inference import (
    NPE_A,
    NPE_B,
    NPE_C,
    NPE_PFN,
    DirectPosterior,
    MCMCPosterior,
    RejectionPosterior,
    posterior_estimator_based_potential,
)
from sbi.inference.posteriors.filtered_direct_posterior import FilteredDirectPosterior
from sbi.inference.posteriors.npe_a_posterior import NPE_A_Posterior
from sbi.inference.posteriors.posterior_parameters import (
    FilteredDirectPosteriorParameters,
    MCMCPosteriorParameters,
)
from sbi.neural_nets import posterior_nn
from sbi.neural_nets.estimators.mixture_density_estimator import (
    MixtureDensityEstimator,
    MultivariateGaussianMDN,
)
from sbi.neural_nets.estimators.mog import MoG
from sbi.neural_nets.net_builders.estimator_configs import MDNConfig
from sbi.simulators.linear_gaussian import (
    linear_gaussian,
    samples_true_posterior_linear_gaussian_mvn_prior_different_dims,
    samples_true_posterior_linear_gaussian_uniform_prior,
    true_posterior_linear_gaussian_mvn_prior,
)
from sbi.utils import RestrictedPrior, get_density_thresholder
from sbi.utils.metrics import check_c2st
from sbi.utils.user_input_checks import process_prior, process_simulator

from .sbiutils_test import conditional_of_mvn
from .test_utils import (
    get_dkl_gaussian_prior,
    get_normalization_uniform_prior,
    get_prob_outside_uniform_prior,
)


@pytest.mark.parametrize(
    "num_dim, prior_str",
    ((2, "gaussian"), (2, "uniform"), (1, "gaussian")),
)
def test_c2st_npe_on_linearGaussian(num_dim: int, prior_str: str):
    """Test whether NPE infers well a simple example with available ground truth."""

    x_o = zeros(1, num_dim)
    num_samples = 1000
    num_simulations = 2500

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)

    if prior_str == "gaussian":
        prior_mean = zeros(num_dim)
        prior_cov = eye(num_dim)
        prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)
        gt_posterior = true_posterior_linear_gaussian_mvn_prior(
            x_o, likelihood_shift, likelihood_cov, prior_mean, prior_cov
        )
        target_samples = gt_posterior.sample((num_samples,))
    else:
        prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))
        target_samples = samples_true_posterior_linear_gaussian_uniform_prior(
            x_o,
            likelihood_shift,
            likelihood_cov,
            prior=prior,
            num_samples=num_samples,
        )

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    inference = NPE_A(prior, show_progress_bars=False)

    theta = prior.sample((num_simulations,))
    x = simulator(theta)

    posterior_estimator = inference.append_simulations(theta, x).train(
        training_batch_size=100
    )
    posterior = DirectPosterior(
        prior=prior, posterior_estimator=posterior_estimator
    ).set_default_x(x_o)
    samples = posterior.sample((num_samples,))

    # Compute the c2st and assert it is near chance level of 0.5.
    check_c2st(samples, target_samples, alg="npe")

    map_ = posterior.map(num_init_samples=1_000, show_progress_bars=False)

    # Checks for log_prob()
    if prior_str == "gaussian":
        # For the Gaussian prior, we compute the KLd between ground truth and posterior.
        dkl = get_dkl_gaussian_prior(
            posterior,
            x_o[0],
            likelihood_shift,
            likelihood_cov,
            prior_mean,
            prior_cov,
        )

        max_dkl = 0.15

        assert dkl < max_dkl, (
            f"D-KL={dkl} is more than 2 stds above the average performance."
        )

        assert ((map_ - gt_posterior.mean) ** 2).sum() < 0.5

    elif prior_str == "uniform":
        # Check whether the returned probability outside of the support is zero.
        posterior_prob = get_prob_outside_uniform_prior(posterior, prior, num_dim)
        assert posterior_prob == 0.0, (
            "The posterior probability outside of the prior support is not zero"
        )

        # Check whether normalization (i.e. scaling up the density due
        # to leakage into regions without prior support) scales up the density by the
        # correct factor.
        (
            posterior_likelihood_unnorm,
            posterior_likelihood_norm,
            acceptance_prob,
        ) = get_normalization_uniform_prior(posterior, prior, x=x_o)
        # The acceptance probability should be *exactly* the ratio of the unnormalized
        # and the normalized likelihood. However, we allow for an error margin of 1%,
        # since the estimation of the acceptance probability is random (based on
        # rejection sampling).
        assert (
            acceptance_prob * 0.99
            < posterior_likelihood_unnorm / posterior_likelihood_norm
            < acceptance_prob * 1.01
        ), "Normalizing the posterior density using the acceptance probability failed."

        assert ((map_ - ones(num_dim)) ** 2).sum() < 0.5


@pytest.mark.slow
@pytest.mark.parametrize("npe_method", [NPE_B, NPE_C])
@pytest.mark.parametrize(
    "density_estimator",
    ["made", "mdn", "maf", "maf_rqs", "nsf", "zuko_maf", "zuko_nsf"],
)
def test_density_estimators_on_linearGaussian(npe_method: type, density_estimator):
    """Test NPE B/C with different density estimators on linear Gaussian example."""

    theta_dim = 4
    x_dim = 4

    x_o = zeros(1, x_dim)
    num_samples = 1000
    num_simulations = 2500

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(x_dim)
    likelihood_cov = 0.3 * eye(x_dim)

    prior_mean = zeros(theta_dim)
    prior_cov = eye(theta_dim)

    prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)
    gt_posterior = true_posterior_linear_gaussian_mvn_prior(
        x_o, likelihood_shift, likelihood_cov, prior_mean, prior_cov
    )
    target_samples = gt_posterior.sample((num_samples,))

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    inference = npe_method(prior, density_estimator=density_estimator)

    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    posterior_estimator = inference.append_simulations(theta, x).train(
        training_batch_size=100
    )
    posterior = DirectPosterior(
        prior=prior, posterior_estimator=posterior_estimator
    ).set_default_x(x_o)
    samples = posterior.sample((num_samples,))

    # Compute the c2st and assert it is near chance level of 0.5.
    check_c2st(samples, target_samples, alg=f"npe_{density_estimator}")


@pytest.mark.slow
@pytest.mark.parametrize(
    "num_dim, prior_str",
    ((2, "gaussian"), (2, "uniform")),
)
def test_c2st_npe_pfn_on_linearGaussian(num_dim: int, prior_str: str):
    """Test whether NPE-PFN infers well a simple example with available ground truth."""

    pytest.importorskip("tabpfn")

    x_o = zeros(1, num_dim)
    num_samples = 256
    num_simulations = 1000

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)

    if prior_str == "gaussian":
        prior_mean = zeros(num_dim)
        prior_cov = eye(num_dim)
        prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)
        gt_posterior = true_posterior_linear_gaussian_mvn_prior(
            x_o, likelihood_shift, likelihood_cov, prior_mean, prior_cov
        )
        target_samples = gt_posterior.sample((num_samples,))
    else:
        prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))
        target_samples = samples_true_posterior_linear_gaussian_uniform_prior(
            x_o,
            likelihood_shift,
            likelihood_cov,
            prior=prior,
            num_samples=num_samples,
        )

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    # Force CPU to avoid MPS fallback issues on macOS.
    density_estimator = posterior_nn(
        model="tabpfn",
        z_score_theta="none",
        z_score_x="none",
        regressor_init_kwargs={"device": "cpu"},
    )
    inference = NPE_PFN(
        prior, density_estimator=density_estimator, show_progress_bars=False
    )

    theta = prior.sample((num_simulations,))
    x = simulator(theta)

    inference.append_simulations(theta, x)
    posterior = inference.build_posterior(
        posterior_parameters=FilteredDirectPosteriorParameters(filter_size=256)
    ).set_default_x(x_o)
    samples = posterior.sample((num_samples,))

    assert isinstance(posterior, FilteredDirectPosterior)

    # Compute the c2st and assert it is near chance level of 0.5.
    check_c2st(samples, target_samples, alg="npe_pfn")

    # Checks for log_prob()
    if prior_str == "gaussian":
        # For the Gaussian prior, we compute the KLd between ground truth and posterior.
        dkl = get_dkl_gaussian_prior(
            posterior,
            x_o[0],
            likelihood_shift,
            likelihood_cov,
            prior_mean,
            prior_cov,
            num_samples=20,
        )

        max_dkl = 0.15

        assert dkl < max_dkl, (
            f"D-KL={dkl} is more than 2 stds above the average performance."
        )

    elif prior_str == "uniform":
        # Check whether the returned probability outside of the support is zero.
        posterior_prob = get_prob_outside_uniform_prior(posterior, prior, num_dim)
        assert posterior_prob == 0.0, (
            "The posterior probability outside of the prior support is not zero"
        )

        # Check whether normalization (i.e. scaling up the density due
        # to leakage into regions without prior support) scales up the density by the
        # correct factor.
        (
            posterior_likelihood_unnorm,
            posterior_likelihood_norm,
            acceptance_prob,
        ) = get_normalization_uniform_prior(posterior, prior, x=x_o)
        # The acceptance probability should be *exactly* the ratio of the unnormalized
        # and the normalized likelihood. However, we allow for an error margin of 1%,
        # since the estimation of the acceptance probability is random (based on
        # rejection sampling).
        assert (
            acceptance_prob * 0.99
            < posterior_likelihood_unnorm / posterior_likelihood_norm
            < acceptance_prob * 1.01
        ), "Normalizing the posterior density using the acceptance probability failed."


def test_c2st_npe_on_linearGaussian_different_dims(density_estimator="maf"):
    """Test NPE B/C on linear Gaussian with different theta and x dimensionality."""

    theta_dim = 3
    x_dim = 2
    discard_dims = theta_dim - x_dim

    x_o = zeros(1, x_dim)
    num_samples = 1000
    num_simulations = 2000

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(x_dim)
    likelihood_cov = 0.3 * eye(x_dim)

    prior_mean = zeros(theta_dim)
    prior_cov = eye(theta_dim)
    prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)
    target_samples = samples_true_posterior_linear_gaussian_mvn_prior_different_dims(
        x_o,
        likelihood_shift,
        likelihood_cov,
        prior_mean,
        prior_cov,
        num_discarded_dims=discard_dims,
        num_samples=num_samples,
    )

    def simulator(theta):
        return linear_gaussian(
            theta,
            likelihood_shift,
            likelihood_cov,
            num_discarded_dims=discard_dims,
        )

    # Test whether prior can be `None`.

    inference = NPE_B(
        prior=None,
        density_estimator=density_estimator,
        show_progress_bars=False,
    )

    theta = prior.sample((num_simulations,))
    x = simulator(theta)

    inference = inference.append_simulations(theta, x)
    posterior_estimator = inference.train(
        max_num_epochs=10
    )  # Test whether we can stop and resume.
    posterior_estimator = inference.train(
        resume_training=True, force_first_round_loss=True
    )
    posterior = DirectPosterior(
        prior=prior, posterior_estimator=posterior_estimator
    ).set_default_x(x_o)
    samples = posterior.sample((num_samples,))

    # Compute the c2st and assert it is near chance level of 0.5.
    check_c2st(samples, target_samples, alg="snpe_different_dims")


# Test multi-round NPE.
@pytest.mark.slow
@pytest.mark.parametrize(
    "method_str",
    (
        "snpe_a",
        "snpe_b",
        "snpe_c",
        "snpe_c_non_atomic",
        "tsnpe_rejection",
        "tsnpe_sir",
    ),
)
def test_c2st_multi_round_snpe_on_linearGaussian(method_str: str):
    """Test whether NPE B/C infer well a simple example with available ground truth."""

    num_dim = 2
    x_o = zeros((1, num_dim))
    num_samples = 1000

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)

    prior_mean = zeros(num_dim)
    prior_cov = eye(num_dim)
    prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)

    gt_posterior = true_posterior_linear_gaussian_mvn_prior(
        x_o, likelihood_shift, likelihood_cov, prior_mean, prior_cov
    )
    target_samples = gt_posterior.sample((num_samples,))

    if method_str == "snpe_c_non_atomic":
        # Test whether NPE works properly with structured z-scoring.
        density_estimator = posterior_nn(
            "mdn", z_score_x="structured", num_components=5
        )
        method_str = "snpe_c"
    elif method_str == "snpe_a":
        density_estimator = "mdn_snpe_a"
    else:
        density_estimator = "maf"

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    creation_args = dict(
        prior=prior,
        density_estimator=density_estimator,
        show_progress_bars=False,
    )

    if method_str == "snpe_b":
        inference = NPE_B(**creation_args)
        theta = prior.sample((500,))
        x = simulator(theta)

        posterior_estimator = inference.append_simulations(
            theta, x, proposal=prior
        ).train()
        posterior1 = DirectPosterior(
            prior=prior, posterior_estimator=deepcopy(posterior_estimator)
        ).set_default_x(x_o)
        theta = posterior1.sample((1000,))
        x = simulator(theta)
        posterior_estimator = inference.append_simulations(
            theta, x, proposal=posterior1
        ).train()
        posterior = DirectPosterior(
            prior=prior, posterior_estimator=posterior_estimator
        ).set_default_x(x_o)
    elif method_str == "snpe_c":
        inference = NPE_C(**creation_args)
        theta = prior.sample((900,))
        x = simulator(theta)
        posterior_estimator = inference.append_simulations(theta, x).train()
        posterior1 = DirectPosterior(
            prior=prior, posterior_estimator=deepcopy(posterior_estimator)
        ).set_default_x(x_o)
        theta = posterior1.sample((1000,))
        x = simulator(theta)
        _ = inference.append_simulations(theta, x, proposal=posterior1).train()
        posterior = inference.build_posterior().set_default_x(x_o)
    elif method_str == "snpe_a":
        snpe_a_args = {**creation_args, "num_components": 3}
        inference = NPE_A(**snpe_a_args)
        proposal = prior
        num_rounds = 2
        for r in range(num_rounds):
            theta = proposal.sample((1000,))
            x = simulator(theta)
            inference = inference.append_simulations(theta, x, proposal=proposal)
            _ = inference.train(final_round=(r == num_rounds - 1))
            posterior = inference.build_posterior().set_default_x(x_o)
            proposal = posterior
    elif method_str.startswith("tsnpe"):
        sample_method = "rejection" if method_str == "tsnpe_rejection" else "sir"
        inference = NPE_C(**creation_args)
        theta = prior.sample((1000,))
        x = simulator(theta)
        posterior_estimator = inference.append_simulations(theta, x).train()
        posterior1 = DirectPosterior(
            prior=prior, posterior_estimator=posterior_estimator
        ).set_default_x(x_o)
        accept_reject_fn = get_density_thresholder(posterior1, quantile=1e-4)
        proposal = RestrictedPrior(
            prior,
            accept_reject_fn,
            posterior=posterior1,
            sample_with=sample_method,
        )
        theta = proposal.sample((1000,))
        x = simulator(theta)
        _ = inference.append_simulations(theta, x).train(force_first_round_loss=True)
        posterior = inference.build_posterior().set_default_x(x_o)

    samples = posterior.sample((num_samples,))

    # Compute the c2st and assert it is near chance level of 0.5.
    check_c2st(samples, target_samples, alg=method_str)


@pytest.mark.slow
@pytest.mark.parametrize("widen", [False, True], ids=["posterior", "widened"])
def test_multi_round_npe_a_matches_true_posterior_moments(widen):
    """Two NPE-A rounds with a final round recover the true mean and std, with the
    posterior or a widened Gaussian fitted to it as the second proposal.

    c2st misses moment errors of this size, so the moments are checked directly.
    The bounds are about twice the spread over seeds 0 to 5.
    """
    prior = MultivariateNormal(zeros(2), eye(2))
    likelihood_shift, likelihood_cov = -1.0 * ones(2), 0.3 * eye(2)
    x_o = zeros(1, 2)
    true_posterior = true_posterior_linear_gaussian_mvn_prior(
        x_o[0], likelihood_shift, likelihood_cov, zeros(2), eye(2)
    )
    true_std = true_posterior.covariance_matrix.diagonal().sqrt()

    inference = NPE_A(prior, num_components=5, show_progress_bars=False)
    proposal = prior
    for r in range(2):
        theta = proposal.sample((3000,))
        x = linear_gaussian(theta, likelihood_shift, likelihood_cov)
        inference.append_simulations(theta, x, proposal=proposal).train(
            final_round=(r == 1)
        )
        posterior = inference.build_posterior().set_default_x(x_o)
        if r == 0:
            if widen:
                samples = posterior.sample((10_000,))
                proposal = MultivariateNormal(samples.mean(0), 2 * torch.cov(samples.T))
            else:
                proposal = posterior

    samples = posterior.sample((10_000,))
    mean_error = (samples.mean(0) - true_posterior.mean) / true_std
    std_ratio = samples.std(0) / true_std
    assert mean_error.abs().max() < 0.3, f"mean error {mean_error} posterior stds"
    assert ((std_ratio > 0.8) & (std_ratio < 1.25)).all(), f"std ratio {std_ratio}"


# Testing rejection and mcmc sampling methods.
@pytest.mark.slow
@pytest.mark.parametrize(
    "sample_with, mcmc_method, prior_str",
    (
        pytest.param("mcmc", "slice_np", "gaussian", marks=pytest.mark.mcmc),
        pytest.param("mcmc", "slice_np_vectorized", "gaussian", marks=pytest.mark.mcmc),
        ("rejection", "rejection", "uniform"),
    ),
)
def test_api_snpe_c_posterior_correction(
    sample_with, mcmc_method, prior_str, mcmc_params_fast: MCMCPosteriorParameters
):
    """Test that leakage correction applied to sampling works, with both MCMC and
    rejection.

    """

    num_dim = 2
    x_o = zeros(1, num_dim)

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)

    if prior_str == "gaussian":
        prior_mean = zeros(num_dim)
        prior_cov = eye(num_dim)
        prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)
    else:
        prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    inference = NPE_C(prior, show_progress_bars=False)

    theta = prior.sample((1000,))
    x = simulator(theta)
    posterior_estimator = inference.append_simulations(theta, x).train()
    potential_fn, theta_transform = posterior_estimator_based_potential(
        posterior_estimator, prior
    )
    if sample_with == "mcmc":
        mcmc_params_fast = mcmc_params_fast.with_param(method=mcmc_method)
        posterior = MCMCPosterior(
            potential_fn=potential_fn,
            theta_transform=theta_transform,
            proposal=prior,
            **asdict(mcmc_params_fast),
        ).set_default_x(x_o)
    elif sample_with == "rejection":
        posterior = RejectionPosterior(
            potential_fn=potential_fn,
            proposal=prior,
            theta_transform=theta_transform,
        ).set_default_x(x_o)

    # Posterior should be corrected for leakage even if num_rounds just 1.
    samples = posterior.sample((10,))

    # Evaluate the samples to check correction factor.
    _ = posterior.log_prob(samples)


# Testing rejection and mcmc sampling methods.
@pytest.mark.parametrize("npe_method", [NPE_B, NPE_C])
@pytest.mark.parametrize(
    "force_first_round_loss, pass_proposal_to_append",
    (
        (True, True),
        (True, False),
        (False, True),
        pytest.param(False, False, marks=pytest.mark.xfail),
    ),
)
def test_api_force_first_round_loss(
    npe_method: type, force_first_round_loss: bool, pass_proposal_to_append: bool
):
    """NPE with multiple rounds : at each round, sample from the proposal
    but train with/without the first round loss."""

    num_dim = 2
    x_o = zeros(1, num_dim)
    num_simulations = 1000

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)
    prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    inference = npe_method(prior, show_progress_bars=False)
    prior, _, prior_returns_numpy = process_prior(prior)
    simulator = process_simulator(simulator, prior, prior_returns_numpy)

    proposal = prior
    for _ in range(2):
        train_proposal = proposal if pass_proposal_to_append else None
        theta = proposal.sample((num_simulations,))
        x = simulator(theta)
        _ = inference.append_simulations(theta, x, proposal=train_proposal).train(
            force_first_round_loss=force_first_round_loss, max_num_epochs=2
        )
        posterior = inference.build_posterior().set_default_x(x_o)
        proposal = posterior


@pytest.mark.slow
@pytest.mark.mcmc
def test_sample_conditional(mcmc_params_accurate: MCMCPosteriorParameters):
    """
    Test whether sampling from the conditional gives the same results as
    evaluating.

    This compares samples that get smoothed with a Gaussian kde to evaluating
    the conditional log-probability with `eval_conditional_density`.

    `eval_conditional_density` is itself tested in `sbiutils_test.py`. Here, we
    use a bimodal posterior to test the conditional.

    NOTE: The comparison between conditional log_probs obtained from the MCMC
    posterior and from analysis.eval_conditional_density can be gamed by
    underfitting the posterior estimator, i.e., by using a small number of
    simulations.
    """

    num_dim = 3
    dim_to_sample_1 = 0
    dim_to_sample_2 = 2
    num_simulations = 5500
    num_conditional_samples = 1000
    num_conditions = 50

    x_o = zeros(1, num_dim)

    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.05 * eye(num_dim)

    prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))

    # TODO: janfb does not see how this setup results in a bi-model posterior.
    def simulator(theta):
        batch_size, _ = theta.shape
        # create -1 1 mask for bimodality
        mask = torch.ones(batch_size, 1)
        # set mask to -1 randomly across the batch
        mask = mask * 2 * (torch.rand(batch_size, 1) > 0.5) - 1

        # Sample bi-modally by applying a 1-(-1) mask to the likelihood shift.
        return linear_gaussian(theta, mask * likelihood_shift, likelihood_cov)

    # Test whether NPE works properly with structured z-scoring.
    net = posterior_nn("maf", z_score_x="structured", hidden_features=20)

    inference = NPE_C(prior, density_estimator=net, show_progress_bars=True)

    # We need a pretty big dataset to properly model the bimodality.
    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    posterior_estimator = inference.append_simulations(theta, x).train(
        training_batch_size=1000, max_num_epochs=60
    )

    # generate conditions
    posterior = DirectPosterior(
        prior=prior, posterior_estimator=posterior_estimator
    ).set_default_x(x_o)
    samples = posterior.sample((num_conditions,))

    # Evaluate the conditional density be drawing samples and smoothing with a Gaussian
    # kde.
    potential_fn, theta_transform = posterior_estimator_based_potential(
        posterior_estimator, prior=prior
    )
    (
        conditioned_potential_fn,
        restricted_tf,
        restricted_prior,
    ) = conditional_potential(
        potential_fn=potential_fn,
        theta_transform=theta_transform,
        prior=prior,
        condition=samples[0],
        dims_to_sample=[dim_to_sample_1, dim_to_sample_2],
    )
    conditioned_potential_fn = conditioned_potential_fn.bind(x_o, x_is_iid=False)
    mcmc_posterior = MCMCPosterior(
        potential_fn=conditioned_potential_fn,
        theta_transform=restricted_tf,
        proposal=restricted_prior,
        **asdict(mcmc_params_accurate),
    )
    cond_samples = mcmc_posterior.sample((num_conditional_samples,), x=x_o)

    limits = [[-2, 2], [-2, 2], [-2, 2]]

    # Fit a Gaussian KDE to the conditional samples and get log-probs.
    density = gaussian_kde(cond_samples.numpy().T, bw_method="scott")

    X, Y = np.meshgrid(
        np.linspace(limits[0][0], limits[0][1], 50),
        np.linspace(limits[1][0], limits[1][1], 50),
    )
    positions = np.vstack([X.ravel(), Y.ravel()])
    sample_kde_grid = np.reshape(density(positions).T, X.shape)

    # Get conditional log probs eval_conditional_density.
    eval_grid = analysis.eval_conditional_density(
        posterior,
        condition=samples[0],
        dim1=dim_to_sample_1,
        dim2=dim_to_sample_2,
        limits=torch.tensor([[-2, 2], [-2, 2], [-2, 2]]),
    )

    # Compare the two densities.
    sample_kde_grid = sample_kde_grid / np.sum(sample_kde_grid)
    eval_grid = eval_grid / torch.sum(eval_grid)

    error = np.abs(sample_kde_grid - eval_grid.numpy())

    max_err = np.max(error)
    assert max_err < 0.0027
    print(f"Max error: {max_err}")


def test_mdn_conditional_density(num_dim: int = 3, cond_dim: int = 1):
    """Test whether the conditional density inferred from MDN parameters of a
    `DirectPosterior` matches analytical results for MVN. This uses a n-D joint and
    conditions on the last m values to generate a conditional.

    Gaussian prior used for easier ground truthing of conditional posterior.

    Args:
        num_dim: Dimensionality of the MVM.
        cond_dim: Dimensionality of the condition.
    """

    assert num_dim > cond_dim, (
        "The number of dimensions needs to be greater than that of the condition!"
    )

    x_o = zeros(1, num_dim)
    num_samples = 1000
    num_simulations = 2700
    condition = 0.1 * ones(1, num_dim)

    dims = list(range(num_dim))
    dims2condition = dims[:-cond_dim]

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)

    prior_mean = zeros(num_dim)
    prior_cov = eye(num_dim)
    prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)

    joint_posterior = true_posterior_linear_gaussian_mvn_prior(
        x_o[0], likelihood_shift, likelihood_cov, prior_mean, prior_cov
    )
    joint_cov = joint_posterior.covariance_matrix
    joint_mean = joint_posterior.loc

    conditional_mean, conditional_cov = conditional_of_mvn(
        joint_mean, joint_cov, condition[0, dims2condition]
    )
    conditional_dist_gt = MultivariateNormal(conditional_mean, conditional_cov)

    conditional_samples_gt = conditional_dist_gt.sample((num_samples,))

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    inference = NPE_C(density_estimator="mdn", show_progress_bars=False)

    theta = prior.sample((num_simulations,))
    x = simulator(theta)

    posterior_mdn = inference.append_simulations(theta, x).train(
        training_batch_size=100
    )
    conditioned_mdn = ConditionedMDN(
        posterior_mdn, x_o, condition=condition, dims_to_sample=[0]
    )
    conditional_samples_sbi = conditioned_mdn.sample((num_samples,))
    check_c2st(
        conditional_samples_sbi,
        conditional_samples_gt,
        alg="analytic_mdn_conditioning_of_direct_posterior",
    )


@pytest.mark.parametrize("npe_method", [NPE_A, NPE_B, NPE_C])
def test_example_posterior(npe_method: type):
    """Return an inferred `NeuralPosterior` for interactive examination."""
    num_dim = 2
    x_o = zeros(1, num_dim)
    num_simulations = 100

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)

    prior_mean = zeros(num_dim)
    prior_cov = eye(num_dim)
    prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    inference = npe_method(prior, show_progress_bars=False)
    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    _ = inference.append_simulations(theta, x).train(max_num_epochs=2)
    posterior = inference.build_posterior().set_default_x(x_o)
    assert posterior is not None


@pytest.mark.slow
def test_multiround_mog_training():
    "Test whether multi-round training with MDNs is stable. See #669."

    def simulator(theta):
        return theta + torch.randn(theta.shape)

    dim = 15
    x_o = torch.zeros((1, dim))

    prior = utils.BoxUniform(-3 * torch.ones(dim), 3 * torch.ones(dim))

    proposal = prior
    inference = NPE_C(prior, density_estimator="mdn")

    for _ in range(3):
        theta = proposal.sample((200,))
        x = simulator(theta)
        _ = inference.append_simulations(theta, x, proposal=proposal).train()
        posterior = inference.build_posterior().set_default_x(x_o)
        proposal = posterior


def _npe_c_with_mog_loss_state(prior, num_components=3, transform_input=None):
    """Return NPE-C with an MDN, ready to evaluate the closed-form MoG loss."""
    estimator = MixtureDensityEstimator(
        MultivariateGaussianMDN(
            features=2,
            context_features=2,
            hidden_features=10,
            num_components=num_components,
        ),
        input_shape=torch.Size([2]),
        condition_shape=torch.Size([2]),
        transform_input=transform_input,
    )
    inference = NPE_C(prior, density_estimator=lambda theta, x: estimator)
    theta = prior.sample((100,))
    inference.append_simulations(theta, theta + torch.randn_like(theta))
    inference.train(max_num_epochs=1)
    inference._set_prior_state()
    return inference, estimator


@pytest.mark.parametrize("wrap_prior", (False, True))
def test_npe_c_prior_as_proposal_gives_density_estimator(wrap_prior: bool):
    """With the prior as proposal, the proposal posterior is the density estimator.

    pp(theta|x) is proportional to q(theta|x) * proposal(theta) / prior(theta), so it
    equals q when the proposal is the prior. Uses a correlated prior and a z-score
    that differs from the prior's moments.
    """
    prior_mean = torch.tensor([1.0, -1.0])
    prior_cov = torch.tensor([[4.0, 3.6], [3.6, 4.0]])
    prior = MultivariateNormal(prior_mean, prior_cov)
    if wrap_prior:
        prior = MultivariateNormal(prior_mean.double(), prior_cov.double())
        prior = process_prior(prior)[0]
    shift = torch.tensor([0.5, -1.5])
    scale = torch.tensor([1.5, 2.5])
    inference, estimator = _npe_c_with_mog_loss_state(
        prior, transform_input=torch.stack([shift, scale])
    )

    prior_mean_z = (prior_mean - shift) / scale
    prior_prec_z = torch.inverse(prior_cov / torch.outer(scale, scale))
    mog_d = estimator.get_uncorrected_mog(torch.zeros(1, 2))
    logits_pp, means_pp, precs_pp, _ = inference._automatic_posterior_transformation(
        torch.zeros(1, 1),
        prior_mean_z.reshape(1, 1, 2),
        prior_prec_z.reshape(1, 1, 2, 2),
        mog_d.log_weights,
        mog_d.means,
        mog_d.precisions,
    )

    assert torch.allclose(precs_pp, mog_d.precisions, atol=1e-4)
    assert torch.allclose(means_pp, mog_d.means, atol=1e-4)
    assert torch.allclose(logits_pp.log_softmax(-1), mog_d.log_weights, atol=1e-4)


def test_npe_c_drops_non_normalizable_component_pairs():
    """A component pair wider than the prior gets zero weight in the MoG loss.

    With prior precision I and proposal precision 0.5 I, an estimator component with
    precision diag(0.2, 4) gives the indefinite pair precision diag(-0.3, 3.5).
    """
    inference, _ = _npe_c_with_mog_loss_state(
        MultivariateNormal(torch.zeros(2), torch.eye(2)), num_components=2
    )
    proposal = (torch.zeros(1, 1), torch.zeros(1, 1, 2), 0.5 * torch.eye(2)[None, None])
    narrow = (torch.ones(1, 1, 2), 4.0 * torch.eye(2)[None, None])
    wide = (-torch.ones(1, 1, 2), torch.diag(torch.tensor([0.2, 4.0]))[None, None])
    both = (
        torch.log(torch.tensor([[0.7, 0.3]])),
        torch.cat([narrow[0], wide[0]], dim=1),
        torch.cat([narrow[1], wide[1]], dim=1),
    )

    logits_pp, means_pp, precs_pp, _ = inference._automatic_posterior_transformation(
        *proposal, *both
    )
    _, means_narrow, precs_narrow, _ = inference._automatic_posterior_transformation(
        *proposal, torch.zeros(1, 1), *narrow
    )

    assert torch.allclose(logits_pp.softmax(-1), torch.tensor([[1.0, 0.0]]))
    assert torch.allclose(means_pp[:, :1], means_narrow)
    assert torch.allclose(precs_pp[:, :1], precs_narrow)
    # The MoG loss factorizes every returned precision.
    assert torch.linalg.cholesky_ex(precs_pp).info.eq(0).all()
    with pytest.raises(ValueError, match="normalizable"):
        inference._automatic_posterior_transformation(
            *proposal, torch.zeros(1, 1), *wide
        )


@pytest.mark.parametrize("prior_var, warns", ((1e-4, True), (1e4, False)))
def test_npe_c_warns_if_trained_estimator_has_non_normalizable_pairs(
    prior_var: float, warns: bool
):
    """Pairs that are left out of the MoG loss after training raise a warning.

    A prior much narrower than the untrained estimator makes every pair wider than
    the prior; a much wider prior makes every pair normalizable.
    """
    prior = MultivariateNormal(torch.zeros(2), prior_var * torch.eye(2))
    inference, estimator = _npe_c_with_mog_loss_state(prior)
    proposal = DirectPosterior(estimator, prior).set_default_x(torch.zeros(1, 2))
    inference._proposal_mog = inference._proposal_mog_in_z_space(proposal)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        inference._warn_if_pairs_not_normalizable(batch_size=50)

    assert any("infinite mass" in str(w.message) for w in caught) == warns


def test_npe_c_mog_loss_names_non_finite_mixtures():
    """A non-finite MoG in the closed-form loss raises the error that names it."""
    prior = MultivariateNormal(torch.zeros(2), torch.eye(2))
    inference, estimator = _npe_c_with_mog_loss_state(prior)
    proposal = DirectPosterior(estimator, prior).set_default_x(torch.zeros(1, 2))
    inference._proposal_mog = inference._proposal_mog_in_z_space(proposal)

    with pytest.raises(ValueError, match="float32 round-off"):
        inference._log_prob_proposal_posterior_mog(
            torch.zeros(3, 2), torch.full((3, 2), float("nan"))
        )


@pytest.mark.parametrize("force_first_round_loss", (False, True))
def test_npe_c_checks_pairs_after_a_round_with_the_mog_loss(
    force_first_round_loss: bool, monkeypatch
):
    """NPE-C checks the trained estimator only if the round used the MoG loss."""
    calls = []
    monkeypatch.setattr(
        NPE_C, "_warn_if_pairs_not_normalizable", lambda *args: calls.append(args)
    )
    prior = MultivariateNormal(torch.zeros(2), 4 * torch.eye(2))
    inference, _ = _npe_c_with_mog_loss_state(prior)
    proposal = inference.build_posterior().set_default_x(torch.zeros(1, 2))
    theta = proposal.sample((100,), show_progress_bars=False)
    inference.append_simulations(
        theta, theta + torch.randn_like(theta), proposal=proposal
    )
    inference.train(max_num_epochs=1, force_first_round_loss=force_first_round_loss)

    assert len(calls) == int(not force_first_round_loss)


def test_npe_c_uses_atomic_loss_for_corrected_npe_a_proposal():
    """From round 2 on, an NPE-A proposal needs the atomic loss, because the MoG loss
    would read the uncorrected density of its wrapped estimator."""
    prior = MultivariateNormal(torch.zeros(2), torch.eye(2))
    inference, estimator = _npe_c_with_mog_loss_state(prior)
    round_1 = NPE_A_Posterior(estimator, prior)
    round_2 = NPE_A_Posterior(
        estimator, prior, proposal_mog=MoG.from_gaussian(ones(2), 2 * eye(2))
    )

    assert inference._multiround_loss_is_per_row(round_1)
    assert not inference._multiround_loss_is_per_row(round_2)


@pytest.mark.slow
def test_npe_c_mog_loss_with_retrain_from_scratch():
    """With `retrain_from_scratch=True`, the round-2 posterior has the true moments.

    The retrained network has its own z-score, so the MoG loss must map the proposal
    and the prior into it.
    """
    prior_cov = torch.tensor([[4.0, 3.6], [3.6, 4.0]])
    prior = MultivariateNormal(torch.tensor([1.0, -1.0]), prior_cov)
    x_o = zeros(1, 2)
    # x = theta + N(0, I), so the posterior precision is the prior precision + I.
    post_cov = torch.inverse(torch.inverse(prior_cov) + eye(2))
    post_mean = post_cov @ torch.linalg.solve(prior_cov, prior.mean)
    post_std = post_cov.diag().sqrt()

    inference = NPE_C(prior, density_estimator=MDNConfig(), show_progress_bars=False)
    proposal = prior
    for round_ in range(2):
        theta = proposal.sample((1000,))
        inference.append_simulations(
            theta, theta + torch.randn_like(theta), proposal=proposal
        )
        inference.train(retrain_from_scratch=round_ > 0)
        proposal = inference.build_posterior().set_default_x(x_o)
    samples = proposal.sample((5000,), show_progress_bars=False)

    # Loose bounds: the spread of the retrained posterior varies between seeds.
    assert ((samples.mean(0) - post_mean).abs() / post_std).max() < 0.5
    std_ratio = samples.std(0) / post_std
    assert std_ratio.min() > 0.7 and std_ratio.max() < 1.75
    assert (torch.cov(samples.T)[0, 1] - post_cov[0, 1]).abs() < 0.6


@pytest.mark.slow
@pytest.mark.parametrize(
    "num_dim",
    ((2), (1)),
)
@pytest.mark.parametrize("npe_method", [NPE_B, NPE_C])
@pytest.mark.parametrize(
    "density_estimator",
    ["zuko_maf", "zuko_nsf", "nsf"],
)
def test_density_estimators_unconstrained_space(
    num_dim, npe_method: type, density_estimator
):
    """Test NPE B/C in inconstrained space."""

    x_o = zeros(1, num_dim)
    num_samples = 1000
    num_simulations = 2500

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)

    prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))

    target_samples = samples_true_posterior_linear_gaussian_uniform_prior(
        x_o, likelihood_shift, likelihood_cov, prior, num_samples
    )

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    # Train in unconstrained space

    density_estimator_build_fun = posterior_nn(
        model=density_estimator,
        hidden_features=60,
        num_transforms=3,
        z_score_theta="transform_to_unconstrained",
        x_dist=prior,
    )

    inference = npe_method(prior, density_estimator=density_estimator_build_fun)

    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    posterior_estimator = inference.append_simulations(theta, x).train(
        training_batch_size=100
    )
    posterior = DirectPosterior(
        prior=prior, posterior_estimator=posterior_estimator
    ).set_default_x(x_o)
    samples = posterior.sample((num_samples,))

    # Compute the c2st and assert it is near chance level of 0.5.
    check_c2st(samples, target_samples, alg=f"npe_{density_estimator}")


@pytest.mark.slow
@pytest.mark.parametrize("model", ["maf", "nsf"])
def test_npe_c_atomic_unconstrained_nflows_has_no_leakage(model):
    """Two rounds of NPE-C with the atomic loss and an nflows flow trained in
    unconstrained space: every posterior draw lies inside the box prior, so
    rejection sampling accepts all of them."""
    num_dim = 2
    prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))
    x_o = 1.8 * ones(1, num_dim)  # Mass near the boundary tempts leakage.

    def simulator(theta):
        return theta + 0.3 * torch.randn_like(theta)

    inference = NPE_C(
        prior,
        density_estimator=posterior_nn(
            model,
            hidden_features=20,
            num_transforms=2,
            z_score_theta="transform_to_unconstrained",
            x_dist=prior,
        ),
        show_progress_bars=False,
    )
    proposal = prior
    for _ in range(2):
        theta = proposal.sample((300,))
        inference.append_simulations(theta, simulator(theta), proposal=proposal).train(
            max_num_epochs=5
        )
        proposal = inference.build_posterior().set_default_x(x_o)

    assert not inference.use_non_atomic_loss
    assert proposal.leakage_correction(x_o, num_rejection_samples=5000) == 1.0


@pytest.mark.parametrize(
    "prior",
    [
        MultivariateNormal(zeros(2), eye(2)),
        utils.BoxUniform(-3 * ones(2), 3 * ones(2)),
    ],
    ids=["gaussian", "uniform"],
)
def test_npe_a_rejects_unconstrained_transform_after_first_round(prior):
    """The analytic correction assumes an affine z-score, for every prior."""
    inference = NPE_A(
        prior,
        density_estimator=MDNConfig(
            z_score_input="transform_to_unconstrained", x_dist=prior
        ),
        num_components=1,
        show_progress_bars=False,
    )
    theta = prior.sample((100,))
    inference.append_simulations(theta, theta).train(max_num_epochs=1)
    proposal = inference.build_posterior().set_default_x(zeros(1, 2))

    theta = proposal.sample((100,), show_progress_bars=False)
    inference.append_simulations(theta, theta, proposal=proposal).train(
        max_num_epochs=1
    )
    with pytest.raises(NotImplementedError, match="affine z-score"):
        inference.build_posterior()


def test_npe_a_gaussian_proposal_equal_to_prior_keeps_the_density():
    """The correction maps a Gaussian proposal into the z-scored space. With the
    proposal equal to the prior, it leaves the network's density unchanged."""
    prior = MultivariateNormal(torch.tensor([1.0, -1.0]), 4 * eye(2))
    inference = NPE_A(prior, num_components=1, show_progress_bars=False)
    theta = prior.sample((100,))
    inference.append_simulations(theta, theta).train(max_num_epochs=1)

    proposal = MultivariateNormal(torch.tensor([1.0, -1.0]), 4 * eye(2))
    theta = proposal.sample((100,))
    inference.append_simulations(theta, theta, proposal=proposal).train(
        max_num_epochs=1
    )
    estimator = inference.build_posterior().posterior_estimator
    theta, x = prior.sample((5,)), zeros(5, 2)
    with torch.no_grad():
        assert torch.allclose(
            estimator.log_prob(theta, x), estimator.net.log_prob(theta, x), atol=1e-3
        )


@pytest.mark.parametrize(
    "inference_cls, init_kwargs",
    [
        pytest.param(NPE_A, {"num_components": 1}, id="NPE_A"),
        pytest.param(NPE_C, {"density_estimator": MDNConfig()}, id="NPE_C_MDN"),
    ],
)
def test_chunked_append_same_proposal_keeps_round_index(inference_cls, init_kwargs):
    """Consecutive append_simulations calls with the same proposal keep one round."""
    prior = MultivariateNormal(zeros(2), eye(2))
    inference = inference_cls(prior, show_progress_bars=False, **init_kwargs)

    theta0 = prior.sample((100,))
    inference.append_simulations(theta0, theta0).train(max_num_epochs=1)
    proposal = inference.build_posterior().set_default_x(zeros(1, 2))

    chunk_a = proposal.sample((40,), show_progress_bars=False)
    chunk_b = proposal.sample((60,), show_progress_bars=False)
    inference.append_simulations(chunk_a, chunk_a, proposal=proposal)
    inference.append_simulations(chunk_b, chunk_b, proposal=proposal)
    assert inference._data_round_index == [0, 1, 1]

    inference.train(max_num_epochs=1)
    assert len(inference.train_indices) + len(inference.val_indices) == 100

    # A new proposal starts the next round, even if an earlier proposal is reused later.
    proposal2 = inference.build_posterior().set_default_x(zeros(1, 2))
    theta2 = proposal2.sample((50,), show_progress_bars=False)
    theta3 = proposal.sample((30,), show_progress_bars=False)
    inference.append_simulations(theta2, theta2, proposal=proposal2)
    inference.append_simulations(theta3, theta3, proposal=proposal)
    assert inference._data_round_index == [0, 1, 1, 2, 3]


def test_chunked_non_prior_first_round_keeps_round_index():
    """Chunked appends with a non-prior proposal in the first round both get round 1."""
    prior = MultivariateNormal(zeros(2), eye(2))
    proposal = MultivariateNormal(ones(2), eye(2))
    inference = NPE_C(prior, density_estimator=MDNConfig(), show_progress_bars=False)

    chunk_a = proposal.sample((40,))
    chunk_b = proposal.sample((60,))
    inference.append_simulations(chunk_a, chunk_a, proposal=proposal)
    inference.append_simulations(chunk_b, chunk_b, proposal=proposal)
    assert inference._data_round_index == [1, 1]

    inference.train(max_num_epochs=1)
    assert len(inference.train_indices) + len(inference.val_indices) == 100


def test_chunked_append_mutated_default_x_starts_new_round():
    """Mutating proposal default_x between appends starts a new proposal round."""
    prior = MultivariateNormal(zeros(2), eye(2))
    inference = NPE_C(prior, density_estimator=MDNConfig(), show_progress_bars=False)

    theta0 = prior.sample((100,))
    inference.append_simulations(theta0, theta0).train(max_num_epochs=1)

    x1 = zeros(1, 2)
    x2 = ones(1, 2)
    proposal = inference.build_posterior().set_default_x(x1)
    chunk_a = proposal.sample((40,), show_progress_bars=False)
    inference.append_simulations(chunk_a, chunk_a, proposal=proposal)

    proposal.set_default_x(x2)
    chunk_b = proposal.sample((60,), show_progress_bars=False)
    inference.append_simulations(chunk_b, chunk_b, proposal=proposal)
    assert inference._data_round_index == [0, 1, 2]

    # Re-appending with unchanged default_x keeps the current round index.
    chunk_c = proposal.sample((20,), show_progress_bars=False)
    inference.append_simulations(chunk_c, chunk_c, proposal=proposal)
    assert inference._data_round_index == [0, 1, 2, 2]


def test_chunked_append_nan_padded_default_x_preserves_round():
    """NaN-padded default_x with identical values keeps the current proposal round."""
    from sbi.inference.trainers.npe import PosteriorEstimatorTrainer

    x_nan = ones(1, 3, 2)
    x_nan[0, 1:] = float("nan")
    x_same = x_nan.clone()
    x_diff_finite = x_nan.clone()
    x_diff_finite[0, 0, 0] = 2.0
    x_diff_mask = ones(1, 3, 2)
    x_diff_mask[0, 2:] = float("nan")

    assert PosteriorEstimatorTrainer._tensors_equal_with_nan(x_nan, x_same)
    assert not PosteriorEstimatorTrainer._tensors_equal_with_nan(x_nan, x_diff_finite)
    assert not PosteriorEstimatorTrainer._tensors_equal_with_nan(x_nan, x_diff_mask)

    class _DummyProposal:
        def __init__(self, x):
            self._x = x

    prior = MultivariateNormal(zeros(2), eye(2))
    inference = NPE_C(prior, density_estimator=MDNConfig(), show_progress_bars=False)
    theta0 = prior.sample((40,))
    inference.append_simulations(theta0, theta0).train(max_num_epochs=1)

    proposal = _DummyProposal(x_nan.clone())
    chunk_a = prior.sample((20,))
    inference.append_simulations(chunk_a, chunk_a, proposal=proposal)  # type: ignore[arg-type]
    chunk_b = prior.sample((30,))
    inference.append_simulations(chunk_b, chunk_b, proposal=proposal)  # type: ignore[arg-type]
    assert inference._data_round_index == [0, 1, 1]

    proposal._x = x_diff_mask
    chunk_c = prior.sample((15,))
    inference.append_simulations(chunk_c, chunk_c, proposal=proposal)  # type: ignore[arg-type]
    assert inference._data_round_index == [0, 1, 1, 2]


def test_npe_a_corrects_with_the_proposal_of_the_trained_round():
    """Prior simulations appended after a proposal round do not drop the correction."""
    prior = MultivariateNormal(zeros(2), 4 * eye(2))
    inference = NPE_A(prior, num_components=1, show_progress_bars=False)
    theta = prior.sample((100,))
    inference.append_simulations(theta, theta).train(max_num_epochs=1)

    proposal = MultivariateNormal(ones(2), 4 * eye(2))
    theta = proposal.sample((100,))
    inference.append_simulations(theta, theta, proposal=proposal)
    theta = prior.sample((100,))
    inference.append_simulations(theta, theta).train(max_num_epochs=1)

    estimator = inference.build_posterior().posterior_estimator
    theta, x = torch.tensor([[0.0, 0.0], [1.0, 1.0]]), zeros(2, 2)
    with torch.no_grad():
        correction = estimator.log_prob(theta, x) - estimator.net.log_prob(theta, x)
    expected = prior.log_prob(theta) - proposal.log_prob(theta)
    # Equal up to the normalizing constant.
    assert torch.allclose(correction - expected, (correction - expected)[0], atol=1e-3)
