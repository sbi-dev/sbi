# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import random
from dataclasses import asdict
from typing import List, Literal, cast

import numpy as np
import pytest
import torch
from scipy.stats import gaussian_kde
from torch import eye, ones, zeros
from torch.distributions import (
    Categorical,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
)

from sbi import analysis as analysis
from sbi import utils as utils
from sbi.analysis import conditional_potential
from sbi.inference import (
    FMPE,
    NPSE,
    FlowMatchingSimformer,
    MCMCPosterior,
    Simformer,
    VectorFieldPosterior,
    simulate_for_sbi,
    vector_field_estimator_based_potential,
)
from sbi.inference.posteriors import MCMCPosteriorParameters
from sbi.inference.posteriors.posterior_parameters import VectorFieldPosteriorParameters
from sbi.inference.potentials.vector_field_adaptor import AutoGaussCorrectedScoreFn
from sbi.neural_nets.estimators.flowmatching_estimator import FlowMatchingEstimator
from sbi.neural_nets.factory import posterior_flow_nn
from sbi.simulators import linear_gaussian
from sbi.simulators.linear_gaussian import (
    samples_true_posterior_linear_gaussian_mvn_prior_different_dims,
    samples_true_posterior_linear_gaussian_uniform_prior,
    true_posterior_linear_gaussian_mvn_prior,
)
from sbi.utils import BoxUniform
from sbi.utils.metrics import check_c2st
from sbi.utils.sbiutils import seed_all_backends
from sbi.utils.torchutils import process_device
from sbi.utils.user_input_checks import process_simulator
from sbi.utils.vector_field_utils import denoise

from .test_utils import get_dkl_gaussian_prior

# ------------------------------------------------------------------------------
# ------------------------------- FAST TESTS -----------------------------------
# ------------------------------------------------------------------------------


# We always test num_dim and sample_with with defaults and mark the rests as slow.
@pytest.mark.parametrize(
    "vf_estimator, vector_field_type, num_dim, prior_str, sample_with",
    [
        ("NeuralPosterior", "vp", 1, "gaussian", ["sde", "ode"]),
        ("NeuralPosterior", "vp", 3, "uniform", ["sde", "ode"]),
        ("NeuralPosterior", "vp", 3, "gaussian", ["sde", "ode"]),
        ("NeuralPosterior", "ve", 3, "uniform", ["sde", "ode"]),
        ("NeuralPosterior", "subvp", 3, "uniform", ["sde", "ode"]),
        ("NeuralPosterior", "flow", 1, "gaussian", ["sde", "ode"]),
        ("NeuralPosterior", "flow", 1, "uniform", ["sde", "ode"]),
        ("NeuralPosterior", "flow", 3, "gaussian", ["sde", "ode"]),
        ("NeuralPosterior", "flow", 3, "uniform", ["sde", "ode"]),
        ("Simformer", "ve", 1, "gaussian", ["sde", "ode"]),
        ("Simformer", "ve", 3, "gaussian", ["sde", "ode"]),
        ("Simformer", "flow", 3, "uniform", ["sde", "ode"]),
        pytest.param(
            "Simformer",
            "ve",
            3,
            "uniform",
            ["sde", "ode"],
            marks=[pytest.mark.slow],
        ),
        pytest.param(
            "Simformer",
            "vp",
            3,
            "uniform",
            ["sde", "ode"],
            marks=[pytest.mark.gpu, pytest.mark.slow],
        ),
        pytest.param(
            "Simformer",
            "subvp",
            3,
            "uniform",
            ["sde", "ode"],
            marks=[pytest.mark.gpu, pytest.mark.slow],
        ),
        pytest.param(
            "Simformer",
            "flow",
            1,
            "gaussian",
            ["sde", "ode"],
            marks=[pytest.mark.slow],
        ),
        pytest.param(
            "Simformer",
            "flow",
            1,
            "uniform",
            ["sde", "ode"],
            marks=[pytest.mark.slow],
        ),
        pytest.param(
            "Simformer",
            "flow",
            3,
            "gaussian",
            ["sde", "ode"],
            marks=[
                pytest.mark.slow,
            ],
        ),
    ],
)
def test_c2st_vector_field_on_linearGaussian(
    vf_estimator: str,
    vector_field_type,
    num_dim: int,
    prior_str: str,
    sample_with: List[Literal["sde", "ode"]],
    request,
):
    """
    Test whether NPSE and FMPE infer well a simple example with available ground truth.

    Cases marked `gpu` run on the GPU, all others on the CPU.
    """

    num_samples = 1000
    num_simulations = 2500
    max_num_epochs = 100
    device = "gpu" if request.node.get_closest_marker("gpu") else "cpu"
    tol = 0.15

    if vf_estimator == "Simformer":
        max_num_epochs = 500

    device = process_device(device)
    x_o = zeros(1, num_dim, device=device)
    # VE with uniform schedule needs slightly more simulations for stability
    num_simulations = 2600 if vector_field_type == "ve" else 2500

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(num_dim, device=device)
    likelihood_cov = 0.3 * eye(num_dim, device=device)

    if prior_str == "gaussian":
        prior_mean = zeros(num_dim, device=device)
        prior_cov = eye(num_dim, device=device)
        prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)
        gt_posterior = true_posterior_linear_gaussian_mvn_prior(
            x_o, likelihood_shift, likelihood_cov, prior_mean, prior_cov
        )
        target_samples = gt_posterior.sample((num_samples,))
    else:
        prior = utils.BoxUniform(
            -2.0 * ones(num_dim), 2.0 * ones(num_dim), device=device
        )
        target_samples = samples_true_posterior_linear_gaussian_uniform_prior(
            x_o,
            likelihood_shift,
            likelihood_cov,
            prior=prior,
            num_samples=num_samples,
        )

    if vf_estimator == "NeuralPosterior":
        vf_params = {
            "prior": prior,
            "device": device,
        }
        if vector_field_type == "flow":
            inference = FMPE(**vf_params)
        else:
            inference = NPSE(sde_type=vector_field_type, **vf_params)  # type: ignore
    elif vf_estimator == "Simformer":
        vf_params = {
            "posterior_latent_idx": [0],
            "posterior_observed_idx": [1],
            "device": device,
        }
        if vector_field_type == "flow":
            inference = FlowMatchingSimformer(**vf_params)
        else:
            inference = Simformer(sde_type=vector_field_type, **vf_params)  # type: ignore

    theta = prior.sample((num_simulations,))
    x = linear_gaussian(theta, likelihood_shift, likelihood_cov)

    if vf_estimator == "Simformer":
        # Cast object to help pyright recognize the right type
        # This will avoid some warnings below
        inference = cast(Simformer | FlowMatchingSimformer, inference)
        # First unsqueeze to make the feature dimension appear (F), then concat
        inputs = torch.cat([theta.unsqueeze(1), x.unsqueeze(1)], dim=1)
        inference.append_simulations(inputs)
    else:
        inference = cast(NPSE | FMPE, inference)
        inference.append_simulations(theta, x)

    # Train for max_num_epochs
    _ = inference.train(max_num_epochs=max_num_epochs)

    # Amortize the training when testing sample_with.
    for method in sample_with:
        posterior = inference.build_posterior(
            prior=prior,
            sample_with=method,  # type: ignore
            posterior_parameters=VectorFieldPosteriorParameters(),
        )
        posterior.set_default_x(x_o)
        samples = posterior.sample((num_samples,))

        # Compute the c2st and assert it is near chance level of 0.5.
        check_c2st(
            samples.cpu(),
            target_samples.cpu(),
            alg=f"vector_field-{vector_field_type}-{prior_str}-{num_dim}D-{method}",
            tol=tol,
        )

    if prior_str == "gaussian" and vf_estimator == "NeuralPosterior":
        # For the Gaussian prior, we compute the KLd between ground truth and
        # posterior.

        # For type checking below.
        assert isinstance(posterior, VectorFieldPosterior)

        # Disable exact integration for the ODE solver to speed up the computation.
        # But this gives stochastic results -> increase max_dkl a bit

        posterior.potential_fn.neural_ode.update_params(
            exact=False,
            atol=1e-4,
            rtol=1e-4,
        )
        dkl = get_dkl_gaussian_prior(
            posterior,
            x_o[0],
            likelihood_shift,
            likelihood_cov,
            prior_mean,
            prior_cov,
        )

        max_dkl = 0.25

        assert dkl < max_dkl, (
            f"D-KL={dkl} is more than 2 stds above the average performance."
        )


# Simformer cannot be tested here as it requires a coherent input dimensionality
@pytest.mark.parametrize("vector_field_type", [NPSE, FMPE])
def test_c2st_vector_field_on_linearGaussian_different_dims(vector_field_type):
    """Test NPE on linear Gaussian with different theta and x dimensionality."""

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
    inference = vector_field_type(prior=None)

    theta = prior.sample((num_simulations,))
    x = simulator(theta)

    # Test whether we can stop and resume.
    inference.append_simulations(theta, x).train()
    posterior = inference.build_posterior().set_default_x(x_o)
    samples = posterior.sample((num_samples,))

    # Compute the c2st and assert it is near chance level of 0.5.
    check_c2st(
        samples,
        target_samples,
        alg=f"{vector_field_type.__name__}_different_dims_and_resume_training",
    )


# Simformer cannot be tested here too, as it is always transformer-based
@pytest.mark.parametrize("vector_field_type", [NPSE, FMPE])
@pytest.mark.parametrize(
    "model", ["mlp", "ada_mlp", pytest.param("transformer", marks=[pytest.mark.slow])]
)
def test_vfinference_with_different_models(vector_field_type, model):
    """Test fmpe with different vector field estimators on linear Gaussian."""

    theta_dim = 3
    x_dim = 3

    x_o = zeros(1, x_dim)
    num_samples = 1000
    num_simulations = 2500

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(x_dim)
    likelihood_cov = 0.9 * eye(x_dim)

    prior_mean = zeros(theta_dim)
    prior_cov = eye(theta_dim)

    prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)
    gt_posterior = true_posterior_linear_gaussian_mvn_prior(
        x_o, likelihood_shift, likelihood_cov, prior_mean, prior_cov
    )
    target_samples = gt_posterior.sample((num_samples,))

    theta = prior.sample((num_simulations,))
    x = linear_gaussian(theta, likelihood_shift, likelihood_cov)

    estimator_build_fun = posterior_flow_nn(model=model)

    inference = vector_field_type(prior, vf_estimator=estimator_build_fun)

    inference.append_simulations(theta, x).train()
    posterior = inference.build_posterior().set_default_x(x_o)
    samples = posterior.sample((num_samples,))

    # Compute the c2st and assert it is near chance level of 0.5.
    check_c2st(samples, target_samples, alg=f"fmpe_{model}")


def test_fmpe_time_dependent_z_scoring_integration():
    num_dim = 2
    prior = BoxUniform(9.0 * ones(num_dim), 11.0 * ones(num_dim))

    def simulator(theta):
        return theta + torch.randn_like(theta) * 0.1

    inference = FMPE(
        prior,
        vf_estimator=posterior_flow_nn(
            z_score_theta="independent", z_score_x="independent"
        ),
        show_progress_bars=False,
    )
    theta = prior.sample((200,))
    x = simulator(theta)
    density_estimator = inference.append_simulations(theta, x).train(max_num_epochs=1)

    assert hasattr(density_estimator, "mean_0")
    assert hasattr(density_estimator, "std_0")
    assert torch.all(density_estimator.mean_0 > 8.0)

    batch_size = 10
    t = torch.rand(batch_size)
    theta_test = torch.randn(batch_size, num_dim)
    cond_test = zeros(batch_size, num_dim)
    v_pred = density_estimator.ode_fn(theta_test, cond_test, t)

    assert v_pred.shape == (batch_size, num_dim)
    assert not torch.isnan(v_pred).any()


# ------------------------------------------------------------------------------
# -------------------------------- SLOW TESTS ----------------------------------
# ------------------------------------------------------------------------------


# NOTE: Using a function with explicit caching instead of a parametrized fixture here to
# make the test cases below more readable and maintainable.

_trained_models_cache = {}


def train_vector_field_model(vf_estimator, vector_field_type, prior_type):
    """Factory function that trains a score estimator for NPSE tests with caching."""
    cache_key = (vf_estimator, vector_field_type, prior_type)

    # Return cached model if available
    if cache_key in _trained_models_cache:
        return _trained_models_cache[cache_key]

    # Fixed seed for a deterministic cached model; save/restore RNG so training
    # leaves the caller's stream untouched (keeps tests order-independent).
    rng_state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    seed_all_backends(0)

    # Train the model
    num_dim = 2
    num_simulations = 12000

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(num_dim)
    # The likelihood covariance is increased to make the iid inference easier,
    # (otherwise the posterior gets too tight and the c2st is too high),
    # but it doesn't really improve the results for both FMPE and NPSE.
    likelihood_cov = 0.9 * eye(num_dim)

    if prior_type == "gaussian":
        prior_mean = zeros(num_dim)
        prior_cov = eye(num_dim)
        prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)
    elif prior_type == "uniform":
        prior = BoxUniform(-2 * ones(num_dim), 2 * ones(num_dim))

    # This check that our method to handle "general" priors works.
    # i.e. if NPSE does not get a proper passed by the user.
    if vf_estimator == "NeuralPosterior":
        vf_params = {
            "prior": prior,
        }
        if vector_field_type in ("flow", "fmpe"):
            inference = FMPE(**vf_params)
        else:
            inference = NPSE(sde_type=vector_field_type, **vf_params)  # type: ignore
    elif vf_estimator == "Simformer":
        vf_params = {
            "posterior_latent_idx": [0],
            "posterior_observed_idx": [1],
        }
        if vector_field_type == "flow":
            inference = FlowMatchingSimformer(**vf_params)
        else:
            inference = Simformer(sde_type=vector_field_type, **vf_params)  # type: ignore

    theta = prior.sample((num_simulations,))
    x = linear_gaussian(theta, likelihood_shift, likelihood_cov)

    if vf_estimator == "Simformer":
        # Cast object to help pyright recognize the right type
        # This will avoid some warnings below
        inference = cast(Simformer | FlowMatchingSimformer, inference)
        # First unsqueeze to make the feature dimension appear (F), then concat
        inputs = torch.cat([theta.unsqueeze(1), x.unsqueeze(1)], dim=1)
        inference.append_simulations(inputs)
    else:
        inference = cast(NPSE | FMPE, inference)
        inference.append_simulations(theta, x)

    estimator = inference.train()

    # Restore RNG (see above).
    random.setstate(rng_state[0])
    np.random.set_state(rng_state[1])
    torch.set_rng_state(rng_state[2])

    result = {
        "estimator": estimator,
        "inference": inference,
        "prior": prior,
        "likelihood_shift": likelihood_shift,
        "likelihood_cov": likelihood_cov,
        "prior_mean": prior_mean if prior_type == "gaussian" else None,
        "prior_cov": prior_cov if prior_type == "gaussian" else None,
        "num_dim": num_dim,
        "vector_field_type": vector_field_type,
    }

    # Cache the result
    _trained_models_cache[cache_key] = result
    return result


@pytest.mark.slow
@pytest.mark.parametrize(
    "vf_estimator, vector_field_type, prior_type",
    [
        ("NeuralPosterior", "ve", "gaussian"),
        ("NeuralPosterior", "fmpe", "gaussian"),
        ("Simformer", "ve", "gaussian"),
        ("Simformer", "flow", "gaussian"),
    ],
)
def test_vector_field_sde_ode_sampling_equivalence(
    vf_estimator, vector_field_type, prior_type
):
    """
    Test whether SDE and ODE sampling are equivalent
    for FMPE, NPSE and Simformer.
    """
    vector_field_trained_model = train_vector_field_model(
        vf_estimator, vector_field_type, prior_type
    )

    num_samples = 1000
    x_o = zeros(1, vector_field_trained_model["num_dim"])

    inference = vector_field_trained_model["inference"]
    vector_field_type = vector_field_trained_model["vector_field_type"]
    sde_posterior = inference.build_posterior(sample_with="sde").set_default_x(x_o)
    ode_posterior = inference.build_posterior(sample_with="ode").set_default_x(x_o)

    sde_samples = sde_posterior.sample((num_samples,))
    ode_samples = ode_posterior.sample((num_samples,))

    check_c2st(
        sde_samples,
        ode_samples,
        alg=f"sample_methods_equivalence-{vector_field_type}",
        tol=0.07,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "vf_estimator, vector_field_type, prior_type",
    [
        ("NeuralPosterior", "fmpe", "gaussian"),
        ("NeuralPosterior", "subvp", "uniform"),
        # TODO: need to fine-tune hyper-parameters for Simformer
        # they all fail to converge properly with the current settings
        # TODO: need to handle bad shape management for Simformer
        pytest.param(
            "Simformer",
            "flow",
            "gaussian",
            marks=pytest.mark.skip(
                reason=(
                    "need to fine-tune hyper-parameters for Simformer, "
                    "they all fail to converge properly with the current settings; "
                    "need to handle bad shape management for Simformer"
                )
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "iid_method, num_trials",
    [
        pytest.param("fnpe", 5, id="fnpe-5trials"),
        pytest.param("gauss", 5, id="gauss-5trials"),
        pytest.param("auto_gauss", 5, id="auto_gauss-5trials"),
        pytest.param("jac_gauss", 5, id="jac_gauss-5trials"),
    ],
)
def test_vector_field_iid_inference(
    vf_estimator, vector_field_type, prior_type, iid_method, num_trials
):
    """
    Test whether NPSE and FMPE infers well a simple example with available ground truth.

    Args:
        vector_field_type: The type of vector field ("ve", "fmpe", etc.).
        prior_type: The type of prior distribution ("gaussian" or "uniform").
        iid_method: The IID method to use for sampling.
        num_trials: The number of trials to run.
    """

    vector_field_trained_model = train_vector_field_model(
        vf_estimator, vector_field_type, prior_type
    )

    # Extract data from the trained model
    estimator = vector_field_trained_model["estimator"]
    inference = vector_field_trained_model["inference"]
    prior = vector_field_trained_model["prior"]
    likelihood_shift = vector_field_trained_model["likelihood_shift"]
    likelihood_cov = vector_field_trained_model["likelihood_cov"]
    prior_mean = vector_field_trained_model["prior_mean"]
    prior_cov = vector_field_trained_model["prior_cov"]
    num_dim = vector_field_trained_model["num_dim"]

    num_samples = 1000

    if vf_estimator == "Simformer":
        # Simformer needs to differentiate between variables and features
        x_o = zeros(num_trials, 1, num_dim)
    else:
        x_o = zeros(num_trials, num_dim)

    posterior = inference.build_posterior(
        estimator,
        sample_with="sde",  # iid works only with score-based SDEs.
        posterior_parameters=VectorFieldPosteriorParameters(iid_method=iid_method),
    )
    posterior.set_default_x(x_o)
    samples = posterior.sample((num_samples,))

    if prior_type == "gaussian":
        gt_posterior = true_posterior_linear_gaussian_mvn_prior(
            x_o, likelihood_shift, likelihood_cov, prior_mean, prior_cov
        )
        target_samples = gt_posterior.sample((num_samples,))
    elif prior_type == "uniform":
        target_samples = samples_true_posterior_linear_gaussian_uniform_prior(
            x_o,
            likelihood_shift,
            likelihood_cov,
            prior,
        )
    else:
        raise ValueError(f"Invalid prior type: {prior_type}")

    # Compute the c2st and assert it is near chance level of 0.5.
    # Some degradation is expected, also because posterior get tighter which
    # usually makes the c2st worse.
    check_c2st(
        samples,
        target_samples,
        alg=(
            f"{vector_field_type}-{prior_type}-"
            f"{num_dim}-{iid_method}-{num_trials}iid-trials"
        ),
        tol=0.07 * max(num_trials, 2),
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "vector_field_type", ["npse", "fmpe", "simformer", "flow-simformer"]
)
def test_vector_field_map(vector_field_type):
    num_dim = 2
    x_o = zeros(num_dim)
    num_simulations = 3000
    max_num_epochs = 100

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)

    prior_mean = zeros(num_dim)
    prior_cov = eye(num_dim)
    prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)
    gt_posterior = true_posterior_linear_gaussian_mvn_prior(
        x_o, likelihood_shift, likelihood_cov, prior_mean, prior_cov
    )

    if vector_field_type == "npse":
        inference = NPSE(prior=prior)
    elif vector_field_type == "fmpe":
        inference = FMPE(prior=prior)
    elif vector_field_type == "simformer":
        inference = Simformer(
            posterior_latent_idx=[0],
            posterior_observed_idx=[1],
        )
    elif vector_field_type == "flow-simformer":
        inference = FlowMatchingSimformer(
            posterior_latent_idx=[0],
            posterior_observed_idx=[1],
        )
    else:
        raise ValueError(f"Invalid vector field type: {vector_field_type}")

    theta = prior.sample((num_simulations,))
    x = linear_gaussian(theta, likelihood_shift, likelihood_cov)

    if vector_field_type in {"simformer", "flow-simformer"}:
        inference = cast(Simformer | FlowMatchingSimformer, inference)
        inputs = torch.cat([theta.unsqueeze(1), x.unsqueeze(1)], dim=1)
        inference.append_simulations(inputs)
    else:
        inference = cast(NPSE | FMPE, inference)
        inference.append_simulations(theta, x)

    inference.train(max_num_epochs=max_num_epochs)

    posterior = inference.build_posterior().set_default_x(x_o)

    map_ = posterior.map(show_progress_bars=True, num_iter=5)

    assert ((map_ - gt_posterior.mean) ** 2).sum() < 0.5, "MAP is not close to GT."


@pytest.mark.slow
def test_sample_conditional():
    """
    Test whether sampling from the conditional gives the same results as evaluating.

    This compares samples that get smoothed with a Gaussian kde to evaluating the
    conditional log-probability with `eval_conditional_density`.

    `eval_conditional_density` is itself tested in `sbiutils_test.py`. Here, we use
    a bimodal posterior to test the conditional.
    """

    num_dim = 3
    dim_to_sample_1 = 0
    dim_to_sample_2 = 2
    num_simulations = 6000
    num_conditional_samples = 300

    mcmc_parameters = MCMCPosteriorParameters(
        method="slice_np_vectorized", num_chains=10, warmup_steps=30, thin=3
    )

    x_o = zeros(1, num_dim)

    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.1 * eye(num_dim)

    prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))

    def simulator(theta):
        if torch.rand(1) > 0.5:
            return linear_gaussian(theta, likelihood_shift, likelihood_cov)
        else:
            return linear_gaussian(theta, -likelihood_shift, likelihood_cov)

    simulator = process_simulator(simulator, prior, False)

    # We need a pretty big dataset to properly model the bimodality.
    theta, x = simulate_for_sbi(
        simulator,
        prior,
        num_simulations,
        simulation_batch_size=10,  # choose small batch size to ensure bimoality.
    )

    # Test whether fmpe works properly with structured theta z-scoring.
    net = posterior_flow_nn(
        "mlp", z_score_theta="structured", hidden_features=65, num_layers=5
    )

    inference = FMPE(prior, vf_estimator=net, show_progress_bars=False)
    posterior_estimator = inference.append_simulations(theta, x).train(
        # max_num_epochs=60
    )

    posterior = VectorFieldPosterior(
        prior=prior, vector_field_estimator=posterior_estimator
    ).set_default_x(x_o)
    samples = posterior.sample((50,))

    # Evaluate the conditional density be drawing samples and smoothing with a Gaussian
    # kde.
    potential_fn, theta_transform = vector_field_estimator_based_potential(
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
        **asdict(mcmc_parameters),
    )
    mcmc_posterior.set_default_x(x_o)
    cond_samples = mcmc_posterior.sample((num_conditional_samples,))

    _ = analysis.pairplot(
        cond_samples,
        limits=[[-2, 2], [-2, 2], [-2, 2]],
        figsize=(2, 2),
        diag="kde",
        upper="kde",
    )

    limits = [[-2, 2], [-2, 2], [-2, 2]]

    density = gaussian_kde(cond_samples.numpy().T, bw_method="scott")

    X, Y = np.meshgrid(
        np.linspace(limits[0][0], limits[0][1], 50),
        np.linspace(limits[1][0], limits[1][1], 50),
    )
    positions = np.vstack([X.ravel(), Y.ravel()])
    sample_kde_grid = np.reshape(density(positions).T, X.shape)

    # Evaluate the conditional with eval_conditional_density.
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
    assert max_err < 0.003


@pytest.mark.slow
@pytest.mark.parametrize(
    "vf_estimator, vector_field_type, prior_type",
    [
        ("NeuralPosterior", "ve", "gaussian"),
        ("NeuralPosterior", "vp", "gaussian"),
        ("NeuralPosterior", "subvp", "gaussian"),
        ("NeuralPosterior", "fmpe", "gaussian"),
        # TODO: need to fine-tune hyper-parameters for Simformer
        # they all fail to converge properly with the current settings
        # TODO: need to handle bad shape management for Simformer
        pytest.param(
            "Simformer",
            "flow",
            "gaussian",
            marks=pytest.mark.skip(
                reason=(
                    "need to fine-tune hyper-parameters for Simformer, "
                    "they all fail to converge properly with the current settings; "
                    "need to handle bad shape management for Simformer"
                )
            ),
        ),
    ],
)
@pytest.mark.parametrize("iid_batch_size", [1, 2, 5])
def test_iid_log_prob(vf_estimator, vector_field_type, prior_type, iid_batch_size):
    '''
    Tests the log-probability computation of the score-based posterior.

    '''

    vector_field_trained_model = train_vector_field_model(
        vf_estimator, vector_field_type, prior_type
    )

    # Prior Gaussian
    prior = vector_field_trained_model["prior"]
    vf_estimator = vector_field_trained_model["estimator"]
    inference = vector_field_trained_model["inference"]
    likelihood_shift = vector_field_trained_model["likelihood_shift"]
    likelihood_cov = vector_field_trained_model["likelihood_cov"]
    prior_mean = vector_field_trained_model["prior_mean"]
    prior_cov = vector_field_trained_model["prior_cov"]
    num_dim = vector_field_trained_model["num_dim"]
    num_posterior_samples = 1000

    # Ground truth theta
    theta_o = zeros(num_dim)
    x_o = linear_gaussian(
        theta_o.repeat(iid_batch_size, 1),
        likelihood_shift=likelihood_shift,
        likelihood_cov=likelihood_cov,
    )
    true_posterior = true_posterior_linear_gaussian_mvn_prior(
        x_o, likelihood_shift, likelihood_cov, prior_mean, prior_cov
    )

    approx_posterior = inference.build_posterior(vf_estimator, prior=prior)
    posterior_samples = true_posterior.sample((num_posterior_samples,))
    true_prob = true_posterior.log_prob(posterior_samples)
    approx_prob = approx_posterior.log_prob(posterior_samples, x=x_o)

    diff = torch.abs(true_prob - approx_prob)
    assert diff.mean() < 0.3 * iid_batch_size, (
        f"Probs diff: {diff.mean()} too big "
        f"for number of samples {num_posterior_samples}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("vector_field_type", ["ve", "vp", "fmpe"])
@pytest.mark.parametrize("prior_type", ["gaussian", "uniform"])
@pytest.mark.parametrize(
    "covariance_type,K",
    [
        pytest.param("diag", 2, id="diag-K2"),
        pytest.param("full", 2, id="full-K2"),
    ],
)
def test_prior_guide(vector_field_type, prior_type, covariance_type, K):
    num_samples = 1000
    vector_field_trained_model = train_vector_field_model(
        "NeuralPosterior", vector_field_type, prior_type
    )

    score_estimator = vector_field_trained_model["estimator"]
    inference = vector_field_trained_model["inference"]
    num_dim = vector_field_trained_model["num_dim"]
    train_prior = vector_field_trained_model["prior"]

    x_o = zeros(1, num_dim)
    # Guidance changes the score, which only SDE sampling uses (FMPE defaults to ODE).
    posterior = inference.build_posterior(score_estimator, sample_with="sde")
    posterior.set_default_x(x_o)

    test_prior_mean = zeros(num_dim) + 0.1
    test_prior_cov = eye(num_dim) * 0.4  # In train priors
    test_prior = MultivariateNormal(
        loc=test_prior_mean, covariance_matrix=test_prior_cov
    )
    guidance_params = {
        "train_prior": train_prior,
        "test_prior": test_prior,
        "K": K,
        "covariance_type": covariance_type,
    }

    samples = posterior.sample(
        (num_samples,), guidance_method="prior_guide", guidance_params=guidance_params
    )

    assert samples.shape == (num_samples, num_dim), (
        f"Expected shape {(num_samples, num_dim)}, got {samples.shape}"
    )
    assert torch.isfinite(samples).all(), "Output contains non-finite values"

    likelihood_shift = vector_field_trained_model["likelihood_shift"]
    likelihood_cov = vector_field_trained_model["likelihood_cov"]
    true_posterior = true_posterior_linear_gaussian_mvn_prior(
        x_o, likelihood_shift, likelihood_cov, test_prior_mean, test_prior_cov
    )
    target_samples = true_posterior.sample((num_samples,))
    check_c2st(
        samples,
        target_samples,
        alg=f"prior_guide-{vector_field_type}-{prior_type}-{covariance_type}-K{K}",
        tol=0.2,
    )


@pytest.mark.slow
@pytest.mark.parametrize("vector_field_type", ["ve", "vp"])
@pytest.mark.parametrize("prior_type", ["gaussian"])
@pytest.mark.parametrize(
    "guidance_params",
    [
        pytest.param({"lower_bound": 0.0, "upper_bound": 1.0}, id="upper and lower"),
        pytest.param({"lower_bound": None, "upper_bound": 1.5}, id="only upper"),
        pytest.param({"lower_bound": 1.0, "upper_bound": None}, id="only lower"),
    ],
)
def test_npse_interval_guidance(vector_field_type, prior_type, guidance_params):
    """Test whether NPSE infers well a simple example with available ground truth."""
    num_samples = 1000
    vector_field_trained_model = train_vector_field_model(
        "NeuralPosterior", vector_field_type, prior_type
    )

    # Extract data from fixture
    score_estimator = vector_field_trained_model["estimator"]
    inference = vector_field_trained_model["inference"]
    num_dim = vector_field_trained_model["num_dim"]

    x_o = zeros(1, num_dim)
    posterior = inference.build_posterior(score_estimator)
    posterior.set_default_x(x_o)
    samples = posterior.sample(
        (num_samples,), guidance_method="interval", guidance_params=guidance_params
    )
    samples_soft_lower = torch.min(samples, dim=0).values + 1e-1
    samples_soft_upper = torch.max(samples, dim=0).values - 1e-1

    if guidance_params["lower_bound"] is not None:
        assert (samples_soft_lower >= guidance_params["lower_bound"]).all()
    if guidance_params["upper_bound"] is not None:
        assert (samples_soft_upper <= guidance_params["upper_bound"]).all()


@pytest.mark.slow
@pytest.mark.parametrize("vector_field_type", ["ve", "vp"])
@pytest.mark.parametrize("prior_type", ["gaussian"])
@pytest.mark.parametrize(
    "guidance_params",
    [
        pytest.param({"likelihood_scale": 1.2}, id="increase_likelihood"),
        pytest.param({"likelihood_scale": 0.8}, id="decrease likelihood"),
    ],
)
def test_npse_affine_classifier_free(vector_field_type, prior_type, guidance_params):
    """Test whether NPSE infers well a simple example with available ground truth."""
    num_samples = 1000
    vf_trained_model = train_vector_field_model(
        "NeuralPosterior", vector_field_type, prior_type
    )

    # Extract data from fixture
    score_estimator = vf_trained_model["estimator"]
    inference = vf_trained_model["inference"]
    num_dim = vf_trained_model["num_dim"]
    likelihood_shift = vf_trained_model["likelihood_shift"]
    likelihood_cov = vf_trained_model["likelihood_cov"]
    prior_mean = vf_trained_model["prior_mean"]
    prior_cov = vf_trained_model["prior_cov"]
    prior = vf_trained_model["prior"]
    if not isinstance(prior, MultivariateNormal):
        return

    x_o = zeros(1, num_dim)
    posterior = inference.build_posterior(score_estimator)
    posterior.set_default_x(x_o)
    samples = posterior.sample(
        (num_samples,),
        guidance_method="affine_classifier_free",
        guidance_params=guidance_params,
    )

    if "likelihood_scale" in guidance_params:
        adapted_likelihood_shift = (
            likelihood_shift * 1 / guidance_params["likelihood_scale"]
        )
        posterior = true_posterior_linear_gaussian_mvn_prior(
            x_o, adapted_likelihood_shift, likelihood_cov, prior_mean, prior_cov
        )
        target_samples = posterior.sample((num_samples,))
        # Compute the c2st and assert it is near chance level of 0.5.
        check_c2st(
            samples,
            target_samples,
            tol=0.1,
            alg=f"npse-gaussian-{num_dim}-affine_classifier_free",
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    "z_score_theta, gaussian_baseline",
    [
        # "none", not None: the config layer drops None fields, so None z-scores.
        pytest.param(
            "none",
            False,
            id="no_zscore",
            marks=pytest.mark.xfail(reason="No z-scoring fails"),
        ),
        pytest.param("independent", False, id="zscore"),
        pytest.param("independent", True, id="zscore_baseline"),
    ],
)
def test_fmpe_shifted_data_c2st(z_score_theta, gaussian_baseline):
    """C2ST test for FMPE on shifted data (theta ~ U(95, 105), mean ~100)."""
    from sbi.utils.metrics import c2st

    torch.manual_seed(42)
    num_dim = 2
    prior = BoxUniform(95.0 * ones(num_dim), 105.0 * ones(num_dim))

    theta_train = prior.sample((1000,))
    x_train = theta_train + 0.5 * torch.randn_like(theta_train)
    x_o = torch.tensor([[100.0, 100.0]])

    torch.manual_seed(123)
    reference_samples = x_o + 0.5 * torch.randn(1000, 2)

    torch.manual_seed(42)
    vf_estimator = posterior_flow_nn(
        z_score_theta=z_score_theta,
        gaussian_baseline=gaussian_baseline,
    )
    inference = FMPE(
        prior,
        vf_estimator=vf_estimator,
        show_progress_bars=False,
    )
    inference.append_simulations(theta_train, x_train)
    inference.train(max_num_epochs=300, show_train_summary=False)
    samples = inference.build_posterior().sample(
        (1000,), x=x_o, show_progress_bars=False, reject_outside_prior=False
    )

    c2st_value = float(c2st(reference_samples, samples))
    assert c2st_value < 0.55, f"C2ST={c2st_value:.3f} should be < 0.55"


class _ZeroNet(torch.nn.Module):
    """Vector field network that always outputs zero (a Gaussian baseline sampler)."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input, condition, time):
        return torch.zeros_like(input) * self.dummy


@pytest.mark.slow
def test_fmpe_untrained_gaussian_baseline_samples_prior():
    """
    Test that an untrained network with gaussian_baseline=True samples from
    the data distribution (not N(0,1)).
    """
    torch.manual_seed(42)

    num_dim = 2
    prior_mean = torch.tensor([100.0, 100.0])
    prior_std = torch.tensor([5.0, 5.0])
    prior = BoxUniform(prior_mean - 2 * prior_std, prior_mean + 2 * prior_std)

    # Generate data to compute statistics
    theta_train = prior.sample((500,))
    theta_mean = theta_train.mean(dim=0)
    theta_std = theta_train.std(dim=0)

    estimator = FlowMatchingEstimator(
        net=_ZeroNet(),
        input_shape=torch.Size([num_dim]),
        condition_shape=torch.Size([num_dim]),
        mean_0=theta_mean,
        std_0=theta_std,
        gaussian_baseline=True,
    )

    posterior = VectorFieldPosterior(prior=prior, vector_field_estimator=estimator)
    posterior.set_default_x(torch.tensor([[100.0, 100.0]]))

    samples = posterior.sample((1000,), show_progress_bars=False)
    sample_mean = samples.mean(dim=0)

    # Samples should be near data mean (~100), not near 0
    assert torch.all(sample_mean > 80) and torch.all(sample_mean < 120), (
        f"Untrained gaussian_baseline must sample near mean ~100, got {sample_mean}"
    )


def test_estimate_posterior_precision_centeredness():
    """The full-covariance precision of an off-center Gaussian posterior is exact."""
    torch.manual_seed(0)
    mean, std = torch.full((2,), 100.0), torch.full((2,), 5.0)
    # A zero vector field samples N(mean, std^2); the wide prior does not truncate it.
    estimator = FlowMatchingEstimator(
        net=_ZeroNet(),
        input_shape=torch.Size([2]),
        condition_shape=torch.Size([2]),
        mean_0=mean,
        std_0=std,
        gaussian_baseline=True,
    )
    precision = AutoGaussCorrectedScoreFn.estimate_posterior_precision(
        estimator,
        BoxUniform(mean - 10 * std, mean + 10 * std),
        torch.zeros(1, 2),
        precision_initial_sampler_steps=50,
    )
    torch.testing.assert_close(
        precision[0, 0], torch.diag(1 / std**2), atol=5e-3, rtol=0
    )


def test_denoise_mixture_weights_equal_posterior():
    """`denoise` weights mixture components by p(x_t | k) of x_t = m * x0 + s * eps."""
    m, s, x_t = torch.tensor(0.8), torch.tensor(0.3), torch.tensor(0.6)
    weights = torch.tensor([0.3, 0.7])
    loc, scale = torch.tensor([-1.5, 1.0]), torch.tensor([0.5, 1.2])
    prior = MixtureSameFamily(Categorical(probs=weights), Normal(loc, scale))

    denoised = denoise(prior, m, s, x_t)

    marginals = Normal(m * loc, (m**2 * scale**2 + s**2).sqrt())
    expected = torch.softmax(weights.log() + marginals.log_prob(x_t), dim=-1)
    torch.testing.assert_close(denoised.mixture_distribution.probs, expected)


def test_estimate_posterior_precision_rejects_small_budget():
    """A full-covariance estimate needs more samples than parameter dimensions."""
    num_dim = 2
    prior = BoxUniform(-torch.ones(num_dim), torch.ones(num_dim))
    estimator = FlowMatchingEstimator(
        net=_ZeroNet(),
        input_shape=torch.Size([num_dim]),
        condition_shape=torch.Size([num_dim]),
    )
    with pytest.raises(ValueError, match="precision_est_budget"):
        AutoGaussCorrectedScoreFn.estimate_posterior_precision(
            estimator,
            prior,
            torch.zeros(1, num_dim),
            precision_est_budget=num_dim,
            precision_est_only_diag=False,
        )


@pytest.mark.parametrize("only_diag", [False, True])
def test_estimate_posterior_precision_handles_singular_covariance(
    monkeypatch, only_diag
):
    """Degenerate samples must yield bounded precisions that stay finite when summed."""
    from sbi.inference.posteriors.vector_field_posterior import VectorFieldPosterior
    from sbi.inference.potentials.vector_field_adaptor import (
        ensure_lam_positive_definite,
    )

    num_dim, num_obs = 2, 4
    prior = BoxUniform(-torch.ones(num_dim), torch.ones(num_dim))
    estimator = FlowMatchingEstimator(
        net=_ZeroNet(),
        input_shape=torch.Size([num_dim]),
        condition_shape=torch.Size([num_dim]),
    )

    def zero_spread_samples(self, sample_shape, x, **kwargs):
        return torch.zeros(sample_shape[0], x.shape[0], num_dim)

    monkeypatch.setattr(VectorFieldPosterior, "sample_batched", zero_spread_samples)
    precision = AutoGaussCorrectedScoreFn.estimate_posterior_precision(
        estimator,
        prior,
        torch.zeros(num_obs, num_dim),
        precision_est_only_diag=only_diag,
        precision_est_budget=16,
    )
    assert torch.isfinite(precision).all()
    if not only_diag:
        assert precision.shape == (1, num_obs, num_dim, num_dim)
        torch.testing.assert_close(precision, precision.mT)
        prior_prec = torch.eye(num_dim).expand(1, 1, num_dim, num_dim)
    else:
        assert precision.shape == (1, num_obs, num_dim)
        prior_prec = torch.ones(1, 1, num_dim)

    _, adjusted = ensure_lam_positive_definite(prior_prec, precision, num_obs)
    assert torch.isfinite(adjusted).all()


def test_accept_reject_sample_preserves_multidim_event_shape():
    """Rejection sampling must preserve multi-dimensional event shapes like (2, 2)."""
    from sbi.samplers.rejection.rejection import accept_reject_sample

    samples, acceptance = accept_reject_sample(
        proposal=lambda shape: torch.randn(*shape, 1, 2, 2),
        accept_reject_fn=lambda theta: torch.ones(theta.shape[:2], dtype=torch.bool),
        num_samples=8,
        num_xos=1,
        show_progress_bars=False,
    )
    assert samples.shape == (8, 1, 2, 2)
    assert torch.all(acceptance == 1.0)


@pytest.mark.parametrize(
    "event_shape,expected_dim",
    [(torch.Size([]), 1), (torch.Size([2, 2]), 4)],
)
def test_estimate_posterior_precision_supports_scalar_and_multidim_prior(
    monkeypatch, event_shape, expected_dim
):
    """Budget and covariance estimation must work for scalar and multi-dim priors."""
    from torch.distributions import Independent, Normal

    from sbi.inference.posteriors.vector_field_posterior import VectorFieldPosterior

    prior = (
        Normal(0.0, 1.0)
        if len(event_shape) == 0
        else Independent(Normal(torch.zeros(event_shape), torch.ones(event_shape)), 2)
    )
    estimator = FlowMatchingEstimator(
        net=_ZeroNet(),
        input_shape=event_shape,
        condition_shape=torch.Size([2]),
    )

    def mock_samples(self, sample_shape, x, **kwargs):
        return torch.randn(sample_shape[0], x.shape[0], *event_shape)

    monkeypatch.setattr(VectorFieldPosterior, "sample_batched", mock_samples)
    precision = AutoGaussCorrectedScoreFn.estimate_posterior_precision(
        estimator,
        prior,
        torch.zeros(1, 2),
        precision_est_budget=16,
    )
    assert precision.shape == (1, 1, expected_dim, expected_dim)
    assert torch.isfinite(precision).all()


def test_simformer_fixed_masks_and_single_latent_node():
    """Fixed mask tensors train, and score keeps the shape of 2D (B, 1) inputs
    when the condition has several rows."""
    inputs = torch.randn(200, 2)
    inference = Simformer(posterior_latent_idx=[0], posterior_observed_idx=[1])
    inference.append_simulations(inputs)
    inference.set_condition_masks_generator(torch.tensor([False, True]))
    inference.set_edge_masks_generator(torch.ones(2, 2, dtype=torch.bool))
    inference.train(max_num_epochs=2)

    estimator = inference.build_posterior().vector_field_estimator
    score = estimator.score(torch.randn(6, 1), torch.zeros(3, 1), torch.tensor([0.5]))
    assert score.shape == (6, 1)


def test_simformer_append_simulations_with_nan_in_every_row():
    """Rows with invalid entries are kept, since they are made latent at train time."""
    inputs = torch.randn(10, 3, 2)
    inputs[:, 0, 0] = float("nan")
    Simformer().append_simulations(inputs)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("method", ["ve", "flow"])
def test_simformer_with_dag_edge_mask_is_accurate(method):
    """A Simformer trained with the edge mask of a Markov chain theta - x1 - x2
    recovers the analytic posterior p(theta | x1, x2) = p(theta | x1).

    theta ~ N(0, I), x1 = theta + 0.5 eps1, x2 = x1 + 0.5 eps2, every node has two
    features. Every node attends only to its chain neighbours (and itself), so
    theta never attends to x2 directly. `build_posterior` must take the edge mask
    from the training generator.
    """
    seed_all_backends(0)
    device = process_device("gpu")
    num_simulations, noise = 10_000, 0.5
    theta = torch.randn(num_simulations, 2)
    x1 = theta + noise * torch.randn_like(theta)
    x2 = x1 + noise * torch.randn_like(x1)
    inputs = torch.stack([theta, x1, x2], dim=1)  # (N, 3 nodes, 2 features)

    chain = torch.tensor([
        [True, True, False],
        [True, True, True],
        [False, True, True],
    ])
    if method == "flow":
        inference = FlowMatchingSimformer(
            posterior_latent_idx=[0], posterior_observed_idx=[1, 2], device=device
        )
    else:
        inference = Simformer(
            sde_type=method,
            posterior_latent_idx=[0],
            posterior_observed_idx=[1, 2],
            device=device,
        )
    inference.set_edge_masks_generator(chain)
    inference.append_simulations(inputs).train(training_batch_size=500)
    posterior = inference.build_posterior()

    x1_o, x2_o = torch.tensor([0.5, -1.0]), torch.tensor([1.0, -0.5])
    x_o = torch.cat([x1_o, x2_o]).to(device)
    samples = posterior.sample((1_000,), x=x_o).cpu()

    # Gaussian conjugacy: posterior precision 1 + 1 / noise^2.
    posterior_var = 1.0 / (1.0 + 1.0 / noise**2)
    target = MultivariateNormal(
        posterior_var / noise**2 * x1_o, posterior_var * eye(2)
    ).sample((1_000,))
    check_c2st(samples, target, alg=f"simformer-{method}-dag-edge-mask")
