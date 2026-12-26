# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest
import torch
from torch import eye, nn, ones, zeros
from torch.distributions import Independent, MultivariateNormal, Uniform

from sbi.analysis import ConditionedMDN
from sbi.inference import (
    FMPE,
    NLE_A,
    NPE_A,
    NPE_C,
    NPSE,
    NRE,
    NRE_A,
    NRE_B,
    NRE_C,
    DirectPosterior,
    FlowMatchingSimformer,
    ImportanceSamplingPosterior,
    Simformer,
    VectorFieldPosterior,
)
from sbi.inference.posteriors.ensemble_posterior import EnsemblePosterior
from sbi.inference.posteriors.filtered_direct_posterior import FilteredDirectPosterior
from sbi.inference.posteriors.npe_a_posterior import NPE_A_Posterior
from sbi.inference.posteriors.posterior_parameters import (
    MCMCPosteriorParameters,
)
from sbi.inference.potentials.posterior_based_potential import (
    posterior_estimator_based_potential,
)
from sbi.neural_nets import posterior_flow_nn, posterior_nn
from sbi.neural_nets.embedding_nets import (
    CNNEmbedding,
    FCEmbedding,
    PermutationInvariantEmbedding,
)
from sbi.neural_nets.estimators.mog import MoG
from sbi.simulators.linear_gaussian import (
    diagonal_linear_gaussian,
    linear_gaussian,
    true_posterior_linear_gaussian_mvn_prior,
)
from sbi.utils.diagnostics_utils import get_posterior_samples_on_batch
from sbi.utils.metrics import check_c2st
from sbi.utils.torchutils import BoxUniform, process_device


@pytest.mark.parametrize("snpe_method", [NPE_A, NPE_C])
@pytest.mark.parametrize(
    "x_o_batch_dim",
    (
        0,
        1,
        pytest.param(
            2,
            marks=pytest.mark.xfail(
                raises=ValueError,
                reason=".log_prob() supports only batch size 1 for x_o.",
            ),
        ),
    ),
)
def test_log_prob_with_different_x(snpe_method: type, x_o_batch_dim: bool):
    num_dim = 2
    num_simulations = 1000

    prior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))
    simulator = diagonal_linear_gaussian

    inference = snpe_method(prior=prior)
    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    posterior_estimator = inference.append_simulations(theta, x).train(max_num_epochs=3)

    if x_o_batch_dim == 0:
        x_o = ones(num_dim)
    elif x_o_batch_dim == 1:
        x_o = ones(1, num_dim)
    elif x_o_batch_dim == 2:
        x_o = ones(2, num_dim)
    else:
        raise NotImplementedError

    posterior = DirectPosterior(
        posterior_estimator=posterior_estimator, prior=prior
    ).set_default_x(x_o)
    samples = posterior.sample((10,))
    _ = posterior.log_prob(samples)


@pytest.mark.parametrize("snplre_method", [NPE_C, NLE_A, NRE_A, NRE_B, NRE_C])
def test_importance_posterior_sample_log_prob(snplre_method: type):
    num_dim = 2
    num_simulations = 1000

    prior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))
    simulator = diagonal_linear_gaussian

    inference = snplre_method(prior=prior)
    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    _ = inference.append_simulations(theta, x).train(max_num_epochs=3)

    posterior = inference.build_posterior(sample_with="importance")

    x_o = ones(num_dim)
    samples = posterior.sample((10,), x=x_o)
    samples2, weights = posterior.sample((10,), x=x_o, method="importance")
    assert samples.shape == (10, num_dim), "Sample shape of sample is wrong"
    assert samples2.shape == (10, num_dim), "Sample of sample_with_weights shape wrong"
    assert weights.shape == (10,), "Weights shape wrong"

    log_prob = posterior.log_prob(samples, x=x_o)

    assert log_prob.shape == (10,), "logprob shape wrong"


@pytest.mark.parametrize("snpe_method", [NPE_A, NPE_C])
@pytest.mark.parametrize("x_o_batch_dim", (0, 1, 2))
@pytest.mark.parametrize("prior_type", ("mvn", "uniform"))
def test_batched_sample_log_prob_with_different_x(
    snpe_method: type,
    x_o_batch_dim: bool,
    prior_type: str,
):
    num_dim = 2
    num_simulations = 1000

    # We also want to test on bounded support! Which will invoke leakage correction.
    if prior_type == "mvn":
        prior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))
    elif prior_type == "uniform":
        prior = Independent(Uniform(-1.0 * ones(num_dim), 1.0 * ones(num_dim)), 1)
    simulator = diagonal_linear_gaussian

    inference = snpe_method(prior=prior)
    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    posterior_estimator = inference.append_simulations(theta, x).train(max_num_epochs=3)

    x_o = ones(num_dim) if x_o_batch_dim == 0 else ones(x_o_batch_dim, num_dim)

    posterior = DirectPosterior(posterior_estimator=posterior_estimator, prior=prior)

    torch.manual_seed(0)
    samples = posterior.sample_batched((10,), x_o)
    batched_log_probs = posterior.log_prob_batched(samples, x_o)

    # Test large max_sampling_batch_size to test capping warning.
    with pytest.warns(UserWarning, match="Capping max_sampling_batch_size"):
        posterior.sample_batched(
            (10,), ones(3, num_dim), max_sampling_batch_size=40_000
        )

    assert (
        samples.shape == (10, x_o_batch_dim, num_dim)
        if x_o_batch_dim > 0
        else (10, num_dim)
    ), "Sample shape wrong"
    assert batched_log_probs.shape == (10, max(x_o_batch_dim, 1)), "logprob shape wrong"

    # Test with 2D theta (batch, event) — no explicit sample dim.
    if x_o_batch_dim > 0:
        theta_2d = samples[0]  # (batch, event)
        log_probs_2d = posterior.log_prob_batched(theta_2d, x_o)
        assert log_probs_2d.shape == (1, x_o_batch_dim), "2D theta logprob shape wrong"
        assert torch.allclose(log_probs_2d[0], batched_log_probs[0], atol=1e-1)

        # Several sample axes give the values of the flat call.
        theta_4d = samples.reshape(2, 5, *samples.shape[1:])
        log_probs_4d = posterior.log_prob_batched(theta_4d, x_o)
        assert torch.allclose(
            log_probs_4d, batched_log_probs.reshape(2, 5, -1), atol=1e-4
        ), "Several sample axes give other values than the flat call."
        # An observation axis of length one broadcasts over `x_o`.
        shared = posterior.log_prob_batched(theta_4d[:, :, :1], x_o)
        assert shared.shape == (2, 5, x_o_batch_dim)

    # Test consistency with non-batched log_prob
    # NOTE: Leakage factor is a MC estimate, so we need to relax the tolerance here.
    if x_o_batch_dim == 0:
        # sample_batched returns (sample_dim, batch_dim, input_dim), squeeze batch dim
        log_probs = posterior.log_prob(samples.squeeze(1), x=x_o)
        assert torch.allclose(
            log_probs, batched_log_probs[:, 0], atol=1e-1, rtol=1e-1
        ), "Batched log probs different from non-batched log probs"
    else:
        for idx in range(x_o_batch_dim):
            log_probs = posterior.log_prob(samples[:, idx], x=x_o[idx])
            assert torch.allclose(
                log_probs, batched_log_probs[:, idx], atol=1e-1, rtol=1e-1
            ), "Batched log probs different from non-batched log probs"


@pytest.mark.parametrize("snpe_method", [NPE_A, NPE_C])
def test_direct_posterior_multidimensional_sample_shape(snpe_method: type):
    """DirectPosterior keeps every sample dimension, like the other posteriors."""
    num_dim, num_xs, sample_shape = 2, 4, (2, 3)
    prior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))
    theta = prior.sample((100,))
    inference = snpe_method(prior=prior)
    inference.append_simulations(theta, diagonal_linear_gaussian(theta)).train(
        max_num_epochs=1
    )
    posterior = inference.build_posterior()

    samples = posterior.sample(sample_shape, x=ones(num_dim))
    batched_samples = posterior.sample_batched(sample_shape, x=ones(num_xs, num_dim))

    assert samples.shape == (*sample_shape, num_dim)
    assert batched_samples.shape == (*sample_shape, num_xs, num_dim)
    # The default empty shape gives one sample without a leading dimension.
    assert posterior.sample(x=ones(num_dim)).shape == (num_dim,)
    assert posterior.sample_batched((), x=ones(num_xs, num_dim)).shape == (
        num_xs,
        num_dim,
    )


class _SamplerCalled(Exception):
    """Raised by a sampler spy to stop before any sampling happens."""


def _spy_on_sampler(monkeypatch, target: str) -> list[dict]:
    """Replace the sampler at `target` with a spy that records its kwargs."""
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        raise _SamplerCalled

    monkeypatch.setattr(target, spy)
    return calls


@pytest.mark.parametrize(
    "posterior_class, build_estimator",
    [
        (DirectPosterior, posterior_nn("mdn")),
        (VectorFieldPosterior, posterior_flow_nn()),
    ],
)
@pytest.mark.parametrize("batched", [False, True])
def test_posterior_uses_constructor_max_sampling_batch_size(
    monkeypatch, posterior_class, build_estimator, batched: bool
):
    """Sampling without max_sampling_batch_size uses the value from the constructor."""
    num_dim = 2
    prior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))
    theta = prior.sample((10,))
    posterior = posterior_class(
        build_estimator(theta, theta), prior, max_sampling_batch_size=40
    )
    calls = _spy_on_sampler(
        monkeypatch, "sbi.samplers.rejection.rejection.accept_reject_sample"
    )
    sample = posterior.sample_batched if batched else posterior.sample
    x = ones(3 if batched else 1, num_dim)

    with pytest.raises(_SamplerCalled):
        sample((10,), x=x)
    with pytest.raises(_SamplerCalled):
        sample((10,), x=x, max_sampling_batch_size=7)

    assert [call["max_sampling_batch_size"] for call in calls] == [40, 7]


def test_importance_posterior_uses_constructor_sampling_arguments(monkeypatch):
    """SIR sampling without arguments uses the values from the constructor."""
    num_dim = 2
    prior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))
    theta = prior.sample((10,))
    potential_fn, _ = posterior_estimator_based_potential(
        posterior_nn("mdn")(theta, theta), prior
    )
    posterior = ImportanceSamplingPosterior(
        potential_fn, proposal=prior, oversampling_factor=5, max_sampling_batch_size=40
    ).set_default_x(ones(1, num_dim))
    calls = _spy_on_sampler(
        monkeypatch,
        "sbi.inference.posteriors.importance_posterior.sampling_importance_resampling",
    )

    with pytest.raises(_SamplerCalled):
        posterior.sample((10,))
    with pytest.raises(_SamplerCalled):
        posterior.sample((10,), oversampling_factor=3, max_sampling_batch_size=7)

    assert [
        (call["num_candidate_samples"], call["max_sampling_batch_size"])
        for call in calls
    ] == [(5, 40), (3, 7)]


def test_filtered_direct_posterior_defers_max_sampling_batch_size(monkeypatch):
    """FilteredDirectPosterior.sample() leaves the batch size to the constructor."""
    received = []

    def fake_sample(self, *args, **kwargs):
        received.append(kwargs["max_sampling_batch_size"])

    monkeypatch.setattr(DirectPosterior, "sample", fake_sample)
    posterior = object.__new__(FilteredDirectPosterior)
    monkeypatch.setattr(posterior, "_x_else_default_x", lambda x: x, raising=False)
    monkeypatch.setattr(
        posterior, "_set_context_for_x_o", lambda x: None, raising=False
    )

    posterior.sample((1,), x=ones(1, 2))
    posterior.sample((1,), x=ones(1, 2), max_sampling_batch_size=7)

    assert received == [None, 7]


def test_filtered_direct_posterior_sets_context_for_its_x(monkeypatch):
    """`potential()` and `leakage_correction()` use the context of their own `x`."""
    events = []
    # Position of `x` in the arguments passed on to the parent.
    for method, x_position in (("potential", 1), ("leakage_correction", 0)):
        monkeypatch.setattr(
            DirectPosterior,
            method,
            lambda self, *args, m=method, i=x_position: events.append((m, args[i])),
        )
    posterior = object.__new__(FilteredDirectPosterior)
    monkeypatch.setattr(posterior, "_x_else_default_x", lambda x: x, raising=False)
    monkeypatch.setattr(
        posterior,
        "_set_context_for_x_o",
        lambda x: events.append(("context", x)),
        raising=False,
    )
    x_a, x_b = zeros(1, 2), ones(1, 2)

    posterior.potential(zeros(3, 2), x_a)
    posterior.potential(zeros(3, 2), x_b)
    posterior.leakage_correction(x_a)

    assert [(name, int(x.sum())) for name, x in events] == [
        ("context", 0),
        ("potential", 0),
        ("context", 2),
        ("potential", 2),
        ("context", 0),
        ("leakage_correction", 0),
    ]


@pytest.mark.parametrize("reject_outside_prior", [True, False])
def test_npe_a_batched_sample_log_prob_apply_proposal_correction(
    reject_outside_prior: bool,
):
    """The batched methods must use the proposal-corrected MoG for several x."""
    torch.manual_seed(0)
    prior = MultivariateNormal(zeros(2), eye(2))
    theta = prior.sample((200,))
    # The correction is analytical, so the estimator does not need training.
    estimator = posterior_nn("mdn")(theta, theta + 0.1 * torch.randn_like(theta))
    posterior = NPE_A_Posterior(
        estimator,
        prior,
        proposal_mog=MoG.from_gaussian(ones(2), 2 * eye(2)),
        prior_mog=MoG.from_gaussian(zeros(2), eye(2)),
    )
    x = torch.tensor([[0.0, 0.0], [1.0, -1.0], [-2.0, 0.5]])

    theta = prior.sample((5, 3))
    log_probs = posterior.log_prob_batched(theta, x)
    samples = posterior.sample_batched(
        (10_000,),
        x,
        show_progress_bars=False,
        reject_outside_prior=reject_outside_prior,
    )
    for i in range(3):
        expected = posterior.log_prob(theta[:, i], x=x[i])
        assert torch.allclose(log_probs[:, i], expected, atol=1e-5)

        reference = posterior.sample((10_000,), x=x[i], show_progress_bars=False)
        assert torch.allclose(samples[:, i].mean(0), reference.mean(0), atol=0.1)
        assert torch.allclose(samples[:, i].std(0), reference.std(0), atol=0.1)


def test_npe_a_matches_direct_posterior_with_unconstrained_transform():
    """Without a proposal correction, NPE-A must match DirectPosterior, also with
    `transform_to_unconstrained`."""
    torch.manual_seed(0)
    prior = BoxUniform(10 * ones(2), 20 * ones(2))
    theta = prior.sample((200,))
    estimator = posterior_nn(
        "mdn", z_score_theta="transform_to_unconstrained", x_dist=prior
    )(theta, theta + 0.1 * torch.randn_like(theta))
    direct = DirectPosterior(estimator, prior)
    npe_a = NPE_A_Posterior(estimator, prior)
    x = torch.tensor([[15.0, 15.0], [12.0, 18.0]])
    theta = prior.sample((5, 2))
    kwargs = {"show_progress_bars": False, "reject_outside_prior": False}

    assert torch.allclose(
        npe_a.log_prob_batched(theta, x, norm_posterior=False),
        direct.log_prob_batched(theta, x, norm_posterior=False),
        atol=1e-5,
    )
    assert torch.allclose(
        npe_a.log_prob(theta[:, 0], x=x[0], norm_posterior=False),
        direct.log_prob(theta[:, 0], x=x[0], norm_posterior=False),
        atol=1e-5,
    )
    assert prior.support.check(npe_a.sample((100,), x=x[0], **kwargs)).all()
    samples = npe_a.sample_batched((100,), x, **kwargs)
    assert prior.support.check(samples).all()


def test_npe_a_map_potential_and_conditional_apply_proposal_correction():
    """`potential()`, `map()` and `ConditionedMDN` must use the corrected MoG."""
    torch.manual_seed(0)
    prior = MultivariateNormal(zeros(2), 4 * eye(2))
    theta = prior.sample((500,))
    estimator = posterior_nn("mdn", num_components=1)(
        theta, theta + 0.5 * torch.randn_like(theta)
    )
    posterior = NPE_A_Posterior(
        estimator,
        prior,
        proposal_mog=MoG.from_gaussian(torch.tensor([1.0, -1.0]), 3 * eye(2)),
        prior_mog=MoG.from_gaussian(zeros(2), eye(2)),
    )
    x_o = torch.tensor([[0.5, 0.5]])
    posterior.set_default_x(x_o)

    theta = prior.sample((10,))
    assert torch.allclose(
        posterior.potential(theta),
        posterior.log_prob(theta, norm_posterior=False),
        atol=1e-5,
    )

    # With one component in the estimator and the proposal, the corrected posterior
    # is a Gaussian, so its mode is its mean.
    with torch.no_grad():
        corrected_mean = posterior.get_mog_params(x_o).means[0, 0]
        raw_mean = estimator.get_uncorrected_mog(x_o).means[0, 0]
    corrected_mode = estimator._inverse_transform_input(corrected_mean)
    raw_mode = estimator._inverse_transform_input(raw_mean)
    assert (corrected_mode - raw_mode).norm() > 0.1, "The correction must move it."
    map_ = posterior.map(num_iter=500, show_progress_bars=False)
    assert torch.allclose(map_[0], corrected_mode, atol=1e-2)

    # The conditional is proportional to the joint along the slice theta_1 = 1.
    conditioned = ConditionedMDN(
        posterior.posterior_estimator,
        x_o,
        condition=torch.tensor([[0.0, 1.0]]),
        dims_to_sample=[0],
    )
    theta_0 = torch.linspace(-3, 3, 7).unsqueeze(1)
    joint = posterior.log_prob(
        torch.cat([theta_0, ones(7, 1)], dim=1), norm_posterior=False
    )
    difference = conditioned.log_prob(theta_0) - joint
    assert torch.allclose(difference, difference[0], atol=1e-4)


def test_npe_a_posterior_pickled_before_wrapper_applies_correction():
    """Posteriors pickled by sbi 0.27 keep the correction MoGs on the posterior and an
    unwrapped estimator. Loading must restore the corrected density."""
    torch.manual_seed(0)
    prior = MultivariateNormal(zeros(2), eye(2))
    theta = prior.sample((200,))
    estimator = posterior_nn("mdn")(theta, theta + 0.1 * torch.randn_like(theta))
    proposal_mog = MoG.from_gaussian(ones(2), 2 * eye(2))
    prior_mog = MoG.from_gaussian(zeros(2), eye(2))
    corrected = NPE_A_Posterior(estimator, prior, proposal_mog, prior_mog)
    legacy = NPE_A_Posterior(estimator, prior)
    legacy._proposal_mog = proposal_mog
    legacy._prior_mog = prior_mog
    legacy._apply_correction = True
    x_o = torch.tensor([[0.5, -0.5]])
    legacy.set_default_x(x_o)
    uncorrected_map = legacy.map(num_iter=10, show_progress_bars=False)

    loaded = pickle.loads(pickle.dumps(legacy))

    theta = prior.sample((10,))
    assert torch.allclose(
        loaded.log_prob(theta, x=x_o, norm_posterior=False),
        corrected.log_prob(theta, x=x_o, norm_posterior=False),
    )
    assert torch.allclose(
        loaded.potential(theta, x=x_o), corrected.potential(theta, x=x_o)
    )
    assert not torch.allclose(
        loaded.map(num_iter=10, show_progress_bars=False), uncorrected_map
    )


@pytest.mark.mcmc
@pytest.mark.parametrize("snlre_method", [NRE_C])  # it's independent of the method
@pytest.mark.parametrize("x_o_batch_dim", (0, 1, 2))
@pytest.mark.parametrize("init_strategy", ["proposal", "resample"])
@pytest.mark.parametrize(
    "sample_shape",
    (
        (5,),  # less than num_chains
        (4, 2),  # 2D batch
        (15,),  # not divisible by num_chains
    ),
)
def test_batched_mcmc_sample_log_prob_with_different_x(
    snlre_method: type,
    x_o_batch_dim: bool,
    mcmc_params_fast: MCMCPosteriorParameters,
    init_strategy: str,
    sample_shape: torch.Size,
):
    num_dim = 2
    num_simulations = 100
    num_chains = 10

    prior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))
    simulator = diagonal_linear_gaussian

    inference = snlre_method(prior=prior)
    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    inference.append_simulations(theta, x).train(max_num_epochs=1)

    x_o = ones(num_dim) if x_o_batch_dim == 0 else ones(x_o_batch_dim, num_dim)

    posterior = inference.build_posterior(posterior_parameters=mcmc_params_fast)

    samples = posterior.sample_batched(
        sample_shape,
        x_o,
        init_strategy=init_strategy,
        num_chains=num_chains,
    )

    assert (
        samples.shape == (*sample_shape, x_o_batch_dim, num_dim)
        if x_o_batch_dim > 0
        else (*sample_shape, num_dim)
    ), "Sample shape wrong"

    # test only for 1 sample_shape case to avoid repeating this test.
    if x_o_batch_dim > 1 and sample_shape == (5,):
        assert samples.shape[1] == x_o_batch_dim, "Batch dimension wrong"
        inference = snlre_method(prior=prior)
        _ = inference.append_simulations(theta, x).train()
        posterior = inference.build_posterior(posterior_parameters=mcmc_params_fast)

        x_o = torch.stack([0.5 * ones(num_dim), -0.5 * ones(num_dim)], dim=0)
        # test with multiple chains to test whether correct chains are
        # concatenated.
        sample_shape = (1000,)  # use enough samples for accuracy comparison
        samples = posterior.sample_batched(
            sample_shape, x_o, num_chains=num_chains, warmup_steps=500
        )

        samples_separate1 = posterior.sample(
            sample_shape, x_o[0], num_chains=num_chains, warmup_steps=500
        )
        samples_separate2 = posterior.sample(
            sample_shape, x_o[1], num_chains=num_chains, warmup_steps=500
        )

        # Check if means are approx. same
        samples_m = torch.mean(samples, dim=0, dtype=torch.float32)
        samples_separate1_m = torch.mean(samples_separate1, dim=0, dtype=torch.float32)
        samples_separate2_m = torch.mean(samples_separate2, dim=0, dtype=torch.float32)
        samples_sep_m = torch.stack([samples_separate1_m, samples_separate2_m], dim=0)

        assert torch.allclose(samples_m, samples_sep_m, atol=0.2, rtol=0.2), (
            "Batched sampling is not consistent with separate sampling."
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    "vector_field_method", [NPSE, FMPE, Simformer, FlowMatchingSimformer]
)
@pytest.mark.parametrize("x_o_batch_dim", (0, 1, 2))
@pytest.mark.parametrize("sampling_method", ["sde", "ode"])
@pytest.mark.parametrize(
    "sample_shape",
    (
        (5,),  # less than num_chains
        (4, 2),  # 2D batch
    ),
)
def test_batched_score_sample_with_different_x(
    vector_field_method: type,
    x_o_batch_dim: bool,
    sampling_method: str,
    sample_shape: torch.Size,
):
    num_dim = 2
    num_simulations = 100

    prior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))
    simulator = diagonal_linear_gaussian

    vf_params = {}
    if vector_field_method in {NPSE, FMPE}:
        vf_params = {
            "prior": prior,
        }
    elif vector_field_method in {Simformer, FlowMatchingSimformer}:
        vf_params = {
            "posterior_latent_idx": [0],
            "posterior_observed_idx": [1],
        }

    inference = vector_field_method(**vf_params)
    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    if vector_field_method in {Simformer, FlowMatchingSimformer}:
        inputs = torch.stack([theta, x], dim=1)
        inference.append_simulations(inputs)
    else:
        inference.append_simulations(theta, x)

    inference.train(max_num_epochs=2)

    x_o = ones(num_dim) if x_o_batch_dim == 0 else ones(x_o_batch_dim, num_dim)

    posterior = inference.build_posterior(prior=prior, sample_with=sampling_method)

    samples = posterior.sample_batched(
        sample_shape,
        x_o,
    )

    assert (
        samples.shape == (*sample_shape, x_o_batch_dim, num_dim)
        if x_o_batch_dim > 0
        else (*sample_shape, num_dim)
    ), "Sample shape wrong"

    # test only for 1 sample_shape case to avoid repeating this test.
    if x_o_batch_dim > 1 and sample_shape == (5,):
        assert samples.shape[1] == x_o_batch_dim, "Batch dimension wrong"
        inference = vector_field_method(**vf_params)
        if vector_field_method in {Simformer, FlowMatchingSimformer}:
            inputs = torch.stack([theta, x], dim=1)
            inference.append_simulations(inputs)
        else:
            inference.append_simulations(theta, x)

        inference.train()
        posterior = inference.build_posterior(prior=prior, sample_with=sampling_method)

        x_o = torch.stack([0.5 * ones(num_dim), -0.5 * ones(num_dim)], dim=0)
        # test with multiple chains to test whether correct chains are
        # concatenated.
        sample_shape = torch.Size([1000])  # use enough samples for accuracy comparison
        samples = posterior.sample_batched(sample_shape, x_o)

        samples_separate1 = posterior.sample(sample_shape, x_o[0])
        samples_separate2 = posterior.sample(sample_shape, x_o[1])

        # Check if means are approx. same
        samples_m = torch.mean(samples, dim=0, dtype=torch.float32)
        samples_separate1_m = torch.mean(samples_separate1, dim=0, dtype=torch.float32)
        samples_separate2_m = torch.mean(samples_separate2, dim=0, dtype=torch.float32)
        samples_sep_m = torch.stack([samples_separate1_m, samples_separate2_m], dim=0)

        assert torch.allclose(samples_m, samples_sep_m, atol=0.2, rtol=0.2), (
            "Batched sampling is not consistent with separate sampling."
        )


@pytest.mark.slow
@pytest.mark.parametrize("vector_field_method", [NPSE, FMPE])
@pytest.mark.parametrize("x_o_batch_dim", (0, 1, 2))
@pytest.mark.parametrize("sampling_method", ["sde", "ode"])
@pytest.mark.parametrize(
    "sample_shape",
    (
        (5,),  # less than num_chains
        (4, 2),  # 2D batch
    ),
)
def test_batched_vector_field_sample_with_multidim_x(
    vector_field_method: type,
    x_o_batch_dim: bool,
    sampling_method: str,
    sample_shape: torch.Size,
):
    num_dim = 5
    num_simulations = 100

    prior = BoxUniform(low=torch.Tensor([-1.0]), high=torch.Tensor([1.0]))
    simulator, embedding_net = get_multidim_simulator_embedding(
        num_dim=num_dim, embedding_dim=10
    )

    flow_estimator = posterior_flow_nn(
        model='mlp',
        embedding_net=embedding_net,
    )

    inference = vector_field_method(prior=prior, vf_estimator=flow_estimator)
    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    inference.append_simulations(theta, x).train(max_num_epochs=2)

    x_o = (
        ones(num_dim, num_dim)
        if x_o_batch_dim == 0
        else ones(x_o_batch_dim, num_dim, num_dim)
    )

    posterior = inference.build_posterior(sample_with=sampling_method)

    samples = posterior.sample_batched(
        sample_shape,
        x_o,
    )
    assert (
        samples.shape == (*sample_shape, x_o_batch_dim, 1)
        if x_o_batch_dim > 0
        else (*sample_shape, 1)
    ), "Sample shape wrong"
    assert not torch.isnan(samples).any(), "Samples contain NaN values"
    assert not torch.isinf(samples).any(), "Samples contain Inf values"


@pytest.mark.slow
@pytest.mark.parametrize("density_estimator", ["mdn", "maf", "zuko_nsf"])
def test_batched_sampling_and_logprob_accuracy(density_estimator: str):
    """Test with two different observations and compare to sequential methods."""
    num_dim = 2
    num_simulations = 2000
    num_samples = 1000
    sample_shape = (num_samples,)
    xos = torch.stack((-1.0 * ones(num_dim), 1.0 * ones(num_dim)))
    num_xos = xos.shape[0]

    prior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)
    prior_mean = zeros(num_dim)
    prior_cov = eye(num_dim)
    prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    inference = NPE_C(
        prior=prior, show_progress_bars=False, density_estimator=density_estimator
    )
    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    posterior_estimator = inference.append_simulations(theta, x).train()

    posterior = DirectPosterior(posterior_estimator=posterior_estimator, prior=prior)

    samples_batched = get_posterior_samples_on_batch(
        xos, posterior, sample_shape, use_batched_sampling=True
    )
    log_probs_batched = posterior.log_prob_batched(samples_batched, xos)

    # check c2st for each xos
    for idx in range(0, num_xos):
        gt_posterior = true_posterior_linear_gaussian_mvn_prior(
            xos[idx], likelihood_shift, likelihood_cov, prior_mean, prior_cov
        )
        target_samples = gt_posterior.sample((num_samples,))
        check_c2st(
            target_samples,
            samples_batched[:, idx],
            alg=f"c2st-batch-vs-non-batch-{density_estimator}-x-idx{idx}",
        )

        target_log_probs = gt_posterior.log_prob(samples_batched[:, idx])
        log_probs = posterior.log_prob(samples_batched[:, idx], xos[idx])
        # float32 rounding differs between batch shapes, by up to about 1e-5.
        assert torch.allclose(log_probs, log_probs_batched[:, idx], atol=1e-4)
        assert torch.allclose(
            target_log_probs.exp(), log_probs.exp(), atol=0.4, rtol=0.4
        ), "Batched log probs are not consistent with non-batched log probs."


@pytest.mark.xfail(
    raises=TypeError,
    reason="Invalid density_estimator type passed to build_posterior",
)
def test_build_posterior_raises_with_invalid_estimator():
    def simulator(theta):
        return 1.0 + theta + torch.randn(theta.shape, device=theta.device) * 0.1

    num_dim = 3
    prior = BoxUniform(low=-2 * torch.ones(num_dim), high=2 * torch.ones(num_dim))
    theta = prior.sample((300,))
    x = simulator(theta)

    inference = NRE(prior=prior)
    inference.append_simulations(theta, x)

    inference.train(max_num_epochs=1)
    inference.build_posterior(density_estimator=nn.Module())


def get_multidim_simulator_embedding(num_dim: int = 5, embedding_dim: int = 10):
    """Returns a simulator producing 2D matrix observations and a CNN embedding net."""

    def simulator(theta):
        if theta.dim() == 1:
            theta = theta.unsqueeze(0)
        mean = torch.ones(num_dim, num_dim)
        mean = mean.unsqueeze(0).expand(theta.shape[0], -1, -1)

        # mean is a (num_dim x num_dim) matrix with all elements equal to theta
        mean = mean + theta.unsqueeze(-1)

        x = mean + 0.1 * torch.randn_like(mean)
        return x

    embedding_net = CNNEmbedding(
        input_shape=(num_dim, num_dim),
        in_channels=1,
        output_dim=embedding_dim,
        kernel_size=num_dim // 2 + 1,
    )

    return simulator, embedding_net


@pytest.mark.slow
@pytest.mark.parametrize("iid_batch_size", [1, 2, 5])
def test_posterior_based_potential_iid_log_prob(iid_batch_size: int):
    """Test IID log-prob computation for posterior-based potential."""

    num_dim = 2
    num_simulations = 5000
    num_posterior_samples = 500

    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)
    prior_mean = zeros(num_dim)
    prior_cov = eye(num_dim)
    prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)

    inference = NPE_C(prior=prior, show_progress_bars=False)
    theta = prior.sample((num_simulations,))
    x = linear_gaussian(theta, likelihood_shift, likelihood_cov)
    posterior_estimator = inference.append_simulations(theta, x).train()

    theta_o = zeros(num_dim)
    x_o = linear_gaussian(
        theta_o.repeat(iid_batch_size, 1),
        likelihood_shift=likelihood_shift,
        likelihood_cov=likelihood_cov,
    )

    true_posterior = true_posterior_linear_gaussian_mvn_prior(
        x_o, likelihood_shift, likelihood_cov, prior_mean, prior_cov
    )

    potential_fn, _ = posterior_estimator_based_potential(posterior_estimator, prior)
    potential_fn = potential_fn.bind(x_o, x_is_iid=True)

    posterior_samples = true_posterior.sample((num_posterior_samples,))
    approx_prob = potential_fn(posterior_samples, track_gradients=False)

    # The iid potential sum_i log q(theta|x_i) - (n-1) log p(theta) is unnormalized.
    # Build the same expression from the exact per-trial posteriors. By Bayes' rule
    # it equals the true iid log posterior plus sum_i log p(x_i) - log p(x_1..n),
    # the constant that the potential also carries, so no offset needs removing.
    reference = sum(
        true_posterior_linear_gaussian_mvn_prior(
            x_i, likelihood_shift, likelihood_cov, prior_mean, prior_cov
        ).log_prob(posterior_samples)
        for x_i in x_o
    ) - (iid_batch_size - 1) * prior.log_prob(posterior_samples)

    assert approx_prob.shape == reference.shape
    diff = torch.abs(reference - approx_prob)
    assert diff.mean() < max(0.5, 0.25 * iid_batch_size), (
        f"Mean log-prob diff {diff.mean():.4f} too large for "
        f"iid_batch_size={iid_batch_size}"
    )


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["log_prob", "log_prob_batched"])
def test_direct_posterior_log_prob_with_theta_on_cpu(method: str):
    """`theta` on the CPU is moved to the device of the posterior."""
    device = process_device("gpu")
    theta = torch.randn(100, 2)
    estimator = posterior_nn("mdn")(theta, theta).to(device)
    prior = BoxUniform(zeros(2, device=device), ones(2, device=device))
    posterior = DirectPosterior(estimator, prior, device=device)
    log_prob = getattr(posterior, method)
    x_o = ones(1, 2, device=device)

    log_prob_cpu_theta = log_prob(0.5 * ones(1, 2), x=x_o, norm_posterior=False)
    expected = log_prob(0.5 * ones(1, 2, device=device), x=x_o, norm_posterior=False)

    assert torch.equal(log_prob_cpu_theta, expected)


@pytest.mark.parametrize("method", ["log_prob", "log_prob_batched", "potential"])
def test_direct_posterior_takes_float64_theta(method: str):
    """A numpy grid scores like the same grid in float32, also on the prior bounds."""
    prior = BoxUniform(0.1 * ones(2), 0.7 * ones(2))
    theta = prior.sample((100,))
    posterior = DirectPosterior(posterior_nn("mdn")(theta, theta), prior)
    evaluate = getattr(posterior, method)
    grid = np.linspace([[0.1, 0.1]], [[0.7, 0.7]], 5)
    if method != "log_prob_batched":
        grid = grid[:, 0]

    log_prob = evaluate(grid, x=theta[:1])

    assert torch.isfinite(log_prob).all()
    expected = evaluate(torch.tensor(grid, dtype=torch.float32), x=theta[:1])
    assert torch.equal(log_prob, expected)


@pytest.mark.slow
@pytest.mark.parametrize("iid_batch_size", [2, 5])
def test_posterior_mcmc_iid_sampling(iid_batch_size: int, mcmc_params_fast):
    """Test that MCMC sampling with IID x produces correct posterior samples."""
    num_dim = 2
    num_simulations = 5000

    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)
    prior_mean = zeros(num_dim)
    prior_cov = eye(num_dim)
    prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)

    inference = NPE_C(prior=prior, show_progress_bars=False)
    theta = prior.sample((num_simulations,))
    x = linear_gaussian(theta, likelihood_shift, likelihood_cov)
    inference.append_simulations(theta, x).train()

    posterior = inference.build_posterior(
        sample_with="mcmc", posterior_parameters=mcmc_params_fast
    )

    theta_o = zeros(num_dim)
    x_o = linear_gaussian(
        theta_o.repeat(iid_batch_size, 1),
        likelihood_shift=likelihood_shift,
        likelihood_cov=likelihood_cov,
    )

    samples = posterior.sample((500,), x=x_o)

    true_posterior = true_posterior_linear_gaussian_mvn_prior(
        x_o, likelihood_shift, likelihood_cov, prior_mean, prior_cov
    )
    true_mean = true_posterior.mean

    # Check that the sample mean is close to the true posterior mean.
    sample_mean = samples.mean(dim=0)
    assert torch.allclose(sample_mean, true_mean, atol=0.5), (
        f"MCMC sample mean {sample_mean} too far from true mean {true_mean}"
    )


@pytest.fixture(scope="module")
def npe_for_iid_x():
    """NPE, trained briefly on a 2-D Gaussian with a box prior."""
    torch.manual_seed(0)
    prior = BoxUniform(-3 * ones(2), 3 * ones(2))
    theta = prior.sample((300,))
    x = theta + 0.3 * torch.randn_like(theta)
    trainer = NPE_C(prior=prior, show_progress_bars=False)
    trainer.append_simulations(theta, x).train(max_num_epochs=3)
    return prior, trainer


@pytest.fixture(scope="module")
def fmpe_for_iid_x(npe_for_iid_x):
    """FMPE, trained for one epoch on the simulations of `npe_for_iid_x`."""
    prior, npe = npe_for_iid_x
    theta, x, _ = npe.get_simulations()
    trainer = FMPE(prior=prior, show_progress_bars=False)
    trainer.append_simulations(theta, x).train(max_num_epochs=1)
    return prior, trainer


@pytest.mark.parametrize(
    "ensemble, method",
    [
        (None, "sample"),
        (None, "log_prob"),
        (None, "potential"),
        ("direct", "potential"),
        ("mixed", "sample"),
    ],
)
def test_direct_posterior_takes_one_observation(ensemble, method, npe_for_iid_x):
    """The direct posterior, and an ensemble with it, raise for several observations.

    A mixed ensemble raises before it draws components, also when the draw would only
    pick the posterior that combines observations.
    """
    _, trainer = npe_for_iid_x
    posterior = trainer.build_posterior(sample_with="direct")
    if ensemble == "direct":
        posterior = EnsemblePosterior([posterior, posterior])
    elif ensemble == "mixed":
        importance = trainer.build_posterior(sample_with="importance")
        # The draw never picks the direct posterior.
        posterior = EnsemblePosterior([posterior, importance], weights=[0.0, 1.0])
    x_o = zeros(3, 2)
    theta = zeros(4, 2)
    calls = {
        "sample": lambda: posterior.sample((5,), x=x_o, show_progress_bars=False),
        "log_prob": lambda: posterior.log_prob(theta, x=x_o),
        "potential": lambda: posterior.potential(theta, x=x_o),
    }
    with pytest.raises(ValueError, match="takes one observation, but x holds 3"):
        calls[method]()


@pytest.mark.parametrize("method", ["potential", "map", "log_prob"])
@pytest.mark.parametrize("estimator", ["npe", "fmpe"])
def test_ensemble_mixture_takes_one_observation(method, estimator, request):
    """The normalizing constants of rejection posteriors, and of vector field
    posteriors with several observations, would skew the weights of the mixture."""
    _, trainer = request.getfixturevalue(f"{estimator}_for_iid_x")
    component = (
        trainer.build_posterior(sample_with="rejection")
        if estimator == "npe"
        else trainer.build_posterior()
    )
    posterior = EnsemblePosterior([component, component])
    x_o = zeros(3, 2)
    calls = {
        "potential": lambda: posterior.potential(zeros(4, 2), x=x_o),
        "map": lambda: posterior.set_default_x(x_o).map(),
        "log_prob": lambda: posterior.log_prob(zeros(4, 2), x=x_o),
    }
    with pytest.raises(ValueError, match="not defined for 3 observation"):
        calls[method]()


def test_ensemble_raises_when_its_posteriors_use_different_observations(
    npe_for_iid_x,
):
    """Without an x of its own, the ensemble would mix posteriors of different
    observations."""
    _, trainer = npe_for_iid_x
    components = [trainer.build_posterior(sample_with="rejection") for _ in range(2)]
    components[0].set_default_x(zeros(1, 2))
    components[1].set_default_x(ones(1, 2))
    posterior = EnsemblePosterior(components)
    with pytest.raises(ValueError, match="do not all use the same observation"):
        posterior.sample((5,), show_progress_bars=False)
    with pytest.raises(ValueError, match="do not all use the same observation"):
        posterior.log_prob(zeros(4, 2))
    with pytest.raises(ValueError, match="do not all use the same observation"):
        posterior.potential(zeros(4, 2))
    with pytest.raises(ValueError, match="do not all use the same observation"):
        posterior.map(individually=True, num_iter=2)


@pytest.mark.parametrize(
    "sample_with, method", [("importance", "potential"), ("rejection", "log_prob")]
)
def test_posteriors_combine_several_observations_as_iid_trials(
    sample_with, method, npe_for_iid_x
):
    """Each theta is evaluated given all observations as iid trials, also with as many
    theta as observations, where main paired them. NPE posteriors warn."""
    prior, trainer = npe_for_iid_x
    posterior = trainer.build_posterior(sample_with=sample_with)
    x_o = torch.tensor([[0.0, 0.0], [0.5, -0.5], [1.0, 0.0]])
    theta = torch.tensor([[0.0, 0.0], [0.5, 0.5], [-0.5, 1.0]])
    # iid trials: the sum of single-observation potentials, prior counted once.
    singles = torch.stack([posterior.potential(theta, x=x_i) for x_i in x_o])
    expected = singles.sum(0) - 2 * prior.log_prob(theta)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = getattr(posterior, method)(theta, x=x_o)
    iid_warnings = [w for w in caught if "x holds 3 observations" in str(w.message)]
    assert len(iid_warnings) == 1
    assert torch.allclose(value, expected, atol=1e-4)


@pytest.mark.parametrize(
    "sample_with",
    [pytest.param("mcmc", marks=pytest.mark.mcmc), "rejection", "importance"],
)
def test_npe_posteriors_sample_and_map_with_iid_x(
    sample_with, npe_for_iid_x, mcmc_params_fast
):
    """sample() and map() combine several NPE observations as iid trials."""
    _, trainer = npe_for_iid_x
    if sample_with == "mcmc":
        posterior = trainer.build_posterior(posterior_parameters=mcmc_params_fast)
    else:
        posterior = trainer.build_posterior(sample_with=sample_with)
    posterior.set_default_x(zeros(2, 2))
    with pytest.warns(UserWarning, match="x holds 2 observations"):
        samples = posterior.sample((10,), show_progress_bars=False)
    theta_map = posterior.map(num_iter=10, num_init_samples=20, num_to_optimize=2)
    assert samples.shape == (10, 2)
    assert theta_map.shape == (1, 2)


def test_nan_padded_set_of_trials_is_one_observation_for_vi_and_ensembles():
    """With a permutation-invariant embedding, NaN entries pad a set of trials.
    VI trains and samples on such a set, and an ensemble whose posteriors share it
    uses it as their common observation."""
    torch.manual_seed(0)
    prior = BoxUniform(-2 * ones(2), 2 * ones(2))
    theta = prior.sample((200,))
    x = theta[:, None, :] + 0.3 * torch.randn(200, 5, 2)
    x[:100, 3:] = float("nan")
    embedding = PermutationInvariantEmbedding(
        FCEmbedding(input_dim=2, output_dim=4), trial_net_output_dim=4
    )
    trainer = NPE_C(
        prior, density_estimator=posterior_nn("mdn", embedding_net=embedding)
    )
    trainer.append_simulations(theta, x, exclude_invalid_x=False).train(
        max_num_epochs=1
    )
    x_o = x[0]

    vi = trainer.build_posterior(sample_with="vi")
    vi.train(x=x_o, max_num_iters=2, quality_control=False, show_progress_bar=False)
    assert vi.sample((3,), x=x_o).shape == (3, 2)

    ensemble = EnsemblePosterior([
        trainer.build_posterior().set_default_x(x_o) for _ in range(2)
    ])
    assert ensemble.sample((3,), show_progress_bars=False).shape == (3, 2)
