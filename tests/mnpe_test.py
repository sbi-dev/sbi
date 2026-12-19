# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import inspect

import pytest
import torch
from torch import nn
from torch.distributions import Bernoulli, Normal

from sbi.inference import MNPE, NPE_C
from sbi.inference.posteriors.rejection_posterior import RejectionPosterior
from sbi.inference.posteriors.vi_posterior import VIPosterior
from sbi.neural_nets import MixedConfig, posterior_nn
from sbi.neural_nets.embedding_nets import FCEmbedding
from sbi.neural_nets.estimators.mixed_density_estimator import _VectorFieldDensity
from sbi.neural_nets.net_builders.vector_field_nets import (
    FlowMatchingConfig,
    VEScoreConfig,
)
from sbi.utils import BoxUniform
from sbi.utils.metrics import check_c2st
from sbi.utils.torchutils import process_device
from sbi.utils.user_input_checks_utils import MultipleIndependent


# toy simulator for continuous data with mixed parameters
def mixed_simulator(theta, sigma2=0.1):
    """Simulator for continuous data with mixed parameters.
    Returns x~N(mu_z, tau^2)"""
    device = theta.device

    if isinstance(sigma2, float):
        sigma2 = torch.tensor(sigma2, device=device)

    mu = theta[:, :2]
    z = theta[:, -1]
    # Select mu based on z
    mu_z = torch.where(z == 0, mu[:, 0], mu[:, 1])
    # Sample from N(mu_z, sigma2)
    x = Normal(loc=mu_z, scale=torch.sqrt(sigma2)).rsample()
    return x.reshape(-1, 1).to(device)


@pytest.mark.gpu
@pytest.mark.parametrize("device", [pytest.param("gpu")])
def test_mnpe_on_device(
    device,
    num_simulations: int = 100,
):
    """Test MNPE API on device (CPU/GPU)."""
    num_samples = 10
    device = process_device(device)

    prior = MultipleIndependent(
        [
            BoxUniform(low=-torch.ones(2), high=torch.ones(2)),  # continuous
            Bernoulli(probs=0.8 * torch.ones(1)),  # discrete (Bernoulli)
        ],
        device=device,
    )
    theta = prior.sample((num_simulations,))
    x = mixed_simulator(theta).to(device)

    theta_true = prior.sample((1,))
    x_o = mixed_simulator(theta_true).to(device)

    trainer = MNPE(prior=prior, device=device)
    trainer.append_simulations(theta, x).train(max_num_epochs=1)

    # Test sampling on device
    posterior = trainer.build_posterior()
    samples = posterior.sample(
        sample_shape=(num_samples,),
        x=x_o,
        show_progress_bars=False,
    )
    assert samples.shape == (num_samples, 3)


def test_mnpe_indices(
    num_simulations: int = 100,
    dim_x: int = 50,
    discrete_low: int = 10,
    discrete_high: int = 20,
    dim_theta_discrete: int = 2,
    dim_theta_continuous: int = 2,
    num_samples: int = 10,
):
    """Test MNPE API with indices not at zero."""
    num_sim = num_simulations + 1  # plus one because of test point

    discrete_theta = torch.randint(
        low=discrete_low, high=discrete_high, size=(num_sim, dim_theta_discrete)
    )
    continuous_theta = torch.randn((num_sim, dim_theta_continuous))
    theta_all = torch.cat([continuous_theta, discrete_theta], dim=1)
    x_all = torch.randn((num_sim, dim_x))

    theta = theta_all[:-1]
    x = x_all[:-1]
    x_o = x_all[-1]

    net_builder = posterior_nn("mnpe")
    inference = MNPE(density_estimator=net_builder)
    inference.append_simulations(theta, x).train(max_num_epochs=1)

    # Test sampling on device
    posterior = inference.build_posterior()
    samples = posterior.sample(
        sample_shape=(num_samples,),
        x=x_o,
        show_progress_bars=False,
    )
    assert samples.shape == (num_samples, dim_theta_continuous + dim_theta_discrete)
    # check if discrete theta samples are in the correct range
    assert samples[:, dim_theta_continuous:].max() <= discrete_high
    assert samples[:, dim_theta_continuous:].min() >= discrete_low


@pytest.mark.parametrize(
    "continuous",
    (None, FlowMatchingConfig(), VEScoreConfig()),
    ids=("nsf", "flow_matching", "ve_score"),
)
def test_batched_sampling(continuous, num_simulations: int = 100):
    """Test MNPE API with batched sampling."""
    batch_size = 5
    num_samples = 10

    # Generate data with mixed parameter types
    theta_true = torch.cat(
        (
            torch.rand(batch_size, 2),
            torch.bernoulli(0.8 * torch.ones(batch_size, 1)),
        ),
        dim=1,
    )
    x_o = mixed_simulator(theta_true)  # This will return batch_size observations

    prior = MultipleIndependent(
        [
            BoxUniform(low=-torch.ones(2), high=torch.ones(2)),  # continuous
            Bernoulli(probs=0.8 * torch.ones(1)),  # discrete (Bernoulli)
        ],
    )
    theta = prior.sample((num_simulations,))
    x = mixed_simulator(theta)

    config = MixedConfig() if continuous is None else MixedConfig(continuous=continuous)
    trainer = MNPE(prior=prior, density_estimator=config)
    trainer.append_simulations(theta, x).train(max_num_epochs=1)

    # Test batched sampling
    posterior = trainer.build_posterior()
    samples = posterior.sample_batched(
        sample_shape=(num_samples,),
        x=x_o,
        show_progress_bars=False,
    )
    print(samples.shape)
    assert samples.shape == (num_samples, batch_size, 3)


@pytest.mark.parametrize("flow_model", ("mdn", "nsf", "zuko_nsf"))
@pytest.mark.parametrize("z_score_x", ("independent", "none"))
@pytest.mark.parametrize("embedding_net", (torch.nn.Identity(), FCEmbedding(1, 1)))
@pytest.mark.parametrize("dropout_probability", (0.0, 0.5))
def test_mnpe_api(
    flow_model: str,
    z_score_x: str,
    embedding_net: nn.Module,
    dropout_probability: float,
):
    """Test MNPE API."""

    # Generate data
    num_simulations = 100
    theta_true = torch.tensor([[-0.5, 0.5, 1.0]])
    x_o = mixed_simulator(theta_true)

    # Train and infer
    prior = MultipleIndependent([
        BoxUniform(-torch.ones(2), torch.ones(2)),  # continuous
        Bernoulli(probs=0.8 * torch.ones(1)),  # discrete (Bernoulli)
    ])
    theta = prior.sample((num_simulations,))
    x = mixed_simulator(theta)

    # Build estimator manually
    # x_embedding = FCEmbedding(1, 1)  # simple embedding net, 1 continuous parameter
    density_estimator = posterior_nn(
        model="mnpe",
        flow_model=flow_model,
        z_score_x=z_score_x,
        embedding_net=embedding_net,
        log_transform_x=False,
        dropout_probability=dropout_probability,
    )
    trainer = MNPE(density_estimator=density_estimator)
    trainer.append_simulations(theta, x).train(max_num_epochs=1)

    # Test different samplers
    posterior = trainer.build_posterior(prior=prior)
    posterior.set_default_x(x_o)
    if isinstance(posterior, VIPosterior):
        posterior.train().sample((1,))
    elif isinstance(posterior, RejectionPosterior):
        posterior.sample((1,))
    else:
        posterior.sample((1,))


def test_later_round_with_vector_field_raises_and_keeps_trained_net():
    prior = MultipleIndependent(
        [
            BoxUniform(low=-torch.ones(2), high=torch.ones(2)),
            Bernoulli(probs=0.8 * torch.ones(1)),
        ],
    )
    theta = prior.sample((50,))
    trainer = MNPE(
        prior=prior, density_estimator=MixedConfig(continuous=FlowMatchingConfig())
    )
    trained = trainer.append_simulations(theta, mixed_simulator(theta)).train(
        max_num_epochs=1
    )
    posterior = trainer.build_posterior().set_default_x(mixed_simulator(theta[:1]))
    trainer.append_simulations(theta, mixed_simulator(theta), proposal=posterior)

    with pytest.raises(NotImplementedError, match="force_first_round_loss"):
        trainer.train(max_num_epochs=1, retrain_from_scratch=True)
    assert trainer._neural_net is trained


def test_mnpe_train_signature_matches_npe_c():
    """MNPE.train exposes every NPE_C.train argument with the same default. The
    arguments MNPE lacked before are keyword-only, so positional calls such as
    `train(64)` keep their meaning."""
    mnpe_params = inspect.signature(MNPE.train).parameters
    npe_c_params = inspect.signature(NPE_C.train).parameters
    assert {name: p.default for name, p in mnpe_params.items()} == {
        name: p.default for name, p in npe_c_params.items()
    }

    keyword_only = {
        "num_atoms",
        "calibration_kernel",
        "force_first_round_loss",
        "use_combined_loss",
    }
    assert {
        name for name, p in mnpe_params.items() if p.kind == p.KEYWORD_ONLY
    } == keyword_only
    positional = [name for name, p in mnpe_params.items() if name not in keyword_only]
    assert positional == [name for name in npe_c_params if name not in keyword_only]


def reference_posterior_mog(tau2, sigma2, mu_0, mu_1, x_o, q, num_posterior_samples):
    """Reference posterior for a mixture of two Gaussians.
    Args:
        tau2: prior variance of mu0, mu1
        sigma2: variance of x
        mu_0: prior mean of mu0
        mu_1: prior mean of mu1
        x_o: observation
        q: probability of z=1
        num_posterior_samples: number of samples from the posterior
    """
    prior_mu0 = Normal(loc=mu_0, scale=torch.sqrt(tau2))
    prior_mu1 = Normal(loc=mu_1, scale=torch.sqrt(tau2))

    s2 = tau2 + sigma2

    ###### Posterior of z ######
    normal_0 = Normal(loc=mu_0, scale=torch.sqrt(s2))
    normal_1 = Normal(loc=mu_1, scale=torch.sqrt(s2))
    likelihood_0 = normal_0.log_prob(x_o).exp()  # p(x|z=0)
    likelihood_1 = normal_1.log_prob(x_o).exp()  # p(x|z=1)
    numerator = q * likelihood_1
    denominator = numerator + (1 - q) * likelihood_0
    bernoulli_probs = numerator / denominator
    posterior_z_ref = Bernoulli(probs=bernoulli_probs)
    posterior_z_ref_samples = posterior_z_ref.sample((num_posterior_samples,))
    posterior_z_ref_samples = posterior_z_ref_samples.reshape(-1, 1)

    ###### Posterior of mu ######
    # posterior std
    tau2_ref = (1 / tau2 + 1 / sigma2).pow(-1)
    # posterior mean
    mu_0_ref = tau2_ref * (mu_0 / tau2 + x_o / sigma2)
    mu_1_ref = tau2_ref * (mu_1 / tau2 + x_o / sigma2)
    # posterior distribution
    posterior_mu0_ref = Normal(loc=mu_0_ref, scale=torch.sqrt(tau2_ref))
    posterior_mu1_ref = Normal(loc=mu_1_ref, scale=torch.sqrt(tau2_ref))

    # Create binary mask from z samples (True where z=0, False where z=1)
    z_mask = (posterior_z_ref_samples == 0).flatten()

    # Create empty tensor for results
    posterior_ref_samples = torch.zeros(num_posterior_samples, 3)

    # Sample and populate directly without broadcasting issues
    posterior_ref_samples[:, 2] = posterior_z_ref_samples.flatten()

    # For mu0 column: use posterior_mu0_ref when z=0, prior_mu0 when z=1
    posterior_ref_samples[z_mask, 0] = posterior_mu0_ref.sample((
        z_mask.sum(),
    )).flatten()
    posterior_ref_samples[~z_mask, 0] = prior_mu0.sample(((~z_mask).sum(),)).flatten()

    # For mu1 column: use prior_mu1 when z=0, posterior_mu1_ref when z=1
    posterior_ref_samples[z_mask, 1] = prior_mu1.sample((z_mask.sum(),)).flatten()
    posterior_ref_samples[~z_mask, 1] = posterior_mu1_ref.sample((
        (~z_mask).sum(),
    )).flatten()

    return posterior_ref_samples


@pytest.mark.slow
@pytest.mark.parametrize(
    "continuous",
    (None, FlowMatchingConfig(), VEScoreConfig()),
    ids=("nsf", "flow_matching", "ve_score"),
)
def test_mnpe_accuracy(continuous):
    """Test MNPE accuracy, with a density or a vector field continuous part."""
    num_simulations = 1000
    num_posterior_samples = 1000

    # Prior
    mu_0 = torch.tensor([-1.0])
    mu_1 = torch.tensor([1.0])
    tau2 = torch.tensor([0.1])
    prior_mu0 = Normal(loc=mu_0, scale=torch.sqrt(tau2))
    prior_mu1 = Normal(loc=mu_1, scale=torch.sqrt(tau2))

    q = torch.tensor(0.8)
    prior_z = Bernoulli(probs=q * torch.ones(1))

    prior = MultipleIndependent(
        [prior_mu0, prior_mu1, prior_z],
    )

    # Simulator
    sigma2 = torch.tensor(0.1)

    # observation
    theta_o = prior.sample((1,))
    x_o = mixed_simulator(theta_o, sigma2)

    # Reference posterior
    posterior_ref_samples = reference_posterior_mog(
        tau2, sigma2, mu_0, mu_1, x_o, q, num_posterior_samples
    )

    # MNPE
    theta = prior.sample((num_simulations,))
    x = mixed_simulator(theta, sigma2)

    config = MixedConfig() if continuous is None else MixedConfig(continuous=continuous)
    trainer = MNPE(density_estimator=config)
    trainer.append_simulations(theta, x).train()

    posterior_mnpe = trainer.build_posterior(prior=prior)
    posterior_mnpe.set_default_x(x_o)

    posterior_mnpe_samples = posterior_mnpe.sample((num_posterior_samples,))

    # Check C2ST
    check_c2st(
        posterior_mnpe_samples,
        posterior_ref_samples,
        alg="MNPE",
    )
    # C2ST misses a wrong width, so also check the discrete marginal and the
    # spread of the mean that the more likely class makes active.
    z, z_ref = posterior_mnpe_samples[:, 2], posterior_ref_samples[:, 2]
    assert abs(z.mean() - z_ref.mean()) < 0.05
    k = int(z_ref.mean() > 0.5)
    std = posterior_mnpe_samples[z == k, k].std()
    std_ref = posterior_ref_samples[z_ref == k, k].std()
    assert 0.8 < std / std_ref < 1.25


@pytest.mark.parametrize("log_transform_x", (False, True))
def test_mixed_loss_is_negative_log_prob_for_density_continuous_part(
    log_transform_x,
):
    """With a density estimator as continuous part, the loss stays the negative
    joint log probability, including the log-transform's Jacobian."""
    theta = torch.cat(
        (torch.rand(50, 2) + 0.1, torch.randint(0, 2, (50, 1)).float()), dim=1
    )
    x = torch.randn(50, 3)
    estimator = MixedConfig(log_transform_x=log_transform_x).build(theta, x)
    estimator.eval()

    loss = estimator.loss(theta, x)
    log_prob = estimator.log_prob(theta.unsqueeze(0), x)[0]
    assert torch.allclose(loss, -log_prob, atol=1e-5)


class _ZeroVectorField(nn.Module):
    """Network part of a vector field estimator that always outputs zero. The
    output stays in the input's graph, which the ODE's exact trace needs."""

    def forward(self, input, condition, time):
        return 0.0 * input


@pytest.mark.parametrize("config", ("gaussian_baseline", "compose_standardization"))
def test_vector_field_density_matches_closed_form_gaussian(config):
    """The ODE density and samples of the mixed continuous part match a Gaussian.

    With a zero network, the Gaussian baseline velocity moves the base N(0, 1) to
    N(mean_0, std_0^2); with composed standardization the flow is the identity in
    standardized coordinates, so the original coordinates are
    N(compose_shift, compose_scale^2).
    """
    theta = 3.0 + 2.0 * torch.randn(500, 2)
    condition = torch.randn(500, 3)
    estimator = FlowMatchingConfig(**{config: True}).build(theta, condition)
    estimator.net = _ZeroVectorField()
    if config == "gaussian_baseline":
        loc, scale = estimator.mean_0, estimator.std_0
    else:
        loc = estimator.from_z(torch.zeros(1, 2))[0]
        scale = estimator.from_z(torch.ones(1, 2))[0] - loc
    expected = Normal(loc.reshape(2), scale.reshape(2))
    density = _VectorFieldDensity(estimator)

    inputs = expected.sample((20, 4))
    log_probs = density.log_prob(inputs, condition[:4])
    assert log_probs.shape == (20, 4)
    assert torch.allclose(log_probs, expected.log_prob(inputs).sum(-1), atol=1e-3)

    samples = density.sample((2000,), condition[:3])
    assert samples.shape == (2000, 3, 2)
    assert torch.allclose(samples.mean((0, 1)), expected.mean, atol=0.1)
    assert torch.allclose(samples.std((0, 1)), expected.stddev, rtol=0.05)


def test_mnpe_rejects_unconstrained_transform_with_log_transform():
    """The log-transform would hide the support of `x_dist` from the transform."""
    with pytest.raises(ValueError, match="log_transform_x"):
        posterior_nn(
            "mnpe",
            z_score_theta="transform_to_unconstrained",
            x_dist=BoxUniform(0.5 * torch.ones(2), torch.ones(2)),
            log_transform_x=True,
        )


def test_mnpe_rejects_x_dist_of_the_full_mixed_prior():
    """`x_dist` must cover only the continuous parameters, not the full prior."""
    prior = MultipleIndependent([
        BoxUniform(-torch.ones(2), torch.ones(2)),
        Bernoulli(probs=0.8 * torch.ones(1)),
    ])
    theta = prior.sample((20,))
    density_estimator = posterior_nn(
        "mnpe", z_score_theta="transform_to_unconstrained", x_dist=prior
    )
    trainer = MNPE(density_estimator=density_estimator)
    with pytest.raises(ValueError, match="continuous columns"):
        trainer.append_simulations(theta, mixed_simulator(theta)).train(
            max_num_epochs=1
        )
