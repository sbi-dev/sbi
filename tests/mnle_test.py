# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from dataclasses import asdict
from typing import Union

import pytest
import torch
from pyro.distributions import InverseGamma
from torch import Tensor
from torch.distributions import (
    Beta,
    Binomial,
    Distribution,
    Exponential,
    Gamma,
    Independent,
    MultivariateNormal,
)

from sbi.inference import MNLE, MCMCPosterior
from sbi.inference.posteriors.posterior_parameters import MCMCPosteriorParameters
from sbi.inference.posteriors.rejection_posterior import RejectionPosterior
from sbi.inference.posteriors.vi_posterior import VIPosterior
from sbi.inference.potentials.base_potential import BasePotential
from sbi.inference.potentials.likelihood_based_potential import (
    _log_likelihood_over_iid_trials_and_local_theta,
    likelihood_estimator_based_potential,
)
from sbi.neural_nets import FlowMatchingConfig, MixedConfig, likelihood_nn
from sbi.neural_nets.embedding_nets import FCEmbedding
from sbi.neural_nets.net_builders import build_mnle
from sbi.utils import BoxUniform, mcmc_transform
from sbi.utils.metrics import check_c2st
from sbi.utils.sbiutils import seed_all_backends
from sbi.utils.torchutils import atleast_2d, process_device
from sbi.utils.user_input_checks import process_prior
from sbi.utils.user_input_checks_utils import MultipleIndependent
from tests.mini_sbibm.mixed_data import MixedData, mixed_simulator
from tests.test_utils import skip_if_mps_op_unsupported


def mixed_simulator_with_conditions(
    theta_and_condition: Tensor, last_idx_parameters: int = 3
) -> Tensor:
    """Simulator for mixed data with experimental conditions."""
    # simulate with experiment conditions
    theta = theta_and_condition[:, :last_idx_parameters]
    condition = theta_and_condition[:, last_idx_parameters:]
    return mixed_simulator(theta, condition)


@pytest.fixture(scope="module")
def mnle_prior():
    """Gamma-Beta prior for MNLE tests."""
    return MixedData().get_prior()


@pytest.fixture(
    scope="module",
    params=[
        pytest.param("nsf", id="nsf"),
        pytest.param("zuko_nsf", id="zuko_nsf"),
    ],
)
def mnle_trained_accurate(request, mnle_prior):
    """MNLE trained with many simulations, parametrized by flow model."""
    seed_all_backends(1)
    flow_model = request.param
    theta = mnle_prior.sample((4000,))
    x = mixed_simulator(theta, stimulus_condition=1.0)
    density_estimator = likelihood_nn(
        model="mnle", flow_model=flow_model, log_transform_x=True
    )
    trainer = MNLE(mnle_prior, density_estimator=density_estimator)
    trainer.append_simulations(theta, x).train(training_batch_size=200)
    return trainer


def test_mnle_rejects_vector_field_continuous_part():
    with pytest.raises(ValueError, match="flow or score matching"):
        MNLE(density_estimator=MixedConfig(continuous=FlowMatchingConfig()))


@pytest.mark.mcmc
@pytest.mark.gpu
def test_mnle_on_device(mcmc_params_fast: MCMCPosteriorParameters):
    """Test MNLE API on device."""
    device = process_device("gpu")
    skip_if_mps_op_unsupported(device, "aten::binomial")
    # Its own prior: `.to()` moves a prior in place, and the module-scoped
    # `mnle_prior` is shared with the cpu tests.
    prior = MixedData().get_prior()
    prior.to(device)
    theta = prior.sample((100,))
    x = mixed_simulator(theta)

    trainer = MNLE(prior=prior, device=device)
    trainer.append_simulations(theta, x.to(device)).train(max_num_epochs=10)

    posterior = trainer.build_posterior(posterior_parameters=mcmc_params_fast)
    posterior.sample((1,), x=x[0].to(device))


@pytest.mark.parametrize(
    "sampler", (pytest.param("mcmc", marks=pytest.mark.mcmc), "rejection", "vi")
)
@pytest.mark.parametrize("flow_model", ("mdn", "nsf", "zuko_nsf"))
@pytest.mark.parametrize("z_score_theta", ("independent", "none"))
def test_mnle_api(
    mnle_prior,
    flow_model: str,
    sampler,
    mcmc_params_fast: MCMCPosteriorParameters,
    z_score_theta: str,
):
    """Test MNLE API."""
    num_simulations = 1000
    theta = mnle_prior.sample((num_simulations,))
    x = mixed_simulator(theta)
    x_o = x[0]
    # Build estimator manually.
    theta_embedding = FCEmbedding(2, 2)  # simple embedding net
    density_estimator = likelihood_nn(
        model="mnle",
        flow_model=flow_model,
        z_score_theta=z_score_theta,
        embedding_net=theta_embedding,
    )
    trainer = MNLE(density_estimator=density_estimator)
    trainer.append_simulations(theta, x).train(max_num_epochs=2)

    # Test different samplers.
    posterior = trainer.build_posterior(prior=mnle_prior, sample_with=sampler)
    posterior.set_default_x(x_o)
    if isinstance(posterior, VIPosterior):
        posterior.train().sample((1,))
    elif isinstance(posterior, RejectionPosterior):
        posterior.sample((1,))
    elif isinstance(posterior, MCMCPosterior):
        mcmc_params_fast = mcmc_params_fast.with_param(
            init_strategy="proposal", method="hmc_pyro"
        )
        posterior.sample(
            (1,),
            **asdict(mcmc_params_fast),
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    "sampler", (pytest.param("mcmc", marks=pytest.mark.mcmc), "rejection", "vi")
)
@pytest.mark.parametrize("num_trials", [5, 10])
def test_mnle_accuracy_with_different_samplers_and_trials(
    mnle_prior,
    mnle_trained_accurate,
    sampler,
    num_trials: int,
    mcmc_params_accurate: MCMCPosteriorParameters,
):
    """Test MNLE c2st accuracy for different samplers and number of trials."""
    num_samples = 1000

    theta_o = mnle_prior.sample((1,))
    x_o = mixed_simulator(theta_o.repeat(num_trials, 1))

    # True posterior samples
    transform = mcmc_transform(mnle_prior)
    true_posterior_samples = MCMCPosterior(
        BinomialGammaPotential(mnle_prior),
        theta_transform=transform,
        proposal=mnle_prior,
        **asdict(mcmc_params_accurate),
    ).sample((num_samples,), x=atleast_2d(x_o), show_progress_bars=False)

    posterior = mnle_trained_accurate.build_posterior(
        prior=mnle_prior,
        sample_with=sampler,
        posterior_parameters=mcmc_params_accurate if sampler == "mcmc" else None,
    )
    posterior.set_default_x(x_o)
    if sampler == "vi":
        posterior.train()

    mnle_posterior_samples = posterior.sample(
        sample_shape=(num_samples,),
        show_progress_bars=True,
        **asdict(mcmc_params_accurate) if sampler == "mcmc" else {},
    )

    check_c2st(
        mnle_posterior_samples,
        true_posterior_samples,
        alg=f"MNLE with {sampler}",
    )


class BinomialGammaPotential(BasePotential):
    """Binomial-Gamma potential for mixed data."""

    def __init__(
        self,
        prior: Distribution,
        concentration_scaling: Union[Tensor, float] = 1.0,
        device="cpu",
    ):
        super().__init__(prior, device=device)
        # A float, or one value per trial of the bound `x_o`.
        self.concentration_scaling = concentration_scaling

    def __call__(self, theta: Tensor, track_gradients: bool = True) -> Tensor:
        theta = atleast_2d(theta)

        with torch.set_grad_enabled(track_gradients):
            iid_ll = self.iid_likelihood(theta)

        return iid_ll + self.prior.log_prob(theta)

    def iid_likelihood(self, theta: Tensor) -> Tensor:
        batch_size = theta.shape[0]
        num_trials = self.x_o.shape[0]
        concentration_scaling = self.concentration_scaling
        if isinstance(concentration_scaling, Tensor):
            assert concentration_scaling.shape[0] == num_trials
            # Match the convention (batch_size, num_trials, *event_shape).
            concentration_scaling = concentration_scaling.reshape(1, num_trials, -1)
        theta = theta.reshape(batch_size, 1, -1)
        # We assume the InverseGamma to be in the first position of theta.
        # And potentially multiple Binomials in the rest.
        beta, rhos = theta[:, :, :1], theta[:, :, 1:]

        # evaluate vectorized across batch of thetas.
        logprob_choices = (
            torch.stack(
                [
                    Binomial(probs=rhos[:, :, rho_idx]).log_prob(
                        self.x_o[:, 1 + rho_idx]
                    )
                    for rho_idx in range(rhos.shape[-1])
                ],
            )
            .transpose(0, 1)
            .transpose(1, 2)
        )

        logprob_rts = InverseGamma(
            concentration=concentration_scaling * torch.ones_like(beta), rate=beta
        ).log_prob(self.x_o[:, :1].reshape(1, num_trials, -1))

        # sum across parameter dimensions.
        joint_likelihood = torch.sum(logprob_choices, dim=-1) + logprob_rts.squeeze()

        assert joint_likelihood.shape == torch.Size([theta.shape[0], self.x_o.shape[0]])
        assert joint_likelihood.isfinite().all()
        return joint_likelihood.sum(1)


@pytest.mark.slow
@pytest.mark.mcmc
def test_mnle_with_experimental_conditions(
    mcmc_params_accurate: MCMCPosteriorParameters,
):
    """Test MNLE c2st accuracy when conditioned on a subset of the parameters, e.g.,
    experimental conditions.

    MNLE is trained on a simulator with 3D parameter space. After training, the
    categorical parameter is set to a fixed value (conditioned posterior), and the
    accuracy of the conditioned posterior is tested against the true posterior.
    """
    num_simulations = 10000
    num_samples = 1000
    mcmc_params_accurate = mcmc_params_accurate.with_param(num_chains=100)

    proposal = MultipleIndependent(
        [
            Gamma(torch.tensor([1.0]), torch.tensor([0.5])),
            Beta(torch.tensor([2.0]), torch.tensor([2.0])),
            BoxUniform(torch.tensor([0.5]), torch.tensor([1.5])),
        ],
        validate_args=False,
    )

    theta = proposal.sample((num_simulations,))
    last_idx_parameters = 2
    x = mixed_simulator_with_conditions(theta, last_idx_parameters)
    assert x.shape == (num_simulations, last_idx_parameters)

    num_trials = 10
    theta_and_condition = proposal.sample((num_trials,))
    # use only a single parameter (iid trials)
    theta_o = theta_and_condition[:1, :last_idx_parameters].repeat(num_trials, 1)
    # but different conditions
    condition_o = theta_and_condition[:, last_idx_parameters:]
    theta_and_conditions_o = torch.cat((theta_o, condition_o), dim=1)

    x_o = mixed_simulator_with_conditions(theta_and_conditions_o, last_idx_parameters)

    mcmc_params_accurate = mcmc_params_accurate.with_param(init_strategy="proposal")

    # Get True posterior.
    prior = MultipleIndependent(
        [
            Gamma(torch.tensor([1.0]), torch.tensor([1.0])),
            Beta(torch.tensor([2.0]), torch.tensor([2.0])),
        ],
        validate_args=False,
    )
    prior_transform = mcmc_transform(prior)
    true_posterior_samples = MCMCPosterior(
        BinomialGammaPotential(prior, concentration_scaling=condition_o),
        theta_transform=prior_transform,
        proposal=prior,
        **asdict(mcmc_params_accurate),
    ).sample((num_samples,), x=x_o)

    # MNLE
    estimator_fun = likelihood_nn(model="mnle", log_transform_x=True)
    trainer = MNLE(proposal, estimator_fun)
    estimator = trainer.append_simulations(theta, x).train()

    potential_fn, _ = likelihood_estimator_based_potential(estimator, proposal)
    # The reference prior differs from the proposal used for training.
    conditioned_potential_fn = potential_fn.bind(x_o).condition_on_theta(
        condition_o,
        dims_global_theta=[_ for _ in range(last_idx_parameters)],
        prior=prior,
    )

    # test theta with sample shape.
    conditioned_potential_fn(prior.sample((10,)).unsqueeze(0))

    cond_samples = MCMCPosterior(
        potential_fn=conditioned_potential_fn,
        theta_transform=prior_transform,
        proposal=prior,
        **asdict(mcmc_params_accurate),
    ).sample((num_samples,), x=x_o)

    check_c2st(
        cond_samples,
        true_posterior_samples,
        alg=f"MNLE trained with {num_simulations} simulations",
    )


@pytest.mark.parametrize("num_thetas", [1, 10])
@pytest.mark.parametrize("num_trials", [1, 5])
@pytest.mark.parametrize(
    "num_xs",
    [
        1,
        pytest.param(
            2,
            marks=pytest.mark.xfail(
                reason="Batched x not supported for iid trials.",
                raises=NotImplementedError,
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "num_conditions",
    [
        1,
        pytest.param(
            2,
            marks=pytest.mark.xfail(
                reason="Batched theta_condition is not supported",
            ),
        ),
    ],
)
def test_log_likelihood_over_local_iid_theta(
    num_thetas, num_trials, num_xs, num_conditions
):
    """Test log likelihood over iid conditions using MNLE.

    Args:
        num_thetas: batch of theta to condition on.
        num_trials: number of i.i.d. trials in x
        num_xs: batch of x, e.g., different subjects in a study.
        num_conditions: number of batches of conditions, e.g., different conditions
            for each x (not implemented yet).
    """

    # train mnle on mixed data
    trainer = MNLE()
    proposal = MultipleIndependent(
        [
            Gamma(torch.tensor([1.0]), torch.tensor([0.5])),
            Beta(torch.tensor([2.0]), torch.tensor([2.0])),
            Beta(
                torch.tensor([2.0]), torch.tensor([2.0])
            ),  # tests discrete dims > 1 works
            BoxUniform(torch.tensor([0.0]), torch.tensor([1.0])),
        ],
        validate_args=False,
    )

    num_simulations = 100
    idx_of_cond = 3
    theta = proposal.sample((num_simulations,))
    x = mixed_simulator_with_conditions(theta, idx_of_cond)
    estimator = trainer.append_simulations(theta, x).train(max_num_epochs=1)

    # condition on multiple conditions
    theta_o = proposal.sample((num_xs,))[:, :idx_of_cond]

    x_o = torch.zeros(num_trials, num_xs, idx_of_cond)
    condition_o = proposal.sample((
        num_conditions,
        num_trials,
    ))[..., idx_of_cond:].reshape(num_trials, 1)
    for i in range(num_xs):
        # simulate with same iid theta but different conditions
        x_o[:, i, :] = mixed_simulator(theta_o[i].repeat(num_trials, 1), condition_o)

    # batched conditioning
    theta = proposal.sample((num_thetas,))[:, :idx_of_cond]
    # x_o has shape (iid, batch, *event)
    # condition_o has shape (iid, num_conditions)
    ll_batched = _log_likelihood_over_iid_trials_and_local_theta(
        x_o, theta, condition_o, list(range(idx_of_cond)), estimator
    )

    # looped conditioning
    ll_single = []
    for i in range(num_trials):
        theta_and_condition = torch.cat(
            (theta, condition_o[i].repeat(num_thetas, 1)), dim=1
        )
        x_i = x_o[i].reshape(num_xs, 1, -1).repeat(1, num_thetas, 1)
        ll_single.append(estimator.log_prob(input=x_i, condition=theta_and_condition))
    ll_single = (
        torch.stack(ll_single).sum(0).squeeze(0)
    )  # sum over trials, squeeze x batch.

    assert ll_batched.shape == torch.Size([num_thetas])
    assert ll_batched.shape == ll_single.shape
    assert torch.allclose(ll_batched, ll_single, atol=1e-5)


@pytest.fixture(scope="module")
def mnle_with_conditions():
    """MNLE trained on (beta, rho, condition), and iid data with varying conditions."""
    proposal = MultipleIndependent(
        [
            Gamma(torch.tensor([1.0]), torch.tensor([0.5])),
            Beta(torch.tensor([2.0]), torch.tensor([2.0])),
            BoxUniform(torch.tensor([0.5]), torch.tensor([1.5])),
        ],
        validate_args=False,
    )
    theta = proposal.sample((100,))
    x = mixed_simulator_with_conditions(theta, last_idx_parameters=2)
    estimator = MNLE().append_simulations(theta, x).train(max_num_epochs=1)
    theta_o = proposal.sample((5,))
    x_o = mixed_simulator_with_conditions(theta_o, last_idx_parameters=2)
    return proposal, estimator, theta_o, x_o


@pytest.mark.parametrize(
    "case",
    [
        "marginal",
        "box_uniform_marginal",
        "processed_one_dim_marginal",
        "prior_argument",
        "one_dim_prior_argument",
    ],
)
def test_conditioned_potential_adds_prior_of_global_theta(mnle_with_conditions, case):
    """The conditioned potential adds the log prior of the sampled parameters."""
    proposal, estimator, theta_o, x_o = mnle_with_conditions
    gamma, beta, condition = proposal.dists
    box = BoxUniform(torch.zeros(3), 50 * torch.ones(3))
    gamma_1 = Gamma(torch.tensor([1.0]), torch.tensor([1.0]))
    if case == "marginal":
        potential_prior, prior, dims = proposal, None, [0, 1]
        expected_prior = MultipleIndependent([gamma, beta])
    elif case == "box_uniform_marginal":
        potential_prior, prior, dims = box, None, [0, 1]
        expected_prior = BoxUniform(box.low[:2], box.high[:2])
    elif case == "processed_one_dim_marginal":
        # process_prior wraps components to return one log prob per theta.
        potential_prior, _, _ = process_prior([gamma, beta, condition])
        prior, dims = None, [0]
        expected_prior = Independent(gamma, 1)
    elif case == "prior_argument":
        potential_prior, dims = proposal, [0, 1]
        prior = expected_prior = MultipleIndependent([gamma_1, beta])
    else:
        potential_prior, prior, dims = proposal, gamma_1, [0]
        expected_prior = Independent(gamma_1, 1)

    potential_fn, _ = likelihood_estimator_based_potential(estimator, potential_prior)
    local_dims = [dim for dim in range(3) if dim not in dims]
    conditioned_potential_fn = potential_fn.bind(x_o).condition_on_theta(
        theta_o[:, local_dims], dims, prior=prior
    )

    global_theta = proposal.sample((10,))[:, dims]
    log_likelihood = _log_likelihood_over_iid_trials_and_local_theta(
        x_o.unsqueeze(1), global_theta, theta_o[:, local_dims], dims, estimator
    )
    assert torch.allclose(
        conditioned_potential_fn(global_theta),
        log_likelihood + expected_prior.log_prob(global_theta),
    )


def test_conditioned_potential_is_minus_inf_outside_prior_support(
    mnle_with_conditions,
):
    """The conditioned potential respects the support of the global prior (#2395)."""
    proposal, estimator, theta_o, x_o = mnle_with_conditions
    potential_fn, _ = likelihood_estimator_based_potential(estimator, proposal)
    prior, *_ = process_prior(Independent(Exponential(torch.ones(1)), 1))
    conditioned_potential_fn = potential_fn.bind(x_o).condition_on_theta(
        theta_o[:, 1:], [0], prior=prior
    )

    potential = conditioned_potential_fn(torch.tensor([[0.5], [-3.0]]))
    assert torch.isfinite(potential[0])
    assert potential[1] == -torch.inf


def test_conditioned_potential_without_marginal_prior_raises(mnle_with_conditions):
    """A prior without a marginal over the sampled parameters needs `prior`."""
    _, estimator, theta_o, x_o = mnle_with_conditions
    potential_fn, _ = likelihood_estimator_based_potential(
        estimator, MultivariateNormal(torch.zeros(3), torch.eye(3))
    )
    with pytest.raises(ValueError, match="Pass `prior`"):
        potential_fn.condition_on_theta(theta_o[:, 2:], [0, 1])


@pytest.mark.parametrize("dims_global_theta", [[1], [0, 2], [1, 2], [1, 0]])
def test_conditioned_potential_non_prefix_dims_global_theta(
    mnle_with_conditions, dims_global_theta
):
    """condition_on_theta works and places columns right for non-prefix global dims."""
    proposal, estimator, theta_o, x_o = mnle_with_conditions
    # A prior that depends on the column order.
    num_global = len(dims_global_theta)
    prior = MultivariateNormal(torch.arange(num_global).float(), torch.eye(num_global))

    potential_fn, _ = likelihood_estimator_based_potential(estimator, proposal)
    local_dims = [d for d in range(3) if d not in dims_global_theta]
    local_theta = theta_o[:, local_dims]
    conditioned_potential_fn = potential_fn.bind(x_o).condition_on_theta(
        local_theta, dims_global_theta, prior=prior
    )

    global_theta = proposal.sample((6,))[:, dims_global_theta]
    actual = conditioned_potential_fn(global_theta)

    # Reference: assemble full theta with global/local in their true column positions
    # and sum estimator.log_prob over iid trials.
    num_trials = x_o.shape[0]
    num_thetas = global_theta.shape[0]
    ll_ref = torch.zeros(num_thetas)
    for i in range(num_trials):
        full_theta = torch.empty((num_thetas, 3), dtype=global_theta.dtype)
        full_theta[:, dims_global_theta] = global_theta
        full_theta[:, local_dims] = local_theta[i].expand(num_thetas, -1)
        x_i = x_o[i].reshape(1, 1, -1).expand(1, num_thetas, -1)
        ll_ref += estimator.log_prob(input=x_i, condition=full_theta).squeeze(0)

    expected = ll_ref + prior.log_prob(global_theta)
    assert torch.allclose(actual, expected, atol=1e-5)


@pytest.mark.parametrize(
    "x",
    (
        torch.randint(0, 3, (20, 1)).float(),
        torch.randn(20, 1),
        torch.cat([torch.randint(0, 3, (20, 1)).float(), torch.randn(20, 1)], 1),
    ),
    ids=("discrete", "continuous", "discrete_first"),
)
def test_mnle_rejects_x_without_continuous_then_discrete_columns(x):
    """Test that x without continuous columns followed by discrete ones raises a
    clear error, not one during training."""
    with pytest.raises(ValueError, match="at least one continuous column"):
        build_mnle(x, torch.randn(20, 2))
