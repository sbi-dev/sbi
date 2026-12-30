# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import pyro.distributions as pyro_dist
import pytest
import torch
from pyro.distributions.transforms import LowerCholeskyAffine
from torch.distributions import (
    AbsTransform,
    AffineTransform,
    Beta,
    Categorical,
    Dirichlet,
    Distribution,
    ExpTransform,
    Exponential,
    Gamma,
    HalfNormal,
    Independent,
    LKJCholesky,
    LogNormal,
    MixtureSameFamily,
    Normal,
    Pareto,
    Poisson,
    SigmoidTransform,
    TransformedDistribution,
    Uniform,
    Weibull,
    biject_to,
)

from sbi.inference import NPE_C
from sbi.utils import BoxUniform, MultipleIndependent, RestrictedPrior
from sbi.utils.sbiutils import (
    log_prob_within_support,
    mcmc_transform,
    within_support,
)
from sbi.utils.user_input_checks import check_prior, process_prior

inf = float("inf")


def _shifted(base: Distribution, loc: float, scale: float = 1.0) -> Distribution:
    return TransformedDistribution(base, AffineTransform(loc, scale))


class _CustomUniform:
    """A custom prior on [0, 1]^2 that declares no support."""

    def __init__(self):
        self.dist = BoxUniform(torch.zeros(2), torch.ones(2))

    def sample(self, sample_shape=torch.Size()):
        return self.dist.sample(sample_shape)

    def log_prob(self, value):
        return self.dist.log_prob(value)


def _custom_prior(**bounds) -> Distribution:
    with pytest.warns(UserWarning):
        return process_prior(
            _CustomUniform(), custom_prior_wrapper_kwargs=bounds or None
        )[0]


# name: (builder, a theta inside the support, a theta outside of it)
PRIORS = {
    "box_uniform": (
        lambda: BoxUniform(torch.zeros(2), torch.ones(2)),
        [0.5, 0.5],
        [-3.0, 0.5],
    ),
    "exponential": (
        lambda: Independent(Exponential(torch.ones(2)), 1),
        [1.0, 1.0],
        [-3.0, 1.0],
    ),
    "gamma": (
        lambda: Independent(Gamma(2 * torch.ones(2), torch.ones(2)), 1),
        [1.0, 1.0],
        [-3.0, 1.0],
    ),
    "log_normal": (
        lambda: Independent(LogNormal(torch.zeros(2), torch.ones(2)), 1),
        [1.0, 1.0],
        [-3.0, 1.0],
    ),
    "beta": (
        lambda: Independent(Beta(2 * torch.ones(2), 2 * torch.ones(2)), 1),
        [0.5, 0.5],
        [-3.0, 0.5],
    ),
    "pareto": (
        lambda: Independent(Pareto(torch.ones(2), 2 * torch.ones(2)), 1),
        [2.0, 2.0],
        [0.5, 2.0],
    ),
    "weibull": (
        lambda: Independent(Weibull(torch.ones(2), 1.5 * torch.ones(2)), 1),
        [1.0, 1.0],
        [-3.0, 1.0],
    ),
    "half_normal": (
        lambda: Independent(HalfNormal(torch.ones(2)), 1),
        [1.0, 1.0],
        [-3.0, 1.0],
    ),
    "shifted_exponential": (
        lambda: Independent(_shifted(Exponential(torch.ones(2)), 2.0), 1),
        [3.0, 3.0],
        [1.0, 3.0],
    ),
    "scaled_beta": (
        lambda: Independent(
            _shifted(Beta(2 * torch.ones(2), 2 * torch.ones(2)), 10.0, 10.0), 1
        ),
        [15.0, 15.0],
        [25.0, 15.0],
    ),
    "exp_then_shift_of_normal": (
        lambda: TransformedDistribution(
            Independent(Normal(torch.zeros(2), torch.ones(2)), 1),
            [ExpTransform(), AffineTransform(2.0, 1.0)],
        ),
        [3.0, 3.0],
        [1.0, 3.0],
    ),
    "sigmoid_then_scale_of_normal": (
        lambda: TransformedDistribution(
            Independent(Normal(torch.zeros(2), torch.ones(2)), 1),
            [SigmoidTransform(), AffineTransform(-5.0, 10.0)],
        ),
        [0.0, 0.0],
        [10.0, 0.0],
    ),
    "exp_of_uniform": (
        lambda: TransformedDistribution(
            BoxUniform(torch.zeros(2), torch.ones(2)), [ExpTransform()]
        ),
        [1.5, 2.0],
        [5.0, 2.0],
    ),
    "uniform_mixture_with_shared_bounds": (
        lambda: MixtureSameFamily(
            Categorical(torch.ones(2)),
            Independent(Uniform(torch.zeros(2, 2), torch.ones(2, 2)), 1),
        ),
        [0.5, 0.5],
        [2.0, 0.5],
    ),
    "pyro_transformed": (
        lambda: pyro_dist.TransformedDistribution(
            pyro_dist.Exponential(torch.ones(2)).to_event(1),
            [AffineTransform(2.0, 1.0)],
        ),
        [3.0, 3.0],
        [1.0, 3.0],
    ),
    "restricted_shifted_exponential": (
        lambda: RestrictedPrior(
            Independent(_shifted(Exponential(torch.ones(2)), 2.0), 1),
            lambda theta: theta[:, 0] < 1000.0,
            sample_with="rejection",
        ),
        [3.0, 3.0],
        [1.0, 3.0],
    ),
    "uniform_mixture_per_parameter": (
        lambda: Independent(
            MixtureSameFamily(
                Categorical(torch.ones(2, 2)),
                Uniform(
                    torch.tensor([[0.0, 0.0], [5.0, 5.0]]),
                    torch.tensor([[1.0, 1.0], [6.0, 6.0]]),
                ),
            ),
            1,
        ),
        [0.5, 5.5],
        [0.5, 0.5],
    ),
    "shifted_poisson": (
        lambda: Independent(_shifted(Poisson(3 * torch.ones(2)), 1.0), 1),
        [1.0, 2.0],
        [0.0, 2.0],
    ),
    "shifted_gamma_and_categorical": (
        lambda: MultipleIndependent([
            _shifted(Gamma(2 * torch.ones(1), torch.ones(1)), 1.0),
            Independent(Categorical(probs=torch.ones(1, 3) / 3), 1),
        ]),
        [2.0, 1.0],
        [0.5, 1.0],
    ),
    "multiple_independent": (
        lambda: MultipleIndependent([
            _shifted(Exponential(torch.ones(1)), 2.0),
            Beta(2 * torch.ones(1), 2 * torch.ones(1)),
        ]),
        [3.0, 0.5],
        [1.0, 0.5],
    ),
    "log_normal_mixture": (
        lambda: MixtureSameFamily(
            Categorical(torch.ones(2)),
            Independent(LogNormal(torch.zeros(2, 2), torch.ones(2, 2)), 1),
        ),
        [1.0, 1.0],
        [-3.0, 1.0],
    ),
    "categorical": (
        lambda: Independent(Categorical(probs=torch.ones(1, 2) / 2), 1),
        [1.0],
        [2.0],
    ),
    "restricted": (
        lambda: RestrictedPrior(
            Independent(Exponential(torch.ones(2)), 1),
            lambda theta: theta[:, 0] < 2,
            sample_with="rejection",
        ),
        [1.0, 1.0],
        [-3.0, 1.0],
    ),
    "restricted_accepted_outside_base": (
        lambda: RestrictedPrior(
            Independent(Exponential(torch.ones(2)), 1),
            lambda theta: torch.ones(theta.shape[0], dtype=torch.bool),
            sample_with="rejection",
        ),
        [1.0, 1.0],
        [-3.0, 1.0],
    ),
    "custom_with_bounds": (
        lambda: _custom_prior(lower_bound=torch.zeros(2), upper_bound=torch.ones(2)),
        [0.5, 0.5],
        [2.0, 0.5],
    ),
    "custom_without_bounds": (lambda: _custom_prior(), [0.5, 0.5], [2.0, 0.5]),
}


@pytest.fixture(params=[True, False], ids=["validation_on", "validation_off"])
def torch_validation(request):
    """Run a test with PyTorch's global argument validation on and off."""
    default = Distribution._validate_args
    Distribution.set_default_validate_args(request.param)
    yield request.param
    Distribution.set_default_validate_args(default)


@pytest.mark.parametrize("name", PRIORS)
def test_prior_is_evaluated_within_its_support_only(name, torch_validation):
    build, inside, outside = PRIORS[name]
    prior = build()
    check_prior(prior)
    theta = torch.tensor([inside, outside], requires_grad=True)

    assert within_support(prior, theta).tolist() == [True, False]

    log_probs = log_prob_within_support(prior, theta)
    assert log_probs.shape == (2,)
    assert torch.isfinite(log_probs[0])
    assert log_probs[1] == float("-inf")
    if log_probs.requires_grad:
        (gradient,) = torch.autograd.grad(log_probs[0], theta)
        assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("name", PRIORS)
def test_support_keeps_the_batch_shape(name):
    build, inside, outside = PRIORS[name]
    prior = build()
    theta = torch.tensor([inside, outside])
    dim = theta.shape[-1]

    assert within_support(prior, theta[0]).shape == ()
    nested = theta.repeat(3, 1).reshape(3, 2, dim)
    assert within_support(prior, nested).tolist() == [[True, False]] * 3
    assert log_prob_within_support(prior, nested).shape == (3, 2)
    assert within_support(prior, theta[:0]).shape == (0,)
    assert log_prob_within_support(prior, theta[:0]).shape == (0,)


@pytest.mark.parametrize(
    "name",
    [
        "box_uniform",
        "exponential",
        "gamma",
        "log_normal",
        "beta",
        "pareto",
        "weibull",
        "half_normal",
        "shifted_exponential",
        "scaled_beta",
        "exp_then_shift_of_normal",
        "sigmoid_then_scale_of_normal",
        "exp_of_uniform",
        "uniform_mixture_with_shared_bounds",
        "pyro_transformed",
        "restricted_shifted_exponential",
        "uniform_mixture_per_parameter",
        "multiple_independent",
        "log_normal_mixture",
    ],
)
def test_mcmc_transform_maps_onto_the_support(name):
    """The space that MCMC and VI move in is the one the support check accepts."""
    prior = PRIORS[name][0]()
    transform = mcmc_transform(prior)
    unconstrained = torch.linspace(-4.0, 4.0, 9).unsqueeze(-1).expand(-1, 2)

    theta = transform.inv(unconstrained)

    assert within_support(prior, theta).all()
    assert torch.allclose(transform(theta), unconstrained, atol=1e-3)


@pytest.mark.parametrize(
    "name",
    [
        "half_normal",
        "pareto",
        "weibull",
        "log_normal",
    ],
)
def test_torch_transformed_families_keep_their_declared_support(name):
    """PyTorch builds these as `TransformedDistribution`, with a correct support."""
    build, inside, outside = PRIORS[name]
    prior = build()
    theta = torch.cat([prior.sample((20,)), torch.tensor([inside, outside])])
    unconstrained = torch.linspace(-3.0, 3.0, 7).unsqueeze(-1).expand(-1, 2)

    assert torch.equal(within_support(prior, theta), prior.support.check(theta))
    assert torch.allclose(
        mcmc_transform(prior).inv(unconstrained),
        biject_to(prior.support)(unconstrained),
    )


@pytest.mark.parametrize(
    "build, match",
    [
        (
            lambda: MixtureSameFamily(
                Categorical(torch.ones(2)),
                Independent(
                    Uniform(torch.tensor([[0.0], [2.0]]), torch.tensor([[1.0], [3.0]])),
                    1,
                ),
            ),
            "depends on the parameters of its components",
        ),
        (
            lambda: MixtureSameFamily(
                Categorical(torch.ones(2)),
                Independent(
                    TransformedDistribution(
                        Exponential(torch.ones(2, 1)),
                        AffineTransform(torch.tensor([[0.0], [2.0]]), 1.0),
                    ),
                    1,
                ),
            ),
            "mixture of `TransformedDistribution` components",
        ),
        (lambda: Dirichlet(torch.ones(3)), "does not support a Dirichlet prior"),
        (
            lambda: MultipleIndependent([
                Dirichlet(torch.ones(3)),
                Exponential(torch.ones(1)),
            ]),
            "does not support a Dirichlet prior",
        ),
        (
            lambda: Independent(
                Gamma(-2 * torch.ones(2), torch.ones(2), validate_args=False), 1
            ),
            "parameter `concentration` of the Gamma prior",
        ),
        (
            lambda: BoxUniform(torch.ones(2), torch.zeros(2)),
            "parameter `low` of the Uniform prior",
        ),
        (
            lambda: Independent(
                MixtureSameFamily(
                    Categorical(torch.ones(2, 2)),
                    Uniform(
                        torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
                        torch.tensor([[1.0, 2.0], [1.0, 2.0]]),
                    ),
                ),
                1,
            ),
            "depends on the parameters of its components",
        ),
        (lambda: LKJCholesky(2, 1.0), "event shape"),
        (
            lambda: TransformedDistribution(
                Independent(Normal(torch.zeros(2), torch.ones(2)), 1), AbsTransform()
            ),
            "AbsTransform is not invertible",
        ),
        (
            lambda: TransformedDistribution(
                BoxUniform(torch.zeros(2), torch.ones(2)),
                LowerCholeskyAffine(torch.zeros(2), torch.eye(2)),
            ),
            "does not act on each parameter separately",
        ),
    ],
    ids=[
        "uniform_mixture",
        "shifted_mixture",
        "dirichlet",
        "dirichlet_in_joint",
        "negative_concentration",
        "swapped_bounds",
        "uniform_mixture_per_parameter",
        "matrix_valued",
        "transform_not_invertible",
        "transform_mixes_parameters",
    ],
)
def test_check_prior_rejects_priors_without_a_usable_support(build, match):
    with pytest.raises(ValueError, match=match):
        check_prior(build())


def test_process_prior_leaves_the_validation_of_the_prior_untouched():
    prior = Independent(
        Exponential(torch.ones(2), validate_args=True), 1, validate_args=True
    )
    process_prior(prior)
    assert prior._validate_args and prior.base_dist._validate_args


def test_process_prior_names_the_reason_for_rejecting_a_prior(torch_validation):
    """Not PyTorch's error from evaluating the prior at its own samples."""
    prior = MixtureSameFamily(
        Categorical(torch.ones(2)),
        Independent(
            Uniform(torch.tensor([[0.0], [2.0]]), torch.tensor([[1.0], [3.0]])), 1
        ),
    )
    with pytest.raises(ValueError, match="depends on the parameters of its"):
        process_prior(prior)


@pytest.mark.filterwarnings("ignore:.*lie outside of the prior's own support")
def test_prior_with_samples_rounded_onto_the_boundary_is_accepted(torch_validation):
    # About one in 200 float32 samples of this prior underflows to 0.
    prior = Independent(Weibull(torch.ones(2), 0.05 * torch.ones(2)), 1)

    prior = process_prior(prior)[0]
    check_prior(prior)


def test_check_prior_keeps_the_global_random_state():
    prior = BoxUniform(torch.zeros(2), torch.ones(2))
    torch.manual_seed(0)
    expected = torch.rand(1)

    torch.manual_seed(0)
    check_prior(prior)

    assert torch.equal(torch.rand(1), expected)


def test_integer_parameters_outside_of_the_support_get_minus_inf():
    prior = Independent(Exponential(torch.ones(1)), 1)

    log_probs = log_prob_within_support(prior, torch.tensor([[3], [-1]]))

    assert log_probs.tolist() == [-3.0, float("-inf")]


def test_scalar_distribution_gets_one_answer_per_draw():
    prior = Exponential(torch.tensor(1.0))
    draws = torch.tensor([1.0, -1.0, 2.0])

    assert within_support(prior, draws).tolist() == [True, False, True]
    assert log_prob_within_support(prior, draws).tolist() == [-1.0, -inf, -2.0]
    assert within_support(prior, draws.unsqueeze(-1)).shape == (3,)


def test_atomic_loss_rejects_parameters_outside_of_the_prior(torch_validation):
    prior = Independent(Exponential(torch.ones(2)), 1)
    theta = prior.sample((100,))
    trainer = NPE_C(prior=prior)
    trainer.append_simulations(theta, theta).train(max_num_epochs=1)
    proposal = trainer.build_posterior().set_default_x(theta[:1])
    theta_outside = theta - 1.0
    trainer.append_simulations(theta_outside, theta_outside, proposal=proposal)

    with pytest.raises(ValueError, match="outside of the support of the prior"):
        trainer.train(max_num_epochs=1)


@pytest.mark.parametrize("name", ["shifted_poisson", "shifted_gamma_and_categorical"])
def test_prior_with_a_discrete_parameter_is_accepted(name):
    """It has no map to an unconstrained space, so MCMC z-scores it."""
    prior = PRIORS[name][0]()

    check_prior(prior)
    transform = mcmc_transform(prior)

    theta = prior.sample((5,))
    assert torch.allclose(transform.inv(transform(theta)), theta, atol=1e-3)


def test_process_prior_checks_the_bounds_of_a_custom_prior():
    bounds = dict(lower_bound=5 * torch.ones(2), upper_bound=9 * torch.ones(2))

    with pytest.raises(ValueError, match="outside of the prior's own support"):
        process_prior(_CustomUniform(), custom_prior_wrapper_kwargs=bounds)


def test_process_prior_names_an_invalid_parameter():
    prior = Independent(Normal(torch.zeros(2), -torch.ones(2), validate_args=False), 1)

    with pytest.raises(ValueError, match="parameter `scale` of the Normal prior"):
        process_prior(prior)
