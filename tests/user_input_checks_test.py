# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import logging
from typing import Callable, Tuple

import numpy as np
import pytest
import torch
from torch import Tensor, eye, nn, ones, zeros
from torch.distributions import (
    Bernoulli,
    Beta,
    Categorical,
    Distribution,
    Exponential,
    Gamma,
    Independent,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    Pareto,
    Uniform,
)
from torch.testing import assert_close

from sbi.analysis import conditional_potential
from sbi.inference import FMPE, NLE_A, NPE_A, NPE_C, NPSE, NRE_B, simulate_for_sbi
from sbi.inference.posteriors import EnsemblePosterior
from sbi.inference.posteriors.direct_posterior import DirectPosterior
from sbi.inference.posteriors.mcmc_posterior import MCMCPosterior
from sbi.inference.posteriors.npe_a_posterior import NPE_A_Posterior
from sbi.inference.posteriors.vector_field_posterior import VectorFieldPosterior
from sbi.inference.potentials.posterior_based_potential import (
    posterior_estimator_based_potential,
)
from sbi.inference.potentials.ratio_based_potential import (
    ratio_estimator_based_potential,
)
from sbi.neural_nets import (
    classifier_nn,
    posterior_flow_nn,
    posterior_nn,
    posterior_score_nn,
)
from sbi.neural_nets.embedding_nets import (
    FCEmbedding,
    PermutationInvariantEmbedding,
)
from sbi.neural_nets.estimators.mixture_density_estimator import (
    MultivariateGaussianMDN,
)
from sbi.neural_nets.estimators.mog import MoG
from sbi.neural_nets.net_builders import build_categoricalmassestimator
from sbi.neural_nets.net_builders.flow import build_zuko_unconditional_flow
from sbi.simulators import linear_gaussian
from sbi.simulators.linear_gaussian import diagonal_linear_gaussian
from sbi.utils import mcmc_transform, within_support
from sbi.utils.conditional_density_utils import RestrictedPriorForConditional
from sbi.utils.sbiutils import Standardize, nan_tolerant_input_net
from sbi.utils.torchutils import BoxUniform
from sbi.utils.user_input_checks import (
    check_sbi_inputs,
    process_prior,
    process_simulator,
    process_x,
    validate_theta_and_x,
)
from sbi.utils.user_input_checks_utils import (
    CustomPriorWrapper,
    MultipleIndependent,
    OneDimPriorWrapper,
    PytorchReturnTypeWrapper,
    move_distribution_to_device,
)


class UserNumpyUniform:
    """User defined numpy uniform prior.

    Used for testing to mimic a user-defined prior with valid .sample and .log_prob
    methods.
    """

    def __init__(self, lower: Tensor, upper: Tensor, return_numpy: bool = False):
        self.lower = lower
        self.upper = upper
        self.dist = BoxUniform(lower, upper)
        self.return_numpy = return_numpy

    def sample(self, sample_shape=torch.Size([])):
        samples = self.dist.sample(sample_shape)
        return samples.numpy() if self.return_numpy else samples

    def log_prob(self, values):
        if self.return_numpy:
            values = torch.as_tensor(values)
        log_probs = self.dist.log_prob(values)
        return log_probs.numpy() if self.return_numpy else log_probs


def linear_gaussian_no_batch(theta):
    """Identity simulator throwing assertion error when called on a batch."""
    assert theta.ndim == 1, "can't handle batches."
    return MultivariateNormal(theta, eye(theta.numel())).sample()


def numpy_linear_gaussian(theta):
    """Linear Gaussian simulator wrapped to get and return numpy."""
    return diagonal_linear_gaussian(torch.as_tensor(theta, dtype=torch.float32)).numpy()


def list_simulator(theta):
    return list(theta)


def matrix_simulator(theta):
    """Return a 2-by-2 matrix."""
    assert theta.numel() == 4
    return theta.reshape(1, 2, 2)


# Set default tensor locally to reach tensors in fixtures.
torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize(
    "wrapper, prior, kwargs",
    (
        (
            CustomPriorWrapper,
            UserNumpyUniform(zeros(3), ones(3), return_numpy=True),
            dict(lower_bound=zeros(3), upper_bound=ones(3)),
        ),
        (
            PytorchReturnTypeWrapper,
            BoxUniform(zeros(3, dtype=torch.float64), ones(3, dtype=torch.float64)),
            dict(),
        ),
        (
            OneDimPriorWrapper,
            Exponential(torch.tensor([3.0])),
            dict(),
        ),
        (
            OneDimPriorWrapper,
            Exponential(torch.tensor([3.0])),
            dict(validate_args=True),
        ),
    ),
)
def test_prior_wrappers(wrapper, prior, kwargs):
    """Test prior wrappers to pytorch distributions."""
    prior = wrapper(prior, **kwargs)

    # use 2 here to test for minimal case >1
    batch_size = 2
    theta = prior.sample((batch_size,))
    assert isinstance(theta, Tensor)
    assert theta.shape[0] == batch_size

    # Test log prob on batch of thetas.
    log_probs = prior.log_prob(theta)
    assert isinstance(log_probs, Tensor)
    assert log_probs.shape[0] == batch_size

    # Test return type
    assert prior.sample().dtype == torch.float32

    # Test support check.
    within_support(prior, prior.sample((2,)))
    # Test transform
    mcmc_transform(prior)

    # For 1D priors, the `log_prob()` should not have a batch dim.
    assert len(prior.log_prob(prior.sample((10,))).shape) == 1


def test_multiple_independent_sets_validation_per_instance():
    """`validate_args` must configure the members, not torch's global default."""
    default = torch.distributions.Distribution._validate_args
    prior = MultipleIndependent(
        [Gamma(ones(1), ones(1)), BoxUniform(zeros(1), ones(1))],
        validate_args=True,
    )

    assert torch.distributions.Distribution._validate_args is default
    assert prior._validate_args
    assert all(d._validate_args for d in prior.dists)
    assert prior.dists[1].base_dist._validate_args


@pytest.mark.parametrize(
    "build",
    (
        lambda: MultipleIndependent(
            [Gamma(ones(1), ones(1)), Beta(2 * ones(1), 2 * ones(1))],
            validate_args=False,
        ),
        lambda: OneDimPriorWrapper(Exponential(3 * ones(1)), validate_args=False),
    ),
    ids=("MultipleIndependent", "OneDimPriorWrapper"),
)
def test_validate_args_false_survives_a_polluted_global(build):
    """MCMC evaluates out-of-support and NaN values and needs `log_prob` not to raise.

    These wrappers delegate `log_prob`, so the members must carry the setting too.
    """
    default = torch.distributions.Distribution._validate_args
    try:
        torch.distributions.Distribution._validate_args = True
        prior = build()
        bad = torch.full((1, prior.sample().numel()), float("nan"))

        assert prior.log_prob(bad).isnan().all()
        # Turning the global off would silence the raise too, so pin it untouched.
        assert torch.distributions.Distribution._validate_args
    finally:
        torch.distributions.Distribution._validate_args = default


def test_one_dim_wrapper_constructs_with_validation_on():
    """The wrapper must construct and honour `validate_args=True`.

    Torch reads `arg_constraints` during `__init__`, which dereferences `self.prior`.
    """
    prior = OneDimPriorWrapper(Exponential(torch.tensor([3.0])), validate_args=True)

    assert prior._validate_args
    assert prior.log_prob(prior.sample((3,))).shape == (3,)


def test_reinterpreted_batch_dim_prior():
    """Test whether the right warning and error are raised for reinterpreted priors."""

    # Both must raise ValueError because we don't reinterpret batch dims anymore.
    with pytest.raises(ValueError):
        process_prior(Uniform(zeros(3), ones(3)))
    with pytest.raises(ValueError):
        process_prior(MultivariateNormal(zeros(2, 3), ones(3)))

    # This must pass without warnings or errors.
    process_prior(BoxUniform(zeros(3), ones(3)))


@pytest.mark.parametrize(
    "prior",
    (
        pytest.param(Uniform(0.0, 1.0), marks=pytest.mark.xfail),  # scalar prior.
        pytest.param(
            Uniform(zeros((1, 3)), ones((1, 3))), marks=pytest.mark.xfail
        ),  # batch shape > 1.
        pytest.param(
            MultivariateNormal(zeros(3, 3), eye(3)),
            marks=pytest.mark.xfail,
        ),  # batch shape > 1.
        pytest.param(
            Uniform(zeros(3), ones(3)), marks=pytest.mark.xfail
        ),  # batched uniform.
        Uniform(zeros(1), ones(1)),
        BoxUniform(zeros(3), ones(3)),
        MultivariateNormal(zeros(3), eye(3)),
        UserNumpyUniform(zeros(3), ones(3), return_numpy=False),
        UserNumpyUniform(zeros(3), ones(3), return_numpy=True),
        BoxUniform(zeros(3, dtype=torch.float64), ones(3, dtype=torch.float64)),
        [
            Uniform(zeros(1), ones(1)),
            Uniform(zeros(1), ones(1)),
        ],  # multiple independent prior
        [
            Gamma(ones(1, dtype=torch.float64), ones(1, dtype=torch.float64)),
            Gamma(ones(1, dtype=torch.float64), ones(1, dtype=torch.float64)),
        ],  # multiple independent prior with non-float32 dtype
        [
            Normal(zeros(1, dtype=torch.float16), ones(1, dtype=torch.float16)),
            MultivariateNormal(
                zeros(3, dtype=torch.float64), eye(3, dtype=torch.float64)
            ),
            Uniform(zeros(1), ones(1)),
        ],  # multiple independent prior with mixed dtypes and event shapes
        [
            UserNumpyUniform(zeros(3), ones(3), return_numpy=True),
            UserNumpyUniform(zeros(3), ones(3), return_numpy=False),
            Uniform(zeros(1), ones(1)),
        ],  # combination of multiple independent custom priors
    ),
)
def test_process_prior(prior):
    prior, parameter_dim, numpy_simulator = process_prior(
        prior,
        custom_prior_wrapper_kwargs=dict(lower_bound=zeros(3), upper_bound=ones(3)),
    )

    batch_size = 2
    theta = prior.sample((batch_size,))
    assert theta.shape == torch.Size((
        batch_size,
        parameter_dim,
    )), "Number of sampled parameters must match batch size."
    assert prior.log_prob(theta).shape[0] == batch_size, (
        "Number of log probs must match number of input values."
    )


def _support_lower_bound(prior):
    """Return the lower bound of a prior support, unwrapping nested constraints."""
    support = prior.support
    while hasattr(support, "base_constraint"):
        support = support.base_constraint
    return support.lower_bound


@pytest.mark.parametrize(
    "prior",
    (
        pytest.param(
            Pareto(ones(1, dtype=torch.float64), ones(1, dtype=torch.float64)),
            id="pareto",
        ),
        pytest.param(
            Independent(
                Uniform(zeros(2, dtype=torch.float64), ones(2, dtype=torch.float64)),
                1,
            ),
            id="independent-uniform",
        ),
    ),
)
def test_process_prior_float64_prior_has_float32_support(prior):
    """A float64 prior comes out with float32 samples and support."""
    prior, _, _ = process_prior(prior)
    assert prior.sample().dtype == torch.float32
    assert _support_lower_bound(prior).dtype == torch.float32


def test_rebuild_keeps_constructor_arguments_outside_arg_constraints(monkeypatch):
    """Float32 conversion and device moves keep `coords`, which has a default."""
    pytest.importorskip("pyro", minversion="1.9.1")  # adds `StableWithLogProb`
    import pyro.distributions as pyro_distributions

    def stable(dtype):
        stability = torch.tensor([1.5], dtype=dtype)
        skew = torch.tensor([0.9], dtype=dtype)
        return pyro_distributions.StableWithLogProb(stability, skew, coords="S")

    prior = stable(torch.float64)
    processed, _, _ = process_prior(prior)
    theta = torch.tensor([[0.0], [2.0]])
    expected = prior.log_prob(theta.double()).squeeze(-1).float()
    assert_close(processed.log_prob(theta), expected)

    # A move to "meta" rebuilds on any machine; argument validation fails there.
    monkeypatch.setattr(Distribution, "_validate_args", False)
    assert move_distribution_to_device(stable(torch.float32), "meta").coords == "S"


@pytest.mark.parametrize(
    "prior",
    (
        pytest.param(
            Independent(
                Bernoulli(logits=torch.tensor([-100.0, 0.0], dtype=torch.float64)), 1
            ),
            id="bernoulli-logits",
        ),
        pytest.param(
            MultivariateNormal(
                zeros(2, dtype=torch.float64),
                scale_tril=torch.tensor(
                    [[1.0, 0.0], [1.0, 2.5e-4]], dtype=torch.float64
                ),
            ),
            id="mvn-scale-tril",
        ),
    ),
)
def test_process_prior_float64_prior_keeps_parametrization(prior):
    """The float32 rebuild keeps the precision of the prior's parameters."""
    processed, _, _ = process_prior(prior)
    theta = torch.tensor([[1.0, 1.0]])
    assert_close(processed.log_prob(theta), prior.log_prob(theta.double()).float())


def test_process_prior_warns_and_keeps_shapes_for_float64_prior():
    prior = MultivariateNormal(
        zeros(3, dtype=torch.float64), eye(3, dtype=torch.float64)
    )
    with pytest.warns(UserWarning, match="rebuilds the prior in float32"):
        processed, parameter_dim, _ = process_prior(prior)

    assert parameter_dim == 3
    assert processed.event_shape == torch.Size([3])
    assert processed.sample((2,)).dtype == torch.float32


@pytest.mark.parametrize(
    "x, x_shape",
    (
        (ones(3), torch.Size([3])),
        (ones(1, 3), torch.Size([3])),
        (ones(10, 3), torch.Size([10, 3])),  # 2D data / iid NPE
        pytest.param(ones(10, 3), None),  # 2D data / iid NPE without x_shape
        (ones(10, 10), torch.Size([10])),  # iid likelihood based
        (
            torch.cat([ones(3), torch.tensor([float("nan")]), ones(3)]),  # contains nan
            torch.Size([7]),
        ),
        (
            # contains inf
            torch.cat([ones(3), torch.tensor([float("inf")]), ones(3)]).expand(10, -1),
            torch.Size([7]),
        ),
    ),
)
def test_process_x(x, x_shape):
    process_x(x, x_shape)


@pytest.mark.parametrize("x_event_shape", (torch.Size([3]), None))
def test_process_x_rejects_empty_batch(x_event_shape):
    with pytest.raises(ValueError, match="batch dimension is empty"):
        process_x(torch.empty(0, 3), x_event_shape)


@pytest.mark.parametrize(
    "theta_shape, x_shape, theta_out, x_out",
    (
        ((5,), (5, 3), (5, 1), (5, 3)),
        ((5, 2), (5,), (5, 2), (5, 1)),
        ((), (), (1, 1), (1, 1)),
    ),
)
def test_validate_theta_and_x_gives_each_input_a_column(
    theta_shape, x_shape, theta_out, x_out
):
    """Test that flat or 0-d theta and x each get a column, independently."""
    theta, x = validate_theta_and_x(torch.zeros(theta_shape), torch.zeros(x_shape))
    assert theta.shape == theta_out
    assert x.shape == x_out


@pytest.mark.parametrize("trainer", (NPE_C, NLE_A, NRE_B, FMPE))
def test_append_simulations_rejects_theta_narrower_than_prior(trainer):
    """Test that flat theta for a two-parameter prior raises instead of training a
    one-parameter posterior."""
    inference = trainer(prior=BoxUniform(-ones(2), ones(2)))
    with pytest.raises(ValueError, match="prior has 2 parameter"):
        inference.append_simulations(torch.zeros(10), torch.zeros(10, 3))


@pytest.mark.parametrize(
    "make_trainer",
    (
        lambda prior: NPE_C(prior, density_estimator="zuko_maf"),
        lambda prior: NRE_B(prior),
        lambda prior: FMPE(prior),
    ),
    ids=("npe_zuko", "nre", "fmpe"),
)
def test_multidimensional_x_without_embedding_net_raises(make_trainer):
    """Test that x of shape (2, 3) per simulation needs an embedding net that
    returns a flat vector. NPE with zuko used to train and fail in sample()."""
    prior = BoxUniform(-ones(2), ones(2))
    inference = make_trainer(prior).append_simulations(
        prior.sample((20,)), torch.randn(20, 2, 3)
    )
    with pytest.raises(ValueError, match="one flat vector per simulation"):
        inference.train(max_num_epochs=1)


@pytest.mark.parametrize(
    "trainer, factory", ((FMPE, posterior_flow_nn), (NPSE, posterior_score_nn))
)
def test_cross_attention_takes_sequence_x_without_embedding_net(trainer, factory):
    """Test that the flat-condition check leaves out nets that take a sequence."""
    prior = BoxUniform(-ones(2), ones(2))
    inference = trainer(prior, vf_estimator=factory("transformer_cross_attn"))
    x = torch.randn(20, 2, 3)
    inference.append_simulations(prior.sample((20,)), x).train(max_num_epochs=1)


def test_npe_zuko_samples_multidimensional_x_through_flatten_embedding():
    """Test that zuko NPE trains and samples on x of shape (2, 3) per simulation
    with `nn.Flatten()` as embedding net."""
    prior = BoxUniform(-ones(2), ones(2))
    inference = NPE_C(
        prior,
        density_estimator=posterior_nn("zuko_maf", embedding_net=nn.Flatten()),
        show_progress_bars=False,
    )
    x = torch.randn(20, 2, 3)
    inference.append_simulations(prior.sample((20,)), x).train(max_num_epochs=1)
    posterior = inference.build_posterior()
    assert posterior.sample((3,), x=x[0], show_progress_bars=False).shape == (3, 2)


@pytest.mark.parametrize(
    "trainer, theta_shape, x_shape",
    ((NLE_A, (20, 2), (20, 2, 3)), (NPE_C, (20, 2, 1), (20, 3))),
    ids=("nle_x", "npe_theta"),
)
def test_append_simulations_rejects_multidimensional_modeled_variable(
    trainer, theta_shape, x_shape
):
    """Test that a variable whose density is modeled must come as flat rows."""
    with pytest.raises(ValueError, match=r"reshape\(len\("):
        trainer().append_simulations(torch.randn(theta_shape), torch.randn(x_shape))


def test_append_simulations_rejects_matrix_prior_with_flat_theta():
    """Test that a matrix-shaped prior raises before training, not in sample()."""
    prior = Independent(Normal(zeros(2, 3), ones(2, 3)), 2)
    with pytest.raises(ValueError, match="flat vector of 6 parameters"):
        NPE_C(prior).append_simulations(torch.zeros(10, 6), torch.zeros(10, 3))


def test_unconditional_zuko_builder_rejects_multidimensional_samples():
    """Test that samples of shape (2, 3) raise instead of being flattened."""
    with pytest.raises(ValueError, match=r"reshape\(len\("):
        build_zuko_unconditional_flow("MAF", torch.randn(10, 2, 3), "independent")


def test_npe_append_refused_for_missing_prior_stores_nothing():
    """Test that NPE without a prior refuses a proposal before storing the batch, so a
    retry does not train on the refused simulations twice."""
    inference = NPE_C()
    theta, x = torch.zeros(10, 2), torch.zeros(10, 3)
    with pytest.raises(ValueError, match="did not pass a prior"):
        inference.append_simulations(theta, x, proposal=BoxUniform(-ones(2), ones(2)))
    inference.append_simulations(theta, x)
    assert inference.get_simulations()[0].shape[0] == 10


@pytest.fixture(scope="module")
def trained_npe():
    """A minimally trained NPE, shared by the non-finite `x_o` tests."""
    prior = BoxUniform(zeros(2), ones(2))
    inference = NPE_C(prior=prior, show_progress_bars=False)
    theta = prior.sample((100,))
    estimator = inference.append_simulations(theta, torch.randn(100, 2)).train(
        max_num_epochs=1
    )
    return prior, inference, estimator


def test_posterior_rejects_nonfinite_x(trained_npe):
    """`x_o` with NaNs must raise when the embedding net is not NaN-tolerant.

    Covers both guarded paths: `set_default_x` and, via `log_prob(x=...)`,
    `_x_else_default_x`.
    """
    prior, inference, _ = trained_npe
    posterior = inference.build_posterior()
    x_with_nan = torch.tensor([0.0, float("nan")])

    with pytest.raises(ValueError, match="NaN/Inf"):
        posterior.set_default_x(x_with_nan)
    with pytest.raises(ValueError, match="NaN/Inf"):
        posterior.log_prob(prior.sample((2,)), x=x_with_nan)


def test_nonfinite_x_on_preconditioned_potential(trained_npe):
    """`x_o` of a bound potential (deprecated default `x`) must be checked too."""
    prior, _, estimator = trained_npe
    potential_fn, theta_transform = posterior_estimator_based_potential(
        estimator, prior
    )
    potential_fn = potential_fn.bind(torch.tensor([[0.0, float("nan")]]))

    with pytest.raises(ValueError, match="NaN/Inf"):
        MCMCPosterior(potential_fn, theta_transform=theta_transform, proposal=prior)


@pytest.fixture(scope="module")
def trained_nan_tolerant_npe():
    """A minimally trained NPE with a `PermutationInvariantEmbedding`.

    The embedding declares `accepts_nan_input`, so posteriors built from this
    trainer must derive NaN-tolerant `x_o` validation without any flag.
    """
    num_dim, max_trials, num_sims = 2, 3, 100
    prior = BoxUniform(zeros(num_dim), ones(num_dim))
    theta = prior.sample((num_sims,))
    num_trials = torch.randint(1, max_trials + 1, size=(num_sims,))
    x = torch.full((num_sims, max_trials, num_dim), float("nan"))
    for i in range(num_sims):
        x[i, : num_trials[i]] = theta[i] + 0.1 * torch.randn(num_trials[i], num_dim)

    embedding_net = PermutationInvariantEmbedding(
        trial_net=FCEmbedding(input_dim=num_dim, output_dim=4),
        trial_net_output_dim=4,
        output_dim=4,
    )
    density_estimator = posterior_nn(
        model="mdn", embedding_net=embedding_net, z_score_x="none"
    )
    inference = NPE_C(
        prior=prior, density_estimator=density_estimator, show_progress_bars=False
    )
    inference.append_simulations(theta, x, exclude_invalid_x=False).train(
        max_num_epochs=1, training_batch_size=50
    )

    x_nan = torch.full((1, max_trials, num_dim), float("nan"))
    x_nan[0, :1] = 0.5
    return prior, inference, x_nan


@pytest.mark.parametrize("sample_with", ("direct", "mcmc"))
def test_nan_tolerance_derived_from_embedding(sample_with, trained_nan_tolerant_npe):
    """A NaN-tolerant embedding must derive the tolerance for every sampler."""
    _, inference, x_nan = trained_nan_tolerant_npe
    posterior = inference.build_posterior(sample_with=sample_with)

    posterior.set_default_x(x_nan)

    assert posterior.default_x is not None
    assert posterior.default_x.isnan().any()


def test_inf_x_rejected_despite_nan_tolerance(trained_nan_tolerant_npe):
    """Inf in `x_o` is never padding and must raise even where NaN is accepted."""
    _, inference, x_nan = trained_nan_tolerant_npe
    posterior = inference.build_posterior()
    x_inf = x_nan.clone()
    x_inf[0, 0, 0] = float("inf")

    with pytest.raises(ValueError, match="NaN/Inf"):
        posterior.set_default_x(x_inf)


@pytest.mark.parametrize("pattern", ("partially_nan_trial", "no_real_trial"))
@pytest.mark.parametrize("use_ensemble", (False, True))
def test_nan_tolerant_posterior_rejects_invalid_padding(
    pattern, use_ensemble, trained_nan_tolerant_npe
):
    """NaN may only mark whole padded trials, with at least one real trial."""
    _, inference, x_nan = trained_nan_tolerant_npe
    posterior = inference.build_posterior()
    if use_ensemble:
        posterior = EnsemblePosterior([posterior, inference.build_posterior()])
    posterior.set_default_x(x_nan)

    x_invalid = x_nan.clone()
    if pattern == "partially_nan_trial":
        x_invalid[0, 0, 0] = float("nan")
    else:
        x_invalid[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN may only mark padded trials"):
        posterior.set_default_x(x_invalid)


@pytest.mark.parametrize("is_valid", (True, False))
def test_nan_padding_check_accepts_unbatched_x_o(is_valid, trained_nan_tolerant_npe):
    """A single padded `x_o` without batch dimension is checked like a batched one."""
    _, inference, x_nan = trained_nan_tolerant_npe
    posterior = inference.build_posterior()
    x_unbatched = x_nan[0].clone()
    if is_valid:
        posterior.set_default_x(x_unbatched)
    else:
        x_unbatched[0, 0] = float("nan")
        with pytest.raises(ValueError, match="NaN may only mark padded trials"):
            posterior.set_default_x(x_unbatched)


def test_ensemble_derives_nan_tolerance_from_components(trained_nan_tolerant_npe):
    """An ensemble tolerates NaN iff every component does (strict-if-any-strict)."""
    prior, inference, x_nan = trained_nan_tolerant_npe
    tolerant = inference.build_posterior()
    theta = prior.sample((2,))

    ensemble = EnsemblePosterior([tolerant, inference.build_posterior()])
    ensemble.potential(theta, x=x_nan)

    class FlattenEmbedding(nn.Module):
        """Same input shapes as the trial embedding, but without the marker."""

        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(6, 6)

        def forward(self, x: Tensor) -> Tensor:
            return self.linear(x.flatten(start_dim=1))

    strict_estimator = posterior_nn(
        model="mdn", embedding_net=FlattenEmbedding(), z_score_x="none"
    )(prior.sample((20,)), torch.randn(20, 3, 2))
    strict = DirectPosterior(posterior_estimator=strict_estimator, prior=prior)

    mixed = EnsemblePosterior([tolerant, strict])
    with pytest.raises(ValueError, match="NaN/Inf"):
        mixed.potential(theta, x=x_nan)
    # sample() draws components randomly; rejection must not depend on the draw.
    with pytest.raises(ValueError, match="NaN/Inf"):
        mixed.sample((1,), x=x_nan, show_progress_bars=False)


def test_conditioned_potential_preserves_nan_tolerance(trained_nan_tolerant_npe):
    """`conditional_potential()` over a NaN-tolerant potential must stay tolerant.

    Setting the default `x` runs the `x_o` guard on the NaN-padded observation.
    """
    prior, inference, x_nan = trained_nan_tolerant_npe
    estimator = inference.build_posterior().posterior_estimator
    potential_fn, theta_transform = posterior_estimator_based_potential(
        estimator, prior
    )
    conditioned_potential_fn, restricted_tf, restricted_prior = conditional_potential(
        potential_fn,
        theta_transform,
        prior,
        condition=zeros(1, 2),
        dims_to_sample=[0],
    )

    MCMCPosterior(
        conditioned_potential_fn,
        theta_transform=restricted_tf,
        proposal=restricted_prior,
    ).set_default_x(x_nan)


def test_mnpe_derives_nan_tolerance_from_marked_embedding():
    """The mixed density estimator must expose its condition embedding.

    Any third-party module carrying `accepts_nan_input` counts as NaN-tolerant,
    and MNPE participates via the standard `embedding_net` property.
    """

    class NaNTolerantEmbedding(nn.Identity):
        accepts_nan_input = True

    theta = torch.cat((torch.rand(100, 2), torch.bernoulli(0.5 * ones(100, 1))), dim=1)
    x = torch.randn(100, 2)
    estimator = posterior_nn(model="mnpe", embedding_net=NaNTolerantEmbedding())(
        theta, x
    )
    posterior = DirectPosterior(
        posterior_estimator=estimator, prior=BoxUniform(zeros(3), ones(3))
    )

    posterior.set_default_x(torch.tensor([[0.0, float("nan")]]))

    assert posterior.default_x is not None
    assert posterior.default_x.isnan().any()


@pytest.mark.parametrize("estimator_type", ("nre", "categorical"))
def test_nan_tolerance_derived_for_ratio_and_categorical(estimator_type):
    """Ratio and categorical estimators must expose their `x` embedding."""

    class NaNTolerantEmbedding(nn.Identity):
        accepts_nan_input = True

    x = torch.randn(100, 2)
    if estimator_type == "nre":
        prior = BoxUniform(zeros(2), ones(2))
        estimator = classifier_nn(model="mlp", embedding_net_x=NaNTolerantEmbedding())(
            prior.sample((100,)), x
        )
        potential_fn, _ = ratio_estimator_based_potential(estimator, prior)
        posterior = MCMCPosterior(potential_fn=potential_fn, proposal=prior)
    else:
        prior = BoxUniform(zeros(1), 2 * ones(1))
        estimator = build_categoricalmassestimator(
            torch.randint(0, 3, (100, 1)).float(),
            x,
            embedding_net=NaNTolerantEmbedding(),
        )
        posterior = DirectPosterior(posterior_estimator=estimator, prior=prior)

    posterior.set_default_x(torch.tensor([[0.0, float("nan")]]))

    assert posterior.default_x is not None
    assert posterior.default_x.isnan().any()


class _NaNTolerantIdentity(nn.Identity):
    accepts_nan_input = True


class _CompositeEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.padded_part = _NaNTolerantIdentity()
        self.other_part = nn.Linear(2, 2)


@pytest.mark.parametrize(
    "net, is_tolerant",
    (
        (_NaNTolerantIdentity(), True),
        (nn.Sequential(Standardize(0.0, 1.0), _NaNTolerantIdentity()), True),
        (nn.Sequential(nn.Linear(2, 2), _NaNTolerantIdentity()), False),
        (_CompositeEmbedding(), False),
        (None, False),
    ),
)
def test_nan_tolerance_requires_marked_first_consumer(net, is_tolerant):
    """Only a marked module that consumes the raw `x` makes `x` NaN-tolerant."""
    assert (nan_tolerant_input_net(net) is not None) == is_tolerant


def test_batched_apis_reject_nonfinite_x(trained_npe):
    """The batched entry points bypass `process_x` and must guard themselves."""
    prior, inference, _ = trained_npe
    x_batch = torch.stack([zeros(2), torch.tensor([0.0, float("nan")])])
    direct = inference.build_posterior()

    with pytest.raises(ValueError, match="NaN/Inf"):
        direct.sample_batched((1,), x_batch)
    with pytest.raises(ValueError, match="NaN/Inf"):
        direct.log_prob_batched(prior.sample((2,)), x_batch)
    with pytest.raises(ValueError, match="NaN/Inf"):
        inference.build_posterior(sample_with="mcmc").sample_batched((1,), x_batch)
    with pytest.raises(ValueError, match="NaN/Inf"):
        EnsemblePosterior([direct, direct]).sample_batched((1,), x_batch)


def test_vector_field_sample_batched_rejects_nonfinite_x(trained_npe):
    """The vector-field batched path needs the same guard."""
    prior, _, _ = trained_npe
    estimator = posterior_score_nn(z_score_x="none")(
        prior.sample((20,)), torch.randn(20, 2)
    )
    posterior = VectorFieldPosterior(estimator, prior)

    with pytest.raises(ValueError, match="NaN/Inf"):
        posterior.sample_batched((1,), torch.tensor([[0.0, float("nan")]]))


def test_sample_batched_accepts_nan_with_tolerant_embedding(trained_nan_tolerant_npe):
    """A derived-tolerant posterior samples from NaN-padded batched `x`."""
    _, inference, x_nan = trained_nan_tolerant_npe
    posterior = inference.build_posterior()
    x_batch = torch.cat([x_nan, x_nan])

    samples = posterior.sample_batched((3,), x_batch, show_progress_bars=False)

    assert samples.shape[:2] == (3, 2)


@pytest.mark.parametrize(
    "simulator, prior, x_shape",
    (
        (diagonal_linear_gaussian, BoxUniform(zeros(1), ones(1)), (1,)),
        (diagonal_linear_gaussian, BoxUniform(zeros(2), ones(2)), (2,)),
        (numpy_linear_gaussian, UserNumpyUniform(zeros(2), ones(2), True), (2,)),
        (linear_gaussian_no_batch, BoxUniform(zeros(2), ones(2)), (2,)),
        pytest.param(
            list_simulator,
            BoxUniform(zeros(2), ones(2)),
            (2,),
        ),
        # test simulator with 2D data.
        (lambda _: torch.randn(10, 2), BoxUniform(zeros(2), ones(2)), (10, 2)),
    ),
)
def test_process_simulator(simulator: Callable, prior: Distribution, x_shape: Tuple):
    prior, theta_dim, prior_returns_numpy = process_prior(prior)
    simulator = process_simulator(simulator, prior, prior_returns_numpy)

    n_batch = 1
    x = simulator(prior.sample((n_batch,)))

    assert isinstance(x, Tensor), "Processed simulator must return Tensor."
    assert x.shape[0] == n_batch, (
        "Processed simulator must return as many data points as parameters in batch."
    )
    assert x.shape[1:] == x_shape


@pytest.mark.parametrize("batched", (True, False))
def test_process_simulator_passes_numpy_to_numpy_simulator(batched: bool):
    """A numpy prior's simulator gets ndarrays, also row by row."""

    def numpy_only_simulator(theta):
        assert isinstance(theta, np.ndarray), f"Expected ndarray, got {type(theta)}."
        if not batched:
            assert theta.ndim == 1
        return np.sin(theta)[..., ::-1]

    prior, _, prior_returns_numpy = process_prior(
        UserNumpyUniform(zeros(2), ones(2), return_numpy=True)
    )
    simulator = process_simulator(numpy_only_simulator, prior, prior_returns_numpy)

    for theta in (prior.sample((5,)), prior.sample((5,)).numpy()[:, ::-1]):
        x = simulator(theta)
        assert_close(x, torch.as_tensor(np.sin(np.asarray(theta))[..., ::-1].copy()))
    check_sbi_inputs(simulator, prior)


def test_process_simulator_raises_for_complex_output():
    prior, _, prior_returns_numpy = process_prior(BoxUniform(zeros(2), ones(2)))
    simulator = process_simulator(torch.fft.fft, prior, prior_returns_numpy)
    with pytest.raises(TypeError, match="complex"):
        simulator(prior.sample((3,)))


@pytest.mark.parametrize(
    "simulator, prior",
    (
        (
            linear_gaussian_no_batch,
            BoxUniform(zeros(3), ones(3)),
        ),
        (
            numpy_linear_gaussian,
            UserNumpyUniform(zeros(3), ones(3), return_numpy=True),
        ),
        (diagonal_linear_gaussian, BoxUniform(zeros(3), ones(3))),
        (
            diagonal_linear_gaussian,
            BoxUniform(zeros(3, dtype=torch.float64), ones(3, dtype=torch.float64)),
        ),
        (
            numpy_linear_gaussian,
            UserNumpyUniform(zeros(3), ones(3), return_numpy=True),
        ),
        (
            diagonal_linear_gaussian,
            [
                Gamma(ones(1), ones(1)),
                Beta(ones(1), ones(1)),
                MultivariateNormal(zeros(2), eye(2)),
            ],
        ),
        pytest.param(
            list_simulator,
            BoxUniform(zeros(3), ones(3)),
        ),
    ),
)
def test_prepare_sbi_problem(simulator: Callable, prior):
    """Test user interface by passing different kinds of simulators, prior and data.

    Args:
        simulator: simulator function
        prior: prior as defined by the user (pytorch, scipy, custom)
        x_shape: shape of data as defined by the user.
    """
    prior, _, prior_returns_numpy = process_prior(prior)
    simulator = process_simulator(simulator, prior, prior_returns_numpy)
    check_sbi_inputs(simulator, prior)

    # check batch sims and type
    n_batch = 5
    assert simulator(prior.sample((n_batch,))).shape[0] == n_batch
    assert isinstance(simulator(prior.sample((1,))), Tensor)
    assert prior.sample().dtype == torch.float32


@pytest.mark.parametrize("snpe_method", [NPE_A, NPE_C])
@pytest.mark.parametrize(
    "user_simulator, user_prior",
    (
        (
            diagonal_linear_gaussian,
            BoxUniform(zeros(3, dtype=torch.float64), ones(3, dtype=torch.float64)),
        ),
        (linear_gaussian_no_batch, BoxUniform(zeros(3), ones(3))),
        (
            numpy_linear_gaussian,
            UserNumpyUniform(zeros(3), ones(3), return_numpy=True),
        ),
        (diagonal_linear_gaussian, BoxUniform(zeros(3), ones(3))),
        (linear_gaussian_no_batch, BoxUniform(zeros(3), ones(3))),
        (list_simulator, BoxUniform(-ones(3), ones(3))),
        (
            numpy_linear_gaussian,
            UserNumpyUniform(zeros(3), ones(3), return_numpy=True),
        ),
        (
            diagonal_linear_gaussian,
            (
                Gamma(ones(1), ones(1)),
                Beta(ones(1), ones(1)),
                MultivariateNormal(zeros(2), eye(2)),
            ),
        ),
        (diagonal_linear_gaussian, Exponential(torch.tensor([3.0]))),
    ),
)
def test_inference_with_user_sbi_problems(
    snpe_method: type, user_simulator: Callable, user_prior
):
    """
    Test inference with combinations of user defined simulators, priors and x_os.
    """

    prior, _, prior_returns_numpy = process_prior(user_prior)
    simulator = process_simulator(user_simulator, prior, prior_returns_numpy)
    check_sbi_inputs(simulator, prior)
    inference = snpe_method(
        prior=prior,
        density_estimator="mdn_snpe_a" if snpe_method == NPE_A else "maf",
        show_progress_bars=False,
    )

    # Run inference.
    theta, x = simulate_for_sbi(simulator, prior, 100)
    x_o = torch.zeros(x.shape[1])
    inference.append_simulations(theta, x).train(max_num_epochs=1)
    inference.build_posterior().set_default_x(x_o)


JOINT_COMPONENTS = [
    [Uniform(zeros(1), ones(1)), Uniform(zeros(1), ones(1))],
    [Gamma(ones(1), ones(1)), Uniform(zeros(1), ones(1)), Beta(ones(1), 2 * ones(1))],
    [MultivariateNormal(zeros(3), eye(3)), Gamma(ones(1), ones(1))],
    [MultivariateNormal(zeros(1, 3), eye(3)), Beta(ones(1), 2 * ones(1))],
]


@pytest.mark.parametrize("sample_shape", [(), (5,), (2, 3)])
@pytest.mark.parametrize(
    "dists",
    [
        *JOINT_COMPONENTS,
        # Not in JOINT_COMPONENTS: torch cannot sample an empty batch from a mixture.
        [
            Gamma(ones(1), ones(1)),
            MixtureSameFamily(
                Categorical(ones(1, 2)), Bernoulli(probs=torch.tensor([[0.2, 0.7]]))
            ),
        ],
    ],
)
def test_independent_joint_sample_shape(dists, sample_shape):
    joint = MultipleIndependent(dists)
    sample_shape = torch.Size(sample_shape)

    torch.manual_seed(0)
    samples = joint.sample(sample_shape)
    torch.manual_seed(0)
    component_samples = [d.sample(sample_shape) for d in dists]
    expected = torch.cat(
        [
            s.reshape(*sample_shape, ndims)
            for s, ndims in zip(component_samples, joint.dims_per_dist, strict=True)
        ],
        dim=-1,
    )
    assert samples.shape == sample_shape + (joint.ndims,)
    assert torch.equal(samples, expected)

    expected_log_probs = sum(
        d.log_prob(s).reshape(sample_shape)
        for d, s in zip(dists, component_samples, strict=True)
    )
    log_probs = joint.log_prob(samples)
    if sample_shape == torch.Size():
        assert log_probs.shape == torch.Size([1])
    else:
        assert log_probs.shape == sample_shape
    assert torch.allclose(log_probs.reshape(sample_shape), expected_log_probs)

    assert joint.support.check(samples).all()
    assert joint.mean.shape == joint.variance.shape == torch.Size([joint.ndims])


@pytest.mark.parametrize("sample_shape", [(0,), (2, 0)])
@pytest.mark.parametrize("dists", JOINT_COMPONENTS)
def test_independent_joint_empty_sample_shape(dists, sample_shape):
    # torch validates log_prob inputs and rejects empty batches for some
    # distributions, so only sampling is checked here.
    joint = MultipleIndependent(dists)
    samples = joint.sample(sample_shape)
    assert samples.shape == torch.Size(sample_shape) + (joint.ndims,)


@pytest.mark.parametrize(
    "dists, match",
    [
        ([Beta(ones(1), 2 * ones(1))], "at least 2"),
        ([Gamma(ones(2), ones(1)), Gamma(ones(1), ones(1))], "batch shape"),
        (
            [Normal(torch.empty(0), torch.empty(0)), Gamma(ones(1), ones(1))],
            "batch shape",
        ),
        (
            [Independent(Uniform(zeros(2, 3), ones(2, 3)), 2), Gamma(ones(1), ones(1))],
            "event shape",
        ),
        (
            [
                Gamma(ones(1), ones(1)),
                MultipleIndependent([Uniform(zeros(1), ones(1))] * 2),
            ],
            "Nesting",
        ),
        ([Uniform(0, 1), Beta(1, 2)], "scalar only"),
    ],
)
def test_independent_joint_rejects_unsupported_components(dists, match):
    with pytest.raises(AssertionError, match=match):
        MultipleIndependent(dists)


@pytest.mark.parametrize(
    "prior",
    [
        BoxUniform(zeros(3), ones(3)),
        MultipleIndependent([Uniform(zeros(1), ones(1))] * 3),
    ],
)
def test_restricted_prior_for_conditional_keeps_sample_shape(prior):
    dims_to_sample = [0, 2]
    restricted_prior = RestrictedPriorForConditional(prior, dims_to_sample)

    torch.manual_seed(0)
    samples = restricted_prior.sample((2, 3))
    torch.manual_seed(0)
    expected = prior.sample((2, 3))[..., dims_to_sample]

    assert samples.shape == torch.Size([2, 3, 2])
    assert torch.equal(samples, expected)


def test_invalid_inputs():
    dists = [
        Gamma(ones(1), ones(1)),
        Uniform(zeros(1), ones(1)),
        Beta(ones(1), 2 * ones(1)),
    ]
    joint = MultipleIndependent(dists)

    # Test too many input dimensions.
    with pytest.raises(AssertionError):
        joint.log_prob(ones(10, 4))

    # Test nested construction.
    with pytest.raises(AssertionError):
        MultipleIndependent([joint])

    # Test 3D value.
    with pytest.raises(AssertionError):
        joint.log_prob(ones(10, 4, 1))


@pytest.mark.parametrize(
    "arg",
    [
        ("maf"),
        ("MAF"),
        pytest.param(
            "nn",
            marks=pytest.mark.xfail(
                AssertionError,
                reason=(
                    "custom density estimator must be a function return nn.Module, "
                    "not the nn.Module."
                ),
            ),
        ),
        ("fun"),
    ],
)
def test_passing_custom_density_estimator(arg):
    x_numel = 2
    y_numel = 2
    hidden_features = 10
    num_components = 1
    mdn = MultivariateGaussianMDN(
        features=x_numel,
        context_features=y_numel,
        hidden_features=hidden_features,
        hidden_net=nn.Sequential(
            nn.Linear(y_numel, hidden_features),
            nn.ReLU(),
            nn.Dropout(p=0.0),
            nn.Linear(hidden_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, hidden_features),
            nn.ReLU(),
        ),
        num_components=num_components,
        custom_initialization=True,
    )
    if arg == "nn":
        # Just the nn.Module.
        density_estimator = mdn
    elif arg == "fun":
        # A function returning the nn.Module.
        density_estimator = lambda batch_theta, batch_x: mdn
    else:
        density_estimator = arg
    prior = MultivariateNormal(torch.zeros(2), torch.eye(2))
    _ = NPE_C(prior=prior, density_estimator=density_estimator)


@pytest.mark.parametrize(
    "num_simulations, simulation_batch_size, num_workers, \
        use_process_simulator",
    [
        (0, None, 1, True),
        (10, None, 1, True),
        (100, 10, 1, True),
        (100, None, 2, True),
        (1000, 50, 4, True),
        (100, 10, 2, False),
    ],
)
def test_simulate_for_sbi(
    num_simulations, simulation_batch_size, num_workers, use_process_simulator
):
    """Test the simulate_for_sbi function with various configurations."""
    num_dim = 3
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)
    prior = BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))

    def tensor_simulator(theta):
        if isinstance(theta, np.ndarray):
            raise TypeError("This simulator does not support numpy arrays.")
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    simulator = (
        tensor_simulator
        if not use_process_simulator
        else process_simulator(tensor_simulator, prior, False)
    )

    if num_simulations == 0:
        theta, x = simulate_for_sbi(
            simulator=simulator,
            proposal=prior,
            num_simulations=num_simulations,
            simulation_batch_size=simulation_batch_size,
            num_workers=num_workers,
        )
        assert theta.numel() == 0, (
            "Theta should be an empty tensor when num_simulations=0"
        )
        assert x.numel() == 0, "x should be an empty tensor when num_simulations=0"
    else:
        theta, x = simulate_for_sbi(
            simulator=simulator,
            proposal=prior,
            num_simulations=num_simulations,
            simulation_batch_size=simulation_batch_size,
            num_workers=num_workers,
        )
        assert theta.shape[0] == num_simulations, (
            "Theta should have num_simulations rows"
        )
        assert x.shape[0] == num_simulations, "x should have num_simulations rows"
        assert theta.shape[1] == num_dim, "Theta should have num_dim columns"
        assert x.shape[1] == num_dim, "x should have num_dim columns"


def test_proposal_sharing_weights_with_trainer_raises():
    """Test that using proposal without deepcopy raises ValueError."""

    prior = BoxUniform(low=zeros(2), high=ones(2))
    inference = NPE_C(prior=prior)
    theta = prior.sample((10,))
    x = theta + torch.randn_like(theta) * 0.1
    inference.append_simulations(theta, x)

    net_reference = inference.train(max_num_epochs=1, show_train_summary=False)

    unsafe_proposal = DirectPosterior(posterior_estimator=net_reference, prior=prior)
    unsafe_proposal.set_default_x(x[0])

    with pytest.raises(ValueError, match="same object"):
        inference.append_simulations(theta, x, proposal=unsafe_proposal)


def test_proposal_wrapping_the_trainers_network_raises():
    """From round 2 on, an NPE-A posterior wraps its network in the proposal
    correction. The check must also find the trainer's network inside it."""
    prior = BoxUniform(low=zeros(2), high=ones(2))
    inference = NPE_A(prior=prior, num_components=1, show_progress_bars=False)
    theta = prior.sample((50,))
    net_reference = inference.append_simulations(theta, theta).train(max_num_epochs=1)

    unsafe_proposal = NPE_A_Posterior(
        net_reference, prior, proposal_mog=MoG.from_gaussian(zeros(2), eye(2))
    ).set_default_x(0.5 * ones(1, 2))

    with pytest.raises(ValueError, match="same object"):
        inference.append_simulations(theta, theta, proposal=unsafe_proposal)


def _padded_trial_data(num_sims=200, max_trials=5, num_dim=2):
    """Parameters and NaN-padded iid trials, with some complete simulations."""
    prior = BoxUniform(zeros(num_dim), ones(num_dim))
    theta = prior.sample((num_sims,))
    num_trials = torch.randint(1, max_trials + 1, size=(num_sims,))
    x = theta[:, None, :] + 0.1 * torch.randn(num_sims, max_trials, num_dim)
    x[torch.arange(max_trials)[None, :] >= num_trials[:, None]] = float("nan")
    return prior, theta, x


@pytest.mark.parametrize("method", ("npe", "fmpe"))
@pytest.mark.parametrize("exclude_invalid_x", (False, True))
def test_message_on_nan_padding(method, exclude_invalid_x, caplog):
    """Keeping NaN-padded simulations for an embedding that accepts NaN is not
    warned about; excluding them is."""
    prior, theta, x = _padded_trial_data()
    embedding_net = PermutationInvariantEmbedding(
        trial_net=FCEmbedding(input_dim=2, output_dim=4),
        trial_net_output_dim=4,
        output_dim=4,
    )
    if method == "npe":
        estimator = posterior_nn(model="mdn", embedding_net=embedding_net)
        inference = NPE_C(prior=prior, density_estimator=estimator)
    else:
        estimator = posterior_flow_nn(model="mlp", embedding_net=embedding_net)
        inference = FMPE(prior=prior, vf_estimator=estimator)

    with caplog.at_level(logging.INFO, logger="sbi"):
        inference.append_simulations(theta, x, exclude_invalid_x=exclude_invalid_x)

    warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
    assert not any("likely fail" in m for m in warnings)
    if exclude_invalid_x:
        assert any("exclude_invalid_x=False" in m for m in warnings)
    else:
        assert not any("NaN" in m for m in warnings)


def test_multiround_npe_keeps_nan_padding():
    """Later rounds of atomic NPE-C accept NaN-padded trials for an embedding that
    accepts NaN, since keeping them drops no simulation."""
    prior, theta, x = _padded_trial_data()
    embedding_net = PermutationInvariantEmbedding(
        trial_net=FCEmbedding(input_dim=2, output_dim=4),
        trial_net_output_dim=4,
        output_dim=4,
    )
    estimator = posterior_nn(model="maf", embedding_net=embedding_net)
    inference = NPE_C(prior=prior, density_estimator=estimator)
    inference.append_simulations(theta, x, exclude_invalid_x=False).train(
        max_num_epochs=1
    )
    proposal = inference.build_posterior().set_default_x(x[:1])

    inference.append_simulations(theta, x, proposal=proposal, exclude_invalid_x=False)
