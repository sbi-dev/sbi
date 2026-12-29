# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

from dataclasses import asdict

import pytest
import torch
from torch import eye, ones, randn_like, tensor, zeros
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal
from torch.testing import assert_close

from sbi.inference import NLE_A, NPE_C, NRE_A
from sbi.inference.posteriors import (
    DirectPosterior,
    EnsemblePosterior,
    ImportanceSamplingPosterior,
    MCMCPosterior,
)
from sbi.inference.posteriors.base_posterior import NeuralPosterior
from sbi.inference.posteriors.posterior_parameters import MCMCPosteriorParameters
from sbi.neural_nets import posterior_nn
from sbi.simulators.linear_gaussian import (
    linear_gaussian,
    true_posterior_linear_gaussian_mvn_prior,
)
from sbi.utils import BoxUniform
from sbi.utils.metrics import check_c2st
from tests.test_utils import (
    PosteriorPotential,
    TractablePosterior,
    get_dkl_gaussian_prior,
)


@pytest.mark.slow
@pytest.mark.parametrize(
    "inference_method, num_trials",
    (
        (NPE_C, 1),
        pytest.param(NPE_C, 5, marks=pytest.mark.xfail),
        pytest.param(NLE_A, 1, marks=pytest.mark.mcmc),
        pytest.param(NLE_A, 5, marks=pytest.mark.mcmc),
        pytest.param(NRE_A, 1, marks=pytest.mark.mcmc),
        pytest.param(NRE_A, 5, marks=pytest.mark.mcmc),
    ),
)
def test_c2st_posterior_ensemble_on_linearGaussian(
    inference_method, num_trials, mcmc_params_accurate: MCMCPosteriorParameters
):
    """Test whether EnsemblePosterior infers well a simple example with available
    ground truth.
    """

    num_dim = 2
    ensemble_size = 2
    x_o = zeros(num_trials, num_dim)
    num_samples = 500
    num_simulations = 2000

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

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    # train ensemble components
    posteriors = []
    for _ in range(ensemble_size):
        theta = prior.sample((num_simulations,))
        x = simulator(theta)
        inferer = inference_method(prior)
        inferer.append_simulations(theta, x).train(
            training_batch_size=100,
            max_num_epochs=1 if inference_method == "NPE" and num_trials > 1 else 100,
        )
        posteriors.append(inferer.build_posterior())

    # create ensemble
    posterior = EnsemblePosterior(posteriors)
    posterior.set_default_x(x_o)

    # test sampling and evaluation.
    if isinstance(inferer, (NLE_A, NRE_A)):
        samples = posterior.sample(
            (num_samples,),
            **asdict(mcmc_params_accurate),
        )
    else:
        samples = posterior.sample((num_samples,))

    # Compute the c2st and assert it is near chance level of 0.5.
    check_c2st(
        samples,
        target_samples,
        alg="{} posterior ensemble".format(inference_method.__name__),
    )

    # The mixture density needs normalized posteriors, which MCMC posteriors of NLE
    # and NRE are not.
    if isinstance(inferer, NPE_C):
        map_ = posterior.map(init_method=samples, show_progress_bars=False)
        assert ((map_ - gt_posterior.mean) ** 2).sum() < 0.5

        # For the Gaussian prior, we compute the KLd between ground truth and
        # posterior.
        dkl = get_dkl_gaussian_prior(
            posterior,
            x_o[0],
            likelihood_shift,
            likelihood_cov,
            prior_mean,
            prior_cov,
            num_samples=num_samples,
        )
        max_dkl = 0.15
        assert dkl < max_dkl, (
            f"D-KL={dkl} is more than 2 stds above the average performance."
        )

    # test individual log_prob and map
    posterior.log_prob(samples, individually=True)

    # Test sample_batched
    x_o_batch_dim = 2
    if isinstance(inferer, (NLE_A, NRE_A)):
        # TODO: Implement batched sampling for MCMC methods
        return
    else:
        samples = posterior.sample_batched((10,), ones(x_o_batch_dim, num_dim))

    assert samples.shape == (10, x_o_batch_dim, num_dim), "Sample shape wrong"


@pytest.mark.parametrize(
    "weights, expected_exception",
    [
        (None, None),
        ([0.3, 0.7], None),
        (tensor([0.4, 0.6]), None),
        ({"w1": 0.5, "w2": 0.5}, TypeError),
        (0.5, TypeError),
        ((0.5, 0.5), TypeError),
        ([0.2, 0.3, 0.5], ValueError),
        ([-1.0, 2.0], ValueError),
        ([-1e-50, 1.0], ValueError),
        (tensor([-1e-320, 1.0], dtype=torch.float64), ValueError),
        ([0.0, 0.0], ValueError),
        ([float("nan"), 1.0], ValueError),
        ([float("inf"), 1.0], ValueError),
        (ones(2, 1), ValueError),
    ],
)
def test_ensemble_posterior_weights(weights, expected_exception):
    """Test EnsemblePosterior weight handling for valid and invalid formats."""
    num_dim = 2
    ensemble_size = 2
    num_simulations = 50
    x_o = zeros(1, num_dim)

    prior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))

    posteriors = []
    for _ in range(ensemble_size):
        theta = prior.sample((num_simulations,))
        x = theta + 0.1 * randn_like(theta)
        inferer = NPE_C(prior)
        inferer.append_simulations(theta, x).train(max_num_epochs=1)
        posteriors.append(inferer.build_posterior())

    if expected_exception:
        with pytest.raises(expected_exception):
            EnsemblePosterior(posteriors, weights=weights)
    else:
        posterior = EnsemblePosterior(posteriors, weights=weights)
        posterior.set_default_x(x_o)
        _ = posterior.sample((2,))


@pytest.mark.parametrize(
    "weights, expected, dtype",
    [
        pytest.param(weights, expected, dtype)
        for weights, expected in [
            ([3.0, 1.0], [0.75, 0.25]),
            ([3e38, 3e38], [0.5, 0.5]),
            ([3e38, 1e38], [0.75, 0.25]),
            ([3e38, 0.0], [1.0, 0.0]),
            ([1e-40, 3e-40], [0.25, 0.75]),
        ]
        for dtype in (None, torch.float32, torch.float64)
    ]
    + [
        pytest.param(weights, expected, dtype)
        for weights, expected in [
            ([1e-50, 3e-50], [0.25, 0.75]),
            ([1e-320, 3e-320], [0.25, 0.75]),
            ([1e-320, 0.0], [1.0, 0.0]),
            ([1e308, 1e308], [0.5, 0.5]),
            ([1e308, 0.0], [1.0, 0.0]),
        ]
        for dtype in (None, torch.float64)
    ],
)
def test_ensemble_weights_stable_under_rescaling(weights, expected, dtype):
    """Finite relative weights must give the same mixture at a different scale."""
    prior = MultivariateNormal(zeros(1), 10 * eye(1))
    components = MultivariateNormal(tensor([[-2.0], [2.0]]), eye(1))
    posteriors = [
        TractablePosterior(PosteriorPotential(MultivariateNormal(mean, eye(1)), prior))
        for mean in components.mean
    ]
    relative_weights = weights if dtype is None else tensor(weights, dtype=dtype)
    ensemble = EnsemblePosterior(posteriors, weights=relative_weights)
    ensemble.set_default_x(zeros(1, 1))
    theta = tensor([[-2.0], [0.0], [2.0]])
    expected_weights = tensor(expected)
    # Evaluate the known mixture directly; zero-weight components contribute zero.
    expected_log_prob = (
        (components.log_prob(theta[:, None, :]).exp() * expected_weights)
        .sum(dim=-1)
        .log()
    )

    assert ensemble.weights.dtype == torch.float32
    assert_close(ensemble.weights, expected_weights)
    assert_close(ensemble.log_prob(theta), expected_log_prob)
    samples = ensemble.sample((8,))
    assert samples.shape == (8, 1)
    assert torch.isfinite(samples).all()

    ensemble.weights = [1.0, 1.0]
    ensemble.weights = relative_weights
    assert_close(ensemble.weights, expected_weights)
    assert_close(ensemble.log_prob(theta), expected_log_prob)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_ensemble_weights_accept_mps_tensor():
    """Transfer accelerator weights before converting them to double precision."""
    prior = MultivariateNormal(zeros(1), 10 * eye(1))
    posteriors = [
        TractablePosterior(
            PosteriorPotential(MultivariateNormal(tensor([mean]), eye(1)), prior)
        )
        for mean in (-2.0, 2.0)
    ]
    ensemble = EnsemblePosterior(posteriors, weights=tensor([3.0, 1.0], device="mps"))
    assert_close(ensemble.weights, tensor([0.75, 0.25]))
    ensemble.weights = tensor([1.0, 3.0], device="mps")
    assert_close(ensemble.weights, tensor([0.25, 0.75]))


class _GaussianShiftPotential(PosteriorPotential):
    """Potential whose MAP is at the bound `x`."""

    def __call__(self, theta, track_gradients=True):
        return -((theta - self.x_o) ** 2).sum(dim=-1)


class _GaussianShiftPosterior(TractablePosterior):
    """Posterior whose density is its potential at `x`."""

    def log_prob(self, theta, x=None, track_gradients=False):
        return self.potential(theta, x=x, track_gradients=track_gradients)


def test_ensemble_map_uses_default_x():
    """`map()` must use the default `x` for both the joint and the individual MAP."""
    num_dim = 2
    ensemble_size = 2
    prior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))
    posterior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))

    posteriors = [
        _GaussianShiftPosterior(_GaussianShiftPotential(posterior, prior))
        for _ in range(ensemble_size)
    ]
    ensemble = EnsemblePosterior(posteriors)
    with pytest.raises(ValueError, match="default has not been set"):
        ensemble.map()
    x_o = 2.0 * ones(1, num_dim)
    ensemble.set_default_x(x_o)

    map_kwargs = {
        "num_iter": 100,
        "num_to_optimize": 2,
        "learning_rate": 0.1,
        "init_method": zeros(1, num_dim),
        "show_progress_bars": False,
    }

    log_weights, maps = ensemble.map(individually=True, **map_kwargs)
    assert log_weights.shape == (ensemble_size, 1)
    assert_close(maps, x_o.expand(ensemble_size, -1, -1), atol=0.01, rtol=0)

    # A stale cached MAP is returned unless `force_update` reaches the components.
    stale = -ones(1, num_dim)
    for component in posteriors:
        component._map = stale
    _, maps = ensemble.map(individually=True, **map_kwargs)
    assert_close(maps, stale.expand(ensemble_size, -1, -1))
    _, maps = ensemble.map(individually=True, force_update=True, **map_kwargs)
    assert_close(maps, x_o.expand(ensemble_size, -1, -1), atol=0.01, rtol=0)

    assert_close(ensemble.map(**map_kwargs), x_o, atol=0.01, rtol=0)
    assert_close(ensemble.map(force_update=True, **map_kwargs), x_o, atol=0.01, rtol=0)

    with pytest.raises(ValueError, match=r"supported\. Use `\.set_default_x\(\)`"):
        ensemble.map(x=x_o, individually=True)

    with pytest.raises(ValueError, match=r"supported\. Use `\.set_default_x\(\)`"):
        ensemble.map(x=x_o)


def _posterior_with_x_shape(x_event_shape=None):
    """Return an untrained direct posterior, which declares `x_event_shape`, or for
    None a posterior with a hand-written potential, which declares no shape."""
    gaussian = MultivariateNormal(zeros(2), eye(2))
    if x_event_shape is None:
        return TractablePosterior(_GaussianShiftPotential(gaussian, gaussian))
    estimator = posterior_nn("maf", hidden_features=8, num_transforms=1)(
        gaussian.sample((10,)), torch.randn(10, *x_event_shape)
    )
    return DirectPosterior(estimator, gaussian)


def test_ensemble_takes_the_observation_shape_its_components_declare():
    """Components without a declared shape do not decide it, in either order, and
    components that declare different shapes cannot form an ensemble."""
    unknown, known = _posterior_with_x_shape(), _posterior_with_x_shape((2, 3))
    for components in ([unknown, known], [known, unknown]):
        assert EnsemblePosterior(components)._process_x(zeros(2, 3)).shape == (1, 2, 3)
    with pytest.raises(ValueError, match="disagree on the shape of one observation"):
        EnsemblePosterior([known, _posterior_with_x_shape((2, 4))])


def test_ensemble_set_default_x_keeps_defaults_after_rejection():
    """A rejected `x` leaves every default and cached MAP in place. An accepted one
    replaces the defaults and clears every MAP."""
    components = [_posterior_with_x_shape(), _posterior_with_x_shape((1, 2))]
    ensemble = EnsemblePosterior(components)
    old = zeros(1, 1, 2)
    ensemble.set_default_x(old)
    for posterior in components:
        posterior._map = zeros(1, 2)

    with pytest.raises(ValueError, match="one observation has shape"):
        ensemble.set_default_x(zeros(2, 2))
    for posterior in [ensemble, *components]:
        assert torch.equal(posterior.default_x, old)
    assert all(posterior._map is not None for posterior in components)

    new = ones(1, 1, 2)
    ensemble.set_default_x(new)
    for posterior in [ensemble, *components]:
        assert torch.equal(posterior.default_x, new)
    assert all(posterior._map is None for posterior in components)


def test_ensemble_uses_the_default_x_its_posteriors_share():
    """The ensemble has no default `x` of its own, so posteriors with different
    defaults raise instead of being mixed."""
    components = [_posterior_with_x_shape((2,)) for _ in range(2)]
    ensemble = EnsemblePosterior(components)
    assert ensemble.default_x is None

    ensemble.default_x = zeros(1, 2)
    assert ensemble.sample((3,)).shape == (3, 2)

    components[0].set_default_x(ones(1, 2))
    with pytest.raises(ValueError, match="do not all use the same observation"):
        _ = ensemble.default_x
    with pytest.raises(ValueError, match="do not all use the same observation"):
        ensemble.sample((3,))


def test_ensemble_to_keeps_default_x():
    """`to()` moves the posteriors, which keep the default `x`."""
    prior = BoxUniform(-ones(2), ones(2))
    theta = prior.sample((100,))
    x = theta + 0.1 * randn_like(theta)
    posteriors = []
    for _ in range(2):
        trainer = NPE_C(prior, show_progress_bars=False)
        trainer.append_simulations(theta, x).train(max_num_epochs=1)
        posteriors.append(trainer.build_posterior())
    ensemble = EnsemblePosterior(posteriors)
    x_o = ones(1, 2)
    ensemble.set_default_x(x_o)

    ensemble.to("cpu")

    assert_close(ensemble.default_x, x_o)
    assert ensemble.sample((2,)).shape == (2, 2)


def test_ensemble_log_prob_is_the_weighted_mixture():
    """`log_prob()` and `potential()` are the mixture density, with the weights set
    after construction, and support gradients."""
    prior = MultivariateNormal(zeros(1), 10 * eye(1))
    components = MultivariateNormal(tensor([[-2.0], [2.0]]), eye(1))
    posteriors = [
        TractablePosterior(PosteriorPotential(MultivariateNormal(mean, eye(1)), prior))
        for mean in components.mean
    ]
    ensemble = EnsemblePosterior(posteriors, weights=[3.0, 1.0])
    ensemble.set_default_x(zeros(1, 1))
    theta = tensor([[-2.0], [2.0]], requires_grad=True)
    expected = MixtureSameFamily(Categorical(tensor([3.0, 1.0])), components)
    assert_close(ensemble.log_prob(theta), expected.log_prob(theta))

    ensemble.weights = [1.0, 3.0]

    expected = MixtureSameFamily(Categorical(tensor([1.0, 3.0])), components)
    assert_close(ensemble.log_prob(theta), expected.log_prob(theta))
    potential = ensemble.potential(theta, track_gradients=True)
    assert_close(potential, expected.log_prob(theta))
    (gradient,) = torch.autograd.grad(potential.sum(), theta)
    assert gradient[0] > 0 > gradient[1]

    with pytest.raises(ValueError, match="norm_posterior=False"):
        ensemble.log_prob(theta, norm_posterior=False)
    with pytest.raises(AttributeError, match=r"Use `ensemble.potential\(theta, x\)`"):
        _ = ensemble.potential_fn

    # A posterior with weight zero adds nothing, also where its density is infinite.
    posteriors[0].log_prob = lambda theta, **kwargs: torch.full((2,), torch.inf)
    ensemble.weights = [0.0, 1.0]
    assert_close(ensemble.log_prob(theta), posteriors[1].log_prob(theta))


def test_ensemble_mixture_density_raises_for_unnormalized_posteriors():
    """MCMC posteriors know their density up to a constant, which would skew the
    weights of the mixture. Sampling and the individual values do not need it."""
    prior = MultivariateNormal(zeros(1), eye(1))
    potential = PosteriorPotential(prior, prior)
    tractable, mcmc = TractablePosterior(potential), MCMCPosterior(potential, prior)
    ensemble = EnsemblePosterior([tractable, mcmc]).set_default_x(zeros(1, 1))
    theta = zeros(2, 1)

    assert not ensemble._log_prob_is_normalized(1)
    for evaluate in (
        lambda: ensemble.log_prob(theta),
        lambda: ensemble.potential(theta),
        lambda: ensemble.map(num_iter=1, init_method=theta),
    ):
        with pytest.raises(ValueError, match="posteriors of type MCMCPosterior know"):
            evaluate()
    assert EnsemblePosterior([tractable, ensemble])._log_prob_is_normalized(1) is False

    # Without weight, the MCMC posterior is not part of the mixture.
    ensemble.weights = [1.0, 0.0]
    assert_close(ensemble.log_prob(theta), tractable.log_prob(theta, x=zeros(1, 1)))


def test_ensemble_sample_checks_x_before_any_posterior_samples():
    """A posterior that takes one observation rejects two before MCMC has run."""
    gaussian = MultivariateNormal(zeros(2), eye(2))
    estimator = posterior_nn("maf", hidden_features=8, num_transforms=1)(
        gaussian.sample((10,)), torch.randn(10, 2)
    )
    mcmc = MCMCPosterior(PosteriorPotential(gaussian, gaussian), gaussian)
    ensemble = EnsemblePosterior([mcmc, DirectPosterior(estimator, gaussian)])

    with pytest.raises(ValueError, match="takes one observation"):
        ensemble.sample((2,), x=zeros(2, 2))
    assert mcmc._posterior_sampler is None


def test_ensemble_as_proposal():
    """A trainer takes an ensemble as the proposal of a second round."""
    prior = MultivariateNormal(zeros(2), eye(2))
    theta = prior.sample((50,))
    components = [_posterior_with_x_shape((2,)) for _ in range(2)]
    proposal = EnsemblePosterior(components).set_default_x(zeros(1, 2))

    trainer = NPE_C(prior, show_progress_bars=False)
    trainer.append_simulations(theta, theta + 0.1 * randn_like(theta))
    trainer.train(max_num_epochs=1)
    theta = proposal.sample((50,))
    trainer.append_simulations(theta, theta + 0.1 * randn_like(theta), proposal)
    trainer.train(max_num_epochs=1)

    assert trainer.build_posterior().sample((2,), x=zeros(1, 2)).shape == (2, 2)


def test_nested_ensemble():
    """An ensemble is a posterior that an ensemble can hold."""
    prior = MultivariateNormal(zeros(1), 10 * eye(1))
    inner = EnsemblePosterior([
        _BatchedTractablePosterior(
            PosteriorPotential(MultivariateNormal(tensor([mean]), eye(1)), prior)
        )
        for mean in [-2.0, 2.0]
    ])
    third = _BatchedTractablePosterior(
        PosteriorPotential(MultivariateNormal(zeros(1), eye(1)), prior)
    )
    ensemble = EnsemblePosterior([inner, third], weights=[2.0, 1.0])
    ensemble.set_default_x(zeros(1, 1))
    theta = tensor([[-2.0], [0.0], [2.0]])

    expected = MixtureSameFamily(
        Categorical(torch.ones(3)),
        MultivariateNormal(tensor([[-2.0], [2.0], [0.0]]), eye(1)),
    )
    assert_close(ensemble.log_prob(theta), expected.log_prob(theta))
    assert ensemble.sample((2, 3)).shape == (2, 3, 1)
    assert ensemble.sample_batched((2, 3), x=zeros(4, 1)).shape == (2, 3, 4, 1)


class _BatchedTractablePosterior(TractablePosterior):
    def sample_batched(self, sample_shape, x, **kwargs):
        return self.potential_fn.posterior.sample((*sample_shape, x.shape[0]))


@pytest.mark.parametrize("method", ["sample", "sample_batched"])
def test_ensemble_samples_are_not_sorted_by_component(method: str):
    """Every row of a multi-dimensional `sample_shape` must mix the components."""
    prior = MultivariateNormal(zeros(1), 10 * eye(1))
    posteriors = [
        _BatchedTractablePosterior(
            PosteriorPotential(MultivariateNormal(tensor([mean]), 0.01 * eye(1)), prior)
        )
        for mean in [-2.0, 2.0]
    ]
    ensemble = EnsemblePosterior(posteriors)

    samples = getattr(ensemble, method)((10, 100), x=zeros(1, 1))

    assert ((samples < 0).any(dim=1) & (samples > 0).any(dim=1)).all()


def test_ensemble_sample_batched_draws_the_posterior_per_observation():
    """One sample for each of many observations comes from both posteriors."""
    prior = MultivariateNormal(zeros(1), 10 * eye(1))
    posteriors = [
        _BatchedTractablePosterior(
            PosteriorPotential(MultivariateNormal(tensor([mean]), 0.01 * eye(1)), prior)
        )
        for mean in [-2.0, 2.0]
    ]
    ensemble = EnsemblePosterior(posteriors)

    samples = ensemble.sample_batched((1,), x=zeros(50, 1))

    assert (samples < 0).any() and (samples > 0).any()


@pytest.mark.mcmc
def test_ensemble_sample_batched_rejects_latest_sample():
    """A posterior gets other observations in every call, so its chains cannot
    continue those of the last call. Other init strategies sample."""
    gaussian = MultivariateNormal(zeros(2), eye(2))
    mcmc = MCMCPosterior(PosteriorPotential(gaussian, gaussian), gaussian)
    ensemble = EnsemblePosterior([mcmc, mcmc])
    x = zeros(3, 2)

    with pytest.raises(ValueError, match="asks each posterior for other observations"):
        ensemble.sample_batched((1,), x=x, init_strategy="latest_sample")
    samples = ensemble.sample_batched(
        (1,), x=x, method="slice_np_vectorized", warmup_steps=1
    )
    assert samples.shape == (1, 3, 2)


def test_ensemble_log_prob_batched_is_the_mixture_under_each_observation():
    """Each column of `log_prob_batched()` equals `log_prob()` for its observation."""
    gaussian = MultivariateNormal(zeros(2), eye(2))
    build = posterior_nn("maf", hidden_features=8, num_transforms=1)
    posteriors = [
        DirectPosterior(build(gaussian.sample((10,)), torch.randn(10, 2)), gaussian)
        for _ in range(2)
    ]
    ensemble = EnsemblePosterior(posteriors, weights=[3.0, 1.0])
    theta, x = torch.randn(5, 3, 2), torch.randn(3, 2)

    log_probs = ensemble.log_prob_batched(theta, x=x)

    assert log_probs.shape == (5, 3)
    for b in range(3):
        expected = ensemble.log_prob(theta[:, b], x=x[b : b + 1])
        assert_close(log_probs[:, b], expected, rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError, match="norm_posterior=False"):
        ensemble.log_prob_batched(theta, x=x, norm_posterior=False)


class _TimedOutTractablePosterior(TractablePosterior):
    """Returns 3 samples, like a sampler that timed out with partial results."""

    def sample(self, sample_shape, x=None, **kwargs):
        return self.potential_fn.posterior.sample((3,))

    def sample_batched(self, sample_shape, x, **kwargs):
        return self.potential_fn.posterior.sample((3, x.shape[0]))


@pytest.mark.parametrize("method", ["sample", "sample_batched"])
def test_ensemble_raises_for_partial_samples(method: str):
    """Partial samples, e.g., after a timeout, would not follow the weights."""
    prior = MultivariateNormal(zeros(1), eye(1))
    potential = PosteriorPotential(MultivariateNormal(zeros(1), eye(1)), prior)
    ensemble = EnsemblePosterior([_TimedOutTractablePosterior(potential)] * 2)

    with pytest.raises(ValueError, match="Partial samples would not follow"):
        getattr(ensemble, method)((10, 10), x=zeros(1, 1))


@pytest.mark.parametrize("method", ["sample", "sample_batched"])
def test_ensemble_zero_samples(method: str):
    """A zero-sample request returns an empty tensor shaped like a non-empty one."""
    gaussian = MultivariateNormal(zeros(2), eye(2))
    estimator = posterior_nn("maf", hidden_features=8, num_transforms=1)(
        gaussian.sample((10,)), torch.randn(10, 2)
    )
    ensemble = EnsemblePosterior([DirectPosterior(estimator, gaussian)] * 2)
    x = zeros(3, 2) if method == "sample_batched" else zeros(1, 2)

    samples = getattr(ensemble, method)((0, 5), x=x)

    assert samples.shape == (0, 5, *getattr(ensemble, method)((1,), x=x).shape[1:])


class _BatchedTractablePosterior(TractablePosterior):
    def sample_batched(self, sample_shape, x, **kwargs):
        return self.potential_fn.posterior.sample((*sample_shape, x.shape[0]))


class _UnusablePosterior(TractablePosterior):
    """Raises on every call that a posterior of weight zero must not get."""

    def sample(self, *args, **kwargs):
        raise RuntimeError("sample() called")

    def sample_batched(self, *args, **kwargs):
        raise RuntimeError("sample_batched() called")

    def log_prob(self, *args, **kwargs):
        raise RuntimeError("log_prob() called")

    def log_prob_batched(self, *args, **kwargs):
        raise RuntimeError("log_prob_batched() called")


def test_ensemble_never_calls_a_posterior_of_weight_zero():
    gaussian = MultivariateNormal(zeros(2), eye(2))
    potential = PosteriorPotential(gaussian, gaussian)
    ensemble = EnsemblePosterior(
        [_BatchedTractablePosterior(potential), _UnusablePosterior(potential)],
        weights=[1.0, 0.0],
    )
    x, theta = zeros(1, 2), torch.randn(4, 2)

    assert ensemble.sample((5,), x=x).shape == (5, 2)
    assert ensemble.sample_batched((5,), x=zeros(3, 2)).shape == (5, 3, 2)
    assert_close(ensemble.log_prob(theta, x=x), gaussian.log_prob(theta))


def test_ensemble_rejects_importance_weighted_samples():
    """Raw importance samples come with weights, which the ensemble cannot mix. It
    says so before sampling, also when a posterior would draw zero samples."""
    gaussian = MultivariateNormal(zeros(2), eye(2))
    potential = PosteriorPotential(gaussian, gaussian)
    sir = ImportanceSamplingPosterior(potential, gaussian)
    raw = ImportanceSamplingPosterior(potential, gaussian, method="importance")

    with pytest.raises(ValueError, match="method='sir'"):
        EnsemblePosterior([sir, raw]).sample((1,), x=zeros(1, 2))
    with pytest.raises(ValueError, match="method='sir'"):
        EnsemblePosterior([sir, sir]).sample((1,), x=zeros(1, 2), method="importance")
    # Without weight, the raw posterior is never asked.
    ensemble = EnsemblePosterior([sir, raw], weights=[1.0, 0.0])
    assert ensemble.sample((3,), x=zeros(1, 2)).shape == (3, 2)


def test_ensemble_inherits_only_known_members_of_neural_posterior():
    """The ensemble does not call `NeuralPosterior.__init__()`, so it can inherit
    only members that work without the state of the base class. A new member of
    `NeuralPosterior` fails here: override it in the ensemble, or add it to this set
    if it needs none of `potential_fn`, `_x`, `_device` and `_map`."""
    inherited = {
        name
        for name in vars(NeuralPosterior)
        if name not in vars(EnsemblePosterior)
        and name not in ("__module__", "__dict__", "__weakref__", "__doc__")
    }
    stateless = {
        "_cached_value",
        "_check_num_observations",
        "_map_inits",
        "_one_observation_hint",
        "_resolve_x",
        "_theta_batched",
        "_x_else_default_x",
        "_x_from_potential",
        "__getstate__",
        "__str__",
        "load",
        "save",
    }
    # They need the state of the base class; the ensemble never calls them.
    never_called = {
        "_assert_finite_x",
        "_bind_iid",
        "_cached_leakage_factor",
        "_calculate_map",
    }
    assert inherited == stateless | never_called
