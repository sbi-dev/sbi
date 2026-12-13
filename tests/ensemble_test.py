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
from sbi.inference.posteriors import DirectPosterior, EnsemblePosterior
from sbi.inference.posteriors.posterior_parameters import MCMCPosteriorParameters
from sbi.inference.potentials.posterior_based_potential import PosteriorBasedPotential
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
    _ = posterior.potential(samples)

    # Compute the c2st and assert it is near chance level of 0.5.
    check_c2st(
        samples,
        target_samples,
        alg="{} posterior ensemble".format(inference_method.__name__),
    )

    map_ = posterior.map(init_method=samples, show_progress_bars=False)
    assert ((map_ - gt_posterior.mean) ** 2).sum() < 0.5

    # Checks for log_prob()
    # For the Gaussian prior, we compute the KLd between ground truth and posterior.
    # This step is skipped for NLE since the probabilities are not normalised.
    if isinstance(inferer, (NPE_C, NRE_A)):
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
        ([0.0, 0.0], ValueError),
        ([float("nan"), 1.0], ValueError),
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


class _GaussianShiftPotential(PosteriorPotential):
    """Potential whose MAP is at the bound `x`."""

    def __call__(self, theta, track_gradients=True):
        return -((theta - self.x_o) ** 2).sum(dim=-1)


class _UnnormalizedPotential(PosteriorPotential):
    """A normalized posterior potential plus a constant that it misses."""

    def __init__(self, posterior, prior, missing_constant):
        super().__init__(posterior, prior)
        self.missing_constant = missing_constant
        self.estimates = []

    def __call__(self, theta, track_gradients=True):
        return super().__call__(theta, track_gradients) + self.missing_constant

    def log_normalization_constant(self, num_samples):
        self.estimates.append(num_samples)
        return torch.as_tensor(self.missing_constant, device=self.device)


class _UnnormalizedLogProbPosterior(TractablePosterior):
    """Emulates MCMC posteriors: `log_prob()` returns the raw potential."""

    def log_prob_is_normalized(self, x=None):
        return False

    def log_prob(self, theta):
        return self.potential_fn(torch.as_tensor(theta), track_gradients=False)


class _DifferentDensityPosterior(TractablePosterior):
    """A normalized density that is not its potential, like a fitted VI `q`."""

    def __init__(self, density, prior, potential_density):
        super().__init__(_UnnormalizedPotential(potential_density, prior, 0.0))
        self.density = density

    def log_prob(self, theta, x=None, track_gradients=False):
        return self.density.log_prob(torch.as_tensor(theta))


def test_ensemble_map_uses_default_x():
    """`map()` must use the default `x` for both the joint and the individual MAP."""
    num_dim = 2
    ensemble_size = 2
    prior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))
    posterior = MultivariateNormal(loc=zeros(num_dim), covariance_matrix=eye(num_dim))

    posteriors = [
        TractablePosterior(_GaussianShiftPotential(posterior, prior))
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
    replaces the defaults and clears every MAP, the ensemble's included."""
    components = [_posterior_with_x_shape(), _posterior_with_x_shape((1, 2))]
    ensemble = EnsemblePosterior(components)
    posteriors = [ensemble, *components]
    old = zeros(1, 1, 2)
    ensemble.set_default_x(old)
    for posterior in posteriors:
        posterior._map = zeros(1, 2)

    with pytest.raises(ValueError, match="one observation has shape"):
        ensemble.set_default_x(zeros(2, 2))
    for posterior in posteriors:
        assert torch.equal(posterior.default_x, old)
        assert posterior._map is not None

    new = ones(1, 1, 2)
    ensemble.set_default_x(new)
    for posterior in posteriors:
        assert torch.equal(posterior.default_x, new)
        assert posterior._map is None


def test_ensemble_to_keeps_default_x():
    """`to()` rebuilds the ensemble and must keep its default `x`."""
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


def test_ensemble_potential_follows_weight_change():
    """`potential()` must use the weights set after construction."""
    prior = MultivariateNormal(zeros(1), 10 * eye(1))
    components = MultivariateNormal(tensor([[-2.0], [2.0]]), eye(1))
    posteriors = [
        TractablePosterior(PosteriorPotential(MultivariateNormal(mean, eye(1)), prior))
        for mean in components.mean
    ]
    ensemble = EnsemblePosterior(posteriors, weights=[3.0, 1.0])
    ensemble.set_default_x(zeros(1, 1))
    theta = tensor([[-2.0], [2.0]])
    # Replaces `potential_fn` with a bound copy, which must follow the change too.
    ensemble.potential(theta)

    ensemble.weights = [1.0, 3.0]

    expected = MixtureSameFamily(Categorical(tensor([1.0, 3.0])), components)
    assert_close(ensemble.potential(theta), expected.log_prob(theta))


def test_ensemble_normalizes_components_before_mixing():
    """Components with different missing constants must not skew the weights."""
    prior = MultivariateNormal(zeros(1), 10 * eye(1))
    components = MultivariateNormal(tensor([[-2.0], [2.0]]), 0.25 * eye(1))
    component_dists = [
        MultivariateNormal(tensor([mean]), 0.25 * eye(1)) for mean in (-2.0, 2.0)
    ]
    posteriors = [
        _UnnormalizedLogProbPosterior(_UnnormalizedPotential(dist, prior, missing))
        for dist, missing in zip(component_dists, [0.0, 3.0], strict=True)
    ]
    ensemble = EnsemblePosterior(posteriors, weights=[1.0, 3.0])
    ensemble.set_default_x(zeros(1, 1))
    theta = tensor([[-2.0], [0.0], [2.0]])

    expected = MixtureSameFamily(Categorical(tensor([0.25, 0.75])), components)

    assert_close(ensemble.potential(theta), expected.log_prob(theta))
    assert_close(ensemble.log_prob(theta), expected.log_prob(theta))
    log_weights, log_probs = ensemble.log_prob(theta, individually=True)
    assert_close(log_weights, torch.log(tensor([[0.25], [0.75]])))
    assert_close(
        log_probs, torch.vstack([dist.log_prob(theta) for dist in component_dists])
    )


def test_ensemble_uses_component_density_not_its_potential():
    """A normalized component density, like a fitted VI `q`, must not be replaced
    by its potential, which can be a different distribution."""
    prior = MultivariateNormal(zeros(1), 10 * eye(1))
    densities = [
        MultivariateNormal(tensor([[mean]]), 0.25 * eye(1)) for mean in [-2.0, 2.0]
    ]
    potential_densities = [densities[1], densities[0]]
    posteriors = [
        _DifferentDensityPosterior(density, prior, potential_density)
        for density, potential_density in zip(
            densities, potential_densities, strict=True
        )
    ]
    ensemble = EnsemblePosterior(posteriors)
    ensemble.set_default_x(zeros(1, 1))
    theta = tensor([[-2.0], [0.0], [2.0]])

    expected = torch.log(tensor([[0.5], [0.5]])) + torch.vstack([
        density.log_prob(theta) for density in densities
    ])

    assert_close(ensemble.log_prob(theta), torch.logsumexp(expected, dim=0))


def test_ensemble_raises_for_non_finite_component_normalizer():
    """An unavailable normalizer must raise instead of poisoning the mixture."""
    prior = MultivariateNormal(zeros(1), 10 * eye(1))
    potential = _UnnormalizedPotential(
        MultivariateNormal(zeros(1), 0.25 * eye(1)), prior, float("nan")
    )
    ensemble = EnsemblePosterior([_UnnormalizedLogProbPosterior(potential)])
    ensemble.set_default_x(zeros(1, 1))

    with pytest.raises(ValueError, match="finite log normalizing constant"):
        ensemble.log_prob(zeros(1))


def test_posterior_potential_leaves_iid_constant_to_the_ensemble():
    """Several iid observations need one constant per observation, so no single
    constant is returned, even under an unbounded prior."""
    prior = MultivariateNormal(zeros(2), eye(2))
    theta = prior.sample((20,))
    estimator = posterior_nn("mdn")(theta, randn_like(theta))
    potential = PosteriorBasedPotential(estimator, prior)

    single = potential.bind(zeros(1, 2)).log_normalization_constant(10)
    multi = potential.bind(zeros(3, 2), x_is_iid=True).log_normalization_constant(10)

    assert_close(single, zeros(()))
    assert multi is None


def test_ensemble_log_prob_takes_sample_dimensions():
    """`theta` can hold sample dimensions that the mixture must keep."""
    prior = MultivariateNormal(zeros(1), 10 * eye(1))
    components = [MultivariateNormal(tensor([mean]), eye(1)) for mean in (-1.0, 1.0)]
    ensemble = EnsemblePosterior([
        _DifferentDensityPosterior(component, prior, component)
        for component in components
    ])
    ensemble.set_default_x(zeros(1, 1))
    theta = tensor([[[0.0], [1.0]], [[-1.0], [2.0]]])

    expected = torch.logsumexp(
        torch.stack([component.log_prob(theta) for component in components]), dim=0
    ) + torch.log(tensor(0.5))

    assert_close(ensemble.log_prob(theta), expected)


def test_ensemble_reuses_component_normalizers_between_calls():
    """`log_prob()` and `potential()` need different components, but neither
    estimates a component that the other one estimated already."""
    prior = MultivariateNormal(zeros(1), 10 * eye(1))
    component = MultivariateNormal(tensor([[2.0]]), 0.25 * eye(1))
    unnormalized = _UnnormalizedPotential(component, prior, 3.0)
    ensemble = EnsemblePosterior([
        _DifferentDensityPosterior(component, prior, component),
        _UnnormalizedLogProbPosterior(unnormalized),
    ])
    ensemble.set_default_x(zeros(1, 1))
    theta = tensor([[-2.0], [0.0], [2.0]])

    ensemble.log_prob(theta)
    ensemble.potential(theta)
    ensemble.log_prob(theta)

    assert len(unnormalized.estimates) == 1


def test_posterior_potential_returns_one_constant_per_observation():
    """A potential that pairs `theta` with one observation per row misses one
    constant per observation, not their mean."""
    prior = BoxUniform(-ones(2), ones(2))
    theta = prior.sample((20,))
    estimator = posterior_nn("mdn")(theta, randn_like(theta))
    bound = PosteriorBasedPotential(estimator, prior).bind(zeros(2, 2))

    assert bound.log_normalization_constant(10).shape == (2,)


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

    with pytest.raises(ValueError, match="of 100 samples"):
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
