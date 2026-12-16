# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import pickle
import warnings
from dataclasses import asdict

import pytest
import torch
from torch import Tensor, eye, ones, zeros
from torch.distributions import Independent, MultivariateNormal, Normal

from sbi.inference import (
    FMPE,
    NPE,
    NPE_A,
    NPE_PFN,
    ImportanceSamplingPosterior,
    MCMCPosterior,
    RejectionPosterior,
    VIPosterior,
    VectorFieldPosterior,
    likelihood_estimator_based_potential,
    ratio_estimator_based_potential,
)
from sbi.inference.posteriors.ensemble_posterior import EnsemblePotential
from sbi.inference.posteriors.filtered_direct_posterior import FilteredDirectPosterior
from sbi.inference.posteriors.posterior_parameters import MCMCPosteriorParameters
from sbi.inference.potentials.base_potential import (
    BasePotential,
    CustomPotentialWrapper,
)
from sbi.inference.potentials.likelihood_based_potential import (
    LikelihoodBasedPotential,
)
from sbi.inference.potentials.posterior_based_potential import (
    PosteriorBasedPotential,
    posterior_estimator_based_potential,
)
from sbi.inference.potentials.vector_field_adaptor import (
    AffineClassifierFreeGuidance,
    AffineClassifierFreeGuidanceConfig,
)
from sbi.inference.potentials.vector_field_potential import VectorFieldBasedPotential
from sbi.neural_nets import (
    classifier_nn,
    likelihood_nn,
    posterior_nn,
    posterior_score_nn,
)
from sbi.neural_nets.embedding_nets import FCEmbedding, PermutationInvariantEmbedding
from sbi.neural_nets.ratio_estimators import RatioEstimator
from sbi.utils import BoxUniform, RestrictedPrior
from sbi.utils.conditional_density_utils import ConditionedPotential
from sbi.utils.sbiutils import ImproperEmpirical
from sbi.utils.user_input_checks import process_prior
from sbi.utils.vector_field_utils import marginalize


@pytest.mark.parametrize(
    "sampling_method",
    [
        ImportanceSamplingPosterior,
        pytest.param(MCMCPosterior, marks=pytest.mark.mcmc),
        RejectionPosterior,
        VIPosterior,
    ],
)
def test_callable_potential(
    sampling_method, mcmc_params_accurate: MCMCPosteriorParameters
):
    """Test whether callable potentials can be used to sample from a Gaussian."""
    dim = 2
    mean = 2.5
    cov = 2.0
    x_o = 1 * ones((dim,))
    target_density = MultivariateNormal(mean * ones((dim,)), cov * eye(dim))

    def potential(theta, x_o):
        return target_density.log_prob(theta + x_o)

    proposal = MultivariateNormal(zeros((dim,)), 5 * eye(dim))

    if sampling_method == ImportanceSamplingPosterior:
        approx_density = sampling_method(
            potential_fn=potential, proposal=proposal, method="sir"
        )
        approx_samples = approx_density.sample((1024,), oversampling_factor=1024, x=x_o)
    elif sampling_method == MCMCPosterior:
        approx_density = sampling_method(potential_fn=potential, proposal=proposal)
        approx_samples = approx_density.sample(
            (1024,), x=x_o, **asdict(mcmc_params_accurate)
        )
    elif sampling_method == VIPosterior:
        approx_density = sampling_method(
            potential_fn=potential, prior=proposal
        ).set_default_x(x_o)
        approx_density = approx_density.train()
        approx_samples = approx_density.sample((1024,))
    elif sampling_method == RejectionPosterior:
        approx_density = sampling_method(
            potential_fn=potential, proposal=proposal
        ).set_default_x(x_o)
        approx_samples = approx_density.sample((1024,))

    sample_mean = torch.mean(approx_samples, dim=0)
    sample_std = torch.std(approx_samples, dim=0)
    assert torch.allclose(sample_mean, torch.as_tensor(mean) - x_o, atol=0.2)
    assert torch.allclose(sample_std, torch.sqrt(torch.as_tensor(cov)), atol=0.1)


def _gaussian_iid_potential_and_posterior():
    """Return the potential of x_i ~ N(theta, I), theta ~ N(0, I) and its posterior."""
    prior = MultivariateNormal(zeros(2), eye(2))

    def potential(theta, x_o):
        likelihood = MultivariateNormal(theta.unsqueeze(1), eye(2))
        return likelihood.log_prob(x_o.unsqueeze(0)).sum(-1) + prior.log_prob(theta)

    def true_posterior(x_o):
        num_trials = x_o.shape[0]
        return MultivariateNormal(
            x_o.sum(0) / (num_trials + 1), eye(2) / (num_trials + 1)
        )

    return prior, potential, true_posterior


def test_importance_posterior_log_prob_after_changing_default_x():
    """The normalization constant must not be reused for another default x, also not
    for more trials of the same value."""
    torch.manual_seed(0)
    prior, potential, true_posterior = _gaussian_iid_potential_and_posterior()
    posterior = ImportanceSamplingPosterior(potential, proposal=prior)
    theta = zeros(1, 2)

    for x_o in [3 * ones(1, 2), zeros(1, 2), zeros(3, 2)]:
        log_prob = posterior.set_default_x(x_o).log_prob(theta)
        assert torch.allclose(log_prob, true_posterior(x_o).log_prob(theta), atol=0.2)


def test_importance_posterior_log_prob_with_many_iid_trials():
    """The normalization constant must not underflow for a sharp potential."""
    torch.manual_seed(0)
    prior, potential, true_posterior = _gaussian_iid_potential_and_posterior()
    x_o = torch.randn(500, 2) + 0.5
    posterior = ImportanceSamplingPosterior(potential, proposal=prior)
    theta = x_o.mean(0, keepdim=True)

    log_prob = posterior.set_default_x(x_o).log_prob(theta)
    assert torch.isfinite(log_prob).all()
    assert torch.allclose(log_prob, true_posterior(x_o).log_prob(theta), atol=0.5)


def test_importance_posterior_normalization_constant_is_estimated_at_given_x():
    """The public estimate must use the x and number of samples it is given, not
    those of the last estimate."""
    torch.manual_seed(0)
    prior, potential, _ = _gaussian_iid_potential_and_posterior()
    posterior = ImportanceSamplingPosterior(potential, proposal=prior)
    x_a, x_b = zeros(1, 2), 3 * ones(1, 2)

    posterior.log_prob(zeros(1, 2), x=x_a)
    posterior.estimate_normalization_constant(x_b, num_samples=1)
    log_z = torch.log(posterior.estimate_normalization_constant(x_b))
    true_log_z = MultivariateNormal(zeros(2), 2 * eye(2)).log_prob(x_b)
    assert torch.allclose(log_z, true_log_z, atol=0.2)


def _quadratic_potential(theta, x_o):
    return -((theta - x_o) ** 2).sum(-1)


def _broadcasting_potential(theta, x_o=None):
    # (N, 1) against (N,) broadcasts to (N, N).
    return MultivariateNormal(zeros(2), eye(2)).log_prob(theta) + theta[:, :1]


def _sample_axis_summed_potential(theta, x_o=None):
    # One value per parameter, (1, 2), instead of one per sample.
    return -(theta**2).sum(0, keepdim=True)


_GAUSS2 = MultivariateNormal(zeros(2), eye(2))


@pytest.mark.parametrize(
    "method, potential, proposal, num_samples",
    [
        ("importance", _quadratic_potential, Normal(zeros(2), ones(2)), 10),
        ("importance", _broadcasting_potential, _GAUSS2, 10),
        ("importance", _sample_axis_summed_potential, _GAUSS2, 2),
        ("importance", _quadratic_potential, _GAUSS2, 0),
        ("sir", _quadratic_potential, _GAUSS2, 0),
    ],
)
def test_importance_posterior_rejects_invalid_inputs(
    method, potential, proposal, num_samples
):
    """An unwrapped multi-dimensional proposal or a broadcasting potential gave
    wrong weights or a cryptic reshape error, and zero samples a cryptic error."""
    posterior = ImportanceSamplingPosterior(potential, proposal=proposal)
    with pytest.raises(ValueError, match="one log-probability|must be positive"):
        posterior.sample((num_samples,), x=zeros(1, 2), method=method)


def test_importance_posterior_pickled_before_log_space_cache():
    """Posteriors pickled by sbi 0.27 saved Z as `_normalization_constant`."""
    proposal = MultivariateNormal(zeros(2), eye(2))
    posterior = ImportanceSamplingPosterior(_quadratic_potential, proposal=proposal)
    del posterior._log_normalization_cache
    posterior._normalization_constant = None

    loaded = pickle.loads(pickle.dumps(posterior))
    assert torch.isfinite(loaded.log_prob(zeros(1, 2), x=zeros(1, 2))).all()


def test_importance_sampling_evaluates_potential_without_gradients():
    """Importance weights are computed without an autograd graph."""
    grad_enabled_in_calls = []

    def potential(theta, x_o):
        grad_enabled_in_calls.append(torch.is_grad_enabled())
        return -0.5 * ((theta - x_o) ** 2).sum(-1)

    proposal = MultivariateNormal(zeros(2), eye(2))
    posterior = ImportanceSamplingPosterior(potential, proposal, method="importance")
    posterior.sample((10,), x=ones(2), show_progress_bars=False)

    assert grad_enabled_in_calls
    assert not any(grad_enabled_in_calls)


def _potential_recording_grad_mode(kind: str):
    """Return a potential of the given kind, its prior and a list that records the
    grad mode inside each evaluation of its network."""
    # A Gaussian prior, so that the prior term has a gradient.
    prior = MultivariateNormal(zeros(2), eye(2))
    theta, x = prior.sample((50,)), prior.sample((50,))
    x_o = zeros(1, 2)
    grad_enabled_in_calls = []

    def record_grad_mode(*args):
        grad_enabled_in_calls.append(torch.is_grad_enabled())

    def custom_potential(theta, x_o):
        record_grad_mode()
        return _quadratic_potential(theta, x_o)

    if kind == "custom":
        return (
            CustomPotentialWrapper(custom_potential, prior, x_o),
            prior,
            grad_enabled_in_calls,
        )
    if kind in ("posterior", "ensemble"):
        estimator = posterior_nn("mdn")(theta, x)
    elif kind == "likelihood":
        estimator = likelihood_nn("mdn")(theta, x)
    elif kind == "ratio":
        estimator = classifier_nn("mlp")(theta, x)
    else:
        estimator = posterior_score_nn()(theta, x)
    for module in estimator.modules():
        module.register_forward_pre_hook(record_grad_mode)

    if kind == "likelihood":
        potential, _ = likelihood_estimator_based_potential(estimator, prior, x_o)
    elif kind == "ratio":
        potential, _ = ratio_estimator_based_potential(estimator, prior, x_o)
    elif kind in ("vector_field", "conditioned"):
        potential = VectorFieldBasedPotential(estimator, prior, x_o=x_o)
    else:
        potential, _ = posterior_estimator_based_potential(estimator, prior, x_o)

    if kind == "ensemble":
        potential = EnsemblePotential(
            [potential, potential], torch.tensor([0.5, 0.5]), prior, x_o
        )
    elif kind == "conditioned":
        potential = ConditionedPotential(potential, zeros(1, 2), dims_to_sample=[0, 1])
    return potential, prior, grad_enabled_in_calls


POTENTIAL_KINDS = (
    "posterior",
    "likelihood",
    "ratio",
    "custom",
    "ensemble",
    "vector_field",
    "conditioned",
)


@pytest.mark.parametrize("kind", POTENTIAL_KINDS)
def test_potential_follows_grad_mode_by_default(kind: str):
    """Without `track_gradients`, a potential tracks gradients as its caller does."""
    potential, prior, grad_enabled_in_calls = _potential_recording_grad_mode(kind)
    theta_o = prior.sample((3,)).requires_grad_()

    assert potential(theta_o).requires_grad
    with torch.no_grad():
        grad_enabled_in_calls.clear()
        assert not potential(theta_o).requires_grad
    # Vector-field log probs need autograd inside the ODE solver.
    if kind not in ("vector_field", "conditioned"):
        assert grad_enabled_in_calls and not any(grad_enabled_in_calls)


@pytest.mark.parametrize("kind", POTENTIAL_KINDS)
def test_potential_track_gradients_overrides_grad_mode(kind: str):
    """An explicit `track_gradients=True` gives the full gradient, including the
    prior term, also inside `torch.no_grad()`."""
    potential, prior, _ = _potential_recording_grad_mode(kind)
    theta_o = prior.sample((3,)).requires_grad_()
    (expected,) = torch.autograd.grad(potential(theta_o).sum(), theta_o)

    with torch.no_grad():
        log_probs = potential(theta_o, track_gradients=True)
    (gradient,) = torch.autograd.grad(log_probs.sum(), theta_o)

    assert torch.allclose(gradient, expected)
    assert not potential(theta_o, track_gradients=False).requires_grad


class _NoGradientsByDefault(CustomPotentialWrapper):
    """A custom potential whose default turns gradients off."""

    def __call__(self, theta, track_gradients=False):
        return super().__call__(theta, track_gradients=track_gradients)


@pytest.mark.parametrize("no_gradients_by_default", [False, True])
def test_rejection_sampling_tracks_gradients_only_to_find_the_max(
    no_gradients_by_default: bool,
):
    """The gradient ascent for the max ratio needs gradients, the accept/reject
    loop does not, whatever the potential's default."""
    grad_enabled_by_batch_size = []

    def potential(theta, x_o):
        grad_enabled_by_batch_size.append((theta.shape[0], torch.is_grad_enabled()))
        return _quadratic_potential(theta, x_o)

    proposal = MultivariateNormal(zeros(2), eye(2))
    potential_fn = (
        _NoGradientsByDefault(potential, prior=proposal)
        if no_gradients_by_default
        else potential
    )
    posterior = RejectionPosterior(
        potential_fn, proposal, num_samples_to_find_max=100, num_iter_to_find_max=5
    )
    posterior.sample((7,), x=ones(2), show_progress_bars=False)

    # 10 points are optimized; the loop draws batches of 7 candidates.
    assert any(enabled for size, enabled in grad_enabled_by_batch_size if size == 10)
    assert not any(enabled for size, enabled in grad_enabled_by_batch_size if size == 7)


def test_map_inside_no_grad():
    """The MAP is found by gradient ascent also when called inside no_grad."""
    torch.manual_seed(0)
    proposal = MultivariateNormal(zeros(2), eye(2))
    posterior = RejectionPosterior(_quadratic_potential, proposal)
    posterior.set_default_x(ones(1, 2))

    with torch.no_grad():
        map_ = posterior.map(num_iter=200, init_method="proposal", learning_rate=0.05)
    assert torch.allclose(map_, ones(1, 2), atol=0.05)


@pytest.mark.parametrize(
    "condition",
    [
        torch.rand(1, 2),
        pytest.param(
            torch.rand(2, 2),
            marks=pytest.mark.xfail(
                raises=ValueError,
                match="Condition with batch size > 1 not supported",
            ),
        ),
    ],
)
def test_conditioned_potential(condition: Tensor):
    potential_fn = CustomPotentialWrapper(
        potential_fn=lambda theta, x_o: theta,
        prior=BoxUniform(low=zeros(2), high=ones(2)),
    )

    ConditionedPotential(potential_fn, condition=condition, dims_to_sample=[0])


def _build_potential(potential_type: str, **kwargs) -> BasePotential:
    """Build a small untrained potential of the given type."""
    prior = BoxUniform(zeros(2), ones(2))
    theta = prior.sample((20,))
    x = torch.randn(20, 2)

    if potential_type == "posterior":
        return PosteriorBasedPotential(posterior_nn("mdn")(theta, x), prior, **kwargs)
    return VectorFieldBasedPotential(posterior_score_nn()(theta, x), prior, **kwargs)


def test_potential_with_1d_prior_gives_one_value_per_theta():
    """Test the potential for a 1-D prior with batch shape (1,).

    Its log prob has shape (N, 1). Added to the (N,) log likelihood, it would
    broadcast to (N, N).
    """
    theta, x = torch.randn(20, 1), torch.randn(20, 2)
    prior = Normal(zeros(1), ones(1))
    independent_prior = Independent(Normal(zeros(1), ones(1)), 1)

    estimator = likelihood_nn("mdn")(theta, x)
    x_o = zeros(1, 2)
    potential = LikelihoodBasedPotential(estimator, prior).bind(x_o)
    reference = LikelihoodBasedPotential(estimator, independent_prior).bind(x_o)

    test_theta = torch.randn(3, 1)
    values = potential(test_theta)
    assert values.shape == (3,)
    assert torch.allclose(values, reference(test_theta))


def test_potential_with_1d_restricted_prior_gives_one_value_per_theta():
    """Test that a theta outside a 1-D restriction does not affect the others."""
    theta, x = torch.randn(20, 1), torch.randn(20, 2)
    prior = RestrictedPrior(Normal(zeros(1), ones(1)), lambda theta: theta > 0.0)
    assert prior.event_shape == (1,)  # VI reads the parameter dimension from it.

    estimator = likelihood_nn("mdn")(theta, x)
    potential = LikelihoodBasedPotential(estimator, prior).bind(zeros(1, 2))

    values = potential(torch.tensor([[-1.0], [0.5], [1.0]]))
    assert values[0] == float("-inf") and values[1:].isfinite().all()


def test_vector_field_potential_keeps_exact_formulas_for_1d_prior():
    """Test that the stored 1-D prior keeps the exact marginal prior.

    The iid and guidance methods choose exact prior formulas by the prior's type and
    fall back to a fitted Gaussian mixture for types they do not know.
    """
    theta, x = torch.randn(20, 1), torch.randn(20, 2)
    prior = Normal(zeros(1), ones(1))
    potential = VectorFieldBasedPotential(posterior_score_nn()(theta, x), prior)

    m, s = torch.tensor(0.7), torch.tensor(0.5)
    test_theta = torch.randn(3, 1)
    marginal = marginalize(potential.prior, m, s).log_prob(test_theta)
    exact = marginalize(prior, m, s).log_prob(test_theta).sum(-1)
    assert torch.allclose(marginal, exact)


@pytest.mark.parametrize("potential_type", ("posterior", "vector_field"))
def test_bind_preserves_estimator(potential_type: str):
    """Test that bind() returns a potential holding the same estimator object.

    The planned x_o NaN-tolerance derivation (ADR 0001) reads the embedding net
    that consumes x through the potential's estimator. A bind() that re-threads
    state by hand and drops or copies the estimator would silently change the
    derived tolerance on the bound potential.
    """
    potential = _build_potential(potential_type)
    bound = potential.bind(zeros(1, 2))

    if potential_type == "posterior":
        assert bound.posterior_estimator is potential.posterior_estimator
    else:
        assert bound.vector_field_estimator is potential.vector_field_estimator

    assert bound is not potential
    assert bound.x_o is not None


def _constant_weight(value: float):
    return lambda t: torch.full_like(t, value)


def test_vector_field_bind_keeps_iid_params():
    """bind() without iid params keeps the configured ones."""
    prior = MultivariateNormal(zeros(2), eye(2))
    estimator = posterior_score_nn()(prior.sample((20,)), torch.randn(20, 2))
    iid_params = {"prior_score_weight": _constant_weight(3.0)}
    potential = VectorFieldBasedPotential(
        estimator, prior, iid_method="fnpe", iid_params=iid_params
    )
    reference = VectorFieldBasedPotential(estimator, prior)
    x_o = torch.randn(2, 2)
    theta = torch.randn(3, 1, 2)
    time = torch.tensor([0.1])

    gradient = potential.bind(x_o, x_is_iid=True).gradient(theta, time)
    expected = reference.bind(
        x_o, x_is_iid=True, iid_method="fnpe", iid_params=iid_params
    ).gradient(theta, time)
    assert torch.allclose(gradient, expected)


def test_vector_field_sample_uses_configured_iid_params():
    """sample() uses the constructor's iid params; overrides apply to one call."""
    prior = MultivariateNormal(zeros(2), eye(2))
    estimator = posterior_score_nn()(prior.sample((20,)), torch.randn(20, 2))
    x_o = torch.randn(2, 2)

    def make_posterior(**iid_kwargs):
        return VectorFieldPosterior(
            prior=prior,
            vector_field_estimator=estimator,
            sample_with="sde",
            iid_method="fnpe",
            **iid_kwargs,
        )

    def draw(posterior, **sample_kwargs):
        torch.manual_seed(0)
        return posterior.sample(
            (10,), x=x_o, steps=5, show_progress_bars=False, **sample_kwargs
        )

    posterior = make_posterior(iid_params={"prior_score_weight": _constant_weight(3.0)})
    reference = draw(posterior)
    assert not torch.allclose(reference, draw(make_posterior()))

    draw(posterior, iid_params={})
    assert torch.equal(draw(posterior), reference)
    draw(posterior, iid_method="gauss")
    assert torch.equal(draw(posterior), reference)


def test_vector_field_potential_marginalizes_1d_prior_exactly():
    """A processed 1-D prior keeps the exact marginal, not a Gaussian mixture fit."""
    prior, _, _ = process_prior(Normal(zeros(1), ones(1)))
    theta = prior.sample((20,))
    potential = VectorFieldBasedPotential(
        posterior_score_nn()(theta, torch.randn(20, 2)), prior
    )
    m, s = torch.tensor(0.7), torch.tensor(0.5)
    t = torch.linspace(-3, 3, 7).unsqueeze(-1)

    exact = marginalize(Normal(zeros(1), ones(1)), m, s).log_prob(t).sum(-1)
    assert torch.allclose(marginalize(potential.prior, m, s).log_prob(t), exact)


def test_x_o_at_construction_warns_and_binds():
    """Test that deprecated constructor x_o warns and behaves like a later bind()."""
    with pytest.warns(FutureWarning, match="Passing `x_o`"):
        potential = _build_potential("posterior", x_o=zeros(1, 2))

    assert potential.x_is_iid is False
    assert torch.isfinite(potential(zeros(1, 2))).all()


def test_factory_x_o_warns_also_when_none():
    """An explicit `x_o=None` warns too: it would shift once `x_o` is removed."""
    prior = BoxUniform(zeros(2), ones(2))
    net = posterior_nn("mdn")(prior.sample((20,)), torch.randn(20, 2))

    with pytest.warns(FutureWarning, match="Passing `x_o`"):
        potential_fn, _ = posterior_estimator_based_potential(net, prior, None)
    assert potential_fn.return_x_o() is None


def test_base_bind_default_for_custom_potentials():
    """Test that a subclass overriding only __call__ survives bind()."""

    class QuadraticPotential(BasePotential):
        def __call__(self, theta: Tensor, track_gradients: bool = True) -> Tensor:
            return -(theta**2).sum(-1)

    potential = QuadraticPotential(prior=BoxUniform(zeros(2), ones(2)))
    bound = potential.bind(zeros(1, 2))

    assert bound is not potential
    assert bound.prior is potential.prior
    assert torch.equal(bound.x_o, zeros(1, 2))
    assert torch.equal(bound(ones(3, 2)), -2 * ones(3))


def test_bind_clears_guidance_by_default():
    """Test that bind() without guidance args clears guidance, like set_x did."""
    potential = _build_potential("vector_field")

    guided = potential.bind(
        zeros(1, 2), guidance_method="classifier_free", guidance_params={"scale": 2.0}
    )
    assert guided.guidance_method == "classifier_free"

    rebound = guided.bind(zeros(1, 2))
    assert rebound.guidance_method is None
    assert rebound.guidance_params is None


def test_ensemble_bind_and_construction_respect_components():
    """Test that the ensemble binds its components and keeps their iid defaults."""
    components = [_build_potential("posterior") for _ in range(2)]
    prior = components[0].prior
    ensemble = EnsemblePotential(
        potential_fns=components,
        weights=torch.tensor([0.5, 0.5]),
        prior=prior,
    )

    bound = ensemble.bind(zeros(1, 2))
    assert all(p.x_is_iid is False for p in bound.potential_fns)

    bound_iid = ensemble.bind(zeros(1, 2), x_is_iid=True)
    assert all(p.x_is_iid is True for p in bound_iid.potential_fns)

    with pytest.warns(FutureWarning, match="Passing `x_o`"):
        constructed = EnsemblePotential(
            potential_fns=components,
            weights=torch.tensor([0.5, 0.5]),
            prior=prior,
            x_o=zeros(1, 2),
        )
    assert all(p.return_x_o() is not None for p in constructed.potential_fns)
    assert torch.isfinite(constructed(zeros(1, 2))).all()


def test_posterior_warns_when_it_uses_x_of_bound_potential():
    """A default `x` taken from a bound potential warns when used, not when built:
    a posterior built from another posterior's (bound) potential is fine."""
    potential = _build_potential("posterior").bind(zeros(1, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        posterior = MCMCPosterior(potential, proposal=potential.prior)
        posterior.potential(zeros(1, 2), x=ones(1, 2))

    match = "uses the `x` bound to its potential"
    with pytest.warns(FutureWarning, match=match):
        assert torch.equal(posterior.default_x, zeros(1, 2))

    # A VI copy keeps the source's state; `set_default_x()` silences the warning.
    vi = VIPosterior(potential, prior=potential.prior)
    with pytest.warns(FutureWarning, match=match):
        _ = VIPosterior(potential, prior=potential.prior, q=vi).default_x
    vi.set_default_x(ones(1, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        posterior.set_default_x(ones(1, 2))
        assert torch.equal(posterior.default_x, ones(1, 2))
        vi_copy = VIPosterior(potential, prior=potential.prior, q=vi)
        assert torch.equal(vi_copy.default_x, ones(1, 2))


def test_set_x_none_clears_observation():
    """Test that set_x(None) clears the observation, as it did before bind()."""
    bound = _build_potential("vector_field").bind(zeros(1, 2))
    assert bound.return_x_o() is not None

    with pytest.warns(FutureWarning):
        bound.set_x(None)
    assert bound.return_x_o() is None


def test_potential_counts_iid_trials_against_the_shape_of_one_observation():
    """With a permutation-invariant embedding, one observation holds 5 trials. Without
    batch dimension, it is one observation, not 5 iid trials."""
    torch.manual_seed(0)
    prior = BoxUniform(-3 * ones(2), 3 * ones(2))
    theta = prior.sample((50,))
    x = theta.unsqueeze(1) + torch.randn(50, 5, 2)
    embedding = PermutationInvariantEmbedding(
        FCEmbedding(2, 8), trial_net_output_dim=8, output_dim=4
    )
    estimator = posterior_nn("mdn", embedding_net=embedding)(theta, x)
    potential_fn, _ = posterior_estimator_based_potential(estimator, prior)

    theta_o = torch.tensor([[0.5, -0.5], [1.0, 1.0]])
    x_o = torch.stack([zeros(5, 2), ones(5, 2), -ones(5, 2)])

    def iid_potential(x_o: Tensor) -> Tensor:
        return potential_fn.bind(x_o, x_is_iid=True)(theta_o, track_gradients=False)

    singles = torch.stack([iid_potential(x_i.unsqueeze(0)) for x_i in x_o])
    assert torch.allclose(iid_potential(x_o[0]), singles[0])
    # iid trials: the sum of single-trial potentials, with the prior counted once.
    expected = singles.sum(0) - 2 * prior.log_prob(theta_o)
    assert torch.allclose(iid_potential(x_o), expected, atol=1e-5)


@pytest.mark.parametrize("estimator", ("posterior", "likelihood", "ratio"))
def test_potential_rejects_x_of_another_shape(estimator: str):
    """Each estimator's potential knows the shape of one observation, so an `x` of
    another shape raises instead of being reshaped or broadcast."""
    prior = BoxUniform(-ones(2), ones(2))
    theta, x = prior.sample((10,)), torch.randn(10, 3)
    if estimator == "posterior":
        net = posterior_nn("mdn")(theta, x)
        potential_fn, _ = posterior_estimator_based_potential(net, prior)
    elif estimator == "likelihood":
        net = likelihood_nn("mdn")(theta, x)
        potential_fn, _ = likelihood_estimator_based_potential(net, prior)
    else:
        net = classifier_nn("mlp")(theta, x)
        potential_fn, _ = ratio_estimator_based_potential(net, prior)

    assert potential_fn.bind(zeros(3)).x_o.shape == (1, 3)
    with pytest.raises(ValueError, match=r"x has shape \(2, 4\), but one observation"):
        potential_fn.bind(zeros(2, 4))


@pytest.mark.parametrize("estimator", ("likelihood", "ratio"))
def test_potential_pairs_one_observation_with_every_theta(estimator: str):
    """Without iid trials, one observation pairs with every theta, as for NPE, and
    gives the iid potential of that observation."""
    prior = BoxUniform(-ones(2), ones(2))
    theta, x = prior.sample((10,)), torch.randn(10, 3)
    if estimator == "likelihood":
        net = likelihood_nn("mdn")(theta, x)
        potential_fn, _ = likelihood_estimator_based_potential(net, prior)
    else:
        net = classifier_nn("mlp")(theta, x)
        potential_fn, _ = ratio_estimator_based_potential(net, prior)

    theta_o = prior.sample((4,))
    paired = potential_fn.bind(x[:1], x_is_iid=False)(theta_o, track_gradients=False)
    iid = potential_fn.bind(x[:1], x_is_iid=True)(theta_o, track_gradients=False)
    assert paired.shape == (4,)
    assert torch.allclose(paired, iid)


def test_posterior_rejects_theta_of_another_width():
    """A theta with fewer entries than the prior has parameters used to broadcast and
    return values without an error."""
    prior = BoxUniform(-ones(2), ones(2))
    theta, x = prior.sample((10,)), torch.randn(10, 3)
    net = likelihood_nn("maf")(theta, x)
    potential_fn, _ = likelihood_estimator_based_potential(net, prior)
    posterior = ImportanceSamplingPosterior(potential_fn, proposal=prior)

    match = r"theta has shape \(4, 1\), but the prior has 2 parameter"
    with pytest.raises(ValueError, match=match):
        posterior.potential(zeros(4, 1), x=zeros(1, 3))


@pytest.mark.parametrize("trainer", (NPE, NPE_A))
def test_posterior_of_npe_without_prior_accepts_theta_of_every_parameter(trainer):
    """NPE without a prior trains silently, warns when it builds the posterior on
    `ImproperEmpirical`, whose event shape must give the number of parameters, else
    the theta check rejects any theta of more than one parameter."""
    theta = torch.rand(100, 3)
    x = theta + 0.1 * torch.randn_like(theta)
    inference = trainer(show_progress_bars=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="No prior was passed")
        inference.append_simulations(theta, x).train(max_num_epochs=1)
    with pytest.warns(UserWarning, match="No prior was passed"):
        posterior = inference.build_posterior()

    assert posterior.prior.event_shape == (3,)
    assert posterior.log_prob(theta[:4], x=x[0]).shape == (4,)


def test_vector_field_posterior_without_prior_rejects_iid_and_guidance():
    """The iid combination and classifier-free guidance use the prior, which the
    improper prior cannot give."""
    theta = torch.rand(100, 2)
    x = theta + 0.1 * torch.randn_like(theta)
    inference = FMPE(show_progress_bars=False)
    inference.append_simulations(theta, x).train(max_num_epochs=1)
    with pytest.warns(UserWarning, match="No prior was passed"):
        posterior = inference.build_posterior(sample_with="sde")

    assert posterior.log_prob(theta[:2], x=x[0]).shape == (2,)
    with pytest.raises(ValueError, match="Several iid observations need the prior"):
        posterior.log_prob(theta[:2], x=x[:3])
    with pytest.raises(ValueError, match="Classifier-free guidance needs the prior"):
        posterior.sample((2,), x=x[0], guidance_method="affine_classifier_free")
    with pytest.raises(ValueError, match="Classifier-free guidance needs the prior"):
        AffineClassifierFreeGuidance(
            inference._neural_net,
            ImproperEmpirical(theta),
            AffineClassifierFreeGuidanceConfig(),
        )


def test_npe_pfn_without_prior_builds_its_default_posterior():
    pytest.importorskip("tabpfn")
    theta = torch.rand(20, 2)
    inference = NPE_PFN(show_progress_bars=False)
    inference.append_simulations(theta, theta)
    with pytest.warns(UserWarning, match="No prior was passed"):
        posterior = inference.build_posterior()

    assert isinstance(posterior, FilteredDirectPosterior)


def _ratio_potential_counting_x_embeddings() -> tuple:
    """Return a ratio potential, its prior, and a list that counts x embeddings."""
    prior = BoxUniform(-ones(2), ones(2))
    theta, x = prior.sample((20,)), torch.randn(20, 3)
    estimator = classifier_nn("mlp", embedding_net_x=FCEmbedding(3, 4))(theta, x)
    calls = []
    estimator.embedding_net_x.register_forward_hook(lambda *_: calls.append(1))
    potential_fn, _ = ratio_estimator_based_potential(estimator, prior)
    return potential_fn, prior, calls


@pytest.mark.parametrize("x_is_iid, num_x", [(True, 1), (True, 3), (False, 1)])
def test_ratio_potential_embeds_x_o_once(x_is_iid: bool, num_x: int):
    """The fixed x_o is embedded once and reused, with the same log ratios as when
    x_o is embedded at every call, and it is embedded again when x_o changes."""
    potential_fn, prior, calls = _ratio_potential_counting_x_embeddings()
    x_o = torch.randn(num_x, 3)
    bound = potential_fn.bind(x_o, x_is_iid=x_is_iid)
    theta = prior.sample((5,))

    cached = [bound(theta, track_gradients=False) for _ in range(3)]
    assert len(calls) == 1
    assert cached[0].shape == (5,)

    # Training mode disables the cache, which gives the reference values.
    bound.ratio_estimator.train()
    uncached = bound(theta, track_gradients=False)
    bound.ratio_estimator.eval()
    assert len(calls) == 2
    assert torch.allclose(cached[0], uncached, atol=1e-6)

    with pytest.warns(FutureWarning, match="set_x"):
        bound.set_x(torch.randn(num_x, 3), x_is_iid=x_is_iid)
    bound(theta, track_gradients=False)
    assert len(calls) == 3


def test_ratio_potential_reembeds_x_o_on_bind_not_on_weight_change():
    """The cache is keyed on the bound x_o only: changing the weights of a bound
    estimator in place keeps the cached embedding until x_o is bound again."""
    potential_fn, prior, calls = _ratio_potential_counting_x_embeddings()
    x_o = torch.randn(1, 3)
    bound = potential_fn.bind(x_o)
    theta = prior.sample((5,))
    bound(theta, track_gradients=False)

    with torch.no_grad():
        for param in bound.ratio_estimator.embedding_net_x.parameters():
            param.add_(1.0)
    bound(theta, track_gradients=False)
    assert len(calls) == 1

    rebound = bound.bind(x_o)
    rebound(theta, track_gradients=False)
    assert len(calls) == 2


def test_ratio_potential_set_x_refreshes_x_o_changed_in_place():
    """`set_x` refreshes the cached embedding, also for the same x_o tensor whose
    data was changed in place."""
    potential_fn, prior, calls = _ratio_potential_counting_x_embeddings()
    x_o = torch.randn(2, 3)
    bound = potential_fn.bind(x_o)
    theta = prior.sample((5,))
    bound(theta, track_gradients=False)

    bound.x_o.copy_(torch.randn(2, 3))
    with pytest.warns(FutureWarning, match="set_x"):
        bound.set_x(bound.x_o)
    cached = bound(theta, track_gradients=False)
    assert len(calls) == 2

    bound.ratio_estimator.train()
    uncached = bound(theta, track_gradients=False)
    assert torch.allclose(cached, uncached, atol=1e-6)


def test_ratio_potential_with_x_o_from_inference_mode():
    """An x_o created under `torch.inference_mode()` works with the cache, inside
    and outside inference mode."""
    potential_fn, prior, calls = _ratio_potential_counting_x_embeddings()
    with torch.inference_mode():
        x_o = torch.randn(2, 3)
        theta = prior.sample((5,))
        bound = potential_fn.bind(x_o)
        inside = bound(theta, track_gradients=False)
    outside = bound(theta.clone(), track_gradients=False)
    assert len(calls) == 1

    bound.ratio_estimator.train()
    uncached = bound(theta.clone(), track_gradients=False)
    assert torch.allclose(inside, uncached, atol=1e-6)
    assert torch.allclose(outside, uncached, atol=1e-6)


def test_ratio_potential_tracks_gradients_wrt_x_o():
    """With an x_o that requires gradients, the potential stays differentiable
    w.r.t. x_o, so x_o is embedded at every call."""
    potential_fn, prior, calls = _ratio_potential_counting_x_embeddings()
    x_o = torch.randn(2, 3, requires_grad=True)
    bound = potential_fn.bind(x_o)
    theta = prior.sample((5,))
    for _ in range(2):
        bound(theta, track_gradients=True).sum().backward()
    assert x_o.grad is not None
    assert len(calls) == 2


def test_ratio_potential_respects_overridden_log_ratio():
    """Subclasses that override how log ratios are computed are not cached."""

    class ShiftedRatioEstimator(RatioEstimator):
        def unnormalized_log_ratio(self, theta: Tensor, x: Tensor) -> Tensor:
            return super().unnormalized_log_ratio(theta, x) + 1.0

    prior = BoxUniform(-ones(2), ones(2))
    theta, x = prior.sample((20,)), torch.randn(20, 3)
    plain = classifier_nn("mlp")(theta, x)
    shifted = ShiftedRatioEstimator(
        net=plain.net,
        theta_shape=plain.theta_shape,
        x_shape=plain.x_shape,
        embedding_net_theta=plain.embedding_net_theta,
        embedding_net_x=plain.embedding_net_x,
    )
    x_o, theta_o = torch.randn(1, 3), prior.sample((5,))
    potentials = [
        ratio_estimator_based_potential(net, prior)[0].bind(x_o)(
            theta_o, track_gradients=False
        )
        for net in (plain, shifted)
    ]
    assert torch.allclose(potentials[1], potentials[0] + 1.0)


def test_ratio_potential_keeps_theta_gradients_with_cached_x_o():
    """Gradients w.r.t. theta are the same with and without the cache, also when
    the potential is differentiated repeatedly (as by HMC)."""
    potential_fn, prior, _ = _ratio_potential_counting_x_embeddings()
    bound = potential_fn.bind(torch.randn(3, 3))

    def theta_grad() -> Tensor:
        theta = prior.sample((5,)).requires_grad_(True)
        torch.manual_seed(0)
        bound(theta, track_gradients=True).sum().backward()
        assert theta.grad is not None
        return theta.grad

    torch.manual_seed(1)
    cached = [theta_grad() for _ in range(2)]
    bound.ratio_estimator.train()
    torch.manual_seed(1)
    uncached = theta_grad()
    assert torch.allclose(cached[0], uncached)


def test_ratio_mcmc_embeds_x_o_once():
    """MCMC with a ratio estimator embeds the fixed x_o once per `sample` call."""
    potential_fn, prior, calls = _ratio_potential_counting_x_embeddings()
    posterior = MCMCPosterior(
        potential_fn,
        proposal=prior,
        method="slice_np_vectorized",
        num_chains=2,
        warmup_steps=5,
        thin=1,
    )
    posterior.sample((10,), x=torch.randn(1, 3), show_progress_bars=False)
    assert len(calls) == 1
