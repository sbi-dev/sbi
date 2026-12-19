# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import pickle

import pytest
import torch
from torch.distributions import MultivariateNormal

from sbi.inference import DirectPosterior, VectorFieldPosterior
from sbi.inference.posteriors.npe_a_posterior import NPE_A_Posterior
from sbi.neural_nets import (
    FlowMatchingConfig,
    posterior_flow_nn,
    posterior_nn,
    posterior_score_nn,
)
from sbi.samplers.rejection.rejection import count_accepted
from sbi.utils import BoxUniform, RestrictedPrior
from sbi.utils.torchutils import process_device
from tests.test_utils import mps_fallback_disabled


def _posterior(estimator_type: str, prior, device: str = "cpu"):
    # The ODE density of any vector field integrates to one on R^d, so the
    # estimator does not need training.
    theta = torch.randn(200, 2)
    x = theta + 0.1 * torch.randn_like(theta)
    if estimator_type in ("flow", "score"):
        build = posterior_flow_nn if estimator_type == "flow" else posterior_score_nn
        estimator = build(hidden_features=16, num_layers=2)(theta, x).to(device)
        return VectorFieldPosterior(estimator, prior, device=device)
    estimator = posterior_nn("mdn")(theta, x).to(device)
    posterior_class = {"direct": DirectPosterior, "npe_a": NPE_A_Posterior}
    return posterior_class[estimator_type](estimator, prior, device=device)


@pytest.mark.parametrize("restricted", [False, True])
@pytest.mark.parametrize("estimator_type", ["direct", "flow", "score"])
def test_log_prob_is_normalized_inside_bounded_prior(estimator_type, restricted):
    """`exp(log_prob)` must integrate to one over a box that cuts off most mass."""
    if restricted:
        normal = MultivariateNormal(torch.zeros(2), torch.eye(2))
        prior = RestrictedPrior(normal, lambda th: ((th > 0) & (th < 3)).all(-1))
    else:
        prior = BoxUniform(torch.zeros(2), 3 * torch.ones(2))
    posterior = _posterior(estimator_type, prior).set_default_x(torch.zeros(1, 2))

    num_cells = 60
    midpoints = (torch.arange(num_cells) + 0.5) * 3 / num_cells
    grid = torch.cartesian_prod(midpoints, midpoints)
    cell_area = (3 / num_cells) ** 2
    integral = cell_area * posterior.log_prob(grid).exp().sum()
    uncorrected = cell_area * posterior.log_prob(grid, norm_posterior=False).exp().sum()

    assert uncorrected < 0.7, "The box must truncate the density for this test."
    assert abs(integral - 1.0) < 0.06


def _shifted_uniform_sample(sample_shape, condition):
    """Draws uniform in a box of half-width 1.5 around each condition, so the mass
    inside the prior box [0, 3]^2 is known."""
    noise = 2 * torch.rand(*sample_shape, condition.shape[0], 2) - 1
    return condition + 1.5 * noise


def test_batched_normalizer_equals_one_observation_at_a_time(monkeypatch):
    """Each observation stops on its own, and gets 0 only for itself."""
    prior = BoxUniform(torch.zeros(2), 3 * torch.ones(2))
    posterior = _posterior("direct", prior)
    monkeypatch.setattr(
        posterior.posterior_estimator, "sample", _shifted_uniform_sample
    )
    x = torch.tensor([[1.5, 1.5], [0.0, 1.5], [0.0, 0.0], [30.0, 30.0]])
    theta = torch.ones(4, 2)
    params = {"max_num_draws": 100_000}

    with pytest.warns(UserWarning, match="1 of 4 observation"):
        batched = posterior.log_prob_batched(
            theta, x=x, leakage_correction_params=params
        ).reshape(-1)
    with pytest.warns(UserWarning, match="1 of 1 observation"):
        single = torch.cat([
            posterior.log_prob(
                theta[i : i + 1], x=x[i : i + 1], leakage_correction_params=params
            )
            for i in range(4)
        ])
    unnormalized = posterior.log_prob_batched(theta, x=x, norm_posterior=False)

    expected = unnormalized.reshape(-1)[:3] - torch.tensor([1.0, 0.5, 0.25]).log()
    assert torch.allclose(batched[:3], expected, atol=0.03)
    assert torch.allclose(single[:3], expected, atol=0.03)
    assert batched[3].isnan() and single[3].isnan()


def test_zero_mass_gives_nan_inside_and_minus_inf_outside():
    """Without any draw inside the prior, normalizing would divide by 0."""
    prior = BoxUniform(20 * torch.ones(2), 21 * torch.ones(2))
    posterior = _posterior("flow", prior).set_default_x(torch.zeros(1, 2))
    theta = torch.tensor([[20.5, 20.5], [0.0, 0.0]])
    params = {"num_rejection_samples": 300, "max_num_draws": 300}

    with pytest.warns(UserWarning, match="below about 1.0e-02"):
        log_prob = posterior.log_prob(theta, leakage_correction_params=params)
        assert posterior.leakage_correction(posterior.default_x, **params) == 0

    assert log_prob[0].isnan() and log_prob[1] == float("-inf")


def test_count_accepted_stops_at_target_or_cap_within_batch_size():
    """Each observation stops at its target of accepted draws or at the cap, and no
    call of the proposal draws more than the batch size."""
    draws_per_call = []

    def proposal(num_draws, indices):
        draws_per_call.append(num_draws * len(indices))
        return indices.expand(num_draws, -1)

    accepted, drawn = count_accepted(
        proposal,
        lambda theta: theta == 0,
        num_xos=2,
        target_accepted=10,
        max_num_draws=75,
        max_sampling_batch_size=40,
    )

    # The first call draws 20% more than the target of 10.
    assert accepted.tolist() == [12, 0] and drawn.tolist() == [12, 75]
    assert max(draws_per_call) <= 40


@pytest.mark.parametrize("estimator_type", ["flow", "score"])
def test_vector_field_map_takes_one_observation(estimator_type):
    """Several observations raise: `map()` binds its ODE flow to one observation."""
    prior = BoxUniform(torch.zeros(2), 3 * torch.ones(2))
    posterior = _posterior(estimator_type, prior)
    with pytest.raises(ValueError, match="`map\\(\\)` of a vector field posterior"):
        posterior.set_default_x(torch.zeros(3, 2)).map(num_iter=1)


@pytest.mark.parametrize("estimator_type", ["direct", "npe_a", "flow"])
def test_leakage_correction_caching(estimator_type, monkeypatch):
    """The factor is saved for the last `x` and number of samples only, and samples at
    the given `x` (and for vector fields, with the given `ode_kwargs`)."""
    prior = BoxUniform(torch.zeros(2), 3 * torch.ones(2))
    posterior = _posterior(estimator_type, prior)
    is_vf = isinstance(posterior, VectorFieldPosterior)
    owner = posterior if is_vf else posterior.posterior_estimator
    sampler = "sample_via_ode" if is_vf else "sample"
    calls = []
    sample = getattr(owner, sampler)

    def spy(*args, **kwargs):
        x = posterior.potential_fn.x_o if is_vf else kwargs["condition"]
        calls.append((kwargs, x))
        return sample(*args, **kwargs)

    monkeypatch.setattr(owner, sampler, spy)
    theta = torch.ones(1, 2)
    params = {"num_rejection_samples": 100}
    x_a, x_b = torch.zeros(1, 2), torch.ones(1, 2)

    def estimates(params=params, **kwargs) -> int:
        num_calls = len(calls)
        posterior.log_prob(theta, leakage_correction_params=params, **kwargs)
        return len(calls) - num_calls

    assert estimates(x=x_a) > 0
    assert estimates(x=x_a.clone()) == 0, "The factor for the last x must be saved."
    assert estimates(x=x_b) > 0, "A different x must never reuse the saved factor."
    assert torch.equal(calls[-1][1], x_b)
    assert estimates(x=x_a) > 0

    posterior.set_default_x(x_b)
    assert estimates() > 0
    assert estimates() == 0

    if is_vf:
        ode_kwargs = {"atol": 1e-4, "rtol": 1e-4}
        assert estimates(ode_kwargs=ode_kwargs) > 0 and calls[-1][0] == ode_kwargs
        assert estimates() == 0, "A call with `ode_kwargs` must not replace the cache."

    assert estimates({"num_rejection_samples": 50}) > 0, (
        "Another number of samples must not reuse the saved factor."
    )
    assert estimates({"num_rejection_samples": 50, "max_num_draws": 60}) > 0, (
        "Another limit of draws must not reuse the saved factor."
    )
    posterior.log_prob(theta, x=2 * x_b, leakage_correction_params=params)
    posterior.leakage_correction(posterior.default_x, force_update=True, **params)
    assert torch.equal(calls[-1][1], posterior.default_x)
    num_calls = len(calls)
    posterior.leakage_correction(posterior.default_x.double(), **params)
    assert len(calls) == num_calls, "A float64 `x` must find the saved factor."


def test_leakage_cache_matches_nan_padded_x():
    """NaN padding in `x` (e.g., for varying trial counts) must not defeat the cache."""
    prior = BoxUniform(torch.zeros(2), 3 * torch.ones(2))
    posterior = _posterior("direct", prior)
    calls = []
    x = torch.tensor([[0.0, float("nan")]])
    ones = torch.ones(1)
    for _ in range(2):
        posterior._cached_leakage_factor(
            x.clone(),
            100,
            prior,
            lambda: calls.append(1) or (ones, ones),
            "",
        )
    assert len(calls) == 1


def test_leakage_cache_pickled_without_num_samples():
    """Posteriors pickled before the cache saved the number of samples still load."""
    prior = BoxUniform(torch.zeros(2), 3 * torch.ones(2))
    posterior = _posterior("direct", prior).set_default_x(torch.zeros(1, 2))
    posterior._leakage_cache = (torch.zeros(1, 2), torch.ones(()))

    loaded = pickle.loads(pickle.dumps(posterior))
    assert torch.isfinite(loaded.log_prob(torch.ones(1, 2))).all()


@pytest.mark.gpu
@pytest.mark.parametrize("estimator_type", ["direct", "npe_a", "flow"])
def test_explicit_cpu_x_for_posterior_on_gpu(estimator_type):
    device = process_device("gpu")
    if mps_fallback_disabled(device):
        pytest.skip("Needs PYTORCH_ENABLE_MPS_FALLBACK=1 on MPS.")
    prior = BoxUniform(torch.zeros(2, device=device), 3 * torch.ones(2, device=device))
    posterior = _posterior(estimator_type, prior, device)
    theta, x = torch.ones(1, 2, device=device), torch.ones(1, 2)
    params = {"num_rejection_samples": 100}

    posterior.log_prob(theta, x=x, norm_posterior=False)
    posterior.log_prob(theta, x=x, leakage_correction_params=params)
    posterior.sample((2,), x=x, show_progress_bars=False)
    posterior.log_prob_batched(theta, x=x, leakage_correction_params=params)
    if isinstance(posterior, DirectPosterior):
        posterior.sample_batched((2,), x=x, show_progress_bars=False)


def _train_estimator(kind: str):
    """An estimator whose mass inside the prior box depends on `x`."""
    torch.manual_seed(0)
    theta = 3 * torch.rand(1000, 2)
    x = theta + 0.3 * torch.randn_like(theta) + 0.5 * torch.sin(theta)
    build = posterior_flow_nn if kind == "flow" else posterior_score_nn
    estimator = build(hidden_features=32, num_layers=3)(theta, x)
    optimizer = torch.optim.Adam(estimator.parameters(), lr=3e-3)
    for _ in range(300):
        batch = torch.randint(0, 1000, (256,))
        loss = estimator.loss(theta[batch], x[batch]).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return estimator.eval()


@pytest.fixture(scope="module")
def trained_flow():
    return _train_estimator("flow")


@pytest.fixture(scope="module", params=["flow", "score"])
def trained_estimator(request):
    if request.param == "flow":
        return request.getfixturevalue("trained_flow")
    return _train_estimator("score")


# The masses inside the box [0, 3]^2 are about 1.0, 0.45 and 0.1.
OBSERVATIONS = torch.tensor([[1.5, 1.5], [3.5, 3.5], [-1.0, -1.0]])
PARAMS = {"num_rejection_samples": 50, "max_num_draws": 200}


def _box_posterior(estimator):
    prior = BoxUniform(torch.zeros(2), 3 * torch.ones(2))
    # 130 draws per call put two observations into one chunk of the count.
    return VectorFieldPosterior(estimator, prior, max_sampling_batch_size=130)


def test_vector_field_leakage_correction_counts_each_observation(trained_flow):
    """Each mass matches a Monte Carlo reference without ODE samples: the box volume
    times the mean density."""
    posterior = _box_posterior(trained_flow)
    uniform = 3 * torch.rand(1500, 1, 2).expand(-1, 3, -1)
    density = posterior.log_prob_batched(uniform, OBSERVATIONS, norm_posterior=False)
    reference = 3.0**2 * density.exp().mean(dim=0)
    assert reference.sort().values.diff().min() > 0.2, "Masses must differ clearly."

    mass = posterior.leakage_correction(OBSERVATIONS, **PARAMS)
    assert posterior.sample_via_ode((3,)).shape == (3, 3, 2)

    assert mass.shape == (3,)
    assert torch.allclose(mass, reference, atol=0.15)


def test_vector_field_log_prob_batched_pairs_theta_with_observations(
    trained_estimator,
):
    """Each value equals `log_prob()` of its own pair, for `(B, d)` and `(S, B, d)`
    parameters, and is normalized by the mass of its own observation."""
    posterior = _box_posterior(trained_estimator)
    mass = posterior.leakage_correction(OBSERVATIONS, **PARAMS)
    theta = 3 * torch.rand(2, 3, 2)
    pairs = zip(theta.reshape(-1, 2), OBSERVATIONS.repeat(2, 1), strict=True)
    expected = torch.stack([
        posterior.log_prob(t[None], x=x[None], norm_posterior=False)[0]
        for t, x in pairs
    ]).reshape(2, 3)

    unnormalized = posterior.log_prob_batched(theta, OBSERVATIONS, norm_posterior=False)
    normalized = posterior.log_prob_batched(
        theta, OBSERVATIONS, leakage_correction_params=PARAMS
    )
    one_row_each = posterior.log_prob_batched(
        theta[0], OBSERVATIONS, norm_posterior=False
    )

    torch.testing.assert_close(unnormalized, expected, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(one_row_each, expected[:1], rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(normalized, unnormalized - mass.log())


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("estimator_type", ["flow", "score", "compose"])
def test_vector_field_sample_and_log_prob_matches_log_prob(estimator_type, bounded):
    """The returned density must match `log_prob()`, from the one-solve path
    (unbounded prior) and the rejection path (a box that cuts off part of the
    mass)."""
    torch.manual_seed(0)
    if bounded:
        prior = BoxUniform(-torch.ones(2), torch.ones(2))
    else:
        prior = MultivariateNormal(torch.zeros(2), torch.eye(2))
    if estimator_type == "compose":
        theta = torch.randn(200, 2)
        estimator = FlowMatchingConfig(compose_standardization=True).build(
            theta, theta + 0.1 * torch.randn_like(theta)
        )
        estimator._theta_scale.copy_(torch.tensor([[2.0, 3.0]]))
        posterior = VectorFieldPosterior(estimator, prior)
    else:
        posterior = _posterior(estimator_type, prior)
    x_o = torch.zeros(1, 2)

    samples, log_probs = posterior.sample_and_log_prob((5, 4), x=x_o)

    assert samples.shape == (5, 4, 2)
    assert log_probs.shape == (5, 4)
    if bounded:
        assert (samples.abs() <= 1).all()
    expected = posterior.log_prob(samples.reshape(-1, 2), x=x_o).reshape(5, 4)
    assert torch.allclose(log_probs, expected, atol=1e-3)


def test_vector_field_sample_and_log_prob_rejected_samples_get_no_density(
    monkeypatch,
):
    """With rejection, only the accepted samples may get the expensive density
    solve: rejecting after it would make heavy leakage several times slower."""
    torch.manual_seed(0)
    posterior = _posterior(
        "flow", BoxUniform(-0.3 * torch.ones(2), 0.3 * torch.ones(2))
    )
    num_density_rows = []
    log_prob = posterior.log_prob

    def counting_log_prob(theta, **kwargs):
        num_density_rows.append(theta.shape[0])
        return log_prob(theta, **kwargs)

    monkeypatch.setattr(posterior, "log_prob", counting_log_prob)
    samples, _ = posterior.sample_and_log_prob((50,), x=torch.zeros(1, 2))

    assert samples.shape == (50, 2)
    assert num_density_rows == [50]


def test_vector_field_sample_and_log_prob_without_rejection():
    torch.manual_seed(0)
    prior = BoxUniform(-0.5 * torch.ones(2), 0.5 * torch.ones(2))
    posterior = _posterior("flow", prior)

    samples, log_probs = posterior.sample_and_log_prob(
        (200,), x=torch.zeros(1, 2), reject_outside_prior=False
    )

    outside = (samples.abs() > 0.5).any(-1)
    assert outside.any() and not outside.all()
    assert torch.isneginf(log_probs[outside]).all()
    assert torch.isfinite(log_probs[~outside]).all()


def test_vector_field_sample_and_log_prob_rejects_iid_x():
    posterior = _posterior("flow", BoxUniform(-torch.ones(2), torch.ones(2)))
    with pytest.raises(ValueError, match="single observation"):
        posterior.sample_and_log_prob((3,), x=torch.zeros(2, 2))


@pytest.mark.parametrize("sample_shape", [(0,), (2, 0)])
def test_vector_field_sample_and_log_prob_empty_sample_shape(sample_shape):
    posterior = _posterior("flow", BoxUniform(-torch.ones(2), torch.ones(2)))
    x_o = torch.zeros(1, 2)
    samples, log_probs = posterior.sample_and_log_prob(sample_shape, x=x_o)
    assert samples.shape == (*sample_shape, 2)
    assert log_probs.shape == sample_shape
