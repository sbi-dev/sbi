# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from scipy.stats import binomtest
from sklearn.neural_network import MLPClassifier
from torch import Tensor

from sbi.diagnostics.lc2st import (
    LC2ST,
    LC2ST_NF,
    LC2STScores,
    LC2STState,
    permute_data,
)
from sbi.inference import NPE
from sbi.simulators.gaussian_mixture import (
    gaussian_mixture,
    uniform_prior_gaussian_mixture,
)
from sbi.utils.sbiutils import seed_all_backends

# =============================================================================
# Fixtures
# =============================================================================


@dataclass
class SimulatorSetup:
    """Simulator configuration for LC2ST tests."""

    dim: int
    prior: torch.distributions.Distribution
    simulator: callable


@dataclass
class CalibrationData:
    """Calibration data for LC2ST tests."""

    thetas: Tensor
    xs: Tensor
    posterior_samples: Tensor


@pytest.fixture(scope="session")
def sim_setup() -> SimulatorSetup:
    """Basic simulator setup shared across LC2ST tests."""
    dim = 2
    return SimulatorSetup(
        dim=dim,
        prior=uniform_prior_gaussian_mixture(dim=dim),
        simulator=gaussian_mixture,
    )


@pytest.fixture(scope="session")
def badly_trained_npe(sim_setup):
    """A poorly trained NPE for testing LC2ST detection of bad posteriors."""
    # seed explicitly to keep session scope deterministic.
    seed_all_backends(1)
    theta_train = sim_setup.prior.sample((50,))
    x_train = sim_setup.simulator(theta_train)

    inference = NPE(sim_setup.prior, density_estimator="maf")
    inference = inference.append_simulations(theta=theta_train, x=x_train)
    return inference.train(max_num_epochs=1)


@pytest.fixture(scope="session")
def cal_data(sim_setup, badly_trained_npe) -> CalibrationData:
    """Calibration data for LC2ST tests."""
    # seed explicitly to keep session scope deterministic.
    seed_all_backends(1)
    num_cal = 100
    thetas = sim_setup.prior.sample((num_cal,))
    xs = sim_setup.simulator(thetas)
    # Sample 1 posterior sample per observation; reshape (n, 1, dim) -> (n, dim)
    posterior_samples = (
        badly_trained_npe.sample((1,), xs).reshape(-1, thetas.shape[-1]).detach()
    )
    return CalibrationData(thetas=thetas, xs=xs, posterior_samples=posterior_samples)


@pytest.fixture
def lc2st_instance(cal_data) -> LC2ST:
    """A fresh LC2ST instance for testing.

    Function-scoped (not session) because tests mutate instance state via
    training calls and state-machine transitions.
    """
    return LC2ST(
        cal_data.thetas, cal_data.xs, cal_data.posterior_samples, num_trials_null=2
    )


@pytest.fixture
def theta_o(cal_data, badly_trained_npe) -> Tensor:
    """Evaluation samples from the posterior at a single observation."""
    # [None, :] adds batch dim for sample(); reshape flattens (1, n, dim) -> (n, dim)
    return (
        badly_trained_npe.sample((100,), condition=cal_data.xs[0][None, :])
        .reshape(-1, cal_data.thetas.shape[-1])
        .detach()
    )


@pytest.fixture
def x_o(cal_data) -> Tensor:
    """Single observation for evaluation."""
    return cal_data.xs[0]


# =============================================================================
# Core Functionality Tests
# =============================================================================


@pytest.mark.parametrize("method", [LC2ST, LC2ST_NF])
def test_lc2st_methods(method, cal_data, badly_trained_npe, theta_o, x_o):
    """Test that both LC2ST and LC2ST_NF complete full workflow."""
    if method == LC2ST:
        kwargs_init, kwargs_eval = {}, {"theta_o": theta_o}
    else:
        npe = badly_trained_npe
        kwargs_init = {
            "flow_inverse_transform": npe.inverse_transform,
            "flow_base_dist": torch.distributions.MultivariateNormal(
                torch.zeros(2), torch.eye(2)
            ),
            "num_eval": 100,
        }
        kwargs_eval = {}

    lc2st = method(
        cal_data.thetas,
        cal_data.xs,
        cal_data.posterior_samples,
        num_trials_null=2,
        **kwargs_init,
    )
    lc2st.train_under_null_hypothesis().train_on_observed_data()

    # All output methods should work
    assert lc2st.get_statistic_on_observed_data(x_o=x_o, **kwargs_eval) is not None
    null_scores = lc2st.get_statistics_under_null_hypothesis(x_o=x_o, **kwargs_eval)
    assert null_scores is not None
    assert null_scores.scores is not None
    assert lc2st.p_value(x_o=x_o, **kwargs_eval) is not None
    assert lc2st.reject_test(x_o=x_o, **kwargs_eval) is not None


@pytest.mark.parametrize(
    "method,classifier,z_score,cv_folds",
    [
        (LC2ST, "mlp", True, 2),
        (LC2ST, "random_forest", False, 1),
        (LC2ST, MLPClassifier, True, 1),  # Test class-based classifier
        (LC2ST_NF, "mlp", False, 2),
    ],
)
def test_lc2st_parameter_combinations(
    method, classifier, z_score, cv_folds, cal_data, badly_trained_npe
):
    """Test key combinations of method, classifier, z_score, and cv_folds."""
    num_eval = 100

    if method == LC2ST:
        theta_o = (
            badly_trained_npe.sample((num_eval,), condition=cal_data.xs[0][None, :])
            .reshape(-1, cal_data.thetas.shape[-1])
            .detach()
        )
        kwargs_init, kwargs_eval = {}, {"theta_o": theta_o}
    else:
        npe = badly_trained_npe
        kwargs_init = {
            "flow_inverse_transform": npe.inverse_transform,
            "flow_base_dist": torch.distributions.MultivariateNormal(
                torch.zeros(2), torch.eye(2)
            ),
            "num_eval": num_eval,
        }
        kwargs_eval = {}

    lc2st = method(
        cal_data.thetas,
        cal_data.xs,
        cal_data.posterior_samples,
        classifier=classifier,
        z_score=z_score,
        num_folds=cv_folds,
        num_trials_null=2,
        **kwargs_init,
    )
    lc2st.train_on_observed_data()

    # Verify classifier count matches cv_folds
    assert len(lc2st.trained_clfs) == cv_folds
    assert lc2st.get_statistic_on_observed_data(x_o=cal_data.xs[0], **kwargs_eval)


def test_lc2st_get_scores_returns_dataclass(lc2st_instance, theta_o, x_o):
    """Test that get_scores returns LC2STScores by default."""
    lc2st_instance.train_on_observed_data()
    result = lc2st_instance.get_scores(
        theta_o=theta_o, x_o=x_o, trained_clfs=lc2st_instance.trained_clfs
    )
    assert isinstance(result, LC2STScores)
    assert result.scores is not None
    assert result.probabilities is not None


# =============================================================================
# State Machine Tests
# =============================================================================


def test_lc2st_state_transitions(lc2st_instance):
    """Test state machine transitions through training workflow."""
    assert lc2st_instance._state == LC2STState.INITIALIZED

    # Train observed first
    result = lc2st_instance.train_on_observed_data()
    assert result is lc2st_instance  # Method chaining
    assert lc2st_instance._state == LC2STState.OBSERVED_TRAINED

    # Then null
    lc2st_instance.train_under_null_hypothesis()
    assert lc2st_instance._state == LC2STState.READY


def test_lc2st_state_transitions_reverse_order(cal_data):
    """Test state transitions when training null first."""
    lc2st = LC2ST(
        cal_data.thetas, cal_data.xs, cal_data.posterior_samples, num_trials_null=2
    )
    assert lc2st._state == LC2STState.INITIALIZED

    lc2st.train_under_null_hypothesis()
    assert lc2st._state == LC2STState.NULL_TRAINED

    lc2st.train_on_observed_data()
    assert lc2st._state == LC2STState.READY


def test_lc2st_retrain_observed_preserves_ready_state(lc2st_instance, theta_o, x_o):
    """Retraining the observed classifier must not downgrade READY -> OBSERVED_TRAINED.

    Regression test for the workflow where users loop over seeds to estimate
    classifier variance (as shown in the LC2ST tutorial notebook).
    """
    lc2st_instance.train_under_null_hypothesis()
    lc2st_instance.train_on_observed_data(seed=0)
    assert lc2st_instance._state == LC2STState.READY

    # Works the first time
    lc2st_instance.p_value(theta_o=theta_o, x_o=x_o)

    # Retrain with a different seed (legitimate workflow)
    lc2st_instance.train_on_observed_data(seed=1)
    assert lc2st_instance._state == LC2STState.READY

    # Must still work without RuntimeError after retrain
    lc2st_instance.p_value(theta_o=theta_o, x_o=x_o)


def test_lc2st_nf_with_pretrained_null_is_ready_after_observed_training(
    cal_data, badly_trained_npe
):
    """LC2ST_NF constructed with pretrained null classifiers must reach READY.

    Regression test for the primary documented use case of LC2ST_NF: reusing
    expensive-to-train null classifiers across different estimators. Previously,
    the state machine left the object at INITIALIZED, causing p_value() to raise.
    """
    npe = badly_trained_npe
    kwargs_init = {
        "flow_inverse_transform": npe.inverse_transform,
        "flow_base_dist": torch.distributions.MultivariateNormal(
            torch.zeros(2), torch.eye(2)
        ),
    }

    # First, train null classifiers on one LC2ST_NF instance.
    lc2st_source = LC2ST_NF(
        cal_data.thetas,
        cal_data.xs,
        cal_data.posterior_samples,
        num_trials_null=2,
        **kwargs_init,
    )
    lc2st_source.train_under_null_hypothesis()
    pretrained_null = lc2st_source.trained_clfs_null

    # Now construct a fresh LC2ST_NF reusing those null classifiers.
    lc2st = LC2ST_NF(
        cal_data.thetas,
        cal_data.xs,
        cal_data.posterior_samples,
        num_trials_null=2,
        trained_clfs_null=pretrained_null,
        **kwargs_init,
    )
    # State must already reflect that null classifiers are available.
    assert lc2st._state == LC2STState.NULL_TRAINED

    # Training observed must then advance straight to READY.
    lc2st.train_on_observed_data()
    assert lc2st._state == LC2STState.READY

    # And p_value must succeed without a RuntimeError about the state machine.
    x_o = cal_data.xs[0]
    theta_o = (
        badly_trained_npe.sample((100,), condition=x_o[None, :])
        .reshape(-1, cal_data.thetas.shape[-1])
        .detach()
    )
    lc2st.p_value(theta_o=theta_o, x_o=x_o)


def test_lc2st_normalization_runs_once_per_null_trial(cal_data):
    """`_train()` must normalize the data exactly once per null trial.

    Regression test for the double-normalization bug the refactor claimed to
    fix: `train_under_null_hypothesis()` previously normalized data once in
    the helper and again inside `_train()`. Asserts the helper is called only
    during evaluation paths, not during null training (data is z-scored via
    the stored mean/std inside `_train()`).
    """
    num_trials_null = 3
    lc2st = LC2ST(
        cal_data.thetas,
        cal_data.xs,
        cal_data.posterior_samples,
        num_trials_null=num_trials_null,
        z_score=True,
    )

    call_counts = {"theta": 0, "x": 0}
    original_theta = lc2st._normalize_theta
    original_x = lc2st._normalize_x

    def counting_theta(t):
        call_counts["theta"] += 1
        return original_theta(t)

    def counting_x(x):
        call_counts["x"] += 1
        return original_x(x)

    lc2st._normalize_theta = counting_theta
    lc2st._normalize_x = counting_x

    lc2st.train_under_null_hypothesis()

    # _train() normalizes theta_p and theta_q (2 calls) + x_p and x_q (2 calls)
    # per trial. If the old double-normalization bug returned, we'd see 2x this.
    assert call_counts["theta"] == 2 * num_trials_null, (
        f"Expected {2 * num_trials_null} theta normalizations "
        f"(2 per trial * {num_trials_null} trials), got {call_counts['theta']}. "
        f"The double-normalization bug may have regressed."
    )
    assert call_counts["x"] == 2 * num_trials_null, (
        f"Expected {2 * num_trials_null} x normalizations, got {call_counts['x']}."
    )


def test_permute_data_swaps_only_within_pairs():
    """Each permuted row must hold the same P/Q pair, possibly swapped."""
    theta_p, theta_q = torch.randn(500, 3), torch.randn(500, 3)
    theta_p_perm, theta_q_perm = permute_data(theta_p, theta_q, seed=0)

    kept = (theta_p_perm == theta_p).all(-1) & (theta_q_perm == theta_q).all(-1)
    swapped = (theta_p_perm == theta_q).all(-1) & (theta_q_perm == theta_p).all(-1)
    assert (kept ^ swapped).all()
    assert 0 < swapped.sum() < len(swapped)


def test_lc2st_p_value_counts_ties_as_extreme(cal_data, theta_o, x_o):
    """Null statistics equal to the observed one must count towards the p-value."""
    # Identical P and Q and a fixed classifier seed make every null statistic tie.
    lc2st = LC2ST(
        cal_data.thetas,
        cal_data.xs,
        cal_data.thetas.clone(),
        num_trials_null=5,
        classifier_kwargs={"random_state": 0},
    )
    lc2st.train_under_null_hypothesis(verbosity=0).train_on_observed_data()

    assert lc2st.p_value(theta_o=theta_o, x_o=x_o) == 1.0


def test_lc2st_null_training_leaves_global_rng_untouched(cal_data):
    """Permutation null training must neither reseed nor draw from the torch RNG."""
    lc2st = LC2ST(
        cal_data.thetas, cal_data.xs, cal_data.posterior_samples, num_trials_null=3
    )
    rng_state = torch.get_rng_state()
    lc2st.train_under_null_hypothesis(verbosity=0)

    assert torch.equal(rng_state, torch.get_rng_state())


def test_lc2st_normalization_handles_constant_dimensions(cal_data):
    """Constant parameter or x dimensions must not produce NaN/Inf on z-scoring.

    Regression test for divide-by-zero in `_setup_normalization`: when a
    feature has std == 0, normalization must fall back to mean-centering
    (std is replaced by 1.0) rather than producing NaN or Inf.
    """
    # theta_p is posterior_samples internally, so zero out that column.
    posterior_with_constant = cal_data.posterior_samples.clone()
    posterior_with_constant[:, 0] = 0.0

    lc2st = LC2ST(
        cal_data.thetas,
        cal_data.xs,
        posterior_with_constant,
        num_trials_null=2,
        z_score=True,
    )

    assert not torch.any(torch.isnan(lc2st.theta_p_std))
    assert not torch.any(torch.isinf(lc2st.theta_p_std))
    assert lc2st.theta_p_std[0] == 1.0

    lc2st.train_on_observed_data()
    assert lc2st.trained_clfs is not None


def test_lc2st_accepts_posterior_samples_that_require_grad(cal_data):
    """Samples that require grad must be detached before conversion to numpy."""
    posterior_samples = cal_data.posterior_samples.clone().requires_grad_()
    lc2st = LC2ST(cal_data.thetas, cal_data.xs, posterior_samples, num_trials_null=1)
    lc2st.train_on_observed_data()
    assert lc2st.trained_clfs is not None


# =============================================================================
# Input Validation Tests
# =============================================================================


@pytest.mark.parametrize(
    "missing_arg",
    ["prior_samples", "xs", "posterior_samples"],
)
def test_lc2st_missing_required_input(missing_arg):
    """Test that missing required inputs raise ValueError."""
    kwargs = {
        "prior_samples": torch.randn(10, 2),
        "xs": torch.randn(10, 2),
        "posterior_samples": torch.randn(10, 2),
    }
    kwargs[missing_arg] = None

    with pytest.raises(ValueError, match=f"{missing_arg} is required"):
        LC2ST(**kwargs)


def test_lc2st_dimension_mismatch():
    """Test that dimension mismatch raises ValueError."""
    with pytest.raises(ValueError, match="Dimension mismatch"):
        LC2ST(
            prior_samples=torch.randn(10, 2),
            xs=torch.randn(10, 3),
            posterior_samples=torch.randn(10, 4),
        )


def test_lc2st_sample_size_mismatch():
    """Test that sample size mismatch raises ValueError."""
    with pytest.raises(ValueError, match="Sample size"):
        LC2ST(
            prior_samples=torch.randn(100, 2),
            xs=torch.randn(50, 3),
            posterior_samples=torch.randn(100, 2),
        )


@pytest.mark.parametrize(
    "num_folds,sample_size,match",
    [
        (0, 100, "num_folds must be >= 1"),
        (20, 10, "cannot exceed"),
    ],
)
def test_lc2st_invalid_num_folds(num_folds, sample_size, match):
    """Test that invalid num_folds raises ValueError."""
    with pytest.raises(ValueError, match=match):
        LC2ST(
            prior_samples=torch.randn(sample_size, 2),
            xs=torch.randn(sample_size, 3),
            posterior_samples=torch.randn(sample_size, 2),
            num_folds=num_folds,
        )


def test_lc2st_invalid_classifier():
    """Test that invalid classifier string raises ValueError."""
    with pytest.raises(ValueError, match="Invalid classifier"):
        LC2ST(
            prior_samples=torch.randn(10, 2),
            xs=torch.randn(10, 3),
            posterior_samples=torch.randn(10, 2),
            classifier="invalid",
        )


# =============================================================================
# State Error Tests
# =============================================================================


@pytest.mark.parametrize(
    "method_name,match",
    [
        ("p_value", "not ready"),
        ("get_statistic_on_observed_data", "train_on_observed_data"),
        ("get_statistics_under_null_hypothesis", "train_under_null_hypothesis"),
    ],
)
def test_lc2st_method_before_training(method_name, match, lc2st_instance, x_o, theta_o):
    """Test that calling methods before training raises RuntimeError."""
    method = getattr(lc2st_instance, method_name)
    with pytest.raises(RuntimeError, match=match):
        method(x_o=x_o, theta_o=theta_o)


def test_lc2st_null_training_requires_permutation_or_distribution(cal_data):
    """Test that null training without permutation or distribution raises ValueError."""
    lc2st = LC2ST(
        cal_data.thetas,
        cal_data.xs,
        cal_data.posterior_samples,
        permutation=False,
        num_trials_null=2,
    )
    with pytest.raises(ValueError, match="null_distribution"):
        lc2st.train_under_null_hypothesis()


# =============================================================================
# Device Tests
# =============================================================================

ACCELERATOR_DEVICES = [
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="cuda is not available"
        ),
    ),
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
            reason="mps is not available",
        ),
    ),
]


@pytest.mark.gpu
@pytest.mark.parametrize("device", ACCELERATOR_DEVICES)
def test_lc2st_runs_on_requested_device(cal_data, device):
    """Test that LC2ST runs on cuda/mps (if available)."""
    lc2st = LC2ST(
        cal_data.thetas,
        cal_data.xs,
        cal_data.posterior_samples,
        classifier="mlp",
        device=device,
    )
    lc2st.train_under_null_hypothesis()
    lc2st.train_on_observed_data()
    assert len(lc2st.trained_clfs) > 0


@pytest.mark.gpu
@pytest.mark.parametrize("device", ACCELERATOR_DEVICES)
def test_lc2st_cross_validation_with_accelerator_tensors(cal_data, device):
    """Folds and z-scoring must work with samples on an accelerator.

    The evaluation inputs stay on the CPU to check that z-scoring accepts inputs
    on another device than the calibration data.
    """
    lc2st = LC2ST(
        cal_data.thetas.to(device),
        cal_data.xs.to(device),
        cal_data.posterior_samples.to(device),
        classifier="mlp",
        num_folds=2,
        num_trials_null=2,
        z_score=True,
        device=device,
    )
    lc2st.train_on_observed_data()
    lc2st.train_under_null_hypothesis()
    assert len(lc2st.trained_clfs) == 2
    assert lc2st.trained_clfs_null is not None
    assert all(len(clfs) == 2 for clfs in lc2st.trained_clfs_null.values())
    assert lc2st.p_value(cal_data.posterior_samples[:100], cal_data.xs[:1]) is not None


def test_lc2st_accepts_gpu_device_alias(cal_data):
    """Test that sbi's "gpu" alias does not crash LC2ST.

    LC2ST falls back to CPU classifiers for devices it does not recognize
    instead of raising.
    """
    lc2st = LC2ST(
        cal_data.thetas,
        cal_data.xs,
        cal_data.posterior_samples,
        classifier="mlp",
        device="gpu",
    )
    assert lc2st.clf_class is MLPClassifier


# =============================================================================
# Statistical Tests (Slow)
# =============================================================================


@pytest.mark.slow
@pytest.mark.parametrize("method", [LC2ST, LC2ST_NF])
def test_lc2st_true_positive_rate(method, sim_setup, badly_trained_npe):
    """For a bad estimator, LC2ST should reject the null hypothesis."""
    num_runs, num_cal, num_eval = 100, 1_000, 10_000
    confidence_level = 0.95

    thetas = sim_setup.prior.sample((num_cal,))
    xs = sim_setup.simulator(thetas)
    posterior_samples = (
        badly_trained_npe.sample((1,), xs).reshape(-1, thetas.shape[-1]).detach()
    )

    if method == LC2ST:
        kwargs_init, get_eval_kwargs = (
            {},
            lambda x: {
                "theta_o": badly_trained_npe.sample((num_eval,), condition=x)
                .reshape(-1, thetas.shape[-1])
                .detach()
            },
        )
    else:
        npe = badly_trained_npe
        kwargs_init = {
            "flow_inverse_transform": npe.inverse_transform,
            "flow_base_dist": torch.distributions.MultivariateNormal(
                torch.zeros(2), torch.eye(2)
            ),
            "num_eval": num_eval,
        }
        get_eval_kwargs = lambda x: {}

    lc2st = method(thetas, xs, posterior_samples, **kwargs_init)
    lc2st.train_under_null_hypothesis().train_on_observed_data()

    results = []
    for _ in range(num_runs):
        x = sim_setup.simulator(sim_setup.prior.sample((1,)))
        results.append(
            lc2st.reject_test(x_o=x, alpha=1 - confidence_level, **get_eval_kwargs(x))
        )

    proportion_rejected = torch.tensor(results).float().mean()
    assert proportion_rejected > confidence_level, (
        f"LC2ST should reject at least {confidence_level * 100}% of the time, "
        f"but only rejected {proportion_rejected * 100}%"
    )


@pytest.mark.slow
@pytest.mark.parametrize("method", [LC2ST, LC2ST_NF])
def test_lc2st_false_positive_rate(method):
    """For the exact posterior, LC2ST should reject at most at its level alpha."""
    num_trials, num_cal, num_trials_null, num_eval = 50, 200, 50, 10_000
    alpha = 0.05
    dim, noise_std = 2, 0.5

    # x = theta + noise_std * eps with theta ~ N(0, I) has the posterior
    # N(x / (1 + noise_std^2), noise_std^2 / (1 + noise_std^2) * I).
    prior = torch.distributions.MultivariateNormal(torch.zeros(dim), torch.eye(dim))
    posterior_std = noise_std / (1 + noise_std**2) ** 0.5

    def simulator(theta: Tensor) -> Tensor:
        return theta + noise_std * torch.randn_like(theta)

    def posterior_mean(x: Tensor) -> Tensor:
        return x / (1 + noise_std**2)

    def sample_posterior(num_samples: int, x: Tensor) -> Tensor:
        return posterior_mean(x) + posterior_std * torch.randn(num_samples, *x.shape)

    def inverse_transform(theta: Tensor, x: Tensor) -> Tensor:
        return (theta - posterior_mean(x)) / posterior_std

    num_rejections = 0
    for _ in range(num_trials):
        thetas = prior.sample((num_cal,))
        xs = simulator(thetas)
        posterior_samples = sample_posterior(1, xs).squeeze(0)
        x_o = simulator(prior.sample((1,)))

        if method == LC2ST:
            lc2st = LC2ST(
                thetas, xs, posterior_samples, num_trials_null=num_trials_null
            )
            eval_kwargs = {"theta_o": sample_posterior(num_eval, x_o).squeeze(1)}
        else:
            lc2st = LC2ST_NF(
                thetas,
                xs,
                posterior_samples,
                flow_inverse_transform=inverse_transform,
                flow_base_dist=torch.distributions.MultivariateNormal(
                    torch.zeros(dim), torch.eye(dim)
                ),
                num_eval=num_eval,
                num_trials_null=num_trials_null,
            )
            eval_kwargs = {}

        lc2st.train_under_null_hypothesis(verbosity=0).train_on_observed_data()
        num_rejections += int(lc2st.reject_test(x_o=x_o, alpha=alpha, **eval_kwargs))

    result = binomtest(num_rejections, num_trials, alpha, alternative="greater")
    assert result.pvalue > 0.01, (
        f"LC2ST rejected the exact posterior in {num_rejections} of {num_trials} "
        f"independent trials, expected about {alpha * num_trials:.1f} "
        f"(p-value: {result.pvalue:.4f})."
    )


def test_lc2st_classifier_kwargs_override(cal_data):
    """Test that user overrides merge with defaults correctly
    and do not mutate global state."""
    custom_kwargs = {"max_iter": 50}
    lc2st_override = LC2ST(
        cal_data.thetas,
        cal_data.xs,
        cal_data.posterior_samples,
        classifier="mlp",
        classifier_kwargs=custom_kwargs,
        device="cpu",
    )

    assert lc2st_override.clf_kwargs["max_iter"] == 50
    assert lc2st_override.clf_kwargs["activation"] == "relu"

    lc2st_clean = LC2ST(
        cal_data.thetas,
        cal_data.xs,
        cal_data.posterior_samples,
        classifier="mlp",
        classifier_kwargs=None,
        device="cpu",
    )
    assert lc2st_clean.clf_kwargs["max_iter"] == 1000


def test_lc2st_nf_validates_and_cleans_before_inverse_transform():
    """LC2ST_NF must validate inputs and drop NaN/Inf rows in xs before calling
    flow_inverse_transform, emitting the warning only once."""
    seen_calls = []

    def inverse_transform(theta: Tensor, x: Tensor) -> Tensor:
        assert torch.isfinite(x).all(), "inverse transform received NaN/Inf in xs"
        seen_calls.append((theta, x))
        return theta

    base_dist = torch.distributions.MultivariateNormal(torch.zeros(2), torch.eye(2))
    prior = torch.randn(10, 2)
    post = torch.randn(10, 2)
    xs = torch.randn(10, 2)
    xs[0, 0] = float("nan")
    xs[1, 1] = float("inf")

    with pytest.warns(UserWarning, match="Found 1 NaNs and 1 Infs in xs") as record:
        lc2st = LC2ST_NF(
            prior_samples=prior,
            xs=xs,
            posterior_samples=post,
            flow_inverse_transform=inverse_transform,
            flow_base_dist=base_dist,
            num_eval=10,
        )
    assert len([w for w in record if "NaNs and" in str(w.message)]) == 1
    assert len(seen_calls) == 2
    assert torch.equal(seen_calls[0][0], prior[2:])
    assert torch.equal(seen_calls[0][1], xs[2:])
    assert torch.equal(seen_calls[1][0], post[2:])
    assert torch.equal(seen_calls[1][1], xs[2:])
    assert torch.equal(lc2st.theta_q, prior[2:])
    assert torch.equal(lc2st.theta_p, post[2:])
    assert torch.equal(lc2st.x_p, xs[2:])

    # Mismatched shapes and all-NaN xs fail before flow_inverse_transform runs.
    def fail_if_called(theta: Tensor, x: Tensor) -> Tensor:
        raise AssertionError("flow_inverse_transform should not be called")

    with pytest.raises(ValueError, match="Sample size mismatch"):
        LC2ST_NF(
            prior_samples=torch.randn(10, 2),
            xs=torch.randn(8, 2),
            posterior_samples=torch.randn(10, 2),
            flow_inverse_transform=fail_if_called,
            flow_base_dist=base_dist,
            num_eval=10,
        )

    with pytest.raises(ValueError, match="No valid data entries left"):
        LC2ST_NF(
            prior_samples=torch.randn(2, 2),
            xs=torch.full((2, 2), float("nan")),
            posterior_samples=torch.randn(2, 2),
            flow_inverse_transform=fail_if_called,
            flow_base_dist=base_dist,
            num_eval=10,
        )
