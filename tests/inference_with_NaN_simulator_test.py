# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import logging
import math
import warnings
from copy import deepcopy

import pytest
import torch
from torch import eye, nn, ones, zeros
from torch.distributions import MultivariateNormal
from torch.optim.adam import Adam

from sbi import utils as utils
from sbi.diagnostics import run_sbc
from sbi.inference import (
    MNPE,
    NLE_A,
    NPE_A,
    NPE_B,
    NPE_C,
    NRE_B,
    DirectPosterior,
    simulate_for_sbi,
)
from sbi.neural_nets.embedding_nets import FCEmbedding
from sbi.simulators.linear_gaussian import (
    linear_gaussian,
    samples_true_posterior_linear_gaussian_uniform_prior,
)
from sbi.utils import RestrictionEstimator
from sbi.utils.metrics import check_c2st
from sbi.utils.restriction_estimator import _class_weights
from sbi.utils.sbiutils import handle_invalid_x
from sbi.utils.user_input_checks import (
    check_sbi_inputs,
    process_prior,
    process_simulator,
)


@pytest.mark.parametrize(
    "x_shape",
    (
        torch.Size((10, 1)),
        torch.Size((10, 10)),
    ),
)
def test_handle_invalid_x(x_shape):
    x = torch.rand(x_shape)
    x[x < 0.1] = float("nan")
    x[x > 0.9] = float("inf")
    x[-1, :] = 1.0  # make sure there is one row of valid entries.

    x_is_valid, *_ = handle_invalid_x(x, exclude_invalid_x=True)

    assert torch.isfinite(x[x_is_valid]).all()


@pytest.mark.parametrize("snpe_method", [NPE_A, NPE_C])
def test_z_scoring_warning(snpe_method: type):
    # Create data with extreme outlier.
    num_dim = 2
    theta = torch.ones(100, num_dim)
    x = torch.rand(100, num_dim)
    x[0, 0] = 1e7  # Single extreme outlier

    # Make sure a warning is raised because of extreme outliers that may cause
    # precision loss during z-scoring.
    with pytest.warns(UserWarning, match="extreme outliers"):
        snpe_method(utils.BoxUniform(zeros(num_dim), ones(num_dim))).append_simulations(
            theta, x
        ).train(max_num_epochs=1)


def _round_one_data_with_nan(trainer_class: type = NPE_C, num_dim: int = 2):
    """Build a trainer plus round-one data containing a single NaN row.

    Passing a proposal that is not the prior makes `append_simulations()` treat the very
    first batch as round one, which is where the strict atomic check applies. Nothing is
    trained, so these tests are fast.
    """
    prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))
    theta = prior.sample((20,))
    x = theta + 0.1 * torch.randn(20, num_dim)
    x[0, 0] = float("nan")
    proposal = utils.BoxUniform(-1.0 * ones(num_dim), 1.0 * ones(num_dim))

    return trainer_class(prior=prior, show_progress_bars=False), theta, x, proposal


@pytest.mark.parametrize("trainer_class", (NPE_B, NPE_C, MNPE))
def test_multiround_raises_on_invalid_x(trainer_class):
    """Multi-round NPE must reject invalid simulations unless its loss is per-row.

    `exclude_invalid_x` defaults to False for rounds > 0. NPE-C normalizes over atoms
    drawn from the batch, MNPE always does since it is never a MoG, and NPE-B normalizes
    its importance weights across the batch, so discarding rows biases all three. The
    check was dead between v0.23.0 and v0.27.0 because it compared the class name
    against the pre-rename `SNPE_C`.
    """
    inference, theta, x, proposal = _round_one_data_with_nan(trainer_class)

    with pytest.raises(ValueError, match="does not allow invalid simulations"):
        inference.append_simulations(theta, x, proposal=proposal)


def test_multiround_npe_c_warns_when_excluding_invalid_x(caplog):
    """With an explicit `exclude_invalid_x=True`, NPE-C warns instead of raising."""
    inference, theta, x, proposal = _round_one_data_with_nan()

    with caplog.at_level(logging.WARNING), warnings.catch_warnings():
        # The proposal is not a NeuralPosterior, which warns separately.
        warnings.simplefilter("ignore", UserWarning)
        inference.append_simulations(
            theta, x, proposal=proposal, exclude_invalid_x=True
        )

    assert "Multiround NPE_C" in caplog.text
    assert "systematically wrong results" in caplog.text
    # The single invalid row was discarded.
    assert inference.get_simulations()[0].shape[0] == theta.shape[0] - 1


def test_single_round_tolerates_invalid_x(caplog):
    """Round 0 uses the plain log-prob loss, so discarding invalid rows is safe.

    Guards the `current_round > 0` gate: without a proposal the strict check must not
    apply, or ordinary single-round training would start raising. One trainer covers
    the gate, since no NPE subclass overrides `append_simulations` and round 0
    short-circuits the per-row check.
    """
    prior = utils.BoxUniform(-2.0 * ones(2), 2.0 * ones(2))
    theta = prior.sample((20,))
    x = theta + 0.1 * torch.randn(20, 2)
    x[0, 0] = float("nan")

    inference = NPE_C(prior=prior, show_progress_bars=False)
    with caplog.at_level(logging.WARNING):
        inference.append_simulations(theta, x)  # must not raise

    assert "Found 1 NaN simulations" in caplog.text
    assert "does not allow invalid simulations" not in caplog.text


def test_npe_c_checks_the_current_proposal_not_the_previous_round():
    """The guard must judge the proposal being appended, not the last trained round.

    A MoG round sets `use_non_atomic_loss=True`. If the guard read that flag, the next
    round with a non-MoG proposal would take the lenient branch, keep the invalid rows,
    and then train atomically on them.
    """
    prior = utils.BoxUniform(-2.0 * ones(2), 2.0 * ones(2))
    inference = NPE_C(prior=prior, density_estimator="mdn", show_progress_bars=False)

    theta = prior.sample((100,))
    x = theta + 0.1 * torch.randn(100, 2)
    inference.append_simulations(theta, x).train(max_num_epochs=1)
    mog_proposal = inference.build_posterior().set_default_x(x[0])

    # A MoG proposal selects the non-atomic loss and records it on the trainer.
    theta = mog_proposal.sample((100,), show_progress_bars=False)
    x = theta + 0.1 * torch.randn(100, 2)
    inference.append_simulations(theta, x, proposal=mog_proposal)
    inference.train(max_num_epochs=1)
    assert inference.use_non_atomic_loss, "expected the MoG path in this round"

    # The next round uses a non-MoG proposal, so the atomic loss applies again.
    non_mog_proposal = utils.BoxUniform(-1.0 * ones(2), ones(2))
    theta = non_mog_proposal.sample((100,))
    x = theta + 0.1 * torch.randn(100, 2)
    x[0, 0] = float("nan")

    with pytest.raises(ValueError, match="does not allow invalid simulations"):
        inference.append_simulations(theta, x, proposal=non_mog_proposal)


def test_multiround_npe_a_tolerates_invalid_x(caplog):
    """NPE-A trains on the plain log-prob, so discarding rows cannot bias it."""
    inference, theta, x, proposal = _round_one_data_with_nan(NPE_A)

    with caplog.at_level(logging.WARNING), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        inference.append_simulations(theta, x, proposal=proposal)  # must not raise

    assert "Found 1 NaN simulations" in caplog.text
    assert "does not allow invalid simulations" not in caplog.text


@pytest.mark.slow
@pytest.mark.parametrize(
    ("method", "percent_nans"),
    (
        (NPE_C, 0.05),
        pytest.param(NLE_A, 0.05, marks=pytest.mark.xfail),
        pytest.param(NRE_B, 0.05, marks=pytest.mark.xfail),
    ),
)
def test_inference_with_nan_simulator(method: type, percent_nans: float):
    # likelihood_mean will be likelihood_shift+theta
    num_dim = 3
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)
    x_o = zeros(1, num_dim)
    num_samples = 500
    num_simulations = 5000

    def linear_gaussian_nan(
        theta, likelihood_shift=likelihood_shift, likelihood_cov=likelihood_cov
    ):
        x = linear_gaussian(theta, likelihood_shift, likelihood_cov)
        # Set nan randomly.
        x[torch.rand(x.shape) < (percent_nans * 1.0 / x.shape[1])] = float("nan")

        return x

    prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))
    target_samples = samples_true_posterior_linear_gaussian_uniform_prior(
        x_o,
        likelihood_shift=likelihood_shift,
        likelihood_cov=likelihood_cov,
        num_samples=num_samples,
        prior=prior,
    )

    simulator = process_simulator(linear_gaussian_nan, prior, False)
    check_sbi_inputs(simulator, prior)
    inference = method(prior=prior)

    theta, x = simulate_for_sbi(simulator, prior, num_simulations)
    _ = inference.append_simulations(theta, x).train()
    posterior = inference.build_posterior()

    samples = posterior.sample((num_samples,), x=x_o)

    # Compute the c2st and assert it is near chance level of 0.5.
    check_c2st(samples, target_samples, alg=f"{method}")

    # run sbc
    num_sbc_samples = 100
    thetas = prior.sample((num_sbc_samples,))
    xs = simulator(thetas)
    ranks, daps = run_sbc(thetas, xs, posterior, num_posterior_samples=1000)
    assert torch.isfinite(ranks).all()


@pytest.mark.slow
def test_inference_with_restriction_estimator():
    # likelihood_mean will be likelihood_shift+theta
    num_dim = 3
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)
    x_o = zeros(1, num_dim)
    num_samples = 1000
    num_simulations = 1000

    def linear_gaussian_nan(
        theta, likelihood_shift=likelihood_shift, likelihood_cov=likelihood_cov
    ):
        condition = theta[:, 0] < 0.0
        x = linear_gaussian(theta, likelihood_shift, likelihood_cov)
        x[condition] = float("nan")

        return x

    prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))
    target_samples = samples_true_posterior_linear_gaussian_uniform_prior(
        x_o,
        likelihood_shift=likelihood_shift,
        likelihood_cov=likelihood_cov,
        num_samples=num_samples,
        prior=prior,
    )

    simulator = process_simulator(linear_gaussian_nan, prior, False)
    check_sbi_inputs(simulator, prior)
    restriction_estimator = RestrictionEstimator(prior=prior)
    proposal = prior
    num_rounds = 2

    for r in range(num_rounds):
        theta, x = simulate_for_sbi(simulator, proposal, num_simulations)
        restriction_estimator.append_simulations(theta, x)
        if r < num_rounds - 1:
            _ = restriction_estimator.train()
        proposal = restriction_estimator.restrict_prior()

    all_theta, all_x, _ = restriction_estimator.get_simulations()

    # test passing restricted prior to inference and using process_prior, see #790.
    restricted_prior = restriction_estimator.restrict_prior()
    prior = process_prior(restricted_prior)[0]

    # Any method can be used in combination with the `RejectionEstimator`.
    inference = NPE_C(prior=prior)
    posterior_estimator = inference.append_simulations(all_theta, all_x).train()

    # Build posterior.
    posterior = DirectPosterior(
        prior=prior,
        posterior_estimator=posterior_estimator,
    ).set_default_x(x_o)

    samples = posterior.sample((num_samples,))

    # Compute the c2st and assert it is near chance level of 0.5.
    check_c2st(samples, target_samples, alg=f"{NPE_C}")


def test_restriction_estimator_runs_max_num_epochs_and_keeps_the_best_weights():
    """A run that hits `max_num_epochs` trains that many epochs, then its best one."""
    prior = utils.BoxUniform(-2 * ones(2), 2 * ones(2))
    theta = prior.sample((200,))
    x = theta.clone()
    x[theta[:, 0] > 1.0] = float("nan")

    estimator = RestrictionEstimator(prior=prior)
    estimator.append_simulations(theta, x)
    with pytest.raises(ValueError, match="max_num_epochs"):
        estimator.train(max_num_epochs=0)

    # Epoch 2 scores best; `snapshots` holds the weights each epoch ended with.
    scores, snapshots = iter([-2.0, -1.0, -3.0]), []
    converged = estimator._converged

    def scripted_converged(stop_after_epochs):
        estimator._val_log_prob = next(scores, -3.0)
        snapshots.append(deepcopy(estimator._classifier.state_dict()))
        return converged(stop_after_epochs)

    estimator._converged = scripted_converged
    # `stop_after_epochs` is large so the run cannot converge early.
    classifier = estimator.train(
        training_batch_size=50, stop_after_epochs=50, max_num_epochs=3
    )

    assert len(snapshots) == 3
    assert all(
        torch.equal(classifier.state_dict()[k], v) for k, v in snapshots[1].items()
    )


def _restricted_box_prior(num_simulations: int = 300, max_num_epochs: int = 2):
    prior = utils.BoxUniform(-2 * ones(2), 2 * ones(2))
    theta = prior.sample((num_simulations,))
    x = theta.clone()
    x[theta[:, 0] > 1.0] = float("nan")
    restriction_estimator = RestrictionEstimator(prior=prior)
    restriction_estimator.append_simulations(theta, x).train(
        max_num_epochs=max_num_epochs
    )
    return restriction_estimator


def test_restriction_estimator_train_accepts_auto_subsample_weight():
    """`subsample_invalid_sims="auto"` is applied to the validation loss."""
    prior = MultivariateNormal(torch.zeros(2), torch.eye(2))
    theta = prior.sample((200,))
    x = theta + 0.1 * torch.randn_like(theta)
    x[:100] = float("nan")

    estimator = RestrictionEstimator(prior=prior)
    classifier = estimator.append_simulations(theta, x).train(
        subsample_invalid_sims="auto",
        training_batch_size=20,
        max_num_epochs=1,
    )

    assert isinstance(classifier, nn.Module)


def test_restrict_prior_uses_the_passed_classifier():
    """`restrict_prior(classifier=...)` decides with the classifier it is given.

    The given classifier predicts `valid` exactly where theta_0 < 0, while the
    trained one accepts up to theta_0 = 1.
    """
    restriction_estimator = _restricted_box_prior()
    classifier = nn.Linear(2, 2)
    with torch.no_grad():
        classifier.weight.copy_(torch.tensor([[0.0, 0.0], [-100.0, 0.0]]))
        classifier.bias.zero_()

    restricted_prior = restriction_estimator.restrict_prior(
        classifier=classifier, reweigh_factor=0.5
    )
    samples = restricted_prior.sample((200,), print_rejected_frac=False)

    assert (samples[:, 0] < 0.0).all()


def test_restrict_prior_with_reweigh_factor():
    """With `reweigh_factor`, samples lie where simulations are valid (theta_0 <= 1),
    and a larger factor accepts fewer parameter sets."""
    restriction_estimator = _restricted_box_prior(1000, max_num_epochs=20)

    restricted_prior = restriction_estimator.restrict_prior(reweigh_factor=0.5)
    samples = restricted_prior.sample((500,), print_rejected_frac=False)
    assert (samples[:, 0] > 1.0).float().mean() < 0.05

    acceptance = [
        restriction_estimator.restrict_prior(reweigh_factor=factor).prior_acceptance()
        for factor in (0.1, 0.9)
    ]
    assert acceptance[1] < acceptance[0]


@pytest.mark.parametrize("prior", ("uniform", "gaussian"))
def test_restricted_prior_log_prob(prior):
    """Test whether the log-prob method of the restricted prior works appropriately."""

    def simulator(theta):
        perturbed_theta = theta + 0.5 * torch.randn(2)
        perturbed_theta[theta[:, 0] < 0.8] = torch.as_tensor([
            float("nan"),
            float("nan"),
        ])
        return perturbed_theta

    if prior == "uniform":
        prior = utils.BoxUniform(-2 * torch.ones(2), 2 * torch.ones(2))
    else:
        prior = MultivariateNormal(torch.zeros(2), torch.eye(2))

    prior, _, prior_returns_numpy = process_prior(prior)
    simulator = process_simulator(simulator, prior, prior_returns_numpy)
    theta, x = simulate_for_sbi(simulator, prior, 1000)

    restriction_estimator = RestrictionEstimator(prior=prior)
    restriction_estimator.append_simulations(theta, x)
    _ = restriction_estimator.train(max_num_epochs=40)
    restricted_prior = restriction_estimator.restrict_prior()

    # test restricted prior log_prob
    restricted_prior, _, _ = process_prior(restricted_prior)

    def integrate_grid(distribution):
        resolution = 500
        range_ = 4
        x = torch.linspace(-range_, range_, resolution)
        y = torch.linspace(-range_, range_, resolution)
        X, Y = torch.meshgrid(x, y, indexing="ij")
        xy = torch.stack([X, Y])
        xy = torch.reshape(xy, (2, resolution**2)).T
        dist_on_grid = torch.exp(distribution.log_prob(xy))
        integral = torch.sum(dist_on_grid) / resolution**2 * (2 * range_) ** 2
        return integral

    integal_restricted = integrate_grid(restricted_prior)
    error = torch.abs(integal_restricted - torch.as_tensor(1.0))
    assert error < 0.015, "The restricted prior does not integrate to one."

    theta = prior.sample((10_000,))
    restricted_prior_probs = torch.exp(restricted_prior.log_prob(theta))

    valid_thetas = restricted_prior._accept_reject_fn(theta).bool()
    assert torch.all(restricted_prior_probs[valid_thetas] > 0.0), (
        "Accepted theta have zero probability."
    )
    assert torch.all(restricted_prior_probs[torch.logical_not(valid_thetas)] == 0.0), (
        "Rejected theta has non-zero probability."
    )


def test_restricted_prior_sir_uses_oversampling_factor():
    """SIR sampling evaluates `oversampling_factor` candidates per returned sample."""
    prior = utils.BoxUniform(-ones(2), ones(2))
    num_candidates = []

    def accept_reject_fn(theta):
        num_candidates.append(theta.shape[0])
        return ones(theta.shape[0], dtype=torch.bool)

    restricted_prior = utils.RestrictedPrior(
        prior, accept_reject_fn, posterior=prior, sample_with="sir"
    )
    restricted_prior.sample((10,), oversampling_factor=4)

    assert sum(num_candidates) == 40


def test_restricted_prior_log_prob_one_value_per_theta():
    """log_prob and SIR work when prior and restriction return shape (N, 1)."""
    # A univariate prior without `Independent` returns log probs of shape (N, 1).
    prior = torch.distributions.Normal(zeros(1), ones(1))

    def accept_reject_fn(theta):
        return theta > 0.0

    restricted_prior = utils.RestrictedPrior(prior, accept_reject_fn)
    theta = torch.tensor([[0.5], [-0.5], [1.0]])
    log_prob = restricted_prior.log_prob(theta, norm_restricted_prior=False)

    expected = prior.log_prob(theta).squeeze(1)
    expected[1] = float("-inf")
    assert torch.equal(log_prob, expected)

    # Keep sizes tiny: a shape bug here builds (N, N) importance weights.
    restricted_prior = utils.RestrictedPrior(
        prior, accept_reject_fn, posterior=prior, sample_with="sir"
    )
    samples = restricted_prior.sample((2,), oversampling_factor=4)
    assert samples.shape == (2, 1) and bool((samples > 0).all())


def test_restricted_prior_log_prob_has_the_prior_gradient():
    """log_prob has the prior's gradient, which VI and the FNPE iid score need."""
    restricted_prior = utils.RestrictedPrior(
        MultivariateNormal(zeros(2), eye(2)),
        # NumPy, and only for shape (N, dim), like a classifier.
        lambda theta: torch.as_tensor(theta.numpy()[:, 0] > -1.0),
    )
    # The FNPE iid score passes theta of shape (N, 1, dim).
    theta = torch.tensor(
        [[[-2.0, 1.0]], [[0.5, 1.0]], [[2.0, 1.0]]], requires_grad=True
    )
    (grad,) = torch.autograd.grad(restricted_prior.log_prob(theta).sum(), theta)
    # MVN(0, I) has the log-density gradient -theta; the rejected theta has none.
    expected = torch.tensor([[[0.0, 0.0]], [[-0.5, -1.0]], [[-2.0, -1.0]]])
    assert torch.allclose(grad, expected)


def test_density_thresholder_keeps_quantile_of_univariate_prior():
    """The threshold is the quantile also when log_prob returns shape (N, 1)."""
    torch.manual_seed(0)
    prior = torch.distributions.Normal(zeros(1), ones(1))
    thresholder = utils.get_density_thresholder(
        prior, quantile=0.1, num_samples_to_estimate_support=10_000
    )
    accepted = thresholder(prior.sample((10_000,))).float().mean()
    assert abs(accepted - 0.9) < 0.02, f"accepted fraction {accepted:.3f}"


def test_restricted_prior_sir_samples_truncated_prior():
    """SIR samples follow the prior truncated to the restriction."""
    torch.manual_seed(0)
    prior = MultivariateNormal(zeros(2), eye(2))
    # A shifted proposal, like a posterior, needs reweighting by the prior.
    proposal = MultivariateNormal(torch.tensor([0.5, 0.0]), eye(2))

    def accept_reject_fn(theta):
        return theta[:, 0] > 0.0

    restricted_prior = utils.RestrictedPrior(
        prior, accept_reject_fn, posterior=proposal, sample_with="sir"
    )
    samples = restricted_prior.sample((5_000,), oversampling_factor=64)

    assert torch.all(samples[:, 0] > 0.0)
    # theta_0 follows a standard half-normal distribution, with mean sqrt(2 / pi).
    assert abs(samples[:, 0].mean().item() - math.sqrt(2 / math.pi)) < 0.05


def test_restricted_prior_sir_raises_without_accepted_candidates():
    """SIR sampling raises instead of looping forever when no candidate is accepted."""
    prior = utils.BoxUniform(-ones(2), ones(2))

    def reject_all(theta):
        return zeros(theta.shape[0], dtype=torch.bool)

    restricted_prior = utils.RestrictedPrior(
        prior, reject_all, posterior=prior, sample_with="sir"
    )
    with pytest.raises(RuntimeError, match="finite importance weight"):
        restricted_prior.sample((10,), oversampling_factor=16)


def test_restricted_prior_sir_ignores_rejected_candidates_at_zero_draw(monkeypatch):
    """A uniform draw of exactly 0 in SIR does not select a rejected candidate."""
    torch.manual_seed(0)
    prior = MultivariateNormal(zeros(2), eye(2))

    def accept_reject_fn(theta):
        return theta[:, 0] > 0.0

    restricted_prior = utils.RestrictedPrior(
        prior, accept_reject_fn, posterior=prior, sample_with="sir"
    )
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: zeros(args[0], 1))
    samples = restricted_prior.sample((100,), oversampling_factor=8)

    assert torch.all(samples[:, 0] > 0.0)


def test_restriction_estimator_rejects_empty_split_then_trains(monkeypatch):
    """One simulation raises a clear error. After appending more, fewer rows than
    `training_batch_size` still train the classifier, and the prior can be restricted.
    """
    steps = []
    monkeypatch.setattr(Adam, "step", lambda *a, **kw: steps.append(1))
    torch.manual_seed(0)
    prior = utils.BoxUniform(-ones(2), ones(2))
    theta = prior.sample((1,))
    restriction_estimator = RestrictionEstimator(prior=prior)
    restriction_estimator.append_simulations(theta, theta.clone())
    with pytest.raises(ValueError, match="validation_fraction"):
        restriction_estimator.train(max_num_epochs=1)

    # 100 valid and 900 invalid simulations: "auto" draws about 180 rows per epoch.
    theta = prior.sample((1000,))
    x = theta.clone()
    x[100:] = float("nan")
    restriction_estimator.append_simulations(theta, x)
    restriction_estimator.train(
        training_batch_size=200, max_num_epochs=1, subsample_invalid_sims="auto"
    )
    assert steps
    restriction_estimator.restrict_prior()


def test_restriction_estimator_rejects_fewer_than_two_draws():
    """Sampling weights that draw one training row raise a clear error."""
    prior = utils.BoxUniform(-ones(2), ones(2))
    theta = prior.sample((10,))
    restriction_estimator = RestrictionEstimator(
        prior=prior, decision_criterion=lambda x: torch.arange(len(x)) == 0
    )
    restriction_estimator.append_simulations(theta, theta.clone())
    with pytest.raises(ValueError, match="subsample_invalid_sims"):
        # One valid and eight invalid training rows at weight 0.1 draw 1.8 rows.
        restriction_estimator.train(subsample_invalid_sims=0.1)


def test_restriction_estimator_returns_the_best_epoch_scored_on_all_rows():
    """At `max_num_epochs`, `train()` returns the weights of its best epoch, and each
    epoch is scored on every validation row."""
    prior = utils.BoxUniform(-ones(2), ones(2))
    theta = prior.sample((1000,))
    label = (theta[:, 0] >= 0).long()
    x = theta.clone()
    x[label == 0] = float("nan")
    estimator = RestrictionEstimator(prior=prior, model="mlp")
    estimator.append_simulations(theta, x)
    # 250 validation rows fill one batch of 200 and part of a second.
    classifier = estimator.train(
        training_batch_size=50,
        learning_rate=5e-2,
        validation_fraction=0.25,
        max_num_epochs=5,
        stop_after_epochs=50,
    )

    holdout = estimator._calibration_indices
    with torch.no_grad():
        logits = classifier.eval()(theta[holdout])
    log_prob = -nn.functional.cross_entropy(logits, label[holdout]).item()
    assert log_prob == pytest.approx(max(estimator._validation_log_probs), rel=1e-5)


def test_restriction_estimator_never_trains_on_the_calibration_rows():
    """The rows that tune the threshold stay out of training in later rounds."""
    trained = []

    def build(batch_theta):
        net = nn.Sequential(nn.Linear(2, 10), nn.ReLU(), nn.Linear(10, 2))
        net.register_forward_hook(
            lambda module, inputs, _: (
                trained.append(inputs[0]) if module.training else None
            )
        )
        return net

    prior = utils.BoxUniform(-ones(2), ones(2))
    estimator = RestrictionEstimator(prior=prior, model=build)
    for _ in range(2):
        theta = prior.sample((500,))
        x = theta.clone()
        x[theta[:, 0] < 0] = float("nan")
        estimator.append_simulations(theta, x)
        estimator.train(training_batch_size=50, max_num_epochs=1)

    calibration = torch.cat(estimator._theta_roundwise)[estimator._calibration_indices]
    trained_rows = torch.cat(trained)
    assert not (calibration[:, None] == trained_rows[None]).all(-1).any()


def test_restriction_estimator_labels_rows_with_any_nan_or_inf_invalid():
    """A row with a NaN or Inf in any entry is invalid, also in a batch without any
    valid row."""
    prior = utils.BoxUniform(-ones(2), ones(2))
    estimator = RestrictionEstimator(prior=prior)
    x = zeros(3, 2)
    x[1, 0] = float("nan")
    x[2, 1] = float("inf")
    estimator.append_simulations(prior.sample((3,)), x)
    estimator.append_simulations(prior.sample((2,)), torch.full((2, 2), float("nan")))
    assert estimator.get_simulations()[2].tolist() == [1, 0, 0, 0, 0]


@pytest.mark.parametrize(
    "loss_importance_weights, label, expected",
    [(0.0, [0, 1], [0.0, 2.0]), (True, [1, 1], [1.0, 1.0])],
)
def test_restriction_estimator_class_weights(loss_importance_weights, label, expected):
    """`0.0` is used as given, and `True` with one class present keeps both weights
    positive."""
    weights = _class_weights(torch.tensor(label), loss_importance_weights)
    assert weights.tolist() == expected


@pytest.mark.parametrize("model", ("resnet", "mlp"))
@pytest.mark.parametrize("output_dim", (2, 16))
def test_restriction_estimator_with_embedding_net(model, output_dim):
    """Built-in classifiers infer `in_features` from `embedding_net` output size."""
    torch.manual_seed(0)
    prior = utils.BoxUniform(-ones(5), ones(5))
    theta = prior.sample((60,))
    x = theta.clone()
    x[theta[:, 0] > 0.0] = float("nan")

    embedding_net = FCEmbedding(input_dim=5, output_dim=output_dim)
    estimator = RestrictionEstimator(
        prior=prior, model=model, embedding_net=embedding_net
    )
    estimator.append_simulations(theta, x)
    classifier = estimator.train(training_batch_size=16, max_num_epochs=2)
    assert classifier(theta[:4]).shape == (4, 2)

    restricted_prior = estimator.restrict_prior()
    samples = restricted_prior.sample((8,), print_rejected_frac=False)
    assert samples.shape == (8, 5)
    log_probs = restricted_prior.log_prob(samples, norm_restricted_prior=False)
    assert log_probs.shape == (8,) and torch.isfinite(log_probs).all()


@pytest.mark.parametrize("model", ("resnet", "mlp"))
def test_restriction_estimator_probes_batchnorm_embedding_in_eval_mode(model):
    """Probing `embedding_net` during build does not fail on batch size 1 or update
    BatchNorm running statistics."""
    prior = utils.BoxUniform(-ones(4), ones(4))
    theta = prior.sample((20,))
    bn = nn.BatchNorm1d(8)
    embedding_net = nn.Sequential(nn.Linear(4, 8), bn, nn.ReLU())
    estimator = RestrictionEstimator(
        prior=prior, model=model, embedding_net=embedding_net
    )

    builder = estimator.build_resnet if model == "resnet" else estimator.build_mlp
    classifier = builder(theta)

    assert bn.training
    assert int(bn.num_batches_tracked.item()) == 0
    assert classifier(theta[:4]).shape == (4, 2)
