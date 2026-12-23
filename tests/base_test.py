# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import re
import warnings

import pytest
import torch

import sbi.inference
from sbi import utils
from sbi.diagnostics import LC2ST
from sbi.inference import (
    FMPE,
    NPE,
    NPSE,
    MCMCPosterior,
    MarginalTrainer,
    RejectionPosterior,
    Simformer,
    VectorFieldPosterior,
    infer,
)
from sbi.inference.posteriors import EnsemblePosterior
from sbi.inference.trainers import nle, npe, nre
from sbi.neural_nets import FlowMatchingConfig
from sbi.utils.removed_names import REMOVED_MODULES, REMOVED_NAMES, RENAMED_METHODS
from sbi.utils.sbiutils import log_prob_or_potential


def test_infer():
    # Example is taken from 00_getting_started.ipynb
    num_dim = 3
    prior = utils.BoxUniform(low=-2 * torch.ones(num_dim), high=2 * torch.ones(num_dim))

    def simulator(parameter_set):
        return 1.0 + parameter_set + torch.randn(parameter_set.shape) * 0.1

    posterior = infer(simulator, prior, method="NPE_A", num_simulations=10)
    assert posterior is not None, "Most basic use of 'infer' failed"
    posterior = infer(
        simulator,
        prior,
        method="NPE_A",
        num_simulations=10,
        init_kwargs={"num_components": 5},
        train_kwargs={"max_num_epochs": 2},
        build_posterior_kwargs={"prior": prior},
    )
    assert posterior is not None, "Using 'infer' with keyword arguments failed"


@pytest.mark.parametrize("training_batch_size", (1, 10, 100))
def test_get_dataloaders(training_batch_size):
    N = 1000
    validation_fraction = 0.1

    inferer = NPE()
    inferer.append_simulations(torch.ones(N), torch.zeros(N))
    _, val_loader = inferer.get_dataloaders(
        0,
        training_batch_size=training_batch_size,
        validation_fraction=validation_fraction,
    )

    assert len(val_loader) * val_loader.batch_size == int(validation_fraction * N)


@pytest.mark.parametrize(
    "num_simulations, validation_fraction",
    [(1, 0.1), (10, 0.0)],
)
def test_get_dataloaders_rejects_empty_split(num_simulations, validation_fraction):
    """An empty training or validation split raises a clear error."""
    inferer = NPE()
    inferer.append_simulations(
        torch.zeros(num_simulations, 1), torch.zeros(num_simulations, 1)
    )
    with pytest.raises(ValueError, match="validation_fraction"):
        inferer.get_dataloaders(0, validation_fraction=validation_fraction)


@pytest.mark.parametrize("name", ("NPE", "NLE", "NRE"))
def test_shorthands_agree_across_import_paths(name):
    """`sbi.inference` and the trainer sub-package must resolve to the same class."""
    expected = getattr(sbi.inference, name)
    defining_modules = [m for m in (npe, nle, nre) if hasattr(m, name)]

    assert defining_modules, (
        f"No trainer sub-package defines {name}. Either the name moved or it "
        f"should not be parametrized here, which would make this test vacuous."
    )

    for module in defining_modules:
        assert getattr(module, name) is expected, (
            f"{module.__name__}.{name} disagrees with sbi.inference.{name}"
        )


def test_renamed_method_set_is_complete():
    """Pin the renamed names literally.

    The tests below parametrize over the tables, so dropping an entry would shrink
    their collection rather than fail them, and the name would fall back to a bare
    "cannot import name" for users with a green suite.
    """
    assert set(RENAMED_METHODS) == {
        "SNL",
        "SNLE",
        "SNLE_A",
        "SNPE_A",
        "SNPE_B",
        "SNPE",
        "SNPE_C",
        "APT",
        "SRE",
        "SNRE",
        "SNRE_B",
        "AALR",
        "SNRE_A",
        "CNRE",
        "SNRE_C",
        "ABC",
        "SMC",
    }


@pytest.mark.parametrize(("name", "replacement"), REMOVED_NAMES.items())
def test_removed_names_name_their_replacement(name, replacement):
    # The replacement must run as written.
    exec(replacement, {"theta": torch.randn(10, 2), "x": torch.randn(10, 2)})
    with pytest.raises(ImportError, match=re.escape(replacement)):
        exec(f"from sbi.inference import {name}", {})


@pytest.mark.parametrize(
    "package",
    (
        "sbi.utils",
        "sbi.inference.potentials",
        "sbi.inference.trainers.npe",
        "sbi.inference.trainers.nle",
        "sbi.inference.trainers.nre",
        "sbi.neural_nets.net_builders",
    ),
)
def test_every_package_that_exported_removed_names_raises(package):
    """Each package that exported a removed name needs its own `__getattr__`."""
    with pytest.raises(ImportError, match=r"from sbi\.inference import NPE`"):
        exec(f"from {package} import SNPE", {})


@pytest.mark.parametrize(("module", "replacement"), REMOVED_MODULES.items())
def test_removed_modules_name_their_replacement(module, replacement):
    """Every import form keeps the message.

    `from package import module` would drop it if the placeholder raised a
    `ModuleNotFoundError`.
    """
    exec(replacement, {})  # The replacement must exist.
    package, name = module.rsplit(".", 1)
    for statement in (
        f"import {module}",
        f"from {module} import anything",
        f"from {package} import {name}",
    ):
        with pytest.raises(ImportError, match=re.escape(replacement)):
            exec(statement, {})


@pytest.mark.parametrize(
    ("statement", "note"),
    (
        ("from sbi.inference import SNPE", "run `NPE` over several rounds"),
        ("from sbi.inference import SNRE_A", "run `NRE_A` over several rounds"),
        ("import sbi.inference.snle", "run `NLE` over several rounds"),
        ("from sbi.inference import ABC", None),
    ),
)
def test_sequential_names_point_to_multiround_inference(statement, note):
    """Only the old name is gone: the error must not read as if the method were."""
    with pytest.raises(ImportError) as error:
        exec(statement, {})
    if note is None:
        assert "several rounds" not in str(error.value)
    else:
        assert note in str(error.value)
        assert "02_multiround_inference.html" in str(error.value)


def test_unknown_names_still_raise_attribute_error():
    """Only removed names raise `ImportError`, so `hasattr()` keeps working."""
    assert not hasattr(sbi.inference, "not_an_sbi_name")
    assert not hasattr(utils, "not_an_sbi_name")


def test_infer_rejects_removed_method_names():
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    with pytest.raises(ValueError, match=r"Use method='npe' instead"):
        infer(lambda theta: theta, prior, method="snpe", num_simulations=10)


@pytest.mark.parametrize("method", ("abc", "smcabc"))
def test_infer_rejects_abc_methods(method):
    """`infer` has never been able to run ABC, so it must say so.

    The ABC classes take the simulator at construction and have no
    `append_simulations`/`train`, so every spelling used to end in the same opaque
    `TypeError` about a missing positional argument. One legacy and one canonical
    spelling, since they take different paths to the check.
    """
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    target = "SMCABC" if "smc" in method else "MCABC"

    with warnings.catch_warnings():
        # Must not advise a spelling `infer` cannot run either.
        warnings.simplefilter("error", FutureWarning)
        # Word boundary: `MCABC` is a substring of `SMCABC`.
        with pytest.raises(ValueError, match=rf"does not support.*\b{target}\b"):
            infer(
                lambda theta: theta,
                prior,
                method=method,
                num_simulations=10,
            )


def test_canonical_shorthands_do_not_warn():
    """`NPE`, `NLE` and `NRE` are the recommended names: exported and silent."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        assert sbi.inference.NPE is sbi.inference.NPE_C
        assert sbi.inference.NLE is sbi.inference.NLE_A
        assert sbi.inference.NRE is sbi.inference.NRE_B
    assert {"NPE", "NLE", "NRE", "infer"} <= set(sbi.inference.__all__)


def test_vector_field_posterior_ode_rejects_iid_and_guidance():
    """iid methods and guidance adjust the score, which ODE sampling does not use. An
    ensemble raises as well, also when it would not draw its ODE posterior."""
    theta, x = torch.randn(20, 2), torch.randn(20, 2)
    estimator = FlowMatchingConfig().build(theta, x)
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    posterior = VectorFieldPosterior(estimator, prior, sample_with="ode")
    sde_posterior = VectorFieldPosterior(estimator, prior, sample_with="sde")
    ensemble = EnsemblePosterior([sde_posterior, posterior], weights=[1.0, 0.0])
    potential_fn = posterior.potential_fn

    for sampled in (posterior, ensemble):
        with pytest.raises(ValueError, match="per observation.*ignores guidance"):
            sampled.sample(
                (1,),
                x=torch.zeros(3, 2),
                guidance_method="interval",
                guidance_params={},
                show_progress_bars=False,
            )
    assert posterior.potential_fn is potential_fn, "A rejected call keeps the binding."


def _trainer_with_scripted_validation(losses, method=NPE):
    """A trainer whose validation losses follow `losses`, then repeat the last one."""
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    theta = prior.sample((200,))
    x = theta + 0.1 * torch.randn_like(theta)

    inference = method(prior=prior, show_progress_bars=False)
    inference.append_simulations(theta, x)

    scripted = iter(losses)
    inference._validate_epoch = lambda *_a, **_kw: next(scripted, losses[-1])
    return inference


def test_max_num_epochs_is_the_number_of_epochs_trained():
    """`max_num_epochs` caps the epochs trained in total, also across a resume."""
    inference = _trainer_with_scripted_validation([10.0, 9.0, 8.0, 7.0, 6.0, 5.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inference.train(max_num_epochs=3, training_batch_size=50)
        inference.train(max_num_epochs=5, resume_training=True)

    assert inference.summary["epochs_trained"] == [3, 5]
    assert len(inference.summary["training_loss"]) == 5


def test_resume_training_keeps_the_patience_of_an_improving_last_epoch():
    """A resumed run allows `stop_after_epochs` fruitless epochs after its best one.

    The first run ends on its best epoch, 5, so `stop_after_epochs=3` stops the
    resumed run after epoch 8.
    """
    inference = _trainer_with_scripted_validation([10.0, 9.0, 8.0, 7.0, 6.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inference.train(max_num_epochs=5, stop_after_epochs=3, training_batch_size=50)
        inference.train(max_num_epochs=20, stop_after_epochs=3, resume_training=True)

    assert inference.epoch == 8


def test_resume_training_after_convergence_stays_converged():
    """A resumed run whose patience is already used up trains no further epochs."""
    # Best at epoch 2, so patience 2 runs out on epoch 4.
    inference = _trainer_with_scripted_validation([10.0, 9.0, 9.5])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        inference.train(max_num_epochs=10, stop_after_epochs=2, training_batch_size=50)
        inference.train(max_num_epochs=10, stop_after_epochs=2, resume_training=True)

    assert inference.epoch == 4
    assert inference.summary["converged"] == [True, True]
    assert not any("max_num_epochs" in str(w.message) for w in caught)


@pytest.mark.parametrize(
    "losses",
    (
        [10.0, 9.0, 8.0, 7.0, 6.0],
        [10.0, 9.0, 8.0, 7.0, 7.0],
    ),
    ids=("best-is-the-last-epoch", "best-is-an-earlier-epoch"),
)
def test_exhausted_epoch_budget_returns_the_best_weights(losses):
    """A run that hits `max_num_epochs` must end on the weights of its best epoch.

    Both shapes matter: a run still improving at the budget must not roll back to
    an earlier, worse checkpoint, and a run that got worse must roll back.
    """
    inference = _trainer_with_scripted_validation(losses)
    # `stop_after_epochs` is large so the run cannot converge early.
    inference.train(max_num_epochs=5, stop_after_epochs=50, training_batch_size=50)

    assert inference.epoch == 5
    assert inference._best_val_loss == min(losses)
    final = inference._neural_net.state_dict()
    assert all(
        torch.equal(final[k], v) for k, v in inference._best_model_state_dict.items()
    )


@pytest.mark.parametrize(
    ("losses", "max_num_epochs", "converged"),
    (
        # Flat after the first epoch, so the run converges long before the budget.
        ([1.0], 20, True),
        # Best at epoch 2, so patience 2 runs out on epoch 4, the last of the budget.
        ([10.0, 9.0, 9.5], 4, True),
        # Improving every epoch, so only the budget can stop it.
        ([10.0, 9.0, 8.0], 3, False),
    ),
    ids=("converged", "converged-on-the-last-epoch", "max-num-epochs-reached"),
)
def test_summary_records_why_training_stopped(losses, max_num_epochs, converged):
    """`summary["converged"]` says whether early stopping or the budget ended a run."""
    inference = _trainer_with_scripted_validation(losses)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        inference.train(
            max_num_epochs=max_num_epochs,
            stop_after_epochs=2 if converged else 50,
            training_batch_size=50,
        )

    assert inference.summary["converged"] == [converged]
    budget_warned = any("max_num_epochs" in str(w.message) for w in caught)
    assert budget_warned is not converged


@pytest.mark.parametrize(
    "train_kwargs",
    (
        {"max_num_epochs": 2},  # Stops at the budget.
        {"stop_after_epochs": 1},  # Converges.
    ),
)
def test_training_output_ends_with_a_newline(monkeypatch, capsys, train_kwargs):
    """Output after `train()` must not continue the epoch counter's line."""
    monkeypatch.delenv("TQDM_DISABLE", raising=False)
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    theta = prior.sample((100,))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # The epoch budget warning.
        NPE(prior=prior).append_simulations(theta, theta).train(**train_kwargs)

    out = capsys.readouterr().out
    assert "Epochs trained" in out
    assert out.endswith("\n")


def test_converged_message_is_plain_when_captured(monkeypatch, capsys):
    """Captured output must not start with the `\\r` that overwrites a progress line."""
    monkeypatch.setenv("TQDM_DISABLE", "1")
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))

    NPE(prior=prior)._report_convergence_at_end(
        converged=True, epoch=3, max_num_epochs=10
    )

    expected = "Neural network successfully converged after 3 epochs.\n"
    assert capsys.readouterr().out == expected


def test_best_val_loss_resets_between_runs():
    """A stale best-val-loss from run one must not leak into run two.

    Otherwise run two can converge immediately and restore run one's weights.
    """
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    theta = prior.sample((100,))
    x = theta + 0.1 * torch.randn_like(theta)

    inference = FMPE(prior=prior, show_progress_bars=False)
    inference.append_simulations(theta, x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inference.train(max_num_epochs=1)
        # A best that no later epoch can beat.
        inference._best_val_loss = float("-inf")
        inference.train(max_num_epochs=1, force_first_round_loss=True)

    assert inference._best_val_loss > float("-inf")


def test_noisy_loss_stopping_judges_the_smoothed_validation_loss():
    """The vector field trainers' stopping rule compares the moving average of the
    validation loss, the series it takes the spread from, not the raw loss.

    One raw outlier (1.0) is the raw best; the moving average never gets near it.
    """
    inference = _trainer_with_scripted_validation([10.0, 1.0, 10.0], method=FMPE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inference.train(max_num_epochs=20, stop_after_epochs=2, ema_loss_decay=0.5)

    smoothed = inference.summary["validation_loss"]
    assert inference.summary["best_validation_loss"] == [min(smoothed)]


def test_noisy_loss_stopping_restarts_the_smoothed_loss_on_a_new_run():
    """A new training run starts its moving average afresh.

    Carried over from run one's 1.0, the average would rise over run two's falling
    raw losses, and run two would return the weights of its worst epoch.
    """
    inference = _trainer_with_scripted_validation(
        [1.0, 1.0, 1.0, 10.0, 9.0, 8.0], method=FMPE
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inference.train(max_num_epochs=3, ema_loss_decay=0.5)
        inference.train(
            max_num_epochs=3,
            stop_after_epochs=50,
            ema_loss_decay=0.5,
            force_first_round_loss=True,
        )

    assert inference.summary["validation_loss"][-3:] == [10.0, 9.5, 8.75]
    assert inference.summary["best_validation_loss"][-1] == 8.75


# NPSE shares `_get_losses` with FMPE, so FMPE covers it.
@pytest.mark.parametrize("method", (FMPE, Simformer))
@pytest.mark.parametrize("validation_times", (3, torch.tensor([0.2, 0.5, 0.9])))
def test_vector_field_validation_loss_is_averaged_over_times(
    monkeypatch, method, validation_times
):
    """The validation loss is a mean over samples and validation times.

    With a per-sample loss equal to its time, the validation loss must be the mean
    of the validation times, not their sum: the training loss is a mean, too.
    """
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    theta = prior.sample((100,))
    if method is Simformer:
        inference = Simformer(posterior_latent_idx=[0], posterior_observed_idx=[1])
        inference.append_simulations(theta)
    else:
        inference = method(prior=prior, show_progress_bars=False)
        inference.append_simulations(theta, theta)

    def loss_equal_to_time(times=None, **kwargs):
        batch = kwargs.get("theta", kwargs.get("inputs"))
        # Zero-valued, but keeps the loss differentiable for the training step.
        zero = 0.0 * sum(p.sum() for p in inference._neural_net.parameters())
        return (torch.zeros(batch.shape[0]) if times is None else times) + zero

    monkeypatch.setattr(inference, "_loss", loss_equal_to_time)
    nugget = 0.1
    inference.train(
        max_num_epochs=1,
        validation_times=validation_times,
        validation_times_nugget=nugget,
    )

    if isinstance(validation_times, int):
        net = inference._neural_net
        validation_times = net.solve_schedule(
            validation_times, t_min=net.t_min + nugget, t_max=net.t_max - nugget
        )
    # The summary's first validation loss is not smoothed by the moving average.
    assert inference.summary["validation_loss"][0] == pytest.approx(
        validation_times.mean().item()
    )


@pytest.mark.parametrize(
    ("build", "replacement"),
    [
        (lambda prior: NPE(prior, summary_writer=object()), "tracker="),
        (lambda prior: MarginalTrainer(summary_writer=object()), "tracker="),
        (lambda prior: FMPE(prior, density_estimator=object()), "vf_estimator"),
        (lambda prior: NPSE(prior, density_estimator=object()), "vf_estimator"),
        (lambda prior: NPSE(prior, score_estimator=object()), "vf_estimator"),
    ],
    ids=["summary_writer", "marginal_summary_writer", "fmpe", "npse", "npse_score"],
)
def test_removed_arguments_name_their_replacement(build, replacement):
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    with pytest.raises(TypeError, match=rf"removed.*v0\.28\.0.*{replacement}"):
        build(prior)


@pytest.mark.parametrize("posterior_cls", (MCMCPosterior, RejectionPosterior))
def test_log_prob_of_unnormalized_posteriors_warns_and_returns_the_potential(
    posterior_cls,
):
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    posterior = posterior_cls(lambda theta, x_o: prior.log_prob(theta), prior)
    posterior.set_default_x(torch.zeros(1, 2))
    theta = prior.sample((3,))

    with pytest.warns(FutureWarning, match=r"removed in sbi v0\.29\.0.*potential"):
        log_prob = posterior.log_prob(theta)

    assert torch.equal(log_prob, posterior.potential(theta))


def test_sbi_scores_an_ensemble_of_unnormalized_posteriors_without_warning():
    """Samplers and the density thresholder use the ensemble's potential."""
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    members = [
        MCMCPosterior(lambda theta, x_o: prior.log_prob(theta), prior) for _ in range(2)
    ]
    ensemble = EnsemblePosterior(members).set_default_x(torch.zeros(1, 2))
    theta = prior.sample((3,))

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        log_prob = log_prob_or_potential(ensemble, theta)

    assert torch.equal(log_prob, ensemble.potential(theta))


def test_logging_level_warns():
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    with pytest.warns(FutureWarning, match=r"`logging_level` has no effect"):
        NPE(prior, logging_level="INFO")


def test_lc2st_requires_a_null_trial():
    samples = torch.zeros(10, 2)
    with pytest.raises(ValueError, match="num_trials_null must be at least 1"):
        LC2ST(samples, samples, samples, num_trials_null=0)


class _EpochLossTestDouble:
    """Minimal object for testing epoch loss aggregation."""

    from sbi.inference.trainers.base import BaseNeuralInference

    _train_epoch = BaseNeuralInference._train_epoch
    _validate_epoch = BaseNeuralInference._validate_epoch

    def __init__(self, scalar_loss):
        self._neural_net = torch.nn.Linear(1, 1)
        self.optimizer = torch.optim.SGD(self._neural_net.parameters(), lr=0.0)
        self.scalar_loss = scalar_loss

    def _get_losses(self, batch, loss_args=None):
        predictions = self._neural_net(batch[0])
        losses = (predictions - batch[1]).square().squeeze(-1)
        return losses.mean() if self.scalar_loss else losses


@pytest.mark.parametrize("scalar_loss", [False, True], ids=["vector", "scalar"])
def test_train_epoch_averages_losses_over_samples(scalar_loss):
    """Training loss must be averaged over samples, including a partial batch."""
    inference = _EpochLossTestDouble(scalar_loss)

    inputs = torch.arange(5, dtype=torch.float32).reshape(-1, 1)
    targets = torch.zeros_like(inputs)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(inputs, targets),
        batch_size=2,
        drop_last=False,
    )

    with torch.no_grad():
        predictions = inference._neural_net(inputs)
        expected = (predictions - targets).square().mean().item()

    actual = inference._train_epoch(loader, clip_max_norm=None, loss_args=None)

    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("scalar_loss", [False, True], ids=["vector", "scalar"])
def test_validate_epoch_averages_losses_over_samples(scalar_loss):
    """Validation loss must be averaged over samples, including a partial batch."""
    inference = _EpochLossTestDouble(scalar_loss)

    inputs = torch.arange(5, dtype=torch.float32).reshape(-1, 1)
    targets = torch.zeros_like(inputs)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(inputs, targets),
        batch_size=2,
        drop_last=False,
    )

    with torch.no_grad():
        predictions = inference._neural_net(inputs)
        expected = (predictions - targets).square().mean().item()

    actual = inference._validate_epoch(loader, loss_args=None)

    assert actual == pytest.approx(expected)
