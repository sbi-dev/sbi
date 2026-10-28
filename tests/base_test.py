# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import warnings

import pytest
import torch

import sbi.inference
from sbi import utils
from sbi.inference import FMPE, NPE, VectorFieldPosterior, infer
from sbi.inference.trainers import nle, npe, nre
from sbi.neural_nets import FlowMatchingConfig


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


# The aliases warn by design; this test is about cross-path agreement, which
# `test_deprecated_aliases_warn` does not cover.
@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize(
    "legacy_name",
    (
        "SNPE_A",
        "SNPE_B",
        "SNPE_C",
        "SNPE",
        "NPE",
        "SNLE_A",
        "SNLE",
        "NLE",
        "SNRE_A",
        "SNRE_B",
        "SNRE_C",
        "SRE",
        "AALR",
        "CNRE",
        "NRE",
    ),
)
def test_legacy_aliases_agree_across_import_paths(legacy_name):
    """Deprecated aliases must resolve to the same class from either import path.

    Only aliases that a trainer sub-package also defines are parametrized here.
    `ABC`, `APT`, `SMC`, `SNL` and `SNRE` exist on `sbi.inference` alone, so there is
    nothing to cross-check for them.
    """
    expected = getattr(sbi.inference, legacy_name)
    defining_modules = [m for m in (npe, nle, nre) if hasattr(m, legacy_name)]

    assert defining_modules, (
        f"No trainer sub-package defines {legacy_name}. Either the alias moved or it "
        f"should not be parametrized here, which would make this test vacuous."
    )

    for module in defining_modules:
        assert getattr(module, legacy_name) is expected, (
            f"{module.__name__}.{legacy_name} disagrees with "
            f"sbi.inference.{legacy_name}"
        )


def test_infer_warns_on_legacy_method_string():
    """The legacy method strings warn once, attributed to the caller."""
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))

    def simulator(theta):
        return theta + 0.1 * torch.randn_like(theta)

    with pytest.warns(FutureWarning, match="npe_c") as record:
        infer(
            simulator,
            prior,
            method="snpe",
            num_simulations=10,
            train_kwargs={"max_num_epochs": 1},
        )

    future_warnings = [w for w in record if w.category is FutureWarning]
    assert len(future_warnings) == 1
    assert __file__ == future_warnings[0].filename


def test_deprecated_alias_set_is_complete():
    """Pin the alias set literally.

    The tests below parametrize over `_DEPRECATED_ALIASES`, so dropping an entry
    would shrink their collection rather than fail them, and the alias would stop
    resolving for users with a green suite. This is the only test that would notice.
    """
    assert set(sbi.inference._DEPRECATED_ALIASES) == {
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


@pytest.mark.parametrize(
    ("alias", "canonical"), sbi.inference._DEPRECATED_ALIASES.items()
)
def test_deprecated_aliases_warn(alias, canonical):
    """Every legacy alias must emit a FutureWarning that names its replacement.

    Matches the replacement clause, not the bare name: many aliases contain their
    canonical name as a substring (`"NPE_A"` in `"SNPE_A"`).
    """
    with pytest.warns(
        FutureWarning, match=rf"Use `sbi\.inference\.{canonical}` instead"
    ):
        resolved = getattr(sbi.inference, alias)

    assert resolved is getattr(sbi.inference, canonical), (
        f"sbi.inference.{alias} does not resolve to {canonical}"
    )


@pytest.mark.parametrize("module", (npe, nle, nre))
def test_submodule_aliases_warn_and_agree(module):
    """The trainer sub-packages warn too, and resolve to the same classes."""
    for alias, canonical in module._DEPRECATED_ALIASES.items():
        expected = sbi.inference._DEPRECATED_ALIASES[alias]
        assert expected == canonical, (
            f"{module.__name__}.{alias} maps to {canonical}, expected {expected}"
        )
        with pytest.warns(FutureWarning, match=rf"\.{canonical}` instead"):
            resolved = getattr(module, alias)
        assert resolved is getattr(module, canonical)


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
    """`NPE`, `NLE` and `NRE` stay silent: their fate is a separate naming decision."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        assert sbi.inference.NPE is sbi.inference.NPE_C
        assert sbi.inference.NLE is sbi.inference.NLE_A
        assert sbi.inference.NRE is sbi.inference.NRE_B


def test_vector_field_posterior_sample_with_warns():
    """Passing `sample_with` to `sample()` warns; setting it at construction is the
    supported path and must stay silent."""
    theta, x = torch.randn(20, 2), torch.randn(20, 2)
    posterior = VectorFieldPosterior(
        vector_field_estimator=FlowMatchingConfig().build(theta, x),
        prior=utils.BoxUniform(-torch.ones(2), torch.ones(2)),
        sample_with="ode",
    )

    with pytest.warns(FutureWarning, match="sample_with"):
        posterior.sample(
            (1,),
            x=torch.zeros(1, 2),
            sample_with="ode",
            reject_outside_prior=False,
            show_progress_bars=False,
        )


def _trainer_with_scripted_validation(losses, cls=NPE):
    """A trainer whose validation losses follow `losses`, then repeat the last one."""
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    theta = prior.sample((200,))
    x = theta + 0.1 * torch.randn_like(theta)

    inference = cls(prior=prior, show_progress_bars=False)
    inference.append_simulations(theta, x)

    scripted = iter(losses)
    inference._validate_epoch = lambda *_a, **_kw: next(scripted, losses[-1])
    return inference


@pytest.mark.parametrize("trainer_cls", (NPE, FMPE))
@pytest.mark.parametrize("max_num_epochs", (1, 3))
def test_max_num_epochs_is_the_number_of_epochs_trained(trainer_cls, max_num_epochs):
    """`train(max_num_epochs=m)` trains exactly m epochs when it does not converge."""
    inference = _trainer_with_scripted_validation([10.0, 9.0, 8.0], cls=trainer_cls)

    with pytest.warns(UserWarning, match="max_num_epochs"):
        inference.train(max_num_epochs=max_num_epochs, training_batch_size=50)

    assert inference.summary["epochs_trained"] == [max_num_epochs]
    assert len(inference.summary["training_loss"]) == max_num_epochs


def test_resume_training_counts_max_num_epochs_from_the_first_call():
    """`max_num_epochs` caps the total, so resuming to 5 after 3 trains 2 more."""
    inference = _trainer_with_scripted_validation([10.0, 9.0, 8.0, 7.0, 6.0, 5.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inference.train(max_num_epochs=3, training_batch_size=50)
        inference.train(max_num_epochs=5, resume_training=True)

    assert inference.epoch == 5
    assert len(inference.summary["training_loss"]) == 5


def test_resume_training_keeps_the_patience_of_an_improving_last_epoch():
    """An improvement on the last epoch of a run resets the patience for its resume.

    Epoch 4 improves, so epochs 5, 6 and 7 are the three fruitless epochs that
    `stop_after_epochs=3` allows before stopping.
    """
    losses = [10.0, 9.0, 9.5, 8.0, 8.5]
    inference = _trainer_with_scripted_validation(losses)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inference.train(max_num_epochs=4, stop_after_epochs=3, training_batch_size=50)
        inference.train(max_num_epochs=20, stop_after_epochs=3, resume_training=True)

    assert inference.epoch == 7
    assert inference.summary["converged"] == [False, True]


@pytest.mark.parametrize(
    "max_num_epochs", (4, 10), ids=("no-budget-left", "budget-left")
)
def test_resume_training_after_convergence_stays_converged(max_num_epochs):
    """A resumed run whose patience is already used up trains no further epochs."""
    # Best at epoch 2, so patience 2 runs out on epoch 4.
    inference = _trainer_with_scripted_validation([10.0, 9.0, 9.5])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        inference.train(max_num_epochs=10, stop_after_epochs=2, training_batch_size=50)
        inference.train(
            max_num_epochs=max_num_epochs, stop_after_epochs=2, resume_training=True
        )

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


@pytest.mark.parametrize("trainer_cls", (NPE, FMPE))
def test_best_val_loss_resets_between_runs(trainer_cls):
    """A stale best-val-loss from run one must not leak into run two.

    Otherwise run two can converge immediately and restore run one's weights.
    """
    prior = utils.BoxUniform(-torch.ones(2), torch.ones(2))
    theta = prior.sample((100,))
    x = theta + 0.1 * torch.randn_like(theta)

    inference = trainer_cls(prior=prior, show_progress_bars=False)
    inference.append_simulations(theta, x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inference.train(max_num_epochs=1)
        # A best that no later epoch can beat.
        inference._best_val_loss = float("-inf")
        inference.train(max_num_epochs=1, force_first_round_loss=True)

    assert inference._best_val_loss > float("-inf")
