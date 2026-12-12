# EP-02: A standalone training loop

Status: Draft
Authors: @janfb
Implementation: sbi maintainers
Feedback: [EP-01 Discussion](https://github.com/sbi-dev/sbi/discussions/1673)

## Summary

This proposal moves the training loop out of the `BaseNeuralInference` class into a
standalone function, `run_training`. Each inference method keeps only what is specific
to it: the loss of a batch. The loop owns everything else: optimization, validation,
stopping, best weights and the training history, held in one explicit state object.
Users get a few typed extension points (optimizer, learning-rate scheduler, stopping
rule) on `.train()`, and power users can call `run_training` directly. It is the "next
step" that [EP-01](ep-01-pluggable-training.md) describes.

This EP sets the direction and the plan. Details such as the exact resume rules are
decided while implementing and testing each step.

## Motivation

EP-01 gave the NPE, NLE, NRE and vector field trainers one shared training loop and
made logging pluggable through the `Tracker` protocol. Three problems remain.

1. **Extension works only by overriding private methods.** Each trainer family
   implements `_get_losses`. The vector field trainers (NPSE, FMPE, Simformer) also
   override `_train_epoch`, `_summarize_epoch` and `_converged`, and `MarginalTrainer`,
   `ActiveSubspace` and `RestrictionEstimator` keep loops of their own. A user cannot
   change any of this without subclassing private API.
2. **The loop state is spread over the trainer.** The optimizer, the epoch, the last
   and best validation loss, the best weights, the patience counter and the summary all
   live as separate attributes. Resuming and multi-round training rely on them
   implicitly, and several past bugs came from one of them going stale between calls.
3. **There is nothing between `.train()` and a hand-written loop.** A user who only
   wants a learning-rate scheduler has to copy the loop from the
   [training interface tutorial](../advanced_tutorials/18_training_interface.ipynb).
   That loop covers the single-round loss and patience-based stopping, but not the
   noise-aware stopping of the vector field trainers, the multi-round losses,
   resuming, the summary or the tracker.

## Goals

- One loop for all trainers, with one explicit state object.
- A clear contract between a method and the loop: the method supplies a loss function.
- Typed extension points for the few things that change how the loop runs.
- Unchanged results for every existing trainer, verified exactly.

## Non-Goals

- **No callback list.** Stopping, best-weight restore and learning-rate schedules
  change the control flow. As callbacks, their order and interaction become hidden
  rules. We use typed arguments for these and at most one read-only hook.
- **No new stopping strategies.** We ship the two rules sbi uses today: patience, and
  the noise-aware rule of the vector field trainers. Other rules are a small user
  object.
- **No sbi wrappers for torch objects.** Optimizers and schedulers are torch's own.
- **No public `TrainConfig` or `LossArgs` classes.** They duplicate the keyword
  arguments of `.train()`; this proposal removes them.
- **No gradient accumulation or distributed training.** NRE and the atomic loss of
  NPE-C draw their contrasting parameters from the batch itself, so splitting a batch
  changes the estimator, not only the speed.
- **No mixed precision.** It is independent of where the loop lives and needs its own
  numerical checks per estimator.

## Design

### The loss contract

A method builds a loss function after it has built its network:

```python
loss_fn(net, batch) -> Tensor  # a scalar or one loss per sample
```

The network is an argument, not something the function captures, so a loss can never
train a different network than the one the loop updates. Method state (round,
proposal, number of atoms) is captured when the function is built. Vector field
trainers pass a second function for validation, which evaluates the loss at a fixed
set of times.

### The loop

```python
net, state = run_training(
    net,
    loss_fn,
    train_loader,
    val_loader,
    val_loss_fn=None,
    max_num_epochs=2**31 - 1,
    learning_rate=5e-4,
    clip_max_norm=5.0,
    optimizer=None,       # params -> torch.optim.Optimizer, default Adam
    scheduler=None,       # optimizer -> torch LR scheduler
    stopping=None,        # default Patience(20)
    tracker=None,
    on_epoch_end=None,    # read-only: metrics -> None
    state=None,           # a previous TrainingState to resume from
    device="cpu",
    show_progress=True,
)
```

- **Factories, not instances.** The network is built on the first `.train()` call and
  rebuilt for `retrain_from_scratch`, so `optimizer` and `scheduler` are functions that
  build the object.
- **Scheduler.** It steps once per epoch, after validation; `ReduceLROnPlateau`
  receives the validation loss.
- **Stopping.** A small protocol that sees the validation history and decides whether
  to stop. `Patience` is today's default; `NoisyPatience` is the rule of the vector
  field trainers.
- **Best weights.** The loop keeps the weights of the best validation loss and
  restores them at the end, for every stopping rule.
- **Tracker.** The loop logs to the tracker after every epoch, so curves show live.
- **Hook.** `on_epoch_end` sees the epoch's metrics and cannot change the run.

### The state

`TrainingState` holds what the loop needs to continue: the epoch, the optimizer and
scheduler state, the best weights and loss, the stopping rule's state and the
history. The loop updates it every epoch and the trainer stores it as one attribute,
so `save()` keeps it and an interrupted run can be resumed. Resuming a run that
already converged trains on until the stopping rule fires again; today such a call
returns at once.

### The user API

`.train()` keeps its arguments and gains `optimizer`, `scheduler` and `stopping`. It
raises an error when `learning_rate` and `optimizer`, or `stop_after_epochs` and
`stopping`, are both set. `run_training` is public but provisional until the loss
functions of the methods are public too; until then it serves a user's own network
with its own loss.

```python
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

inference = NPE(prior)
inference.append_simulations(theta, x)
estimator = inference.train(
    optimizer=lambda params: AdamW(params, lr=1e-3),
    scheduler=lambda opt: ReduceLROnPlateau(opt, patience=5),
)
```

## Alternatives considered

- **A callback list with hook points**, as in Lightning, Keras or skorch (suggested in
  the EP-01 discussion). Flexible, but those libraries need ordering rules for
  callbacks that change the run (checkpointing last, restore inside early stopping).
  For sbi's scale, typed arguments are easier to document and test.
- **Keep the loop as a method** and document the private overrides. Cheaper, but the
  state stays spread over the trainer and users still need private API.
- **Point users to the hand-written loop** (the status quo for advanced use). It works,
  but it drops several features that are easy to get wrong.

## Backward compatibility

- `.train()` keeps all its arguments and effective defaults.
- `inference.epoch` and `inference.optimizer` stay readable.
- Old pickled trainers load and resume.
- A few known quirks of today's loop are fixed in separate, documented commits: the
  logged losses of NRE and the vector field trainers are mis-scaled, and a run with
  `max_num_epochs=n` trains `n + 1` epochs.

## Implementation plan

The sbi maintainers implement this series, because the steps touch every trainer and
involve many coupled design decisions. Input on the design itself is very welcome; see
[Feedback wanted](#ep-02-feedback-wanted).

1. Port the tests that patch private loop methods to public behaviour.
2. Introduce `TrainingState`, stopping rules and loop-owned best weights while the
   loop is still a method.
3. Extract `run_training` with the loss contract; remove `TrainConfig` and `LossArgs`.
4. Move the loops of `MarginalTrainer`, `ActiveSubspace` and `RestrictionEstimator`
   onto `run_training`, listing any value changes.
5. Add the public arguments to `.train()`, then expose `run_training` and rewrite the
   training interface tutorial.

(ep-02-feedback-wanted)=
## Feedback wanted

We would like to hear from users and contributors in the
[discussion](https://github.com/sbi-dev/sbi/discussions/1673), in particular:

1. Which change to training do you need that the optimizer, scheduler and stopping
   arguments do not cover?
2. Do you resume training, and in which situation: after the epoch budget, after
   convergence, or from a saved trainer?
3. Would you call `run_training` directly, with your own network and loss?
4. Is anything in the design hard to understand or to use?

## Testing and validation

- Steps 2 and 3 keep results identical: a seeded check over every trainer, including
  multi-round NPE, compares weights, epochs and loss histories before and after.
- Each intended behaviour change gets its own test.
- Resume tests cover the epoch budget, convergence, save and load, and old pickles.
- mini-sbibm serves as a smoke test, not as the parity check.

## References

- [EP-00: Enhancement Proposal Process](ep-00-process.md) and
  [EP-01: Pluggable Training Infrastructure](ep-01-pluggable-training.md), both added
  in [PR #1674](https://github.com/sbi-dev/sbi/pull/1674), which also holds the review
  of EP-01; the [discussion](https://github.com/sbi-dev/sbi/discussions/1673)
- [PR #1741](https://github.com/sbi-dev/sbi/pull/1741): the `Tracker` protocol
- [Issue #1241](https://github.com/sbi-dev/sbi/issues/1241): composable NPE losses
- [Issue #1445](https://github.com/sbi-dev/sbi/issues/1445): training of diffusion and
  flow matching models
