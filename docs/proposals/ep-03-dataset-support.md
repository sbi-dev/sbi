# EP-03: Training on datasets larger than memory

Status: Draft
Authors: @janfb
Implementation: sbi maintainers
Feedback: [Discussion #2220](https://github.com/sbi-dev/sbi/discussions/2220)

## Summary

This proposal lets sbi trainers train on a PyTorch `Dataset`, for example simulations
stored in an HDF5 or zarr file on disk. sbi computes the z-score statistics in a
streaming pass, so users configure nothing new. Advanced users get public building
blocks to combine sbi's networks with their own data loading. The tensor path stays as
it is. The design builds on the standalone training loop of
[EP-02](ep-02-training-loop.md).

This EP sets the direction and the plan. Details are decided while implementing and
testing each step.

## Motivation

`append_simulations(theta, x)` stores all simulations as tensors, and `train()` joins
the selected rounds into one in-memory dataset; NPE loads them once more to build the
network. This fails when the simulations exceed RAM, and it copies the data several
times on the way
([issue #1386](https://github.com/sbi-dev/sbi/issues/1386),
[discussion #2220](https://github.com/sbi-dev/sbi/discussions/2220)).

The hard constraint is z-scoring. Depending on the configured mode, sbi builds a
network with standardization statistics built in, computed from the full training split
in memory. A design for data
on disk must compute these statistics without loading the data.

## Goals

- Train on any map-style `Dataset` that yields `(theta, x)` pairs, read lazily.
- Compute the z-score statistics in a streaming pass over the training split only.
- Keep results identical for tensor data; for a dataset, match them within
  floating-point tolerance.
- Let advanced users bring their own data loading, without sbi supporting each setup.

## Non-Goals

- **No `IterableDataset`.** sbi's train/validation split, and its reuse when training
  resumes, rely on row indices.
- **No first-class distributed training.** The building blocks below make it possible;
  sbi does not own it.
- **No file-format classes.** A dataset for HDF5 or zarr takes a few lines; the
  documentation shows how.
- **No sequential inference at first.** The dataset path starts with single-round
  training; combining a dataset with later rounds of tensors can follow.
- **Not all trainers.** NPE-PFN and the masked trainers (Simformer) do not train on
  `(theta, x)` pairs in the same way and stay out. Mixed discrete-continuous estimators
  (MNPE, MNLE) read their category values from the data when the network is built;
  they follow once these values can be passed explicitly.

## Design

### The user API

A new method next to `append_simulations`:

```python
from sbi.inference import NPE

trainer = NPE(prior)
trainer.append_dataset(dataset)  # any map-style Dataset of (theta, x) pairs
trainer.train(dataloader_kwargs={"num_workers": 4})
posterior = trainer.build_posterior()
```

`append_dataset` takes no z-score arguments: the z-score mode stays on the network
config, where it is today. The dataset path needs an explicit prior: it leaves out the
tensor path's fallback to an empirical prior built from the stored parameters. It also
needs a network config: a custom build function receives all training rows at once,
which a stream cannot provide, so sbi raises a clear error for it.

### Z-scoring

At the first `train()`, sbi finds invalid rows and handles them as each method does
today: NPE drops them by default, NLE and NRE raise unless told to drop them. sbi then
splits the remaining rows into training and validation rows and computes the statistics
in a streaming pass over the training rows. The network is built with these
statistics.

### Storage

Internally, every round becomes a dataset; `append_simulations` wraps its tensors. The
trainers then handle data in one way, whatever its source.

### Building blocks for advanced users

On top of EP-02's `run_training`, two pieces become public: a function that computes
the z-score statistics from a dataset, and a way to build a network from its config
with given statistics. Together with a loss for the method (the documentation gives
one per method), they let users train with their own loaders, samplers or multi-GPU
setup. Losses that contrast the examples within a batch, as in NRE, need care when a
batch is split across devices.

```python
stats = compute_z_score_stats(train_dataset, config)  # names are provisional
net = config.build(batch_input, batch_condition, z_score_stats=stats)
net, state = run_training(net, loss_fn, my_train_loader, my_val_loader)
```

## Alternatives considered

- **Accept a dataset in `append_simulations`.** One method for one intent, but most of
  its arguments would change meaning or become invalid for a dataset, and a missing
  `x` would only fail at runtime. A separate method shows the different behaviour in
  its signature.
- **Users pass z-score statistics or settings with the data.** This adds a second
  place to configure z-scoring next to the network config, and stale statistics would
  silently mis-scale the network.
- **An HDF5 dataset class and a chunk-aware sampler in sbi.** Useful for one format,
  but an extra dependency to maintain. A documented recipe covers it.

## Backward compatibility

Existing code keeps working: `append_simulations` and `train()` keep their arguments and
results, and saved trainers keep loading.

## Implementation plan

The sbi maintainers implement this series, because it touches the storage, the network
builders and the training loop of every trainer. Input on the design is very welcome;
see [Feedback wanted](#ep-03-feedback-wanted). The steps are coordinated with EP-02,
which changes the same parts of the trainers.

1. One storage form for all rounds, without changing results.
2. Build networks from given z-score statistics.
3. Streaming statistics and `append_dataset` for NPE, then NLE.
4. NRE and the vector field methods.
5. After EP-02's public step: the building blocks for advanced users, a loss recipe
   per method, and the documentation, including a recipe for HDF5 files.

(ep-03-feedback-wanted)=
## Feedback wanted

We would like to hear from users in the
[discussion](https://github.com/sbi-dev/sbi/discussions/2220), in particular:

1. Which file formats and data sizes do you train on?
2. Which of the building blocks would you use: your own loaders, multi-GPU training,
   or your own z-score statistics?
3. Is anything in the design hard to understand or to use?

## Testing and validation

- Tensor data gives identical results before and after each step.
- The same data as tensors and as a dataset gives the same split and network, and
  posteriors within tolerance.
- Rows that are only in the validation set do not change the statistics.
- Training on a dataset never loads it into memory as a whole.

## References

- [EP-02: A standalone training loop](ep-02-training-loop.md)
- [Issue #1386](https://github.com/sbi-dev/sbi/issues/1386): out of GPU memory while
  training on a large dataset
- [Discussion #2220](https://github.com/sbi-dev/sbi/discussions/2220): proposal for an
  incremental `append_dataset`
