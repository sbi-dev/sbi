# Changelog

## Unreleased

### ⚠️ Breaking Changes

* **sbi requires torch 2.5 or newer** ([#2245](https://github.com/sbi-dev/sbi/pull/2245)): sbi declared `torch>=1.13.0`, but did not work with any torch before 2.5 (released October 2024). Below 2.4, `sbi.neural_nets.embedding_nets` does not import; below 2.3, torch cannot exchange arrays with numpy 2, which a fresh install of sbi pulls in. Installing or upgrading sbi now upgrades an older torch, or fails if your environment pins torch below 2.5. Intel Macs have no torch 2.5, so pip installs an older sbi there.
  * `LRUEmbedding(mode="scan")` now raises on torch below 2.8. Older torch runs the scan through `torch.compile`, which turns off argument validation for all `torch.distributions` in the process. Use `mode="loop"`, which computes the same result.
* **sbi requires zuko 1.3 or newer** ([#2289](https://github.com/sbi-dev/sbi/pull/2289)): sbi declared `zuko>=1.2.0` but imports `zuko.lazy`, which zuko 1.2 lacks, so `sbi.inference` failed to import there.
* **`PermutationInvariantEmbedding` passes log(1 + N) instead of the trial count N** ([#2113](https://github.com/sbi-dev/sbi/pull/2113)): the embedding appended the raw number of real trials N to the aggregated trial embedding before its fully connected net. With 100 trials, that input was about 100 next to inputs of order 1, which scales badly when the number of trials varies. It now appends log(1 + N), which is 0 for an observation without real trials.
  * A network trained before this change gives different outputs after it, also when it was saved with `save()` or pickled whole, because the forward pass changed. Retrain it.
* **Zuko flows get two hidden layers for an int `hidden_features`** ([#2115](https://github.com/sbi-dev/sbi/pull/2115)): sbi passed an int width to zuko as one hidden layer per transform, so at the defaults each transform's network had five hidden layers instead of two. An int now gives two hidden layers of that width, zuko's own default; a list still sets the hidden-layer widths directly. The default networks of the `zuko_*` density estimators, the zuko marginal flows and the VI flows are smaller as a result. sbi's own `maf` and `nsf` do not change.
  * A state dict saved from such a zuko flow before this change does not load into a flow built after it. To rebuild the old network, pass `hidden_features=[w] * num_transforms`, for example `[50] * 5` at the defaults. Posteriors and inference objects saved with `save()` or pickled whole keep loading, because they store the network itself.
* **`mixed_likelihood_estimator_based_potential` and `MixedLikelihoodBasedPotential` are removed** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): both were deprecated in v0.23.3 ([#1331](https://github.com/sbi-dev/sbi/pull/1331)). Use `likelihood_estimator_based_potential`, which gives the same potential for an `MNLE` estimator. Importing the removed function raises an `ImportError` that names it.
  * A posterior saved with the removed potential, e.g. with `save()` or pickled whole, does not load in v0.28.0. Rebuild it with `likelihood_estimator_based_potential`.
* **Trainers no longer take `summary_writer`** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): it was deprecated in v0.26.0 ([#1741](https://github.com/sbi-dev/sbi/pull/1741)). Pass `tracker=TensorBoardTracker(summary_writer)` instead, with `from sbi.utils.tracking import TensorBoardTracker`. Passing `summary_writer` raises a `TypeError` that says so.
  * `tracker` and `show_progress_bars` can only be passed by keyword now, so a call that passed them by position fails instead of filling the wrong argument.
* **`FMPE` and `NPSE` no longer take `density_estimator`, and `NPSE` no longer takes `score_estimator`** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): they were deprecated in v0.25.0 ([#1544](https://github.com/sbi-dev/sbi/pull/1544)) and, for `NPSE(density_estimator=...)`, v0.26.0 ([#1777](https://github.com/sbi-dev/sbi/pull/1777)). Pass the estimator as `vf_estimator`. Passing the old names raises a `TypeError` that says so.
  * All arguments after `vf_estimator`, including `device` and `NPSE`'s `sde_type`, can only be passed by keyword now.
* **`FlowMatchingEstimator` no longer takes `num_freqs` or other unknown keyword arguments** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): `num_freqs` was deprecated in v0.25.0 ([#1544](https://github.com/sbi-dev/sbi/pull/1544)) and had no effect. An unknown keyword argument, including an `extra_kwargs` entry of `FlowMatchingConfig` that the estimator does not take, now raises a `TypeError` instead of being dropped silently.
* **`plot_summary` no longer takes `inference` or `disable_tensorboard_prompt`** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): both were deprecated in v0.27.0 ([#1861](https://github.com/sbi-dev/sbi/pull/1861)). Use `trainer`, and `verbose=False` in place of `disable_tensorboard_prompt=True`. `trainer` is now a required argument.
* **`LC2ST` and `LC2ST_NF` no longer take `thetas`, and their `get_scores()` and `get_statistics_under_null_hypothesis()` no longer take `return_probs`** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): both were deprecated in v0.27.0 ([#1727](https://github.com/sbi-dev/sbi/pull/1727)). Use `prior_samples`, and the `scores` and `probabilities` of the returned `LC2STScores`.
  * `verbosity` of `get_statistics_under_null_hypothesis()` can only be passed by keyword now.
  * The `LC2ST_NF` methods no longer take arbitrary keyword arguments. They take `theta_o` for compatibility with `LC2ST` and ignore it, as before.
  * `num_trials_null` below 1 raises a `ValueError`. Before, it reported a p-value of 1.
* **Posteriors no longer take `x_shape`** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): it had no effect and warned since v0.23.0. Remove it from the call.
  * In `DirectPosterior`, `FilteredDirectPosterior`, `MCMCPosterior` and `VIPosterior`, the arguments that followed it (`enable_transform`, `filter_type`, `filter_size`, `target_accept`, `parameters` and the later `VIPosterior` arguments) can only be passed by keyword now.
* **`NPE_PFN.build_posterior` picks the posterior from a typed `posterior_parameters`** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): like the other trainers, `DirectPosteriorParameters()` now builds a `DirectPosterior`, and `RejectionPosteriorParameters()` or `ImportanceSamplingPosteriorParameters()` build those posteriors. Before, `sample_with` decided, so with its default `"filtered_direct"` these parameters gave a `FilteredDirectPosterior`. A type that `NPE_PFN` does not support, e.g. `MCMCPosteriorParameters`, raises a `TypeError` that lists the supported ones.
* **`ConditionalFlowConfig`, `ClassifierConfig` and the `model_builders` dictionaries are removed** ([#1997](https://github.com/sbi-dev/sbi/pull/1997)): in v0.27.0 they could be imported from `sbi.neural_nets.net_builders.estimator_configs`, `sbi.neural_nets.factory` and `sbi.neural_nets.net_builders.mixed_nets`, but no package exported them. Use the per-model configs from `sbi.neural_nets`, e.g. `NSFConfig` or `ResNetClassifierConfig`.
* **The `log_prob()` normalizer of NPE, FMPE and NPSE always stops, and no longer divides by zero**: `leakage_correction()` of `DirectPosterior` and `VectorFieldPosterior` share one estimator. For each observation it draws until `num_rejection_samples` draws lie inside the prior support or `max_num_draws` draws are made (new; by default the larger of `num_rejection_samples` and 1_000_000 for NPE, or 10_000 for FMPE and NPSE). Before, NPE could draw forever, and `num_rejection_samples` counted all draws for FMPE and NPSE, so a value below the default now costs about 20% more ODE samples, and with strong leakage another ODE solve. The batched NPE normalizer now draws at most `rejection_sampling_batch_size` samples at once over all observations, instead of per observation, so many observations no longer run out of memory.
  * Without any draw inside the prior support, `leakage_correction()` returns 0 with a warning, and `log_prob()` returns NaN for theta inside the prior support, per observation. Before, FMPE and NPSE raised a RuntimeError.
  * `RestrictedPrior.log_prob()` stops the same way: `prior_acceptance()` takes `max_num_draws`, by default the larger of `num_rejection_samples` and 1_000_000. Without any accepted draw, `log_prob()` is NaN inside the restriction, with a warning. Before, it could draw forever.
  * `accept_reject_sample()` no longer takes `sample_for_correction_factor`.
* **Guided and iid sampling of vector field posteriors gives different samples** ([#2111](https://github.com/sbi-dev/sbi/pull/2111)): guidance now uses the score instead of the velocity of FMPE, and iid methods combine the observations before guidance applies. FMPE and Simformer flow matching use the corrected score and diffusion (a factor 1 + `noise_scale`), and all their SDE functions clamp time at `effective_t_max` (0.99), also `score` and `std_fn`. The `gauss` iid method now keeps its combined precision positive definite by default, as `auto_gauss` and `jac_gauss` do. `prior_guide` takes one backward pass per parameter dimension and sampling step, for the Jacobian of the score.
* **`sample()` raises for ODE sampling with iid data or guidance** ([#2111](https://github.com/sbi-dev/sbi/pull/2111)): the ODE sampler cannot use them and ignored them before. Build the posterior with `sample_with="sde"`.
* **`RestrictedPrior` uses the device of its prior, and its `device` argument is deprecated** ([#2234](https://github.com/sbi-dev/sbi/pull/2234)): `RestrictedPrior.to()` now also moves a restricted prior built on `get_density_thresholder(posterior)`, the truncated-proposal (TSNPE) recipe; before, sampling after the move failed with a device mismatch. The restricted prior returns samples on its prior's device, and moves only with `.to(device)`. Passing `device=` warns with a FutureWarning and has no effect; it goes in v0.29.0.
  * `get_density_thresholder` returns a `DensityThresholder` instead of a function. It moves with `to()` and can be pickled.
  * `get_density_thresholder` now also accepts parameters whose log-prob equals the threshold (`>=`, was `>`), so a flat density such as `BoxUniform` keeps its samples, and it never accepts a zero density. For a 1D distribution whose `log_prob` returns shape `(N, 1)`, it now thresholds at the requested quantile; before, it accepted between 27% and 76% at `quantile=0.1`. It raises for a `quantile` outside [0, 1), for a batched distribution and for a distribution that gives none of its own samples a positive density.
* **Potentials follow the caller's grad mode** ([#2127](https://github.com/sbi-dev/sbi/pull/2127)): `track_gradients` of all potentials now defaults to `None`, which keeps the grad mode of the caller. Before, it defaulted to `True`, so a potential built an autograd graph also inside `torch.no_grad()`, and MCMC init, importance sampling, rejection sampling, the VI quality check and `map()` used far more memory than needed. Code that calls a potential inside `torch.no_grad()` and needs its gradient must now pass `track_gradients=True`.
  * A custom potential that computes its value with `torch.autograd.grad()` now raises in importance and rejection sampling. Wrap that derivative in `torch.enable_grad()`.
  * `map()` now also works inside `torch.no_grad()`, and for FMPE and NPSE posteriors built with `sample_with="mcmc"`, `"importance"` or `"rejection"`, which raised before.
* **Structured z-scoring uses the std over all values** ([#2240](https://github.com/sbi-dev/sbi/pull/2240)) instead of the mean of per-simulation stds, so z-scored inputs have variance one. Only newly built networks change.
* **z-scoring leaves constant features unscaled** ([#2240](https://github.com/sbi-dev/sbi/pull/2240)): features that are constant, also up to rounding, get std one instead of `min_std`, which gave inputs up to 1e11. FMPE and NPSE keep the near-zero spread of a constant parameter, since their Gaussian baseline uses it. The `min_std` of `standardizing_net` drops from 1e-7 to 1e-14, as in the other z-scoring paths. Only newly built networks change.
* **z-scoring keeps float32 precision for data with a large mean and a small spread** ([#2246](https://github.com/sbi-dev/sbi/pull/2246)): flows z-score as `(x - mean) / std`, and the std is computed from centred values. sbi warns when the std is below about 1e-5 of the mean.
  * Flows saved with this version do not load into older sbi. Flows saved with older sbi still load; their outputs change only for data that trigger the warning.
* **A prior that returns numpy arrays passes numpy arrays to the simulator** ([#2224](https://github.com/sbi-dev/sbi/pull/2224)): since sbi 0.23, `process_simulator` and `infer` passed a torch tensor to the simulator also for such a prior, so a simulator that needs numpy arrays, for example one compiled with numba, failed. A simulator that uses torch operations on its input now fails with such a prior: convert the input with `torch.as_tensor(theta)` in the simulator, or let the prior return tensors.
* **`RestrictedPrior.log_prob()` follows the caller's grad mode** ([#2298](https://github.com/sbi-dev/sbi/pull/2298)): it turned gradients off by default. With a `RestrictedPrior` as the prior, VI (also its warm-up, which moved q far from the prior), the FNPE iid score and sensitivity analysis therefore did not get the prior's gradient inside the restriction. `track_gradients` now defaults to the caller's grad mode, as for a torch distribution, so these results change. MAP changes most with few or user-given inits. The `accept_reject_fn` always runs without gradients, on `theta` of shape `(N, dim)`.
  * With grad mode on and a `theta` that requires a gradient, `log_prob()` returns a tensor with a graph. Pass `track_gradients=False` for the old behavior.

### ⚠️ Deprecations

* **The old `build_posterior` arguments warn whenever they are passed, and go in v0.29.0** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): `mcmc_method` and `vi_method` warned only when they differed from their defaults, so code that passed the default explicitly never saw a warning. They now default to `None` and warn whenever they are set, like `mcmc_parameters`, `vi_parameters` and the other `*_parameters` arguments, which are deprecated since v0.25.0 ([#1627](https://github.com/sbi-dev/sbi/pull/1627)). Pass `posterior_parameters`, e.g. `MCMCPosteriorParameters(method="nuts_pyro")`, instead. A call without these arguments builds the same posterior as before and does not warn.
* **`MCMCPosterior.log_prob()` and `RejectionPosterior.log_prob()` warn with a `FutureWarning` and go in v0.29.0** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): these posteriors can only evaluate the log-probability up to a normalizing constant, and `log_prob()` warned since v0.18.0, as a `UserWarning` without a removal version. Use `.potential(theta, x)`, which returns the same values.
* **The trainers' `logging_level` warns and goes in v0.29.0** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): it has had no effect since 2020. Set the level of sbi's loggers instead, e.g. `logging.getLogger("sbi").setLevel("INFO")`.
* **The `ConditionalEstimatorBuilder` alias and a `ZukoFlowType` as `density_estimator` of `MarginalTrainer` go in v0.29.0** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): both warn since v0.28.0, and the warnings now name the version. Use `ConditionalEstimatorBuildFn` and a marginal config, e.g. `MarginalNSFConfig`.
* **Passing a string as `density_estimator`, `classifier` or `vf_estimator` goes in v0.30.0** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): the trainers and `MarginalTrainer` warn since v0.28.0, and the warnings now name the version. Use a per-model config, e.g. `MAFConfig()`, `ResNetClassifierConfig()` or `FlowMatchingConfig()`.
* **The per-call `effective_t_max` argument of the flow matching SDE functions** ([#2111](https://github.com/sbi-dev/sbi/pull/2111)): `drift_fn`, `diffusion_fn` and `mean_t_fn` warn when it is passed, and it goes in v0.29.0. Set the attribute `effective_t_max` of the estimator instead, which all SDE functions use.

### 🐛 Bug Fixes

* **Posteriors of NPE, FMPE and NPSE trained without a prior** ([#2308](https://github.com/sbi-dev/sbi/pull/2308)): without a prior, these methods use an improper flat prior built from the simulated parameters. It now has one entry per parameter, also when loaded from a posterior saved with sbi 0.25 to 0.27, so the new check of the parameter shape ([#2194](https://github.com/sbi-dev/sbi/pull/2194)) accepts such posteriors. A parameter that is constant in all simulations no longer fails `build_posterior()`, and `NPE_PFN().build_posterior()` builds its default posterior without a prior.
  * `build_posterior()` warns when it falls back to the improper prior: its samples are not restricted to the bounds of the prior you simulated from, and its `log_prob()` is not corrected for leakage. Pass the prior at initialization or to `build_posterior(prior=prior)` to avoid both.
  * MCMC, VI, rejection and importance sampling raise at `build_posterior()` without a real prior, also when `posterior_parameters` selects them. Before, `posterior_parameters=MCMCPosteriorParameters()` got through and failed at `sample()`.
  * FMPE and NPSE raise for several iid observations and for classifier-free guidance without a real prior. Before, iid results could be wrong, and guidance failed at sampling with an unclear error.
* **Guided and iid sampling of vector field posteriors** ([#2111](https://github.com/sbi-dev/sbi/pull/2111)): iid data with guidance counted the guidance once per observation; `prior_guide` follows its paper for any SDE; interval guidance raises for invalid bounds; the positive definite guard of the iid methods no longer biases the score of well-posed problems, whatever the scale of the parameters; the denoising fallback for priors without a closed form works for priors of two or more dimensions.
* **Vector-field configs build with a BatchNorm embedding net** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): the shape probe ran the embedding net on one observation in training mode, so a BatchNorm layer failed or counted the probe in its running statistics. The probe now runs in eval mode.
* **Rejection sampling with a `DirectPosterior` or `VIPosterior` proposal finds the right envelope** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)): the search for the largest ratio of potential to proposal got no gradient from these proposals, so it ignored them, set the envelope too low and returned biased samples. With a proposal that is narrower than the posterior, rejection sampling can now fail or become very slow instead.
* **sbi's samplers and `get_density_thresholder()` use the potential of MCMC and rejection posteriors and of ensembles of them** ([#2249](https://github.com/sbi-dev/sbi/pull/2249)), so they no longer call the deprecated `log_prob()`.
* **Reversed numpy views in and out of simulators** ([#2224](https://github.com/sbi-dev/sbi/pull/2224)): a processed simulator that returned, for example, `x[..., ::-1]`, or a numpy simulator called with such a view, raised a ValueError, because torch cannot read negative strides. The wrapper now passes numpy input unchanged and copies numpy output.
* **Complex simulator outputs raise** ([#2224](https://github.com/sbi-dev/sbi/pull/2224)): a simulator processed by `process_simulator`, as `infer` does, silently dropped the imaginary part of a complex output, with only a torch warning. It now raises a TypeError.

## v0.27.0

### ✨ Highlights

#### 🚀 New Inference Methods & Features

* Add NPE-PFN by @jsvetter in https://github.com/sbi-dev/sbi/pull/1778
* feat(mdn): implement transform_to_unconstrained z-scoring for MDN by @BHARATH0153 in https://github.com/sbi-dev/sbi/pull/1888
* feat(vfpe): opt-in composed standardization for scale-equivariant FMPE/NPSE by @test1card in https://github.com/sbi-dev/sbi/pull/1884

#### 🔧 Code Quality & Refactoring

* LC2ST Module Refactoring by @janfb in https://github.com/sbi-dev/sbi/pull/1727

### ⚠️ Deprecations

* deprecation: warn on the legacy aliases, remove in 0.28 by @janfb in https://github.com/sbi-dev/sbi/pull/1962

### 🐛 Bug Fixes

* fix: raise on unsupported unconstrained space transform by @janfb in https://github.com/sbi-dev/sbi/pull/1886
* fix: transform_to_unconstrained device mdn device handling (#1893) by @BHARATH0153 in https://github.com/sbi-dev/sbi/pull/1896
* fix: extend batched simulator detection to fix #1878 by @PC-DOS in https://github.com/sbi-dev/sbi/pull/1879
* fix: guard recursive object traversal against cycles by @janfb in https://github.com/sbi-dev/sbi/pull/1938
* add parametrized sample_with coverage across all inference methods and remove redundant NPE rejection prior guard by @Dev-Sudarshan in https://github.com/sbi-dev/sbi/pull/1839
* fix: constrain pymc to avoid arviz-1.x import break, test CI on py3.13 by @janfb in https://github.com/sbi-dev/sbi/pull/1909
* fix: improve plot summary arguments by @janfb in https://github.com/sbi-dev/sbi/pull/1861
* fix: correct biased pymc HMC sampling (target_accept) by @janfb in https://github.com/sbi-dev/sbi/pull/1908
* fix: make unconstraining transforms module-owned by @janfb in https://github.com/sbi-dev/sbi/pull/1939
* fix: unify device handling and run the GPU test suite on MPS by @janfb in https://github.com/sbi-dev/sbi/pull/1958
* fix: make VIPosterior serialization state-based by @janfb in https://github.com/sbi-dev/sbi/pull/1953
* fix(npse): map z-scoring arguments to the intended variable by @test1card in https://github.com/sbi-dev/sbi/pull/1956
* fix: four latent NPE and NRE bugs, and remove long-stale deprecations by @janfb in https://github.com/sbi-dev/sbi/pull/1960
* fix: dead guards and broken messages found by the 0.27 audit sweep by @janfb in https://github.com/sbi-dev/sbi/pull/1963
* fix: pin validate_args=False on the vector-field internal distributions by @janfb in https://github.com/sbi-dev/sbi/pull/1971

### 🛠️ Maintenance & Improvements

#### 📖 Documentation & Website

* docs(tutorials): Add note on posterior modes in "Getting Started" by @nicholasjng in https://github.com/sbi-dev/sbi/pull/1847
* docs: add guidance for coding agents by @janfb in https://github.com/sbi-dev/sbi/pull/1868
* docs: add list of maintainers to docs by @dgedon in https://github.com/sbi-dev/sbi/pull/1934
* docs: better VI posterior and sampling methods how-to-guides by @janfb in https://github.com/sbi-dev/sbi/pull/1942
* docs: retire the legacy mkdocs site and point all links at readthedocs by @janfb in https://github.com/sbi-dev/sbi/pull/1961
* Point README documentation links at `/stable/` instead of `/latest/`, so they always match the installed release rather than the current `main` branch, by @janfb

#### 🧪 Testing & CI/CD

* fix: make VF tests deterministic and order-independent by @janfb in https://github.com/sbi-dev/sbi/pull/1913
* chore: refresh .test_durations by @github-actions in https://github.com/sbi-dev/sbi/pull/1967

#### 🏗️ Infrastructure & Dependencies

* fix: make CI reproducible via committed uv.lock and clarify pymc/pyro import errors by @janfb in https://github.com/sbi-dev/sbi/pull/1894
* build(deps): bump the github-actions group with 6 updates by @dependabot in https://github.com/sbi-dev/sbi/pull/1965
* chore: disallow pre-releases in the uv resolution, refresh the lock by @janfb in https://github.com/sbi-dev/sbi/pull/1969

### 🎉 New Contributors

* @nicholasjng made their first contribution in https://github.com/sbi-dev/sbi/pull/1847
* @PC-DOS made their first contribution in https://github.com/sbi-dev/sbi/pull/1879
* @BHARATH0153 made their first contribution in https://github.com/sbi-dev/sbi/pull/1888
* @test1card made their first contribution in https://github.com/sbi-dev/sbi/pull/1884

**Full Changelog**: https://github.com/sbi-dev/sbi/compare/v0.26.1...v0.27.0

## v0.26.1

### ⚠️ Breaking Changes

* **Make PyMC and Pyro optional dependencies** ([#1835](https://github.com/sbi-dev/sbi/issues/1835)): `pip install sbi` no longer installs `pymc` or `pyro-ppl`. Users who need Pyro or PyMC MCMC samplers should install extras:
  * `pip install "sbi[pyro]"` for Pyro samplers (`hmc_pyro`, `nuts_pyro`)
  * `pip install "sbi[pymc]"` for PyMC samplers (`slice_pymc`, `hmc_pymc`, `nuts_pymc`)
  * `pip install "sbi[all]"` for both
  * Using a Pyro/PyMC method without the dependency installed raises a clear `ImportError` with install instructions.

### 🐛 Bug Fixes

* **Improve PyMC HMC sampling** ([#1908](https://github.com/sbi-dev/sbi/pull/1908)): Use a target acceptance probability of `0.9` by default for `hmc_pymc`, avoiding poor finite-chain mixing observed with PyMC's `0.65` default. The value can be customized with `MCMCPosteriorParameters.target_accept` or `MCMCPosterior.sample(target_accept=...)`.
* **Fix TARP z-scoring bug** ([#1832](https://github.com/sbi-dev/sbi/issues/1832)): Reference points are now z-scored alongside `thetas` and `posterior_samples` when `z_score_theta=True`, fixing incorrect distance calculations that masked bias detection.
* **Fix broken `biased_toy_gaussian` test helper**: Rewrote to create actual location bias (posterior mean shifted from truth) instead of the previous NaN-producing formula.
* **Raise on unsupported `transform_to_unconstrained` z-scoring**: `z_score_x="transform_to_unconstrained"` was silently ignored by the nflows builders (`maf`, `nsf`, `maf_rqs`, `made`), the MDN builder, the unconditional Zuko builder, the ratio-based classifier builders (`linear`, `mlp`, `resnet`), and the vector field builders (FMPE / NPSE), producing a model with no reparametrization. These builders now raise a clear `ValueError`. The mixed builders (MNLE / MNPE) raise transitively when their continuous flow is a non-Zuko model. The option remains supported by the conditional `zuko_*` models.

### 📖 Documentation

* Streamlined README installation section, recommend `uv` as default.
* Added optional dependency install instructions to README, installation guide, and relevant tutorials.

### 🔧 Improvements

* **Change default `num_bins` in TARP**: `run_tarp` and `_run_tarp` now default to `num_bins=None` (auto-scales to `num_sims // 10`) instead of the hardcoded `30`, improving KS test power for larger sample sizes.

### 🔒 Security

* Added SLSA build provenance attestations to the release workflow.
* Added Dependabot for automated GitHub Actions version updates.
* Added `SECURITY.md` with vulnerability disclosure policy.
* Fixed release uploads with `--clobber` flag.

## v0.26.0

### ✨ Highlights

#### 🚀 New Inference Methods & Posteriors

* **Add AmortizedVIPosterior for amortized variational inference** by @janfb in https://github.com/sbi-dev/sbi/pull/1751
* **Diffusion model guidance including PriorGuide** by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1482
* **Add iid support for NPE via MCMC, VI, IS** by @satwiksps in https://github.com/sbi-dev/sbi/pull/1810

#### 🧠 Neural Network Architectures

* **Port MDN from pyknos, improve numerical stability** by @janfb in https://github.com/sbi-dev/sbi/pull/1724
* **Add EDM-style noise schedules for VEScoreEstimator** by @janfb in https://github.com/sbi-dev/sbi/pull/1754
* **Add 1D time-series support and automatic input projection to TransformerEmbedding** by @satwiksps in https://github.com/sbi-dev/sbi/pull/1703
* **Optional LayerNorm and GELU activation for FC embedding** by @renecotyfanboy in https://github.com/sbi-dev/sbi/pull/1809
* **Switch build_mlp_classifier to LayerNorm by default** by @rsvr76 in https://github.com/sbi-dev/sbi/pull/1806

#### 🔧 Code Quality & Refactoring

* **Config dataclasses for all net builders to fix kwargs chaining** by @janfb in https://github.com/sbi-dev/sbi/pull/1795
* **Config classes for vectorfield kwargs** by @janfb in https://github.com/sbi-dev/sbi/pull/1777
* **Refactor and modularize inference training method** by @abelaba in https://github.com/sbi-dev/sbi/pull/1651
* **Training dataclasses** by @abelaba in https://github.com/sbi-dev/sbi/pull/1668
* **Refactor Plotting functions** by @abelaba in https://github.com/sbi-dev/sbi/pull/1631

### ⭐ New Features

* Add max_sampling_time support to rejection samplers by @satwiksps in https://github.com/sbi-dev/sbi/pull/1705
* Add return_partial_on_timeout option to rejection samplers by @janfb in https://github.com/sbi-dev/sbi/pull/1720
* FMPE with higher-dim conditions by @gmoss13 in https://github.com/sbi-dev/sbi/pull/1704
* LC2ST MLP GPU support (closes #1160) by @Dev-Sudarshan in https://github.com/sbi-dev/sbi/pull/1715
* Pairplot support for mixed samples by @janfb in https://github.com/sbi-dev/sbi/pull/1808
* Add protocols for sample proposal and accept/reject by @janfb in https://github.com/sbi-dev/sbi/pull/1722
* Add Tracker protocol and training tracking guide by @janfb in https://github.com/sbi-dev/sbi/pull/1741
* Use Literal for strict typing of z-scoring options by @satwiksps in https://github.com/sbi-dev/sbi/pull/1744
* Support shape broadcasting and condition sample_dim in density estimators by @satwiksps in https://github.com/sbi-dev/sbi/pull/1791
* Decouple hidden features and layers for mixed type nets by @janfb in https://github.com/sbi-dev/sbi/pull/1798
* Refactoring noise_schedule and time schedule into base class by @janfb in https://github.com/sbi-dev/sbi/pull/1736

### 🐛 Bug Fixes

* fix: disable transform, add warning for empirical prior by @janfb in https://github.com/sbi-dev/sbi/pull/1669
* MNPE fix for categorical variables by @dgedon in https://github.com/sbi-dev/sbi/pull/1671
* Fix: Make NPSE picklable by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1679
* Fix for z-scoring in vectorfield nets by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1681
* fix: autoregressive sampling bug in categorical MADE by @janfb in https://github.com/sbi-dev/sbi/pull/1684
* Remove gate_activation to allow pickling by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1694
* assert finite x_o by @gmoss13 in https://github.com/sbi-dev/sbi/pull/1701
* fix: ImproperEmpirical is inefficient by @gmoss13 in https://github.com/sbi-dev/sbi/pull/1700
* Fix device mismatch in NPSE marginal mean/std computation by @satwiksps in https://github.com/sbi-dev/sbi/pull/1707
* Fix misleading assertion message in NPE train by @satwiksps in https://github.com/sbi-dev/sbi/pull/1706
* fix: pin PyMC version below 5.20.1 to avoid TypeError (closes #1397) by @Dev-Sudarshan in https://github.com/sbi-dev/sbi/pull/1697
* Fix memory bloat in multi-round inference by @satwiksps in https://github.com/sbi-dev/sbi/pull/1749
* Raise informative RuntimeError when training with empty simulations by @satwiksps in https://github.com/sbi-dev/sbi/pull/1750
* Re-enable time-dependent z-scoring for Flow Matching by @satwiksps in https://github.com/sbi-dev/sbi/pull/1752
* Fix: Improve error message for x_o shape mismatch by @XBastille in https://github.com/sbi-dev/sbi/pull/1759
* Fix: forward dropout_probability to CategoricalMADE in mixed density estimator by @coschroeder in https://github.com/sbi-dev/sbi/pull/1789
* Fix Gaussian Linear task in mini SBI-BM by @jsvetter in https://github.com/sbi-dev/sbi/pull/1782
* Fix: Add fallback to move_distribution_to_device for complex distributions by @XBastille in https://github.com/sbi-dev/sbi/pull/1785
* fix: adjust leading dimension handling in log prob batched by @janfb in https://github.com/sbi-dev/sbi/pull/1799
* fix: Check instance of prior so ValueError is raised after .append_simulations was executed (#1793) by @Jocho-Smith in https://github.com/sbi-dev/sbi/pull/1803
* fix_mcmc_iid_for_npe by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1813
* fix: quick error fix for broadcasting refactor by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1824
* fix: rejection posterior should use theta_transform by @janfb in https://github.com/sbi-dev/sbi/pull/1827
* Fix ImproperEmpirical: remove Empirical inheritance, constant log_prob, fix to() by @patelshivani2283-lab in <https://github.com/sbi-dev/sbi/pull/1822>

### 🛠️ Maintenance & Improvements

#### 📖 Documentation & Website

* Add how-to guide for embedding time-series by @satwiksps in https://github.com/sbi-dev/sbi/pull/1695
* Improve docs of MNPE and EnsemblePosterior by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1677
* Add SNPE-B to implemented methods by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1691
* Fixups for the API of implemented methods by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1692
* Fixups by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1693
* Update Potentially Misleading Error Message in simulate_for_sbi by @vagechirkov in https://github.com/sbi-dev/sbi/pull/1689
* Update README with tutorial paper reference by @jahma in https://github.com/sbi-dev/sbi/pull/1712
* Fix Discord server link in README by @janfb in https://github.com/sbi-dev/sbi/pull/1729
* How-to guide on Pyro with SBI by @touronc in https://github.com/sbi-dev/sbi/pull/1740
* Add how-to-guide for hyperparameter optimization with Optuna by @janfb in https://github.com/sbi-dev/sbi/pull/1742
* Remove arviz dependency, move arviz plotting to how-to-guide by @janfb in https://github.com/sbi-dev/sbi/pull/1743
* Navigation subheadings for tutorials and API by @dgedon in https://github.com/sbi-dev/sbi/pull/1760
* Add code examples to trainer class docstrings by @XBastille in https://github.com/sbi-dev/sbi/pull/1763
* Add type hints and standardize docstrings in torchutils by @khaledeslam20 in https://github.com/sbi-dev/sbi/pull/1815
* refactor: fix docstrings and signatures of sample* methods by @janfb in https://github.com/sbi-dev/sbi/pull/1719
* New abstraction level guide by @dgedon in https://github.com/sbi-dev/sbi/pull/1758
* Unify vector field tutorials, fix legend in pairplot by @janfb in https://github.com/sbi-dev/sbi/pull/1830

#### 🧪 Testing & CI/CD

* Refactor z-scoring tests to fix shapes and enable MNLE support by @satwiksps in https://github.com/sbi-dev/sbi/pull/1711
* fix: skip GPU tests on MPS devices instead of failing by @XBastille in https://github.com/sbi-dev/sbi/pull/1769
* fix: remove xfail; increase mcmc warmup by @janfb in https://github.com/sbi-dev/sbi/pull/1774
* Trigger workflow when PR is marked ready for review by @satwiksps in https://github.com/sbi-dev/sbi/pull/1753
* Refactor embedding net API tests with shared helper by @Dev-Sudarshan in https://github.com/sbi-dev/sbi/pull/1794
* Fix failing test: Make prior more "within train" by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1800

#### 🏗️ Infrastructure & Dependencies

* fix release workflow, add sign workflow by @janfb in https://github.com/sbi-dev/sbi/pull/1663
* Fix release workflow by @janfb in https://github.com/sbi-dev/sbi/pull/1664
* An Enhancement Proposal Workflow by @janfb in https://github.com/sbi-dev/sbi/pull/1674
* build: Move notebook dependency to 'notebook' extra by @matthewfeickert in https://github.com/sbi-dev/sbi/pull/1714
* fix: add dependencies for tutorial tests; fix pymc errors by @janfb in https://github.com/sbi-dev/sbi/pull/1716
* chore: update Codecov settings for coverage flags by @janfb in https://github.com/sbi-dev/sbi/pull/1726
* Remove pyknos dependency by @janfb in https://github.com/sbi-dev/sbi/pull/1767
* Remove PyTorch upper version restriction by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1768
* refactor: format pyro guide by @janfb in https://github.com/sbi-dev/sbi/pull/1746
* fix ruff formatting in main by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1792
* Fix GH workflow vulnerabilities: SHA-pin all actions, fix template injections, restrict permissions, remove legacy dependency pins (fixes CVE-2023-24816) by @janfb in https://github.com/sbi-dev/sbi/pull/1831

### 🎉 New Contributors

* @vagechirkov made their first contribution in https://github.com/sbi-dev/sbi/pull/1689
* @satwiksps made their first contribution in https://github.com/sbi-dev/sbi/pull/1695
* @jahma made their first contribution in https://github.com/sbi-dev/sbi/pull/1712
* @Dev-Sudarshan made their first contribution in https://github.com/sbi-dev/sbi/pull/1697
* @touronc made their first contribution in https://github.com/sbi-dev/sbi/pull/1740
* @XBastille made their first contribution in https://github.com/sbi-dev/sbi/pull/1759
* @coschroeder made their first contribution in https://github.com/sbi-dev/sbi/pull/1789
* @jsvetter made their first contribution in https://github.com/sbi-dev/sbi/pull/1782
* @renecotyfanboy made their first contribution in https://github.com/sbi-dev/sbi/pull/1809
* @rsvr76 made their first contribution in https://github.com/sbi-dev/sbi/pull/1806
* @khaledeslam20 made their first contribution in https://github.com/sbi-dev/sbi/pull/1815
* @Jocho-Smith made their first contribution in https://github.com/sbi-dev/sbi/pull/1803

**Full Changelog**: https://github.com/sbi-dev/sbi/compare/v0.25.0...v0.26.0

## v0.25.0

### ✨ Highlights

#### 🚀 New Inference Methods

* **MNPE class mixed parameter (similar to MNLE)** by @dgedon in https://github.com/sbi-dev/sbi/pull/1362
* **Implementation of SNPE-B (#199)** by @etouron1 in https://github.com/sbi-dev/sbi/pull/1471

#### 🧠 Neural Network Architectures & Embedding Networks

* **Add transformer embedding net** by @NicolasRR in https://github.com/sbi-dev/sbi/pull/1494
* **Add embedding net that uses 1D causal convolutions (#1459)** by @Aranka-S in https://github.com/sbi-dev/sbi/pull/1499
* **Add LRU-backed embedding networks** by @famura in https://github.com/sbi-dev/sbi/pull/1512
* **Add ResNet as embedding model** by @StefanWahl in https://github.com/sbi-dev/sbi/pull/1472
* **Spectral convolution embedding net** by @L-in-da in https://github.com/sbi-dev/sbi/pull/1503

#### ⭐ Major Features & Capabilities

* **Unify flow matching and score-based models** by @StarostinV in https://github.com/sbi-dev/sbi/pull/1497
* **Model misspecification detection based on MMD** by @coschroeder in https://github.com/sbi-dev/sbi/pull/1502
* **Marginal estimator log-prob based test for misspecification** by @swag2198 in https://github.com/sbi-dev/sbi/pull/1522
* **Adding interface for unconditional flow training** by @plcrodrigues in https://github.com/sbi-dev/sbi/pull/1470
* **Support using trained estimators in Pyro models** by @sethaxen in https://github.com/sbi-dev/sbi/pull/1491
* **Add util to generate mcmc samples from user defined potential (#1405)** by @hayden-johnson in https://github.com/sbi-dev/sbi/pull/1483
* **Logit transform** by @anastasiakrouglova in https://github.com/sbi-dev/sbi/pull/1485
* **Log-prob for iid data for score estimators** by @Kartik-Sama in https://github.com/sbi-dev/sbi/pull/1508

#### 📚 Documentation & Tutorials

* **Tutorial on new features for score-based methods #1392** by @touronc in https://github.com/sbi-dev/sbi/pull/1489
* **Docs: Introduce Readthedocs website** by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1463

### 🐛 Bug Fixes

* z_score correct order in Zuko by @anastasiakrouglova in https://github.com/sbi-dev/sbi/pull/1492
* Minor fix when moving thetas from GPU to CPU by @famura in https://github.com/sbi-dev/sbi/pull/1515
* Minor fix while using unconditional density estimator and LRU embedding by @ARna06 in https://github.com/sbi-dev/sbi/pull/1556
* fix: replace 'in' operator with '==' for proper classifier comparison by @abelaba in https://github.com/sbi-dev/sbi/pull/1550
* flowmatching condition shape fix by @gmoss13 in https://github.com/sbi-dev/sbi/pull/1584
* patch for torch bug in tarp, run torch.histogram with cpu-only tensor by @psteinb in https://github.com/sbi-dev/sbi/pull/1596
* fix failing tarp test by @janfb in https://github.com/sbi-dev/sbi/pull/1628
* fix: cap max_sampling_batch_size to prevent excessive memory by @janfb in https://github.com/sbi-dev/sbi/pull/1624
* 1561 computation of denoising posterior precision matrix in jac method score fn iid by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1636
* fix xfail test, fix deprecation warnings by @janfb in https://github.com/sbi-dev/sbi/pull/1642
* fix: iid-score device handling by @janfb in https://github.com/sbi-dev/sbi/pull/1650
* fix: fmpe singularity on sde sampling by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1661

### 🛠️ Maintenance & Improvements

#### 🔧 Code Quality & Refactoring

* Refactoring flow and score matching classes and nets by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1544
* Rename inference trainer classes by @abelaba in https://github.com/sbi-dev/sbi/pull/1605
* Rename VectorFieldInference to VectorFieldTrainer by @abelaba in https://github.com/sbi-dev/sbi/pull/1614
* Refactor build_posterior to Eliminate Duplication Across Trainers by @abelaba in https://github.com/sbi-dev/sbi/pull/1610
* Refactor build posterior method arguments to use Literals by @abelaba in https://github.com/sbi-dev/sbi/pull/1606
* Refactor build_posterior Posterior Configuration Using Dataclasses by @abelaba in https://github.com/sbi-dev/sbi/pull/1619
* Use TypeAlias and consistent naming for sbi types by @janfb in https://github.com/sbi-dev/sbi/pull/1637
* Add protocol for estimator builder by @abelaba in https://github.com/sbi-dev/sbi/pull/1633
* Improve abc implementation by @janfb in https://github.com/sbi-dev/sbi/pull/1615
* Refactor RatioEstimator to subclass ConditionalEstimator @abelaba in https://github.com/sbi-dev/sbi/pull/1652

#### 🏷️ Type Hints & API Improvements

* fix: add enum for flow options to fix type hints. by @janfb in https://github.com/sbi-dev/sbi/pull/1562
* fix LC2ST kwarg typing by @janfb in https://github.com/sbi-dev/sbi/pull/1565
* fix: Update RatioEstimator classifier argument to use a Protocol by @abelaba in https://github.com/sbi-dev/sbi/pull/1582
* Update append_simulations return type to Self by @abelaba in https://github.com/sbi-dev/sbi/pull/1622
* Deprecation Warnings for build_posterior stringly typed parameters by @abelaba in https://github.com/sbi-dev/sbi/pull/1627

#### 🧪 Testing & CI/CD

* Testmon by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1452
* disable testmon for now by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1467
* chore: Use pytest-split plugin in ci workflow by @schroedk in https://github.com/sbi-dev/sbi/pull/1465
* tests: refactor "not slow" tests to be not so slow by @janfb in https://github.com/sbi-dev/sbi/pull/1495
* Test for known pytorch distribution transform issue by @dgedon in https://github.com/sbi-dev/sbi/pull/1504
* xfail scan test on python 3.13 by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1533
* Gpu test for VectorFieldPosterior by @jorobledo in https://github.com/sbi-dev/sbi/pull/1542
* set vector field iid-tests xfail by @janfb in https://github.com/sbi-dev/sbi/pull/1554
* Changed the xfail condition for LRU tests with mode='scan' by @famura in https://github.com/sbi-dev/sbi/pull/1552
* Fix/lru test by @Matthijspals in https://github.com/sbi-dev/sbi/pull/1568
* refactor sbc funcs and tests by @janfb in https://github.com/sbi-dev/sbi/pull/1578
* chore: remove testmon, add codecov test analytics by @janfb in https://github.com/sbi-dev/sbi/pull/1592
* chore: reorder setup steps for Python and uv in CI/CD workflows by @janfb in https://github.com/sbi-dev/sbi/pull/1601
* Fix/lc2st numpy type fixes by @janfb in https://github.com/sbi-dev/sbi/pull/1613
* Fix failing CI on main. by @janfb in https://github.com/sbi-dev/sbi/pull/1618
* Fix slow vector field tests by @janfb in https://github.com/sbi-dev/sbi/pull/1657
* Add tests for sensitivity analysis by @janfb in https://github.com/sbi-dev/sbi/pull/1662

#### 📖 Documentation & Website

* Fix tests for new docs by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1475
* Prevent notebook execution upon doc build by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1477
* Fix broken links on website by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1480
* fix: Update documentation folder path by @abelaba in https://github.com/sbi-dev/sbi/pull/1510
* fix path to contribute.md by @psteinb in https://github.com/sbi-dev/sbi/pull/1507
* Add utils to docs by @sethaxen in https://github.com/sbi-dev/sbi/pull/1520
* Update new Readthedocs website by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1519
* fix broken links on new website by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1538
* Fixups for new website landing page by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1539
* Fix: add tutorial page to mkdocs website by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1540
* Fix broken links in some tutorials by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1541
* Add examples to documentation by @jorobledo in https://github.com/sbi-dev/sbi/pull/1548
* docs: Add importance_sampling_parameters to build_posterior docstring. by @abelaba in https://github.com/sbi-dev/sbi/pull/1558
* Add missing arguments to LikelihoodEstimator and RatioEstimator docstrings. by @abelaba in https://github.com/sbi-dev/sbi/pull/1571
* Fixups for new RTD website by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1573
* Tutorial with a more representative training loop by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1574
* Fixups for rendering of HH tutorial notebook by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1575
* fix for colors in Hodgkin-Huxley notebook by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1576
* Add citations to how-to guide by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1579
* Clarify fullscreen view of applications-explorer by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1580
* Fixups for the documentation by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1585
* fixed misrendered bullet list, tested locally by @psteinb in https://github.com/sbi-dev/sbi/pull/1594
* Improvements to L-C2ST tutorial by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1588
* docs: Change colortheme in light mode by @michaeldeistler in https://github.com/sbi-dev/sbi/pull/1638
* Posterior parameters doc by @abelaba in https://github.com/sbi-dev/sbi/pull/1644
* fix contributing links by @janfb in https://github.com/sbi-dev/sbi/pull/1647
* docs: add posterior parameters dataclass how to guide by @abelaba in https://github.com/sbi-dev/sbi/pull/1654

#### 🏗️ Infrastructure & Dependencies

* Add uv support by @abelaba in https://github.com/sbi-dev/sbi/pull/1518
* switch to numfocus code of conduct by @janfb in https://github.com/sbi-dev/sbi/pull/1560
* Update readme with new JOSS citation by @janfb in https://github.com/sbi-dev/sbi/pull/1564
* update numfocus code of conduct by @janfb in https://github.com/sbi-dev/sbi/pull/1602
* Added Apache License reference comments to source files + CI bash script check by @nMaax in https://github.com/sbi-dev/sbi/pull/1599

#### 👥 User Experience & Warnings

* Change xfail to skipif as outcome is not consistent by @gmoss13 in https://github.com/sbi-dev/sbi/pull/1487
* Add warning when using append_simulations with exclude_invalid_x=True by @abelaba in https://github.com/sbi-dev/sbi/pull/1486
* Batch sampling slow without warning by @dgedon in https://github.com/sbi-dev/sbi/pull/1490
* Clarify pbar annotation in sample_batched for DirectPosterior by @StefanWahl in https://github.com/sbi-dev/sbi/pull/1493

#### 🎮 GPU Support & Device Handling

* Prior to(device) by @jorobledo in https://github.com/sbi-dev/sbi/pull/1505
* posterior.to(device) by @jorobledo in https://github.com/sbi-dev/sbi/pull/1527

#### 🔧 Miscellaneous Improvements

* ref: update tests, add types and docs to marginal trainer by @janfb in https://github.com/sbi-dev/sbi/pull/1516
* integrate sbi application eplorer by @lappalainenj in https://github.com/sbi-dev/sbi/pull/1567
* fix: update notebook references by @emmanuel-ferdman in https://github.com/sbi-dev/sbi/pull/1563
* Update sbiutils.py to use one-dimensional batch by @vivienr in https://github.com/sbi-dev/sbi/pull/1577
* fix: remove empty list default argument by @abelaba in https://github.com/sbi-dev/sbi/pull/1608
* fix: throw exception on unsupported activation function by @emmanuel-ferdman in https://github.com/sbi-dev/sbi/pull/1609
* fix: resolve logger warnings by @emmanuel-ferdman in https://github.com/sbi-dev/sbi/pull/1598
* fix paths by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1641

### 🎉 New Contributors

* @abelaba made their first contribution in https://github.com/sbi-dev/sbi/pull/1486
* @dgedon made their first contribution in https://github.com/sbi-dev/sbi/pull/1490
* @StefanWahl made their first contribution in https://github.com/sbi-dev/sbi/pull/1493
* @touronc made their first contribution in https://github.com/sbi-dev/sbi/pull/1489
* @jorobledo made their first contribution in https://github.com/sbi-dev/sbi/pull/1505
* @hayden-johnson made their first contribution in https://github.com/sbi-dev/sbi/pull/1483
* @sethaxen made their first contribution in https://github.com/sbi-dev/sbi/pull/1491
* @etouron1 made their first contribution in https://github.com/sbi-dev/sbi/pull/1471
* @Aranka-S made their first contribution in https://github.com/sbi-dev/sbi/pull/1499
* @swag2198 made their first contribution in https://github.com/sbi-dev/sbi/pull/1522
* @StarostinV made their first contribution in https://github.com/sbi-dev/sbi/pull/1497
* @L-in-da made their first contribution in https://github.com/sbi-dev/sbi/pull/1503
* @NicolasRR made their first contribution in https://github.com/sbi-dev/sbi/pull/1494
* @vivienr made their first contribution in https://github.com/sbi-dev/sbi/pull/1577

**Full Changelog**: https://github.com/sbi-dev/sbi/compare/v0.24.0...v0.25.0

## v0.24.0

### ✨ Highlights

- feat: add `CategoricalMADE` by @jnsbck in https://github.com/sbi-dev/sbi/pull/1269  **(Major New Feature)**
- tests: `mini-sbibm` by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1335 **(Major New Feature)**
- feat: Score-based iid sampling by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1381 **(Major New Feature)**
- Drop python3.9 support, fix ci by @janfb in https://github.com/sbi-dev/sbi/pull/1412 **(Python Version Support Change)**
- additional features for NPSE by @gmoss13 in https://github.com/sbi-dev/sbi/pull/1370 **(Enhancement)**

### 🐛 Bug Fixes

- #1350 leakage correction breaks consistency of log prob vs log prob batched by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1355
- fix #1343 device handling in mog_log_prob by @janfb in https://github.com/sbi-dev/sbi/pull/1356
- Fix failing tutorials, change MNLE default for log_transform to False by @janfb in https://github.com/sbi-dev/sbi/pull/1367
- Fix conditional posterior shape and device bugs. by @janfb in https://github.com/sbi-dev/sbi/pull/1373
- fix: type fix in VI subclasses. xfail pymc tests. by @janfb in https://github.com/sbi-dev/sbi/pull/1390
- Temporary Wrappers to fix MADE by @gmoss13 in https://github.com/sbi-dev/sbi/pull/1398
- Fix mnle tests, MCMC init pbar, sir batch size. by @janfb in https://github.com/sbi-dev/sbi/pull/1410
- fix mnle tests by @janfb in https://github.com/sbi-dev/sbi/pull/1415
- fix: protocol and refactor for custom potential by @janfb in https://github.com/sbi-dev/sbi/pull/1409
- fix docs workflow by @janfb in https://github.com/sbi-dev/sbi/pull/1419
- fix: gpu-handling for CategoricalMADE by @janfb in https://github.com/sbi-dev/sbi/pull/1448

### 🛠️ Maintenance & Improvements

- increase tutorial test timeout by @janfb in https://github.com/sbi-dev/sbi/pull/1360
- add nan check to _loss method. by @janfb in https://github.com/sbi-dev/sbi/pull/1361
- Update and pin pre commit and ruff to recent version. by @janfb in https://github.com/sbi-dev/sbi/pull/1358
- add nan handling in diagnostics by @janfb in https://github.com/sbi-dev/sbi/pull/1359
- Improve tests to detect circular imports and resolve all of them by @manuelgloeckler in https://github.com/sbi-dev/sbi/pull/1357
- docs: add details about zuko density estimators by @janfb in https://github.com/sbi-dev/sbi/pull/1387
- fix: duplication of 'large number' in warning by @turnmanh in https://github.com/sbi-dev/sbi/pull/1391
- improve PR and issue templates by @janfb in https://github.com/sbi-dev/sbi/pull/1399
- perf: speed up CI with uv by @janfb in https://github.com/sbi-dev/sbi/pull/1400
- tests: add pytest testmon plugin to speed up CI by @janfb in https://github.com/sbi-dev/sbi/pull/1402
- small fixes to score methods by @janfb in https://github.com/sbi-dev/sbi/pull/1404
- docs: Corrected python version in installation document (Revised) by @VijaySamant4368 in https://github.com/sbi-dev/sbi/pull/1423
- docs: Markdown formatting compliant to Markdown Linter (solves #1434) by @nMaax in https://github.com/sbi-dev/sbi/pull/1443

### 🎉 New Contributors

- @VijaySamant4368 made their first contribution in https://github.com/sbi-dev/sbi/pull/1423
- @nMaax made their first contribution in https://github.com/sbi-dev/sbi/pull/1443

**Full Changelog**: https://github.com/sbi-dev/sbi/compare/v0.23.3...v0.24.0

## v0.23.3

### Highlights 🤩

- docs: Add conda-forge install instructions by @matthewfeickert in <https://github.com/sbi-dev/sbi/pull/1340>
- feat: `NLE` with multiple iid conditions by @janfb in <https://github.com/sbi-dev/sbi/pull/1331>

### What's Changed 🚧

- fix: Correted typo in y-axis label by @turnmanh in <https://github.com/sbi-dev/sbi/pull/1296>
- docs: update embedding networks notebook by @emmanuel-ferdman in <https://github.com/sbi-dev/sbi/pull/1297>
- fix pickle issues in MCMC posterior + test by @manuelgloeckler in <https://github.com/sbi-dev/sbi/pull/1291>
- Minor fix for EnsemblePosterior weights.setter by @CompiledAtBirth in <https://github.com/sbi-dev/sbi/pull/1299>
- Remove deprecated neural_net access from `utils` by @tvwenger in <https://github.com/sbi-dev/sbi/pull/1302>
- [test] add tests for ensemble posterior weights by @samadpls in <https://github.com/sbi-dev/sbi/pull/1307>
- Clarify last round behavior of SNPE-A by @michaeldeistler in <https://github.com/sbi-dev/sbi/pull/1323>
- expose batched sampling option; error handling by @janfb in <https://github.com/sbi-dev/sbi/pull/1321>
- Fix #1316: remove sample_dim docstring for condition. by @janfb in <https://github.com/sbi-dev/sbi/pull/1338>
- docs: fix tutorial typos by @janfb in <https://github.com/sbi-dev/sbi/pull/1341>
- docs: run and seed SBC tutorial by @manuel-morales-a in <https://github.com/sbi-dev/sbi/pull/1336>

### New Contributors 🎉

- @emmanuel-ferdman made their first contribution in <https://github.com/sbi-dev/sbi/pull/1297>
- @CompiledAtBirth made their first contribution in <https://github.com/sbi-dev/sbi/pull/1299>
- @tvwenger made their first contribution in <https://github.com/sbi-dev/sbi/pull/1302>
- @matthewfeickert made their first contribution in <https://github.com/sbi-dev/sbi/pull/1340>
- @manuel-morales-a made their first contribution in <https://github.com/sbi-dev/sbi/pull/1336>

**Full Changelog**: <https://github.com/sbi-dev/sbi/compare/v0.23.2...v0.23.3>

## v0.23.2

### Bug Fixes

- fixup for failing hmc test by @michaeldeistler (#1247)
- fix: make RestrictedPrior a distribution to enable log_prob @janfb (#1257)
- fix: npe iid handling by @janfb (#1262)
- fix: tutorials test error handling, fix bugs in tutorials by @janfb (#1264)
- fix #1260: include points in plotting limits by @janfb (#1265)
- fix: conditioned potential error handling by @janfb, @michaeldeistler (#1275, #1289)
- fix: Allow 1D pytorch distributions by @michaeldeistler (#1286)

### Documentation

- Rename SNPE to NPE in the README by @michaeldeistler (#1248)
- update pickling FAQ by @michaeldeistler (#1255)
- Adding example for custom DataLoader to tutorial 18 by @psteinb (#1256)
- docs: add readme intro to docs landing page by @janfb (#1272)
- Change sampling method for LC2ST to `sample_batched()` by @JuliaLinhart (#1279)

### Maintenance

- Refactor simulate_for_sbi location by @samadpls (#1253)
- build: devcontainer update by @janfb (#1252)
- fix: docker notebook python version by @janfb (#1258)
- refactor: remove outputs except plots from tutorials. by @janfb (#1266)
- build: automatic nb stripping and pypi upload by @janfb (#1267)
- refactor: remove deprecated x_shape where not needed by @janfb (#1271)
- more explicit error message for CNN shapes by @Ankush7890 (#1281)

## v0.23.1

- fix: include `score` folder by adding `__init__.py` (#1245 #1246)

## v0.23.0

### Announcements

- Re-licensing: license change from
  [AGPLv3](https://www.gnu.org/licenses/agpl-3.0.en.html) to
  [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) (see #997 for
  details)
- `sbi` is now affiliated with [`NumFOCUS`](https://numfocus.org) 🎉
- New contributors 🎉: @anastasiakrouglova, @theogruner, @felixp8, @Matthijspals,
  @jsvetter, @pfuhr, @turnmanh, @fariedabuzaid, @augustes, @zinastef, @Baschdl,
  @danielmk, @lisahaxel, @janko-petkovic, @samadpls, @ThomasGesseyJonesPX, @schroedk

### Major Changes

- internal renaming of all inference classes from, e.g., `SNPE` to `NPE` (i.e., we
  removed the `S` prefix). The functionality of the classes remains the same. The NPE
  class handles both the amortized and sequential versions of neural posterior
  estimation. An alias for SNPE (and other sequential methods) still exists for
  backwards compatibility (#1238) (@michaeldeistler).
- change `sbi` default parameters: `training_batch_size=200`, `num_chains=20` (#1221)
  (@janfb)
- change imports of `posterior_nn`, `likelihood_nn`, and `classifier_nn`. They should
  now be imported from `sbi.neural_nets`, not from `sbi.utils` (#994) (@famura)
- big refactoring of plotting utilities, new tutorial (#1084) (@Matthijspals)
- improved tutorials and website documentation (#1012, #1051, #1073) (@augustes,
  @zinaStef, @lisahaxel, @psteinb)
- improved website structure and contribution guides (#1019) (@tomMoral, @janfb)
- drop support for python3.8 and torch1.12 (#1233)
- refactor folder structure and naming of `neural_nets` (#1237) (@michaeldeistler)

### New Features

- full flexibility over the training loop (#983) (@michaeldeistler)
- unified density estimator classes (#952, #965, #979, #1151) (@michaeldeistler,
  @gmoss13, @tomMoral, @manualgloeckler)
- vectorized sampling and log_prob for `(S)NPE` given batches of x (#1153)
  (@manuelgloeckler, @michaeldeistler)
- batched sampling for vectorized MCMC samplers (#1176, #1210) (@gmoss13, @janfb)
- support @zuko as a backend for normalizing flows (#1088, #1116)
  (@anastasiakrouglova)
- local c2st metric (#1109) (@JuliaLinhart)
- tarp coverage metric (#1106) (@psteinb)
- add interface for @PyMC samplers (#1053) (@famura, @felixp8)
- flow matching density estimators (#1049) (@turnmanh, @fariedabuzaid, @janfb)
- score matching density estimators (#1015) (@rdgao, @jsvetter, @pfuhr,
  @manuelgloeckler, @michaeldeistler, @janfb)
- ABC methods for trial-based data using statistical distances (#1104)
  (@theogruner)
- support Apple MPS as gpu device (#912) (@janfb)
- dev container for using `sbi` in codespaces on GitHub (#1070) (@turnmanh)
- enable importance sampling for likelihood-based estimators (#1183) (@manuelgloeckler)
- refactoring and unified shape handling for `RatioEstimator` (#1097) (@bkmi)
- faster sbc and tarp calibration checks via batched sampling (#1196) (@janfb)
- batched sampling and embedding net support for `MNLE` (#1203) (@janfb)
- adapt `MNLE` to new densitye stimator abstraction (#1089) (@coschroeder)
- better plotting options for coverage plots (#1039, #1212) (@janfb)
- allow for potential_fn to be a Callable (#943) (@michaeldeistler)

### Bug Fixes

- bugfix for embedding net tutorial (#1159) (@deismic)
- Fixup for process_x in EnsemblePosterior (#1148) (@deismic)
- fixed notebook by changing MCMC parameters (#1058) (@zinaStef)
- fix: add NeuralPosteriorEnsemble to utils.__init__ (#1002) (@jnsbck)
- fix: print_false_positive_rate (#976) (@danielmk)
- fix: make VIPosterior pickable (#951) (@manuelgloeckler)
- fix: bug in importance sampled posterior (#1081) (@max-dax)
- fix: embedding device and warning handling (#1186) (@janfb)
- fix: c2st with constant features (#1204) (@janfb)
- fix: erroneous warnings about different devices (#1225, @ThomasGesseyJonesPX)
- fix: type annotation in class `ConditionedPotential` (#1222) (@schroedk)

### Maintenance and other changes

- add pre-commit hooks (#955) (@janfb)
- add ruff to replace `isort`, `black`, `flake` (#960, #978, #1113) (@janfb)
- switch to `pyproject.toml` for package specification (#941) (@janfb)
- Split the GitHub workflow in CI and CD (#1063) (@famura)
- split linting process from the CI/CD workflow (#1164) (@tomMoral)
- Switch to the newest `pyright` and fix all typing errors (#1045, #1108) (@Baschdl)
- introduce two docs versions: `latest` pointing to latest release at
  <https://sbi-dev.github.io/sbi/latest/> and `dev` pointing to the latest version on
  `main` <https://sbi-dev.github.io/sbi/dev/>

## v0.22.0

### API change

- We have moved `sbi` to an new github organization: `https://github.com/sbi-dev/sbi`
- We have changed the website of the `sbi` docs: `https://sbi-dev.github.io/sbi/`.
- `sbi.analysis.pairplot`: `upper` was replaced by `offdiag` and will be deprecated in a future release.

### Features and enhancements

- size-invariant embedding nets for amortized inference with iid-data (@janfb, #808)
- option for new using MAF with rational quadratic splines (thanks to @ImahnShekhzadeh, #819)
- improved docstring for `process_prior` (thanks to @musoke, #813)
- extended tutorial for SBI with iid data (@janfb, #857)
- new tutorial for SBI with experimental conditions and mixed data (@janfb, #829)
- New options for `pairplot`:
  - `upper` is now called `offdiag` to match other kwargs.
  - alternating colors for `samples` and `points`
  - option to add a `legend` and pass `kwargs` for the legend.

### Bug fixes

- fixed memory leak in in `append_simulations` (thanks to @VictorSven, #803)
- bug fix for CNRE (thanks to @bkmi, #815)
- bug fix for iid-inference with posterior ensembles (@janfb, #826)
- bug fix for simulation-based calibration with VI posteriors (@janfb, #834, #838)
- bug fix for BoxUniform device handling (@janfb, #854, #856)
- bug fix for MAP estimates with independent priors (@janfb, #867)
- bug fix for tutorial on SBC (@michaeldeistler, #891)
- fix spurious seeding for `simulate_for_sbi` (@jan-matthis, #876)
- bump python version of github action tests to `3.9.13` (@michaeldeistler, #888, #900)

## v0.21.0

- implementation of ["Contrastive Neural Ratio Estimation"](https://openreview.net/forum?id=kOIaB1hzaLe) (thanks to @bkmi, #787)
- implementation of ["Balanced Neural Ratio Estimation"](https://openreview.net/forum?id=o762mMj4XK) (thanks to @ADelau, #779)
- bugfixes for SBC, device handling and iid-data (#793, #789, #780)

## v0.20.0

### Major changes and bug fixes

- implementation of ["Truncated proposals for scalable and hassle-free sbi"](https://openreview.net/forum?id=QW98XBAqNRa) (#754)
- sample-based expected coverage tests (#754)
- permutation invariant embedding to allow iid data in SNPE (thanks @coschroeder, #751)
- convolutional neural network embedding (thanks @coschroeder, #745, #751, #769)
- disallow invalid simulations when using SNLE, SNRE, or atomic SNPE-C (#768)

### Enhancements

- add tutorial on all available methods (#754)
- allow seeding of `simulate_for_sbi` on multiple workers (#762)
- expose `enable_transforms` in sampler interface (#756)
- bugfix for building the transformation of transformed distributions (#756)

## v0.19.2

- Rely on new version of `pyknos` with bugfix for APT with MDNs (#734)
- bugfix: atomic SNPE-C now allows any kind of proposal (#732)
- bugfix for SNPE with implicit prior on GPU (#730)
- SNPE-A has `force_first_round_loss=True` as default (#729)

## v0.19.1

- bug fix for `ArviZ` integration (#727)

## v0.19.0

### Major changes and bug fixes

- new option to sample posterior using importance sampling (#692)
- new option to use `arviz` for posterior plotting and MCMC diagnostics (#546, #607, thanks to @sethaxen)
- fixes for using the `VIPosterior` with `MultipleIndependent` prior, a51e93b
- bug fix for sir (sequential importance reweighting) for MCMC initialization (#692)
- bug fix for SNPE-A 565082c
- bug fix for validation loader batch size (#674, thanks to @bkmi)
- small bug fixes for `pairplot` and MCMC kwargs

### Enhancements

- improved and new tutorials:
  - Tutorial for simulation-based calibration (SBC) (#629, thanks to @psteinb)
  - Tutorial for sampling the conditional posterior (#667)
- new option to use first-round loss in all rounds
- simulated data is now stored as `Dataset` to reduce memory load and add flexibility
  with large data sets (#685, thanks to @tbmiller-astro)
- refactoring of summary write for better training logs with tensorboard (#704)
- new option to find peaks of 1D posterior marginals without gradients (#707, #708, thanks to @Ziaeemehr)
- new option to not use parameter transforms in `DirectPosterior` for more flexibility with custom priors (#714)

## v0.18.0

### Breaking changes

- Posteriors saved under `sbi` `v0.17.2` or older can not be loaded under `sbi`
`v0.18.0` or newer.
- `sample_with` can no longer be passed to `.sample()`. Instead, the user has to rerun
`.build_posterior(sample_with=...)`. (#573)
- the `posterior` no longer has the the method `.sample_conditional()`. Using this
  feature now requires using the `sampler interface` (see tutorial
  [here](https://sbi-dev.github.io/sbi/tutorial/07_conditional_distributions/)) (#573)
- `retrain_from_scratch_each_round` is now called `retrain_from_scratch` (#598, thanks to @jnsbck)
- API changes that had been introduced in `sbi v0.14.0` and `v0.15.0` are not enforced. Using the interface prior to
  those changes leads to an error (#645)
- prior passed to SNPE / SNLE / SNRE must be a PyTorch distribution (#655), see FAQ-7 for how to pass use custom prior.

### Major changes and bug fixes

- new `sampler interface` (#573)
- posterior quality assurance with simulation-based calibration (SBC) (#501)
- added `Sequential Neural Variational Inference (SNVI)` (Glöckler et al. 2022) (#609, thanks to @manuelgloeckler)
- bugfix for SNPE-C with mixture density networks (#573)
- bugfix for sampling-importance resampling (SIR) as `init_strategy` for MCMC (#646)
- new density estimator for neural likelihood estimation with mixed data types (MNLE, #638)
- MCMC can now be parallelized across CPUs (#648)
- improved device check to remove several GPU issues (#610, thanks to @LouisRouillard)

### Enhancements

- pairplot takes `ax` and `fig` (#557)
- bugfix for rejection sampling (#561)
- remove warninig when using multiple transforms with NSF in single dimension (#537)
- Sampling-importance-resampling (SIR) is now the default `init_strategy` for MCMC (#605)
- change `mp_context` to allow for multi-chain pyro samplers (#608, thanks to @sethaxen)
- tutorial on posterior predictive checks (#592, thanks to @LouisRouillard)
- add FAQ entry for using a custom prior (#595, thanks to @jnsbck)
- add methods to plot tensorboard data (#593, thanks to @lappalainenj)
- add option to pass the support for custom priors (#602)
- plotting method for 1D marginals (#600, thanks to @guymoss)
- fix GPU issues for `conditional_pairplot` and `ActiveSubspace` (#613)
- MCMC can be performed in unconstrained space also when using a `MultipleIndependent` distribution as prior (#619)
- added z-scoring option for structured data (#597, thanks to @rdgao)
- refactor c2st; change its default classifier to random forest (#503, thanks to @psteinb)
- MCMC `init_strategy` is now called `proposal` instead of `prior` (#602)
- inference objects can be serialized with `pickle` (#617)
- preconfigured fully connected embedding net (#644, thanks to @JuliaLinhart #624)
- posterior ensembles (#612, thanks to @jnsbck)
- remove gradients before returning the `posterior` (#631, thanks to @tomMoral)
- reduce batchsize of rejection sampling if few samples are left (#631, thanks to @tomMoral)
- tutorial for how to use SBC (#629, thanks to @psteinb)
- tutorial for how to use SBI with trial-based data and mixed data types (#638)
- allow to use a `RestrictedPrior` as prior for `SNPE` (#642)
- optional pre-configured embedding nets (#568, #644, thanks to @JuliaLinhart)

## v0.17.2

### Minor changes

- bug fix for transforms in KDE (#552)

## v0.17.1

### Minor changes

- improve kwarg handling for rejection abc and smcabc
- typo and link fixes (#549, thanks to @pitmonticone)
- tutorial notebook on crafting summary statistics with sbi (#511, thanks to @ybernaerts)
- small fixes and improved documenentation for device handling (#544, thanks to @milagorecki)

## v0.17.0

### Major changes

- New API for specifying sampling methods (#487). Old syntax:

```python
posterior = inference.build_posterior(sample_with_mcmc=True)
```

New syntax:

```python
posterior = inference.build_posterior(sample_with="mcmc")  ## or "rejection"
```

- Rejection sampling for likelihood(-ratio)-based posteriors (#487)
- MCMC in unconstrained and z-scored space (#510)
- Prior is now allowed to lie on GPU. The prior has to be on the same device as the one
  passed for training (#519).
- Rejection-ABC and SMC-ABC now return the accepted particles / parameters by default,
  or a KDE fit on those particles (`kde=True`) (#525).
- Fast analytical sampling, evaluation and conditioning for `DirectPosterior` trained
  with MDNs (thanks @jnsbck #458).

### Minor changes

- `scatter` allowed for diagonal entries in pairplot (#510)
- Changes to default hyperparameters for `SNPE_A` (thanks @famura, #496, #497)
- bugfix for `within_prior` checks (#506)

## v0.16.0

### Major changes

- Implementation of SNPE-A (thanks @famura and @theogruner, #474, #478, #480, #482)
- Option to do inference over iid observations with SNLE and SNRE (#484, #488)

### Minor changes

- Fixed unused argument `num_bins` when using `nsf` as density estimator (#465)
- Fixes to adapt to the new support handling in `torch` `v1.8.0` (#469)
- More scalars for monitoring training progress (thanks @psteinb #471)
- Fixed bug in `minimal.py` (thanks @psteinb, #485)
- Depend on `pyknos` `v0.14.2`

## v0.15.1

- add option to pass `torch.data.DataLoader` kwargs to all inference methods (thanks @narendramukherjee, #445)
- fix bug due to release of `torch` `v1.8.0` (#451)
- expose `leakage_correction` parameters for `log_prob` correction in unnormalized
  posteriors (thanks @famura, #454)

## v0.15.0

### Major changes

- Active subspaces for sensitivity analysis (#394, [tutorial](https://sbi-dev.github.io/sbi/tutorial/09_sensitivity_analysis/))
- Method to compute the maximum-a-posteriori estimate from the posterior (#412)

### API changes

- `pairplot()`, `conditional_pairplot()`, and `conditional_corrcoeff()` should now be imported from `sbi.analysis` instead of `sbi.utils` (#394).
- Changed `fig_size` to `figsize` in pairplot (#394).
- moved `user_input_checks` to `sbi.utils` (#430).

### Minor changes

- Depend on new `joblib=1.0.0` and fix progress bar updates for multiprocessing (#421).
- Fix for embedding nets with `SNRE` (thanks @adittmann, #425).
- Is it now optional to pass a prior distribution when using SNPE (#426).
- Support loading of posteriors saved after `sbi v0.15.0` (#427, thanks @psteinb).
- Neural network training can be resumed (#431).
- Allow using NSF to estimate 1D distributions (#438).
- Fix type checks in input checks (thanks @psteinb, #439).
- Bugfix for GPU training with SNRE_A (thanks @glouppe, #442).

## v0.14.3

- Fixup for conditional correlation matrix (thanks @JBeckUniTb, #404)
- z-score data using only the training data (#411)

## v0.14.2

- Small fix for SMC-ABC with semi-automatic summary statistics (#402)

## v0.14.1

- Support for training and sampling on GPU including fixes from `nflows` (#331)
- Bug fix for SNPE with neural spline flow and MCMC (#398)
- Small fix for SMC-ABC particles covariance
- Small fix for rejection-classifier (#396)

## v0.14.0

- New flexible interface API (#378). This is going to be a breaking change for users of
the flexible interface and you will have to change your code. Old syntax:

```python
from sbi.inference import SNPE, prepare_for_sbi

simulator, prior = prepare_for_sbi(simulator, prior)
inference = SNPE(simulator, prior)

## Simulate, train, and build posterior.
posterior = inference(num_simulation=1000)
```

New syntax:

```python
from sbi.inference import SNPE, prepare_for_sbi, simulate_for_sbi

simulator, prior = prepare_for_sbi(simulator, prior)
inference = SNPE(prior)

theta, x = simulate_for_sbi(simulator, proposal=prior, num_simulations=1000)
density_estimator = inference.append_simulations(theta, x).train()
posterior = inference.build_posterior(density_estimator)  ## MCMC kwargs go here.
```

More information can be found here [here](https://sbi-dev.github.io/sbi/tutorial/02_flexible_interface/).

- Fixed typo in docs for `infer` (thanks @glouppe, #370)
- New `RestrictionEstimator` to learn regions of bad simulation outputs (#390)
- Improvements for and new ABC methods (#395)
  - Linear regression adjustment as in Beaumont et al. 2002 for both MCABC and SMCABC
  - Semi-automatic summary statistics as in Fearnhead & Prangle 2012 for both MCABC and SMCABC
  - Small fixes to perturbation kernel covariance estimation in SMCABC.

## v0.13.2

- Fix bug in SNRE (#363)
- Fix warnings for multi-D x (#361)
- Small improvements to MCMC, verbosity and continuing of chains (#347, #348)

## v0.13.1

- Make logging of vectorized numpy slice sampler slightly less verbose and address NumPy future warning (#347)
- Allow continuation of MCMC chains (#348)

## v0.13.0

- Conditional distributions and correlations for analysing the posterior (#321)
- Moved rarely used arguments from pairplot into kwargs (#321)
- Sampling from conditional posterior (#327)
- Allow inference with multi-dimensional x when appropriate embedding is passed (#335)
- Fixes a bug with clamp_and_warn not overriding num_atoms for SNRE and the warning message itself (#338)
- Compatibility with Pyro 1.4.0 (#339)
- Speed up posterior rejection sampling by introducing batch size (#340, #343)
- Allow vectorized evaluation of numpy potentials (#341)
- Adds vectorized version of numpy slice sampler which allows parallel log prob evaluations across all chains (#344)

## v0.12.2

- Bug fix for zero simulations in later rounds (#318)
- Bug fix for sbi.utils.sbiutils.Standardize; mean and std are now registered in state dict (thanks @plcrodrigues, #325)
- Tutorials on embedding_net and presimulated data (thanks @plcrodrigues, #314, #318)
- FAQ entry for pickling error

## v0.12.1

- Bug fix for broken NSF (#310, thanks @tvwenger).

## v0.12.0

- Add FAQ (#293)
- Fix bug in embedding_net when output dimension does not equal input dimension (#299)
- Expose arguments of functions used to build custom networks (#299)
- Implement non-atomic APT (#301)
- Depend on pyknos 0.12 and nflows 0.12
- Improve documentation (#302, #305, thanks to @agramfort)
- Fix bug for 1D uniform priors (#307).

## v0.11.2

- Fixed pickling of SNRE by moving StandardizeInputs (#291)
- Added check to ensure correct round number when presimulated data is provided
- Subclassed Posterior depending on inference algorithm (#282, #285)
- Pinned pyro to v1.3.1 as a temporary workaround (see #288)
- Detaching weights for MCMC SIR init immediately to save memory (#292)

## v0.11.1

- Bug fix for log_prob() in SNRE (#280)

## v0.11.0

- Changed the API to do multi-round inference (#273)
- Allow to continue inference (#273)

## v0.10.2

- Added missing type imports (#275)
- Made compatible for Python 3.6 (#275)

## v0.10.1

- Added `mcmc_parameters` to init methods of inference methods (#270)
- Fixed detaching of `log_weights` when using `sir` MCMC init (#270)
- Fixed logging for SMC-ABC

## v0.10.0

- Added option to pass external data (#264)
- Added setters for MCMC parameters (#267)
- Added check for `density_estimator` argument (#263)
- Fixed `NeuralPosterior` pickling error (#265)
- Added code coverage reporting (#269)

## v0.9.0

- Added ABC methods (#250)
- Added multiple chains for MCMC and new init strategy (#247)
- Added options for z-scoring for all inference methods (#256)
- Simplified swapping out neural networks (#256)
- Improved tutorials
- Fixed device keyword argument (#253)
- Removed need for passing x-shapes (#259)

## v0.8.0

- First public version
