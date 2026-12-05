# Changelog

## v0.28.0

sbi 0.28 brings the Simformer, typed per-model configs for every network, `save()` and `load()` for trainers and posteriors, parallel simulation with `simulate_from_theta`, and the `bind()` API for potentials. Most of the release is a large correctness sweep: about 100 bug-fix PRs across training, sampling, diagnostics and plotting, many of them found and fixed by 25 new contributors. It also removes the aliases deprecated in v0.27.0 (`SNPE`, `SNLE`, `SNRE` and friends) and the deprecations due in this release, and requires Python 3.11, torch 2.5 and zuko 1.3. Please read the breaking changes before you upgrade: several fixes change numbers you may have saved, e.g. z-scoring, the default zuko networks, the TARP p-value and multi-round NPE-A.

Thanks to everyone who contributed to this release: @AndreIsraelAO, @Abhinav3499, @aniketpandey05, @AryanRG, @Ashwini8686, @BHARATH0153, @bmalezieux, @CaptainAni187, @clarkf19, @dgedon, @dhruvb2028, @G26karthik, @janfb, @Jocho-Smith, @JoeyTan21, @mayuriphad, @mmporong, @Mohit-Ak, @nMaax, @patelshivani2283-lab, @pawank925, @Rohan-Dedhia, @SahilKumar75, @satwiksps, @shivansh023023, @ShreyanshGoyal, @soujasK, @studentarijitpaul, @tanmayBeginsJourney, @ThomasGesseyJonesPX, @varunikarai, @vitorbborges and @YashDoesCode.

### ✨ Highlights

* **Simformer: sample any conditional of a joint model** ([#1621](https://github.com/sbi-dev/sbi/pull/1621) by @nMaax): the new trainers `Simformer` (score-based) and `FlowMatchingSimformer` implement the Simformer of Gloeckler et al. (ICML 2024). They train one transformer on all variables at once, with a `condition_mask` that marks observed variables and an optional `edge_mask` for known dependencies. After training, `build_posterior()`, `build_likelihood()` or `build_conditional(condition_mask)` return a standard sbi posterior for any split into observed and latent variables. Configure the network with the Simformer configs from `sbi.neural_nets`, or with `simformer_score_nn` and `simformer_flow_nn`. See the new Simformer tutorial. Multi-round inference is not supported yet.
* **Typed per-model configs for every network** ([#1986](https://github.com/sbi-dev/sbi/pull/1986), [#1975](https://github.com/sbi-dev/sbi/pull/1975), [#1996](https://github.com/sbi-dev/sbi/pull/1996), [#1997](https://github.com/sbi-dev/sbi/pull/1997), [#1957](https://github.com/sbi-dev/sbi/pull/1957), [#1921](https://github.com/sbi-dev/sbi/pull/1921) by @satwiksps, docs in [#1987](https://github.com/sbi-dev/sbi/pull/1987)): every network that the trainers build has its own config class in `sbi.neural_nets`, e.g. `NPE(density_estimator=NSFConfig(num_transforms=8))`, `NRE(classifier=ResNetClassifierConfig())`, `MNLE(density_estimator=MixedConfig(...))`, `FMPE(vf_estimator=FlowMatchingConfig(net=TransformerConfig()))`, `NPSE(vf_estimator=VPScoreConfig())` or `MarginalTrainer(density_estimator=MarginalNSFConfig())`. A config carries only the settings its model uses, so a typo or a setting of another model raises when you create it, instead of being ignored. `config.build(batch_input, batch_condition)` builds the network outside a trainer. See the new how-to guide on estimator configs.
  * Passing a string as `density_estimator`, `classifier` or `vf_estimator`, e.g. `NPE(density_estimator="nsf")`, still builds the same default networks, but warns with a FutureWarning and goes in v0.30.0. The factories `posterior_nn`, `likelihood_nn`, `classifier_nn`, `posterior_flow_nn` and `posterior_score_nn` keep working.
  * The factories now raise a `ValueError` for an argument the chosen model does not use, e.g. `posterior_nn(model="maf", num_bins=5)`, which was ignored before. Unknown extra keyword arguments still only warn.
* **Save and load trainers and posteriors** ([#2007](https://github.com/sbi-dev/sbi/pull/2007) by @BHARATH0153): `inference.save("npe.pt")` and `NPE.load("npe.pt")` store and restore a trainer, e.g. to continue training later, and `posterior.save(...)` and `DirectPosterior.load(...)` do the same for a posterior. `load()` takes `map_location`, e.g. `"cpu"` for an object saved on a GPU, and warns when the file was saved with another sbi version. Loading unpickles the file, so load only trusted files.
* **`simulate_from_theta` runs any simulator on given parameters, in parallel** ([#1738](https://github.com/sbi-dev/sbi/pull/1738) by @bmalezieux): `simulate_from_theta(simulator, theta, num_workers=8, seed=0)` calls a simulator that takes one parameter set per call (or a batch, with `simulator_is_batched=True`), e.g. an external program, and passes it `theta` in the type you gave. Tensors of one shape come back as one tensor, arrays and numbers as one numpy array, anything else (e.g. file paths) as a list. A seed gives every call its own seed, so the same seed gives the same `x` for any `num_workers` (for draws from the global random states of Python, NumPy and PyTorch on the CPU). An error in the simulator stops the run and names the parameter set. See the new how-to guide on running simulations in parallel. `simulate_for_sbi` now runs on it; see Breaking Changes.
* **Potentials get `bind(x_o)`** ([#1989](https://github.com/sbi-dev/sbi/pull/1989), ported from the GSoC 2026 work of @Jocho-Smith): `potential.bind(x_o)` returns a new potential with the observation attached and leaves the original unchanged. Use it when you evaluate a potential yourself or pass it to your own sampler. Posteriors bind their potential themselves, so code that passes `x` to `sample()` or uses `set_default_x()` does not change. `set_x()` and passing `x_o` to a potential are deprecated; see Deprecations.
* **NaN-padded observations with every posterior** ([#1988](https://github.com/sbi-dev/sbi/pull/1988) by @janfb, [#1828](https://github.com/sbi-dev/sbi/pull/1828) by @patelshivani2283-lab): with a `PermutationInvariantEmbedding`, `x_o` may contain trials that are all NaN, as padding for a varying number of trials, with any posterior (MCMC, rejection, VI, importance), NPE-A, ensembles and conditional analysis. Before, all posteriors rejected NaN in `x_o`. Other NaN patterns and any Inf still raise. A custom embedding net opts in with the class attribute `accepts_nan_input = True` and can check its NaN pattern in `validate_nan_input(x)`.
  * `PermutationInvariantEmbedding` now counts the padded trials of each observation. Before, with more than one feature per trial, the trial counts of a batch were mixed up between observations, also in training. Retrain networks trained on padded data with more than one feature per trial.
* **`kl_divergence_mc` estimates the KL divergence between two posteriors** ([#1993](https://github.com/sbi-dev/sbi/pull/1993) by @vitorbborges): `sbi.diagnostics.kl_divergence_mc(p, q, x=x_o)` returns a Monte Carlo estimate of KL(p || q) from samples of `p`, and its standard error. In sequential inference, `kl_divergence_mc(posterior, proposal)` shows how much a round changed the estimate; the how-to guide on multi-round inference shows how to use it to decide when to stop. It accepts torch distributions and posteriors with a normalized `log_prob()`: `DirectPosterior`, `VIPosterior` and `VectorFieldPosterior`.

### ⚠️ Breaking Changes

#### Requirements

* **sbi requires Python 3.11 or newer** ([#2068](https://github.com/sbi-dev/sbi/pull/2068) by @janfb): Python 3.10 reached its end of life on 2026-10-31. On Python 3.10, pip installs an older sbi.
* **sbi requires torch 2.5 or newer** ([#2245](https://github.com/sbi-dev/sbi/pull/2245) by @janfb): sbi declared `torch>=1.13.0`, but did not work with any torch before 2.5 (released October 2024). Below 2.4, `sbi.neural_nets.embedding_nets` does not import; below 2.3, torch cannot exchange arrays with numpy 2, which a fresh install of sbi pulls in. Installing or upgrading sbi now upgrades an older torch, or fails if your environment pins torch below 2.5. Intel Macs have no torch 2.5, so pip installs an older sbi there.
  * `LRUEmbedding(mode="scan")` now raises on torch below 2.8. Older torch runs the scan through `torch.compile`, which turns off argument validation for all `torch.distributions` in the process. Use `mode="loop"`, which computes the same result.
* **sbi requires zuko 1.3 or newer** ([#2289](https://github.com/sbi-dev/sbi/pull/2289) by @janfb): sbi declared `zuko>=1.2.0` but imports `zuko.lazy`, which zuko 1.2 lacks, so `sbi.inference` failed to import there.
* **sbi requires joblib 1.3 or newer** ([#1738](https://github.com/sbi-dev/sbi/pull/1738) by @bmalezieux), for `simulate_from_theta`.

#### Removed names and arguments

* **The aliases deprecated in v0.27.0 are removed** ([#2164](https://github.com/sbi-dev/sbi/pull/2164) by @dgedon): `SNPE`, `SNPE_A`, `SNPE_B`, `SNPE_C`, `APT`, `SNL`, `SNLE`, `SNLE_A`, `SRE`, `SNRE`, `SNRE_A`, `SNRE_B`, `SNRE_C`, `AALR`, `CNRE`, `ABC` and `SMC` can no longer be imported from `sbi.inference` (nor the `SNPE*`, `SNLE*` and `SNRE*` names from `sbi.inference.trainers.npe`, `.nle` and `.nre`). Use `NPE`, `NPE_A`, `NPE_B`, `NLE`, `NRE`, `NRE_A`, `NRE_C`, `MCABC` or `SMCABC`; `NPE`, `NLE` and `NRE` run multi-round inference as the sequential names did. Importing an old name raises an `ImportError` that names its replacement.
  * `infer()` no longer accepts the old method names such as `method="snpe"`, `"snle"` or `"snre"`, and raises a `ValueError`. Use `method="npe"`, `"nle"` or `"nre"`.
  * `VectorFieldPosterior.sample()` no longer takes `sample_with`. Set it when you build the posterior, e.g. `build_posterior(sample_with="ode")`.
  * Names removed in earlier releases, such as `prepare_for_sbi`, `sbi.utils.posterior_nn` and the modules `sbi.inference.snpe`, `.snle` and `.snre`, now also raise an `ImportError` that names the replacement.
* **`mixed_likelihood_estimator_based_potential` and `MixedLikelihoodBasedPotential` are removed** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): both were deprecated in v0.23.3 ([#1331](https://github.com/sbi-dev/sbi/pull/1331)). Use `likelihood_estimator_based_potential`, which gives the same potential for an `MNLE` estimator. Importing the removed function raises an `ImportError` that names it.
  * A posterior saved with the removed potential, e.g. with `save()` or pickled whole, does not load in v0.28.0. Rebuild it with `likelihood_estimator_based_potential`.
* **Trainers no longer take `summary_writer`** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): it was deprecated in v0.26.0 ([#1741](https://github.com/sbi-dev/sbi/pull/1741)). Pass `tracker=TensorBoardTracker(summary_writer)` instead, with `from sbi.utils.tracking import TensorBoardTracker`. Passing `summary_writer` raises a `TypeError` that says so.
  * `tracker` and `show_progress_bars` can only be passed by keyword now, so a call that passed them by position fails instead of filling the wrong argument.
* **`FMPE` and `NPSE` no longer take `density_estimator`, and `NPSE` no longer takes `score_estimator`** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): they were deprecated in v0.25.0 ([#1544](https://github.com/sbi-dev/sbi/pull/1544)) and, for `NPSE(density_estimator=...)`, v0.26.0 ([#1777](https://github.com/sbi-dev/sbi/pull/1777)). Pass the estimator as `vf_estimator`. Passing the old names raises a `TypeError` that says so.
  * All arguments after `vf_estimator`, including `device` and `NPSE`'s `sde_type`, can only be passed by keyword now.
* **The flat vector field builders and their config classes are removed** ([#1996](https://github.com/sbi-dev/sbi/pull/1996) by @satwiksps): `FlowEstimatorConfig`, `ScoreEstimatorConfig`, `build_vector_field_estimator`, `build_flow_matching_estimator` and `build_score_matching_estimator` are removed. Use `FlowMatchingConfig`, `VEScoreConfig`, `VPScoreConfig` or `SubVPScoreConfig` from `sbi.neural_nets`, and their `.build()` to build a network directly. Importing an old name raises an `ImportError` that names its replacement.
  * `posterior_flow_nn` and `posterior_score_nn` now raise for settings the chosen model does not use, e.g. `layer_norm` with `model="ada_mlp"`, `sigma_max` with `sde_type="vp"` or `sigma_min` in `posterior_flow_nn`, and for a list as `hidden_features` (use an int). Before, these were ignored.
  * A custom network passed as `model` must subclass `VectorFieldNet` from `sbi.utils.vector_field_utils`; a plain `nn.Module` is rejected.
* **`ConditionalFlowConfig`, `ClassifierConfig` and the `model_builders` dictionaries are removed** ([#1997](https://github.com/sbi-dev/sbi/pull/1997) by @satwiksps): in v0.27.0 they could be imported from `sbi.neural_nets.net_builders.estimator_configs`, `sbi.neural_nets.factory` and `sbi.neural_nets.net_builders.mixed_nets`, but no package exported them. Use the per-model configs from `sbi.neural_nets`, e.g. `NSFConfig` or `ResNetClassifierConfig`.
* **`build_zuko_cnf` and the `"CNF"` option of `build_zuko_flow` are removed** ([#2162](https://github.com/sbi-dev/sbi/pull/2162) by @dgedon): no trainer or `posterior_nn` option reached them. For a continuous normalizing flow, use flow matching (`FMPE`).
  * `transform_to_unconstrained` raises a `ValueError` where it had no effect: for the condition of the `build_*` functions (e.g. `build_maf(theta, x, z_score_y="transform_to_unconstrained")`), for classifier inputs, and for `RestrictionEstimator(z_score="transform_to_unconstrained")`. Before, it was silently ignored. Use `"independent"`, `"structured"` or `"none"` there.
* **`FlowMatchingEstimator` no longer takes `num_freqs` or other unknown keyword arguments** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): `num_freqs` was deprecated in v0.25.0 ([#1544](https://github.com/sbi-dev/sbi/pull/1544)) and had no effect. An unknown keyword argument, including an `extra_kwargs` entry of `FlowMatchingConfig` that the estimator does not take, now raises a `TypeError` instead of being dropped silently.
* **`plot_summary` no longer takes `inference` or `disable_tensorboard_prompt`** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): both were deprecated in v0.27.0 ([#1861](https://github.com/sbi-dev/sbi/pull/1861)). Use `trainer`, and `verbose=False` in place of `disable_tensorboard_prompt=True`. `trainer` is now a required argument.
* **`LC2ST` and `LC2ST_NF` no longer take `thetas`, and their `get_scores()` and `get_statistics_under_null_hypothesis()` no longer take `return_probs`** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): both were deprecated in v0.27.0 ([#1727](https://github.com/sbi-dev/sbi/pull/1727)). Use `prior_samples`, and the `scores` and `probabilities` of the returned `LC2STScores`.
  * `verbosity` of `get_statistics_under_null_hypothesis()` can only be passed by keyword now.
  * The `LC2ST_NF` methods no longer take arbitrary keyword arguments. They take `theta_o` for compatibility with `LC2ST` and ignore it, as before.
  * `num_trials_null` below 1 raises a `ValueError`. Before, it reported a p-value of 1.
* **Posteriors no longer take `x_shape`** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): it had no effect and warned since v0.23.0. Remove it from the call.
  * In `DirectPosterior`, `FilteredDirectPosterior`, `MCMCPosterior` and `VIPosterior`, the arguments that followed it (`enable_transform`, `filter_type`, `filter_size`, `target_accept`, `parameters` and the later `VIPosterior` arguments) can only be passed by keyword now.
* **`potential.x_o = ...` no longer works** ([#1989](https://github.com/sbi-dev/sbi/pull/1989)): the setter is removed. Use `potential.bind(x_o)`.
* **NPE-A no longer accepts an arbitrary object with `get_mog_params()` as a proposal** ([#2103](https://github.com/sbi-dev/sbi/pull/2103) by @janfb). Use an `NPE_A_Posterior` or a `MultivariateNormal`.

#### Changed results and behaviour

* **`DirectPosterior.sample()` returns the requested `sample_shape`** ([#2019](https://github.com/sbi-dev/sbi/pull/2019) by @janfb): NPE posteriors flattened a multidimensional `sample_shape`, so `sample((2, 3))` gave shape `(6, D)` instead of `(2, 3, D)`, unlike all other posteriors. With the default `sample_shape=()`, `sample()` now returns shape `(D,)` instead of `(1, D)`, and `sample_batched((), x)` returns `(B, D)` instead of `(1, B, D)`. Code that indexes `samples[0]` after `posterior.sample()` must drop the index, or pass `sample_shape=(1,)`.
* **Posteriors check the shape of `x` and combine several observations as iid trials** ([#2140](https://github.com/sbi-dev/sbi/pull/2140) by @janfb): posteriors raise a `ValueError` that names both shapes when `x` does not match the estimator's observation shape, also in `set_default_x()`. `x` of shape `(num_observations, *event_shape)` holds several observations, and one observation without a batch dimension stays one observation; before, NPE counted a set of 5 trials for a permutation-invariant embedding net as 5 observations. MCMC, rejection, importance, VI and vector field posteriors combine several observations as iid trials; importance, rejection and VI raised an AssertionError before.
  * NPE `potential(theta, x)` with as many theta as observations now returns iid values with a warning, instead of (theta, x) pairs. Use `log_prob_batched()` for pairs.
  * An ensemble raises when its posteriors have different default `x`, and an ensemble of NPE or vector field posteriors raises for several observations in `potential()`, `log_prob()` and joint `map()`. `EnsemblePotential.allow_iid_x()` is removed.
* **Posteriors check the width of theta** ([#2194](https://github.com/sbi-dev/sbi/pull/2194) by @Ashwini8686): `log_prob()` and `potential()` of every posterior raise a clear error when theta does not have one value per prior parameter; before, a theta that was too narrow could be broadcast without an error. A single observation now pairs with every theta in the non-iid NLE and NRE potentials, as it already did for NPE.
* **Amortized VI `sample()` and `log_prob()` take one observation** ([#2193](https://github.com/sbi-dev/sbi/pull/2193) by @BHARATH0153): after `train_amortized()`, `sample(x=batch)` returned one posterior per observation and `log_prob()` paired theta with x row by row. Both now raise for several observations, like `DirectPosterior`. Use `sample_batched()` for one posterior per observation and the new `log_prob_batched()`.
  * `EnsemblePosterior` checks `x` against every component before it draws, so an incompatible `x` raises every time instead of depending on which components were drawn.
* **Amortized VI raises for objectives other than `"rKL"`** ([#2074](https://github.com/sbi-dev/sbi/pull/2074) by @BHARATH0153): `VIPosterior.train_amortized()` silently trained the reverse KL for `vi_method="fKL"`, `"IW"` or `"alpha"`. It now raises a `NotImplementedError`. Single-observation `train()` keeps all four objectives.
* **Multi-round NPE-A trains one Gaussian per round and needs `train(final_round=...)`** ([#2110](https://github.com/sbi-dev/sbi/pull/2110) by @janfb): since v0.26.0, every NPE-A round trained a mixture of Gaussians, so from round 2 on the proposal correction divided by a mixture and gave wrong posteriors or a "not positive definite" error. As in Papamakarios & Murray (2016), every round but the last now trains one Gaussian, and the final round copies it into `num_components` components. Mark the last round in your loop with `train(final_round=(r == num_rounds - 1))`. Single-round NPE-A is unchanged, because the first round is final by default.
  * `append_simulations()` rejects a mixture proposal, such as a final-round posterior, so a multi-round loop that does not pass `final_round` now raises in round 2.
  * NPE-A posteriors saved by sbi 0.26 or 0.27 with a mixture proposal no longer load.
* **The conditioned MNLE potential includes the prior** ([#2084](https://github.com/sbi-dev/sbi/pull/2084) by @janfb): `condition_on_theta()` of the likelihood potential returned the log-likelihood without the prior, so MCMC sampled the remaining parameters under a flat prior. It now adds the marginal of the potential's prior for those parameters, taken from a `BoxUniform` or from the components of a list of priors. Other priors raise an error; pass the new `prior` argument.
  * Code that already added `prior.log_prob(theta)` to the conditioned potential by hand now adds the prior twice: remove that line.
* **Guided and iid sampling of vector field posteriors gives different samples** ([#2111](https://github.com/sbi-dev/sbi/pull/2111) by @janfb): guidance now uses the score instead of the velocity of FMPE, and iid methods combine the observations before guidance applies. FMPE and Simformer flow matching use the corrected score and diffusion (a factor 1 + `noise_scale`), and all their SDE functions clamp time at `effective_t_max` (0.99), also `score` and `std_fn`. The `gauss` iid method now keeps its combined precision positive definite by default, as `auto_gauss` and `jac_gauss` do. `prior_guide` takes one backward pass per parameter dimension and sampling step, for the Jacobian of the score.
* **`sample()` raises for ODE sampling with iid data or guidance** ([#2111](https://github.com/sbi-dev/sbi/pull/2111) by @janfb): the ODE sampler cannot use them and ignored them before. Build the posterior with `sample_with="sde"`.
* **`simulate_for_sbi` runs on `simulate_from_theta`** ([#1738](https://github.com/sbi-dev/sbi/pull/1738) by @bmalezieux): with `num_workers > 1` the simulator receives CPU tensors instead of numpy arrays, so a simulator that calls numpy-only methods such as `theta.astype` must convert with `np.asarray(theta.cpu())`. A seed gives the same `theta` as before but another `x`. `x` is always float32 on the device of `theta`, of shape `(N, 1)` for one number per simulation.
  * `simulate_for_sbi` now raises for a batched simulator that does not return one output per parameter set (before, `x` silently had fewer rows than `theta`), for a proposal over a scalar such as `Normal(0., 1.)` (use event shape `(1,)`), for outputs that are not real numbers of one shape, and for `num_workers=0` or `None`. It takes a new last argument `simulator_is_batched` (default `True`).
* **A prior that returns numpy arrays passes numpy arrays to the simulator** ([#2224](https://github.com/sbi-dev/sbi/pull/2224) by @BHARATH0153): since sbi 0.23, `process_simulator` and `infer` passed a torch tensor to the simulator also for such a prior, so a simulator that needs numpy arrays, for example one compiled with numba, failed. A simulator that uses torch operations on its input now fails with such a prior: convert the input with `torch.as_tensor(theta)` in the simulator, or let the prior return tensors.
* **`sample_batched()` and `log_prob_batched()` raise for NaN or Inf in `x`** ([#1988](https://github.com/sbi-dev/sbi/pull/1988) by @janfb), unless the embedding net accepts NaN padding. Before, they computed on it without an error.
* **The `log_prob()` normalizer of NPE always stops, and FMPE and NPSE get one** ([#2239](https://github.com/sbi-dev/sbi/pull/2239) by @janfb, [#2015](https://github.com/sbi-dev/sbi/pull/2015) by @janfb, [#2216](https://github.com/sbi-dev/sbi/pull/2216) by @BHARATH0153): `leakage_correction()` of `DirectPosterior` and `VectorFieldPosterior` share one estimator. For each observation it draws until `num_rejection_samples` draws lie inside the prior support or `max_num_draws` draws are made (new; by default the larger of `num_rejection_samples` and 1_000_000 for NPE, or 10_000 for FMPE and NPSE). Before, NPE could draw forever. The batched NPE normalizer draws at most `rejection_sampling_batch_size` samples at once over all observations, instead of per observation, so many observations no longer run out of memory.
  * `VectorFieldPosterior.log_prob()` is now normalized for bounded priors. FMPE and NPSE set the density to zero outside the prior support but did not account for the mass lost there, so `log_prob()` was too low, e.g. by 16% of the mass near the edge of a `BoxUniform`. It takes the same `norm_posterior` argument as `DirectPosterior`. The correction samples the ODE once per `x`, so `log_prob()` with a bounded prior is slower. For iid `x`, `log_prob()` is unnormalized and warns.
  * Without any draw inside the prior support, `leakage_correction()` returns 0 with a warning, and `log_prob()` returns NaN for theta inside the prior support, per observation.
  * `RestrictedPrior.log_prob()` stops the same way: `prior_acceptance()` takes `max_num_draws`, by default the larger of `num_rejection_samples` and 1_000_000. Without any accepted draw, `log_prob()` is NaN inside the restriction, with a warning. Before, it could draw forever.
  * Rejection sampling raises once an observation has no accepted draw after max(100 * `max_sampling_batch_size`, 1_000_000) draws, and the error lists your options. Before, without `max_sampling_time` it could loop forever.
  * `accept_reject_sample()` no longer takes `sample_for_correction_factor`.
* **`RestrictedPrior` uses the device of its prior, and its `device` argument is deprecated** ([#2234](https://github.com/sbi-dev/sbi/pull/2234) by @janfb): `RestrictedPrior.to()` now also moves a restricted prior built on `get_density_thresholder(posterior)`, the truncated-proposal (TSNPE) recipe; before, sampling after the move failed with a device mismatch. The restricted prior returns samples on its prior's device, and moves only with `.to(device)`. Passing `device=` warns with a FutureWarning and has no effect; it goes in v0.29.0.
  * `get_density_thresholder` returns a `DensityThresholder` instead of a function. It moves with `to()` and can be pickled.
  * `get_density_thresholder` now also accepts parameters whose log-prob equals the threshold (`>=`, was `>`), so a flat density such as `BoxUniform` keeps its samples, and it never accepts a zero density. For a 1D distribution whose `log_prob` returns shape `(N, 1)`, it now thresholds at the requested quantile; before, it accepted between 27% and 76% at `quantile=0.1`. It raises for a `quantile` outside [0, 1), for a batched distribution and for a distribution that gives none of its own samples a positive density.
* **`RestrictedPrior.log_prob()` follows the caller's grad mode** ([#2298](https://github.com/sbi-dev/sbi/pull/2298) by @dgedon): it turned gradients off by default. With a `RestrictedPrior` as the prior, VI, the FNPE iid score and sensitivity analysis therefore did not get the prior's gradient inside the restriction; MAP and HMC/NUTS were only mildly affected. `track_gradients` now defaults to the caller's grad mode, as for a torch distribution, so these results change. The `accept_reject_fn` always runs without gradients.
  * With grad mode on and a `theta` that requires a gradient, `log_prob()` returns a tensor with a graph. Pass `track_gradients=False` for the old behavior.
* **Potentials follow the caller's grad mode** ([#2127](https://github.com/sbi-dev/sbi/pull/2127) by @janfb): `track_gradients` of all potentials now defaults to `None`, which keeps the grad mode of the caller. Before, it defaulted to `True`, so a potential built an autograd graph also inside `torch.no_grad()`, and MCMC init, importance sampling, rejection sampling, the VI quality check and `map()` used far more memory than needed. Code that calls a potential inside `torch.no_grad()` and needs its gradient must now pass `track_gradients=True`.
  * A custom potential that computes its value with `torch.autograd.grad()` now raises in importance and rejection sampling. Wrap that derivative in `torch.enable_grad()`.
  * `map()` now also works inside `torch.no_grad()`, and for FMPE and NPSE posteriors built with `sample_with="mcmc"`, `"importance"` or `"rejection"`, which raised before.

#### Changed networks

These changes alter networks built with this version. Networks saved with `save()` or pickled whole keep their old layers unless noted.

* **Zuko flows get two hidden layers for an int `hidden_features`** ([#2115](https://github.com/sbi-dev/sbi/pull/2115) by @janfb): sbi passed an int width to zuko as one hidden layer per transform, so at the defaults each transform's network had five hidden layers instead of two. An int now gives two hidden layers of that width, zuko's own default; a list still sets the hidden-layer widths directly. The default networks of the `zuko_*` density estimators, the zuko marginal flows and the VI flows are smaller as a result. sbi's own `maf` and `nsf` do not change.
  * A state dict saved from such a zuko flow before this change does not load into a flow built after it. To rebuild the old network, pass `hidden_features=[w] * num_transforms`, for example `[50] * 5` at the defaults.
* **Unconditional zuko flows z-score their input before the flow transforms** ([#2105](https://github.com/sbi-dev/sbi/pull/2105) by @aniketpandey05): the z-score ran after the transforms, so the flows saw raw data. For data far from 0 or at a small scale, an NSF stayed at the Gaussian of the z-score with zero gradients, and MAF trained on badly scaled inputs. This affects `MarginalTrainer`, `marginal_nn` and `VIPosterior` with a user-given `theta_transform`.
  * A flow saved with `state_dict()` before this change does not load correctly into one built after it. Retrain it.
  * `marginal_nn` now passes `num_bins` on to the spline flows, no longer takes `num_components`, and raises for a setting the chosen model does not use.
* **Marginal NSF and NCSF flows use the `num_bins` you set** ([#1975](https://github.com/sbi-dev/sbi/pull/1975) by @satwiksps): the number of bins never reached the flow, so they always used zuko's 8 bins, also with `marginal_nn(num_bins=...)`. They now use 10 bins by default, as the conditional flows do, so a default `MarginalTrainer()` builds a different network. Pass `MarginalNSFConfig(bins=8)` for the old number of bins.
* **Embedding nets end in a linear layer** ([#2118](https://github.com/sbi-dev/sbi/pull/2118) by @janfb): `FCEmbedding` applied its activation after the output layer, so embeddings were never negative and output units that were zero for every input never recovered. `CNNEmbedding`, `PermutationInvariantEmbedding` and the default combined embedding of MNLE and MNPE had the same final ReLU. They now end in the linear layer.
  * A state dict saved before this change still loads but computes different outputs; with a trainable activation such as PReLU it fails to load. Retrain the network.
* **`PermutationInvariantEmbedding` passes log(1 + N) instead of the trial count N** ([#2113](https://github.com/sbi-dev/sbi/pull/2113) by @janfb): the embedding appended the raw number of real trials N to the aggregated trial embedding before its fully connected net. With 100 trials, that input was about 100 next to inputs of order 1, which scales badly when the number of trials varies. It now appends log(1 + N), which is 0 for an observation without real trials.
  * A network trained before this change gives different outputs after it, also when it was saved with `save()` or pickled whole, because the forward pass changed. Retrain it.
* **Structured z-scoring uses the std over all values** ([#2240](https://github.com/sbi-dev/sbi/pull/2240) by @janfb, [#2171](https://github.com/sbi-dev/sbi/pull/2171) by @G26karthik) instead of the mean of per-simulation stds, so z-scored inputs have variance one. Before, it was NaN for single-channel images of shape `(N, 1, H, W)`. Only newly built networks change.
* **z-scoring leaves constant features unscaled** ([#2240](https://github.com/sbi-dev/sbi/pull/2240) by @janfb): features that are constant, also up to rounding, get std one instead of `min_std`, which gave inputs up to 1e11. FMPE and NPSE keep the near-zero spread of a constant parameter, since their Gaussian baseline uses it. The `min_std` of `standardizing_net` drops from 1e-7 to 1e-14, as in the other z-scoring paths. Only newly built networks change.
* **z-scoring keeps float32 precision for data with a large mean and a small spread** ([#2246](https://github.com/sbi-dev/sbi/pull/2246) by @janfb): flows z-score as `(x - mean) / std`, and the std is computed from centred values. sbi warns when the std is below about 1e-5 of the mean.
  * Flows saved with this version do not load into older sbi. Flows saved with older sbi still load; their outputs change only for data that trigger the warning.
* **The NPSE loss averages over parameter dimensions** ([#2083](https://github.com/sbi-dev/sbi/pull/2083) by @BHARATH0153): it summed over them, so with many parameters the default gradient clipping (`clip_max_norm=5.0`) bound on almost every step. NPSE now reduces with a mean, like flow matching, which changes training and the reported loss values (by a factor of the number of parameters).

#### Changed diagnostics and metrics

* **`check_tarp` returns a p-value that tests calibration, and needs `num_tarp_samples` for it** ([#2156](https://github.com/sbi-dev/sbi/pull/2156) by @janfb): the KS p-value compared the ECP curve with the alpha grid, so it almost never fell below 0.05, even for posteriors twice too wide or too narrow. It now tests the TARP coverage values against U(0, 1). Pass `num_tarp_samples`, the number of simulations used by `run_tarp`; without it, `check_tarp` warns and returns NaN for the p-value.
  * TARP coverage values are now uniform for a calibrated posterior, `run_tarp` uses one bin per simulation by default, and the default reference points span thetas and posterior samples. Results of `run_tarp` and the ATC change.
* **`wasserstein_2_squared` and ABC's `Distance("wasserstein")` converge by default, and `epsilon` becomes `relative_epsilon`** ([#2078](https://github.com/sbi-dev/sbi/pull/2078) by @G26karthik): with the default settings they returned unconverged values without a warning, e.g. 0.689 instead of 2.104. The regularization is now relative to the mean cost of each pair of point sets (`relative_epsilon=1e-2`), and a run that does not converge within `max_iter` warns. Rename `epsilon` to `relative_epsilon` in `wasserstein_2_squared`, `wasserstein_distance` and `regularized_ot_dual`; their options are keyword-only.
  * `Distance` checks `distance_kwargs` when it is created, so an old `epsilon`, or any keyword argument for `"l1"`, `"l2"` or `"mse"`, raises a `TypeError` before ABC runs a simulation.
* **`sbi.utils.metrics.l1` is the sum of absolute differences** ([#1998](https://github.com/sbi-dev/sbi/pull/1998) by @SahilKumar75): it returned their mean, so the L1 distance was divided by the number of features. ABC with `distance="l1"` and a fixed `eps` accepts fewer simulations; scale `eps` by the number of features of `x` for the old behaviour. ABC with a `quantile` gives the same results as before.
* **`c2st` subsamples unequal sample counts and accepts integer samples** ([#2263](https://github.com/sbi-dev/sbi/pull/2263) by @janfb): with unequal counts, the classifier favoured the larger set, so two identical point masses with 100 and 1000 samples scored 0.91 instead of 0.5. `c2st` now randomly subsamples the larger set to the size of the smaller one, seeded by `seed`, and warns when one set is more than twice the size of the other. Calls with equal counts give the same scores as before. Integer samples, e.g. Categorical draws, no longer crash in the default z-scoring.

### ⚠️ Deprecations

* **`set_x()` and passing `x_o` to a potential warn, and go in v0.29.0** ([#1989](https://github.com/sbi-dev/sbi/pull/1989), [#2248](https://github.com/sbi-dev/sbi/pull/2248) by @janfb): use `potential.bind(x_o)`. The potential classes and the `*_estimator_based_potential` functions warn with a FutureWarning when `x_o` is passed, also as `None`. Build the potential without `x_o`, pass the arguments after `prior` by keyword, and bind the observation. In v0.29.0, a positional argument in that place fails instead of shifting into `enable_transform` or `device`.
  * A posterior without a default `x` that falls back to the `x` bound to its potential warns that v0.29.0 removes this fallback. Call `posterior.set_default_x(x_o)` or pass `x`.
* **The old `build_posterior` arguments warn whenever they are passed, and go in v0.29.0** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): `mcmc_method` and `vi_method` warned only when they differed from their defaults, so code that passed the default explicitly never saw a warning. They now default to `None` and warn whenever they are set, like `mcmc_parameters`, `vi_parameters` and the other `*_parameters` arguments, which are deprecated since v0.25.0 ([#1627](https://github.com/sbi-dev/sbi/pull/1627)). Pass `posterior_parameters`, e.g. `MCMCPosteriorParameters(method="nuts_pyro")`, instead. A call without these arguments builds the same posterior as before and does not warn.
* **`MCMCPosterior.log_prob()` and `RejectionPosterior.log_prob()` warn with a FutureWarning and go in v0.29.0** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): these posteriors can only evaluate the log-probability up to a normalizing constant, and `log_prob()` warned since v0.18.0, as a `UserWarning` without a removal version. Use `.potential(theta, x)`, which returns the same values. sbi's own samplers, conditional-density tools and `get_density_thresholder()` already use the potential, so they do not warn.
* **The trainers' `logging_level` warns and goes in v0.29.0** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): it has had no effect since 2020. Set the level of sbi's loggers instead, e.g. `logging.getLogger("sbi").setLevel("INFO")`.
* **`ConditionalEstimatorBuilder` is renamed `ConditionalEstimatorBuildFn`** ([#1957](https://github.com/sbi-dev/sbi/pull/1957), [#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): the protocol for a custom function that builds a network from the first batch of `(theta, x)`. Importing the old name warns with a FutureWarning and goes in v0.29.0.
* **A `ZukoFlowType` as `density_estimator` of `MarginalTrainer` goes in v0.29.0, a string in v0.30.0** ([#1975](https://github.com/sbi-dev/sbi/pull/1975), [#2249](https://github.com/sbi-dev/sbi/pull/2249)): use a marginal config, e.g. `MarginalNSFConfig()`.
* **Passing a string as `density_estimator`, `classifier` or `vf_estimator` goes in v0.30.0** ([#1957](https://github.com/sbi-dev/sbi/pull/1957), [#1921](https://github.com/sbi-dev/sbi/pull/1921), [#2249](https://github.com/sbi-dev/sbi/pull/2249)): use a per-model config, e.g. `MAFConfig()`, `ResNetClassifierConfig()` or `FlowMatchingConfig()`.
* **Old-style `pairplot` and `marginal_plot` keyword arguments warn visibly and go in v0.29.0** ([#2160](https://github.com/sbi-dev/sbi/pull/2160) by @dgedon): passing e.g. `legend=True` sends the call to the pre-v0.23 implementation, whose DeprecationWarning Python hid by default and which ignores newer arguments such as `diag_kwargs`. It now raises a FutureWarning at your line that names the keys, where they go and which arguments the call ignores. `pairplot_dep`, `marginal_plot_dep`, `PlotOffDiagOptions` and `pairplot(offdiag=...)` warn the same way. Pass these options in `fig_kwargs`.
* **The per-call `effective_t_max` argument of the flow matching SDE functions goes in v0.29.0** ([#2111](https://github.com/sbi-dev/sbi/pull/2111) by @janfb): `drift_fn`, `diffusion_fn` and `mean_t_fn` warn when it is passed. Set the attribute `effective_t_max` of the estimator instead, which all SDE functions use.
* **`unbiased=True` of alpha VI warns and goes in v0.30.0** ([#2207](https://github.com/sbi-dev/sbi/pull/2207) by @janfb): its gradient is the biased one, scaled by a factor that overflows or underflows for unnormalized potentials. Use `unbiased=False`.

### ⭐ New Features

* **Heun predictor for diffusion sampling** ([#2082](https://github.com/sbi-dev/sbi/pull/2082) by @BHARATH0153): `sample(predictor="heun")` on vector field posteriors (FMPE, NPSE) integrates the probability flow ODE with Heun's second-order method (Karras et al., 2022). FMPE samples with the ODE solver by default and then ignores `predictor`; build its posterior with `sample_with="sde"` to use Heun. It costs two network evaluations per step; at equal evaluations it is less accurate than `euler_maruyama` with a small `eta` at low budgets and more accurate from about 50 to 100 evaluations on, depending on the SDE. `euler_maruyama` stays the default.
* **`LabeledSamples` carries plot labels and limits with the samples** ([#2016](https://github.com/sbi-dev/sbi/pull/2016) by @BHARATH0153): `from sbi.analysis import LabeledSamples` bundles samples with `dim_labels`, `limits`, `ticks` and a `name`. `pairplot` and `marginal_plot` take it in place of raw samples (also mixed in a list) and use its metadata; arguments you pass still take precedence. With `fig_kwargs={"legend": True}`, `name` labels the sample set.
* **`sbc_rank_plot(plot_type="cdf-diff")`** ([#1951](https://github.com/sbi-dev/sbi/pull/1951) by @BHARATH0153, [#2173](https://github.com/sbi-dev/sbi/pull/2173) by @janfb): the new plot type shows the empirical CDF of the ranks minus the uniform CDF, with the region expected under uniformity, which makes miscalibration easier to see. For `"cdf"` and `"cdf-diff"`, the default `num_bins` is now `num_sbc_runs // 10` instead of `// 20`, so the CDFs are less step-like. An unknown `plot_type` raises a `ValueError` instead of an `AssertionError`.
* **`summary["converged"]` records whether training converged** ([#2018](https://github.com/sbi-dev/sbi/pull/2018) by @CaptainAni187): one entry per `train()` call, `True` when the validation loss stopped improving for `stop_after_epochs` epochs, `False` when `max_num_epochs` ran out first.
* **`TQDM_DISABLE=1` turns off all of sbi's progress output** ([#2164](https://github.com/sbi-dev/sbi/pull/2164) by @dgedon), including the bars of the Pyro and PyMC samplers and the epoch counter of training. Progress lines end with a newline, so the last epoch count stays visible and the "converged" message starts on its own line. sbi logs through its own module loggers instead of the root logger, so a `logging.basicConfig()` call after an sbi warning keeps working.
* **Sampling progress bars share one description** ([#2023](https://github.com/sbi-dev/sbi/pull/2023) by @janfb): rejection, SIR, diffusion and MCMC sampling show the number of samples, the number of observations for batched sampling and the method in brackets, e.g. `Drawing 1000 samples [slice_np, 20 chains, 4 workers]`. `slice_np` with one worker shows one summary bar instead of two bars per chain.
* **`NPE_PFN.build_posterior` picks the posterior from a typed `posterior_parameters`** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): like the other trainers, `DirectPosteriorParameters()` builds a `DirectPosterior`, and `RejectionPosteriorParameters()` or `ImportanceSamplingPosteriorParameters()` build those posteriors. Before, `sample_with` decided, so with its default `"filtered_direct"` these parameters gave a `FilteredDirectPosterior`. A type that `NPE_PFN` does not support, e.g. `MCMCPosteriorParameters`, raises a `TypeError` that lists the supported ones.
* **`EnsemblePosterior.map()` takes `force_update`** ([#2123](https://github.com/sbi-dev/sbi/pull/2123) by @BHARATH0153), and `map(individually=True)` no longer fails.

### 🐛 Bug Fixes

#### Inference and posteriors

* **Posteriors of NPE, FMPE and NPSE trained without a prior** ([#2308](https://github.com/sbi-dev/sbi/pull/2308) by @janfb): without a prior, these methods use an improper flat prior built from the simulated parameters. It now has one entry per parameter, also when loaded from a posterior saved with sbi 0.25 to 0.27, so the new check of the parameter shape ([#2194](https://github.com/sbi-dev/sbi/pull/2194)) accepts such posteriors. A parameter that is constant in all simulations no longer fails `build_posterior()`, and `NPE_PFN().build_posterior()` builds its default posterior without a prior.
  * `build_posterior()` warns when it falls back to the improper prior: its samples are not restricted to the bounds of the prior you simulated from, and its `log_prob()` is not corrected for leakage. Pass the prior at initialization or to `build_posterior(prior=prior)` to avoid both.
  * MCMC, VI, rejection and importance sampling raise at `build_posterior()` without a real prior, also when `posterior_parameters` selects them. Before, `posterior_parameters=MCMCPosteriorParameters()` got through and failed at `sample()`.
  * FMPE and NPSE raise for several iid observations and for classifier-free guidance without a real prior. Before, iid results could be wrong, and guidance failed at sampling with an unclear error.
* **NPE-A posteriors apply the proposal correction in all methods** ([#2035](https://github.com/sbi-dev/sbi/pull/2035), [#2045](https://github.com/sbi-dev/sbi/pull/2045) by @janfb): from round 2 on, `sample_batched()`, `log_prob_batched()`, `map()`, `potential()` and `ConditionedMDN` used the uncorrected network, so they disagreed with `sample()` and `log_prob()`, and `.to(device)` left the correction on the old device. With `z_score_theta="transform_to_unconstrained"`, first-round NPE-A gave wrong samples and log-probs, and multi-round NPE-A with a uniform prior returned a biased posterior; the latter now raises a `NotImplementedError`, as for a Gaussian prior.
  * From round 2 on, `posterior.posterior_estimator` is a `ProposalCorrectedMDN`; the raw MDN is `posterior.posterior_estimator.net`. Round-2 NPE-A posteriors pickled with v0.27 load and stay corrected.
* **Multi-round NPE-A and NPE-C with an MDN map the prior and proposal into the network's z-scored space** ([#2103](https://github.com/sbi-dev/sbi/pull/2103) by @janfb): NPE-C with `retrain_from_scratch=True` gave wrong posteriors, because the prior and proposal stayed in the old network's z-scored space. NPE-A used Gaussian and MoG proposals without z-scoring them, used an earlier posterior's MoG in that posterior's space, and raised a TypeError from round 2 on with a prior wrapped by `process_prior`.
* **Multi-round NPE-C with an MDN uses the full Gaussian prior** ([#2081](https://github.com/sbi-dev/sbi/pull/2081) by @aniketpandey05): its closed-form loss z-scored a Gaussian prior with only its diagonal, and used the std where the variance belongs, so posteriors with a correlated or non-unit-scale Gaussian prior were biased from round 2 on. It now maps the full covariance. Component pairs with infinite mass in this loss get zero weight instead of crashing the first round-2 batch, and NPE-C warns after training if such pairs remain.
* **`NPE_B` with chunked appends, `proposal=None` and high-dimensional parameters** ([#2200](https://github.com/sbi-dev/sbi/pull/2200) by @aniketpandey05): a round appended in several `append_simulations` calls raised an `IndexError`, the documented `proposal=None` in round 1 raised an `AttributeError`, and the importance weights underflowed to a NaN loss for high-dimensional parameters. The proposal mixture now has one component per append, weighted by its number of samples.
  * For all trainers, `train(resume_training=True)` raises a `ValueError` when the training data changed since the last `train()` call. Before, it reused a training/validation split that no longer fit the data.
* **`posterior.to(device)` keeps the posterior's state and returns it** ([#2104](https://github.com/sbi-dev/sbi/pull/2104) by @janfb): `to()` rebuilt the posterior and lost the default x, the cached MAP, a user transform and the vector field iid settings. With a plain torch prior such as `MultivariateNormal` it raised, and a VI posterior could not sample after a move to the GPU. `to()` now moves the posterior in place and returns it. `restrict_prior()` works on the GPU, puts a passed classifier in evaluation mode and honours `reweigh_factor`.
* **Posteriors loaded with `torch.load(..., map_location=...)` work on the new device** ([#1972](https://github.com/sbi-dev/sbi/pull/1972) by @BHARATH0153): a posterior saved on a GPU and loaded with `map_location="cpu"` kept its old device in its potential, prior and stored observation, so sampling or `log_prob()` after loading failed with a device mismatch.
* **Direct posteriors accept an explicit `x` and `theta` on another device** ([#2033](https://github.com/sbi-dev/sbi/pull/2033) by @janfb, [#2057](https://github.com/sbi-dev/sbi/pull/2057) by @YashDoesCode): with the posterior on a GPU and `x` or `theta` on the CPU, `log_prob()`, `sample()`, `log_prob_batched()` and `sample_batched()` raised a device error. Both now move to the posterior's device. Repeated `log_prob(theta, x=x_o)` calls with the same explicit `x` reuse the leakage correction factor instead of estimating it again.
* **Posteriors use the `max_sampling_batch_size` given to their constructor** ([#2077](https://github.com/sbi-dev/sbi/pull/2077) by @mayuriphad): `DirectPosterior.sample()` and `sample_batched()`, `ImportanceSamplingPosterior.sample()` and the `VectorFieldPosterior` sampling methods ignored it and used 10_000 unless it was passed again to each call.
* **`set_default_x()` resets the saved leakage correction** ([#2015](https://github.com/sbi-dev/sbi/pull/2015) by @janfb): `DirectPosterior` and `NPE_A_Posterior` kept the factor of the previous default `x`, so `log_prob()` after changing the default `x` was off.
* **`ImportanceSamplingPosterior.log_prob()` uses the right normalization for each x** ([#2107](https://github.com/sbi-dev/sbi/pull/2107) by @aniketpandey05): the estimate of the normalizing constant stayed at the first default x after `set_default_x()`, underflowed to 0 for sharp potentials such as many iid trials (so `log_prob()` returned inf), and `estimate_normalization_constant(x)` used the x of the previous call. It is now estimated in log space and cached per x and number of samples.
* **`map()` returns the right estimate when no optimization step improves on the best initialization** ([#2072](https://github.com/sbi-dev/sbi/pull/2072) by @BHARATH0153): the transform to unconstrained space was then undone twice, so `map()` returned a wrong point. Rejection sampling with `return_partial_on_timeout=True` also returns samples in the same shape as a complete run.
* **`map()` lists the `init_method` options each posterior supports** ([#2106](https://github.com/sbi-dev/sbi/pull/2106) by @SahilKumar75): the docstrings offered `init_method="prior"`, which raised an empty ValueError. An unknown option now lists the valid ones; to start from the prior, pass prior samples as a tensor. `ImportanceSamplingPosterior(method="importance").map()` no longer crashes, and amortized VI starts its MAP from q(theta|x).
* **1-D priors with batch shape (1,) give one log prob per sample** ([#2116](https://github.com/sbi-dev/sbi/pull/2116) by @janfb): a prior such as `Normal(zeros(1), ones(1))` returns log probs of shape (N, 1), which broadcast to an (N, N) table when sbi added them to per-sample terms: wrong values without an error, huge tensors, or a crash. All potentials, rejection sampling, the NPE-B loss and SMCABC now use one value per sample.
* **Rejection sampling with a `DirectPosterior` or `VIPosterior` proposal finds the right envelope** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): the search for the largest ratio of potential to proposal got no gradient from these proposals, so it ignored them, set the envelope too low and returned biased samples. With a proposal that is narrower than the posterior, rejection sampling can now fail or become very slow instead.
* **Clear errors in importance sampling and SIR** ([#2223](https://github.com/sbi-dev/sbi/pull/2223) by @patelshivani2283-lab): a proposal or potential that returns more than one log-probability per sample, e.g. a `Normal(zeros(D), ones(D))` without `Independent(..., 1)`, raised an opaque reshape error; it now raises a `ValueError` that says to wrap it in `Independent`. Zero-sample requests raise a `ValueError`.
* **`sample((0,))` returns an empty tensor** ([#2216](https://github.com/sbi-dev/sbi/pull/2216) by @BHARATH0153) from `DirectPosterior`, `VectorFieldPosterior`, `RejectionPosterior` and `RestrictedPrior`, and an empty batch of `x` raises a `ValueError` in every posterior.
* **`EnsemblePosterior` uses new weights, works on the GPU and returns samples in random order** ([#2094](https://github.com/sbi-dev/sbi/pull/2094) by @AryanRG, [#2129](https://github.com/sbi-dev/sbi/pull/2129) by @aniketpandey05): setting `ensemble.weights` left `potential()`, `log_prob()` and `map()` on the old mixture, and these methods failed on a GPU with a device mismatch. `sample()` returned its samples sorted by component, so any slice, e.g. each row of a multi-dimensional `sample_shape`, came from a biased mix of the components. Ensembles now raise for partial samples, e.g. with `return_partial_on_timeout=True`.
* **`MCMCPosterior.set_mcmc_method()` changes the sampler, and serial `slice_np` thins once** ([#2158](https://github.com/sbi-dev/sbi/pull/2158) by @dgedon): `mcmc_method` raised and `set_mcmc_method()` changed the reported method but not the sampler. Serial `slice_np` with `thin > 1` thinned twice, costing `thin` times more evaluations; seeded results change. With several conditions, `sample_and_log_prob()` of `maf`, `nsf` and `made` filed half of the samples and log probs under the wrong condition.
* **MCMC `sample_batched()` with `init_strategy="latest_sample"` continues each observation's own chains** ([#2233](https://github.com/sbi-dev/sbi/pull/2233) by @aniketpandey05): every observation restarted from the stored chains of the first observation. A call for another number of observations than the last run, `sample()` included, now raises a `ValueError` instead of mixing chains. The stored chain end points no longer keep the whole trace in memory and in pickled posteriors.
* **`RestrictedPrior` with `sample_with="sir"` respects the restriction and the prior** ([#2101](https://github.com/sbi-dev/sbi/pull/2101) by @shivansh023023): it passed the 0/1 accept decision as a log density, so rejected samples kept a large weight and leaked outside the restriction, and the prior density was missing. Samples now follow the prior inside the restriction. Sampling importance resampling raises a RuntimeError instead of looping forever when 100_000 candidates give no sample, and `init_strategy="sir"` works on the GPU.
* **NPE-PFN sampling works with tabpfn 9.1** ([#2051](https://github.com/sbi-dev/sbi/pull/2051) by @janfb): tabpfn 9.1 keeps samples on the device and in the dtype of its model, so `NPE_PFN` sampling failed on GPUs and MPS and returned float64 samples on the CPU. Samples now come back on the CPU in the input dtype.

#### Variational inference

* **VI with `vi_method="IW"` trains the importance-weighted ELBO** ([#2067](https://github.com/sbi-dev/sbi/pull/2067) by @SahilKumar75): it silently trained the plain ELBO since v0.26. Switching `dreg` between `train()` calls now also changes the gradient estimator.
* **VI quality control retrains once, at your observation and settings** ([#2149](https://github.com/sbi-dev/sbi/pull/2149) by @janfb): when the check after `VIPosterior.train()` failed, the retry trained at the default observation with default settings and checked again, so it could return a posterior for the wrong observation or recurse until Python's limit. A failed check now warns and retrains from scratch once with your `x` and settings and a 10 times smaller learning rate; if it still fails, it warns that the posterior may be unreliable.
* **The PSIS check of VI fits the right tail** ([#2223](https://github.com/sbi-dev/sbi/pull/2223) by @patelshivani2283-lab): `VIPosterior.evaluate(quality_control_metric="psis")` fitted the Pareto tail to the weights instead of their excesses over the cutoff, so heavy tails scored as good. It now fits the excesses and raises a `QualityControlError` for too few finite weights or a failed fit.
* **Amortized VI works with bounded priors** ([#2139](https://github.com/sbi-dev/sbi/pull/2139) by @AndreIsraelAO): `VIPosterior.train_amortized()` stopped at iteration 0 with a prior such as `BoxUniform`, because the conditional flow sampled outside the prior support. The flow now works in unconstrained space and maps to the support, as single-x VI does. `VIPosterior.log_prob()` returns -inf outside the prior support in both modes.
  * The `state_dict` keys of the amortized flow gain a `_flow.` prefix, so a state dict saved before does not load. Pickled posteriors still load and run.
* **Importance-weighted and alpha VI train with a `RestrictedPrior` or a hard constraint** ([#2207](https://github.com/sbi-dev/sbi/pull/2207) by @janfb): with a potential that is -inf at some points inside the prior, the `"IW"` and `"alpha"` losses were NaN at every step, so they never trained. They now leave such particles out. A finite loss with NaN gradients rolls back instead of writing NaN into `q`, and `unbiased=True` applies the (1 - alpha) exponent once instead of twice.
* **Forward-KL VI and the VI convergence check with particles outside the support** ([#2172](https://github.com/sbi-dev/sbi/pull/2172) by @janfb): with `vi_method="fKL"`, a particle outside the support made the displayed loss NaN, and a non-finite loss of any VI method entered the loss statistics, which could stop training early. Such losses are now left out. Forward-KL VI no longer gives a NaN loss with many observations ([#2140](https://github.com/sbi-dev/sbi/pull/2140)).

#### Vector field methods

* **Guided and iid sampling of vector field posteriors** ([#2111](https://github.com/sbi-dev/sbi/pull/2111) by @janfb, [#2210](https://github.com/sbi-dev/sbi/pull/2210) by @Abhinav3499): iid data with guidance counted the guidance once per observation; `prior_guide` follows its paper for any SDE; interval guidance raises for invalid bounds; the positive definite guard of the iid methods no longer biases the score of well-posed problems, whatever the scale of the parameters, and keeps finite gradients; the denoising fallback for priors without a closed form works for priors of two or more dimensions.
* **iid sampling with `iid_method="auto_gauss"` and mixture priors** ([#2044](https://github.com/sbi-dev/sbi/pull/2044) by @BHARATH0153): `auto_gauss` estimated the posterior precision from the uncentred second moment, so it was biased for posteriors away from zero, and the denoised mixture prior of the `gauss` and `auto_gauss` corrections weighted its components wrongly. A `precision_est_budget` not larger than the number of parameters now raises a `ValueError`.
* **iid sampling and guidance with a uniform prior use the right noised prior** ([#2063](https://github.com/sbi-dev/sbi/pull/2063) by @YashDoesCode, [#2204](https://github.com/sbi-dev/sbi/pull/2204) by @mayuriphad, [#2201](https://github.com/sbi-dev/sbi/pull/2201) by @studentarijitpaul): the density of a uniform prior after the forward noise was wrongly normalized for a scale other than one and unstable for narrow intervals, and its moments were wrong by orders of magnitude when the prior box lay far in the tail of the data.
* **Gauss-corrected iid sampling no longer fails on a singular precision** ([#2098](https://github.com/sbi-dev/sbi/pull/2098) by @janfb): the `gauss`, `auto_gauss` and `jac_gauss` iid methods added a fixed nugget that float32 rounding could lose at small diffusion times, so sampling could fail on some CPUs. The nugget now scales with the matrix.
* **Diffusion sampling with `iid_method="fnpe"`** ([#2088](https://github.com/sbi-dev/sbi/pull/2088) by @janfb): `sample_batched()` started from initial noise shrunk as for iid observations, although its observations are independent, and a custom `prior_score_weight` raised `UnboundLocalError`. Sampling now raises when some observation has no finite sample, and for `fnpe` with many iid observations the error suggests `iid_method="auto_gauss"` or more steps.
* **The Langevin corrector scores at the samples' current time** ([#2170](https://github.com/sbi-dev/sbi/pull/2170) by @SahilKumar75): with `corrector="langevin"`, NPSE's predictor-corrector sampler evaluated the score at the next diffusion time, so each correction step used the wrong noise level and biased the samples. The VP and sub-VP noise scales now stay positive in float32 just above t = 0; before, a time grid ending at 1e-6 gave NaN samples.
* **Vector field network settings reach the network** ([#1985](https://github.com/sbi-dev/sbi/pull/1985) by @janfb): `mlp_ratio` had no effect on the `ada_mlp` network of FMPE and NPSE. `posterior_flow_nn` and `posterior_score_nn` advertised `time_emb_type="fourier"`, which crashed; the working value is `"random_fourier"`. Networks built with default settings do not change.
* **Vector field configs build with a BatchNorm embedding net** ([#2249](https://github.com/sbi-dev/sbi/pull/2249) by @janfb): the shape probe ran the embedding net on one observation in training mode, so a BatchNorm layer failed or counted the probe in its running statistics. The probe now runs in eval mode.
* **No more nested progress bars when a sampler draws from a posterior proposal** ([#1922](https://github.com/sbi-dev/sbi/pull/1922) by @BHARATH0153): rejection sampling, importance sampling and SIR showed a new progress bar for every batch they drew from their proposal, e.g. from the diffusion sampler of a vector field posterior.

#### Networks, priors and simulators

* **`ConditionedMDN` and `MoG.condition`** ([#2026](https://github.com/sbi-dev/sbi/pull/2026) by @BHARATH0153, [#2039](https://github.com/sbi-dev/sbi/pull/2039) by @janfb): `ConditionedMDN` normalized the conditioned mixture weights in probability space, which underflowed in float32 and raised `logits contains NaN or Inf values` for conditions far from the mixture means. Conditioning was also only exact when all free dimensions came before all fixed ones; otherwise the conditional means, covariances and weights were wrong, also in `conditional_pairplot` and `conditional_corrcoeff` with an MDN posterior.
* **MDN `log_prob` is normalized with structured z-scoring** ([#2079](https://github.com/sbi-dev/sbi/pull/2079) by @G26karthik): with `z_score_theta="structured"` for NPE or `z_score_x="structured"` for NLE, an `mdn` was off by a constant `(D - 1) * log(std)` in `log_prob`. Samples were not affected.
* **z-scoring layers move with `.to()`, and networks rebuilt from one row load trained weights** ([#2155](https://github.com/sbi-dev/sbi/pull/2155) by @janfb): `Standardize` kept stale copies of its mean and std, so a network saved after `.cpu()` did not load without a GPU. A network built from a single row of data got a NaN or wrongly shaped std; one row now gives std one with a warning.
* **`CNNEmbedding` and `CausalCNNEmbedding` check the input layout** ([#1983](https://github.com/sbi-dev/sbi/pull/1983) by @ShreyanshGoyal): a channel-last input was silently reshaped as if it were channel-first, which mixes the data. It now raises; move the channel axis first, e.g. with `x.movedim(-1, 1)`.
* **Network factories accept an embedding net without parameters** ([#2118](https://github.com/sbi-dev/sbi/pull/2118) by @janfb), e.g. `nn.Flatten()`, instead of crashing with a bare `StopIteration`. NSF on a 1D variable with `hidden_layers_spline_context` above 1 no longer shares one weight matrix across its hidden context layers.
* **`CategoricalMADE` rejects values it did not see in training** ([#2153](https://github.com/sbi-dev/sbi/pull/2153) by @BHARATH0153): values below the smallest category or between two categories were mapped to a neighbouring category, so `log_prob()` of MNLE and MNPE returned a finite value for data outside the training support. They now raise.
* **A list of priors supports any sample shape** ([#2070](https://github.com/sbi-dev/sbi/pull/2070) by @janfb): the `MultipleIndependent` prior built from a list returned shape `[6, D]` for `sample((2, 3))` and rejected values with more than two dimensions in `log_prob`. It now returns `[2, 3, D]` and scores any batch shape.
* **Mixture priors work on torch 2.8 and newer** ([#2071](https://github.com/sbi-dev/sbi/pull/2071) by @janfb): a `MixtureSameFamily` prior made `build_posterior()` fail for all methods with `Cannot transform MixtureSameFamilyConstraint constraints`. Mixtures of components with a fixed support, e.g. Gaussian, LogNormal or Gamma, now work. Mixtures whose support depends on the component parameters raise a `ValueError` that says why.
* **float64 priors** ([#2064](https://github.com/sbi-dev/sbi/pull/2064) and [#2146](https://github.com/sbi-dev/sbi/pull/2146) by @ThomasGesseyJonesPX): `process_prior` raised an `AssertionError` for a list of non-float32 priors, and wrapped a float64 prior so that samples were float32 but the support kept float64 bounds. It now rebuilds the prior in float32 where it can. Moving a prior to another device no longer resets non-tensor constructor arguments to their defaults.
* **Reversed numpy views in and out of simulators** ([#2224](https://github.com/sbi-dev/sbi/pull/2224) by @BHARATH0153): a processed simulator that returned, for example, `x[..., ::-1]`, or a numpy simulator called with such a view, raised a ValueError, because torch cannot read negative strides.
* **Complex simulator outputs raise** ([#2224](https://github.com/sbi-dev/sbi/pull/2224) by @BHARATH0153): a simulator processed by `process_simulator`, as `infer` does, silently dropped the imaginary part of a complex output. It now raises a TypeError.

#### ABC

* **SMCABC keeps particles and simulations paired, and the linear regression adjustment stays within the prior** ([#2087](https://github.com/sbi-dev/sbi/pull/2087) by @janfb): with `ess_min`, resampling reordered the particles but not their distances and simulations, so the regression adjustment (`lra=True`), the budget fill-up and `return_summary` paired particles with other particles' simulations. Adjusted parameters outside a bounded prior are now dropped with a warning. The SMCABC summary has two new keys, `final_particles` and `final_weights`.
* **`SMCABC` with `distance_based_decay=True` picks the epsilon quantile** ([#2123](https://github.com/sbi-dev/sbi/pull/2123) by @BHARATH0153): it weighted each distance by its size, so epsilon came out far too high and, for heavy-tailed distances, did not shrink at all. An `epsilon_decay` outside (0, 1] raises before any simulation.
* **`SMCABC` starts fresh on every call** ([#2128](https://github.com/sbi-dev/sbi/pull/2128) by @aniketpandey05): a second call on the same object started with the simulation budget used up and returned only the initial rejection-ABC population.
* **ABC with `distance_batch_size` no longer accepts uninitialized distances** ([#2020](https://github.com/sbi-dev/sbi/pull/2020) by @janfb): when the batch size did not divide the number of simulations, one batch of distances was never computed and kept arbitrary values, often zero, so `MCABC` and `SMCABC` accepted those simulations first.
* **`get_kde(bandwidth="cv")` finds the cross-validated bandwidth** ([#2061](https://github.com/sbi-dev/sbi/pull/2061) by @JoeyTan21): when the best bandwidth was at the edge of the search grid, the next grid could contain negative bandwidths, so the selected bandwidth could be several times too small. The search now uses `sample_weights` and scales its grid per dimension.

#### Diagnostics and metrics

* **SBC uniformity checks no longer reject calibrated posteriors** ([#2102](https://github.com/sbi-dev/sbi/pull/2102) by @BHARATH0153): `check_sbc` compared the integer ranks of `run_sbc` with continuous uniform nulls. The rank C2ST scored a calibrated posterior about 0.94 instead of 0.5, and the KS test rejected calibrated posteriors with few posterior samples or many SBC runs. `ks_pvals` now vary between calls unless you fix the torch seed.
* **1D ranks in `check_sbc` and `sbc_rank_plot`** ([#2209](https://github.com/sbi-dev/sbi/pull/2209) by @patelshivani2283-lab): for a single parameter given as 1D ranks, `check_sbc` crashed in the C2ST checks and returned one KS p-value per run. `sbc_rank_plot` accepts 1D ranks and a single passed `Axes`, and no longer overwrites a passed list of ranks.
* **SBC and TARP helpers handle a multidimensional `sample_shape`** ([#2012](https://github.com/sbi-dev/sbi/pull/2012) by @SahilKumar75).
* **TARP bins coverage values over [0, 1]** ([#2085](https://github.com/sbi-dev/sbi/pull/2085) by @varunikarai): `run_tarp` binned over the range of the observed coverage values, so for posteriors whose coverage values did not reach both 0 and 1, `plot_tarp` drew a truncated curve and `check_tarp` integrated the ATC over the wrong interval.
* **`run_tarp` with your own `references` and invalid simulations** ([#2163](https://github.com/sbi-dev/sbi/pull/2163) by @soujasK): `run_tarp` drops simulations whose `x` is NaN or Inf, but kept every row of `references`, so a single invalid simulation failed. It now drops the same rows from `references`.
* **L-C2ST keeps its false-positive rate** ([#2098](https://github.com/sbi-dev/sbi/pull/2098) by @janfb): the permutation null shuffled all samples freely, so it rejected correct posteriors too often (8.5% at alpha = 0.05). It now swaps labels within each prior/posterior pair and computes the p-value as (1 + k) / (H + 1). Null training no longer resets the global torch RNG, and `seed` now changes the null.
* **L-C2ST runs on the GPU and with `LC2ST_NF` on nflows posteriors** ([#2206](https://github.com/sbi-dev/sbi/pull/2206) by @janfb, [#2143](https://github.com/sbi-dev/sbi/pull/2143) by @BHARATH0153): `device="cuda"` alone trained every classifier on the CPU; the default classifier is now `"mlp"`, which picks the sklearn `MLPClassifier` on the CPU and the skorch classifier on CUDA or MPS. Pass `classifier=MLPClassifier` to keep the CPU classifier with sklearn-only `classifier_kwargs`.
  * `LC2ST_NF` silently tested the wrong quantity for posteriors with nflows estimators (`maf`, `nsf`, ...), because `NFlowsFlow.inverse_transform` skipped the embedding net and the z-scoring of x. It now embeds the condition.
  * On a GPU, cross-validation folds, an ensemble of classifiers, `train_on_observed_data(seed=...)` and training under a float64 default dtype failed; calibration data on the GPU with `z_score=True` also crashed. The L-C2ST heatmap crashed on matplotlib 3.9 or newer.
* **The MMD misspecification test is valid for many observations, ordered data and GPUs** ([#2157](https://github.com/sbi-dev/sbi/pull/2157) by @G26karthik): with at least `max_samples` observations, `calc_misspecification_mmd` returned p = 1.0 because every baseline MMD was NaN. `max_samples` now caps only the synthetic samples, the observed MMD draws them at random, and the p-value is (1 + k) / (1 + `n_shuffle`). Invalid inputs and a non-finite MMD raise a ValueError instead of returning p = 1.0.
* **The unbiased MMD of the misspecification test leaves out the kernel diagonal** ([#2225](https://github.com/sbi-dev/sbi/pull/2225) by @soujasK): it summed each point's similarity with itself, which shifted the MMD up by about 1/(n-1) + 1/(m-1). With fewer than two samples in either set, it now raises an error that points to `mmd_mode="biased"`.
* **`biased_mmd` stays finite for repeated values** ([#2190](https://github.com/sbi-dev/sbi/pull/2190) by @clarkf19): it returned NaN when most samples repeat, because the median-heuristic bandwidth was zero.
* **`c2st` takes custom classifiers, leaves its inputs unchanged and works on the GPU** ([#2124](https://github.com/sbi-dev/sbi/pull/2124) by @shivansh023023): any classifier besides `"rf"` or `"mlp"` failed although the docstring offered them, and `c2st` added noise in place to the caller's tensors.
* **The sample metrics read 1D samples as one feature** ([#2212](https://github.com/sbi-dev/sbi/pull/2212) by @patelshivani2283-lab): `c2st`, `unbiased_mmd_squared`, `biased_mmd`, `wasserstein_2_squared` and `posterior_shrinkage` accept samples of shape `(n,)` and raise a clear `ValueError` when the two sample sets have different feature shapes.
* **`wasserstein_2_squared` and `wasserstein_distance` for points far from the origin** ([#2205](https://github.com/sbi-dev/sbi/pull/2205) by @mayuriphad): the cost matrix cancelled in float32, so, e.g., a dataset shifted by one unit scored 0 when the points were above 25.
* **`conditional_corrcoeff` with an unsorted `subset`** ([#2196](https://github.com/sbi-dev/sbi/pull/2196) by @aniketpandey05): it silently put correlations into the wrong cells.
* **`samples_true_posterior_gaussian_mixture_uniform_prior` returns the right posterior** ([#2100](https://github.com/sbi-dev/sbi/pull/2100) by @janfb, [#2284](https://github.com/sbi-dev/sbi/pull/2284) by @clarkf19): for location factors other than 1, it centred the components at `c * x` with scale `s` instead of `x / c` with scale `s / |c|`, and kept the prior weights. It also failed near the prior bound with torch argument validation on, and for a 1-D `x_o`. With the default factors of 1, results do not change.

#### Plotting

* **`marginal_plot` draws each panel from its own dimension** ([#2219](https://github.com/sbi-dev/sbi/pull/2219) by @dgedon): since v0.23.0, every panel showed dimension 1, drawn inside the axis range of the panel's own dimension. 1-D samples raised an `IndexError`, and `marginal_plot(s, subset=[0])` and `pairplot(s, subset=[0])` failed with "'Axes' object is not subscriptable". An unknown `diag` style such as `"cond"` now raises a `ValueError` instead of drawing empty axes.
* **`pairplot` draws the lower triangle with the column dimension on x, and `sbc_rank_plot` bins ranks over [0, N]** ([#2119](https://github.com/sbi-dev/sbi/pull/2119) by @dgedon): since v0.23.0, lower-triangle cells used the row dimension on x but the column dimension's limits and labels, so they were empty or mirrored. `sbc_rank_plot` binned ranks over their observed range, which hid miscalibration of a too-wide posterior.
* **Legends and the uniformity band of `sbc_rank_plot` with several rank sets** ([#2173](https://github.com/sbi-dev/sbi/pull/2173) by @janfb): the `cdf` subplots had no legend, and the `hist` plot drew the uniformity band once per rank set and ignored `show_uniform_region`.
* **Plotting functions accept GPU tensors and tensors that require gradients** ([#2055](https://github.com/sbi-dev/sbi/pull/2055) by @YashDoesCode), also as `points`, `limits` or `ticks`; and `pairplot` and `marginal_plot` accept numpy arrays as `limits` ([#2000](https://github.com/sbi-dev/sbi/pull/2000) by @dhruvb2028).
* **`pairplot` warns about unknown keys in `diag_kwargs`, `upper_kwargs` and `lower_kwargs`** ([#2006](https://github.com/sbi-dev/sbi/pull/2006) by @BHARATH0153): a misspelled key was ignored silently.
* **`pp_plot` and `pp_plot_lc2st` take arrays** ([#2215](https://github.com/sbi-dev/sbi/pull/2215) by @Rohan-Dedhia): the dicts their type hints offered never worked. An array is now one estimator, so the `probabilities` that `LC2ST` returns can be passed as they are.
* **`pairplot` with `fig_kwargs=dict(legend=True)` and an empty lower triangle** no longer draws a stray x-label under the legend ([#2160](https://github.com/sbi-dev/sbi/pull/2160) by @dgedon).
* **`sbi.analysis` imports with python-dateutil 4** ([#2154](https://github.com/sbi-dev/sbi/pull/2154) by @Mohit-Ak): sbi imported `six`, which it never declared and python-dateutil 4 dropped, so `from sbi.analysis import pairplot` failed on a fresh install.

#### Messages

* **NPE leakage is explained where it shows up** ([#2217](https://github.com/sbi-dev/sbi/pull/2217) by @janfb): the low-acceptance warning and the rejection timeout error of NPE, FMPE and NPSE posteriors say that low acceptance means leakage outside the prior, and for NPE that truncated proposals (TSNPE) can keep it from growing over rounds. The closed-form MDN loss of multi-round NPE raises a clear `ValueError` instead of an opaque NaN error.
* **The low-acceptance warning of rejection sampling no longer fires after sampling has finished** ([#2164](https://github.com/sbi-dev/sbi/pull/2164) by @dgedon), and the shape error of the estimators names `theta` or `x` instead of always `x_o`.

### 🚀 Performance

* **The batched NPE normalizer draws at most `rejection_sampling_batch_size` samples at once over all observations** ([#2239](https://github.com/sbi-dev/sbi/pull/2239) by @janfb), so `log_prob_batched()` with many observations no longer runs out of memory.
* **MDN precision indices are device buffers** ([#2048](https://github.com/sbi-dev/sbi/pull/2048) by @YashDoesCode): they move with the module and are not rebuilt on every call.

### 📖 Documentation

* New how-to guides on estimator configs ([#1987](https://github.com/sbi-dev/sbi/pull/1987) by @satwiksps) and on running simulations in parallel ([#1738](https://github.com/sbi-dev/sbi/pull/1738) by @bmalezieux), a Simformer tutorial ([#1621](https://github.com/sbi-dev/sbi/pull/1621) by @nMaax), and a section on truncated proposals in the multi-round guide ([#2217](https://github.com/sbi-dev/sbi/pull/2217) by @janfb).
* The L-C2ST how-to guide is a short task guide, and the tutorial explains the method without true posterior samples ([#2206](https://github.com/sbi-dev/sbi/pull/2206) by @janfb).
* The leakage FAQ quotes the current warning and the current MCMC API, and no longer recommends an MDN to avoid leakage ([#2192](https://github.com/sbi-dev/sbi/pull/2192) by @aniketpandey05, [#2217](https://github.com/sbi-dev/sbi/pull/2217) by @janfb).
* The API reference has an Estimators page, working links, and class pages that list only sbi's own members ([#1990](https://github.com/sbi-dev/sbi/pull/1990) by @pawank925, [#1991](https://github.com/sbi-dev/sbi/pull/1991) by @janfb).
* Docstring and tutorial fixes: [#1973](https://github.com/sbi-dev/sbi/pull/1973) by @vitorbborges, [#2009](https://github.com/sbi-dev/sbi/pull/2009) by @tanmayBeginsJourney, [#2112](https://github.com/sbi-dev/sbi/pull/2112) by @mmporong, [#2120](https://github.com/sbi-dev/sbi/pull/2120) by @Ashwini8686, [#2144](https://github.com/sbi-dev/sbi/pull/2144), [#2145](https://github.com/sbi-dev/sbi/pull/2145), [#2147](https://github.com/sbi-dev/sbi/pull/2147) and [#2174](https://github.com/sbi-dev/sbi/pull/2174) by @aniketpandey05.
* The ArviZ how-to guide works with ArviZ 1, which PyMC 6 installs, and shows the samples of every MCMC sampler in parameter space; the PyMC and Pyro examples showed them in the unconstrained space of the prior. The estimator configs guide runs again.
* Enhancement proposals EP-02 (a standalone training loop) and EP-03 (training on datasets larger than memory), and EP-01 marked as completed ([#2286](https://github.com/sbi-dev/sbi/pull/2286), [#2287](https://github.com/sbi-dev/sbi/pull/2287) by @janfb).

### 🛠️ Maintenance

* Removed the GitHub Codespaces setup, which could not start outside the sbi-dev organization ([#2022](https://github.com/sbi-dev/sbi/pull/2022) by @janfb).
* Issue templates are forms with required version and device fields, and the contributing guide states the PR and review policy ([#1974](https://github.com/sbi-dev/sbi/pull/1974), [#1977](https://github.com/sbi-dev/sbi/pull/1977) by @janfb). A workflow tells outside contributors the expected review time ([#2288](https://github.com/sbi-dev/sbi/pull/2288), [#2294](https://github.com/sbi-dev/sbi/pull/2294) by @janfb).
* mini-sbibm selects estimators, has a mixed-data task and an MNLE mode, and compares runs over seeds ([#2024](https://github.com/sbi-dev/sbi/pull/2024), [#2034](https://github.com/sbi-dev/sbi/pull/2034) by @SahilKumar75, [#2036](https://github.com/sbi-dev/sbi/pull/2036) by @janfb).
* Internal refactors and type fixes: the `Proposal` protocol ([#2013](https://github.com/sbi-dev/sbi/pull/2013) by @vitorbborges), method overrides that match their base classes ([#1984](https://github.com/sbi-dev/sbi/pull/1984) by @pawank925), the VI link as a module ([#2188](https://github.com/sbi-dev/sbi/pull/2188) by @janfb), one helper for the SBC CDF plots ([#2161](https://github.com/sbi-dev/sbi/pull/2161) by @dgedon).
* Tests: parallel test workers use one thread each ([#2191](https://github.com/sbi-dev/sbi/pull/2191) by @janfb), and test fixes ([#1992](https://github.com/sbi-dev/sbi/pull/1992), [#2050](https://github.com/sbi-dev/sbi/pull/2050) by @janfb).
* Dependency and lockfile updates by @dependabot and @github-actions ([#2001](https://github.com/sbi-dev/sbi/pull/2001), [#2002](https://github.com/sbi-dev/sbi/pull/2002), [#2003](https://github.com/sbi-dev/sbi/pull/2003), [#2027](https://github.com/sbi-dev/sbi/pull/2027), [#2028](https://github.com/sbi-dev/sbi/pull/2028), [#2029](https://github.com/sbi-dev/sbi/pull/2029), [#2030](https://github.com/sbi-dev/sbi/pull/2030), [#2031](https://github.com/sbi-dev/sbi/pull/2031), [#2032](https://github.com/sbi-dev/sbi/pull/2032), [#2089](https://github.com/sbi-dev/sbi/pull/2089), [#2090](https://github.com/sbi-dev/sbi/pull/2090), [#2096](https://github.com/sbi-dev/sbi/pull/2096), [#2097](https://github.com/sbi-dev/sbi/pull/2097), [#2099](https://github.com/sbi-dev/sbi/pull/2099), [#2131](https://github.com/sbi-dev/sbi/pull/2131), [#2133](https://github.com/sbi-dev/sbi/pull/2133), [#2134](https://github.com/sbi-dev/sbi/pull/2134), [#2175](https://github.com/sbi-dev/sbi/pull/2175), [#2181](https://github.com/sbi-dev/sbi/pull/2181), [#2268](https://github.com/sbi-dev/sbi/pull/2268), [#2279](https://github.com/sbi-dev/sbi/pull/2279), [#2280](https://github.com/sbi-dev/sbi/pull/2280)).

### 🎉 New Contributors

* @vitorbborges made their first contribution in [#1973](https://github.com/sbi-dev/sbi/pull/1973)
* @ShreyanshGoyal made their first contribution in [#1983](https://github.com/sbi-dev/sbi/pull/1983)
* @pawank925 made their first contribution in [#1990](https://github.com/sbi-dev/sbi/pull/1990)
* @dhruvb2028 made their first contribution in [#2000](https://github.com/sbi-dev/sbi/pull/2000)
* @SahilKumar75 made their first contribution in [#2012](https://github.com/sbi-dev/sbi/pull/2012)
* @tanmayBeginsJourney made their first contribution in [#2009](https://github.com/sbi-dev/sbi/pull/2009)
* @CaptainAni187 made their first contribution in [#2018](https://github.com/sbi-dev/sbi/pull/2018)
* @YashDoesCode made their first contribution in [#2048](https://github.com/sbi-dev/sbi/pull/2048)
* @G26karthik made their first contribution in [#2079](https://github.com/sbi-dev/sbi/pull/2079)
* @JoeyTan21 made their first contribution in [#2061](https://github.com/sbi-dev/sbi/pull/2061)
* @mayuriphad made their first contribution in [#2077](https://github.com/sbi-dev/sbi/pull/2077)
* @varunikarai made their first contribution in [#2085](https://github.com/sbi-dev/sbi/pull/2085)
* @AryanRG made their first contribution in [#2094](https://github.com/sbi-dev/sbi/pull/2094)
* @aniketpandey05 made their first contribution in [#2081](https://github.com/sbi-dev/sbi/pull/2081)
* @shivansh023023 made their first contribution in [#2101](https://github.com/sbi-dev/sbi/pull/2101)
* @mmporong made their first contribution in [#2112](https://github.com/sbi-dev/sbi/pull/2112)
* @Ashwini8686 made their first contribution in [#2120](https://github.com/sbi-dev/sbi/pull/2120)
* @AndreIsraelAO made their first contribution in [#2139](https://github.com/sbi-dev/sbi/pull/2139)
* @Mohit-Ak made their first contribution in [#2154](https://github.com/sbi-dev/sbi/pull/2154)
* @soujasK made their first contribution in [#2163](https://github.com/sbi-dev/sbi/pull/2163)
* @clarkf19 made their first contribution in [#2190](https://github.com/sbi-dev/sbi/pull/2190)
* @studentarijitpaul made their first contribution in [#2201](https://github.com/sbi-dev/sbi/pull/2201)
* @bmalezieux made their first contribution in [#1738](https://github.com/sbi-dev/sbi/pull/1738)
* @Rohan-Dedhia made their first contribution in [#2215](https://github.com/sbi-dev/sbi/pull/2215)
* @Abhinav3499 made their first contribution in [#2210](https://github.com/sbi-dev/sbi/pull/2210)

**Full Changelog**: https://github.com/sbi-dev/sbi/compare/v0.27.0...v0.28.0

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
