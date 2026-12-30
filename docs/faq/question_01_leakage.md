# What should I do when 'only x% proposal samples are accepted' in SNPE?

When working with **multi-round** NPE (i.e., SNPE), you might have experienced the
following warning:

```python
Only x% proposal samples are accepted. It may take a long time to collect the
remaining 10000 samples. You can prevent very long runtimes by setting
`max_sampling_time` to limit runtime, or disabling rejection sampling (e.g. via
`reject_outside_prior=False` in `posterior.sample()` when available). Alternatively,
consider interrupting (Ctrl-C) and switching to
`build_posterior(..., sample_with='mcmc')`. A low acceptance rate means that most of
the posterior estimate lies outside the prior bounds (leakage). ...
```

Rejection sampling raises `sbi.samplers.rejection.LowAcceptanceError`, a
`RuntimeError` with the attributes `acceptance_rate`, `num_accepted`, `num_drawn`,
`num_samples` and `timed_out`, in two cases:

- with `max_sampling_time`, when the time runs out while less than 1% of the draws are
  accepted. A timeout at a higher acceptance rate, e.g. a slow posterior at 3%
  acceptance, raises a plain `RuntimeError`.
- without `max_sampling_time`, when no draw is accepted for an observation after a
  million draws.

Catch it to fall back to another sampler, e.g. MCMC:

```python
from sbi.samplers.rejection import LowAcceptanceError

try:
    samples = posterior.sample((1000,), x=x_o, max_sampling_time=60)
except LowAcceptanceError:
    posterior = inference.build_posterior(sample_with="mcmc")
    samples = posterior.sample((1000,), x=x_o)
```

Setting `reject_outside_prior=False` skips the rejection step. Sampling gets faster,
but the samples are no longer restricted to the prior bounds and can lie outside them.

The warning means that most of the posterior estimate lies outside the prior bounds.
This is called leakage. In multi-round NPE, leakage can grow with every round, and the
estimate then becomes poor inside the prior bounds as well. With a mixture density
network, training can eventually fail with NaN values. `log_prob()` shows the same
leakage: it estimates its normalizing constant from the fraction of samples within the
prior bounds, and warns when this fraction is small. If none of its draws lies inside
the prior bounds, `log_prob()` returns NaN inside them. The reason for leakage is
described in more detail
[here](https://arxiv.org/abs/2210.04815),
[here](https://arxiv.org/abs/2002.03712), and
[here](https://arxiv.org/abs/1905.07488). The following fixes are possible:

- use truncated proposals for SNPE (TSNPE), as shown in the
[guide on sequential methods](https://sbi.readthedocs.io/en/latest/how_to_guide/02_multiround_inference.html#leakage-and-truncated-proposals-tsnpe).

- sample with MCMC: `posterior = inference.build_posterior(sample_with="mcmc")`, then
`samples = posterior.sample((num_samples,), x=x_o)`.
MCMC samples only within the prior bounds, so samples will not "leak". At very low
acceptance rates, it can be faster than rejection sampling. It does not improve a poor
estimate, though.

- resort to single-round NPE and (if necessary) increase your simulation budget.

- use a different algorithm, e.g., Sequential NRE and Sequential NLE. Note, however,
that these algorithms can have different issues and potential pitfalls.

A mixture density network as density estimator does not avoid leakage. With a uniform
prior, and with the direct posterior of an earlier round (the default of
`build_posterior()`, also with an MDN) as proposal, multi-round NPE then uses a
closed-form loss ("Using NPE_C with non-atomic loss"), but its estimate can leak as
well.
