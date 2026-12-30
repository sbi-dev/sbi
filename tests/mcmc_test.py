# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import eye, ones, zeros

from sbi.inference.posteriors.mcmc_posterior import (
    MCMCPosterior,
    build_from_potential,
)
from sbi.inference.posteriors.posterior_parameters import MCMCPosteriorParameters
from sbi.samplers.mcmc.slice_numpy import (
    SliceSampler,
    SliceSamplerSerial,
    SliceSamplerVectorized,
)
from sbi.simulators.linear_gaussian import true_posterior_linear_gaussian_mvn_prior
from sbi.utils import BoxUniform
from sbi.utils.metrics import check_c2st


@pytest.mark.mcmc
@pytest.mark.parametrize("num_dim", (1, 2))
def test_c2st_slice_np_on_Gaussian(
    num_dim: int, warmup: int = 100, num_samples: int = 500
):
    """Test MCMC on Gaussian, comparing to ground truth target via c2st.

    Args:
        num_dim: parameter dimension of the gaussian model
    """
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)
    prior_mean = zeros(num_dim)
    prior_cov = eye(num_dim)
    x_o = zeros((1, num_dim))
    target_distribution = true_posterior_linear_gaussian_mvn_prior(
        x_o[0], likelihood_shift, likelihood_cov, prior_mean, prior_cov
    )
    target_samples = target_distribution.sample((num_samples,))

    def lp_f(x):
        return target_distribution.log_prob(torch.as_tensor(x, dtype=torch.float32))

    sampler = SliceSampler(
        lp_f=lp_f,
        x=np.zeros((num_dim,)).astype(np.float32),
        tuning=warmup,
    )
    warmup_samples = sampler.gen(warmup)
    assert warmup_samples.shape == (warmup, num_dim)

    samples = sampler.gen(num_samples)
    assert samples.shape == (num_samples, num_dim)

    samples = torch.as_tensor(samples, dtype=torch.float32)

    check_c2st(samples, target_samples, alg="slice_np")


@pytest.mark.mcmc
@pytest.mark.parametrize("num_dim", (1, 2))
@pytest.mark.parametrize("slice_sampler", (SliceSamplerVectorized, SliceSamplerSerial))
@pytest.mark.parametrize("num_workers", (1, 2))
def test_c2st_slice_np_vectorized_parallelized_on_Gaussian(
    num_dim: int,
    slice_sampler,
    num_workers: int,
    mcmc_params_accurate: MCMCPosteriorParameters,
):
    """Test MCMC on Gaussian, comparing to ground truth target via c2st.

    Args:
        num_dim: parameter dimension of the gaussian model
    """
    num_samples = 1000
    warmup = mcmc_params_accurate.warmup_steps
    num_chains = (
        mcmc_params_accurate.num_chains
        if slice_sampler is SliceSamplerVectorized
        else 1
    )
    thin = mcmc_params_accurate.thin

    likelihood_shift = -5.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)
    prior_mean = zeros(num_dim)
    prior_cov = eye(num_dim)
    x_o = zeros((1, num_dim))
    target_distribution = true_posterior_linear_gaussian_mvn_prior(
        x_o[0], likelihood_shift, likelihood_cov, prior_mean, prior_cov
    )
    target_samples = target_distribution.sample((num_samples,))

    def lp_f(x):
        return target_distribution.log_prob(torch.as_tensor(x, dtype=torch.float32))

    sampler = slice_sampler(
        log_prob_fn=lp_f,
        init_params=np.zeros((num_chains, num_dim)).astype(np.float32),
        tuning=warmup,
        thin=thin,
        num_chains=num_chains,
        num_workers=num_workers,
    )
    samples = sampler.run(thin * (warmup + int(num_samples / num_chains)))
    assert samples.shape == (
        num_chains,
        warmup + int(num_samples / num_chains),
        num_dim,
    )
    samples = samples[:, warmup:, :]
    samples = samples.reshape(-1, num_dim)

    samples = torch.as_tensor(samples, dtype=torch.float32)

    alg = {
        SliceSamplerVectorized: "slice_np_vectorized",
        SliceSamplerSerial: "slice_np",
    }[slice_sampler]

    check_c2st(samples, target_samples, alg=alg)


@pytest.mark.mcmc
def test_slice_np_serial_thins_once(monkeypatch):
    """`SliceSamplerSerial.run(n)` takes n steps per chain, like the vectorized one."""
    num_dim, num_steps, tuning, thin = 2, 30, 10, 3
    num_updates = []
    sample_from_conditional = SliceSampler._sample_from_conditional

    def counted(self, *args, **kwargs):
        num_updates.append(1)
        return sample_from_conditional(self, *args, **kwargs)

    monkeypatch.setattr(SliceSampler, "_sample_from_conditional", counted)
    sampler = SliceSamplerSerial(
        log_prob_fn=lambda theta: -0.5 * np.sum(theta**2),
        init_params=np.zeros((1, num_dim)),
        num_chains=1,
        thin=thin,
        tuning=tuning,
        verbose=False,
    )
    samples = sampler.run(num_steps)

    assert samples.shape == (1, num_steps // thin, num_dim)
    # One update per dimension in each tuning step and each MCMC step.
    assert len(num_updates) == num_dim * (tuning + num_steps)


def _potential_nan_below_zero(theta, x_o):
    """Log-density with its maximum at 1, and NaN below 0 as from `sqrt(theta)`."""
    return -50.0 * (torch.sqrt(theta[:, 0]) - 1.0) ** 2


@pytest.mark.mcmc
@pytest.mark.parametrize("method", ("slice_np", "slice_np_vectorized"))
@pytest.mark.parametrize("init_strategy", ("resample", "sir"))
def test_slice_np_never_samples_where_the_potential_is_nan(method, init_strategy):
    """A potential that is NaN on part of the prior is sampled as if -inf there."""
    posterior = MCMCPosterior(
        _potential_nan_below_zero,
        proposal=BoxUniform(-ones(1), 3 * ones(1)),
        method=method,
        init_strategy=init_strategy,
        num_chains=4,
        warmup_steps=50,
        thin=1,
    ).set_default_x(zeros(1, 1))

    samples = posterior.sample((2000,), show_progress_bars=False)

    grid = torch.linspace(0, 3, 10_000).unsqueeze(1)
    weights = _potential_nan_below_zero(grid, None).softmax(0)
    mean = weights @ grid[:, 0]
    std = (weights @ (grid[:, 0] - mean) ** 2).sqrt()
    assert (samples >= 0).all()
    assert torch.allclose(samples.mean(), mean, atol=0.05)
    assert torch.allclose(samples.std(), std, atol=0.05)


@pytest.mark.mcmc
@pytest.mark.parametrize("method", ("slice_np", "slice_np_vectorized"))
def test_slice_np_raises_when_a_chain_starts_where_the_potential_is_nan(method):
    """From such a start, the bracket would step out forever."""
    posterior = MCMCPosterior(
        _potential_nan_below_zero,
        proposal=BoxUniform(-ones(1), -0.5 * ones(1)),
        method=method,
        init_strategy="proposal",
        num_chains=2,
    ).set_default_x(zeros(1, 1))

    with pytest.raises(RuntimeError, match="2 of 2 MCMC chains"):
        posterior.sample((10,), show_progress_bars=False)


def test_mcmc_method_sets_the_sampling_method():
    prior = BoxUniform(-ones(2), ones(2))
    posterior = MCMCPosterior(
        lambda theta, x_o: prior.log_prob(theta),
        proposal=prior,
        method="slice_np_vectorized",
    )

    posterior.mcmc_method = "slice_np"
    assert posterior.method == posterior.mcmc_method == "slice_np"
    assert posterior.set_mcmc_method("slice_np_vectorized") is posterior
    assert posterior.method == "slice_np_vectorized"
    with pytest.raises(NotImplementedError):
        posterior.set_mcmc_method("slice_typo")
    assert posterior.method == "slice_np_vectorized"


@pytest.mark.mcmc
@pytest.mark.slow
@pytest.mark.parametrize("step", ("nuts", "hmc", "slice"))
@pytest.mark.parametrize("num_chains", (1, 3))
def test_c2st_pymc_sampler_on_Gaussian(
    step: str,
    num_chains: int,
    num_dim: int = 2,
    num_samples: int = 1100,  # Had to change from 1000 to 1100 in #1247.
    warmup: int = 100,
):
    """Test PyMC on Gaussian, comparing to ground truth target via c2st."""
    likelihood_shift = -5.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)
    prior_mean = zeros(num_dim)
    prior_cov = eye(num_dim)
    x_o = zeros((1, num_dim))
    target_distribution = true_posterior_linear_gaussian_mvn_prior(
        x_o[0], likelihood_shift, likelihood_cov, prior_mean, prior_cov
    )
    target_samples = target_distribution.sample((num_samples,))

    def lp_f(x, track_gradients=True):
        with torch.set_grad_enabled(track_gradients):
            return target_distribution.log_prob(x)

    from sbi.samplers.mcmc.pymc_wrapper import PyMCSampler

    sampler = PyMCSampler(
        potential_fn=lp_f,
        initvals=np.zeros((num_chains, num_dim)).astype(np.float32),
        step=step,
        draws=(int(num_samples / num_chains)),  # PyMC does not use thinning
        tune=warmup,
        chains=num_chains,
        seed=0,  # reproducible sampling; PyMC is not covered by the global seed
    )
    samples = sampler.run()
    assert samples.shape == (
        num_chains,
        int(num_samples / num_chains),
        num_dim,
    )
    samples = samples.reshape(-1, num_dim)

    samples = torch.as_tensor(samples, dtype=torch.float32)
    alg = f"pymc_{step}"

    check_c2st(samples, target_samples, alg=alg)


@pytest.mark.mcmc
@pytest.mark.parametrize(
    ("step", "target_accept", "expected"),
    [
        # 0.9 is spelled out rather than imported from `_DEFAULT_HMC_TARGET_ACCEPT` so
        # that changing the documented default has to be a deliberate test update.
        ("hmc", None, 0.9),
        ("hmc", 0.99, 0.99),
        ("nuts", None, None),
    ],
)
def test_pymc_target_accept_default_and_override(step, target_accept, expected):
    """PyMC HMC uses sbi's default and explicit user values take precedence."""
    from sbi.samplers.mcmc.pymc_wrapper import PyMCSampler

    theta_dim = 2

    def potential_fn(theta):
        return -0.5 * (theta**2).sum(axis=-1)

    sampler = PyMCSampler(
        potential_fn=potential_fn,
        initvals=np.zeros((1, theta_dim)),
        step=step,
        target_accept=target_accept,
        draws=1,
        tune=1,
        chains=1,
    )
    assert sampler._target_accept == expected


@pytest.mark.mcmc
def test_mcmc_posterior_rejects_invalid_target_accept():
    """Per-call overrides validate target_accept at the public API boundary."""
    theta_dim = 2
    prior = BoxUniform(low=-2 * ones(theta_dim), high=2 * ones(theta_dim))

    def potential_fn(theta):
        return -0.5 * (theta**2).sum(axis=-1)

    with pytest.warns(UserWarning, match="unconditional potential"):
        posterior = build_from_potential(potential_fn, prior)
    with pytest.raises(ValueError, match="target_accept"):
        posterior.sample((1,), method="hmc_pymc", target_accept=0.0)


def _gaussian_potential_posterior():
    prior = BoxUniform(low=-2 * ones(2), high=2 * ones(2))

    def potential_fn(theta):
        return -0.5 * (theta**2).sum(axis=-1)

    with pytest.warns(UserWarning, match="unconditional potential"):
        return build_from_potential(potential_fn, prior)


@pytest.mark.mcmc
def test_latest_sample_raises_before_any_sampling_run():
    """`latest_sample` continues stored chains; without a run there are none."""
    posterior = _gaussian_potential_posterior()

    with pytest.raises(ValueError, match="no chain states"):
        posterior.sample((1,), init_strategy="latest_sample", show_progress_bars=False)


@pytest.mark.mcmc
def test_latest_sample_raises_when_more_chains_than_stored():
    """The last run stored one state per chain; a bigger run must not start."""
    posterior = _gaussian_potential_posterior()
    posterior.sample((10,), num_chains=2, show_progress_bars=False)

    with pytest.raises(ValueError, match="chain state"):
        posterior.sample(
            (10,),
            num_chains=5,
            init_strategy="latest_sample",
            show_progress_bars=False,
        )

    # The happy path: the same chain count continues the stored chains.
    posterior.sample(
        (10,), num_chains=2, init_strategy="latest_sample", show_progress_bars=False
    )


@pytest.mark.mcmc
def test_latest_sample_raises_for_another_x():
    """The chains of one x are no valid start for another x without long warmup."""
    prior = BoxUniform(low=-2 * ones(2), high=2 * ones(2))
    posterior = build_from_potential(
        lambda theta, x: -((theta - x) ** 2).sum(axis=-1), prior, x=zeros(1, 2)
    )
    kwargs = dict(num_chains=2, show_progress_bars=False)
    posterior.sample((4,), x=ones(1, 2), **kwargs)

    last_sampler = posterior.posterior_sampler

    with pytest.raises(ValueError, match="sampled another x"):
        posterior.sample((4,), x=-ones(1, 2), init_strategy="latest_sample", **kwargs)
    assert posterior.posterior_sampler is last_sampler  # for its diagnostics

    posterior.sample((4,), x=ones(1, 2), init_strategy="latest_sample", **kwargs)


@pytest.mark.mcmc
def test_latest_sample_batched_continues_each_x_own_chains():
    """Each x of `sample_batched` continues its own chains, also with fewer chains."""
    prior = BoxUniform(low=-2 * ones(2), high=2 * ones(2))

    def potential_fn(theta, x):
        return -((theta - x) ** 2).sum(axis=-1)

    posterior = build_from_potential(potential_fn, prior, x=zeros(1, 2))
    x = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])
    posterior.sample_batched((5,), x=x, num_chains=3, show_progress_bars=False)
    stored = posterior._mcmc_init_params
    assert stored.untyped_storage().nbytes() == stored.nbytes  # not the whole trace

    # Rows 0-2 hold the chains of x[0], rows 3-5 those of x[1].
    initial_params = posterior._get_initial_params_batched(
        x, "latest_sample", 2, num_workers=1, show_progress_bars=False
    )
    assert torch.equal(initial_params, stored[[0, 1, 3, 4]])

    # Six states are stored, but the limit is per x.
    with pytest.raises(ValueError, match="has 3 chain state.* per x"):
        posterior.sample_batched((5,), x=x, num_chains=4, init_strategy="latest_sample")

    # States belong to the x they were sampled for, not to a row.
    with pytest.raises(ValueError, match="another order"):
        posterior.sample_batched(
            (5,), x=x.flip(0), num_chains=3, init_strategy="latest_sample"
        )

    # The stored chains belong to two x; a single x cannot continue them.
    with pytest.raises(ValueError, match="sampled 2 x"):
        posterior.sample(
            (5,), x=x[1], init_strategy="latest_sample", show_progress_bars=False
        )


def test_zero_samples_return_empty_without_a_chain():
    """An ensemble asks every posterior, also for zero samples: no chain may run."""
    prior = BoxUniform(low=-2 * ones(2), high=2 * ones(2))

    def potential_fn(theta, x):
        raise AssertionError("A request for zero samples started a chain.")

    posterior = build_from_potential(potential_fn, prior, x=zeros(1, 2))

    assert posterior.sample((0,)).shape == (0, 2)
    assert posterior.sample((3, 0)).shape == (3, 0, 2)
    assert posterior.sample_batched((0,), x=zeros(4, 2)).shape == (0, 4, 2)


@pytest.mark.mcmc
def test_direct_mcmc_unconditional():
    "Test MCMCPosterior from user defined potential (unconditional)"
    num_samples = 100
    theta_dim = 2

    prior = BoxUniform(low=-2 * torch.ones(theta_dim), high=2 * torch.ones(theta_dim))

    def potential_fn(theta: np.ndarray) -> np.ndarray:
        # Example: a 2D Gaussian with mean=[0,0], identity covariance
        return -0.5 * (theta**2).sum(axis=-1)

    mcmc_posterior = build_from_potential(potential_fn, prior)

    # test sampling
    samples = mcmc_posterior.sample(
        (num_samples,), num_chains=10, warmup_steps=50, thin=10
    )

    assert samples.shape == (num_samples, theta_dim), (
        f"MCMC samples have incorrect shape (n_samples, n_dims). "
        f"Expected {(num_samples, theta_dim)}, got {samples.shape}"
    )

    # test potential evaluation
    dist = torch.distributions.MultivariateNormal(
        torch.zeros(theta_dim), torch.eye(theta_dim)
    )
    samples = dist.sample((num_samples,))
    log_p = mcmc_posterior.potential(samples)

    assert log_p.shape == (num_samples,), (
        f"Potential evals have incorrect shape. "
        f"Expected ({num_samples}), got {log_p.shape}"
    )


@pytest.mark.mcmc
def test_direct_mcmc_conditional():
    "Test MCMCPosterior from user defined potential (conditional)"
    theta_dim = 2
    num_samples = 100
    num_batches = 5
    num_samples_batch = num_samples // num_batches

    prior = BoxUniform(low=-2 * torch.ones(theta_dim), high=2 * torch.ones(theta_dim))

    def potential_fn(theta: np.ndarray, x: np.ndarray) -> np.ndarray:
        # Example: a 2D Gaussian with mean=[0,0], variance conditioned on x
        return -x * (theta**2).sum(axis=-1)

    # test sampling
    x = torch.tensor([0.5])
    mcmc_posterior = build_from_potential(potential_fn, prior, x=x)
    samples = mcmc_posterior.sample(
        (num_samples,), num_chains=10, warmup_steps=50, thin=10
    )

    assert samples.shape == (num_samples, theta_dim), (
        f"MCMC samples have incorrect shape (n_chains, n_samples, n_dims). "
        f"Expected {(num_samples, theta_dim)}, got {samples.shape}"
    )

    # test batched sampling
    x_batch = torch.linspace(0.1, 0.9, num_batches).unsqueeze(1)
    samples_batched = mcmc_posterior.sample_batched(
        (num_samples_batch,), x=x_batch, num_chains=10, warmup_steps=50, thin=10
    )
    assert samples_batched.shape == (num_samples_batch, num_batches, theta_dim), (
        f"MCMC samples have incorrect shape (n_samples, n_batches, n_dims). "
        f"Expected {(num_samples, num_batches, theta_dim)}, got {samples.shape}"
    )

    # test potential evaluation
    dist = torch.distributions.MultivariateNormal(
        torch.zeros(theta_dim), torch.eye(theta_dim)
    )
    theta_samples = dist.sample((num_samples,))
    x_samples = torch.rand((num_samples,))
    log_p = mcmc_posterior.potential(theta_samples, x_samples)

    assert log_p.shape == (
        1,
        num_samples,
    ), (
        f"Potential evals have incorrect shape. "
        f"Expected (1, {num_samples}), got {log_p.shape}"
    )
