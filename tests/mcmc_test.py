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


@pytest.mark.parametrize("init_width", (0.01, 1.0, 1))
def test_slice_np_max_width_bounds_bracket(init_width):
    """On a flat log prob, no bracket exceeds `max_width`, in tuning or sampling.

    An integer `init_width` must not truncate the tuned widths to zero.
    """
    max_width = 0.1
    sampler = SliceSampler(
        x=np.zeros(1),
        lp_f=lambda theta: 0.0,
        max_width=max_width,
        init_width=init_width,
        tuning=20,
    )
    sampler.gen(5)  # Tunes the bracket width from brackets capped at `max_width`.
    assert sampler.width is not None and 0 < sampler.width[0] <= max_width + 1e-12

    for _ in range(20):
        _, bracket_width = sampler._sample_from_conditional(0, 0.0, np.random)
        assert bracket_width <= max_width + 1e-12

    vectorized = SliceSamplerVectorized(
        log_prob_fn=lambda theta: np.zeros(len(theta)),
        init_params=np.zeros((2, 1)),
        num_chains=2,
        max_width=max_width,
        init_width=init_width,
        tuning=20,
        verbose=False,
    )
    vectorized.run(5)
    for chain in vectorized.state.values():
        assert 0 < chain["width"][0] <= max_width + 1e-12
        assert chain["ux"] - chain["lx"] <= max_width + 1e-12


@pytest.mark.parametrize("slice_sampler", (SliceSamplerVectorized, SliceSamplerSerial))
@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("tuning", -1),
        ("tuning", 2.0),
        ("init_width", 0.0),
        ("init_width", -1.0),
        ("init_width", float("inf")),
    ],
)
def test_slice_np_rejects_invalid_bracket_arguments(slice_sampler, argument, value):
    """A negative `tuning` used to return uninitialized memory as samples."""
    with pytest.raises(ValueError, match=argument):
        slice_sampler(
            log_prob_fn=lambda theta: np.zeros(len(theta)),
            init_params=np.zeros((2, 1)),
            num_chains=2,
            verbose=False,
            **{argument: value},
        )


@pytest.mark.mcmc
@pytest.mark.parametrize(
    "slice_sampler",
    (SliceSamplerVectorized, pytest.param(SliceSamplerSerial, marks=pytest.mark.slow)),
)
def test_slice_np_binding_max_width_keeps_uniform_target_invariant(slice_sampler):
    """A binding `max_width` must not bias the sampler near the support boundary.

    Chains start from the uniform target on [0, 1], so an invariant kernel keeps
    their final states uniform. Capping each bracket end by its distance from the
    current value undersamples the edges (edge mass ~0.42 instead of 0.5) and fails.
    """
    from scipy.stats import kstest

    def uniform_log_prob(theta):
        inside = np.all((theta >= 0.0) & (theta <= 1.0), axis=-1)
        return np.where(inside, 0.0, -np.inf)

    num_chains = 1000
    np.random.seed(0)
    torch.manual_seed(0)  # `SliceSamplerSerial` seeds its chains from torch.
    sampler = slice_sampler(
        log_prob_fn=uniform_log_prob,
        init_params=np.random.rand(num_chains, 1),
        num_chains=num_chains,
        max_width=0.5,
        init_width=0.1,  # Fixed width, so the cap binds throughout.
        tuning=0,
        verbose=False,
    )
    final_states = sampler.run(100)[:, -1, 0]

    assert kstest(final_states, "uniform").pvalue > 0.01


@pytest.mark.mcmc
@pytest.mark.parametrize("method", ("slice_np", "slice_np_vectorized"))
def test_mcmc_posterior_passes_method_parameters_to_slice_sampler(method):
    """`method_parameters` reach the slice samplers; `max_width` stops step-out."""
    num_potential_calls = []

    def flat_potential(theta, x_o):
        # Without a finite `max_width`, the brackets of a flat potential step out
        # forever; fail fast instead of hanging if `max_width` is dropped.
        num_potential_calls.append(1)
        if len(num_potential_calls) > 100_000:
            raise RuntimeError("Slice sampler brackets did not stop stepping out.")
        return zeros(theta.shape[0])

    prior = BoxUniform(-ones(2), ones(2))
    posterior = MCMCPosterior(
        flat_potential,
        proposal=prior,
        method=method,
        warmup_steps=5,
        num_chains=2,
        init_strategy="proposal",
        method_parameters={"max_width": 2.0, "tuning": 10, "init_width": 0.5},
    )
    samples = posterior.sample((10,), x=zeros(1), show_progress_bars=False)
    assert torch.isfinite(samples).all()
    assert posterior._posterior_sampler.max_width == 2.0
    assert posterior._posterior_sampler.tuning == 10
    assert posterior._posterior_sampler.init_width == 0.5

    # A per-call dict replaces the one set at init.
    posterior.sample(
        (10,),
        x=zeros(1),
        method_parameters={"max_width": 0.5},
        show_progress_bars=False,
    )
    assert posterior._posterior_sampler.max_width == 0.5
    assert posterior._posterior_sampler.tuning == 50  # the sampler's default
    assert posterior._posterior_sampler.init_width == 0.01


@pytest.mark.mcmc
def test_mcmc_posterior_sample_batched_passes_method_parameters():
    """`sample_batched` forwards init and per-call `method_parameters`."""
    prior = BoxUniform(-ones(2), ones(2))
    posterior = MCMCPosterior(
        lambda theta, x_o: zeros(theta.shape[0]),
        proposal=prior,
        warmup_steps=2,
        num_chains=2,
        init_strategy="proposal",
        method_parameters={"max_width": 2.0},
    )
    x = zeros(3, 1)
    posterior.sample_batched((4,), x=x, show_progress_bars=False)
    assert posterior._posterior_sampler.max_width == 2.0
    posterior.sample_batched(
        (4,), x=x, method_parameters={"max_width": 0.5}, show_progress_bars=False
    )
    assert posterior._posterior_sampler.max_width == 0.5


@pytest.mark.mcmc
def test_mcmc_posterior_passes_method_parameters_to_pyro_kernel():
    """A Pyro kernel argument reaches the kernel (short chain, no accuracy check)."""
    posterior = _gaussian_potential_posterior()
    posterior.sample(
        (2,),
        method="nuts_pyro",
        warmup_steps=1,
        num_chains=1,
        init_strategy="proposal",
        method_parameters={"max_tree_depth": 3},
        show_progress_bars=False,
    )
    kernel = posterior._posterior_sampler.kernel
    assert kernel._max_tree_depth == 3


@pytest.mark.parametrize(
    ("method", "method_parameters", "match"),
    [
        ("slice_np", {"thin": 2}, r"\['thin'\].*'slice_np'.*sets them itself"),
        ("slice_np_vectorized", {"verbose": True}, "sets them itself"),
        ("slice_np_vectorized", {"step_size": 0.1}, "'slice_np_vectorized'"),
        ("slice_np", {"max_width": 0.0}, "max_width"),
        ("slice_np_vectorized", {"tuning": -1}, "tuning"),
        ("slice_np", {"tuning": 1.5}, "tuning"),
        ("slice_np_vectorized", {"init_width": 0.0}, "init_width"),
        ("nuts_pyro", {"potential_fn": None}, "sets them itself"),
        ("nuts_pyro", {"model": None}, "sets them itself"),
        ("hmc_pyro", {"max_tree_depth": 3}, "'hmc_pyro'.*max_tree_depth"),
        ("nuts_pymc", {"model": None}, "sets them itself"),
    ],
)
def test_mcmc_posterior_rejects_invalid_method_parameters(
    method, method_parameters, match
):
    """Reserved, unknown and invalid `method_parameters` fail before sampling."""
    posterior = _gaussian_potential_posterior()
    with pytest.raises(ValueError, match=match):
        posterior.sample(
            (2,),
            method=method,
            init_strategy="proposal",
            method_parameters=method_parameters,
            show_progress_bars=False,
        )


@pytest.mark.mcmc
@pytest.mark.parametrize("step", ("hmc", "nuts"))
def test_pymc_target_accept_in_step_kwargs(step):
    """PyMC takes `target_accept` from the step kwargs, but not twice."""
    from sbi.samplers.mcmc.pymc_wrapper import PyMCSampler

    def build(**kwargs):
        return PyMCSampler(
            potential_fn=lambda theta: -0.5 * (theta**2).sum(axis=-1),
            initvals=np.zeros((1, 2)),
            step=step,
            draws=1,
            tune=1,
            chains=1,
            **kwargs,
        )

    assert build(step_kwargs={"target_accept": 0.95})._target_accept == 0.95
    with pytest.raises(ValueError, match="target_accept"):
        build(target_accept=0.9, step_kwargs={"target_accept": 0.95})
    with pytest.raises(ValueError, match="target_accept"):
        build(step_kwargs={"target_accept": 1.5})


@pytest.mark.mcmc
def test_pymc_rejects_unknown_step_kwargs():
    """Unknown PyMC step arguments fail with an error naming the step method."""
    from sbi.samplers.mcmc.pymc_wrapper import PyMCSampler

    sampler = PyMCSampler(
        potential_fn=lambda theta: -0.5 * (theta**2).sum(axis=-1),
        initvals=np.zeros((1, 2)),
        step="slice",
        draws=1,
        tune=1,
        chains=1,
        step_kwargs={"target_accept": 0.9},
    )
    with pytest.raises(ValueError, match="'slice' step method.*target_accept"):
        sampler.run()


def test_mcmc_posterior_parameters_method_parameters():
    """`MCMCPosteriorParameters` stores `method_parameters` and checks the type."""
    assert MCMCPosteriorParameters().method_parameters is None
    params = MCMCPosteriorParameters(method_parameters={"max_width": 3.0})
    assert params.method_parameters == {"max_width": 3.0}
    with pytest.raises(TypeError, match="method_parameters"):
        MCMCPosteriorParameters(method_parameters=[("max_width", 3.0)])  # type: ignore


def test_mcmc_posterior_without_method_parameters_attribute_samples():
    """Posteriors pickled before `method_parameters` existed still sample."""
    posterior = _gaussian_potential_posterior()
    del posterior.method_parameters
    samples = posterior.sample(
        (2,), warmup_steps=1, init_strategy="proposal", show_progress_bars=False
    )
    assert samples.shape == (2, 2)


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

    # The stored chains belong to two x; a single x cannot continue them.
    with pytest.raises(ValueError, match="sampled 2 x"):
        posterior.sample(
            (5,), x=x[1], init_strategy="latest_sample", show_progress_bars=False
        )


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
