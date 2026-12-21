# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import math
import warnings

import pytest
from torch import (
    allclose,
    arange,
    device,
    equal,
    exp,
    eye,
    isinf,
    isnan,
    ones,
    randint,
    randn,
    tensor,
    zeros,
)
from torch.distributions import MultivariateNormal, Normal, Uniform
from torch.nn import L1Loss

from sbi.analysis.plot import plot_tarp
from sbi.diagnostics.tarp import _run_tarp, check_tarp, get_tarp_references, run_tarp
from sbi.inference import NPE, EnsemblePosterior
from sbi.neural_nets import MAFConfig
from sbi.neural_nets.embedding_nets import FCEmbedding, PermutationInvariantEmbedding
from sbi.simulators import linear_gaussian
from sbi.utils import BoxUniform
from sbi.utils.metrics import l1, l2
from sbi.utils.torchutils import process_device


def generate_toy_gaussian(nsamples=100, nsims=100, ndims=5, covfactor=1.0):
    """adopted from the tarp paper page 7, section 4.1 Gaussian Toy Model
    correct case"""

    base_mean = Uniform(-5, 5)
    base_log_var = Uniform(-5, -1)

    locs = base_mean.sample((nsims, ndims))
    scales = exp(base_log_var.sample((nsims, ndims)))

    spdf = Normal(loc=locs, scale=covfactor * scales)
    tpdf = Normal(loc=locs, scale=scales)

    samples = spdf.sample((nsamples,))
    theta_prime = tpdf.sample()

    return theta_prime, samples


def biased_toy_gaussian(nsamples=100, nsims=100, ndims=5, covfactor=1.0):
    """Adopted from the TARP paper page 7, section 4.1 Gaussian Toy Model.
    Creates biased posteriors by shifting the posterior mean relative to truth."""

    base_mean = Uniform(-5, 5)
    base_log_var = Uniform(-5, -1)

    locs = base_mean.sample((nsims, ndims))
    scales = exp(base_log_var.sample((nsims, ndims)))

    # Bias: shift posterior mean by 5 standard deviations from truth.
    bias = 5.0 * scales

    spdf = Normal(loc=locs + bias, scale=covfactor * scales)  # biased posterior
    tpdf = Normal(loc=locs, scale=scales)  # true distribution

    samples = spdf.sample((nsamples,))
    theta_prime = tpdf.sample()

    return theta_prime, samples


@pytest.fixture
def accurate_samples():
    nsamples = 100  # samples per simulation
    nsims = 100
    ndims = 5

    return generate_toy_gaussian(nsamples, nsims, ndims)


@pytest.fixture
def underdispersed_samples():
    # too narrow, the overconfident case of the paper's Gaussian toy model (sec. 4.1)

    nsamples = 100  # samples per simulation
    nsims = 100
    ndims = 5

    return generate_toy_gaussian(nsamples, nsims, ndims, covfactor=0.25)


@pytest.fixture
def overdispersed_samples():
    # too wide, the underconfident case of the paper's Gaussian toy model (sec. 4.1)

    nsamples = 100  # samples per simulation
    nsims = 100
    ndims = 5

    return generate_toy_gaussian(nsamples, nsims, ndims, covfactor=4.0)


@pytest.fixture
def biased_samples():
    nsamples = 100  # samples per simulation
    nsims = 500
    ndims = 5

    return biased_toy_gaussian(nsamples, nsims, ndims, covfactor=2.0)


######################################################################
## test TARP library


def test_distances(accurate_samples):
    theta, samples = accurate_samples

    obs = l2(theta, samples)

    assert obs.shape == (100, 100)

    obs = l1(theta, samples)

    assert obs.shape == (100, 100)

    # difference in reductions
    l1loss = L1Loss(reduction="sum")  # sum across last axis AND batch
    broadcasted_theta = theta.expand(samples.shape[0], -1, -1)
    exp = l1loss(broadcasted_theta, samples)  # sum across last axis

    assert obs.shape != exp.shape  # gives the wrong shape

    # results including expansion
    theta_ = theta.expand(samples.shape[0], -1, -1)
    obs_ = l1(theta_, samples)

    assert allclose(obs, obs_)


######################################################################
## Reproduce Toy Examples in paper, see Section 4.1


@pytest.mark.parametrize("distance", (l1, l2))
@pytest.mark.parametrize("z_score_theta", (True, False))
def test_run_tarp_correct(distance, z_score_theta, accurate_samples):
    theta, samples = accurate_samples

    references = get_tarp_references(theta, samples)

    ecp, alpha = _run_tarp(
        samples,
        theta,
        references,
        distance=distance,
        z_score_theta=z_score_theta,
        num_bins=30,
    )

    assert allclose((ecp - alpha).abs().max(), zeros((1,)), atol=1e-1)
    assert (
        ecp - alpha
    ).abs().sum() < 1.0  # integral of residuals should vanish, fig.2 in paper


@pytest.mark.gpu
def test_run_tarp_correct_on_gpu_device(accurate_samples):
    z_score_theta = True
    distance = l2
    dev = device(process_device("gpu"))
    theta, samples = accurate_samples
    theta, samples = theta.to(dev), samples.to(dev)

    if dev.type == "cuda":
        with pytest.raises(NotImplementedError):
            # let's make sure the execution problem is still there
            # if torch fixes https://github.com/pytorch/pytorch/issues/69519
            # this context manager should ensure, the case fails
            # then we can fix the tarp code
            from torch import histogram

            histogram(zeros((3,)).to(dev), bins=4)

    references = get_tarp_references(theta, samples).to(dev)

    ecp, alpha = _run_tarp(
        samples,
        theta,
        references,
        distance=distance,
        z_score_theta=z_score_theta,
        num_bins=30,
    )

    assert allclose((ecp - alpha).abs().max(), zeros((1,), device=dev), atol=1e-1)
    assert (
        ecp - alpha
    ).abs().sum() < 1.05  # integral of residuals should vanish, fig.2 in paper

    atc, kspvals = check_tarp(ecp, alpha, num_tarp_samples=theta.shape[0])
    assert -0.75 < atc < 0.75, "TARP should not detect bias"
    assert kspvals > 0.05


@pytest.mark.parametrize("distance", (l1, l2))
def test_run_tarp_detect_overdispersed(distance, overdispersed_samples):
    theta, samples = overdispersed_samples
    references = get_tarp_references(theta, samples)

    ecp, alpha = _run_tarp(
        samples, theta, references, num_bins=30, z_score_theta=True, distance=distance
    )

    # TARP detects that this is NOT a correct representation of the posterior
    # hence we test for not allclose
    assert not allclose((ecp - alpha).abs().max(), zeros((1,)), atol=1e-1)
    assert (ecp - alpha).abs().sum() > 3.0  # integral is nonzero, fig.2 in paper


@pytest.mark.parametrize("distance", (l1, l2))
def test_run_tarp_detect_underdispersed(distance, underdispersed_samples):
    theta, samples = underdispersed_samples
    references = get_tarp_references(theta, samples)

    ecp, alpha = _run_tarp(
        samples, theta, references, num_bins=30, z_score_theta=True, distance=distance
    )

    # TARP detects that this is NOT a correct representation of the posterior
    # hence we test for not allclose
    assert not allclose((ecp - alpha).abs().max(), zeros((1,)), atol=1e-1)
    assert (ecp - alpha).abs().sum() > 3.0  # integral is nonzero, fig.2 in paper


@pytest.mark.parametrize("distance", (l1, l2))
def test_run_tarp_detect_bias(distance, biased_samples):
    theta, samples = biased_samples
    references = get_tarp_references(theta, samples)

    ecp, alpha = _run_tarp(
        samples, theta, references, distance=distance, z_score_theta=True
    )

    # TARP detects that this is NOT a correct representation of the posterior
    # hence we test for not allclose
    assert not allclose((ecp - alpha).abs().max(), zeros((1,)), atol=1e-1)
    assert (ecp - alpha).abs().sum() > 3.0  # integral is nonzero, fig.2 in paper


def test_run_tarp_alpha_grid_spans_unit_interval():
    """The alpha grid must span [0, 1] even if the coverage values do not."""
    num_posterior_samples, num_tarp_samples = 10, 100
    thetas = ones((num_tarp_samples, 1))
    references = zeros((num_tarp_samples, 1))

    # k of the 10 samples lie closer to the reference than theta, so the coverage
    # values are (k + u) / 11 for k in (3, 4, 6, 7) and u in [0, 1), all inside
    # [0.27, 0.73).
    samples = 2.0 * ones((num_posterior_samples, num_tarp_samples, 1))
    for idx, k in enumerate((3, 4, 6, 7) * (num_tarp_samples // 4)):
        samples[:k, idx] = 0.5

    ecp, alpha = _run_tarp(samples, thetas, references, num_bins=4)

    assert allclose(alpha, tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    assert allclose(ecp, tensor([0.0, 0.0, 0.5, 1.0, 1.0]))


def test_run_tarp_calibrated_with_few_posterior_samples():
    """ECP matches alpha for a calibrated posterior with few posterior samples.

    Without noise, the coverage values are k / 10 and the ECP at alpha = 0.9 is
    P(k < 9) = 9 / 11 for uniform k in 0, ..., 10.
    """
    num_posterior_samples, num_tarp_samples = 10, 2000
    # The posterior is the prior, which is calibrated when x carries no information.
    thetas = Normal(0.0, 1.0).sample((num_tarp_samples, 1))
    samples = Normal(0.0, 1.0).sample((num_posterior_samples, num_tarp_samples, 1))
    references = get_tarp_references(thetas, samples)

    ecp, alpha = _run_tarp(samples, thetas, references, num_bins=10)

    assert (ecp - alpha).abs().max() < 0.05


def test_run_tarp_calibrated_with_discrete_parameters():
    """ECP matches alpha when theta ties with posterior samples in distance."""
    num_tarp_samples = 2000
    # Bernoulli parameter, the posterior is the prior, one posterior sample.
    thetas = randint(0, 2, (num_tarp_samples, 1)).float()
    samples = randint(0, 2, (1, num_tarp_samples, 1)).float()

    ecp, alpha = _run_tarp(samples, thetas, zeros(num_tarp_samples, 1), num_bins=10)

    assert (ecp - alpha).abs().max() < 0.05


def test_check_tarp_correct(accurate_samples):
    """Test TARP on correct samples."""
    theta, samples = accurate_samples
    references = get_tarp_references(theta, samples)

    ecp, alpha = _run_tarp(samples, theta, references)
    atc, kspvals = check_tarp(ecp, alpha, num_tarp_samples=theta.shape[0])

    assert -0.75 < atc < 0.75, "TARP should not detect bias"
    assert kspvals > 0.05


def test_check_tarp_underdispersed(underdispersed_samples):
    """Test TARP on underdispersed samples."""
    theta, samples = underdispersed_samples
    references = get_tarp_references(theta, samples)

    ecp, alpha = _run_tarp(samples, theta, references, num_bins=30)
    atc, kspvals = check_tarp(ecp, alpha, num_tarp_samples=theta.shape[0])

    # TARP should detect that the posterior is underdispersed (atc < 0)
    assert atc < -0.05
    # and p-values should be relatively small
    assert kspvals < 0.05


def test_check_tarp_overdispersed(overdispersed_samples):
    theta, samples = overdispersed_samples
    references = get_tarp_references(theta, samples)

    ecp, alpha = _run_tarp(samples, theta, references, num_bins=50, z_score_theta=False)
    atc, kspvals = check_tarp(ecp, alpha, num_tarp_samples=theta.shape[0])

    assert atc > 0.02

    assert kspvals < 0.05  # samples are unlikely from the same PDF


def test_check_tarp_detect_bias(biased_samples):
    theta, samples = biased_samples
    references = get_tarp_references(theta, samples)

    ecp, alpha = _run_tarp(samples, theta, references, z_score_theta=True)
    _, kspvals = check_tarp(ecp, alpha, num_tarp_samples=theta.shape[0])

    # Unlike over/underdispersion, bias doesn't have a predictable ATC direction—
    # it depends on the geometry of bias vs reference points. So we only check
    # that the KS test rejects uniformity (the sum > 3.0 check is already covered
    # by test_run_tarp_detect_bias).
    assert kspvals < 0.05  # samples are unlikely from the same PDF


def test_check_tarp_false_alarm_rate_when_calibrated():
    """The p-value rejects a calibrated posterior in at most about 5% of runs.

    Few posterior samples make the counts behind the coverage values discrete; the
    test must still keep its level.
    """
    num_posterior_samples, num_tarp_samples, num_runs = 10, 500, 200
    pvals = []
    for _ in range(num_runs):
        thetas = Normal(0.0, 1.0).sample((num_tarp_samples, 1))
        samples = Normal(0.0, 1.0).sample((num_posterior_samples, num_tarp_samples, 1))
        references = get_tarp_references(thetas, samples)
        ecp, alpha = _run_tarp(samples, thetas, references)
        pvals.append(check_tarp(ecp, alpha, num_tarp_samples=num_tarp_samples)[1])

    assert (tensor(pvals) < 0.05).float().mean() <= 0.08


class _PriorAsPosterior:
    """Samples N(0, I) whatever x is: calibrated when theta ~ N(0, I) and x is noise."""

    def __init__(self, num_dims):
        self.num_dims = num_dims

    def sample_batched(self, sample_shape, x, show_progress_bars=False):
        return randn(*sample_shape, x.shape[0], self.num_dims)


def test_run_tarp_defaults_calibrated_in_high_dimensions():
    """With run_tarp's default references and z-scoring, the p-value keeps its level."""
    num_dims, num_tarp_samples, num_runs = 250, 100, 100
    pvals = []
    for _ in range(num_runs):
        thetas = randn(num_tarp_samples, num_dims)
        ecp, alpha = run_tarp(
            thetas,
            randn(num_tarp_samples, 3),
            _PriorAsPosterior(num_dims),  # type: ignore[arg-type]
            num_posterior_samples=10,
            show_progress_bar=False,
        )
        pvals.append(check_tarp(ecp, alpha, num_tarp_samples=num_tarp_samples)[1])

    assert (tensor(pvals) < 0.05).float().mean() <= 0.1


def test_check_tarp_detects_moderate_overdispersion():
    """A posterior 1.5 times too wide gives a small p-value."""
    theta, samples = generate_toy_gaussian(nsamples=100, nsims=500, covfactor=1.5)
    references = get_tarp_references(theta, samples)

    ecp, alpha = _run_tarp(samples, theta, references)
    atc, kspvals = check_tarp(ecp, alpha, num_tarp_samples=theta.shape[0])

    assert atc > 0
    assert kspvals < 0.05


def test_check_tarp_without_num_tarp_samples_warns_and_returns_nan(accurate_samples):
    theta, samples = accurate_samples
    ecp, alpha = _run_tarp(samples, theta, get_tarp_references(theta, samples))

    with pytest.warns(FutureWarning, match="num_tarp_samples"):
        atc, kspvals = check_tarp(ecp, alpha)

    assert -0.75 < atc < 0.75
    assert math.isnan(kspvals)


######################################################################
## Check TARP with SBI


def test_run_tarp_with_references_and_invalid_x():
    """User-given references are filtered like thetas when some xs are invalid."""

    num_dim = 2
    prior = BoxUniform(-ones(num_dim), ones(num_dim))

    def simulator(theta):
        return linear_gaussian(theta, zeros(num_dim), eye(num_dim))

    theta = prior.sample((200,))
    inferer = NPE(prior, show_progress_bars=False)
    inferer.append_simulations(theta, simulator(theta)).train(max_num_epochs=1)
    posterior = inferer.build_posterior()

    thetas = prior.sample((100,))
    xs = simulator(thetas)
    xs[0, 0] = float("nan")
    xs[1, 1] = float("inf")

    # Identifiable references: reference row i is thetas row i. If the filtering
    # mis-pairs them, the recorded pairing stops matching the valid rows.
    references = thetas.clone()
    seen = []

    def recording_distance(refs, thetas_):
        if not seen:
            seen.append(refs.clone())
        return l2(refs, thetas_)

    with pytest.warns(UserWarning, match="Found 1 NaNs and 1 Infs"):
        ecp, alpha = run_tarp(
            thetas,
            xs,
            posterior=posterior,
            references=references,
            num_posterior_samples=50,
            show_progress_bar=False,
            distance=recording_distance,
            z_score_theta=False,
        )

    is_valid = ~isnan(xs).any(dim=1) & ~isinf(xs).any(dim=1)
    assert equal(seen[0], thetas[is_valid])
    assert ecp.shape == alpha.shape


def _train_padded_trial_posterior(accepts_nan: bool = True, max_trials: int = 4):
    """Train a tiny NPE posterior on variable-length NaN-padded trials."""

    class _StrictEmbedding(PermutationInvariantEmbedding):
        accepts_nan_input = False

    prior = MultivariateNormal(zeros(2), eye(2))
    embedding_cls = PermutationInvariantEmbedding if accepts_nan else _StrictEmbedding
    embedding = embedding_cls(
        FCEmbedding(input_dim=2, output_dim=4, num_hiddens=8, num_layers=1),
        trial_net_output_dim=4,
        num_hiddens=8,
        output_dim=4,
    )
    theta = prior.sample((60,))
    n_trials = randint(1, max_trials + 1, (60,))
    x = theta[:, None] + randn(60, max_trials, 2)
    x[arange(max_trials)[None] >= n_trials[:, None]] = float("nan")
    trainer = NPE(
        prior,
        density_estimator=MAFConfig(embedding_net=embedding),
        show_progress_bars=False,
    )
    trainer.append_simulations(theta, x, exclude_invalid_x=False).train(
        max_num_epochs=1
    )
    return prior, trainer.build_posterior()


def _simulate_padded_trials(
    prior, num_sims: int, max_trials: int = 4, all_padded=False
):
    theta = prior.sample((num_sims,))
    high = max_trials if all_padded else max_trials + 1
    n_trials = randint(1, high, (num_sims,))
    x = theta[:, None] + randn(num_sims, max_trials, 2)
    x[arange(max_trials)[None] >= n_trials[:, None]] = float("nan")
    return theta, x


def test_run_tarp_keeps_nan_padded_and_pairs_references_on_inf():
    """NaN-padded rows stay (including references); only Inf rows are dropped."""
    prior, posterior = _train_padded_trial_posterior(accepts_nan=True)
    thetas, xs = _simulate_padded_trials(prior, num_sims=12, all_padded=True)
    xs[0, 0, 0] = float("inf")

    references = thetas.clone()
    seen = []

    def recording_distance(refs, thetas_):
        if not seen:
            seen.append(refs.clone())
        return l2(refs, thetas_)

    with pytest.warns(UserWarning, match="Found 1 Infs in the data"):
        ecp, alpha = run_tarp(
            thetas,
            xs,
            posterior=posterior,
            references=references,
            num_posterior_samples=10,
            show_progress_bar=False,
            distance=recording_distance,
            z_score_theta=False,
        )

    assert equal(seen[0], thetas[1:])
    assert ecp.shape == alpha.shape


def test_run_tarp_all_padded_no_warning():
    """run_tarp succeeds without warnings when every observation is NaN-padded."""
    prior, posterior = _train_padded_trial_posterior(accepts_nan=True)
    thetas, xs = _simulate_padded_trials(prior, num_sims=10, all_padded=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ecp, alpha = run_tarp(
            thetas,
            xs,
            posterior=posterior,
            num_posterior_samples=10,
            show_progress_bar=False,
        )

    assert ecp.shape == alpha.shape
    assert not any("ignored below" in str(w.message) for w in caught)


@pytest.mark.parametrize("invalid_kind", ["all_nan", "partial_nan"])
def test_run_tarp_nan_tolerant_raises_on_invalid_nan(invalid_kind):
    """Invalid NaN patterns raise ValueError instead of being silently dropped."""
    prior, posterior = _train_padded_trial_posterior(accepts_nan=True)
    thetas, xs = _simulate_padded_trials(prior, num_sims=6, all_padded=False)
    if invalid_kind == "all_nan":
        xs[0] = float("nan")
    else:
        xs[0, 0, 0] = float("nan")
        xs[0, 0, 1] = 0.0

    with pytest.raises(ValueError):
        run_tarp(
            thetas,
            xs,
            posterior=posterior,
            num_posterior_samples=10,
            show_progress_bar=False,
        )


def test_run_tarp_ensemble_nan_tolerance():
    """Ensembles keep NaN-padded rows only when every component accepts NaN."""
    prior, tolerant = _train_padded_trial_posterior(accepts_nan=True)
    _, strict = _train_padded_trial_posterior(accepts_nan=False)
    thetas, xs = _simulate_padded_trials(prior, num_sims=10, all_padded=False)
    xs[0, -1] = float("nan")
    xs[1] = randn(*xs[1].shape)
    seen = []

    def recording_distance(refs, thetas_):
        seen.append(thetas_.shape[0])
        return l2(refs, thetas_)

    all_tolerant = EnsemblePosterior([tolerant, tolerant])
    run_tarp(
        thetas,
        xs,
        posterior=all_tolerant,
        references=thetas.clone(),
        num_posterior_samples=10,
        show_progress_bar=False,
        distance=recording_distance,
        z_score_theta=False,
    )
    assert seen[-1] == 10

    mixed = EnsemblePosterior([tolerant, strict])
    with pytest.warns(UserWarning, match="Found .* NaNs and 0 Infs"):
        run_tarp(
            thetas,
            xs,
            posterior=mixed,
            references=thetas.clone(),
            num_posterior_samples=10,
            show_progress_bar=False,
            distance=recording_distance,
            z_score_theta=False,
        )
    assert seen[-1] < 10


@pytest.mark.slow
@pytest.mark.parametrize("method", [NPE])
def test_consistent_run_tarp_results_with_posterior(method):
    """Tests running inference and checking samples with tarp."""

    num_dim = 2
    # Unbounded: a box prior's sharp posterior edges would test the flow's fit instead.
    prior = MultivariateNormal(zeros(num_dim), eye(num_dim))

    num_simulations = 1500
    num_tarp_sims = 500
    num_posterior_samples = 1000

    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    inferer = method(prior, show_progress_bars=True, density_estimator=MAFConfig())

    theta = prior.sample((num_simulations,))
    x = simulator(theta)

    inferer.append_simulations(theta, x).train()
    posterior = inferer.build_posterior()

    thetas = prior.sample((num_tarp_sims,))
    xs = simulator(thetas)

    ecp, alpha = run_tarp(
        thetas,
        xs,
        posterior=posterior,
        num_posterior_samples=num_posterior_samples,
    )

    atc, kspvals = check_tarp(ecp, alpha, num_tarp_samples=num_tarp_sims)
    assert -0.1 < atc < 0.1
    assert kspvals > 0.05


# Test tarp plotting
@pytest.mark.parametrize("title", ["Correct", None])
def test_tarp_plotting(title: str, accurate_samples):
    theta, samples = accurate_samples
    references = get_tarp_references(theta, samples)

    ecp, alpha = _run_tarp(samples, theta, references)

    plot_tarp(ecp, alpha, title=title)
