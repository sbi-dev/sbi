# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import logging
import math
import warnings
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from nflows.transforms import PointwiseAffineTransform
from scipy.stats import gaussian_kde
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KernelDensity
from torch import Tensor, ones, zeros
from torch.distributions import AffineTransform, MultivariateNormal
from torch.distributions.transforms import IndependentTransform, identity_transform
from zuko.flows import UnconditionalTransform

from sbi.analysis import (
    conditional_corrcoeff,
    conditional_pairplot,
    eval_conditional_density,
    sensitivity_analysis,
)
from sbi.analysis.sensitivity_analysis import Destandardize
from sbi.inference import NPE
from sbi.neural_nets import classifier_nn, likelihood_nn, posterior_nn
from sbi.neural_nets.net_builders.vector_field_nets import (
    _compute_theta_standardization,
    _finite_z_score_stats,
)
from sbi.utils import BoxUniform, get_kde
from sbi.utils.sbiutils import (
    Standardize,
    clamp_and_warn,
    gradient_ascent,
    mcmc_transform,
    standardizing_net,
    standardizing_transform,
    standardizing_transform_zuko,
    warn_if_invalid_for_zscoring,
    z_score_parser,
    z_standardization,
)


def test_conditional_density_1d():
    """
    Test whether the conditional density matches analytical results for MVN.

    This uses a 3D joint and conditions on the last two values to generate a 1D
    conditional.
    """
    joint_mean = torch.zeros(3)
    joint_cov = torch.tensor([[1.0, 0.0, 0.7], [0.0, 1.0, 0.7], [0.7, 0.7, 1.0]])
    joint_dist = MultivariateNormal(joint_mean, joint_cov)

    condition_dim2 = torch.ones(2)
    full_condition = torch.ones(3)

    resolution = 100
    vals_to_eval_at = torch.linspace(-3, 3, resolution).unsqueeze(1)

    # Solution with sbi.
    probs = eval_conditional_density(
        density=joint_dist,
        condition=full_condition,
        limits=torch.tensor([[-3, 3], [-3, 3], [-3, 3]]),
        dim1=0,
        dim2=0,
        resolution=resolution,
    )
    probs_sbi = probs / torch.sum(probs)

    # Analytical solution.
    conditional_mean, conditional_cov = conditional_of_mvn(
        joint_mean, joint_cov, condition_dim2
    )
    conditional_dist = torch.distributions.MultivariateNormal(
        conditional_mean, conditional_cov
    )

    probs = torch.exp(conditional_dist.log_prob(vals_to_eval_at))
    probs_analytical = probs / torch.sum(probs)

    assert torch.all(torch.abs(probs_analytical - probs_sbi) < 1e-5)


def test_conditional_density_2d():
    """
    Test whether the conditional density matches analytical results for MVN.

    This uses a 3D joint and conditions on the last value to generate a 2D conditional.
    """
    joint_mean = torch.zeros(3)
    joint_cov = torch.tensor([[1.0, 0.0, 0.7], [0.0, 1.0, 0.7], [0.7, 0.7, 1.0]])
    joint_dist = MultivariateNormal(joint_mean, joint_cov)

    condition_dim2 = torch.ones(1)
    full_condition = torch.ones(3)

    resolution = 100
    vals_to_eval_at_dim1 = (
        torch.linspace(-3, 3, resolution).repeat(resolution).unsqueeze(1)
    )
    vals_to_eval_at_dim2 = torch.repeat_interleave(
        torch.linspace(-3, 3, resolution), resolution
    ).unsqueeze(1)
    vals_to_eval_at = torch.cat((vals_to_eval_at_dim1, vals_to_eval_at_dim2), axis=1)

    # Solution with sbi.
    probs = eval_conditional_density(
        density=joint_dist,
        condition=full_condition,
        limits=torch.tensor([[-3, 3], [-3, 3], [-3, 3]]),
        dim1=0,
        dim2=1,
        resolution=resolution,
    )
    probs_sbi = probs / torch.sum(probs)

    # Analytical solution.
    conditional_mean, conditional_cov = conditional_of_mvn(
        joint_mean, joint_cov, condition_dim2
    )
    conditional_dist = torch.distributions.MultivariateNormal(
        conditional_mean, conditional_cov
    )

    probs = torch.exp(conditional_dist.log_prob(vals_to_eval_at))
    probs = torch.reshape(probs, (resolution, resolution))
    probs_analytical = probs / torch.sum(probs)

    assert torch.all(torch.abs(probs_analytical - probs_sbi) < 1e-5)


def test_conditional_pairplot():
    """
    This only tests whether `conditional.pairplot()` runs without errors. If does not
    test its correctness. See `test_conditional_density_2d` for a test on
    `eval_conditional_density`, which is the core building block of
    `conditional.pairplot()`
    """
    d = MultivariateNormal(
        torch.tensor([0.6, 5.0]), torch.tensor([[0.1, 0.99], [0.99, 10.0]])
    )
    _ = conditional_pairplot(
        density=d,
        condition=torch.ones(1, 2),
        limits=torch.tensor([[-1.0, 1.0], [-30, 30]]),
    )


def conditional_of_mvn(
    loc: Tensor, cov: Tensor, condition: Tensor
) -> Tuple[Tensor, Tensor]:
    """
    Return the mean and cov of a conditional Gaussian.

    We assume that we always condition on the last variables.

    Args:
        loc: Mean of the joint distribution.
        cov: Covariance matrix of the joint distribution.
        condition: Condition. Should have less entries than `loc`.
    """

    num_of_condition_dims = loc.shape[0] - condition.shape[0]

    mean_1 = loc[:num_of_condition_dims]
    mean_2 = loc[num_of_condition_dims:]
    cov_11 = cov[:num_of_condition_dims, :num_of_condition_dims]
    cov_12 = cov[:num_of_condition_dims, num_of_condition_dims:]
    cov_22 = cov[num_of_condition_dims:, num_of_condition_dims:]

    precision_observed = torch.inverse(cov_22)
    residual = condition - mean_2
    precision_weighted_residual = torch.einsum(
        "ij, i -> j", precision_observed, residual
    )
    mean_shift = torch.mv(cov_12, precision_weighted_residual)
    conditional_mean = mean_1 + mean_shift

    prec_cov = torch.einsum("ji, kj -> ik", precision_observed, cov_12)
    cov_prec_cov = torch.einsum("ij, jk -> ik", cov_12, prec_cov)
    conditional_cov = cov_11 - cov_prec_cov

    return conditional_mean, conditional_cov


@pytest.mark.parametrize("corr", (0.99, 0.95, 0.0))
def test_conditional_corrcoeff(corr):
    """
    Test whether the conditional correlation coefficient is computed correctly.
    """
    d = MultivariateNormal(
        torch.tensor([0.6, 5.0]), torch.tensor([[0.1, corr], [corr, 10.0]])
    )
    estimated_corr = conditional_corrcoeff(
        density=d,
        condition=torch.ones(1, 2),
        limits=torch.tensor([[-2.0, 3.0], [-70, 90]]),
        resolution=500,
    )[0, 1]

    assert torch.abs(corr - estimated_corr) < 1e-3


def test_average_cond_coeff_matrix():
    d = MultivariateNormal(
        torch.tensor([10.0, 5, 1]),
        torch.tensor([[100.0, 30.0, 0], [30.0, 10.0, 0], [0, 0, 1.0]]),
    )
    cond_mat = conditional_corrcoeff(
        density=d,
        condition=torch.zeros(1, 3),
        limits=torch.tensor([[-60.0, 60.0], [-20, 20], [-7, 7]]),
        resolution=500,
    )
    corr_dim12 = torch.sqrt(torch.tensor(30.0**2 / 100.0 / 10.0))
    gt_matrix = torch.tensor([
        [1.0, corr_dim12, 0.0],
        [corr_dim12, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    assert (torch.abs(gt_matrix - cond_mat) < 1e-3).all()


@pytest.mark.parametrize("snpe_method", ("snpe_c",))
def test_gaussian_transforms(snpe_method: str, plot_results: bool = False):
    """
    Tests whether the product between proposal and posterior is computed correctly.

    This test initializes two MoGs with two components each. It then evaluates
    their product by simply multiplying the probabilities of the two. The result is
    compared to the product of two MoGs as implemented in NPE-C (APT).

    Args:
        snpe_method: String indicating method to test.
        plot_results: Whether to plot the products of the distributions.
    """

    class MoG:
        def __init__(self, means, preds, logits):
            self._means = means
            self._preds = preds
            self._logits = logits

        def log_prob(self, theta):
            probs = zeros(theta.shape[0])
            for m, p, logit in zip(
                self._means, self._preds, self._logits, strict=False
            ):
                mvn = MultivariateNormal(m, p)
                weighted_prob = torch.exp(mvn.log_prob(theta)) * logit
                probs += weighted_prob
            return probs

    # Build a grid on which to evaluate the densities.
    bound = 5.0
    theta_range = torch.linspace(-bound, bound, 100)
    theta1_grid, theta2_grid = torch.meshgrid(theta_range, theta_range)
    theta_grid = torch.stack([theta1_grid, theta2_grid])
    theta_grid_flat = torch.reshape(theta_grid, (2, 100**2))

    # Generate two MoGs.
    means1 = torch.tensor([[2.0, 2.0], [-2.0, -2.0]])
    covs1 = torch.stack([0.5 * torch.eye(2), torch.eye(2)])
    weights1 = torch.tensor([0.3, 0.7])

    means2 = torch.tensor([[2.0, -2.2], [-2.0, 1.9]])
    covs2 = torch.stack([0.6 * torch.eye(2), 0.9 * torch.eye(2)])
    weights2 = torch.tensor([0.6, 0.4])

    mog1 = MoG(means1, covs1, weights1)
    mog2 = MoG(means2, covs2, weights2)

    # Evaluate the product of their pdfs by evaluating them separately and multiplying.
    probs1_raw = mog1.log_prob(theta_grid_flat.T)
    probs1 = torch.reshape(probs1_raw, (100, 100))

    probs2_raw = mog2.log_prob(theta_grid_flat.T)
    probs2 = torch.reshape(probs2_raw, (100, 100))

    probs_mult = probs1 * probs2

    # Set up a NPE object in order to use the
    # `_automatic_posterior_transformation()`.
    prior = BoxUniform(-5 * ones(2), 5 * ones(2))
    # Testing new z-score arg options.
    density_estimator = posterior_nn("mdn", z_score_theta=None, z_score_x=None)
    inference = NPE(prior=prior, density_estimator=density_estimator)
    theta_ = torch.rand(100, 2)
    x_ = torch.rand(100, 2)
    _ = inference.append_simulations(theta_, x_).train(max_num_epochs=1)
    inference._set_prior_state()

    precs1 = torch.inverse(covs1)
    precs2 = torch.inverse(covs2)

    # `.unsqueeze(0)` is needed because the method requires a batch dimension.
    logits_pp, means_pp, _, covs_pp = inference._automatic_posterior_transformation(
        torch.log(weights1.unsqueeze(0)),
        means1.unsqueeze(0),
        precs1.unsqueeze(0),
        torch.log(weights2.unsqueeze(0)),
        means2.unsqueeze(0),
        precs2.unsqueeze(0),
    )

    # Normalize weights.
    logits_pp_norm = logits_pp - torch.logsumexp(logits_pp, dim=-1, keepdim=True)
    weights_pp = torch.exp(logits_pp_norm)

    # Evaluate the product of the two distributions.
    mog_apt = MoG(means_pp[0], covs_pp[0], weights_pp[0])

    probs_apt_raw = mog_apt.log_prob(theta_grid_flat.T)
    probs_apt = torch.reshape(probs_apt_raw, (100, 100))

    # Compute the error between the two methods.
    norm_probs_mult = probs_mult / torch.max(probs_mult)
    norm_probs3_ = probs_apt / torch.max(probs_apt)
    error = torch.abs(norm_probs_mult - norm_probs3_)

    assert torch.max(error) < 1e-5

    if plot_results:
        _, ax = plt.subplots(1, 4, figsize=(16, 4))

        ax[0].imshow(probs1, extent=[-bound, bound, -bound, bound])
        ax[0].set_title("p_1")
        ax[1].imshow(probs2, extent=[-bound, bound, -bound, bound])
        ax[1].set_title("p_2")
        ax[2].imshow(probs_mult, extent=[-bound, bound, -bound, bound])
        ax[3].imshow(probs_apt, extent=[-bound, bound, -bound, bound])
        if snpe_method == "snpe_c":
            ax[2].set_title("p_1 * p_2")
            ax[3].set_title("APT")
        elif snpe_method == "snpe_a":
            ax[2].set_title("p_1 / p_2")
            ax[3].set_title("NPE-A")

        plt.show()


@pytest.mark.parametrize(
    "transform",
    (
        None,
        identity_transform,
        IndependentTransform(identity_transform, reinterpreted_batch_ndims=1),
    ),
)
@pytest.mark.parametrize(
    "sample_weights",
    (True, False),
)
@pytest.mark.parametrize(
    "bandwidth",
    ("cv", "scott"),
)
def test_kde(bandwidth, transform, sample_weights):
    num_dim = 3
    num_samples = 100
    num_draws = 10
    dist = torch.distributions.MultivariateNormal(
        torch.zeros(num_dim), torch.eye(num_dim)
    )
    samples = dist.sample((num_samples,))

    kde = get_kde(
        samples,
        bandwidth=bandwidth,
        transform=transform,
        sample_weights=torch.rand(num_samples) if sample_weights else None,
    )

    kde_samples = kde.sample((num_draws,))
    kde_vals = kde.log_prob(kde_samples)

    assert kde_samples.shape == torch.Size((num_draws, num_dim))
    assert kde_vals.shape == torch.Size((num_draws,))


@pytest.mark.parametrize(
    "cluster_offset, num_samples, num_dim",
    [
        (10.0, 400, 1),  # Best bandwidth below the first grid.
        (100.0, 400, 1),  # Best bandwidth far below the first grid.
        (0.0, 40, 5),  # Best bandwidth above the first grid.
    ],
)
def test_kde_cv_bandwidth_matches_fine_grid(cluster_offset, num_samples, num_dim):
    """The selected bandwidth must match a cross-validation over a fine grid."""
    signs = torch.arange(num_samples).unsqueeze(1) % 2 * 2 - 1
    samples = torch.randn(num_samples, num_dim) + cluster_offset * signs

    kde = get_kde(samples, bandwidth="cv")

    reference = GridSearchCV(
        KernelDensity(), {"bandwidth": np.geomspace(0.05, 2.0, 60)}, cv=20
    ).fit(samples.numpy())
    ratio = kde.kde.bandwidth / reference.best_params_["bandwidth"]
    assert 0.8 < ratio < 1.25


def test_kde_cv_bandwidth_invariant_to_offsets_between_dims():
    samples = torch.randn(400, 2)
    offset = torch.tensor([0.0, 100.0])

    bandwidth = get_kde(samples, bandwidth="cv").kde.bandwidth
    bandwidth_offset = get_kde(samples + offset, bandwidth="cv").kde.bandwidth

    assert bandwidth_offset == pytest.approx(bandwidth, rel=1e-3)


# sklearn warns about log(0) for zero weights.
@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_kde_cv_bandwidth_ignores_samples_with_zero_weight():
    samples = torch.randn(200, 1)
    outliers = 0.05 * torch.randn(200, 1) + 30.0
    # Zero weights first, so that whole cross-validation folds have zero weight.
    weights = torch.cat([torch.zeros(200), torch.ones(200)])

    kde = get_kde(torch.cat([outliers, samples]), "cv", sample_weights=weights)

    ratio = kde.kde.bandwidth / get_kde(samples, "cv").kde.bandwidth
    assert 0.8 < ratio < 1.25


def test_kde_cv_bandwidth_ignores_duplicated_samples():
    # Resampled populations, as in SMCABC, contain exact copies of samples.
    samples = torch.randn(100, 1)

    bandwidth = get_kde(samples, "cv").kde.bandwidth
    bandwidth_duplicated = get_kde(samples.repeat(2, 1), "cv").kde.bandwidth

    assert bandwidth_duplicated == pytest.approx(bandwidth, rel=1e-6)


@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_kde_cv_bandwidth_falls_back_for_concentrated_weights():
    # With 200 samples and 20 folds, 10 positive weights fill only the first fold.
    samples = torch.randn(200, 1)
    weights = torch.cat([torch.ones(10), torch.zeros(190)])

    with pytest.warns(UserWarning, match="concentrated on too few samples"):
        kde = get_kde(samples, "cv", sample_weights=weights)

    assert kde.kde.bandwidth == get_kde(samples, "cv").kde.bandwidth


def _correlated_samples(num_samples: int, stds: list, rho: float) -> Tensor:
    """Return Gaussian samples with the given stds and pairwise correlation rho."""
    num_dim = len(stds)
    corr = torch.full((num_dim, num_dim), rho) + (1 - rho) * torch.eye(num_dim)
    cov = torch.tensor(stds).outer(torch.tensor(stds)) * corr
    return torch.randn(num_samples, num_dim) @ torch.linalg.cholesky(cov).T


def _heuristic_factor(bandwidth: str, num_samples: float, num_dim: int) -> float:
    """Return the dimensionless factor of Scott's or Silverman's rule."""
    if bandwidth == "scott":
        return num_samples ** (-1 / (num_dim + 4))
    return (num_samples * (num_dim + 2) / 4) ** (-1 / (num_dim + 4))


@pytest.mark.parametrize("bandwidth", ("scott", "silvermann"))
@pytest.mark.parametrize("scale", (1e-3, 1e3))
def test_kde_heuristic_bandwidth_is_scale_equivariant(bandwidth, scale):
    """For y = c * x, the KDE of y must satisfy p_y(c * q) = p_x(q) / c^d."""
    samples = _correlated_samples(1000, [1.0, 1.0], 0.0)
    query = _correlated_samples(50, [1.0, 1.0], 0.0)

    log_p = get_kde(samples, bandwidth=bandwidth).log_prob(query)
    log_p_scaled = get_kde(samples * scale, bandwidth=bandwidth).log_prob(query * scale)

    assert torch.allclose(log_p_scaled, log_p - 2 * math.log(scale), atol=1e-3)


@pytest.mark.parametrize(
    "bandwidth, scipy_rule", (("scott", "scott"), ("silvermann", "silverman"))
)
@pytest.mark.parametrize("std", (1e-2, 1e2))
def test_kde_heuristic_matches_scipy_1d(bandwidth, scipy_rule, std):
    """In 1D all conventions agree: h = std * factor, as in scipy's gaussian_kde."""
    samples = _correlated_samples(500, [std], 0.0)
    query = torch.linspace(-3, 3, 20).unsqueeze(1) * std

    reference = gaussian_kde(samples.T.double().numpy(), bw_method=scipy_rule)
    log_p = get_kde(samples, bandwidth=bandwidth).log_prob(query)

    assert np.allclose(
        log_p.numpy(), reference.logpdf(query.T.double().numpy()), atol=1e-3
    )


@pytest.mark.parametrize(
    "stds, rho", (([1.0, 100.0], 0.9), ([0.01, 1.0, 100.0], 0.5), ([1.0, 1.0], 0.999))
)
def test_kde_heuristic_matches_scipy_for_correlated_samples(stds, rho):
    """The kernel covariance is factor^2 times the sample covariance, as in scipy."""
    samples = _correlated_samples(1000, stds, rho)
    query = _correlated_samples(100, stds, rho)

    reference = gaussian_kde(samples.T.double().numpy(), bw_method="scott")
    log_p = get_kde(samples, bandwidth="scott").log_prob(query)

    assert np.allclose(
        log_p.numpy(), reference.logpdf(query.T.double().numpy()), atol=1e-3
    )


# sklearn warns about log(0) for zero weights.
@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_kde_heuristic_matches_scipy_for_weighted_samples():
    """Weighted mean and covariance, and n_eff = (sum w)^2 / sum w^2, as in scipy."""
    samples = _correlated_samples(1000, [1.0, 10.0], 0.8)
    weights = torch.distributions.Dirichlet(0.3 * torch.ones(1000)).sample()
    weights[:10] = 0.0  # Zero-weight samples must act as if they were removed.
    query = _correlated_samples(100, [1.0, 10.0], 0.8)

    # scipy's logpdf is NaN for zero weights, so its reference drops those samples.
    kept = weights > 0
    reference = gaussian_kde(
        samples[kept].T.double().numpy(),
        bw_method="scott",
        weights=weights[kept].double().numpy(),
    )
    log_p = get_kde(samples, bandwidth="scott", sample_weights=weights).log_prob(query)

    assert np.allclose(
        log_p.numpy(), reference.logpdf(query.T.double().numpy()), atol=1e-3
    )


@pytest.mark.parametrize("bandwidth", ("scott", "silvermann"))
@pytest.mark.parametrize("constant", ("exact", "up_to_rounding"))
def test_kde_heuristic_keeps_constant_dimensions_unscaled(bandwidth, constant):
    """A constant dimension, also up to rounding, keeps the kernel width `factor`:
    finite log probs off the constant value, no point mass from a zero variance."""
    num_samples = 300
    if constant == "exact":
        level, column = 3.0, torch.full((num_samples, 1), 3.0)
    else:
        # Values one float32 step apart around 1e4: a spread of pure rounding.
        level = 1e4
        column = level + torch.randint(0, 2, (num_samples, 1)) * 2.0**-10
    samples = torch.cat([_correlated_samples(num_samples, [5.0], 0.0), column], dim=1)
    factor = _heuristic_factor(bandwidth, num_samples, 2)

    kde = get_kde(samples, bandwidth=bandwidth)

    on, off = torch.tensor([[1.0, level]]), torch.tensor([[1.0, level + 0.05]])
    assert torch.isfinite(kde.log_prob(off)).all()
    assert torch.allclose(
        kde.log_prob(off) - kde.log_prob(on),
        torch.tensor(-0.5 * (0.05 / factor) ** 2),
        atol=1e-3,
    )
    assert torch.isfinite(kde.sample(100)).all()


@pytest.mark.parametrize("case", ("collinear", "more_dims_than_samples"))
def test_kde_heuristic_singular_covariance_falls_back_to_spread(case):
    """A singular sample covariance gives a scale-equivariant KDE and a warning,
    not an error and not a NaN."""
    if case == "collinear":
        x = torch.randn(500, 1)
        samples = torch.cat([x, 100.0 * x], dim=1)
    else:
        samples = torch.randn(3, 5)
    query = samples[:2] + 0.1 * samples.std(0)

    with pytest.warns(UserWarning, match="singular"):
        log_p = get_kde(samples, bandwidth="scott").log_prob(query)
    with pytest.warns(UserWarning, match="singular"):
        log_p_scaled = get_kde(1e3 * samples, bandwidth="scott").log_prob(1e3 * query)

    assert torch.isfinite(log_p).all()
    num_dim = samples.shape[1]
    assert torch.allclose(log_p_scaled, log_p - num_dim * math.log(1e3), atol=1e-3)


@pytest.mark.parametrize("bandwidth", ("scott", "silvermann"))
def test_kde_heuristic_with_transform_is_normalized(bandwidth):
    """With a user transform, log_prob includes its Jacobian, so the density of a
    bounded parameter integrates to one, and samples stay in the bounds."""
    upper = 1e-3
    prior = BoxUniform(torch.zeros(1), upper * torch.ones(1))
    samples = upper * torch.distributions.Beta(2.0, 5.0).sample((500, 1))

    kde = get_kde(samples, bandwidth=bandwidth, transform=mcmc_transform(prior))

    edges = torch.linspace(0, upper, 20_001, dtype=torch.float64)
    midpoints = ((edges[:-1] + edges[1:]) / 2).unsqueeze(1).float()
    integral = kde.log_prob(midpoints).double().exp().sum() * (upper / 20_000)
    assert integral.item() == pytest.approx(1.0, abs=1e-3)
    kde_samples = kde.sample(1000)
    assert ((kde_samples > 0) & (kde_samples < upper)).all()


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_kde_heuristic_samples_match_log_prob(dtype):
    """Samples follow the density of log_prob: their covariance is the sample
    covariance plus the kernel covariance factor^2 * cov, for float32 and float64."""
    samples = _correlated_samples(400, [1.0, 50.0], 0.95).to(dtype)

    kde = get_kde(samples, bandwidth="scott")
    kde_samples = kde.sample(200_000).double()

    cov = torch.cov(samples.T.double())
    expected = cov * (399 / 400) + _heuristic_factor("scott", 400, 2) ** 2 * cov
    std = expected.diagonal().sqrt()
    assert torch.allclose(
        torch.cov(kde_samples.T) / std.outer(std), expected / std.outer(std), atol=0.01
    )
    assert torch.isfinite(kde.log_prob(samples[:5])).all()


@pytest.mark.parametrize("z_score", (None, "none", "independent", "structured"))
def test_build_z_scored_embedding_net(z_score):
    """Prepends a z-scoring layer only when asked, and never copies the net."""
    from sbi.utils.sbiutils import build_z_scored_embedding_net, standardizing_net

    batch = 3.0 + 2.0 * torch.randn(50, 4)
    embedding_net = torch.nn.Linear(4, 2)

    net = build_z_scored_embedding_net(batch, z_score, embedding_net)

    if z_score in (None, "none"):
        assert net is embedding_net
    else:
        assert isinstance(net, torch.nn.Sequential)
        assert net[1] is embedding_net
        expected = standardizing_net(batch, structured_dims=z_score == "structured")
        torch.testing.assert_close(net[0](batch), expected(batch))


def test_z_scored_embedding_net_old_import_paths():
    """The classifier and restriction-estimator names keep working."""
    from sbi.neural_nets.net_builders.classifier import (
        build_z_scored_embedding_net as classifier_helper,
    )
    from sbi.utils.restriction_estimator import build_input_layer
    from sbi.utils.sbiutils import build_z_scored_embedding_net

    assert classifier_helper is build_z_scored_embedding_net
    embedding_net = torch.nn.Identity()
    net = build_input_layer(
        batch_theta=torch.randn(20, 3),
        z_score_theta="none",
        embedding_net_theta=embedding_net,
    )
    assert net is embedding_net


@pytest.mark.parametrize(
    "builder_name",
    ["build_maf", "build_zuko_maf", "build_mdn", "build_mlp_classifier"],
)
def test_transform_to_unconstrained_raises_for_the_condition(builder_name):
    """The condition has no distribution to derive the transform from, so the
    builders raise instead of building without it."""
    from sbi.neural_nets import net_builders

    build = getattr(net_builders, builder_name)
    theta, x = torch.rand(20, 3), torch.rand(20, 2)
    with pytest.raises(ValueError, match="transform_to_unconstrained"):
        build(theta, x, z_score_y="transform_to_unconstrained")


def test_restriction_estimator_input_rejects_transform_to_unconstrained():
    from sbi.utils.restriction_estimator import build_input_layer

    with pytest.raises(ValueError, match="transform_to_unconstrained"):
        build_input_layer(torch.randn(20, 3), "transform_to_unconstrained")


@pytest.mark.parametrize(
    "z_x",
    [
        None,
        "none",
        "independent",
        "structured",
        "transform_to_unconstrained",
        pytest.param(
            "invalid_value",
            marks=pytest.mark.xfail(
                raises=ValueError,
                reason="Invalid z-scoring option should raise ValueError.",
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "z_theta",
    [
        None,
        "none",
        "independent",
        "structured",
        "transform_to_unconstrained",
        pytest.param(
            "invalid_value",
            marks=pytest.mark.xfail(
                raises=ValueError,
                reason="Invalid z-scoring option should raise ValueError.",
            ),
        ),
    ],
)
def test_z_score_parser(z_x, z_theta):
    """Test the z_score_parser function."""
    result_x = z_score_parser(z_x)
    result_theta = z_score_parser(z_theta)

    assert result_x is not None, f"z_score_parser({z_x}) returned None"
    assert result_theta is not None, f"z_score_parser({z_theta}) returned None"


@pytest.mark.parametrize("z_score_flag", (True, False))
def test_z_score_parser_rejects_bool(z_score_flag):
    """Booleans were deprecated in v0.18.0 and are no longer accepted."""
    with pytest.raises(ValueError, match="Invalid z-scoring option"):
        z_score_parser(z_score_flag)


@pytest.mark.parametrize("layer_cls", (Standardize, Destandardize))
def test_mean_and_std_follow_dtype_cast(layer_cls):
    """`mean` and `std` must be the buffers that `.to()` casts, not stale copies."""
    layer = layer_cls(torch.zeros(2), torch.ones(2)).double()

    assert layer.mean.dtype == layer.std.dtype == torch.float64


@pytest.mark.parametrize(
    "z_x",
    [
        None,
        "none",
        "independent",
        "structured",
        "transform_to_unconstrained",
    ],
)
@pytest.mark.parametrize(
    "z_theta",
    [
        None,
        "none",
        "independent",
        "structured",
        "transform_to_unconstrained",
    ],
)
@pytest.mark.parametrize("build_fn", [likelihood_nn, posterior_nn, classifier_nn])
def test_z_scoring_structured(z_x, z_theta, build_fn):
    """Test z-scoring args across architectures and ensure correct input shapes."""
    batch_dim, num_dim = 10, 3
    dist = BoxUniform(low=-2 * torch.ones(num_dim), high=2 * torch.ones(num_dim))
    theta = dist.sample((batch_dim,))
    x = dist.sample((batch_dim,))

    models = [
        "mdn",
        "made",
        "maf",
        "nsf",
        "zuko_nice",
        "zuko_nsf",
        "zuko_maf",
        "zuko_ncsf",
        "zuko_bpf",
        "maf_rqs",
        "zuko_sospf",
        "zuko_naf",
        "zuko_unaf",
        "zuko_gf",
    ]

    if build_fn == likelihood_nn:
        models.append("mnle")
    elif build_fn == classifier_nn:
        models = ["linear", "mlp", "resnet"]

    # `transform_to_unconstrained` is only implemented on the modeled side of
    # the conditional Zuko builders and the MDN. The factories build a per-model
    # config, which offers the option only there and raises everywhere else,
    # rather than letting `z_score_parser` turn it into a silent no-op. The
    # factories map the *modeled* variable's z-scoring to the builder's
    # z_score_x: theta for posterior_nn and classifier_nn, x for likelihood_nn.
    modeled_z = z_x if build_fn == likelihood_nn else z_theta
    condition_z = z_theta if build_fn == likelihood_nn else z_x

    for model in models:
        if model == "mnle":
            x_cont, x_disc = x[:, :-1], torch.randint(0, 2, (batch_dim, 1)).float()
            model_x = torch.cat([x_cont, x_disc], dim=1)
        else:
            model_x = x

        implements_transform = model.startswith("zuko") or model == "mdn"

        # The factories reject a setting the chosen model does not use, so only
        # the ones this model has are passed.
        kwargs = {
            "model": model,
            "z_score_theta": z_theta,
            "z_score_x": z_x,
        }
        if model != "linear":
            kwargs["hidden_features"] = 8
        if build_fn in [likelihood_nn, posterior_nn]:
            if model not in ("mdn", "made"):
                kwargs["num_transforms"] = 1
            # `x_dist` is read only by the unconstrained transform.
            if modeled_z == "transform_to_unconstrained" and implements_transform:
                kwargs["x_dist"] = dist

        # NCSF models data on [-pi, pi), so its config offers no z-score. An
        # argument left at the factory default gives way to that.
        if model == "zuko_ncsf" and modeled_z in (
            "structured",
            "transform_to_unconstrained",
        ):
            with pytest.raises(ValueError, match="z_score_input"):
                build_fn(**kwargs)(theta, model_x)
            continue

        unsupported = (
            modeled_z == "transform_to_unconstrained" and not implements_transform
        ) or condition_z == "transform_to_unconstrained"
        if unsupported:
            with pytest.raises(ValueError, match="transform_to_unconstrained"):
                build_fun = build_fn(**kwargs)
                build_fun(theta, model_x)
            continue

        build_fun = build_fn(**kwargs)
        estimator = build_fun(theta, model_x)

        if build_fn == posterior_nn:
            assert estimator.log_prob(theta.unsqueeze(0), model_x).shape == (
                1,
                batch_dim,
            )
        elif build_fn == likelihood_nn:
            assert estimator.log_prob(model_x.unsqueeze(0), theta).shape == (
                1,
                batch_dim,
            )
        else:
            assert estimator(theta, model_x).shape[0] == batch_dim

    assert sensitivity_analysis.Destandardize(0, 1)

    # # Uncomment to plot the generated signal.
    # import matplotlib.pyplot as plt
    # plt.figure(figsize=(12,4))
    # plt.subplot(1,3,1)
    # plt.plot(x.T)
    # plt.title('original')

    # z_net = utils.standardizing_net(t_batch, structured_dims=False)
    # x_zindep = z_net(t_batch)
    # plt.subplot(1,3,2)
    # plt.plot(x_zindep.T);
    # plt.title('z-scored: independent dims')

    # z_net = utils.standardizing_net(t_batch, structured_dims=True)
    # x_zstructured = z_net(t_batch)
    # plt.subplot(1,3,3)
    # plt.plot(x_zstructured.T)
    # plt.title('z-scored: structured dims');
    # plt.show()


@pytest.mark.parametrize("event_shape", [(1, 6, 6), (3, 6, 6), (2, 18)])
def test_structured_z_scoring_gives_unit_variance(event_shape):
    """Structured z-scoring also counts the spread between simulations, so the
    z-scored batch has std one, whatever the event shape."""
    levels = torch.randn(50, *[1] * len(event_shape)) * 10.0
    batch = torch.randn(50, *event_shape) + levels

    t_mean, t_std = z_standardization(batch, structured_dims=True)
    z_net = standardizing_net(batch, structured_dims=True)

    assert torch.allclose(((batch - t_mean) / t_std).std(), torch.tensor(1.0))
    assert torch.allclose(z_net(batch).std(), torch.tensor(1.0))


@pytest.mark.parametrize(
    "builder_name",
    [
        "build_made",
        "build_maf",
        "build_maf_rqs",
        "build_nsf",
        "build_linear_classifier",
        "build_mlp_classifier",
        "build_resnet_classifier",
    ],
)
def test_transform_to_unconstrained_raises_for_unsupported_builders(builder_name):
    """nflows and ratio-classifier builders raise a clear error for
    `transform_to_unconstrained` instead of silently building a model without the
    reparametrization. MDN supports it and is excluded."""
    from sbi.neural_nets.net_builders import flow as flow_builders
    from sbi.neural_nets.net_builders.classifier import (
        build_linear_classifier,
        build_mlp_classifier,
        build_resnet_classifier,
    )

    builders = {
        "build_made": flow_builders.build_made,
        "build_maf": flow_builders.build_maf,
        "build_maf_rqs": flow_builders.build_maf_rqs,
        "build_nsf": flow_builders.build_nsf,
        "build_linear_classifier": build_linear_classifier,
        "build_mlp_classifier": build_mlp_classifier,
        "build_resnet_classifier": build_resnet_classifier,
    }
    theta, x = torch.rand(20, 3), torch.rand(20, 2)
    with pytest.raises(ValueError, match="transform_to_unconstrained"):
        builders[builder_name](theta, x, z_score_x="transform_to_unconstrained")


def test_transform_to_unconstrained_raises_for_zuko_unconditional():
    """The unconditional Zuko builder also raises rather than silently no-op-ing
    (it has no prior to derive the bijection from)."""
    from sbi.neural_nets.net_builders.flow import build_zuko_unconditional_flow

    x = torch.rand(20, 3)
    with pytest.raises(ValueError, match="unconditional"):
        build_zuko_unconditional_flow("MAF", x, z_score_x="transform_to_unconstrained")


@pytest.mark.parametrize("estimator_type", ["flow", "score"])
def test_transform_to_unconstrained_raises_for_vector_field(estimator_type):
    """Vector-field configs reject unsupported input transforms."""
    from sbi.neural_nets import FlowMatchingConfig, VEScoreConfig

    config_cls = FlowMatchingConfig if estimator_type == "flow" else VEScoreConfig
    with pytest.raises(ValueError, match="transform_to_unconstrained"):
        config_cls(z_score_input="transform_to_unconstrained")


class TestWarnIfInvalidForZscoring:
    """Test warn_if_invalid_for_zscoring function."""

    def test_normal_data_no_warning(self):
        """Test that normal data produces no warning."""
        x = torch.randn(1000, 3)
        # Should not warn
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            warn_if_invalid_for_zscoring(x)
            assert len(w) == 0, f"Unexpected warning: {w[0].message if w else ''}"

    def test_constant_feature_warns(self):
        """Test that constant features produce a warning."""
        x = torch.randn(100, 2)
        x[:, 1] = 5.0  # Make second dimension constant

        with pytest.warns(UserWarning, match="constant values"):
            warn_if_invalid_for_zscoring(x)

    def test_extreme_outlier_warns(self):
        """Test that extreme outliers produce a warning."""
        x = torch.randn(1000, 2)
        x[0, 0] = 10000.0  # Add extreme outlier to first dimension

        with pytest.warns(UserWarning, match="extreme outliers"):
            warn_if_invalid_for_zscoring(x)

    def test_single_sample_warns(self):
        """Test that single sample produces a warning."""
        x = torch.randn(1, 3)

        with pytest.warns(UserWarning, match="Only one data sample"):
            warn_if_invalid_for_zscoring(x)

    def test_custom_iqr_factor(self):
        """Test that custom IQR factor works."""
        x = torch.randn(1000, 2)
        x[0, 0] = 20.0  # Moderate outlier (~20 std from mean for N(0,1))

        # Should not warn with very high factor
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            warn_if_invalid_for_zscoring(x, outlier_iqr_factor=50.0)
            outlier_warnings = [wi for wi in w if "extreme outliers" in str(wi.message)]
            assert len(outlier_warnings) == 0

        # Should warn with low factor
        with pytest.warns(UserWarning, match="extreme outliers"):
            warn_if_invalid_for_zscoring(x, outlier_iqr_factor=5.0)

    def test_identifies_correct_dimensions(self):
        """Test that the warning identifies the correct problematic dimensions."""
        x = torch.randn(1000, 4)
        x[0, 1] = 10000.0  # Outlier in dim 1
        x[0, 3] = 10000.0  # Outlier in dim 3

        with pytest.warns(UserWarning, match=r"\[1, 3\]"):
            warn_if_invalid_for_zscoring(x)

    def test_higher_dimensional_tensor(self):
        """Test that >2D tensors are handled correctly (flattened)."""
        # 3D tensor: (batch, height, width) - e.g., 1D images
        x_3d = torch.randn(100, 4, 4)  # 100 samples, 4x4 features
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            warn_if_invalid_for_zscoring(x_3d)
            assert len(w) == 0, f"Unexpected warning: {w[0].message if w else ''}"

        # 3D tensor with constant feature
        x_3d_const = torch.randn(100, 4, 4)
        x_3d_const[:, 0, 0] = 5.0  # Make one feature constant
        with pytest.warns(UserWarning, match="constant values"):
            warn_if_invalid_for_zscoring(x_3d_const)

        # 3D tensor with outlier
        x_3d_outlier = torch.randn(100, 4, 4)
        x_3d_outlier[0, 2, 3] = 10000.0  # Extreme outlier at position [2,3]
        with pytest.warns(UserWarning, match="extreme outliers"):
            warn_if_invalid_for_zscoring(x_3d_outlier)


def test_mdn_transform_to_unconstrained():
    """MDN with transform_to_unconstrained produces valid log_probs and samples."""
    from sbi.neural_nets.net_builders.mdn import build_mdn

    prior = BoxUniform(-2 * torch.ones(2), 2 * torch.ones(2))
    bx, by = prior.sample((512,)), torch.randn(512, 3)
    est = build_mdn(bx, by, z_score_x="transform_to_unconstrained", x_dist=prior)
    theta, cond = prior.sample((5,)), torch.randn(1, 3)
    lp = est.log_prob(theta.unsqueeze(1), cond)
    assert lp.shape == (5, 1)
    z = est._prior_transform(theta.unsqueeze(1))
    mog = est.get_uncorrected_mog(cond)
    ldj = est._prior_transform.log_abs_det_jacobian(theta.unsqueeze(1), z)
    assert torch.allclose(lp, mog.log_prob(z) + ldj, atol=1e-5)
    s = est.sample((10,), cond)
    assert s.shape[0] == 10 and torch.isfinite(s).all()


@pytest.mark.parametrize("z_score_x", [None, "independent", "structured"])
def test_mdn_z_scored_log_prob_is_normalized(z_score_x):
    """MDN log_prob integrates to one for every affine z-scoring of the input."""
    from sbi.neural_nets.net_builders.mdn import build_mdn

    bx, by = 10 * torch.randn(512, 2), torch.randn(512, 3)
    est = build_mdn(bx, by, z_score_x=z_score_x)
    grid = torch.linspace(-60, 60, 401)
    theta = torch.cartesian_prod(grid, grid)
    with torch.no_grad():
        lp = est.log_prob(theta.unsqueeze(1), torch.randn(1, 3))
    mass = lp.exp().sum() * (grid[1] - grid[0]) ** 2
    assert torch.isclose(mass, torch.tensor(1.0), atol=1e-2)


def test_inverse_transform_survives_pickle():
    """Inverse transforms keep their wrapped transform through pickling (#1952)."""
    import pickle

    import torch.distributions.transforms as torch_tf

    # Mirrors `mcmc_transform` output: IndependentTransform does not override `.inv`,
    # so this is a true inverse wrapper (unlike `ComposeTransform.inv`).
    transform = torch_tf.IndependentTransform(
        torch_tf.ComposeTransform([
            torch_tf.SigmoidTransform(),
            torch_tf.AffineTransform(-3 * torch.ones(1), 6 * torch.ones(1)),
        ]),
        1,
    ).inv
    assert isinstance(transform, torch_tf._InverseTransform)
    x = torch.tensor([[0.5]])

    reloaded = pickle.loads(pickle.dumps(transform))

    assert reloaded._inv is not None
    assert torch.allclose(reloaded(x), transform(x))
    assert torch.allclose(reloaded.inv(reloaded(x)), x, atol=1e-5)
    assert torch.isfinite(reloaded.log_abs_det_jacobian(x, reloaded(x))).all()


def test_mcmc_transform_survives_pickle():
    """`mcmc_transform` output stays usable after pickling (#1952)."""
    import pickle

    from sbi.utils.sbiutils import mcmc_transform

    prior = BoxUniform(-3 * torch.ones(2), 3 * torch.ones(2))
    transform = mcmc_transform(prior)
    theta = prior.sample((4,))

    reloaded = pickle.loads(pickle.dumps(transform))

    assert torch.allclose(reloaded(theta), transform(theta))
    assert torch.allclose(reloaded.inv(reloaded(theta)), theta, atol=1e-4)


def test_mdn_prior_transform_is_read_only():
    """Assigning `_prior_transform` fails loudly instead of shadowing the module.

    `nn.Module.__setattr__` must not absorb the assignment, and pyright cannot catch
    it here because `reportAttributeAccessIssue` is disabled repo-wide.
    """
    from sbi.neural_nets.net_builders.mdn import build_mdn

    prior = BoxUniform(-2 * torch.ones(2), 2 * torch.ones(2))
    bx, by = prior.sample((256,)), torch.randn(256, 3)
    est = build_mdn(bx, by, z_score_x="transform_to_unconstrained", x_dist=prior)

    # No `match`: the wording differs across Python versions ("can't set attribute"
    # before 3.11, "has no setter" after).
    with pytest.raises(AttributeError):
        est._prior_transform = None

    assert est._prior_transform is not None


@pytest.mark.parametrize(
    "orientation", ["concrete", "inverse", "composed_inverse", "nested_inverse"]
)
def test_callable_transform_preserves_orientation_and_dtype(orientation):
    """CallableTransform safely owns concrete and inverse transforms."""
    import pickle

    from torch.distributions.transforms import (
        AffineTransform,
        ComposeTransform,
        SigmoidTransform,
    )

    from sbi.utils.sbiutils import CallableTransform

    transform = AffineTransform(torch.zeros(2), 2 * torch.ones(2))
    if orientation == "inverse":
        transform = transform.inv
    elif orientation == "composed_inverse":
        transform = ComposeTransform([
            transform,
            AffineTransform(torch.ones(2), 3 * torch.ones(2)),
        ]).inv
    elif orientation == "nested_inverse":
        # The VI link of a `theta_transform` that ends in a logit.
        transform = ComposeTransform([transform, SigmoidTransform().inv]).inv

    wrapped = pickle.loads(pickle.dumps(CallableTransform(transform)))
    x = torch.ones(2)
    assert torch.allclose(wrapped.transform(x), transform(x))

    wrapped.double()
    assert wrapped.transform(x.double()).dtype == torch.float64


@pytest.mark.parametrize(
    "inits, atol",
    [
        # The best init sits at the optimum, so no step beats it (#2069).
        ([[0.3, 0.7], [0.9, 0.1]], 1e-5),
        # The optimizer moves away from the inits and improves on them.
        ([[0.9, 0.1], [0.5, 0.5]], 1e-2),
    ],
)
def test_gradient_ascent_returns_map_in_prior_space(inits, atol):
    """`gradient_ascent` returns the MAP in prior space with the same shapes."""
    prior = BoxUniform(zeros(2), ones(2))
    optimum = torch.tensor([[0.3, 0.7]])

    def potential_fn(theta):
        return -100 * ((theta - optimum) ** 2).sum(dim=1)

    argmax, max_val = gradient_ascent(
        potential_fn,
        torch.tensor(inits),
        theta_transform=mcmc_transform(prior),
        num_iter=200,
        num_to_optimize=1,
    )

    assert argmax.shape == (1, 2)
    assert max_val.shape == (1,)
    assert torch.allclose(argmax, optimum, atol=atol)


def test_sbi_warnings_use_module_loggers(caplog):
    """A root-logger call configures the root logger on first use, after which the
    user's own `logging.basicConfig()` silently does nothing."""
    with caplog.at_level(logging.WARNING):
        clamp_and_warn("learning_rate", 5.0, 0.0, 1.0)

    assert [record.name for record in caplog.records] == ["sbi.utils.sbiutils"]


@pytest.mark.parametrize("stats_fn", [z_standardization, _finite_z_score_stats])
def test_constant_features_are_centred_not_rescaled(stats_fn):
    """A feature whose values are all equal, or vary only by rounding, gets std
    one, as in scikit-learn, so float32 rounding does not become a huge input. A
    small but real spread on a large level is still rescaled."""
    batch = torch.cat(
        [
            torch.full((1000, 1), 3.3333),
            1e4 + 1e-2 * torch.randn(1000, 1),
            torch.softmax(torch.randn(1000, 10), dim=1).sum(dim=1, keepdim=True),
        ],
        dim=1,
    )

    mean, std = stats_fn(batch, False)

    assert mean[0] == batch[0, 0] and std[0] == 1.0
    assert std[1] < 0.1
    assert std[2] == 1.0


def test_vector_field_theta_stats_keep_spread_of_constant_parameters():
    """FMPE and NPSE use std_0 as the data spread of their Gaussian baseline, so a
    constant parameter keeps a near-zero std, not the unit std of z-scoring."""
    theta = torch.cat([torch.randn(100, 1), torch.full((100, 1), 0.3)], dim=1)

    mean_0, std_0, *_ = _compute_theta_standardization(theta, "independent", False)

    assert mean_0[1] == theta[0, 1] and std_0[1] <= 1e-14


def test_z_scoring_keeps_float32_resolution():
    """Data a few float32 steps wide at a large level keep their mean and std, and
    the flows' z-scoring and its inverse keep neighbouring values distinct and map
    the fitted mean to zero."""
    batch = 1e8 + 8 * (torch.arange(1000) % 6).float()[:, None]  # float32 steps of 8
    x = 1e6 + 0.0625 * torch.arange(16.0)[:, None]  # 16 neighbouring float32 values

    for stats_fn in (z_standardization, _finite_z_score_stats):
        for structured in (False, True):
            with pytest.warns(UserWarning, match="resolves fewer"):
                mean, std = stats_fn(batch, structured)
            assert mean == batch.double().mean().float()
            assert torch.allclose(std, batch.double().std().float())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z_standardization(300 + 0.03 * torch.randn(1000, 1))  # ~1000 values per std
    with pytest.warns(UserWarning, match="resolves fewer"):
        x_mean, _ = z_standardization(x)
        nflows = standardizing_transform(x)
        zuko_t = standardizing_transform_zuko(x)()

    z_nflows, z_zuko = nflows(x)[0], zuko_t(x)
    for out in (z_nflows, z_zuko, nflows.inverse(z_nflows)[0], zuko_t.inv(z_zuko)):
        assert out.unique().numel() == 16
    assert nflows(x_mean[None])[0] == 0 and zuko_t(x_mean[None]) == 0


def test_flows_load_z_scoring_of_older_sbi():
    """State dicts of older sbi, which stored the z-scoring as `x * scale + shift`,
    load and give the same outputs."""
    x = torch.randn(100, 2) * 3 + 5
    mean, std = z_standardization(x)
    old_nflows = PointwiseAffineTransform(shift=-mean / std, scale=1 / std)
    old_zuko = UnconditionalTransform(
        AffineTransform, loc=-mean / std, scale=1 / std, buffer=True
    )
    nflows = standardizing_transform(torch.randn(10, 2))
    zuko_t = standardizing_transform_zuko(torch.randn(10, 2))
    nflows.load_state_dict(old_nflows.state_dict())
    zuko_t.load_state_dict(old_zuko.state_dict())

    assert torch.allclose(nflows(x)[0], old_nflows(x)[0], atol=1e-5)
    assert torch.allclose(zuko_t()(x), old_zuko()(x), atol=1e-5)
