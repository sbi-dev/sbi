# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import logging
import warnings
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from nflows.transforms import PointwiseAffineTransform
from pyro.distributions import Empirical
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KernelDensity
from torch import Tensor, ones, zeros
from torch.distributions import AffineTransform, MultivariateNormal
from torch.distributions.transforms import IndependentTransform, identity_transform
from zuko.flows import UnconditionalTransform

from sbi.analysis import (
    ConditionedMDN,
    conditional_corrcoeff,
    conditional_pairplot,
    conditional_potential,
    eval_conditional_density,
    sensitivity_analysis,
)
from sbi.analysis.sensitivity_analysis import Destandardize
from sbi.inference import NPE, DirectPosterior, MCMCPosterior
from sbi.inference.potentials.base_potential import CustomPotentialWrapper
from sbi.neural_nets import classifier_nn, likelihood_nn, posterior_nn
from sbi.neural_nets.net_builders.vector_field_nets import (
    _compute_theta_standardization,
    _finite_z_score_stats,
)
from sbi.utils import BoxUniform, MultipleIndependent, RestrictedPrior, get_kde
from sbi.utils.sbiutils import (
    ImproperEmpirical,
    Standardize,
    clamp_and_warn,
    gradient_ascent,
    mcmc_transform,
    standardizing_net,
    standardizing_transform,
    standardizing_transform_zuko,
    warn_if_invalid_for_zscoring,
    within_support,
    z_score_parser,
    z_standardization,
)
from sbi.utils.user_input_checks import process_prior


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


@pytest.mark.mcmc
def test_conditional_potential_samples_the_analytic_conditional():
    """MCMC on `conditional_potential` of an exact Gaussian potential draws from the
    analytic conditional, with sample columns in the order of `dims_to_sample`.

    The two sampled dimensions differ in mean and variance and are requested out of
    order, so a mix-up of the dimensions or of the condition fails the moment checks.
    """
    joint_mean = torch.tensor([1.0, -1.0, -2.0])
    joint_cov = torch.tensor([[1.0, 0.5, 0.3], [0.5, 1.0, -0.4], [0.3, -0.4, 0.6]])
    joint = MultivariateNormal(joint_mean, joint_cov)
    # The box truncates the Gaussian negligibly and gives a non-identity transform.
    prior = BoxUniform(-8 * ones(3), 8 * ones(3))
    potential_fn = CustomPotentialWrapper(
        lambda theta, x_o: joint.log_prob(theta), prior
    )
    # Only the entry at dimension 1 is used; the others are overwritten.
    condition = torch.tensor([0.0, 0.5, 0.0])
    dims_to_sample = [2, 0]

    conditioned_fn, restricted_tf, restricted_prior = conditional_potential(
        potential_fn=potential_fn,
        theta_transform=mcmc_transform(prior),
        prior=prior,
        condition=condition,
        dims_to_sample=dims_to_sample,
    )
    posterior = MCMCPosterior(
        potential_fn=conditioned_fn,
        proposal=restricted_prior,
        theta_transform=restricted_tf,
        method="slice_np_vectorized",
        num_chains=20,
        warmup_steps=50,
        thin=1,
    ).set_default_x(zeros(1, 1))
    samples = posterior.sample((2000,), show_progress_bars=False)

    order = [*dims_to_sample, 1]
    mean, cov = conditional_of_mvn(
        joint_mean[order], joint_cov[order][:, order], condition[1:2]
    )
    std = cov.diag().sqrt()
    sample_cov = torch.cov(samples.T)
    assert samples.shape == (2000, 2)
    assert ((samples.mean(0) - mean).abs() / std < 0.3).all()
    assert ((sample_cov.diag().sqrt() / std - 1).abs() < 0.15).all()
    sample_corr = sample_cov[0, 1] / sample_cov.diag().prod().sqrt()
    assert (sample_corr - cov[0, 1] / std.prod()).abs() < 0.05


def test_conditioned_mdn_is_proportional_to_the_joint_along_the_slice():
    """The `ConditionedMDN` log-density differs from the posterior's joint
    log-density at the filled-in theta only by a constant. An untrained MDN has
    correlated components, so a mix-up of the dimensions or of the condition breaks
    the constant; theta of unequal scales exercises the z-scoring inverse."""
    prior = MultivariateNormal(zeros(3), torch.diag(torch.tensor([1.0, 4.0, 9.0])))
    theta = prior.sample((100,))
    x = theta + torch.randn_like(theta)
    estimator = posterior_nn("mdn")(theta, x)
    posterior = DirectPosterior(posterior_estimator=estimator, prior=prior)
    x_o = torch.randn(1, 3)
    condition = torch.tensor([[0.0, 6.0, 0.0]])
    dims_to_sample = [0, 2]
    free = torch.randn(10, 2) * torch.tensor([1.0, 3.0])
    filled_in = condition.repeat(10, 1)
    filled_in[:, dims_to_sample] = free

    conditioned = ConditionedMDN(estimator, x_o, condition, dims_to_sample)

    difference = conditioned.log_prob(free) - posterior.log_prob(
        filled_in, x=x_o, norm_posterior=False
    )
    # float32 noise of the two routes is below 5e-4; an ignored condition gives 1e-2.
    assert torch.allclose(difference, difference[0], atol=3e-3)
    assert conditioned.sample((4,)).shape == (4, 2)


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


def _padded_trials(num_sims=300, max_trials=6, num_dim=2, min_trials=2):
    """Trials with mean 3 and std 2 per feature, NaN-padded after a random count
    between `min_trials` and `max_trials - 1`, so no simulation is complete."""
    x = 3.0 + 2.0 * torch.randn(num_sims, max_trials, num_dim)
    num_trials = torch.randint(min_trials, max_trials, (num_sims,))
    x[torch.arange(max_trials)[None, :] >= num_trials[:, None]] = float("nan")
    return x


def _trial_embedding(num_dim=2):
    from sbi.neural_nets.embedding_nets import (
        FCEmbedding,
        PermutationInvariantEmbedding,
    )

    return PermutationInvariantEmbedding(
        FCEmbedding(num_dim, 8), trial_net_output_dim=8, output_dim=4
    )


@pytest.mark.parametrize("wrapped", (False, True))
@pytest.mark.parametrize("z_score", ("independent", "structured"))
def test_z_scored_trial_embedding_ignores_trial_order_and_count(z_score, wrapped):
    """With z-scoring built from padded trials without a complete simulation, the
    statistics come from the real trials, and the trial embedding stays invariant
    to the order of the trials and accepts another number of trials than in
    training, also inside an `nn.Sequential`."""
    from sbi.utils.sbiutils import build_z_scored_embedding_net

    torch.manual_seed(0)
    embedding = _trial_embedding()
    if wrapped:
        embedding = torch.nn.Sequential(embedding, torch.nn.Identity())
    x = _padded_trials()
    net = build_z_scored_embedding_net(x, z_score, embedding)
    trials = x.flatten(0, 1)
    trials = trials[~trials.isnan().any(-1)]
    real = trials.flatten() if z_score == "structured" else trials
    torch.testing.assert_close(net[0].mean.squeeze(), real.mean(0))
    torch.testing.assert_close(net[0].std.squeeze(), real.std(0))

    x_o = 3.0 + 2.0 * torch.randn(1, 6, 2)
    x_o[:, 4:] = float("nan")

    shuffled = x_o[:, torch.tensor([5, 0, 4, 1, 2, 3])]
    torch.testing.assert_close(net(shuffled), net(x_o))
    assert net(3.0 + 2.0 * torch.randn(1, 15, 2)).shape == (1, 4)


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
    # the conditional Zuko and nflows builders and the MDN. The factories build a
    # per-model config, which offers the option only there and raises everywhere
    # else, rather than letting `z_score_parser` turn it into a silent no-op. The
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

        implements_transform = model not in ("linear", "mlp", "resnet")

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
                # MNLE transforms only the continuous columns.
                kwargs["x_dist"] = (
                    BoxUniform(
                        -2 * torch.ones(num_dim - 1), 2 * torch.ones(num_dim - 1)
                    )
                    if model == "mnle"
                    else dist
                )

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
        "build_linear_classifier",
        "build_mlp_classifier",
        "build_resnet_classifier",
    ],
)
def test_transform_to_unconstrained_raises_for_unsupported_builders(builder_name):
    """Ratio-classifier builders raise a clear error for
    `transform_to_unconstrained` instead of silently building a model without the
    reparametrization."""
    from sbi.neural_nets.net_builders.classifier import (
        build_linear_classifier,
        build_mlp_classifier,
        build_resnet_classifier,
    )

    builders = {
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


def _potential_nan_below_zero(theta: Tensor) -> Tensor:
    """Log-density with its maximum at 1, and NaN below 0 as from `sqrt(theta)`."""
    return -50.0 * (torch.sqrt(theta[:, 0]) - 1.0) ** 2


def test_gradient_ascent_skips_inits_where_the_potential_is_nan():
    """A NaN init is not picked as the best one: `argsort` ranks NaN highest, and
    no later value compares greater than NaN, so it used to be returned as MAP."""
    argmax, max_val = gradient_ascent(
        _potential_nan_below_zero,
        torch.tensor([[-0.5], [0.3], [2.0]]),
        num_iter=300,
        num_to_optimize=3,
        learning_rate=0.05,
    )

    assert torch.allclose(argmax, torch.ones(1, 1), atol=1e-2)
    assert torch.isfinite(max_val).all()


def test_gradient_ascent_keeps_improving_after_a_particle_hits_nan():
    """A particle that walks into a NaN region does not stop the others from
    improving the MAP: `argmax` would otherwise pick the NaN particle each time."""

    def potential_fn(theta: Tensor) -> Tensor:
        t = theta[:, 0]
        # Maximum at 1; for t > 3 the potential rises into a NaN region at t > 5.
        log_prob = torch.where(t > 3, t - 10.0, -((t - 1.0) ** 2))
        return torch.where(t > 5, float("nan"), log_prob)

    argmax, max_val = gradient_ascent(
        potential_fn,
        torch.tensor([[-2.0], [4.9]]),
        num_iter=500,
        num_to_optimize=2,
        learning_rate=0.05,
    )

    assert torch.allclose(argmax, torch.ones(1, 1), atol=1e-3)
    assert torch.isfinite(max_val).all()


def test_gradient_ascent_raises_when_the_potential_is_nan_at_all_inits():
    with pytest.raises(ValueError, match="NaN at every initial location"):
        gradient_ascent(_potential_nan_below_zero, torch.tensor([[-1.0], [-0.5]]))


def test_gradient_ascent_warns_with_the_number_of_nan_inits():
    with pytest.warns(UserWarning, match="NaN at 2 of 3 initial locations"):
        gradient_ascent(
            _potential_nan_below_zero,
            torch.tensor([[-1.0], [-0.5], [2.0]]),
            num_iter=0,
        )


def test_gradient_ascent_does_not_warn_for_neg_inf_inits():
    """-inf is expected at inits outside the support, unlike NaN."""
    values = torch.tensor([float("-inf"), 0.0])

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        gradient_ascent(
            lambda theta: values[theta[:, 0].long()],
            torch.tensor([[0.0], [1.0]]),
            num_iter=0,
        )


@pytest.mark.parametrize("nan_first", [False, True])
def test_gradient_ascent_prefers_neg_inf_over_nan_at_inits(nan_first):
    """On a tie at -inf, an init where the potential is -inf is picked over one
    where it is NaN, whatever their order."""
    pair = [float("nan"), float("-inf")] if nan_first else [float("-inf"), float("nan")]
    values = torch.tensor(pair * 2)
    inits = torch.arange(len(values), dtype=torch.float32).unsqueeze(1)

    argmax, max_val = gradient_ascent(
        lambda theta: values[theta[:, 0].long()], inits, num_iter=0
    )

    assert not torch.isnan(values[argmax[0, 0].long()])
    assert max_val.item() == float("-inf")


def test_mcmc_posterior_map_ignores_nan_regions_of_the_potential():
    """End to end: `posterior.map()` with prior inits, some of which have a NaN
    potential, returns the true MAP instead of one of those inits."""
    torch.manual_seed(0)
    prior = BoxUniform(torch.tensor([-1.0]), torch.tensor([3.0]))
    posterior = MCMCPosterior(
        lambda theta, x_o: _potential_nan_below_zero(theta), proposal=prior
    )
    posterior.set_default_x(zeros(1, 1))

    map_ = posterior.map(
        num_init_samples=100, num_to_optimize=10, num_iter=300, learning_rate=0.05
    )

    assert torch.allclose(map_, torch.ones(1, 1), atol=1e-2)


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


@pytest.mark.parametrize("structured", (False, True))
def test_z_scoring_standardizes_tiny_scale_data(structured: bool):
    """Data at a tiny scale (e.g. strain ~1e-22) gets its own std, not a floor."""
    torch.manual_seed(0)
    x = torch.randn(1000, 3)
    tiny = 1e-22 * x
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_if_invalid_for_zscoring(tiny)
        for stats_fn in (z_standardization, _finite_z_score_stats):
            mean, std = stats_fn(x, structured)
            mean_tiny, std_tiny = stats_fn(tiny, structured)
            # Compare rescaled stats, since any absolute tolerance dwarfs 1e-22.
            assert torch.allclose(mean_tiny / 1e-22, mean, rtol=1e-5, atol=0)
            assert torch.allclose(std_tiny / 1e-22, std, rtol=1e-5, atol=0)


def test_z_scoring_large_constant_feature_keeps_unit_std():
    """A large constant feature gets std one, not the relative floor."""
    x = torch.cat([torch.randn(100, 1), torch.full((100, 1), 1e16)], dim=1)
    assert z_standardization(x)[1][1] == 1
    assert _finite_z_score_stats(x, structured=False)[1][1] == 1


def test_z_scoring_explicit_min_std_is_absolute():
    """An explicit `min_std` floors the std absolutely, as before."""
    x = 10 + 0.1 * torch.randn(100, 2)
    assert (z_standardization(x, min_std=0.5)[1] == 0.5).all()


def test_warn_if_invalid_for_zscoring_flags_tiny_constant():
    """A tiny constant feature is flagged, although rounding gives it a nonzero
    std."""
    x = torch.cat([torch.randn(10, 1), torch.full((10, 1), 3.3333e-22)], dim=1)
    with pytest.warns(UserWarning, match="constant values"):
        warn_if_invalid_for_zscoring(x)


def test_warn_if_invalid_for_zscoring_flags_huge_outlier():
    """One huge outlier is flagged; it must not switch off its own check."""
    torch.manual_seed(0)
    x = torch.randn(100, 2)
    x[0, 0] = 1e15
    with pytest.warns(UserWarning, match="outlier"):
        warn_if_invalid_for_zscoring(x)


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


@pytest.mark.parametrize("sbi_version", ("0.25", "0.27"))
def test_improper_empirical_of_older_sbi_loads(sbi_version):
    """sbi 0.25 pickled a Pyro `Empirical`, sbi 0.26 and 0.27 an empty event shape."""
    samples = torch.rand(20, 3)
    if sbi_version == "0.25":
        state = dict(Empirical(samples, torch.zeros(20)).__dict__)
    else:
        state = dict(ImproperEmpirical(samples).__dict__, _event_shape=torch.Size([]))
    prior = ImproperEmpirical.__new__(ImproperEmpirical)
    prior.__setstate__(state)

    assert prior.event_shape == (3,)
    assert torch.allclose(prior.mean, samples.mean(dim=0))
    assert torch.allclose(prior.variance, samples.var(dim=0))


def test_mcmc_transform_keeps_the_scale_of_a_constant_parameter():
    """The weighted moments of a constant parameter are off by float rounding."""
    theta = torch.rand(256, 2)
    theta[:, 1] = 0.1
    transform = mcmc_transform(ImproperEmpirical(theta, torch.ones(256)))
    probe = torch.tensor([[0.5, 0.3]])

    assert torch.allclose(transform(probe)[:, 1], probe[:, 1] - 0.1)


@pytest.mark.parametrize("wrap", ["process_prior_float64", "multiple_independent"])
def test_within_support_finds_a_wrapped_restriction(wrap: str):
    """The restriction also applies inside sbi's prior wrappers."""
    if wrap == "process_prior_float64":
        normal = MultivariateNormal(zeros(2).double(), torch.eye(2).double())
        prior, *_ = process_prior(RestrictedPrior(normal, lambda t: t[..., 0] > 0))
    else:
        normal = MultivariateNormal(zeros(1), torch.eye(1))
        restricted = RestrictedPrior(normal, lambda t: t[..., 0] > 0)
        prior = MultipleIndependent([restricted, BoxUniform(-ones(1), ones(1))])
    theta = torch.tensor([[-1.0, 0.5], [1.0, 0.5]])

    assert within_support(prior, theta).tolist() == [False, True]
