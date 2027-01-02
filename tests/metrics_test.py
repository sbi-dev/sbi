# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from torch.distributions import MultivariateNormal as tmvn

from sbi.utils.metrics import (
    Distance,
    biased_mmd,
    biased_mmd_hypothesis_test,
    c2st,
    l1,
    l2,
    mmd_distance,
    mse_distance,
    posterior_shrinkage,
    posterior_zscore,
    regularized_ot_dual,
    unbiased_mmd_squared,
    unbiased_mmd_squared_hypothesis_test,
    wasserstein_2_squared,
    wasserstein_distance,
)
from sbi.utils.torchutils import process_device

## c2st related:
## for a study about c2st see https://github.com/psteinb/c2st/

C2ST_TESTCASECONFIG = [
    (
        # both samples are identical, the mean accuracy should be around 0.5
        0.0,  # dist_sigma
        0.45,  # c2st_lowerbound
        0.55,  # c2st_upperbound
    ),
    (
        # both samples are rather close, the mean accuracy should be larger than 0.5 and
        # be lower than 1.
        1.0,
        0.85,
        1.0,
    ),
    (
        # both samples are very far apart, the mean accuracy should close to 1.
        20.0,
        0.98,
        1.0,
    ),
]


@pytest.mark.parametrize(
    "dist_sigma, c2st_lowerbound, c2st_upperbound,",
    C2ST_TESTCASECONFIG,
)
@pytest.mark.parametrize("classifier", ("rf", "mlp"))
def test_c2st_with_different_distributions(
    dist_sigma, c2st_lowerbound, c2st_upperbound, classifier: str
):
    ndim = 10
    nsamples = 1024

    refdist = tmvn(loc=torch.zeros(ndim), covariance_matrix=torch.eye(ndim))
    otherdist = tmvn(
        loc=dist_sigma + torch.zeros(ndim), covariance_matrix=torch.eye(ndim)
    )

    X = refdist.sample((nsamples,))
    Y = otherdist.sample((nsamples,))

    obs_c2st = c2st(X, Y, classifier=classifier)

    assert c2st_lowerbound < obs_c2st <= c2st_upperbound


@pytest.mark.parametrize("dims_constant", (1, 2))
def test_c2st_with_constant_features(dims_constant: int):
    num_dim = 2
    num_samples = 1024
    x = torch.randn(num_samples, num_dim)
    y = torch.randn(num_samples, num_dim)
    x[:, :dims_constant] = 1.0
    y[:, :dims_constant] = 1.0

    c2st(x, y)


@pytest.mark.parametrize(
    "classifier",
    (
        LogisticRegression,
        KNeighborsClassifier,
        lambda **kwargs: KNeighborsClassifier(**kwargs),
    ),
)
def test_c2st_custom_classifier(classifier):
    x = torch.randn(200, 2)
    y = torch.randn(200, 2) + 3.0
    assert c2st(x, y, classifier=classifier) > 0.9


@pytest.mark.parametrize(
    "classifier_kwargs, random_state",
    (({"n_estimators": 5}, 3), ({"n_estimators": 5, "random_state": 7}, 7)),
)
def test_c2st_passes_kwargs_and_seed(classifier_kwargs, random_state):
    built = []

    def factory(**kwargs):
        built.append(RandomForestClassifier(**kwargs))
        return built[-1]

    x, y = torch.randn(50, 2), torch.randn(50, 2)
    c2st(x, y, seed=3, classifier=factory, classifier_kwargs=classifier_kwargs)
    assert built[0].n_estimators == 5
    assert built[0].random_state == random_state
    c2st(x, y, classifier_kwargs=classifier_kwargs)


def test_c2st_clones_classifier_instance():
    x, y = torch.randn(100, 2), torch.randn(100, 2) + 1.0
    clf = RandomForestClassifier(n_estimators=5)
    score = c2st(x, y, classifier=clf, classifier_kwargs={"max_depth": 2})
    expected = c2st(
        x,
        y,
        classifier=RandomForestClassifier,
        classifier_kwargs={"n_estimators": 5, "max_depth": 2},
    )
    assert score == expected
    assert clf.get_params() == RandomForestClassifier(n_estimators=5).get_params()
    assert not hasattr(clf, "estimators_")


@pytest.mark.parametrize(
    "classifier", ("svm", 123, LinearRegression, LinearRegression())
)
def test_c2st_invalid_classifier_raises(classifier):
    with pytest.raises(ValueError, match="classifier"):
        c2st(torch.randn(50, 2), torch.randn(50, 2), classifier=classifier)


def test_c2st_chance_level_with_unequal_sample_counts():
    with pytest.warns(UserWarning, match="random samples"):
        assert 0.4 < c2st(torch.zeros(100, 1), torch.zeros(1000, 1)) < 0.6


def test_c2st_with_integer_samples():
    x = torch.randint(0, 3, (200, 1))
    y = torch.randint(0, 3, (200, 1))
    assert c2st(x, y) == c2st(x.float(), y.float())


def test_c2st_keeps_inputs_unchanged():
    x = torch.randn(100, 2, requires_grad=True)
    y = torch.randn(100, 2)
    x_orig, y_orig = x.detach().clone(), y.clone()
    c2st(x, y, z_score=False, noise_scale=1.0)
    assert torch.equal(x, x_orig)
    assert torch.equal(y, y_orig)


@pytest.mark.gpu
def test_c2st_with_noise_on_gpu():
    device = process_device("gpu")
    x = torch.randn(100, 2, device=device)
    y = torch.randn(100, 2, device=device) + 3.0
    assert c2st(x, y, noise_scale=0.1) > 0.9


@pytest.mark.slow
@pytest.mark.parametrize(
    "sigma",
    (0.0, 5, 20.0),
)
def test_wasserstein_2_distance(sigma):
    ndim = 10
    nsamples = 1024
    refdist = tmvn(loc=torch.zeros(ndim), covariance_matrix=torch.eye(ndim))
    X = refdist.sample((nsamples,))

    # As we are only dealing with a diagonal covariance,
    #  the residual terms coming from the covariance cancel out.
    analytical_wasserstein_2_squared = (
        torch.norm(sigma * torch.ones(ndim)) ** 2
    ).item()

    otherdist = tmvn(loc=sigma + torch.zeros(ndim), covariance_matrix=torch.eye(ndim))
    Y = otherdist.sample((nsamples - 1,))
    estimate = wasserstein_2_squared(X, Y).item()

    # Check if the wasserstein estimate is of the same order
    # as the analytically derived squared Wasserstein-2 distance
    exponent1 = (
        0
        if analytical_wasserstein_2_squared == 0
        else int(math.floor(math.log10(abs(analytical_wasserstein_2_squared))))
    )
    exponent2 = 0 if estimate == 0 else int(math.floor(math.log10(abs(estimate))))
    assert exponent1 == exponent2


def _ot_inputs(dtype, batch=False):
    torch.manual_seed(0)
    x, y = torch.randn(100, 2), torch.randn(100, 2) + 1.0
    a = torch.ones(100, dtype=dtype) / 100
    cost = torch.cdist(x, y).to(dtype) ** 2
    if batch:
        return a.repeat(2, 1), a.repeat(2, 1), torch.stack([cost, 4 * cost])
    return a, a, cost


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("batch", (False, True))
def test_regularized_ot_dual_converged_does_not_warn(dtype, batch):
    a, b, cost = _ot_inputs(dtype, batch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        coupling = regularized_ot_dual(a, b, cost)
    assert (coupling.sum(-1) - a).abs().sum(-1).max() < 2e-3
    assert (coupling.sum(-2) - b).abs().sum(-1).max() < 2e-3


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_regularized_ot_dual_warns_when_not_converged(dtype):
    a, b, cost = _ot_inputs(dtype)
    with pytest.warns(UserWarning, match="did not converge"):
        regularized_ot_dual(a, b, cost, relative_epsilon=1e-3, max_iter=10)


def test_wasserstein_distance_regularizes_each_pair_separately():
    torch.manual_seed(0)
    x_o = torch.randn(10, 2)
    x = torch.randn(3, 10, 2) * torch.tensor([0.1, 1.0, 10.0]).view(3, 1, 1)
    separately = torch.stack([wasserstein_2_squared(x_o, x_i) for x_i in x])
    assert torch.allclose(wasserstein_distance(x_o, x), separately)


@pytest.mark.parametrize("scale", (1e-2, 1e2))
def test_wasserstein_2_squared_defaults_match_exact_ot(scale):
    torch.manual_seed(0)
    x, y = scale * torch.randn(100, 2), scale * (torch.randn(100, 2) + 1.0)
    cost = (torch.cdist(x, y) ** 2).double().numpy()
    exact = cost[linear_sum_assignment(cost)].mean()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        estimate = wasserstein_2_squared(x, y).item()
    assert estimate == pytest.approx(exact, rel=0.02)


def test_wasserstein_2_squared_of_identical_points_is_zero():
    assert wasserstein_2_squared(torch.ones(5, 2), torch.ones(5, 2)) == 0


def test_wasserstein_2_squared_far_from_origin_in_float32():
    """A unit shift far from the origin costs 1, not 0 (float32 cancellation)."""
    x = torch.full((32, 1), 10000.0)
    assert wasserstein_2_squared(x, x + 1).item() == pytest.approx(1.0, rel=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize(
    "test", (unbiased_mmd_squared_hypothesis_test, biased_mmd_hypothesis_test)
)
@pytest.mark.parametrize("sigma", (0.0, 5.0))
def test_mmd_squared_distance(test, sigma):
    ndim = 10
    nsamples = 1024
    ref_sigma = 0.0
    refdist = tmvn(loc=ref_sigma * torch.ones(ndim), covariance_matrix=torch.eye(ndim))
    X = refdist.sample((nsamples,))

    otherdist = tmvn(loc=sigma + torch.zeros(ndim), covariance_matrix=torch.eye(ndim))
    Y = otherdist.sample((nsamples,))

    estimate, threshold = test(X, Y, alpha=0.05)

    if sigma == ref_sigma:
        assert estimate < threshold, "Rejecting 0-hypothesis even though q=p."
    else:
        assert estimate > threshold, "Accepting 0-hypothesis even though q!=p."


def test_biased_mmd_with_repeated_values():
    """Most pairwise distances are zero for discrete data, so the median bandwidth is
    zero. The test must still return a finite MMD below the threshold for two samples
    from the same distribution, and above it for different distributions."""
    torch.manual_seed(0)
    x = torch.poisson(torch.full((200, 1), 0.3))
    y = torch.poisson(torch.full((200, 1), 0.3))
    estimate, threshold = biased_mmd_hypothesis_test(x, y)
    assert np.isfinite(estimate)
    assert estimate < threshold

    y = torch.poisson(torch.full((200, 1), 3.0))
    estimate, threshold = biased_mmd_hypothesis_test(x, y)
    assert estimate > threshold


def test_biased_mmd_of_permuted_sample_is_finite():
    """The same sample in a different order has an MMD of zero. Rounding can make the
    squared estimate slightly negative, which must not give a NaN."""
    for seed in range(20):
        torch.manual_seed(seed)
        x = torch.randn(200, 3)
        mmd = biased_mmd(x, x[torch.randperm(200)])
        assert torch.isfinite(mmd)
        assert mmd < 1e-3


@pytest.mark.parametrize(
    "prior_samples, post_samples, expected_shrinkage, raises_exception",
    [
        (np.array([2]), np.array([3]), None, False),
        (
            np.array([[1, 2], [2, 3]]),
            np.array([[2, 3], [3, 4]]),
            torch.tensor([0.0, 0.0]),
            False,
        ),
        (
            torch.tensor([[1.0, 2.0], [2.0, 3.0]]),
            torch.tensor([[2.0, 3.0], [3.0, 4.0]]),
            torch.tensor([0.0, 0.0]),
            False,
        ),
        (np.array([]), np.array([]), None, True),
    ],
)
def test_posterior_shrinkage(
    prior_samples, post_samples, expected_shrinkage, raises_exception
):
    if raises_exception:
        with pytest.raises(ValueError):
            posterior_shrinkage(prior_samples, post_samples)
    else:
        if expected_shrinkage is not None:
            assert torch.allclose(
                posterior_shrinkage(prior_samples, post_samples), expected_shrinkage
            )
        else:
            assert torch.isnan(posterior_shrinkage(prior_samples, post_samples)[0])


@pytest.mark.parametrize(
    "true_theta, post_samples, expected_zscore, raises_exception",
    [
        (
            np.array([2, 3]),
            np.array([[1, 2], [2, 3], [3, 4]]),
            torch.tensor([0.0, 0.0]),
            False,
        ),
        (
            torch.tensor([2.0, 3.0]),
            torch.tensor([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]),
            torch.tensor([0.0, 0.0]),
            False,
        ),
        (np.array([]), np.array([]), None, True),
    ],
)
def test_posterior_zscore(true_theta, post_samples, expected_zscore, raises_exception):
    if raises_exception:
        with pytest.raises(ValueError):
            posterior_zscore(true_theta, post_samples)
    else:
        assert torch.allclose(
            posterior_zscore(true_theta, post_samples), expected_zscore
        )


@pytest.mark.parametrize("offset", (0.0, 1e8, 1e9))
def test_posterior_metrics_preserve_numpy_float64_precision(offset):
    prior = np.array([-8.0, -4.0, 4.0, 8.0], dtype=np.float64) + offset
    post = np.array([-4.0, -2.0, 2.0, 4.0], dtype=np.float64) + offset
    true_theta = np.array([offset + 2.0], dtype=np.float64)

    shrinkage_np = posterior_shrinkage(prior, post)
    shrinkage_pt = posterior_shrinkage(torch.from_numpy(prior), torch.from_numpy(post))
    assert shrinkage_np.dtype == torch.float64
    assert torch.allclose(shrinkage_np, shrinkage_pt)
    assert shrinkage_np.item() == pytest.approx(0.75)

    zscore_np = posterior_zscore(true_theta, post)
    zscore_pt = posterior_zscore(torch.from_numpy(true_theta), torch.from_numpy(post))
    assert zscore_np.dtype == torch.float64
    assert torch.allclose(zscore_np, zscore_pt)
    assert zscore_np.item() == pytest.approx(math.sqrt(0.3))

    zscore_py = posterior_zscore(float(offset + 2.0), post)
    assert zscore_py.dtype == torch.float64
    assert zscore_py.item() == pytest.approx(math.sqrt(0.3))


def test_posterior_metrics_upcast_float16_numpy_inputs():
    prior = np.array([-60000.0, 60000.0], dtype=np.float16)
    post = np.array([-30000.0, 30000.0], dtype=np.float16)
    shrinkage = posterior_shrinkage(prior, post)
    assert shrinkage.dtype == torch.float32
    assert shrinkage.item() == pytest.approx(0.75)

    zscore = posterior_zscore(15000.0, post)
    assert zscore.dtype == torch.float32
    assert torch.isfinite(zscore).all()
    assert zscore.item() == pytest.approx(15000.0 / (30000.0 * math.sqrt(2.0)))

    # Tensor float16 samples must not narrow a Python float true_theta to float16.
    post_t16 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16)
    z_t16 = posterior_zscore(2.0001, post_t16)
    assert z_t16.dtype == torch.float32
    assert z_t16.item() == pytest.approx(0.0001, rel=1e-2)


def test_posterior_zscore_does_not_narrow_true_theta_precision():
    # A list containing a NumPy float64 value keeps float64 precision even when
    # post_samples is float32.
    post = torch.tensor([99999992.0, 100000000.0, 100000008.0], dtype=torch.float32)
    z_list = posterior_zscore([np.float64(100000002.0)], post)
    assert z_list.dtype == torch.float64
    assert z_list.item() == pytest.approx(0.25)

    # Respect a float64 default dtype for Python float true_theta too.
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        z_default = posterior_zscore(100000002.0, post)
        assert z_default.dtype == torch.float64
        assert z_default.item() == pytest.approx(0.25)
    finally:
        torch.set_default_dtype(prev)


def test_posterior_zscore_keeps_torch_device():
    """posterior_zscore must not convert to numpy, which fails on a GPU.

    Tensors on the "meta" device cannot be converted to numpy either, so they
    stand in for GPU tensors here.
    """
    post_samples = torch.zeros(10, 2, device="meta")
    for true_theta in ([2.0, 4.0], torch.tensor([2.0, 4.0])):
        assert posterior_zscore(true_theta, post_samples).device.type == "meta"

    post_samples = torch.tensor([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    true_theta = torch.tensor([2.0, 4.0], requires_grad=True)
    zscore = posterior_zscore(true_theta, post_samples.requires_grad_())
    assert torch.allclose(zscore, torch.tensor([0.0, 1.0]))


@pytest.mark.parametrize(
    "distance_func, identical_inputs",
    [
        # Pairwise distances (2D inputs)
        (mse_distance, (torch.ones(1, 3), torch.ones(3))),
        (l2, (torch.ones(1, 3), torch.ones(3))),
        (l1, (torch.ones(1, 3), torch.ones(3))),
        # Statistical distances (3D inputs for x)
        (mmd_distance, (torch.ones(2, 3, 2), torch.ones(3, 2))),
        (wasserstein_distance, (torch.ones(2, 3, 2), torch.ones(3, 2))),
    ],
)
def test_distance_identity_property(distance_func, identical_inputs):
    """Test that d(x, x) = 0 for all distance functions."""
    x, xo = identical_inputs
    result = distance_func(xo, x)
    assert torch.allclose(result, torch.zeros_like(result), atol=1e-6)


def test_distance_basic_functionality():
    """Test that distance functions work with different inputs."""
    # Test pairwise distances
    xo_pair = torch.zeros(3)
    x_pair = torch.ones(2, 3)  # Different from xo

    assert mse_distance(xo_pair, x_pair).min() > 0
    assert l2(xo_pair, x_pair).min() > 0
    assert l1(xo_pair, x_pair).min() > 0

    # Test statistical distances
    xo_stat = torch.zeros(2, 3)
    x_stat = torch.ones(3, 2, 3)  # Different from xo

    assert mmd_distance(xo_stat, x_stat).min() >= 0  # MMD should be non-negative
    assert wasserstein_distance(xo_stat, x_stat).min() >= 0


def test_l1_matches_manhattan_distance_definition():
    """l1 sums absolute differences over the last axis."""
    y = torch.zeros(10)
    y[0] = 1.0
    assert torch.allclose(l1(torch.zeros(10), y), torch.tensor(1.0))

    # Differing coordinates add up instead of averaging out.
    y[1] = 2.0
    assert torch.allclose(l1(torch.zeros(10), y), torch.tensor(3.0))

    # Padding both inputs with identical coordinates leaves the distance alone.
    y_wide = torch.cat([y, torch.zeros(10)])
    assert torch.allclose(l1(torch.zeros(20), y_wide), torch.tensor(3.0))


def test_distance_output_shapes():
    """Test that distance functions return correct output shapes."""
    # Test pairwise distances
    batch_size = 5
    xo = torch.zeros(3)
    x = torch.ones(batch_size, 3)

    assert mse_distance(xo, x).shape == (batch_size,)
    assert l2(xo, x).shape == (batch_size,)
    assert l1(xo, x).shape == (batch_size,)

    # Test statistical distances
    xo_stat = torch.zeros(2, 3)
    x_stat = torch.ones(batch_size, 2, 3)

    assert mmd_distance(xo_stat, x_stat).shape == (batch_size,)
    assert wasserstein_distance(xo_stat, x_stat).shape == (batch_size,)


@pytest.mark.parametrize("distance, x_o_shape", [("l2", (3,)), ("mmd", (4, 3))])
@pytest.mark.parametrize("batch_size", [2, 3, 5, 12])
def test_batched_distance_matches_unbatched(distance, x_o_shape, batch_size):
    """Test that batching gives the same distances for every batch size."""
    torch.manual_seed(0)
    x_o = torch.randn(x_o_shape)
    x = torch.randn(10, *x_o_shape)

    expected = Distance(distance)(x_o, x)
    actual = Distance(distance, batch_size=batch_size)(x_o, x)

    assert torch.allclose(actual, expected)


SAMPLE_METRICS = (
    c2st,
    unbiased_mmd_squared,
    biased_mmd,
    wasserstein_2_squared,
    posterior_shrinkage,
)


@pytest.mark.parametrize("metric", SAMPLE_METRICS)
def test_sample_metrics_read_1d_input_as_one_feature(metric):
    torch.manual_seed(0)
    x, y = torch.randn(50), torch.randn(60) + 1.0

    assert torch.allclose(metric(x, y), metric(x[:, None], y[:, None]))


@pytest.mark.parametrize("metric", SAMPLE_METRICS)
def test_sample_metrics_reject_different_numbers_of_features(metric):
    with pytest.raises(ValueError, match="same (number of features|shape per sample)"):
        metric(torch.randn(50), torch.randn(50, 3))
