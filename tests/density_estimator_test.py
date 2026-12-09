# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

from typing import Callable, Dict, Tuple

import pytest
import torch
from torch import Tensor, eye, zeros
from torch.distributions import (
    HalfNormal,
    Independent,
    LogNormal,
    MultivariateNormal,
    Normal,
    Uniform,
)

from sbi.inference import NLE, NPE, NRE
from sbi.inference.trainers.base import NeuralInference
from sbi.inference.trainers.vfpe.fmpe import FMPE
from sbi.inference.trainers.vfpe.npse import NPSE
from sbi.neural_nets import FlowMatchingConfig, VEScoreConfig
from sbi.neural_nets.embedding_nets import CNNEmbedding
from sbi.neural_nets.estimators import UnconditionalDensityEstimator
from sbi.neural_nets.estimators.shape_handling import reshape_to_sample_batch_event
from sbi.neural_nets.estimators.zuko_flow import ZukoFlow
from sbi.neural_nets.net_builders import (
    build_categoricalmassestimator,
    build_made,
    build_maf,
    build_maf_rqs,
    build_mdn,
    build_mnle,
    build_mnpe,
    build_nsf,
    build_tabpfn_flow,
    build_zuko_bpf,
    build_zuko_gf,
    build_zuko_maf,
    build_zuko_naf,
    build_zuko_ncsf,
    build_zuko_nice,
    build_zuko_nsf,
    build_zuko_sospf,
    build_zuko_unaf,
)
from sbi.neural_nets.net_builders.flow import ContextSplineMap, build_zuko_flow
from sbi.neural_nets.ratio_estimators import RatioEstimator
from sbi.utils.torchutils import BoxUniform
from sbi.utils.user_input_checks_utils import MultipleIndependent

# List of all density estimator builders for testing.
model_builders = [
    build_made,
    build_mdn,
    build_maf,
    build_maf_rqs,
    build_nsf,
    build_zuko_bpf,
    build_zuko_gf,
    build_zuko_maf,
    build_zuko_naf,
    build_zuko_ncsf,
    build_zuko_nice,
    build_zuko_nsf,
    build_zuko_sospf,
    build_zuko_unaf,
]


def get_batch_input(nsamples: int, input_dims: int) -> torch.Tensor:
    r"""Generate a batch of input samples from a multivariate normal distribution.

    Args:
        nsamples (int): The number of samples to generate.
        input_dims (int): The dimensionality of the input samples.

    Returns:
        torch.Tensor: A tensor of shape (nsamples, input_dims)
        containing the generated samples.
    """
    input_mvn = MultivariateNormal(
        loc=zeros(input_dims), covariance_matrix=eye(input_dims)
    )
    return input_mvn.sample((nsamples,))


def get_batch_context(nsamples: int, condition_shape: tuple[int, ...]) -> torch.Tensor:
    r"""Generate a batch of context samples from a multivariate normal distribution.

    Args:
        nsamples (int): The number of context samples to generate.
        condition_shape (tuple[int, ...]): The shape of the condition for each sample.

    Returns:
        torch.Tensor: A tensor containing the generated context samples.
    """
    context_mvn = MultivariateNormal(
        loc=zeros(*condition_shape), covariance_matrix=eye(condition_shape[-1])
    )
    return context_mvn.sample((nsamples,))


@pytest.mark.parametrize(
    "theta_or_x_shape, target_shape, event_shape, leading_is_sample",
    (
        ((3,), (1, 1, 3), (3,), False),
        ((3,), (1, 1, 3), (3,), True),
        ((1, 3), (1, 1, 3), (3,), False),
        ((1, 3), (1, 1, 3), (3,), True),
        ((2, 3), (1, 2, 3), (3,), False),
        ((2, 3), (2, 1, 3), (3,), True),
        ((1, 2, 3), (1, 2, 3), (3,), True),
        ((1, 2, 3), (2, 1, 3), (3,), False),
        ((3, 5), (1, 1, 3, 5), (3, 5), False),
        ((3, 5), (1, 1, 3, 5), (3, 5), True),
        ((1, 3, 5), (1, 1, 3, 5), (3, 5), False),
        ((1, 3, 5), (1, 1, 3, 5), (3, 5), True),
        ((2, 3, 5), (1, 2, 3, 5), (3, 5), False),
        ((2, 3, 5), (2, 1, 3, 5), (3, 5), True),
        ((1, 2, 3, 5), (1, 2, 3, 5), (3, 5), True),
        ((1, 2, 3, 5), (2, 1, 3, 5), (3, 5), False),
        pytest.param((1, 2, 3, 5), (1, 2, 3, 5), (5), False, marks=pytest.mark.xfail),
        pytest.param((1, 2, 3, 5), (1, 2, 3, 5), (3), False, marks=pytest.mark.xfail),
        pytest.param((1, 2, 3), (1, 2, 3), (1, 5), False, marks=pytest.mark.xfail),
        pytest.param((1, 2, 3), (1, 2, 3), (1, 3), False, marks=pytest.mark.xfail),
        pytest.param((1, 2, 3), (2, 1, 3), (3), False, marks=pytest.mark.xfail),
        pytest.param((1, 2, 3), (2, 1, 3), (3), True, marks=pytest.mark.xfail),
    ),
)
def test_shape_handling_utility_for_density_estimator(
    theta_or_x_shape: Tuple,
    target_shape: Tuple,
    event_shape: Tuple,
    leading_is_sample: bool,
):
    """Test whether `reshape_to_batch_sample_event` results in expected outputs."""
    input = torch.randn(theta_or_x_shape)
    output = reshape_to_sample_batch_event(
        input, event_shape=event_shape, leading_is_sample=leading_is_sample
    )
    assert output.shape == target_shape, (
        f"Shapes of Output ({output.shape}) and target shape ({target_shape}) do not "
        f"match."
    )


@pytest.mark.parametrize(
    "density_estimator_build_fn",
    [
        build_nsf,
        build_zuko_nsf,
    ],  # just test nflows and zuko i.e. normalizing flows
)
@pytest.mark.parametrize("input_sample_dim", (1, 2))
@pytest.mark.parametrize("input_event_shape", ((1,), (4,)))
@pytest.mark.parametrize("condition_event_shape", ((1,), (7,)))
@pytest.mark.parametrize("batch_dim", (1, 10))
def test_density_estimator_loss_shapes(
    density_estimator_build_fn,
    input_sample_dim,
    input_event_shape,
    condition_event_shape,
    batch_dim,
):
    """Test whether `loss` of DensityEstimators follow the shape convention."""
    density_estimator, inputs, conditions, _ = _build_density_estimator_and_tensors(
        density_estimator_build_fn,
        input_event_shape,
        condition_event_shape,
        batch_dim,
        input_sample_dim,
    )

    losses = density_estimator.loss(inputs[0], condition=conditions)
    assert losses.shape == (batch_dim,)


@pytest.mark.parametrize("density_estimator_build_fn", model_builders)
@pytest.mark.parametrize("input_sample_dim", (1, 2))
@pytest.mark.parametrize("input_event_shape", ((1,), (4,)))
# This mimics the shape of a 2D image and is used for testing CNN embeddings.
@pytest.mark.parametrize("condition_event_shape", ((2, 1), (2, 7), (7, 2), (7, 7)))
@pytest.mark.parametrize("batch_dim", (1, 10))
def test_density_estimator_log_prob_shapes_with_embedding(
    density_estimator_build_fn,
    input_sample_dim,
    input_event_shape,
    condition_event_shape,
    batch_dim,
):
    """Test whether `loss` of DensityEstimators follow the shape convention."""
    density_estimator, inputs, conditions, _ = _build_density_estimator_and_tensors(
        density_estimator_build_fn,
        input_event_shape,
        condition_event_shape,
        batch_dim,
        input_sample_dim,
    )

    log_probs = density_estimator.log_prob(inputs, condition=conditions)
    assert log_probs.shape == (input_sample_dim, batch_dim)


@pytest.mark.parametrize("density_estimator_build_fn", model_builders)
@pytest.mark.parametrize("sample_shape", ((), (1,), (2, 3)))
@pytest.mark.parametrize("input_event_shape", ((1,), (4,)))
@pytest.mark.parametrize("condition_event_shape", ((1,), (2,)))
@pytest.mark.parametrize("batch_dim", (1, 10))
def test_density_estimator_sample_shapes(
    density_estimator_build_fn,
    sample_shape,
    input_event_shape,
    condition_event_shape,
    batch_dim,
):
    """Test whether `sample` of DensityEstimators follow the shape
    convention."""
    density_estimator, _, conditions, input_event_shape = (
        _build_density_estimator_and_tensors(
            density_estimator_build_fn,
            input_event_shape,
            condition_event_shape,
            batch_dim,
        )
    )
    samples = density_estimator.sample(sample_shape, condition=conditions)
    if density_estimator_build_fn == build_categoricalmassestimator:
        # Our categorical is always 1D and does not return `input_event_shape`.
        input_event_shape = ()
    assert samples.shape == (*sample_shape, batch_dim, *input_event_shape)


@pytest.mark.parametrize("density_estimator_build_fn", model_builders)
@pytest.mark.parametrize("input_event_shape", ((1,), (4,)))
@pytest.mark.parametrize("condition_event_shape", ((1,), (7,)))
@pytest.mark.parametrize("batch_dim", (1, 10))
def test_correctness_of_density_estimator_log_prob(
    density_estimator_build_fn,
    input_event_shape,
    condition_event_shape,
    batch_dim,
):
    """Test whether identical inputs lead to identical log_prob values."""
    input_sample_dim = 2
    density_estimator, inputs, condition, _ = _build_density_estimator_and_tensors(
        density_estimator_build_fn,
        input_event_shape,
        condition_event_shape,
        batch_dim,
        input_sample_dim,
    )
    log_probs = density_estimator.log_prob(inputs, condition=condition)
    assert torch.allclose(log_probs[0, :], log_probs[1, :], rtol=1e-4)


@pytest.mark.parametrize(
    "density_estimator_build_fn",
    [build_nsf, build_zuko_nsf],
)
@pytest.mark.parametrize("input_event_shape", ((1,), (4,)))
@pytest.mark.parametrize("condition_event_shape", ((1,), (7,)))
@pytest.mark.parametrize("batch_dim", (1, 10))
def test_log_prob_without_sample_dim(
    density_estimator_build_fn,
    input_event_shape,
    condition_event_shape,
    batch_dim,
):
    """Test log_prob when input has no explicit sample_dim."""
    density_estimator, inputs, condition, _ = _build_density_estimator_and_tensors(
        density_estimator_build_fn,
        input_event_shape,
        condition_event_shape,
        batch_dim,
        input_sample_dim=1,
    )
    # inputs shape (1, batch_dim, *event_shape), squeeze to (batch_dim, *event_shape)
    inputs_no_sample = inputs.squeeze(0)
    log_probs_with = density_estimator.log_prob(inputs, condition=condition)
    log_probs_without = density_estimator.log_prob(
        inputs_no_sample, condition=condition
    )
    assert log_probs_with.shape == log_probs_without.shape
    assert torch.allclose(log_probs_with, log_probs_without, atol=1e-5)


@pytest.mark.parametrize(
    "density_estimator_build_fn",
    [build_nsf, build_zuko_nsf],
)
@pytest.mark.parametrize("input_event_shape", ((1,), (4,)))
@pytest.mark.parametrize("condition_event_shape", ((1,), (7,)))
def test_log_prob_broadcasting_batch_dims(
    density_estimator_build_fn,
    input_event_shape,
    condition_event_shape,
):
    """Test log_prob broadcasts when input batch_dim=1 and condition batch_dim>1."""
    batch_dim = 5
    density_estimator, _, condition, _ = _build_density_estimator_and_tensors(
        density_estimator_build_fn,
        input_event_shape,
        condition_event_shape,
        batch_dim,
    )
    # input with batch_dim=1, condition with batch_dim=5
    single_input = torch.randn(2, 1, *input_event_shape)
    log_probs = density_estimator.log_prob(single_input, condition=condition)
    assert log_probs.shape == (2, batch_dim)


@pytest.mark.parametrize("density_estimator_build_fn", [build_nsf, build_zuko_nsf])
def test_log_prob_rejects_input_of_another_width(density_estimator_build_fn):
    """An input of width 1 must not be broadcast to the event shape."""
    density_estimator, _, condition, _ = _build_density_estimator_and_tensors(
        density_estimator_build_fn, (2,), (3,), batch_dim=4
    )
    with pytest.raises(ValueError, match="Shape of input"):
        density_estimator.log_prob(torch.zeros(4, 1), condition=condition)


@pytest.mark.parametrize(
    "density_estimator_build_fn",
    [build_nsf, build_zuko_nsf],
)
@pytest.mark.parametrize("input_event_shape", ((1,), (4,)))
@pytest.mark.parametrize("condition_event_shape", ((1,), (7,)))
@pytest.mark.parametrize("batch_dim", (1, 5))
def test_log_prob_condition_with_sample_dim(
    density_estimator_build_fn,
    input_event_shape,
    condition_event_shape,
    batch_dim,
):
    """Test log_prob when condition has sample_dim."""
    sample_dim = 3
    density_estimator, _, condition, _ = _build_density_estimator_and_tensors(
        density_estimator_build_fn,
        input_event_shape,
        condition_event_shape,
        batch_dim,
    )
    input = torch.randn(sample_dim, batch_dim, *input_event_shape)
    # condition with sample_dim: (sample_dim, batch_dim, *event_shape)
    condition_with_sample = condition.unsqueeze(0).expand(
        sample_dim, batch_dim, *condition_event_shape
    )
    log_probs = density_estimator.log_prob(input, condition=condition_with_sample)
    assert log_probs.shape == (sample_dim, batch_dim)


@pytest.mark.parametrize(
    "density_estimator_build_fn",
    [
        build_nsf,
        build_zuko_nsf,
    ],  # just test nflows and zuko
)
@pytest.mark.parametrize(
    "input_event_shape", ((1,), pytest.param((2,), marks=pytest.mark.slow))
)
@pytest.mark.parametrize("condition_event_shape", ((1,), (7,)))
@pytest.mark.parametrize("sample_shape", ((1000,), (500, 2)))
def test_correctness_of_batched_vs_seperate_sample_and_log_prob(
    density_estimator_build_fn: Callable,
    input_event_shape,
    condition_event_shape,
    sample_shape,
):
    input_sample_dim = 2
    batch_dim = 2
    density_estimator, inputs, condition, input_event_shape = (
        _build_density_estimator_and_tensors(
            density_estimator_build_fn,
            input_event_shape,
            condition_event_shape,
            batch_dim,
            input_sample_dim,
        )
    )
    # Batched vs separate sampling
    samples = density_estimator.sample(sample_shape, condition=condition)
    samples = samples.reshape(-1, batch_dim, *input_event_shape)  # Flat for comp.

    # Flatten sample_shape to (B*E,) if it is (B, E)
    if len(sample_shape) > 1:
        flat_sample_shape = (torch.prod(torch.tensor(sample_shape)).item(),)
    else:
        flat_sample_shape = sample_shape

    samples_separate1 = density_estimator.sample(
        flat_sample_shape, condition=condition[0][None, ...]
    )
    samples_separate2 = density_estimator.sample(
        flat_sample_shape, condition=condition[1][None, ...]
    )

    # Check if means are approx. same
    samples_m = torch.mean(samples, dim=0, dtype=torch.float32)
    samples_separate1_m = torch.mean(samples_separate1, dim=0, dtype=torch.float32)
    samples_separate2_m = torch.mean(samples_separate2, dim=0, dtype=torch.float32)
    samples_sep_m = torch.cat([samples_separate1_m, samples_separate2_m], dim=0)

    assert torch.allclose(samples_m, samples_sep_m, atol=0.5, rtol=0.5), (
        "Batched sampling is not consistent with separate sampling."
    )

    # Batched vs separate log_prob
    log_probs = density_estimator.log_prob(inputs, condition=condition)

    log_probs_separate1 = density_estimator.log_prob(
        inputs[:, :1], condition=condition[0][None, ...]
    )
    log_probs_separate2 = density_estimator.log_prob(
        inputs[:, 1:], condition=condition[1][None, ...]
    )
    log_probs_sep = torch.hstack([log_probs_separate1, log_probs_separate2])

    assert torch.allclose(log_probs, log_probs_sep, atol=1e-2, rtol=1e-2), (
        "Batched log_prob is not consistent with separate log_prob."
    )

    # Batched sample_and_log_prob: each log prob belongs to its sample and condition.
    samples, log_probs = density_estimator.sample_and_log_prob(
        sample_shape, condition=condition
    )
    samples = samples.reshape(-1, batch_dim, *input_event_shape)
    log_probs = log_probs.reshape(-1, batch_dim)
    assert torch.allclose(
        log_probs, density_estimator.log_prob(samples, condition=condition), atol=1e-3
    ), "Batched sample_and_log_prob is not consistent with log_prob."


def test_unconditional_density_estimator_default_methods():
    """The base class methods work for subclasses that do not override them."""

    class GaussianNet(torch.nn.Module):
        def log_prob(self, x: Tensor) -> Tensor:
            return MultivariateNormal(zeros(2), eye(2)).log_prob(x)

        def sample(self, sample_shape: torch.Size) -> Tensor:
            return MultivariateNormal(zeros(2), eye(2)).sample(sample_shape)

    class GaussianEstimator(UnconditionalDensityEstimator):
        def loss(self, input: Tensor, **kwargs) -> Tensor:
            return -self.log_prob(input)

    estimator = GaussianEstimator(GaussianNet(), input_shape=torch.Size((2,)))
    samples, log_probs = estimator.sample_and_log_prob(torch.Size((5,)))
    assert samples.shape == (5, 2)
    assert log_probs.shape == (5,)
    assert estimator.net.training, "log_prob must leave the train/eval mode as is."


def _build_density_estimator_and_tensors(
    density_estimator_build_fn: Callable,
    input_event_shape: Tuple[int],
    condition_event_shape: Tuple[int],
    batch_dim: int,
    input_sample_dim: int = 1,
):
    """Helper function for all tests that deal with shapes of density
    estimators."""

    batch_size = 1000
    # Use positive random values for continuous dims (log transform)
    batch_input = (
        torch.rand((batch_size, *input_event_shape), dtype=torch.float32) * 10.0
    )
    # make last dim discrete for mixed density estimators
    batch_input[:, -1] = torch.randint(0, 4, (batch_size,))
    batch_condition = torch.randn((batch_size, *condition_event_shape))
    if len(condition_event_shape) > 1:
        embedding_net = CNNEmbedding(condition_event_shape, kernel_size=1)
        z_score_y = "structured"
    else:
        embedding_net = torch.nn.Identity()
        z_score_y = "independent"

    if density_estimator_build_fn in [
        build_mnle,
        build_mnpe,
        build_categoricalmassestimator,
    ]:
        density_estimator = density_estimator_build_fn(
            batch_x=batch_input,
            batch_y=batch_condition,
            embedding_net=embedding_net,
            z_score_y=z_score_y,
        )
    else:
        embedding_net_kwarg = (
            dict(embedding_net_y=embedding_net)
            if "score" in density_estimator_build_fn.__name__
            else dict(embedding_net=embedding_net)
        )
        density_estimator = density_estimator_build_fn(
            torch.randn_like(batch_input),
            torch.randn_like(batch_condition),
            z_score_y=z_score_y,
            **embedding_net_kwarg,
        )

    inputs = batch_input[:batch_dim]
    condition = batch_condition[:batch_dim]

    inputs = inputs.unsqueeze(0)
    inputs = inputs.expand(input_sample_dim, -1, -1)
    return density_estimator, inputs, condition, input_event_shape


# separate test cases for mixed density estimation
@pytest.mark.parametrize(
    (
        "density_estimator_build_fn",
        "input_sample_dim",
        "input_event_shape",
        "condition_event_shape",
        "batch_dim",
    ),
    (
        (build_mnle, 1, (2,), (7,), 1),
        (build_mnle, 1, (2,), (7,), 10),
        # Test with 2D condition with embedding net.
        [build_mnle, 1, (2,), (7, 7), 10],
        [build_mnle, 1, (2,), (2, 7), 10],
        [build_mnle, 1, (2,), (7, 2), 10],
        # Add MNPE test cases (note: x and y roles are swapped)
        (build_mnpe, 1, (2,), (7,), 1),
        (build_mnpe, 1, (2,), (7,), 10),
        [build_mnpe, 1, (2,), (7, 7), 10],
        [build_mnpe, 1, (2,), (2, 7), 10],
        [build_mnpe, 1, (2,), (7, 2), 10],
        [build_categoricalmassestimator, 1, (1,), (7, 7), 10],
        [build_categoricalmassestimator, 2, (1,), (7, 7), 10],
        pytest.param(
            build_mnle,
            2,
            (1,),
            (7,),
            10,
            marks=pytest.mark.xfail(
                reason="Sample dim > 1 not supported for Mixed Density Estimation"
            ),
        ),
        pytest.param(
            build_mnpe,
            2,
            (1,),
            (7,),
            10,
            marks=pytest.mark.xfail(
                reason="Sample dim > 1 not supported for Mixed Density Estimation"
            ),
        ),
        pytest.param(
            build_categoricalmassestimator,
            1,
            (4,),
            (7,),
            10,
            marks=pytest.mark.xfail(
                reason="Event shape > 1 not supported for categorical"
            ),
        ),
    ),
)
@pytest.mark.parametrize("sample_shape", ((10,), (1,)))
def test_mixed_density_estimator(
    density_estimator_build_fn,
    input_sample_dim,
    input_event_shape,
    condition_event_shape,
    batch_dim,
    sample_shape,
):
    density_estimator, inputs, conditions, input_event_shape = (
        _build_density_estimator_and_tensors(
            density_estimator_build_fn,
            input_event_shape,
            condition_event_shape,
            batch_dim,
            input_sample_dim,
        )
    )
    # Test losses
    losses = density_estimator.loss(inputs[0], condition=conditions)
    assert losses.shape == (batch_dim,)

    # Test log_prob
    log_probs = density_estimator.log_prob(inputs, condition=conditions)
    assert log_probs.shape == (input_sample_dim, batch_dim)

    # Test samples
    samples = density_estimator.sample(sample_shape, condition=conditions)
    assert samples.shape == (*sample_shape, batch_dim, *input_event_shape)


@pytest.mark.parametrize(
    "value, dtype",
    [
        (-1.0, torch.float32),
        (1.0, torch.float32),
        (3.0, torch.float32),
        (6.0, torch.float32),
        (2.00000001, torch.float64),  # rounds to 2.0 in float32
    ],
)
def test_categorical_mass_estimator_rejects_unseen_values(value, dtype):
    estimator = build_categoricalmassestimator(
        batch_x=torch.tensor([[0.0], [2.0], [5.0]]),
        batch_y=torch.randn(3, 1),
        num_categories_per_variable=torch.tensor([3]),
    )
    with pytest.raises(ValueError, match="values not seen during training"):
        estimator.log_prob(
            torch.tensor([[value]], dtype=dtype), condition=torch.zeros(1, 1)
        )


def test_categorical_mass_estimator_log_prob_of_own_samples():
    # Integer categories above 2**24 are not exact in float32.
    estimator = build_categoricalmassestimator(
        batch_x=torch.tensor([[2**24 + 1], [2**24 + 5]]),
        batch_y=torch.randn(2, 1),
        num_categories_per_variable=torch.tensor([2]),
    )
    condition = torch.zeros(1, 1)
    samples = estimator.sample((10,), condition=condition)
    assert torch.isfinite(estimator.log_prob(samples, condition=condition)).all()


@pytest.mark.parametrize(
    "x_dist",
    [
        BoxUniform(low=-2 * torch.ones(5), high=2 * torch.ones(5)),
        HalfNormal(scale=torch.ones(1) * 2),
        MultivariateNormal(loc=zeros(5), covariance_matrix=eye(5)),
    ],
)
def test_build_zuko_flow_with_valid_unconstrained_transform(x_dist):
    """Test that ZukoFlow builds successfully with valid `x_dist`."""
    # input dimension is 5
    batch_x = torch.randn(10, 5)
    batch_y = torch.randn(10, 3)

    # Test case where x_dist is provided (should not raise an error)
    flow = build_zuko_flow(
        which_nf="MAF",
        batch_x=batch_x,
        batch_y=batch_y,
        z_score_x="transform_to_unconstrained",
        x_dist=x_dist,
    )
    assert isinstance(flow, ZukoFlow)


def test_build_zuko_flow_missing_x_dist_raises_error():
    """Test that ValueError is raised if `x_dist` is None when required."""
    batch_x = torch.randn(10, 5)
    batch_y = torch.randn(10, 3)

    with pytest.raises(
        ValueError,
        match=r".*distribution.*x_dist.*",
    ):
        build_zuko_flow(
            which_nf="MAF",
            batch_x=batch_x,
            batch_y=batch_y,
            z_score_x="transform_to_unconstrained",
            x_dist=None,  # No distribution provided
        )


NFLOWS_BUILDERS = [build_made, build_maf, build_maf_rqs, build_nsf]


def _build_unconstrained_nflows(builder, prior, batch_x=None):
    if batch_x is None:
        batch_x = prior.sample((100,))
    return builder(
        batch_x,
        torch.randn(len(batch_x), 3),
        z_score_x="transform_to_unconstrained",
        x_dist=prior,
        hidden_features=10,
        num_transforms=2,
    )


@pytest.mark.parametrize("builder", NFLOWS_BUILDERS)
@pytest.mark.parametrize(
    "prior",
    [
        Independent(LogNormal(5 * torch.ones(2), 0.5 * torch.ones(2)), 1),
        MultipleIndependent([
            Uniform(torch.zeros(1), torch.ones(1)),
            Normal(1000 * torch.ones(1), 100 * torch.ones(1)),
        ]),
    ],
    ids=["lognormal", "uniform_and_wide_normal"],
)
def test_unconstrained_nflows_z_scores_in_unconstrained_space(builder, prior):
    """The flow sees the training batch with zero mean and unit std after the map
    to unconstrained space and the z-score that follows it."""
    batch_x = prior.sample((500,))
    estimator = _build_unconstrained_nflows(builder, prior, batch_x)
    unconstrain, standardize = list(estimator.net._transform._transforms)[:2]

    with torch.no_grad():
        flow_input, _ = standardize(unconstrain(batch_x)[0])

    assert torch.allclose(flow_input.mean(0), torch.zeros(2), atol=1e-4)
    assert torch.allclose(flow_input.std(0), torch.ones(2), atol=1e-4)


@pytest.mark.parametrize("builder", [build_maf, build_nsf, build_zuko_maf])
@pytest.mark.parametrize(
    "prior",
    [
        Independent(Normal(torch.zeros(2).double(), torch.ones(2).double()), 1),
        BoxUniform(-torch.ones(2).double(), torch.ones(2).double()),
    ],
    ids=["normal", "box"],
)
def test_unconstrained_transform_with_float64_prior_and_float32_data(builder, prior):
    """A float64 prior is cast to the dtype of the float32 training data."""
    batch_x = prior.sample((100,)).float()
    estimator = _build_unconstrained_nflows(builder, prior, batch_x)
    condition = torch.randn(1, 3)

    log_prob = estimator.log_prob(batch_x[:5].unsqueeze(1), condition=condition)
    samples = estimator.sample((5,), condition=condition)

    assert log_prob.dtype == samples.dtype == torch.float32
    assert torch.isfinite(log_prob).all()


@pytest.mark.parametrize("builder", NFLOWS_BUILDERS)
def test_unconstrained_nflows_samples_stay_in_prior_support(builder):
    """With `transform_to_unconstrained`, every sample lies in the box, so rejection
    against the prior accepts all of them.

    In float32 the sigmoid of a large output of an untrained flow can round onto
    the bound, which the closed support of the prior still contains.
    """
    from sbi.utils.sbiutils import within_support

    prior = BoxUniform(-2 * torch.ones(2), torch.tensor([1.0, 3.0]))
    estimator = _build_unconstrained_nflows(builder, prior)

    condition = torch.randn(4, 3)
    samples = estimator.sample((2000,), condition)

    assert samples.shape == (2000, 4, 2)
    assert within_support(prior, samples.reshape(-1, 2)).all()

    # The inverse log-det must agree with the forward one. Draws next to the bound
    # lose float32 precision on the way back through the sigmoid, so skip them.
    samples, log_probs = estimator.sample_and_log_prob((100,), condition)
    low, high = prior.base_dist.low + 1e-3, prior.base_dist.high - 1e-3
    interior = ((samples > low) & (samples < high)).all(-1)
    assert torch.allclose(
        log_probs[interior],
        estimator.log_prob(samples, condition)[interior],
        atol=1e-3,
    )


@pytest.mark.parametrize("builder", NFLOWS_BUILDERS)
def test_unconstrained_nflows_log_prob_is_change_of_variables(builder):
    """log q(theta) = log q_z(z) + log|det dz/dtheta|, with z = (T(theta) - m) / s,
    T the prior's map to unconstrained space, m and s the mean and std of the
    training batch in that space, and q_z the density of the flow's own layers."""
    from nflows.transforms import CompositeTransform

    from sbi.utils.sbiutils import mcmc_transform

    prior = BoxUniform(-2 * torch.ones(2), torch.tensor([1.0, 3.0]))
    batch_x = prior.sample((100,))
    estimator = _build_unconstrained_nflows(builder, prior, batch_x)
    theta, condition = prior.sample((50,)), torch.randn(50, 3)

    transform = mcmc_transform(prior)
    unconstrained_batch = transform(batch_x)
    mean, std = unconstrained_batch.mean(0), unconstrained_batch.std(0)
    unconstrained = transform(theta)
    z_scored = (unconstrained - mean) / std
    net = estimator.net
    embedded = net._embedding_net(condition)
    # The first two layers are the map and the z-score, recomputed above.
    flow_transforms = CompositeTransform(list(net._transform._transforms)[2:])
    noise, flow_logabsdet = flow_transforms(z_scored, embedded)
    expected = (
        net._distribution.log_prob(noise, embedded)
        + flow_logabsdet
        - std.log().sum()
        + transform.log_abs_det_jacobian(theta, unconstrained)
    )

    log_prob = estimator.log_prob(theta.unsqueeze(0), condition).squeeze(0)
    assert torch.allclose(log_prob, expected, atol=1e-4)


def test_unconstrained_nflows_log_prob_is_normalized_on_the_box():
    """The density integrates to one over the box, so the Jacobian sign is right."""
    prior = BoxUniform(-2 * torch.ones(2), torch.tensor([1.0, 3.0]))
    estimator = _build_unconstrained_nflows(build_nsf, prior)
    grid_0 = torch.linspace(-2, 1, 401)[1:-1]
    grid_1 = torch.linspace(-2, 3, 401)[1:-1]
    theta = torch.cartesian_prod(grid_0, grid_1)

    with torch.no_grad():
        log_prob = estimator.log_prob(theta.unsqueeze(1), torch.randn(1, 3))
    mass = log_prob.exp().sum() * (grid_0[1] - grid_0[0]) * (grid_1[1] - grid_1[0])

    assert torch.isclose(mass, torch.tensor(1.0), atol=1e-2)


@pytest.mark.parametrize("builder", NFLOWS_BUILDERS)
def test_unconstrained_nflows_missing_x_dist_raises_error(builder):
    with pytest.raises(ValueError, match=r"distribution.*x_dist"):
        builder(
            torch.randn(10, 2),
            torch.randn(10, 3),
            z_score_x="transform_to_unconstrained",
        )


def build_classifier(theta, x):
    net = torch.nn.Linear(theta.shape[1] + x.shape[1], 1)
    return RatioEstimator(net=net, theta_shape=theta[0].shape, x_shape=x[0].shape)


def build_estimator(theta, x):
    return build_mdn(theta, x)


def build_vf_estimator_npse(theta, x):
    return VEScoreConfig().build(theta, x)


def build_vf_estimator_fmpe(theta, x):
    return FlowMatchingConfig().build(theta, x)


def build_estimator_missing_args():
    pass


def build_estimator_missing_return(theta: Tensor, x: Tensor):
    pass


@pytest.mark.parametrize(
    ("params", "trainer_class"),
    [
        # Valid builders
        pytest.param(dict(classifier=build_classifier), NRE),
        pytest.param(dict(density_estimator=build_estimator), NPE),
        pytest.param(dict(density_estimator=build_estimator), NLE),
        pytest.param(dict(vf_estimator=build_vf_estimator_fmpe), FMPE),
        pytest.param(dict(vf_estimator=build_vf_estimator_npse), NPSE),
        # Invalid builders
        pytest.param(
            dict(classifier=build_estimator_missing_args),
            NRE,
            marks=pytest.mark.xfail(
                raises=TypeError,
                reason="Missing required parameters in classifier builder.",
            ),
        ),
        pytest.param(
            dict(density_estimator=build_estimator_missing_args),
            NPE,
            marks=pytest.mark.xfail(
                raises=TypeError,
                reason="Missing required parameters in density estimator builder.",
            ),
        ),
        pytest.param(
            dict(density_estimator=build_estimator_missing_args),
            NLE,
            marks=pytest.mark.xfail(
                raises=TypeError,
                reason="Missing required parameters in density estimator builder.",
            ),
        ),
        pytest.param(
            dict(vf_estimator=build_estimator_missing_args),
            FMPE,
            marks=pytest.mark.xfail(
                raises=TypeError,
                reason="Missing required parameters in vf_estimator builder.",
            ),
        ),
        pytest.param(
            dict(vf_estimator=build_estimator_missing_args),
            NPSE,
            marks=pytest.mark.xfail(
                raises=TypeError,
                reason="Missing required parameters in vf_estimator builder.",
            ),
        ),
        pytest.param(
            dict(classifier=build_estimator_missing_return),
            NRE,
            marks=pytest.mark.xfail(
                raises=AssertionError,
                reason="Missing return of RatioEstimator in classifier builder.",
            ),
        ),
        pytest.param(
            dict(density_estimator=build_estimator_missing_return),
            NPE,
            marks=pytest.mark.xfail(
                raises=AttributeError,
                reason="Missing return of type ConditionalEstimator"
                " in density estimator builder.",
            ),
        ),
        pytest.param(
            dict(density_estimator=build_estimator_missing_return),
            NLE,
            marks=pytest.mark.xfail(
                raises=AssertionError,
                reason="Missing return of type ConditionalEstimator"
                " in density estimator builder.",
            ),
        ),
        pytest.param(
            dict(vf_estimator=build_estimator_missing_return),
            FMPE,
            marks=pytest.mark.xfail(
                raises=AttributeError,
                reason="Missing return of type ConditionalVectorFieldEstimator"
                " in density estimator builder.",
            ),
        ),
        pytest.param(
            dict(vf_estimator=build_estimator_missing_return),
            NPSE,
            marks=pytest.mark.xfail(
                raises=AttributeError,
                reason="Missing return of type ConditionalVectorFieldEstimator"
                " in density estimator builder.",
            ),
        ),
    ],
)
def test_trainers_with_valid_and_invalid_estimator_builders(
    params: Dict, trainer_class: type[NeuralInference]
):
    """
    Test trainers classes work with valid classifier builders and fail
    with invalid ones.

    Args:
        params: Parameters passed to the trainer class.
        trainer_class: Trainer classes.
    """

    def simulator(theta):
        return 1.0 + theta + torch.randn(theta.shape, device=theta.device) * 0.1

    num_dim = 3
    prior = BoxUniform(low=-2 * torch.ones(num_dim), high=2 * torch.ones(num_dim))
    theta = prior.sample((300,))
    x = simulator(theta)

    inference = trainer_class(**params)
    inference.append_simulations(theta, x)

    inference.train(max_num_epochs=1)


# TabPFNFlow tests — separate block because build_tabpfn_flow requires pre-supplied
# context data and does not support .loss() (training-free estimator).
@pytest.mark.slow
@pytest.mark.parametrize("batch_dim", [1, 5])
@pytest.mark.parametrize("input_sample_dim", [1, 2])
def test_tabpfn_flow_shapes(batch_dim, input_sample_dim):
    pytest.importorskip("tabpfn")
    """TabPFNFlow log_prob, sample, and sample_and_log_prob follow shape conventions."""
    input_shape = (2,)
    condition_shape = (2,)
    context_size = 20

    context_input = torch.randn(context_size, *input_shape)
    context_condition = torch.randn(context_size, *condition_shape)
    estimator = build_tabpfn_flow(
        batch_x=context_input,
        batch_y=context_condition,
    )

    inputs = torch.randn(input_sample_dim, batch_dim, *input_shape)
    condition = torch.randn(batch_dim, *condition_shape)

    log_probs = estimator.log_prob(inputs, condition=condition)
    assert log_probs.shape == (input_sample_dim, batch_dim)

    sample_shape = (3,)
    samples = estimator.sample(sample_shape, condition=condition)
    assert samples.shape == (*sample_shape, batch_dim, *input_shape)
    assert samples.dtype == condition.dtype

    samples2, lp2 = estimator.sample_and_log_prob(sample_shape, condition=condition)
    assert samples2.shape == (*sample_shape, batch_dim, *input_shape)
    assert lp2.shape == (*sample_shape, batch_dim)

    with pytest.raises(NotImplementedError):
        estimator.loss(inputs[0], condition=condition)


def test_context_spline_map_hidden_layers_have_their_own_weights():
    """Repeating one layer object would make all hidden layers share weights."""
    net = ContextSplineMap(
        in_features=1,
        out_features=4,
        hidden_features=8,
        context_features=3,
        hidden_layers=3,
    )
    linears = [m for m in net.spline_predictor if isinstance(m, torch.nn.Linear)]

    assert len({id(m) for m in linears}) == len(linears) == 5


@pytest.mark.parametrize("build_fn", [build_maf, build_nsf, build_zuko_maf])
def test_inverse_transform_maps_samples_to_the_base_distribution(build_fn):
    """inverse_transform must embed (z-score) the condition, as sample() does."""
    theta = torch.randn(500, 2)
    x = 100.0 + 10.0 * torch.randn(500, 2)
    estimator = build_fn(theta, x, z_score_y="independent")
    x_o = x[:1]

    with torch.no_grad():
        samples = estimator.sample((2000,), condition=x_o)[:, 0]
        noise = estimator.inverse_transform(samples, x_o)

    assert torch.allclose(noise.mean(0), torch.zeros(2), atol=0.15)
    assert torch.allclose(noise.std(0), torch.ones(2), atol=0.15)
