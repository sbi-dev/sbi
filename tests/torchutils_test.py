# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

"""Test PyTorch utility functions."""

from __future__ import annotations

import warnings
from copy import deepcopy
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch import distributions as distributions
from torch import eye, ones, zeros
from torch.testing import assert_close

from sbi.utils import torchutils
from tests.test_utils import kl_d_via_monte_carlo


def test_base_recursor_handles_cyclic_object_graph():
    root = SimpleNamespace()
    tensor = torch.tensor(1.0)
    root.tensor = tensor
    root.self = root
    root.mapping = {"root": root, "tensor": tensor}

    processed = []

    def process(obj):
        processed.append(obj)
        return obj

    torchutils._base_recursor(root, check=torch.is_tensor, action=process)

    assert len(processed) == 2
    assert all(obj is tensor for obj in processed)


def test_base_recursor_processes_aliased_containers():
    root = SimpleNamespace()
    tensor = torch.tensor(1.0, requires_grad=True) * 2
    shared = [tensor]
    root.first = shared
    root.second = shared

    torchutils._base_recursor(
        root,
        check=lambda obj: torch.is_tensor(obj) and not obj.is_leaf,
        action=lambda obj: obj.detach(),
    )

    assert root.first[0].is_leaf
    assert root.second[0].is_leaf
    deepcopy(root)


class _AddsToOwnerWhenProbed:
    """A lazy attribute: looking up any missing name, `__dict__` included, adds an
    entry to the dict that holds it."""

    __slots__ = ("owner",)

    def __init__(self, owner: dict):
        self.owner = owner

    def __getattr__(self, name):
        self.owner["added"] = torch.ones(1)
        raise AttributeError(name)


def test_tensor_walks_stay_inside_the_object():
    """An object that holds its array module (`xp = numpy`) reached every loaded
    module through `sys`, and a dict that grew while it was walked raised."""

    # A module with a tensor: the walks must not find it, whatever is loaded.
    fake_xp = ModuleType("fake_xp")
    fake_xp.t = torch.zeros(1)
    holder = SimpleNamespace(loc=zeros(2), xp=fake_xp)
    assert [id(t) for t in torchutils._iter_tensors(holder)] == [id(holder.loc)]
    visited = []
    torchutils._base_recursor(
        holder, check=torch.is_tensor, action=lambda t: visited.append(id(t)) or t
    )
    assert visited == [id(holder.loc)]

    def make_holder():
        holder = SimpleNamespace(loc=zeros(2), xp=np, mapping={})
        holder.lazy = _AddsToOwnerWhenProbed(vars(holder))
        holder.mapping["lazy"] = _AddsToOwnerWhenProbed(holder.mapping)
        return holder

    holder = make_holder()
    assert [id(t) for t in torchutils._iter_tensors(holder)] == [id(holder.loc)]
    holder = make_holder()
    torchutils.move_all_tensor_to_device(holder, "cpu")
    assert holder.xp is np


# Exact equality that also checks dtype and shape, unlike torch.equal.
EXACT = dict(rtol=0, atol=0)


def test_split_leading_dim():
    x = torch.randn(24, 5)
    assert_close(torchutils.split_leading_dim(x, [-1]), x, **EXACT)
    assert_close(torchutils.split_leading_dim(x, [2, -1]), x.view(2, 12, 5), **EXACT)
    assert_close(
        torchutils.split_leading_dim(x, [2, 3, -1]), x.view(2, 3, 4, 5), **EXACT
    )
    with pytest.raises(RuntimeError):
        torchutils.split_leading_dim(x, [])
    with pytest.raises(RuntimeError):
        torchutils.split_leading_dim(x, [5, 5])


def test_merge_leading_dims():
    x = torch.randn(2, 3, 4, 5)
    assert_close(torchutils.merge_leading_dims(x, 1), x, **EXACT)
    assert_close(torchutils.merge_leading_dims(x, 2), x.view(6, 4, 5), **EXACT)
    assert_close(torchutils.merge_leading_dims(x, 3), x.view(24, 5), **EXACT)
    assert_close(torchutils.merge_leading_dims(x, 4), x.view(120), **EXACT)
    with pytest.raises(TypeError):
        torchutils.merge_leading_dims(x, 0)
    with pytest.raises(ValueError):
        torchutils.merge_leading_dims(x, 5)


def test_split_merge_leading_dims_are_consistent():
    x = torch.randn(2, 3, 4, 5)
    for num_dims in range(1, x.ndim + 1):
        merged = torchutils.merge_leading_dims(x, num_dims)
        y = torchutils.split_leading_dim(merged, list(x.shape[:num_dims]))
        assert_close(y, x, **EXACT)


def test_repeat_rows():
    x = torch.randn(2, 3, 4, 5)
    assert_close(torchutils.repeat_rows(x, 1), x, **EXACT)
    y = torchutils.repeat_rows(x, 2)
    assert y.shape == torch.Size([4, 3, 4, 5])
    assert_close(x[0], y[0], **EXACT)
    assert_close(x[0], y[1], **EXACT)
    assert_close(x[1], y[2], **EXACT)
    assert_close(x[1], y[3], **EXACT)
    with pytest.raises(TypeError):
        torchutils.repeat_rows(x, 0)


def test_logabsdet():
    size = 10
    matrix = torch.randn(size, size)
    logabsdet = torchutils.logabsdet(matrix)
    logabsdet_ref = torch.log(torch.abs(matrix.det()))
    assert_close(logabsdet, logabsdet_ref, rtol=0, atol=1e-6)


def test_random_orthogonal():
    size = 100
    matrix = torchutils.random_orthogonal(size)
    assert isinstance(matrix, torch.Tensor)
    assert matrix.shape == torch.Size([size, size])
    unit = eye(size, size)
    tol = dict(rtol=0, atol=1e-5)
    assert_close(matrix @ matrix.t(), unit, **tol)
    assert_close(matrix.t() @ matrix, unit, **tol)
    assert_close(matrix.t(), matrix.inverse(), **tol)
    assert_close(torch.abs(matrix.det()), torch.tensor(1.0), **tol)


@pytest.mark.parametrize("offset", (0.0, 0.1, 0.05), ids=("left", "right", "mid"))
def test_searchsorted(offset):
    bin_locations = torch.linspace(0, 1, 10)  # 9 bins == 10 locations
    inputs = bin_locations[:-1] + offset
    idx = torchutils.searchsorted(bin_locations[None, :], inputs)
    assert_close(idx, torch.arange(0, 9), **EXACT)


def test_searchsorted_last_edge():
    """The last edge falls in the last bin, and the edges stay unchanged."""
    bin_locations = torch.linspace(0, 1, 10)
    edges_before = bin_locations.clone()
    idx = torchutils.searchsorted(bin_locations, torch.tensor([1.0]))
    assert_close(idx, torch.tensor([8]), **EXACT)
    assert_close(bin_locations, edges_before, **EXACT)


def test_searchsorted_arbitrary_shape():
    shape = [2, 3, 4]
    bin_locations = torch.linspace(0, 1, 10).repeat(*shape, 1)
    inputs = torch.rand(*shape)
    idx = torchutils.searchsorted(bin_locations, inputs)
    assert idx.shape == inputs.shape


def test_box_uniform_distribution():
    bu1 = torchutils.BoxUniform(
        low=torch.ones(3), high=torch.tensor([3.0, 3.0, 3.0]), device="cpu"
    )

    assert bu1.event_shape == torch.Size([3])


def test_ensure_batch_dim():
    # test if batch dimension is added when parameter is ndim==1
    t1 = torch.tensor([0.0, -1.0, 1.0])
    t2 = torchutils.ensure_theta_batched(t1)
    assert t2.ndim == 2

    # test if batch dimension is added when observation is ndim==1
    t1 = torch.tensor([0.0, -1.0, 1.0])
    t2 = torchutils.ensure_x_batched(t1)
    assert t2.ndim == 2

    # then test if batch dimension is added when observation is ndim==2, e.g. an image
    t1 = torch.tensor([[1, 2, 3], [1, 2, 3]])
    t2 = torchutils.ensure_x_batched(t1)
    assert t2.ndim == 3


def test_atleast_2d_many():
    t1 = np.array([0.0, -1.0, 1.0])
    t2 = torch.tensor([[1, 2, 3]])

    t3, t4 = torchutils.atleast_2d_many(t1, t2)

    assert isinstance(t3, torch.Tensor)
    assert t3.ndim == 2
    assert t4.ndim == 2


def test_maybe_add_batch_dim_to_size():
    t1 = torch.Size([1])
    t2 = torchutils.maybe_add_batch_dim_to_size(t1)
    assert t2 == torch.Size([1, 1])

    t1 = torch.Size([3])
    t2 = torchutils.maybe_add_batch_dim_to_size(t1)
    assert t2 == torch.Size([1, 3])

    t1 = torch.Size([1, 3])
    t2 = torchutils.maybe_add_batch_dim_to_size(t1)
    assert t2 == torch.Size([1, 3])

    t1 = torch.Size([2, 3])
    t2 = torchutils.maybe_add_batch_dim_to_size(t1)
    assert t2 == torch.Size([2, 3])

    t1 = torch.Size([1, 2, 3])
    t2 = torchutils.maybe_add_batch_dim_to_size(t1)
    assert t2 == torch.Size([1, 2, 3])


def test_batched_first_of_batch():
    t = torch.ones(10, 2)
    out_t = torchutils.batched_first_of_batch(t)
    assert (out_t == torch.ones(1, 2)).all()

    t = torch.ones(1, 2)
    out_t = torchutils.batched_first_of_batch(t)
    assert (out_t == torch.ones(1, 2)).all()


def test_dkl_gauss():
    """
    Test whether for two 1D Gaussians and two 2D Gaussians the Monte-Carlo-based KLd
    gives similar results as the torch implementation.
    """
    dist1 = (
        distributions.Normal(loc=0.0, scale=1.0),
        distributions.MultivariateNormal(zeros(2), eye(2)),
    )
    dist2 = (
        distributions.Normal(loc=1.0, scale=0.5),
        distributions.MultivariateNormal(ones(2), 0.5 * eye(2)),
    )

    for d1, d2 in zip(dist1, dist2, strict=False):
        torch_dkl = distributions.kl.kl_divergence(d1, d2)
        monte_carlo_dkl = kl_d_via_monte_carlo(d1, d2, num_samples=5000)

        max_dkl_diff = 0.4

        assert torch.abs(torch_dkl - monte_carlo_dkl) < max_dkl_diff, (
            f"Monte-Carlo-based KLd={monte_carlo_dkl} is too far from the torch"
            f" implementation, {torch_dkl}."
        )


@pytest.mark.parametrize(
    "device_input",
    ("cpu", None, torch.device("cpu"), "gpu", "cuda", "cuda:0", "mps", "mps:0"),
)
def test_process_device(device_input) -> None:
    """Test whether the device is processed into a canonical device string."""

    try:
        device_output = torchutils.process_device(device_input)
        if device_input in ("cpu", None, torch.device("cpu")):
            assert device_output == "cpu"
        elif device_input == "gpu":
            if torch.cuda.is_available():
                current_gpu_index = torch.cuda.current_device()
                assert device_output == f"cuda:{current_gpu_index}"
            elif torch.backends.mps.is_available():
                assert device_output == "mps:0"

        if device_input == "cuda" and torch.cuda.is_available():
            assert device_output == f"cuda:{torch.cuda.current_device()}"
        if device_input == "cuda:0" and torch.cuda.is_available():
            assert device_output == "cuda:0"
        if str(device_input).startswith("mps") and torch.backends.mps.is_available():
            assert device_output == "mps:0"

    except RuntimeError:
        # this should not happen for cpu
        assert device_input != "cpu"

        # should only happen if no gpu is available
        if device_input == "gpu":
            assert not torchutils.gpu_available()


def test_process_device_rejects_unknown_device() -> None:
    """Test that an uninterpretable device raises a helpful error."""
    with pytest.raises(RuntimeError, match="Could not interpret"):
        torchutils.process_device("not-a-device")


def test_box_uniform_never_inherits_the_global_validation_default() -> None:
    """MCMC evaluates out-of-support thetas and needs `-inf` rather than a raise.

    `BoxUniform` must therefore not pick up torch's global default, neither at
    construction nor when `to()` rebuilds it.
    """
    default = distributions.Distribution._validate_args
    try:
        distributions.Distribution._validate_args = True
        prior = torchutils.BoxUniform(-ones(2), ones(2))
        outside = torch.tensor([5.0, 5.0])

        assert prior.log_prob(outside).isinf()
        prior.to("cpu")
        assert prior.log_prob(outside).isinf()

        # `to()` rebuilds both layers and must carry the per-instance setting.
        torchutils.set_validate_args(prior, True)
        prior.to("cpu")
        assert prior._validate_args, "to() dropped the setting on the wrapper"
        assert prior.base_dist._validate_args, "to() dropped the setting on the member"
    finally:
        distributions.Distribution._validate_args = default


def _gaussian_kde_reference(samples: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Equal-weight Gaussian mixture used as the KDE reference."""
    n_samples, dim = samples.shape
    bandwidth = n_samples ** (-1.0 / (dim + 4))
    weights = torch.ones(n_samples, dtype=samples.dtype, device=samples.device)
    kde = torch.distributions.MixtureSameFamily(
        torch.distributions.Categorical(weights / n_samples),
        torch.distributions.Independent(
            torch.distributions.Normal(samples, bandwidth), 1
        ),
    )
    return kde.log_prob(query)


def test_gaussian_kde_log_eval_scores_every_query() -> None:
    """Each query gets one log probability, including when the counts match."""
    torch.manual_seed(0)
    samples = torch.randn(5, 2)

    same_count = torch.randn(5, 2)
    other_count = torch.randn(3, 2)
    batched = torch.randn(2, 4, 2)
    one_point = torch.randn(2)

    for query in (same_count, other_count, batched, one_point):
        log_prob = torchutils.gaussian_kde_log_eval(samples, query)
        expected = _gaussian_kde_reference(samples, query)
        assert log_prob.shape == query.shape[:-1]
        assert torch.allclose(log_prob, expected, atol=1e-5, rtol=1e-5)

    double_samples = samples.double()
    double_query = torch.randn(4, 2, dtype=torch.float64)
    double_log_prob = torchutils.gaussian_kde_log_eval(double_samples, double_query)
    assert double_log_prob.dtype == torch.float64
    assert torch.allclose(
        double_log_prob,
        _gaussian_kde_reference(double_samples, double_query),
        atol=1e-8,
        rtol=1e-8,
    )

    query = same_count.clone().requires_grad_(True)
    torchutils.gaussian_kde_log_eval(samples, query).sum().backward()
    assert query.grad is not None
    assert torch.isfinite(query.grad).all()


def test_gaussian_kde_log_eval_rejects_a_bad_shape() -> None:
    """A flat sample tensor and an empty sample set are not a KDE."""
    with pytest.raises(ValueError, match="shape"):
        torchutils.gaussian_kde_log_eval(torch.randn(5), torch.randn(2))
    with pytest.raises(ValueError, match="at least one sample"):
        torchutils.gaussian_kde_log_eval(torch.empty(0, 2), torch.randn(1, 2))
    with pytest.raises(ValueError, match="last dimension"):
        torchutils.gaussian_kde_log_eval(torch.randn(4, 2), torch.randn(3, 3))


@pytest.mark.parametrize(
    "device_input, expected",
    (
        ("cpu", "cpu"),
        ("cpu:0", "cpu"),
        (torch.device("cpu"), "cpu"),
        ("mps", "mps:0"),
        ("mps:0", "mps:0"),
        (torch.device("mps"), "mps:0"),
        ("cuda:2", "cuda:2"),
        (torch.device("cuda", 2), "cuda:2"),
    ),
)
def test_canonical_device(device_input, expected: str) -> None:
    """Test canonicalization, which must not require the device to be available."""
    assert torchutils.canonical_device(device_input) == expected


def test_canonical_device_resolves_bare_cuda(monkeypatch) -> None:
    """Test that a bare "cuda" picks up the current CUDA device index."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert torchutils.canonical_device("cuda") == "cuda:3"


@pytest.mark.gpu
@pytest.mark.parametrize("device_input", ("gpu", "mps", "mps:0"))
def test_process_device_allows_mps_with_float64_default(device_input) -> None:
    """Test that every MPS spelling lowers the default dtype to float32."""
    if not torch.backends.mps.is_available():
        pytest.skip("Requires an MPS device.")

    torch.set_default_dtype(torch.float64)
    try:
        assert torchutils.process_device(device_input) == "mps:0"
        assert torch.get_default_dtype() == torch.float32
    finally:
        torch.set_default_dtype(torch.float32)


@pytest.mark.gpu
@pytest.mark.parametrize("device_input", ("gpu", "mps"))
def test_process_device_warns_on_mps_without_fallback(device_input, monkeypatch):
    """Test that MPS users are told once how to enable PyTorch's CPU fallback."""
    if not torch.backends.mps.is_available() or torch.cuda.is_available():
        pytest.skip("Requires a machine whose only GPU backend is MPS.")

    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    monkeypatch.setattr(torchutils, "_HAS_WARNED_MPS_FALLBACK", False)
    with pytest.warns(UserWarning, match="PYTORCH_ENABLE_MPS_FALLBACK") as record:
        torchutils.process_device(device_input)
        torchutils.process_device(device_input)
    assert len(record) == 1, "The fallback advice should be given only once."

    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    monkeypatch.setattr(torchutils, "_HAS_WARNED_MPS_FALLBACK", False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        torchutils.process_device(device_input)
