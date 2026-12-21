# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import warnings

import pytest
import torch

from sbi.utils.diagnostics_utils import (
    get_posterior_samples_on_batch,
    remove_nans_and_infs_in_x,
)


class DummyPosterior:
    """Posterior returning zeros that follow the documented shape convention."""

    parameter_dim = 2

    def sample(self, sample_shape, x, show_progress_bars=False):
        return torch.zeros((*sample_shape, self.parameter_dim))

    def sample_batched(self, sample_shape, x, show_progress_bars=False):
        return torch.zeros((*sample_shape, len(x), self.parameter_dim))


@pytest.mark.parametrize("use_batched_sampling", [True, False])
@pytest.mark.parametrize("sample_shape", [(5,), (2, 3)])
def test_get_posterior_samples_preserves_sample_shape(
    use_batched_sampling, sample_shape
):
    """Every sample dimension must come before the observation batch dimension."""
    xs = torch.zeros(4, 1)

    samples = get_posterior_samples_on_batch(
        xs, DummyPosterior(), sample_shape, use_batched_sampling=use_batched_sampling
    )

    assert samples.shape == (*sample_shape, len(xs), DummyPosterior.parameter_dim)


def test_remove_nans_and_infs_in_x_allow_nan():
    """With allow_nan=True, NaN rows are kept and only Inf rows are dropped."""
    thetas = torch.arange(4, dtype=torch.float32).unsqueeze(1)
    xs = torch.zeros(4, 2)
    xs[1, 0] = float("nan")
    xs[2, 1] = float("inf")
    xs[3, 0] = float("nan")
    xs[3, 1] = float("-inf")

    with pytest.warns(UserWarning, match="Found 2 Infs in the data"):
        kept_thetas, kept_xs = remove_nans_and_infs_in_x(thetas, xs, allow_nan=True)

    assert torch.equal(kept_thetas, thetas[[0, 1]])
    assert kept_xs.shape == (2, 2)
    assert kept_xs[1, 0].isnan()


def test_remove_nans_and_infs_in_x_allow_nan_no_warning_without_inf():
    """No warning is raised when allow_nan=True and only NaN rows are present."""
    thetas = torch.zeros(3, 1)
    xs = torch.full((3, 2), float("nan"))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kept_thetas, kept_xs = remove_nans_and_infs_in_x(thetas, xs, allow_nan=True)

    assert caught == []
    assert kept_thetas.shape == (3, 1)
    assert kept_xs.shape == (3, 2)


def test_remove_nans_and_infs_in_x_allow_nan_all_inf_raises():
    """If every row contains Inf, an assertion error is still raised."""
    thetas = torch.zeros(2, 1)
    xs = torch.full((2, 2), float("inf"))

    with pytest.raises(AssertionError, match="after excluding Infs"):
        remove_nans_and_infs_in_x(thetas, xs, allow_nan=True)


def test_remove_nans_and_infs_in_x_allow_nan_empty_raises():
    """An empty batch raises AssertionError instead of a reshape RuntimeError."""
    thetas = torch.zeros(0, 1)
    xs = torch.zeros(0, 4, 2)

    with pytest.raises(AssertionError, match="after excluding Infs"):
        remove_nans_and_infs_in_x(thetas, xs, allow_nan=True)
