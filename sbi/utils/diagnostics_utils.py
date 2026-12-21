# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import warnings
from typing import Tuple

import torch
from joblib import Parallel, delayed
from torch import Tensor

from sbi.inference.posteriors.base_posterior import NeuralPosterior
from sbi.inference.posteriors.mcmc_posterior import MCMCPosterior
from sbi.inference.posteriors.vi_posterior import VIPosterior
from sbi.sbi_types import Shape
from sbi.utils import handle_invalid_x
from sbi.utils.pbar import tqdm


def get_posterior_samples_on_batch(
    xs: Tensor,
    posterior: NeuralPosterior,
    sample_shape: Shape,
    num_workers: int = 1,
    show_progress_bar: bool = False,
    use_batched_sampling: bool = True,
) -> Tensor:
    """Get posterior samples for a batch of xs.

    Args:
        xs: batch of observations.
        posterior: sbi posterior.
        sample_shape: Shape of samples to draw from the posterior for each x.
        num_workers: number of workers to use for parallelization.
        show_progress_bar: whether to show progress bar.
        use_batched_sampling: whether to use batched sampling if possible.

    Returns:
        posterior_samples: of shape sample_shape + (batch_size, dim_parameters).
    """
    num_xs = len(xs)

    if use_batched_sampling:
        try:
            # Has shape (*sample_shape, num_xs, dim_parameters).
            posterior_samples = posterior.sample_batched(
                sample_shape, x=xs, show_progress_bars=show_progress_bar
            )
        except (NotImplementedError, AssertionError):
            warnings.warn(
                "Batched sampling not implemented for this posterior. "
                "Falling back to non-batched sampling.",
                stacklevel=2,
            )
            use_batched_sampling = False

    if not use_batched_sampling:
        # We need a function with extra training step for new x for VIPosterior.
        def sample_fun(
            posterior: NeuralPosterior, sample_shape: Shape, x: Tensor, seed: int = 0
        ) -> Tensor:
            # An amortized q covers every x; training would replace it.
            if isinstance(posterior, VIPosterior) and posterior._mode != "amortized":
                posterior.set_default_x(x)
                posterior.train()
            torch.manual_seed(seed)
            return posterior.sample(sample_shape, x=x, show_progress_bars=False)

        if isinstance(posterior, (VIPosterior, MCMCPosterior)):
            warnings.warn(
                "Using non-batched sampling. Depending on the number of different xs "
                f"( {num_xs}) and the number of parallel workers {num_workers}, "
                "this might take a lot of time.",
                stacklevel=2,
            )

        # Run in parallel with progress bar.
        seeds = torch.randint(0, 2**32, (num_xs,))
        outputs = list(
            tqdm(
                Parallel(return_as="generator", n_jobs=num_workers)(
                    delayed(sample_fun)(posterior, sample_shape, x=x, seed=s)
                    for x, s in zip(xs, seeds, strict=False)
                ),
                disable=not show_progress_bar,
                total=len(xs),
                desc=f"Sampling {num_xs} times {sample_shape} posterior samples.",
            )
        )  # (batch_size, *sample_shape, dim_parameters)
        posterior_samples = torch.stack(outputs, dim=len(sample_shape))

    expected_shape = sample_shape + (num_xs,)
    assert posterior_samples.shape[: len(expected_shape)] == expected_shape, (
        f"Expected batched posterior samples of shape {expected_shape}, got "
        f"{posterior_samples.shape}."
    )
    return posterior_samples


def _posterior_accepts_nan_x(posterior: NeuralPosterior) -> bool:
    """Return whether `posterior` accepts NaN-padded observations."""
    return bool(getattr(posterior, "_accepts_nan_x", False))


def _drop_invalid_x(
    thetas: Tensor, xs: Tensor, allow_nan: bool = False
) -> Tuple[Tensor, Tensor, Tensor]:
    """Drop rows where `xs` is invalid and return `(thetas, xs, is_valid_x)`.

    When `allow_nan` is True, only rows containing Inf are dropped so that
    NaN-padded observations reach the posterior for validation.
    """
    if allow_nan:
        x_is_inf = (
            torch.isinf(xs.reshape(xs.shape[0], -1)).any(dim=1)
            if xs.numel() > 0
            else torch.zeros(xs.shape[0], dtype=torch.bool, device=xs.device)
        )
        num_nans = 0
        num_infs = int(x_is_inf.sum().item())
        is_valid_x = ~x_is_inf
        assert is_valid_x.sum() > 0, "No valid data entries left after excluding Infs."
    else:
        is_valid_x, num_nans, num_infs = handle_invalid_x(xs, exclude_invalid_x=True)

    if num_nans > 0 or num_infs > 0:
        dropped = (
            f"{num_infs} Infs" if allow_nan else f"{num_nans} NaNs and {num_infs} Infs"
        )
        warnings.warn(
            f"Found {dropped} in the data. "
            f"These will be ignored below. Beware that only {is_valid_x.sum()} "
            f"/ {len(xs)} samples are left.",
            stacklevel=3,
        )

    return thetas[is_valid_x.to(thetas.device)], xs[is_valid_x], is_valid_x


def remove_nans_and_infs_in_x(
    thetas: Tensor, xs: Tensor, allow_nan: bool = False
) -> Tuple[Tensor, Tensor]:
    """Remove invalid entries in x from both theta and x.

    Args:
        thetas: Tensor of shape (num_samples, dim_parameters).
        xs: Tensor of shape (num_samples, dim_observations).
        allow_nan: If True, keep rows containing NaN (e.g., when the posterior's
            embedding net accepts NaN-padded trials) and only drop rows with Inf.

    Returns:
        Tuple of filtered thetas and xs, both of shape (num_valid_samples, ...).
    """
    thetas, xs, _ = _drop_invalid_x(thetas, xs, allow_nan=allow_nan)
    return thetas, xs
