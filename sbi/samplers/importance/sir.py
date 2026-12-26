# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from typing import Callable

import torch
from torch import Tensor

from sbi.samplers.importance.importance_sampling import importance_sample
from sbi.sbi_types import Proposal
from sbi.utils.pbar import is_nested, nested_pbar_context, sampling_desc, tqdm

_MAX_CANDIDATES_WITHOUT_SAMPLE = 100_000


def sampling_importance_resampling(
    potential_fn: Callable,
    proposal: Proposal,
    num_samples: int = 1,
    num_candidate_samples: int = 32,
    max_sampling_batch_size: int = 10_000,
    show_progress_bars: bool = False,
    **kwargs,
) -> Tensor:
    """Return samples obtained with sampling importance resampling (SIR).

    Args:
        potential_fn: Potential function $log(p(\theta))$ from which to draw samples.
        proposal: Proposal distribution for SIR.
        num_samples: Number of samples to draw.
        num_candidate_samples: Number of proposed samples from which only one is
            selected based on its importance weight.
        max_sampling_batch_size: The batchsize of samples being drawn from the
            proposal at every iteration.
        show_progress_bars: Whether to show a progress bar.

    Returns:
        Tensor: Samples of shape (num_samples, event_shape).

    Raises:
        ValueError: If `num_samples`, `num_candidate_samples` or
            `max_sampling_batch_size` is not positive.
        RuntimeError: If none of the first 100_000 or more candidates has a finite
            importance weight.
    """
    for name, value in (
        ("num_samples", num_samples),
        ("num_candidate_samples", num_candidate_samples),
        ("max_sampling_batch_size", max_sampling_batch_size),
    ):
        if value < 1:
            raise ValueError(f"{name} must be positive, got {value}.")

    selected_samples = []

    sampling_batch_size = min(num_samples, max_sampling_batch_size)

    num_remaining = num_samples
    num_candidates_drawn = 0
    pbar = tqdm(
        disable=not show_progress_bars or is_nested(),
        total=num_samples,
        desc=sampling_desc(num_samples, "sir"),
    )

    while num_remaining > 0:
        batch_size = min(sampling_batch_size, num_remaining)
        with torch.no_grad():
            with nested_pbar_context():
                thetas, log_weights = importance_sample(
                    potential_fn=potential_fn,
                    proposal=proposal,
                    num_samples=batch_size * num_candidate_samples,
                )
            # NaN and +inf count as zero weight. One would make its whole group NaN.
            log_weights = log_weights.masked_fill(
                ~log_weights.isfinite(), float("-inf")
            ).reshape(batch_size, num_candidate_samples)
            weights = log_weights.softmax(-1).cumsum(-1)
            uniform_decision = torch.rand(batch_size, 1, device=log_weights.device)
            # Strict, so that a draw of 0 cannot select a zero-weight candidate.
            mask = torch.cumsum(weights > uniform_decision, -1) == 1
            samples = thetas.reshape(batch_size, num_candidate_samples, -1)[mask]
            selected_samples.append(samples)

        num_remaining -= samples.shape[0]
        pbar.update(samples.shape[0])

        # A group whose candidates all have weight zero yields no sample, so with
        # zero weight everywhere the loop would never end.
        num_candidates_drawn += batch_size * num_candidate_samples
        if (
            num_remaining == num_samples
            and num_candidates_drawn >= _MAX_CANDIDATES_WITHOUT_SAMPLE
        ):
            pbar.close()
            raise RuntimeError(
                f"None of the {num_candidates_drawn} candidates drawn from the "
                "proposal has a finite importance weight, i.e., the potential is "
                "-inf or NaN for all of them. Check that the proposal overlaps with "
                "the support of the target."
            )
    pbar.close()

    selected_samples = torch.cat(selected_samples)
    return selected_samples
