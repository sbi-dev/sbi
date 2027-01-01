# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import logging
import math
import time
import warnings
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.distributions.transforms as torch_tf
from torch import Tensor, as_tensor

from sbi.sbi_types import AcceptRejectFn, Proposal, SampleProposal
from sbi.utils.pbar import is_nested, nested_pbar_context, sampling_desc, tqdm
from sbi.utils.sbiutils import gradient_ascent, log_prob_or_potential

logger = logging.getLogger(__name__)


class LowAcceptanceError(RuntimeError):
    """Rejection sampling stopped because too few proposal draws were accepted.

    For posteriors that reject draws outside the prior support, e.g.
    `DirectPosterior`, this means leakage: most of the posterior estimate lies
    outside the prior bounds. It subclasses `RuntimeError`, which was raised before,
    so existing `except RuntimeError` clauses keep catching it.

    Attributes:
        acceptance_rate: Share of accepted draws so far, one per observation.
        num_accepted: Number of accepted draws so far, one per observation.
        num_drawn: Number of draws from the proposal so far, for each observation that
            still needs samples.
        num_samples: Number of requested samples per observation.
        timed_out: Whether `max_sampling_time` ran out, rather than no draw being
            accepted for an observation.
    """

    def __init__(
        self,
        message: str,
        *,
        acceptance_rate: Optional[List[float]] = None,
        num_accepted: Optional[List[int]] = None,
        num_drawn: int = 0,
        num_samples: int = 0,
        timed_out: bool = False,
    ):
        super().__init__(message)
        self.acceptance_rate = acceptance_rate
        self.num_accepted = num_accepted
        self.num_drawn = num_drawn
        self.num_samples = num_samples
        self.timed_out = timed_out


def _low_acceptance_options(
    suggest_sampling_options: bool,
    alternative_method: Optional[str],
    low_acceptance_hint: Optional[str],
) -> str:
    """What the caller can do about a low acceptance rate, for error messages."""
    msg = ""
    if suggest_sampling_options:
        msg += (
            " You can disable rejection sampling using "
            "`reject_outside_prior=False` to draw samples directly from "
            "the trained estimator."
        )
    if alternative_method is not None:
        msg += f" Consider switching to `{alternative_method}`."
    msg += " Low acceptance can also point to model misspecification."
    if low_acceptance_hint is not None:
        msg += f" {low_acceptance_hint}"
    return msg


def rejection_sample(
    potential_fn: Callable,
    proposal: Proposal,
    theta_transform: Optional[torch_tf.Transform] = None,
    num_samples: int = 1,
    show_progress_bars: bool = False,
    warn_acceptance: float = 0.01,
    max_sampling_batch_size: int = 10_000,
    num_samples_to_find_max: int = 10_000,
    num_iter_to_find_max: int = 100,
    m: float = 1.2,
    max_sampling_time: Optional[float] = None,
    return_partial_on_timeout: bool = False,
    device: str = "cpu",
) -> Tuple[Tensor, Tensor]:
    r"""Return samples from a `potential_fn` obtained via rejection sampling.

    This function uses rejection sampling with samples from posterior in order to
        1) obtain posterior samples within the prior support, and
        2) calculate the fraction of accepted samples as a proxy for correcting the
           density during evaluation of the posterior.

    Args:
        potential_fn: The potential to sample from. The potential should be passed as
            the logarithm of the desired distribution.
        proposal: The proposal from which to draw candidate samples. Must have a
            `sample()` and a `log_prob()` method.
        num_samples: Desired number of samples.
        show_progress_bars: Whether to show a progressbar during sampling.
        warn_acceptance: A minimum acceptance rate under which to warn about slowness.
        max_sampling_batch_size: Batch size for drawing samples from the posterior.
            Takes effect only in the second iteration of the loop below, i.e., in case
            of leakage or `num_samples>max_sampling_batch_size`. Larger batch size
            speeds up sampling.
        num_samples_to_find_max: Number of samples that are used to find the maximum
            of the `potential_fn / proposal` ratio.
        num_iter_to_find_max: Number of gradient ascent iterations to find the maximum
            of the `potential_fn / proposal` ratio.
        m: Multiplier to the maximum ratio between potential function and the
            proposal. This factor is applied after already having scaled the proposal
            with the maximum ratio of the `potential_fn / proposal` ratio. A higher
            value will ensure that the samples are indeed from the correct
            distribution, but will increase the fraction of rejected samples and thus
            computation time.
        max_sampling_time: Optional maximum allowed sampling time (in seconds).
            If this time is exceeded, rejection sampling is aborted and a RuntimeError
            is raised (unless `return_partial_on_timeout=True`). This prevents jobs
            from stalling indefinitely when the acceptance rate is extremely low. If
            None, sampling raises a RuntimeError once no draw is accepted after
            `max(100 * max_sampling_batch_size, 1_000_000)` draws.
        return_partial_on_timeout: If True and `max_sampling_time` is exceeded, return
            the samples collected so far instead of raising a RuntimeError. A warning
            will be issued indicating the partial return. Default is False.
        device: Device of the uniform draws that decide acceptance.

    Returns:
        Accepted samples and acceptance rate as scalar Tensor. A request with
        `num_samples == 0` returns empty samples and a `nan` acceptance rate.
    Raises:
        LowAcceptanceError: Without `max_sampling_time`, if an observation has no
            accepted draw after `max(100 * max_sampling_batch_size, 1_000_000)`
            draws. With `max_sampling_time`, if the time runs out while the
            acceptance rate is below `warn_acceptance`; a timeout at a higher
            acceptance rate raises a plain `RuntimeError`.
    """
    if num_samples == 0:
        empty = proposal.sample((1,)).reshape(1, -1)[:0]
        return empty, as_tensor(float("nan"), device=empty.device)

    if theta_transform is None:
        theta_transform = torch_tf.IndependentTransform(
            torch_tf.identity_transform, reinterpreted_batch_ndims=1
        )

    with nested_pbar_context():
        samples_to_find_max = proposal.sample((num_samples_to_find_max,))

    # Define a potential as the ratio between target distribution and proposal.
    # One value per sample: a 1-D proposal without `Independent` returns (N, 1).
    def potential_over_proposal(theta, track_gradients: bool):
        num_theta = theta.shape[0]
        return potential_fn(theta).reshape(num_theta) - log_prob_or_potential(
            proposal, theta, track_gradients=track_gradients
        ).reshape(num_theta)

    # Search for the maximum of the ratio. It needs gradients also when the caller
    # samples under `torch.no_grad()`.
    with torch.enable_grad():
        _, max_log_ratio = gradient_ascent(
            potential_fn=lambda theta: potential_over_proposal(
                theta, torch.is_grad_enabled()
            ),
            inits=samples_to_find_max,
            theta_transform=theta_transform,
            num_iter=num_iter_to_find_max,
            learning_rate=0.01,
            num_to_optimize=max(1, int(num_samples_to_find_max / 10)),
            show_progress_bars=False,
        )

    if not torch.isfinite(max_log_ratio):
        raise RuntimeError(
            "Rejection sampling found no finite maximum of the ratio between the "
            f"potential and the proposal (found {max_log_ratio.item()}). Increase "
            "`num_samples_to_find_max` if the proposal misses where the potential is "
            "finite, or use a proposal with heavier tails than the potential."
        )

    if m < 1.0:
        warnings.warn(
            "A value of m < 1.0 will lead to systematically wrong results.",
            stacklevel=2,
        )

    log_envelope = max_log_ratio + torch.log(torch.as_tensor(m))

    def accept_reject_fn(theta: Tensor) -> Tensor:
        ratio = torch.exp(potential_over_proposal(theta, False) - log_envelope)
        return ratio > torch.rand(ratio.shape).to(device)

    samples, acceptance_rate = accept_reject_sample(
        proposal=lambda sample_shape: proposal.sample(sample_shape).reshape(
            sample_shape[0], -1
        ),
        accept_reject_fn=accept_reject_fn,
        num_samples=num_samples,
        show_progress_bars=show_progress_bars,
        warn_acceptance=warn_acceptance,
        max_sampling_batch_size=max_sampling_batch_size,
        alternative_method="build_posterior(..., sample_with='mcmc')",
        max_sampling_time=max_sampling_time,
        return_partial_on_timeout=return_partial_on_timeout,
        low_acceptance_hint="You can set `max_sampling_time` to limit the runtime.",
        # `reject_outside_prior=False` would sample the proposal, not the posterior.
        suggest_sampling_options=False,
    )
    return samples, acceptance_rate[0]


@torch.no_grad()
def accept_reject_sample(
    proposal: SampleProposal,
    accept_reject_fn: AcceptRejectFn,
    num_samples: int,
    num_xos: int = 1,
    show_progress_bars: bool = False,
    warn_acceptance: float = 0.01,
    max_sampling_batch_size: int = 10_000,
    proposal_sampling_kwargs: Optional[Dict] = None,
    alternative_method: Optional[str] = None,
    max_sampling_time: Optional[float] = None,
    return_partial_on_timeout: bool = False,
    low_acceptance_hint: Optional[str] = None,
    suggest_sampling_options: bool = True,
    skip_finished_xos: bool = False,
    **kwargs,
) -> Tuple[Tensor, Tensor]:
    r"""Returns samples from a proposal according to an acceptance criterion.

    This is relevant for snpe methods and flows for which the posterior tends to have
    mass outside the prior support.

    This function uses rejection sampling with samples from posterior in order to
        1) obtain posterior samples within the prior support, and
        2) calculate the fraction of accepted samples as a proxy for correcting the
           density during evaluation of the posterior.

    Args:
        proposal: A callable following the `SampleProposal` protocol, i.e., takes
            `sample_shape` as first argument (and kwargs as needed). Returns samples
            from the proposal distribution with shape (*sample_shape, event_dim).
        accept_reject_fn: A callable following the `AcceptRejectFn` protocol that
            evaluates which samples are accepted or rejected. Takes a batch of
            parameters and returns a boolean tensor indicating which are accepted.
        num_samples: Desired number of samples.
        num_xos: Number of conditions for batched_sampling (currently only accepting
            one batch dimension for the condition).
        show_progress_bars: Whether to show a progressbar during sampling.
        warn_acceptance: A minimum acceptance rate under which to warn about slowness.
        max_sampling_batch_size: Batch size for drawing samples from the posterior.
            Takes effect only in the second iteration of the loop below, i.e., in case
            of leakage or `num_samples>max_sampling_batch_size`. Larger batch size
            speeds up sampling.
        proposal_sampling_kwargs: Arguments that are passed to `proposal.sample()`.
        alternative_method: An alternative method for sampling from the restricted
            proposal. E.g., for SNPE, we suggest to sample with MCMC if the rejection
            rate is too high. Used only for printing during a potential warning.
        max_sampling_time: Optional maximum allowed sampling time (in seconds).
            If exceeded, the sampling loop is interrupted and a RuntimeError is raised
            unless `return_partial_on_timeout=True`. This prevents infinite or
            excessively slow rejection sampling runs, e.g. in cases of heavy leakage
            or extremely low acceptance rates. If None, sampling raises a
            RuntimeError once an observation has no accepted draw after
            `max(100 * max_sampling_batch_size, 1_000_000)` draws.
        return_partial_on_timeout: If True and `max_sampling_time` is exceeded, return
            the samples collected so far instead of raising a RuntimeError. A warning
            will be issued indicating the partial return. Default is False.
        low_acceptance_hint: What a low acceptance rate means for the caller, e.g.
            leakage for NPE. Appended to the low-acceptance warnings, and to the
            timeout error when the acceptance rate is below `warn_acceptance`.
        suggest_sampling_options: Whether the low-acceptance warning and the timeout
            error suggest `max_sampling_time` and `reject_outside_prior=False`. Set it
            to False when the caller does not offer these options.
        skip_finished_xos: Whether to draw only for the observations that still need
            samples. `proposal` then gets only their rows of `condition`, which must be
            in `proposal_sampling_kwargs`, and `accept_reject_fn` only their draws. The
            draws for an observation must not depend on the other rows. A batch has up
            to `max_sampling_batch_size * num_xos` draws in total.
        kwargs: Absorb additional unused arguments that can be passed to
            `rejection_sample()`. Warn if not empty.

    Returns:
        Accepted samples of shape `(sample_dim, *event_shape)` for one observation, or
        `(sample_dim, num_xos, *event_shape)` for several, and acceptance rates for
        each observation. A request with `num_samples == 0` returns empty samples and
        `nan` acceptance rates.
    Raises:
        LowAcceptanceError: Without `max_sampling_time`, if an observation has no
            accepted draw after `max(100 * max_sampling_batch_size, 1_000_000)`
            draws. With `max_sampling_time`, if the time runs out while the
            acceptance rate is below `warn_acceptance`; a timeout at a higher
            acceptance rate raises a plain `RuntimeError`.
    """
    if kwargs:
        logger.warning(
            f"You passed arguments to `rejection_sampling_parameters` that "
            f"are unused when you do not specify a `proposal` in the same "
            f"dictionary. The unused arguments are: {kwargs}"
        )

    # Progress bar can be skipped, e.g. when sampling after each round just for
    # logging.
    if proposal_sampling_kwargs is None:
        proposal_sampling_kwargs = {}

    num_remaining = num_samples

    # NOTE: We might want to change this to a more general approach in the future.
    # Currently limited to a single "batch_dim" for the condition.
    # But this would require giving the method the condition_shape explicitly...
    if "condition" in proposal_sampling_kwargs:
        num_xos = proposal_sampling_kwargs["condition"].shape[0]

    if max_sampling_batch_size < 1:
        raise ValueError(
            f"`max_sampling_batch_size` must be at least 1, got "
            f"{max_sampling_batch_size}."
        )

    if num_samples == 0:
        samples = proposal(torch.Size((1,)), **proposal_sampling_kwargs)[:0]
        return samples, torch.full((num_xos,), float("nan"), device=samples.device)

    pbar = tqdm(
        disable=not show_progress_bars or is_nested(),
        total=num_samples,
        desc=sampling_desc(num_samples, "rejection", num_xos=num_xos),
    )

    # Accepted draws of all batches, and the slot of each in the flattened
    # `(num_samples, num_xos)` output: every observation keeps its first ones.
    accepted, slots = [], []

    def collect(num_collected: int) -> Tensor:
        event_shape = accepted[0].shape[1:]
        samples = accepted[0].new_empty((num_collected * num_xos, *event_shape))
        for draws, index in zip(accepted, slots, strict=True):
            keep = index < len(samples)
            samples[index[keep]] = draws[keep]
        return samples.reshape(num_collected, *draw_shape)

    # Observations to draw for: all, or the unfinished ones with `skip_finished_xos`.
    pending = torch.arange(num_xos, device="cpu")
    acceptance_rate = torch.full((num_xos,), float("Nan"), device="cpu")
    leakage_warning_raised = False

    # To cover cases with few samples without leakage:
    sampling_batch_size = min(num_samples, max_sampling_batch_size)
    num_sampled_total = torch.zeros(num_xos, dtype=torch.long, device="cpu")
    num_samples_possible = 0
    # Without a time limit, stop when an observation has no accepted draw after this
    # many draws. The floor keeps the limit when callers cap the batch size.
    max_draws_without_acceptance = max(100 * max_sampling_batch_size, 1_000_000)
    # Shape of one draw without the sample dim: `(*event_shape)` for flat proposals,
    # `(num_xos, *event_shape)` for batched ones. Set at the first draw.
    draw_shape = torch.Size()

    start_time = time.time()
    while num_remaining > 0:
        if (
            max_sampling_time is not None
            and (time.time() - start_time) > max_sampling_time
        ):
            # Check if we have any samples collected
            num_collected = num_samples - num_remaining
            pbar.close()
            if return_partial_on_timeout and num_collected > 0:
                warnings.warn(
                    f"Timeout exceeded after collecting {num_collected}/{num_samples}"
                    f" samples. Returning partial results.",
                    stacklevel=2,
                )
                # Return partial samples with proper shape
                samples = collect(num_collected)
                return samples, as_tensor(acceptance_rate, device=samples.device)
            msg = (
                "Sampling aborted early because rejection sampling exceeded "
                "max_sampling_time."
            )
            if (
                num_samples_possible > 0
                and acceptance_rate.min().item() < warn_acceptance
            ):
                msg += " This is likely due to extremely low acceptance."
                msg += _low_acceptance_options(
                    suggest_sampling_options, alternative_method, low_acceptance_hint
                )
                raise LowAcceptanceError(
                    msg,
                    acceptance_rate=acceptance_rate.tolist(),
                    num_accepted=num_sampled_total.tolist(),
                    num_drawn=num_samples_possible,
                    num_samples=num_samples,
                    timed_out=True,
                )
            raise RuntimeError(msg)

        if (
            max_sampling_time is None
            and num_samples_possible >= max_draws_without_acceptance
            and (num_sampled_total == 0).any()
        ):
            pbar.close()
            msg = (
                f"Rejection sampling accepted no sample after {num_samples_possible} "
                "draws from the proposal"
                + (" for at least one observation." if num_xos > 1 else ".")
            )
            if suggest_sampling_options:
                msg += " Set `max_sampling_time` to sample for longer."
            raise LowAcceptanceError(
                msg
                + _low_acceptance_options(
                    suggest_sampling_options, alternative_method, low_acceptance_hint
                ),
                acceptance_rate=acceptance_rate.tolist(),
                num_accepted=num_sampled_total.tolist(),
                num_drawn=num_samples_possible,
                num_samples=num_samples,
                timed_out=False,
            )

        # Sample and reject.
        if skip_finished_xos:
            condition = proposal_sampling_kwargs["condition"]
            batch_kwargs = {
                **proposal_sampling_kwargs,
                "condition": condition[pending.to(condition.device)],
            }
        else:
            batch_kwargs = proposal_sampling_kwargs
        with nested_pbar_context():
            candidates = proposal(torch.Size((sampling_batch_size,)), **batch_kwargs)
        if num_samples_possible == 0:
            draw_shape = candidates.shape[1:]
        # SNPE-style rejection-sampling when the proposal is the neural net.
        are_accepted = accept_reject_fn(candidates)

        # Reshape necessary in certain cases which do not follow the shape conventions
        # of the "DensityEstimator" class.
        are_accepted = are_accepted.reshape(sampling_batch_size, len(pending))
        candidates_to_reject = candidates.reshape(
            sampling_batch_size, len(pending), *candidates.shape[candidates.ndim - 1 :]
        )

        num_before = num_sampled_total[pending].to(are_accepted.device)
        positions = num_before + are_accepted.cumsum(dim=0) - 1
        keep = are_accepted & (positions < num_samples)
        if keep.any():
            accepted.append(candidates_to_reject[keep])
            slots.append((positions * num_xos + pending.to(positions.device))[keep])

        # Update.
        # Note: For any condition of shape (*batch_shape, *condition_shape), the
        # samples will be of shape(sampling_batch_size,*batch_shape, *event_shape)
        # and hence work in dim = 0.
        num_accepted = are_accepted.sum(dim=0).cpu()
        num_sampled_total[pending] += num_accepted
        num_samples_possible += sampling_batch_size
        num_collected = min(int(num_sampled_total.min()), num_samples)
        pbar.update(num_collected - (num_samples - num_remaining))
        num_remaining = num_samples - num_collected

        # To avoid endless sampling when leakage is high, we raise a warning if the
        # acceptance rate is too low after the first 1_000 samples.
        acceptance_rate[pending] = num_sampled_total[pending] / num_samples_possible
        min_acceptance_rate = acceptance_rate.min().item()

        if skip_finished_xos and num_remaining > 0:
            pending = (num_sampled_total < num_samples).nonzero()[:, 0]
            # Aim at the draws that 90% of the pending observations need, so that a few
            # slow ones do not make the others overdraw. Without an accepted draw, the
            # rate is unknown: draw ten times as many as so far. At least 100 draws.
            num_missing = num_samples - num_sampled_total[pending]
            num_needed = torch.where(
                num_sampled_total[pending] > 0,
                1.5 * num_missing.double() / acceptance_rate[pending],
                10.0 * num_samples_possible,
            )
            num_draws = num_needed.kthvalue(math.ceil(0.9 * len(pending))).values
            sampling_batch_size = min(
                max_sampling_batch_size * num_xos // len(pending),
                max(int(num_draws), 100),
            )
        else:
            # For remaining iterations (leakage or many samples) continue
            # sampling with fixed batch size, reduced in cased the number
            # of remaining samples is low. The `max(..., 1e-12)` is to avoid division
            # by zero if acceptance rate is zero.
            sampling_batch_size = min(
                max_sampling_batch_size,
                max(int(1.5 * num_remaining / max(min_acceptance_rate, 1e-12)), 100),
            )
        if (
            num_samples_possible > (sampling_batch_size - 1)
            and min_acceptance_rate < warn_acceptance
            and not leakage_warning_raised
            and num_remaining > 0
        ):
            warn_msg = (
                f"Only {min_acceptance_rate:.3%} proposal samples are accepted. "
                "It may take a long time to collect the remaining "
                f"{num_remaining} samples."
            )
            if suggest_sampling_options:
                warn_msg += (
                    " You can prevent very long runtimes by setting "
                    "`max_sampling_time` to limit runtime, or disabling "
                    "rejection sampling (e.g. via `reject_outside_prior=False` "
                    "in `posterior.sample()` when available)."
                )
            if alternative_method is not None:
                warn_msg += (
                    " Alternatively, consider interrupting (Ctrl-C) and "
                    f"switching to `{alternative_method}`."
                )
            if low_acceptance_hint is not None:
                warn_msg += f" {low_acceptance_hint}"
            logger.warning(warn_msg)

            leakage_warning_raised = True  # Ensure warning is raised just once.

    pbar.close()

    samples = collect(num_samples)
    return samples, as_tensor(acceptance_rate, device=samples.device)


@torch.no_grad()
def count_accepted(
    proposal: Callable[[int, Tensor], Tensor],
    accept_reject_fn: AcceptRejectFn,
    num_xos: int,
    target_accepted: int,
    max_num_draws: int,
    max_sampling_batch_size: int = 10_000,
    show_progress_bars: bool = False,
) -> Tuple[Tensor, Tensor]:
    r"""Count accepted proposal draws per observation to estimate acceptance rates.

    For every observation, draws until `target_accepted` draws are accepted or
    `max_num_draws` draws are made. The draws are counted, not kept. Observations go
    in chunks that fit 20% more than `target_accepted` draws each into one call of
    `proposal`, and one call gets at most `max_sampling_batch_size` draws, so memory
    does not grow with the number of draws or observations.

    Args:
        proposal: Called as `proposal(num_draws, indices)` with an index tensor of
            observations, returns `num_draws` draws for each of them, of shape
            `(num_draws, len(indices), *event_shape)`.
        accept_reject_fn: A callable following the `AcceptRejectFn` protocol that
            returns which draws are accepted.
        num_xos: Number of observations.
        target_accepted: Number of accepted draws after which an observation stops.
        max_num_draws: Number of draws after which an observation stops, whatever it
            accepted.
        max_sampling_batch_size: Maximum number of draws per call of `proposal`.
        show_progress_bars: Whether to show the number of finished observations.

    Returns:
        Number of accepted draws and number of draws, one per observation.
    """
    if not 1 <= target_accepted <= max_num_draws or max_sampling_batch_size < 1:
        raise ValueError(
            f"Cannot collect {target_accepted} accepted draws with at most "
            f"{max_num_draws} draws and {max_sampling_batch_size} draws at once: "
            "`num_rejection_samples` must be at least 1 and at most `max_num_draws`, "
            "and the batch size at least 1."
        )
    accepted = torch.zeros(num_xos, dtype=torch.long, device="cpu")
    drawn = torch.zeros(num_xos, dtype=torch.long, device="cpu")
    pbar = tqdm(
        disable=not show_progress_bars or is_nested(),
        total=num_xos,
        desc=f"Counting accepted draws for {num_xos} observation(s)",
    )
    chunk_size = max(1, max_sampling_batch_size // math.ceil(1.2 * target_accepted))
    for pending in torch.arange(num_xos, device="cpu").split(chunk_size):
        # Pending observations get the same draws in every step, so one count holds.
        num_drawn = 0
        while pending.numel() > 0:
            # Aim at the slowest pending observation: draw the expected number of draws
            # for its missing hits, at its rate so far, plus 20% so that one more call
            # usually suffices; before its first hit, draw twice as many as so far.
            # Stay within the batch size and the cap.
            fewest = int(accepted[pending].min())
            num_draws = 1.2 * (target_accepted - fewest)
            if fewest > 0:
                num_draws *= num_drawn / fewest
            elif num_drawn > 0:
                num_draws = 2 * num_drawn
            num_draws = min(
                math.ceil(num_draws),
                max_sampling_batch_size // pending.numel(),
                max_num_draws - num_drawn,
            )
            are_accepted = accept_reject_fn(proposal(num_draws, pending))
            accepted[pending] += are_accepted.reshape(num_draws, -1).sum(dim=0).cpu()
            num_drawn += num_draws

            done = (accepted[pending] >= target_accepted) | (num_drawn >= max_num_draws)
            drawn[pending[done]] = num_drawn
            pbar.update(int(done.sum()))
            pending = pending[~done]
    pbar.close()
    return accepted, drawn
