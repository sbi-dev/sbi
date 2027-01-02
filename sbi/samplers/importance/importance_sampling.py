# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from contextlib import nullcontext
from math import sqrt
from typing import Tuple

import torch
from torch import Tensor

from sbi.sbi_types import Proposal
from sbi.utils.pbar import nested_pbar_context
from sbi.utils.sbiutils import log_prob_or_potential


@torch.no_grad()
def importance_sample(
    potential_fn,
    proposal: Proposal,
    num_samples: int = 1,
    show_progress_bars: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Returns samples from proposal and log(importance weights).

    Args:
        potential_fn: Unnormalized potential function.
        proposal: Proposal distribution with `.sample()` and `.log_prob()` methods.
        num_samples: Number of samples to draw.
        show_progress_bars: Whether to show the progress bar of the proposal, if it
            has one.

    Returns:
        Samples and logarithm of importance weights, computed without gradients.

    Raises:
        ValueError: If `num_samples` is not positive, or if the potential or the
            proposal does not return one log-probability per sample.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be positive, got {num_samples}.")

    # The proposal's own progress bar, if it has one, is the only bar here. It is
    # suppressed like a nested bar unless progress bars are requested.
    with nullcontext() if show_progress_bars else nested_pbar_context():
        samples = proposal.sample((num_samples,))

    potential_logprobs = potential_fn(samples)
    proposal_logprobs = log_prob_or_potential(proposal, samples)
    # One value per sample: a 1-D distribution without `Independent` returns
    # (N, 1), which would broadcast against (N,) to an (N, N) tensor.
    for name, logprobs in (
        ("potential", potential_logprobs),
        ("proposal", proposal_logprobs),
    ):
        if logprobs.numel() != num_samples or (
            logprobs.ndim > 0 and logprobs.shape[0] != num_samples
        ):
            raise ValueError(
                f"The {name} must return one log-probability per sample, but "
                f"returned shape {tuple(logprobs.shape)} for {num_samples} samples. "
                "Wrap a distribution with one value per parameter in "
                "`torch.distributions.Independent(dist, 1)`, and check that a "
                "custom potential does not broadcast or reduce over the samples."
            )
    log_importance_weights = potential_logprobs.reshape(
        num_samples
    ) - proposal_logprobs.reshape(num_samples)

    return samples, log_importance_weights


def exponentiate_weights(log_weights: Tensor) -> Tensor:
    """Subtracts the maximum of the `log_weights` and then exponentiates them.

    It also filters out infinite `log_weights`, thus the input and output shape can
    differ.

    Args:
        log_weights: Logarithm of the importance weights.

    Returns:
        Tensor: Importance weights.
    """
    log_weights = log_weights[torch.isfinite(log_weights)]
    if log_weights.numel() == 0:
        return log_weights
    logweights_max = log_weights.max()
    weights = torch.exp(log_weights - logweights_max)
    return weights


def largest_weight_indices(weights: Tensor) -> Tensor:
    """Returns the indices of the largest weights.

    Args:
        weights: Weights of which to return the largest indices. Usually importance
            weights.

    Returns:
        Tensor: The indices of the largest importance weights.
    """
    # Compute number of weights that are used for estimating the Pareto distribution.
    # Vehtari, Gelman, Gabry, 2017.
    # Yao, Vehtari, Simpson, Gelman, 2018
    number_of_weights = int(min(len(weights) / 5, 3 * sqrt(len(weights))))
    _, inds = weights.sort()
    if number_of_weights == 0:
        return inds[:0]
    return inds[-number_of_weights:]


def gpdfit(
    x: Tensor, sorted: bool = True, eps: float = 1e-8, return_quadrature: bool = False
) -> Tuple:
    """Maximum a posteriori estimate of a Generalized Pareto distribution.

    Pytorch version of gpdfit according to
    https://github.com/avehtari/PSIS/blob/master/py/psis.py. This function will compute
    a MAP (more stable than the MLE estimator).

    Args:
        x: Tensor of floats, the data which is used to fit the GPD.
        sorted: If x is already sorted
        eps: Numerical stability jitter
        return_quadrature: Whether to return individual results.
    Returns:
        Tuple: Parameters of the Generalized Pareto Distribution.

    """
    if x.ndim != 1 or x.numel() == 0:
        raise ValueError(
            "Input tensor `x` must be a non-empty 1D tensor, "
            f"got shape {tuple(x.shape)}."
        )
    if not sorted:
        x, _ = x.sort()
    N = len(x)
    PRIOR = 3
    M = 30 + int(sqrt(N))

    bs = torch.arange(1, M + 1, device=x.device)
    bs = 1 - torch.sqrt(M / (bs - 0.5))
    bs /= PRIOR * x[int(N / 4 + 0.5) - 1]
    bs += 1 / x[-1]

    ks = -bs
    temp = ks[:, None] * x
    ks = torch.log1p(temp).mean(dim=1)
    L = N * (torch.log(-bs / ks) - ks - 1)

    temp = torch.exp(L - L[:, None])
    w = 1 / torch.sum(temp, dim=1)

    dii = w >= 10 * eps
    if not torch.all(dii):
        w = w[dii]
        bs = bs[dii]
    w /= w.sum()

    # posterior mean for b
    b = torch.sum(bs * w)
    # Estimate for k
    temp = (-b) * x
    temp = torch.log1p(temp)
    k = torch.mean(temp)
    if return_quadrature:
        temp = -x
        temp = bs[:, None] * temp
        temp = torch.log1p(temp)
        ks = torch.mean(temp, dim=1)

    # estimate for sigma
    sigma = -k / b * N / (N - 0)
    # weakly informative prior for k
    a = 10
    k = k * N / (N + a) + a * 0.5 / (N + a)
    if return_quadrature:
        ks *= N / (N + a)
        ks += a * 0.5 / (N + a)

    if return_quadrature:
        return k, sigma, ks, w
    else:
        return k, sigma
