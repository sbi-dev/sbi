# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import pytest
import torch
from torch import ones, zeros

from sbi.inference import simulate_for_sbi
from sbi.simulators.linear_gaussian import diagonal_linear_gaussian
from sbi.simulators.simutils import simulate_in_batches
from sbi.utils.sbiutils import seed_all_backends
from sbi.utils.torchutils import BoxUniform


@pytest.mark.parametrize("num_sims", (0, 10))
@pytest.mark.parametrize("batch_size", (1, 10))
@pytest.mark.parametrize(
    "simulator", (diagonal_linear_gaussian, lambda theta: torch.randn(len(theta), 2))
)
@pytest.mark.parametrize("seed", (None, 42))
def test_simulate_in_batches(
    num_sims,
    batch_size,
    simulator,
    seed,
    prior=BoxUniform(zeros(5), ones(5)),
):
    """Test combinations of num_sims and simulation_batch_size."""

    theta = prior.sample((num_sims,))
    # run twice to check seeding.
    x1 = simulate_in_batches(simulator, theta, batch_size, seed=seed)
    x2 = simulate_in_batches(simulator, theta, batch_size, seed=seed)

    if seed is None and num_sims > 0:
        assert not torch.equal(x1, x2)
    else:
        assert torch.equal(x1, x2)


def test_seeded_simulate_in_batches_does_not_depend_on_num_workers():
    """Every call gets its own seed, so workers do not change or repeat the noise."""
    theta = zeros(30, 2)
    x, x_with_workers = [
        simulate_in_batches(
            lambda theta: theta + torch.randn_like(theta),
            theta,
            num_workers=num_workers,
            seed=0,
            show_progress_bars=False,
        )
        for num_workers in [1, 2]
    ]

    assert len(torch.unique(x, dim=0)) == 30
    assert torch.equal(x, x_with_workers)


@pytest.mark.parametrize("batch_size", (1, None))
def test_simulate_in_batches_with_scalar_parameters(batch_size):
    """Parameters of shape (num_simulations,), e.g. from MCABC with a scalar prior."""
    theta = torch.rand(10)

    x = simulate_in_batches(
        lambda theta: theta[:, None] + 1, theta, batch_size, show_progress_bars=False
    )

    assert torch.equal(x, theta[:, None] + 1)


@pytest.fixture
def nondefault_cudnn_flags():
    """Set the cuDNN flags to values seeding must not overwrite, then restore them.

    The default of `deterministic=False, benchmark=False` cannot tell whether a call
    left the flags alone or set them, so we start from a non-default state.
    """
    flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    yield
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags


def test_seed_all_backends_sets_cudnn_flags(nondefault_cudnn_flags):
    seed_all_backends(42)

    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_simulating_leaves_cudnn_flags(nondefault_cudnn_flags):
    """Simulating must not change global cuDNN settings, see #2159."""
    prior = BoxUniform(zeros(5), ones(5))
    theta = prior.sample((4,))

    simulate_for_sbi(
        diagonal_linear_gaussian, prior, 4, seed=42, show_progress_bar=False
    )
    simulate_in_batches(
        diagonal_linear_gaussian, theta, 2, seed=42, show_progress_bars=False
    )

    assert torch.backends.cudnn.deterministic is False
    assert torch.backends.cudnn.benchmark is True


def _worker_flag_simulator(theta):
    """Report the cuDNN flag of the process that runs this simulator."""
    return torch.full((len(theta), 1), float(torch.backends.cudnn.deterministic))


def test_workers_leave_cudnn_flags(nondefault_cudnn_flags):
    # The workers seed themselves, so the simulator reports their flag back.
    x = simulate_in_batches(
        _worker_flag_simulator,
        zeros(4, 2),
        2,
        num_workers=2,
        seed=42,
        show_progress_bars=False,
    )

    assert x.unique().tolist() == [0.0]
