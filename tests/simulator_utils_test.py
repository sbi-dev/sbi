# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from torch import ones, zeros

from sbi.inference import simulate_for_sbi, simulate_from_theta
from sbi.simulators.linear_gaussian import diagonal_linear_gaussian
from sbi.simulators.simutils import simulate_in_batches
from sbi.utils.sbiutils import seed_all_backends, seed_random_states
from sbi.utils.torchutils import BoxUniform


@pytest.mark.filterwarnings("ignore:`simulate_in_batches` is deprecated")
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


def test_unseeded_calls_do_not_repeat_draws_and_follow_torch():
    def draws():
        torch.manual_seed(42)
        result = []
        for _ in range(5000):
            seed_random_states(None)
            result.append((torch.rand(1).item(), np.random.rand(), random.random()))
        return result

    first = draws()

    assert len(set(first)) == 5000
    assert first == draws()


def test_python_and_numpy_draw_different_numbers():
    seed_random_states(2**40 + 7)

    assert random.random() != np.random.random()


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

    simulate_for_sbi(
        diagonal_linear_gaussian, prior, 4, seed=42, show_progress_bar=False
    )

    assert torch.backends.cudnn.deterministic is False
    assert torch.backends.cudnn.benchmark is True


def _worker_flag_simulator(theta):
    """Report the cuDNN flag of the process that runs this simulator."""
    return torch.full((len(theta), 1), float(torch.backends.cudnn.deterministic))


def test_workers_leave_cudnn_flags(nondefault_cudnn_flags):
    # The workers seed themselves, so the simulator reports their flag back.
    x = simulate_from_theta(
        _worker_flag_simulator,
        zeros(4, 2),
        num_workers=2,
        simulation_batch_size=2,
        simulator_is_batched=True,
        seed=42,
        show_progress_bar=False,
    )

    assert x.unique().tolist() == [0.0]
