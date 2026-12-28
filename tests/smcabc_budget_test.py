# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

"""Regression tests for SMCABC's budget accounting with repeated simulations."""

import pytest
import torch

from sbi.inference.abc.smcabc import SMCABC
from sbi.utils import BoxUniform


@pytest.mark.parametrize("iid", [3, 10])
def test_smcabc_resets_budget_across_calls_with_iid_simulations(iid):
    calls = 0

    def simulator(theta):
        nonlocal calls
        calls += theta.shape[0]
        return theta + 0.1 * torch.randn_like(theta)

    smc = SMCABC(
        simulator,
        BoxUniform(-torch.ones(2), torch.ones(2)),
        distance="mmd",
        distance_kwargs={"scale": 1.0},
        show_progress_bars=False,
    )
    for budget in (12, 13):
        calls = 0
        torch.manual_seed(42)
        smc(
            torch.zeros((iid, 2)),
            num_particles=10,
            num_initial_pop=10,
            num_simulations=budget,
            epsilon_decay=0.5,
            num_iid_samples=iid,
        )
        assert calls == budget * iid
        assert smc.simulation_counter == calls


@pytest.mark.parametrize("iid", [3, 10])
@pytest.mark.parametrize("use_last_pop_samples", [True, False])
def test_smcabc_budget_exhaustion_when_no_new_particles_accepted(
    iid, use_last_pop_samples
):
    torch.manual_seed(0)
    calls = 0
    initial = 10

    def simulator(theta):
        nonlocal calls
        # Initial population matches the observation; every subsequent candidate
        # is much farther away, so the final capped batch accepts nothing.
        value = 0.0 if calls < initial * iid else 1000.0
        calls += theta.shape[0]
        return torch.full_like(theta, value)

    smc = SMCABC(
        simulator,
        BoxUniform(-torch.ones(2), torch.ones(2)),
        distance="mmd",
        distance_kwargs={"scale": 1.0},
        show_progress_bars=False,
    )
    calls = 0
    _, summary = smc(
        torch.zeros((iid, 2)),
        num_particles=10,
        num_initial_pop=initial,
        num_simulations=initial + 2,
        epsilon_decay=0.5,
        num_iid_samples=iid,
        use_last_pop_samples=use_last_pop_samples,
        return_summary=True,
    )
    assert calls == (initial + 2) * iid
    assert smc.simulation_counter == calls
    assert len(summary["particles"]) == 2
    # All returned particles come from the preceding population.
    assert all(
        (summary["particles"][0] == candidate).all(dim=1).any()
        for candidate in summary["particles"][1]
    )
    assert torch.count_nonzero(summary["xs"][1]) == 0
