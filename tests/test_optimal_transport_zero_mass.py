"""Regression tests for zero-mass bins in entropic optimal transport."""

import pytest
import torch

from sbi.utils.metrics import regularized_ot_dual


@pytest.mark.parametrize(
    "zero_rows,zero_cols", [(True, False), (False, True), (True, True)]
)
def test_regularized_ot_dual_zero_mass(zero_rows, zero_cols):
    a = torch.tensor(
        [0.0, 0.5, 0.5] if zero_rows else [0.2, 0.4, 0.4], dtype=torch.float64
    )
    b = a.new_tensor([0.0, 0.5, 0.5] if zero_cols else [0.2, 0.4, 0.4])
    cost = a.new_tensor([[1, 1, 1], [1, 0, 0], [3, 2, 0]], requires_grad=True)
    coupling = regularized_ot_dual(a, b, cost, relative_epsilon=1, tol=1e-10)
    torch.testing.assert_close(coupling.sum(dim=1), a, rtol=1e-8, atol=0)
    torch.testing.assert_close(coupling.sum(dim=0), b, rtol=1e-8, atol=0)
    (coupling * cost).sum().backward()
    assert torch.isfinite(cost.grad).all()
