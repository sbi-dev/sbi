# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

"""
Zuko ODE solver.
"""

import functools

import torch.nn as nn
from torch import Size, Tensor
from torch.distributions import Distribution
from zuko.distributions import DiagNormal, NormalizingFlow
from zuko.transforms import FreeFormJacobianTransform

from sbi.samplers.ode_solvers.base import NeuralODE, NeuralODEFunc


class _ODEFlow(NormalizingFlow):
    """Normalizing flow of an ODE whose density is NaN at non-finite inputs."""

    def log_prob(self, x: Tensor) -> Tensor:
        # The step size control of the solver never accepts a step with a NaN error,
        # and one non-finite row makes the error of the whole batch NaN.
        is_finite = x.isfinite().all(dim=-1)
        log_probs = super().log_prob(x.masked_fill(~is_finite.unsqueeze(-1), 0.0))
        return log_probs.masked_fill(~is_finite, float("nan"))


class ZukoNeuralODE(NeuralODE):
    def __init__(
        self,
        f: NeuralODEFunc,
        net: nn.Module,
        mean_base: Tensor,
        std_base: Tensor,
        condition_shape: Size,
        t_min: float = 0.0,
        t_max: float = 1.0,
        atol: float = 1e-6,
        rtol: float = 1e-5,
        exact: bool = True,
    ) -> None:
        r"""
        Initialize the ZukoNeuralODE class.

        References:
        ----------
        .. [1] FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative
           Models (Grathwohl et al., 2018)
           https://arxiv.org/abs/1810.01367

        Args:
            f: The function to be integrated that implements the `NeuralODEFunc`
                protocol. Must accept three arguments in the order:
                - input (Tensor): The input state tensor :math:`\theta_t`
                - condition (Tensor): The conditioning tensor :math:`x_o`
                - times (Tensor): The time parameter tensor :math:`t`
            net: The neural network that is used by the function :math:`f`.
                This is never called explicitly by the NeuralODE class,
                but is used to track the parameters of the neural network.
            mean_base: The mean of the base distribution.
                Expected shape: (1, theta_dim).
            std_base: The std of the base distribution.
                Expected shape: (1, theta_dim).
            condition_shape: The event shape of the condition tensor (excluding batch
                dimensions). For example, for 2D image conditions with shape
                (batch, H, W), use Size([H, W]). For 1D vector conditions with
                shape (batch, dim), use Size([dim]).
            t_min: The minimum time value for the ODE solver.
            t_max: The maximum time value for the ODE solver.
            atol: The absolute tolerance for the ODE solver.
            rtol: The relative tolerance for the ODE solver.
            exact: Whether the exact log-determinant of the Jacobian or an unbiased
                stochastic estimate thereof is calculated.
        """

        super().__init__(
            f,
            net,
            mean_base,
            std_base,
            condition_shape,
            t_min,
            t_max,
            atol=atol,
            rtol=rtol,
            exact=exact,
        )

    def get_distribution(self, condition: Tensor, **kwargs) -> Distribution:
        """
        Get the distribution that wraps the ODE solver.

        Args:
            condition: The condition tensor.
            **kwargs: Additional arguments for the ODE solver.

        Returns:
            The distribution object with `log_prob` and
            `sample` methods that wraps the ODE solver.

        Raises:
            ValueError: If the condition tensor shape does not match condition_shape.
        """
        # Validate condition shape
        cond_event_dims = len(self.condition_shape)
        if condition.ndim < cond_event_dims:
            raise ValueError(
                f"Condition tensor has {condition.ndim} dimensions, but "
                f"condition_shape {tuple(self.condition_shape)} requires at least "
                f"{cond_event_dims} dimensions."
            )
        actual_event_shape = condition.shape[-cond_event_dims:]
        if actual_event_shape != self.condition_shape:
            raise ValueError(
                f"Condition tensor event shape {tuple(actual_event_shape)} does not "
                f"match expected condition_shape {tuple(self.condition_shape)}."
            )

        partial_f = functools.partial(self._f_condition_last, condition=condition)
        transform = FreeFormJacobianTransform(
            f=partial_f,
            t0=condition.new_tensor(self.t_min),
            t1=condition.new_tensor(self.t_max),
            phi=(condition, *self.net.parameters()),
            **kwargs,
        )

        return _ODEFlow(
            transform=transform,
            base=DiagNormal(self.mean_base, self.std_base).expand(
                condition.shape[: -len(self.condition_shape)]
            ),
        )

    def _f_condition_last(self, t, input, condition):
        """Return the ODE function with argument-order changed: condition is last.

        This is a helper to build a partial function in `get_distribution`, which
        requires that `condition` is passed as last element."""
        return self.f(input, condition, t)
