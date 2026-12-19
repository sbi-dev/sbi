# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from abc import ABC, abstractmethod
from typing import Callable, Type

import torch
from torch import Tensor

PREDICTORS = {}


def get_predictor(
    name: str,
    vector_field_potential: 'VectorFieldBasedPotential',  # noqa: F821 # type: ignore
    **kwargs,
) -> "Predictor":
    """Helper function to get predictor by name.

    Args:
        name: Name of the predictor.
        vector_field_potential: Vector field potential to initialize the predictor.
    """
    return PREDICTORS[name](vector_field_potential, **kwargs)


def register_predictor(name: str) -> Callable:
    """Register a predictor.

    Args:
        name (str): Name of the predictor.

    Returns:
        Callable: Decorator for registering the predictor.
    """

    def decorator(predictor: Type[Predictor]) -> Callable:
        assert issubclass(predictor, Predictor), (
            "Predictor must be a subclass of Predictor."
        )
        PREDICTORS[name] = predictor
        return predictor

    return decorator


class Predictor(ABC):
    """Predictor base class.

    See child classes for more detail.
    """

    def __init__(
        self,
        potential_fn: 'VectorFieldBasedPotential',  # noqa: F821 # type: ignore
    ):
        """Initialize predictor.

        Args:
            potential_fn: potential with gradient from which to sample.
        """
        self.potential_fn = potential_fn
        self.device = potential_fn.device

        # Extract relevant functions from the score function
        self.drift = self.potential_fn.vector_field_estimator.drift_fn
        self.diffusion = self.potential_fn.vector_field_estimator.diffusion_fn

    def __call__(self, theta: Tensor, t1: Tensor, t0: Tensor) -> Tensor:
        """Run prediction.

        Args:
            theta: Parameters.
            t1: The current time of the samples.
            t0: The smaller time to move the samples to.
        """
        return self.predict(theta, t1, t0)

    @abstractmethod
    def predict(self, theta: Tensor, t1: Tensor, t0: Tensor) -> Tensor:
        """Run prediction.

        Args:
            theta: Parameters.
            t1: The current time of the samples.
            t0: The smaller time to move the samples to.
        """
        pass


@register_predictor("euler_maruyama")
class EulerMaruyama(Predictor):
    def __init__(
        self,
        potential_fn: 'VectorFieldBasedPotential ',  # noqa: F821 # type: ignore
        eta: float = 1.0,
    ):
        """Simple Euler-Maruyama discretization of the associated family of reverse
        SDEs.

        Args:
            potential_fn: Score-based potential to predict.
            eta: Mediates how much noise is added during sampling i.e.
                for values approaching 0 this becomes the deterministic probability
                flow ODE. For large values it becomes a more stochastic reverse SDE.
                Defaults to 1.0.
        """
        super().__init__(potential_fn)
        assert eta > 0, "eta must be positive."
        self.eta = eta

    def predict(self, theta: Tensor, t1: Tensor, t0: Tensor):
        dt = t1 - t0
        dt_sqrt = torch.sqrt(dt)
        f = self.drift(theta, t1).to(dt.device)
        g = self.diffusion(theta, t1).to(dt.device)
        score = self.potential_fn.gradient(theta, t1).to(dt.device)
        f_backward = f - (1 + self.eta**2) / 2 * g**2 * score
        g_backward = self.eta * g
        return theta - f_backward * dt + g_backward * torch.randn_like(theta) * dt_sqrt


@register_predictor("heun")
class Heun(Predictor):
    def __init__(
        self,
        potential_fn: 'VectorFieldBasedPotential ',  # noqa: F821 # type: ignore
    ):
        """Heun's method, a second-order Runge-Kutta integrator for the
        probability flow ODE (the deterministic sampler of EDM [1]). It solves the
        same ODE as `sample_with="ode"`, but on the fixed time grid of `steps` or
        `ts`.

        Each step evaluates the network twice, so a grid of `steps` points costs
        `2 * (steps - 1)` evaluations. At equal evaluations, it is less accurate
        than first-order Euler on the same ODE (`euler_maruyama` with a small
        `eta`) at low budgets and more accurate from about 50 to 100 evaluations
        on, depending on the SDE. With NPSE on two moons, about 100 evaluations
        came close to the `sample_with="ode"` solution at less than half its cost.

        [1] Karras et al., Elucidating the Design Space of Diffusion-Based
        Generative Models, NeurIPS 2022.

        Args:
            potential_fn: Score-based potential to predict.
        """
        super().__init__(potential_fn)

    def _probability_flow_drift(
        self, theta: Tensor, t: Tensor, device: torch.device
    ) -> Tensor:
        """Drift of the probability flow ODE, i.e. the Euler-Maruyama drift at
        eta = 0."""
        f = self.drift(theta, t).to(device)
        g = self.diffusion(theta, t).to(device)
        score = self.potential_fn.gradient(theta, t).to(device)
        return f - 0.5 * g**2 * score

    def predict(self, theta: Tensor, t1: Tensor, t0: Tensor) -> Tensor:
        """Take one Heun step from ``t1`` to ``t0``.

        Args:
            theta: The samples, of shape ``(batch, *input_shape)``.
            t1: The current time. A scalar or one time per sample.
            t0: The smaller time to move the samples to. A scalar or one time per
                sample.

        Returns:
            The samples at ``t0``.
        """
        dt = self._match_batch_shape(t1 - t0, theta)
        k1 = self._probability_flow_drift(theta, t1, theta.device)
        theta_predicted = theta - k1 * dt

        # The VP and sub-VP scores diverge at t=0, so keep the Euler step, which
        # evaluates only at t1, for the samples that are at t0 == 0.
        at_zero = self._match_batch_shape(torch.as_tensor(t0) == 0, theta)
        if bool(at_zero.all()):
            return theta_predicted

        k2 = self._probability_flow_drift(theta_predicted, t0, theta.device)
        average_drift = 0.5 * (k1 + k2)
        if bool(at_zero.any()):
            average_drift = torch.where(at_zero, k1, average_drift)
        return theta - average_drift * dt

    @staticmethod
    def _match_batch_shape(values: Tensor, theta: Tensor) -> Tensor:
        """Reshape per-sample values to ``(batch, 1, ..., 1)`` for ``theta``.

        A scalar value, or one value per sample, is left as is for a scalar.
        """
        if values.ndim > 0 and values.numel() == theta.shape[0]:
            return values.reshape(theta.shape[0], *([1] * (theta.ndim - 1)))
        return values
