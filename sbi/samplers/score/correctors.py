# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

# pyright: reportIncompatibleMethodOverride=true

from abc import ABC, abstractmethod
from copy import copy
from typing import Callable, Optional, Self, Type

import torch
from torch import Tensor

from sbi.samplers.score.predictors import Predictor

CORRECTORS = {}


def get_corrector(name: str, predictor: Predictor, **kwargs) -> "Corrector":
    """Helper function to get corrector by name.

    Args:
        name: Name of the corrector.
        predictor: Predictor to initialize the corrector.

    Returns:
        Corrector: The corrector.
    """
    return CORRECTORS[name](predictor, **kwargs)


def register_corrector(name: str) -> Callable:
    """Register a corrector.

    Args:
        name (str): Name of the corrector.

    Returns:
        Callable: Decorator for registering the corrector.
    """

    def decorator(corrector: Type[Corrector]) -> Callable:
        assert issubclass(corrector, Corrector), (
            "Corrector must be a subclass of Corrector."
        )
        CORRECTORS[name] = corrector
        return corrector

    return decorator


class Corrector(ABC):
    def __init__(
        self,
        predictor: Predictor,
    ):
        """Base class for correctors.

        Predictor-corrector diffusion-based samplers for score-based sampling where
        originally introduced in [1]. The corrector is used to refine the samples at the
        current time, to match the target marginal distribution.

        Literature:
        - [1] Score-Based Generative Modeling through Stochastic Differential Equations
            (https://arxiv.org/abs/2011.13456)

        Args:
            predictor: The associated predictor.
        """
        self.predictor = predictor
        self.potential_fn = predictor.potential_fn
        self.device = predictor.device

    def bind(self, predictor: Predictor) -> Self:
        """Return a copy with the same settings that uses `predictor`.

        Override it if `__init__` derives further attributes from the predictor.
        """
        bound = copy(self)
        Corrector.__init__(bound, predictor)
        return bound

    def __call__(self, theta: Tensor, t0: Tensor, t1: Tensor) -> Tensor:
        """Correct the samples.

        Args:
            theta: The samples to correct.
            t0: The current time of the samples.
            t1: The previous, larger time, from which the predictor moved the
                samples to ``t0``.

        Returns:
            Tensor: The corrected samples.
        """
        return self.correct(theta, t0, t1)

    @abstractmethod
    def correct(self, theta: Tensor, t0: Tensor, t1: Tensor) -> Tensor:
        """Correct the samples."""
        pass


@register_corrector("langevin")
class LangevinCorrector(Corrector):
    def __init__(
        self,
        predictor: Predictor,
        step_size: Optional[float] = None,
        num_steps: int = 5,
        step_scale: float = 0.15,
    ):
        """Unadjusted Langevin corrector.

        Runs `num_steps` steps of unadjusted Langevin dynamics [1],
        `theta + eps * score + sqrt(2 * eps) * z`, on the marginal at the samples'
        current time `t0`, as in the predictor-corrector samplers of [2].

        By default, the step follows the diffusion time:
        `eps = step_scale * g(t0)**2 * (t1 - t0)`, proportional to the noise variance
        that the SDE adds over the time step, similar to the annealed Langevin
        sampler of [3]. The score's scale changes by orders of magnitude over the
        diffusion (for the VE SDE, the noise std grows from 1e-4 to 10), so one fixed
        step is too large at low noise, where it moves the samples along the
        estimator's error, and negligible at high noise. As the step is proportional
        to `t1 - t0`, sampling with more time steps hardly strengthens the corrector.

        With trained estimators, the corrector can still give worse samples than no
        corrector, mainly for FMPE.

        Literature:
        - [1] https://en.wikipedia.org/wiki/Langevin_dynamics
        - [2] Score-Based Generative Modeling through Stochastic Differential Equations
            (https://arxiv.org/abs/2011.13456)
        - [3] Compositional Score Modeling for Simulation-Based Inference
            (https://arxiv.org/abs/2209.14249)

        Args:
            predictor: Associated predictor.
            step_size: Fixed step at every diffusion time. If None, the step follows
                the diffusion time as described above. Defaults to None.
            num_steps: Number of Langevin steps per time step. Defaults to 5.
            step_scale: Langevin step relative to the SDE's noise variance over the
                time step, used when `step_size` is None. Defaults to 0.15.
        """
        super().__init__(predictor)
        self.step_size = step_size
        self.step_scale = step_scale
        self.num_steps = num_steps

    def correct(self, theta: Tensor, t0: Tensor, t1: Tensor) -> Tensor:
        """Correct the samples using unadjusted Langevin dynamics.

        Evaluates the score at the samples' current time `t0`, which all samples
        share. Skips the correction at `t0 == 0`, where the VP and sub-VP scores
        diverge.
        """
        if torch.all(t0 == 0):
            return theta
        if t0.numel() != 1 or t1.numel() != 1:
            raise ValueError("The Langevin corrector needs one time for all samples.")
        if self.step_size is None:
            g = self.predictor.diffusion(theta, t0)
            step = self.step_scale * g**2 * (t1 - t0)
        else:
            step = torch.as_tensor(self.step_size, device=theta.device)
        if torch.any(step < 0):
            raise ValueError(
                "The Langevin step is negative: check the times and step settings."
            )
        noise_std = torch.sqrt(2 * step)
        for _ in range(self.num_steps):
            score = self.predictor.potential_fn.gradient(theta, t0)
            noise = torch.randn_like(theta, device=self.device)
            theta = theta + step * score + noise_std * noise

        return theta


@register_corrector("gibbs")
class GibbsCorrector(Corrector):
    def __init__(self, predictor: Predictor, num_steps: int = 5):
        """(Pseudo) Gibbs sampling corrector.

        Iteratively adds back noise according to the correct forward SDE, then removes
        noise using the predictor. Hence, approximately sampling from the joint
        distribution using Gibbs sampling (if the two conditional distributions are
        compatible).

        Args:
            predictor: Associated predictor.
            num_steps: Number of steps. Defaults to 5.
        """
        super().__init__(predictor)
        self.num_steps = num_steps

    def noise(self, theta: Tensor, t0: Tensor, t1: Tensor) -> Tensor:
        """Add noise according to the correct forward SDE"""
        # Forward sde
        f = self.predictor.drift(theta, t0)
        g = self.predictor.diffusion(theta, t0)
        eps = torch.randn_like(theta, device=self.device)
        dt = t1 - t0
        dt_sqrt = torch.sqrt(dt)
        return theta + f * dt + g * eps * dt_sqrt

    def correct(self, theta: Tensor, t0: Tensor, t1: Tensor) -> Tensor:
        """Correct the samples using Gibbs sampling."""
        for _ in range(self.num_steps):
            theta = self.noise(theta, t0, t1)
            theta = self.predictor(theta, t1, t0)
        return theta
