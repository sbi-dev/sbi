# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from typing import Optional, Union

import torch
from torch import Tensor

from sbi.samplers.score.correctors import Corrector, get_corrector
from sbi.samplers.score.predictors import Predictor, get_predictor
from sbi.utils.pbar import is_nested, sampling_desc, tqdm


class Diffuser:
    """Diffusion-based sampler for vector field-based sampling.

    Requires the gradient of a family of distributions (for different times)
    characterized by the gradient of a potential function (i.e. the score function). The
    sampler uses a predictor to propagate samples forward in time. Optionally, a
    corrector can be used to refine the samples at the current time.
    """

    predictor: Predictor
    corrector: Optional[Corrector]

    def __init__(
        self,
        vector_field_potential: 'VectorFieldBasedPotential',  # noqa: F821 # type: ignore
        predictor: Union[str, Predictor],
        corrector: Optional[Union[str, Corrector]] = None,
        predictor_params: Optional[dict] = None,
        corrector_params: Optional[dict] = None,
    ):
        """Init method for the Diffuser class.

        Args:
            vector_field_potential: A time-dependent score-based potential.
            predictor: A predictor to propagate samples forward in time.
            corrector (Ooptional): A corrector to refine the samples. Defaults to None.
            predictor_params (optional): Parameters passed to the predictor, if given as
                string. Defaults to None.
            corrector_params (optional): Parameters passed to the corrector, if given as
                string. Defaults to None.
        """
        # Set predictor and corrector
        self.set_predictor(
            predictor, vector_field_potential, **(predictor_params or {})
        )
        self.set_corrector(corrector, **(corrector_params or {}))
        self.device = self.predictor.device

        # Extract time limits from the score function
        self.t_min = vector_field_potential.vector_field_estimator.t_min
        self.t_max = vector_field_potential.vector_field_estimator.t_max

        # Extract initial moments
        self.init_mean = vector_field_potential.vector_field_estimator.mean_base
        self.init_std = vector_field_potential.vector_field_estimator.std_base

        # Extract relevant shapes from the score function
        self.input_shape = vector_field_potential.vector_field_estimator.input_shape
        self.condition_shape = (
            vector_field_potential.vector_field_estimator.condition_shape
        )
        condition_dim = len(self.condition_shape)
        # TODO: this is the iid setting and we don't want to generate num_obs samples,
        # but only one sample given the condition.
        self.batch_shape = vector_field_potential.x_o.shape[:-condition_dim]

    def set_predictor(
        self,
        predictor: Union[str, Predictor],
        vector_field_potential: 'VectorFieldBasedPotential',  # noqa: F821 # type: ignore
        **kwargs,
    ):
        """Set the predictor for the diffusion-based sampler."""
        if isinstance(predictor, str):
            self.predictor = get_predictor(predictor, vector_field_potential, **kwargs)
        else:
            self.predictor = predictor

    def set_corrector(self, corrector: Optional[Union[str, Corrector]], **kwargs):
        """Set the corrector for the diffusion-based sampler."""
        if corrector is None:
            self.corrector = None
        elif isinstance(corrector, Corrector):
            self.corrector = corrector
        else:
            self.corrector = get_corrector(corrector, self.predictor, **kwargs)

    @property
    def num_xos(self) -> int:
        """Number of observations to draw samples for; one if they are iid."""
        if self.predictor.potential_fn.x_is_iid:
            return 1
        return self.batch_shape.numel()

    def initialize(self, num_samples: int, t0: Optional[Tensor] = None) -> Tensor:
        """Initialize the sampler by drawing samples at time ``t0``.

        If we have to sample from a batch of distributions, we draw samples from each
        distribution in the batch i.e. of shape (num_batch, num_samples, input_shape).

        Args:
            num_samples (int): Number of samples to draw.
            t0 (optional): Time at which to draw the samples. Defaults to ``t_max``,
                the start of the default time grid. A custom grid that starts below
                ``t_max`` must start from the marginal at its own first time point,
                otherwise the first predictor step integrates a distribution that
                does not match the score.

        Returns:
            Tensor: Initial samples.
        """
        init_shape = (num_samples, self.num_xos) + self.input_shape
        init_std = self.predictor.potential_fn.init_std_scale * self.init_std
        mean = self.init_mean

        estimator = self.predictor.potential_fn.vector_field_estimator
        if t0 is not None and hasattr(estimator, "approx_marginal_mean"):
            mean = estimator.approx_marginal_mean(t0).to(self.device)
            init_std = self.predictor.potential_fn.init_std_scale * (
                estimator.approx_marginal_std(t0).to(self.device)
            )

        eps = torch.randn(init_shape, device=self.device)
        mean, std, eps = torch.broadcast_tensors(mean, init_std, eps)
        return mean + std * eps

    @torch.no_grad()
    def run(
        self,
        num_samples: int,
        ts: Tensor,
        show_progress_bars: bool = True,
        save_intermediate: bool = False,
    ) -> Tensor:
        """Samples from the distribution at the final time point.

        Propagates samples forward in time using the predictor and optionally refines
        them using the a corrector.

        Args:
            num_samples: Number of samples to draw.
            ts: Time grid to propagate samples forward, or "solve" the SDE. Must be
                strictly decreasing and hold at least two points. The sampler starts
                from the marginal distribution at ``ts[0]``.
            show_progress_bars: Whether to show progressbar. Defaults to True.
            save_intermediate: Whether to return samples at all time point, instead of
                only returning samples at the end. Defaults to False.

        Returns:
            Tensor: Samples from the distribution(s).
        """
        if ts.numel() < 2:
            raise ValueError(
                "The time grid `ts` must hold at least two points, so that the "
                f"sampler takes at least one step. Got {ts.numel()} point(s)."
            )
        if not bool(torch.all(ts[1:] < ts[:-1])):
            raise ValueError(
                "The time grid `ts` must be strictly decreasing, from `t_max` down "
                f"to `t_min`. Got ts[0]={float(ts[0])} and ts[-1]={float(ts[-1])}."
            )

        # Initialize samples from the marginal at the start of the grid
        samples = self.initialize(num_samples, ts[0]).to(ts.device)

        # Set up progress bar for time-stepping through the diffusion process
        total_time_steps = ts.numel() - 1  # We skip the first time point
        pbar = tqdm(
            range(1, ts.numel()),
            disable=not show_progress_bars or is_nested(),
            desc=sampling_desc(
                num_samples, "sde", num_xos=self.num_xos, num_steps=total_time_steps
            ),
        )

        if save_intermediate:
            intermediate_samples = [samples]

        # Step through the diffusion process from t_max to t_min
        for time_step_idx in pbar:
            # Step from t_current to the smaller t_next (going backwards in time)
            t_current = ts[time_step_idx - 1]
            t_next = ts[time_step_idx]

            # Apply predictor step
            samples = self.predictor(samples, t_current, t_next)

            # Apply corrector step if available
            if self.corrector is not None:
                samples = self.corrector(samples, t_next, t_current)

            if save_intermediate:
                intermediate_samples.append(samples)

        if save_intermediate:
            return torch.cat(intermediate_samples, dim=1)
        else:
            return samples
