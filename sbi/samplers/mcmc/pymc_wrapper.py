# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from typing import Any, Callable, Dict, Optional

import numpy as np
import pymc
import pytensor.tensor as pt
import torch

from sbi.utils.torchutils import tensor2numpy
from sbi.utils.typechecks import validate_target_accept

# PyMC's `HamiltonianMC` defaults to `target_accept=0.65`, which mixes poorly on
# peaked posteriors and biases the samples (see sbi #1908). NUTS is unaffected and
# keeps PyMC's own default.
_DEFAULT_HMC_TARGET_ACCEPT = 0.9


class PyMCPotential(pt.Op):  # type: ignore
    """PyTensor Op wrapping a callable potential function"""

    itypes = [pt.dvector]  # expects a vector of parameter values when called
    otypes = [
        pt.dscalar,
        pt.dvector,
    ]  # outputs a single scalar value (the potential) and gradients for every input
    default_output = 0  # return only potential by default

    def __init__(
        self,
        potential_fn: Callable,
        device: str,
        track_gradients: bool = True,
    ):
        """PyTensor Op wrapping a callable potential function for use
        with PyMC samplers.

        Args:
            potential_fn: Potential function that returns a potential given parameters
            device: The device to which to move the parameters before evaluation.
            track_gradients: Whether to track gradients from potential function
        """
        self.potential_fn = potential_fn
        self.device = device
        self.track_gradients = track_gradients

    def perform(self, node: Any, inputs: Any, outputs: Any) -> None:
        """Compute potential and possibly gradients from input parameters

        Args:
            node: A "node" that represents the computation, handled internally
                by PyTensor.
            inputs: A sequence of inputs to the operation of type `itypes`. In this
                case, the sequence will contain one array containing the
                simulator parameters.
            outputs: A sequence allocated for storing operation outputs. In this
                case, the sequence will contain one scalar for the computed potential
                and an array containing the gradient of the potential with respect
                to the simulator parameters.
        """
        # unpack and handle inputs
        params = inputs[0]
        params = (
            torch.tensor(params)
            .to(device=self.device, dtype=torch.float32)
            .requires_grad_(self.track_gradients)
        )

        # call the potential function
        energy = self.potential_fn(params, track_gradients=self.track_gradients)

        # output the log-likelihood, PyMC requires a scalar for the energy
        outputs[0][0] = tensor2numpy(energy.squeeze()).astype(np.float64)

        # compute and record gradients if desired
        if self.track_gradients:
            energy.backward()
            grads = params.grad
            outputs[1][0] = tensor2numpy(grads).astype(np.float64)
        else:
            outputs[1][0] = np.zeros(params.shape, dtype=np.float64)

    def grad(self, inputs: Any, output_grads: Any) -> list:
        """Get gradients computed from `perform` and return Jacobian-Vector product

        Args:
            inputs: A sequence of inputs to the operation of type `itypes`. In this
                case, the sequence will contain one array containing the
                simulator parameters.
            output_grads: A sequence of the gradients of the output variables. The first
                element will be the gradient of the output of the whole computational
                graph with respect to the output of this specific operation, i.e.,
                the potential.

        Returns:
            A list containing the gradient of the output of the whole computational
            graph with respect to the input of this operation, i.e.,
            the simulator parameters.
        """
        # get outputs from forward pass (but doesn't re-compute it, I think...)
        value = self(*inputs)
        gradients = value.owner.outputs[1:]  # type: ignore
        # compute and return JVP
        return [(output_grads[0] * grad) for grad in gradients]


class PyMCSampler:
    """Interface for PyMC samplers"""

    def __init__(
        self,
        potential_fn: Callable,
        initvals: np.ndarray,
        step: str = "nuts",
        draws: int = 1000,
        tune: int = 1000,
        chains: Optional[int] = None,
        mp_ctx: str = "spawn",
        progressbar: bool = True,
        param_name: str = "theta",
        device: str = "cpu",
        seed: Optional[int] = None,
        target_accept: Optional[float] = None,
        step_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """Interface for PyMC samplers

        Args:
            potential_fn: Potential function from density estimator.
            initvals: Initial parameters.
            step: One of `"slice"`, `"hmc"`, or `"nuts"`.
            draws: Number of total samples to draw.
            tune: Number of tuning steps to take.
            chains: Number of MCMC chains to run in parallel.
            mp_ctx: Multiprocessing context for parallel sampling.
            progressbar: Whether to show/hide progress bars.
            param_name: Name for parameter variable, for PyMC and ArviZ structures
            device: The device to which to move the parameters for potential_fn.
            seed: Random seed passed to `pymc.sample` for reproducible sampling.
                If None (default), PyMC seeds from system entropy.
            target_accept: Target acceptance probability for the `"hmc"` and
                `"nuts"` step methods. If `None`, HMC uses sbi's default of `0.9`
                (`_DEFAULT_HMC_TARGET_ACCEPT`), while NUTS keeps PyMC's backend
                default. The HMC default avoids poor finite-chain mixing observed
                with PyMC's `0.65` default in sbi's Gaussian regression test.
                Ignored for the `"slice"` step.
            step_kwargs: Further keyword arguments of the PyMC step method
                (`pymc.Slice`, `pymc.HamiltonianMC` or `pymc.NUTS`), except
                `target_accept`, which has its own argument above.
        """
        self.param_name = param_name
        self._step = step
        self._draws = draws
        self._tune = tune
        self._initvals = [{self.param_name: iv} for iv in initvals]
        self._chains = chains
        self._mp_ctx = mp_ctx
        self._progressbar = progressbar
        self._device = device
        self._seed = seed
        self._step_kwargs = dict(step_kwargs or {})
        if "target_accept" in self._step_kwargs:
            raise ValueError(
                "target_accept cannot be set in step_kwargs; pass it as the "
                "`target_accept` argument instead."
            )
        validate_target_accept(target_accept)
        self._target_accept = (
            _DEFAULT_HMC_TARGET_ACCEPT
            if target_accept is None and step == "hmc"
            else target_accept
        )

        # create PyMC model object
        track_gradients = step in ("nuts", "hmc")
        self._model = pymc.Model()
        potential = PyMCPotential(
            potential_fn, track_gradients=track_gradients, device=device
        )
        with self._model:
            pymc.DensityDist(
                self.param_name, logp=potential, size=(initvals.shape[-1],)
            )

    def run(self) -> np.ndarray:
        """Run MCMC with PyMC

        Returns:
            MCMC samples
        """
        step_class = dict(slice=pymc.Slice, hmc=pymc.HamiltonianMC, nuts=pymc.NUTS)
        # target_accept only applies to the gradient-based samplers; Slice
        # does not take it.
        step_kwargs = dict(self._step_kwargs)
        if "w" in step_kwargs:
            # PyMC's Slice keeps the dtype of `w` and writes its tuned widths into
            # it, so integer widths would truncate, possibly to zero.
            step_kwargs["w"] = np.asarray(step_kwargs["w"], dtype=float)
            # Nor does it check `w`: a zero width freezes the chain silently.
            if not np.all((step_kwargs["w"] > 0) & np.isfinite(step_kwargs["w"])):
                raise ValueError(
                    f"PyMC slice width w must be positive and finite, got "
                    f"{self._step_kwargs['w']!r}."
                )
        if self._target_accept is not None and self._step in ("hmc", "nuts"):
            step_kwargs["target_accept"] = self._target_accept
        with self._model:
            try:
                step = step_class[self._step](**step_kwargs)
            except TypeError as e:
                raise ValueError(
                    f"Could not build the PyMC '{self._step}' step method with "
                    f"step_kwargs={self._step_kwargs}: {e}"
                ) from e
            inference_data = pymc.sample(
                step=step,
                tune=self._tune,
                draws=self._draws,
                initvals=self._initvals,  # type: ignore
                chains=self._chains,
                progressbar=self._progressbar,
                mp_ctx=self._mp_ctx,
                random_seed=self._seed,
            )
        self._inference_data = inference_data
        traces = inference_data.posterior  # type: ignore
        samples = getattr(traces, self.param_name).data
        return samples

    def get_samples(
        self, num_samples: Optional[int] = None, group_by_chain: bool = True
    ) -> np.ndarray:
        """Returns samples from last call to self.run.

        Raises ValueError if no samples have been generated yet.

        Args:
            num_samples: Number of samples to return (for each chain if grouped by
                chain), if too large, all samples are returned (no error).
            group_by_chain: Whether to return samples grouped by chain (chain x samples
                x dim_params) or flattened (all_samples, dim_params).

        Returns:
            samples
        """
        if self._inference_data is None:
            raise ValueError("No samples found from MCMC run.")
        # if not grouped by chain, flatten samples into (all_samples, dim_params)
        traces = self._inference_data.posterior  # type: ignore
        samples = getattr(traces, self.param_name).data
        if not group_by_chain:
            samples = samples.reshape(-1, samples.shape[-1])

        # if not specified return all samples
        if num_samples is None:
            return samples
        # otherwise return last num_samples (for each chain when grouped).
        elif group_by_chain:
            return samples[:, -num_samples:, :]
        else:
            return samples[-num_samples:, :]

    def get_inference_data(self) -> Any:
        """Returns InferenceData from last call to self.run,
        which contains diagnostic information in addition to samples

        Raises ValueError if no samples have been generated yet.

        Returns:
            InferenceData containing samples and sampling run information
        """
        if self._inference_data is None:
            raise ValueError("No samples found from MCMC run.")
        return self._inference_data
