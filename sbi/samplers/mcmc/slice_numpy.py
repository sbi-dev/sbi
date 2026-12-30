# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import numbers
import os
import sys
from typing import Any, Callable, Optional, Sequence, Union
from warnings import warn

import numpy as np
import torch
from joblib import Parallel, delayed
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import FigureBase

from sbi.simulators.simutils import tqdm_joblib
from sbi.utils.pbar import tqdm, trange
from sbi.utils.typechecks import validate_max_width


def _bracket_step_out_budget(width: float, max_width: float, rng):
    """Return the bracket width and how many steps each bracket end may step out.

    For a finite `max_width`, this is the bounded stepping-out of Neal (2003),
    "Slice sampling", Fig. 3: the bracket width is clipped to `max_width`, and a
    budget of `m = floor(max_width / width)` brackets is split at random between the
    two ends. The bracket then never exceeds `max_width`, and the update still leaves
    the target invariant, which capping each end by its distance from the current
    value would not. For `max_width=inf`, both ends step out without limit and no
    random number is drawn, so the uncapped sampler is unchanged.

    Args:
        width: Bracket width of the current dimension.
        max_width: Maximum total width of the bracket.
        rng: Random number generator to use.

    Returns:
        Bracket width, number of lower steps, number of upper steps.
    """
    # A finite `max_width` so large that the budget overflows does not bind either.
    if np.isinf(max_width) or np.isinf(max_width // width):
        return width, np.inf, np.inf
    width = min(width, max_width)
    num_steps = int(max_width // width)
    num_lower_steps = int(num_steps * rng.rand())
    return width, num_lower_steps, num_steps - 1 - num_lower_steps


def validate_bracket_arguments(
    init_width: Union[float, np.ndarray] = 0.01,
    max_width: float = float("inf"),
    tuning: int = 50,
) -> None:
    """Raise a `ValueError` if the slice samplers' bracket arguments are invalid.

    Args:
        init_width: Initial width of brackets, must be positive and finite (per
            dimension).
        max_width: Maximum total width of a bracket, must be positive or `inf`.
        tuning: Number of tuning steps for brackets, must be a non-negative int.
    """
    try:
        init_width_array = np.asarray(init_width, dtype=float)
    except (TypeError, ValueError):
        init_width_array = np.array(np.nan)  # Not numeric, so rejected below.
    if isinstance(init_width, bool) or not np.all(
        (init_width_array > 0) & np.isfinite(init_width_array)
    ):
        raise ValueError(f"init_width must be positive and finite, got {init_width!r}.")
    validate_max_width(_python_scalar(max_width))
    # A negative `tuning` would leave entries of the sample buffer uninitialized.
    tuning_value = _python_scalar(tuning)
    if (
        isinstance(tuning_value, (bool, np.bool_))
        or not isinstance(tuning_value, numbers.Integral)
        or tuning_value < 0
    ):
        raise ValueError(f"tuning must be a non-negative int, got {tuning!r}.")


def _python_scalar(value: Any) -> Any:
    """`value.item()` for a 0-d numpy array or tensor (e.g. from a config sweep)."""
    if isinstance(value, (np.ndarray, torch.Tensor)) and value.ndim == 0:
        return value.item()
    return value


class MCMCSampler:
    """
    Superclass for MCMC samplers.
    """

    def __init__(self, x, lp_f: Callable, thin: int, verbose: bool = False):
        """

        Args:
            x: initial state
            lp_f: Function that returns the log prob.
            thin: Thinning (subsampling) factor, default 1 (no thinning).
            verbose: Whether to show progress bars (False).
        """

        self.x = np.array(x, dtype=float)
        self.lp_f = lp_f
        self.L = lp_f(self.x)
        self.thin = thin
        self.n_dims = self.x.size if self.x.ndim == 1 else self.x.shape[1]
        self.verbose = verbose

    def set_state(self, x):
        """
        Sets the state of the chain to x.
        """

        self.x = np.array(x, dtype=float)
        self.L = self.lp_f(self.x)

    def gen(self, n_samples):
        """
        Generates MCMC samples. Should be implemented in a subclass.
        """
        raise NotImplementedError("Should be implemented as a subclass.")


class SliceSampler(MCMCSampler):
    def __init__(
        self,
        x,
        lp_f,
        max_width=float("inf"),
        init_width: Union[float, np.ndarray] = 0.01,
        thin=1,
        tuning: int = 50,
        verbose: bool = False,
    ):
        """Slice sampling for multivariate continuous probability distributions.

        It cycles sampling from each conditional using univariate slice sampling.

        Args:
            x: Initial state.
            lp_f: Function that returns the log prob.
            max_width: Maximum total width of a bracket, see
                `_bracket_step_out_budget`.
            init_width: Initial width of brackets.
            thin: Amount of thinning; if None, no thinning.
            tuning: Number of tuning steps for brackets.
            verbose: Whether to show progress bars (False).
        """

        MCMCSampler.__init__(self, x, lp_f, thin, verbose=verbose)
        self.max_width = max_width
        self.init_width = init_width
        self.width = None
        self.tuning = tuning

    def gen(
        self,
        n_samples: int,
        logger=sys.stdout,
        show_info: bool = False,
        rng=np.random,  # type: ignore
    ):
        """
        Return samples using slice sampling.

        Args:
            n_samples: number of samples
            logger: logger for logging messages. If None, no logging takes place
            show_info: whether to plot info at the end of sampling
            rng: random number generator to use
        Returns:
            samples: numpy array of samples
        """

        assert n_samples >= 0, "number of samples can't be negative"

        order = list(range(self.n_dims))
        L_trace = []
        samples = np.empty([int(n_samples), int(self.n_dims)])
        with open(os.devnull, "w") as devnull:
            logger = devnull if logger is None else logger

        if self.width is None:
            # logger.write('tuning bracket width...\n')
            self._tune_bracket_width(rng)

        tbar = trange(int(n_samples), miniters=10, disable=not self.verbose)
        tbar.set_description("Generating samples")
        for n in tbar:
            # for n in range(int(n_samples)):
            for _ in range(self.thin):
                rng.shuffle(order)

                for i in order:
                    self.x[i], _ = self._sample_from_conditional(i, self.x[i], rng)

            samples[n] = self.x.copy()

            self.L = self.lp_f(self.x)
            # logger.write('sample = {0}, log prob = {1:.2}\n'.format(n+1, self.L))

            if show_info:
                L_trace.append(self.L)

        # show trace plot
        if show_info:
            fig: FigureBase
            ax: Axes
            fig, ax = plt.subplots(1, 1)  # pyright: ignore[reportAssignmentType]
            ax.plot(L_trace)
            ax.set_ylabel("log probability")
            ax.set_xlabel("samples")
            plt.show(block=False)

        return samples

    def _tune_bracket_width(self, rng):
        """
        Initial test run for tuning bracket width.
        Note that this is not correct sampling; samples are thrown away.

        Args:
            rng: Random number generator to use.
        """

        order = list(range(self.n_dims))
        x = self.x.copy()
        self.width = np.full(self.n_dims, self.init_width, dtype=float)

        tbar = trange(self.tuning, miniters=10, disable=not self.verbose)
        tbar.set_description("Tuning bracket width...")
        for n in tbar:
            # for n in range(int(self.tuning)):
            rng.shuffle(order)

            for i in range(self.n_dims):
                x[i], wi = self._sample_from_conditional(i, x[i], rng)
                self.width[i] += (wi - self.width[i]) / (n + 1)

    def _sample_from_conditional(self, i: int, cxi, rng):
        """
        Samples uniformly from conditional by constructing a bracket.

        Args:
            i: conditional to sample from
            cxi: current state of variable to sample
            rng: random number generator to use

        Returns:
            new state, final bracket width
        """
        assert self.width is not None, "Chain not initialized."

        # conditional log prob
        Li = lambda t: self.lp_f(np.concatenate([self.x[:i], [t], self.x[i + 1 :]]))

        # sample a slice uniformly
        logu = Li(cxi) + np.log(1.0 - rng.rand())

        wi, lower_steps, upper_steps = _bracket_step_out_budget(
            self.width[i], self.max_width, rng
        )

        # position the bracket randomly around the current sample
        lx = cxi - wi * rng.rand()
        ux = lx + wi

        # find lower bracket end
        while lower_steps > 0 and Li(lx) >= logu:
            lx -= wi
            lower_steps -= 1

        # find upper bracket end
        while upper_steps > 0 and Li(ux) >= logu:
            ux += wi
            upper_steps -= 1

        # sample uniformly from bracket
        xi = (ux - lx) * rng.rand() + lx

        # if outside slice, reject sample and shrink bracket
        while Li(xi) < logu:
            if xi < cxi:
                lx = xi
            else:
                ux = xi
            xi = (ux - lx) * rng.rand() + lx

        return xi, ux - lx


class SliceSamplerSerial:
    def __init__(
        self,
        log_prob_fn: Callable,
        init_params: np.ndarray,
        num_chains: int = 1,
        thin: int = 1,
        tuning: int = 50,
        verbose: bool = True,
        init_width: Union[float, np.ndarray] = 0.01,
        max_width: float = float("inf"),
        num_workers: int = 1,
    ):
        """Slice sampler in pure Numpy, running for each chain in serial.

        Parallelization across CPUs is possible by setting num_workers > 1.

        Args:
            log_prob_fn: Log prob function.
            init_params: Initial parameters.
            num_chains: Number of MCMC chains to run in parallel
            thin: Thinning (subsampling) factor, default 1 (no thinning).
            tuning: Number of tuning steps for brackets.
            verbose: Show/hide additional info such as progress bars.
            init_width: Initial width of brackets.
            max_width: Maximum total width of a bracket, positive and possibly
                `inf`, see `_bracket_step_out_budget`.
            num_workers: Number of parallel workers to use.
        """
        self._log_prob_fn = log_prob_fn

        self.x = init_params
        self.num_chains = num_chains
        self.thin = thin
        self.verbose = verbose

        validate_bracket_arguments(init_width, max_width, tuning)
        self.tuning = int(tuning)
        self.init_width = init_width
        self.max_width = float(max_width)

        self.n_dims = self.x.size
        self.num_workers = num_workers
        self._samples = None

    def run(self, num_samples: int, desc: Optional[str] = None) -> np.ndarray:
        """Runs MCMC and returns thinned samples.

        Sampling is performed parallelized across CPUs if self.num_workers > 1.
        Parallelization is seeded across workers.

        Note: Thinning is performed internally.

        Args:
            num_samples: Number of samples to generate
            desc: Description of the progress bar.
        Returns:
            MCMC samples in shape (num_chains, num_samples_per_chain, num_dim)
        """

        num_chains, dim_samples = self.x.shape

        # Generate seeds for workers from current random state.
        seeds = torch.randint(high=2**31, size=(num_chains,))

        with tqdm_joblib(
            tqdm(
                range(num_chains),  # type: ignore
                disable=not self.verbose,
                desc=(
                    desc
                    if desc is not None
                    else f"Running {self.num_chains} MCMC chains with "
                    f"{self.num_workers} workers"
                ),
                total=self.num_chains,
            )
        ):
            all_samples: Sequence[np.ndarray] = Parallel(n_jobs=self.num_workers)(  # pyright: ignore[reportAssignmentType]
                delayed(self.run_fun)(num_samples, initial_params_batch, seed)
                for initial_params_batch, seed in zip(self.x, seeds, strict=False)
            )

        samples = np.stack(all_samples).astype(np.float32)
        samples = samples.reshape(num_chains, -1, dim_samples)  # chains, samples, dim
        samples = samples[:, :: self.thin, :]  # thin chains

        # save samples
        self._samples = samples

        return samples

    def run_fun(self, num_samples, inits, seed) -> np.ndarray:
        """Runs MCMC for a given number of samples starting at inits."""
        np.random.seed(seed)
        posterior_sampler = SliceSampler(
            inits,
            lp_f=self._log_prob_fn,
            max_width=self.max_width,
            init_width=self.init_width,
            thin=1,  # `run()` thins the chains, as in `SliceSamplerVectorized`.
            tuning=self.tuning,
            verbose=False,
        )
        return posterior_sampler.gen(num_samples)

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
        if self._samples is None:
            raise ValueError("No samples found from MCMC run.")
        # if not grouped by chain, flatten samples into (all_samples, dim_params)
        if not group_by_chain:
            samples = self._samples.reshape(-1, self._samples.shape[2])
        else:
            samples = self._samples

        # if not specified return all samples
        if num_samples is None:
            return samples
        # otherwise return last num_samples (for each chain when grouped).
        elif group_by_chain:
            return samples[:, -num_samples:, :]
        else:
            return samples[-num_samples:, :]


class SliceSamplerVectorized:
    def __init__(
        self,
        log_prob_fn: Callable,
        init_params: np.ndarray,
        num_chains: int = 1,
        thin: int = 1,
        tuning: int = 50,
        verbose: bool = True,
        init_width: Union[float, np.ndarray] = 0.01,
        max_width: float = float("inf"),
        num_workers: int = 1,
    ):
        """Slice sampler in pure Numpy, vectorized evaluations across chains.

        Args:
            log_prob_fn: Log prob function.
            init_params: Initial parameters.
            num_chains: Number of MCMC chains to run in parallel
            thin: Thinning (subsampling) factor, default 1 (no thinning).
            tuning: Number of tuning steps for brackets.
            verbose: Show/hide additional info such as progress bars.
            init_width: Initial width of brackets.
            max_width: Maximum total width of a bracket, positive and possibly
                `inf`, see `_bracket_step_out_budget`.
            num_workers: Number of parallel workers to use (not implemented.)
        """
        self._log_prob_fn = log_prob_fn

        self.x = init_params
        self.num_chains = num_chains
        self.thin = 1 if thin is None else thin
        self.verbose = verbose

        validate_bracket_arguments(init_width, max_width, tuning)
        self.tuning = int(tuning)
        self.init_width = init_width
        self.max_width = float(max_width)

        self.n_dims = self.x.size

        self._samples = None

        # TODO: implement parallelization across batches of chains.
        if num_workers > 1:
            warn(
                "Parallelization of vectorized slice sampling not implement, running "
                "serially.",
                stacklevel=2,
            )
        self._reset()

    def _reset(self):
        self.rng = np.random  # type: ignore
        self.state = {}
        for c in range(self.num_chains):
            self.state[c] = {}
            self.state[c]["t"] = 0
            self.state[c]["width"] = None
            self.state[c]["x"] = None

    def run(self, num_samples: int, desc: Optional[str] = None) -> np.ndarray:
        """Runs MCMC

        Args:
            num_samples: Number of samples to generate
            desc: Description of the progress bar.

        Returns:
            MCMC samples
        """
        assert num_samples >= 0

        self.n_dims = self.x.shape[1]

        # Init chains
        for c in range(self.num_chains):
            self.state[c]["x"] = self.x[c, :]  # current position of chain

            self.state[c]["i"] = 0  # current dimension
            self.state[c]["order"] = list(range(self.n_dims))  # order of dimensions
            self.rng.shuffle(self.state[c]["order"])
            # accepted samples
            self.state[c]["samples"] = np.empty([int(num_samples), int(self.n_dims)])

            self.state[c]["state"] = "BEGIN"  # state of chain

            self.state[c]["width"] = np.full(
                self.n_dims, self.init_width, dtype=float
            )  # bracket width per dimension

        if self.verbose:
            pbar = tqdm(
                range(self.num_chains * (num_samples + self.tuning)),
                desc=(
                    desc
                    if desc is not None
                    else f"Running vectorized MCMC with {self.num_chains} chains"
                ),
            )

        num_chains_finished = 0
        while num_chains_finished != self.num_chains:
            num_chains_finished = 0

            for sc in self.state.values():
                if sc["state"] == "BEGIN":
                    sc["cxi"] = sc["x"][sc["order"][sc["i"]]]
                    sc["wi"] = sc["width"][sc["order"][sc["i"]]]
                    sc["next_param"] = np.concatenate([
                        sc["x"][: sc["order"][sc["i"]]],
                        [sc["cxi"]],
                        sc["x"][sc["order"][sc["i"]] + 1 :],
                    ])

            params = np.stack([sc["next_param"] for sc in self.state.values()])
            log_probs = self._log_prob_fn(params)

            for c in range(self.num_chains):
                sc = self.state[c]

                if sc["state"] == "BEGIN":
                    # position the bracket randomly around the current sample.
                    sc["logu"] = log_probs[c] + np.log(1.0 - self.rng.rand())
                    sc["wi"], sc["lower_steps"], sc["upper_steps"] = (
                        _bracket_step_out_budget(sc["wi"], self.max_width, self.rng)
                    )
                    sc["lx"] = sc["cxi"] - sc["wi"] * self.rng.rand()
                    sc["ux"] = sc["lx"] + sc["wi"]
                    sc["next_param"] = np.concatenate([
                        sc["x"][: sc["order"][sc["i"]]],
                        [sc["lx"]],
                        sc["x"][sc["order"][sc["i"]] + 1 :],
                    ])
                    sc["state"] = "LOWER"

                elif sc["state"] == "LOWER":
                    outside_lower = log_probs[c] >= sc["logu"] and sc["lower_steps"] > 0
                    # decrease lower end of bracket.
                    if outside_lower:
                        sc["lx"] -= sc["wi"]
                        sc["lower_steps"] -= 1
                        sc["next_param"] = np.concatenate([
                            sc["x"][: sc["order"][sc["i"]]],
                            [sc["lx"]],
                            sc["x"][sc["order"][sc["i"]] + 1 :],
                        ])
                    # lower end calibrated, move to upper end.
                    else:
                        sc["next_param"] = np.concatenate([
                            sc["x"][: sc["order"][sc["i"]]],
                            [sc["ux"]],
                            sc["x"][sc["order"][sc["i"]] + 1 :],
                        ])
                        sc["state"] = "UPPER"

                elif sc["state"] == "UPPER":
                    outside_upper = log_probs[c] >= sc["logu"] and sc["upper_steps"] > 0
                    # increase upper end of bracket.
                    if outside_upper:
                        sc["ux"] += sc["wi"]
                        sc["upper_steps"] -= 1
                        sc["next_param"] = np.concatenate([
                            sc["x"][: sc["order"][sc["i"]]],
                            [sc["ux"]],
                            sc["x"][sc["order"][sc["i"]] + 1 :],
                        ])
                    else:
                        # sample uniformly from bracket.
                        sc["xi"] = (sc["ux"] - sc["lx"]) * self.rng.rand() + sc["lx"]
                        sc["next_param"] = np.concatenate([
                            sc["x"][: sc["order"][sc["i"]]],
                            [sc["xi"]],
                            sc["x"][sc["order"][sc["i"]] + 1 :],
                        ])
                        sc["state"] = "SAMPLE_SLICE"

                elif sc["state"] == "SAMPLE_SLICE":
                    # if outside slice, reject sample and shrink bracket.
                    rejected = log_probs[c] < sc["logu"]

                    if rejected:
                        if sc["xi"] < sc["cxi"]:
                            sc["lx"] = sc["xi"]
                        else:
                            sc["ux"] = sc["xi"]
                        sc["xi"] = (sc["ux"] - sc["lx"]) * self.rng.rand() + sc["lx"]
                        sc["next_param"] = np.concatenate([
                            sc["x"][: sc["order"][sc["i"]]],
                            [sc["xi"]],
                            sc["x"][sc["order"][sc["i"]] + 1 :],
                        ])

                    else:
                        if sc["t"] < num_samples + self.tuning:
                            sc["state"] = "BEGIN"

                            sc["x"] = sc["next_param"].copy()
                            # if tuning, update bracket width.
                            if sc["t"] < (self.tuning):
                                i = sc["order"][sc["i"]]
                                sc["width"][i] += (
                                    (sc["ux"] - sc["lx"]) - sc["width"][i]
                                ) / (sc["t"] + 1)

                            if sc["i"] < len(sc["order"]) - 1:
                                sc["i"] += 1
                            # save accepted sample and shuffle dimensions.
                            else:
                                if sc["t"] >= self.tuning:
                                    sc["samples"][sc["t"] - self.tuning] = sc[
                                        "x"
                                    ].copy()

                                sc["t"] += 1

                                self.state[c]["i"] = 0
                                self.state[c]["order"] = list(range(self.n_dims))
                                self.rng.shuffle(self.state[c]["order"])

                                if self.verbose and sc["t"] % 10 == 0:
                                    pbar.update(10)  # type: ignore
                                elif (
                                    self.verbose
                                    and sc["t"] == num_samples + self.tuning
                                ):
                                    pbar.update(sc["t"] % 10)  # type: ignore

                        else:
                            sc["state"] = "DONE"

                if sc["state"] == "DONE":
                    num_chains_finished += 1

        samples = np.stack([self.state[c]["samples"] for c in range(self.num_chains)])

        samples = samples[:, :: self.thin, :]  # thin chains

        self._samples = samples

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
        if self._samples is None:
            raise ValueError("No samples found from MCMC run.")
        # if not grouped by chain, flatten samples into (all_samples, dim_params)
        if not group_by_chain:
            samples = self._samples.reshape(-1, self._samples.shape[2])
        else:
            samples = self._samples

        # if not specified return all samples
        if num_samples is None:
            return samples
        # otherwise return last num_samples (for each chain when grouped).
        elif group_by_chain:
            return samples[:, -num_samples:, :]
        else:
            return samples[-num_samples:, :]
