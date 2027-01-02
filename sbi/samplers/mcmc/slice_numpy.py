# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import os
import sys
from typing import Callable, Optional, Sequence, Union
from warnings import warn

import numpy as np
import torch
from joblib import Parallel, delayed
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import FigureBase

from sbi.simulators.simutils import tqdm_joblib
from sbi.utils.pbar import tqdm, trange
from sbi.utils.torchutils import tensor2numpy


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
            max_width: maximum bracket width.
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
        self.width = np.full(self.n_dims, self.init_width)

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
        wi = self.width[i]

        # sample a slice uniformly
        logu = Li(cxi) + np.log(1.0 - rng.rand())

        # position the bracket randomly around the current sample
        lx = cxi - wi * rng.rand()
        ux = lx + wi

        # find lower bracket end
        while Li(lx) >= logu and cxi - lx < self.max_width:
            lx -= wi

        # find upper bracket end
        while Li(ux) >= logu and ux - cxi < self.max_width:
            ux += wi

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
            max_width: Maximum width of brackets.
            num_workers: Number of parallel workers to use.
        """
        self._log_prob_fn = log_prob_fn

        self.x = init_params
        self.num_chains = num_chains
        self.thin = thin
        self.tuning = tuning
        self.verbose = verbose

        self.init_width = init_width
        self.max_width = max_width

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
            max_width: Maximum width of brackets.
            num_workers: Number of parallel workers to use (not implemented.)
        """
        self._log_prob_fn = log_prob_fn

        self.x = init_params
        self.num_chains = num_chains
        self.thin = 1 if thin is None else thin
        self.tuning = tuning
        self.verbose = verbose

        self.init_width = init_width
        self.max_width = max_width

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

    def run(self, num_samples: int, desc: Optional[str] = None) -> np.ndarray:
        """Runs MCMC

        The state of the chains is stored in arrays with one row per chain. Every pass
        of the loop evaluates the log probs of all chains and then updates all chains
        that are in the same stage together.

        Args:
            num_samples: Number of samples to generate
            desc: Description of the progress bar.

        Returns:
            MCMC samples
        """
        assert num_samples >= 0

        rng = self.rng
        num_chains, self.n_dims = self.num_chains, self.x.shape[1]
        x = np.array(self.x[:num_chains], dtype=float)  # current position of each chain
        num_steps = int(num_samples) + self.tuning

        samples = np.empty((num_chains, int(num_samples), self.n_dims))
        width = np.full((num_chains, self.n_dims), self.init_width, dtype=float)
        t = np.zeros(num_chains, dtype=int)  # finished steps of each chain
        # Each step updates all dimensions in a random order. `i` is the position in it.
        i = np.zeros(num_chains, dtype=int)
        order = np.argsort(rng.rand(num_chains, self.n_dims), axis=1)

        begin, lower, upper, sample_slice, done = range(5)
        stage = np.full(num_chains, begin if num_steps > 0 else done)
        logu = np.zeros(num_chains)  # log-height of the slice
        lx, ux = np.zeros((2, num_chains))  # ends of the bracket
        xi = np.zeros(num_chains)  # value drawn from the bracket
        next_param = x.copy()

        pbar = tqdm(
            total=num_chains * num_steps,
            disable=not self.verbose,
            desc=(
                desc
                if desc is not None
                else f"Running vectorized MCMC with {num_chains} chains"
            ),
        )

        rows = np.arange(num_chains)
        while (stage != done).any():
            log_probs = self._log_prob_fn(next_param.copy())
            if isinstance(log_probs, torch.Tensor):
                log_probs = tensor2numpy(log_probs)
            log_probs = np.asarray(log_probs).reshape(num_chains)

            dim = order[rows, i]  # dimension that each chain updates
            cxi, wi = x[rows, dim], width[rows, dim]
            in_slice = log_probs >= logu
            rejected = log_probs < logu
            # Compute all masks first, because the updates below change `stage`.
            is_begin = stage == begin
            is_lower = stage == lower
            is_upper = stage == upper
            is_sample = stage == sample_slice

            # Position the bracket randomly around the current sample.
            c = np.flatnonzero(is_begin)
            logu[c] = log_probs[c] + np.log(1.0 - rng.rand(len(c)))
            lx[c] = cxi[c] - wi[c] * rng.rand(len(c))
            ux[c] = lx[c] + wi[c]
            next_param[c, dim[c]] = lx[c]
            stage[c] = lower

            # Decrease the lower end of the bracket until it is outside the slice.
            outside_lower = in_slice & (cxi - lx < self.max_width)
            c = np.flatnonzero(is_lower & outside_lower)
            lx[c] -= wi[c]
            next_param[c, dim[c]] = lx[c]
            # Lower end calibrated, move to the upper end.
            c = np.flatnonzero(is_lower & ~outside_lower)
            next_param[c, dim[c]] = ux[c]
            stage[c] = upper

            # Increase the upper end of the bracket until it is outside the slice.
            outside_upper = in_slice & (ux - cxi < self.max_width)
            c = np.flatnonzero(is_upper & outside_upper)
            ux[c] += wi[c]
            next_param[c, dim[c]] = ux[c]
            c = np.flatnonzero(is_upper & ~outside_upper)
            stage[c] = sample_slice

            # If outside the slice, reject the sample and shrink the bracket.
            r = np.flatnonzero(is_sample & rejected)
            lx[r] = np.where(xi[r] < cxi[r], xi[r], lx[r])
            ux[r] = np.where(xi[r] < cxi[r], ux[r], xi[r])

            # Sample uniformly from the new or smaller bracket.
            c = np.concatenate([c, r])
            xi[c] = (ux[c] - lx[c]) * rng.rand(len(c)) + lx[c]
            next_param[c, dim[c]] = xi[c]

            # If inside the slice, accept the sample and go to the next dimension.
            c = np.flatnonzero(is_sample & ~rejected)
            x[c] = next_param[c]
            stage[c] = begin
            i[c] += 1
            # If tuning, update the bracket width.
            tuning = c[t[c] < self.tuning]
            width[tuning, dim[tuning]] += (ux - lx - wi)[tuning] / (t[tuning] + 1)

            # If all dimensions are updated, save the sample and shuffle the dimensions.
            c = c[i[c] == self.n_dims]
            keep = c[t[c] >= self.tuning]
            samples[keep, t[keep] - self.tuning] = x[keep]
            t[c] += 1
            i[c] = 0
            order[c] = np.argsort(rng.rand(len(c), self.n_dims), axis=1)
            stage[c[t[c] == num_steps]] = done
            pbar.update(len(c))
        pbar.close()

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
