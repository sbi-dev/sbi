# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import warnings
from typing import Any, Callable, ClassVar, Dict, Literal, Optional, Tuple, Union

from torch import Tensor
from torch.distributions import Distribution

from sbi.inference.posteriors.base_posterior import NeuralPosterior
from sbi.inference.posteriors.posterior_parameters import (
    DirectPosteriorParameters,
    ImportanceSamplingPosteriorParameters,
    MCMCPosteriorParameters,
    RejectionPosteriorParameters,
    VIPosteriorParameters,
)
from sbi.inference.trainers.npe.npe_c import NPE_C
from sbi.inference.trainers.vfpe.base_vf_inference import (
    _converged_on_noisy_loss,
    _ema_losses,
)
from sbi.neural_nets import posterior_nn
from sbi.neural_nets.estimators import MixedDensityEstimator
from sbi.neural_nets.estimators.base import ConditionalEstimatorBuildFn
from sbi.neural_nets.estimators.mixed_density_estimator import _VectorFieldDensity
from sbi.neural_nets.net_builders.estimator_configs import (
    MixedConfig,
)
from sbi.sbi_types import Tracker
from sbi.utils.sbiutils import del_entries

# The vector field trainers' default weight of the current epoch's loss.
_EMA_LOSS_DECAY = 0.1


class MNPE(NPE_C):
    r"""Method that can infer discrete and continuous parameters (Mixed NPE).

    MNPE (Mixed Neural Posterior Estimation) is similar to NPE: it directly
    estimates a distribution over parameters given data. Unlike NPE, it is designed to
    be applied to parameters with mixed types, i.e., continuous and discrete parameters.
    This can occur, for example, in models with switching components. The embedding
    net will only operate on the continuous parameters, note this to design the
    dimension of the embedding net.

    Example
    --------

    ::

        import torch
        from sbi.inference import MNPE

        dim_theta_discrete = 3
        dim_theta_continuous = 2
        dim_theta = 5
        dim_x = 50

        num_sims = 100

        discrete_theta = torch.randint(low=0, high=2, size=(100, dim_theta_discrete))
        continuous_theta = torch.randn((num_sims, dim_theta_discrete))

        # Important: the theta must have all continuous parameters first, and
        # discrete parameters after this.
        theta = torch.cat([continuous_theta, discrete_theta], dim=1)
        x = torch.randn((num_sims, dim_x))

        inference = MNPE()
        _ = inference.append_simulations(theta, x).train()

        posterior = inference.build_posterior()

        x_o = torch.randn((1, dim_x))
        samples = posterior.sample((100,), x=x_o)
    """

    _ALLOWED_BUILDER_TYPES: ClassVar[Tuple[type, ...]] = (MixedConfig,)
    _BUILDER_TYPE_HINT: ClassVar[str] = "Use MixedConfig(continuous=...)."

    def __init__(
        self,
        prior: Optional[Distribution] = None,
        density_estimator: Union[
            Literal["mnpe"],
            MixedConfig,
            ConditionalEstimatorBuildFn[MixedDensityEstimator],
            None,
        ] = None,
        device: str = "cpu",
        logging_level: Optional[Union[int, str]] = None,
        *,
        summary_writer: None = None,
        tracker: Optional[Tracker] = None,
        show_progress_bars: bool = True,
    ):
        r"""Initialize Mixed Neural Posterior Estimation (MNPE).

        Args:
            prior: A probability distribution that expresses prior knowledge about the
                parameters, e.g. which ranges are meaningful for them. If `None`, the
                prior must be passed to `.build_posterior()`.
            density_estimator: If ``None`` (default), uses a
                ``MixedConfig()``. A ``MixedConfig`` can be passed to configure
                the mixed neural network. If it is a string (deprecated), it
                must be ``"mnpe"``. Alternatively, a function that builds a
                custom neural network can be provided. The function will be
                called with the first batch of simulations (theta, x), which
                can thus be used for shape inference and potentially for
                z-scoring.
            device: Training device, e.g., "cpu", "cuda" or "cuda:{0, 1, ...}".
            logging_level: Deprecated, it has no effect and goes in sbi v0.29.0.
                Use `logging.getLogger("sbi").setLevel(...)` instead.
            summary_writer: Removed in sbi v0.28.0; passing it raises a `TypeError`.
                Use `tracker=TensorBoardTracker(summary_writer)` instead.
            tracker: Tracking adapter used to log training metrics. If None, a
                TensorBoard tracker is used with a default log directory.
            show_progress_bars: Whether to show a progressbar during simulation and
                sampling.
        """

        if density_estimator is None:
            density_estimator = MixedConfig()
        elif isinstance(density_estimator, str):
            if density_estimator != "mnpe":
                raise ValueError(
                    "MNPE supports only the preconfigured 'mnpe' density estimator, "
                    f"not {density_estimator!r}."
                )
            warnings.warn(
                "Passing a string for `density_estimator` is deprecated and will be "
                "removed in sbi v0.30.0. "
                "Use MixedConfig(...) instead, e.g. "
                "`from sbi.neural_nets import MixedConfig`.",
                FutureWarning,
                stacklevel=2,
            )
            density_estimator = posterior_nn(model="mnpe")
        kwargs = del_entries(locals(), entries=("self", "__class__"))
        super().__init__(**kwargs)

    def train(
        self,
        training_batch_size: int = 200,
        learning_rate: float = 5e-4,
        validation_fraction: float = 0.1,
        stop_after_epochs: int = 20,
        max_num_epochs: int = 2**31 - 1,
        clip_max_norm: Optional[float] = 5.0,
        resume_training: bool = False,
        discard_prior_samples: bool = False,
        retrain_from_scratch: bool = False,
        show_train_summary: bool = False,
        dataloader_kwargs: Optional[Dict] = None,
        *,
        num_atoms: int = 10,
        calibration_kernel: Optional[Callable] = None,
        force_first_round_loss: bool = False,
        use_combined_loss: bool = False,
    ) -> MixedDensityEstimator:
        r"""Return density estimator that approximates the distribution $p(\theta|x)$.

        Args:
            training_batch_size: Training batch size.
            learning_rate: Learning rate for Adam optimizer.
            validation_fraction: The fraction of data to use for validation.
            stop_after_epochs: The number of epochs to wait for improvement on the
                validation set before terminating training.
            max_num_epochs: Maximum number of epochs to run. If reached, we stop
                training even when the validation loss is still decreasing. Otherwise,
                we train until validation loss increases (see also
                ``stop_after_epochs``).
            clip_max_norm: Value at which to clip the total gradient norm in order to
                prevent exploding gradients. Use None for no clipping.
            resume_training: Can be used in case training time is limited, e.g. on a
                cluster. If ``True``, the split between train and validation set, the
                optimizer, the number of epochs, and the best validation log-prob will
                be restored from the last time ``.train()`` was called.
            discard_prior_samples: Whether to discard samples simulated in round 1, i.e.
                from the prior. Training may be sped up by ignoring such less targeted
                samples.
            retrain_from_scratch: Whether to retrain the conditional density
                estimator for the posterior from scratch each round.
            show_train_summary: Whether to print the number of epochs and validation
                loss and leakage after the training.
            dataloader_kwargs: Additional or updated kwargs to be passed to the training
                and validation dataloaders (like, e.g., a collate_fn)
            num_atoms: Number of atoms to use for classification.
            calibration_kernel: A function to calibrate the loss with respect to the
                simulations ``x``. See Lueckmann, Gonçalves et al., NeurIPS 2017.
                Takes a batch of simulations and returns one weight per simulation,
                shape ``(batch_dim,)``.
            force_first_round_loss: If ``True``, train with maximum likelihood,
                i.e., potentially ignoring the correction for using a proposal
                distribution different from the prior.
            use_combined_loss: Whether to train the neural net also on prior samples
                using maximum likelihood in addition to training it on all samples using
                atomic loss. The extra MLE loss helps prevent density leaking with
                bounded priors.

        Returns:
            Mixed density estimator that approximates the distribution $p(\theta|x)$.
        """
        # Before `retrain_from_scratch` replaces the trained net.
        self._check_round_supported(
            max(self._data_round_index, default=0), force_first_round_loss
        )
        density_estimator = super().train(
            **del_entries(locals(), entries=("self", "__class__"))
        )
        assert isinstance(
            density_estimator, MixedDensityEstimator
        ), f"""Internal net must be of type
            MixedDensityEstimator but is {type(density_estimator)}."""
        return density_estimator

    @property
    def _continuous_is_vector_field(self) -> bool:
        """Whether the continuous part is a flow or score matching estimator."""
        net = self._neural_net
        return isinstance(net, MixedDensityEstimator) and isinstance(
            net.continuous_net, _VectorFieldDensity
        )

    def _check_round_supported(self, round_: int, force_first_round_loss: bool):
        """Raise for a later round with a flow or score matching continuous part."""
        if (
            round_ > 0
            and not force_first_round_loss
            and self._continuous_is_vector_field
        ):
            raise NotImplementedError(
                "Multi-round MNPE is not implemented for a flow or score matching "
                "continuous part. If the new simulations come from the prior, pass "
                "`force_first_round_loss=True` to `train()`."
            )

    def _loss(
        self,
        theta: Tensor,
        x: Tensor,
        masks: Tensor,
        proposal: Optional[Any],
        calibration_kernel: Callable,
        force_first_round_loss: bool = False,
    ) -> Tensor:
        """Return the NPE loss; reject proposal-corrected losses for a vector field
        continuous part, which would solve an ODE for every atom."""
        self._check_round_supported(self._round, force_first_round_loss)
        return super()._loss(
            theta,
            x,
            masks,
            proposal,
            calibration_kernel,
            force_first_round_loss=force_first_round_loss,
        )

    def _summarize_epoch(
        self,
        train_loss: float,
        val_loss: float,
        epoch_start_time: float,
        summarization_kwargs: Dict[str, Any],
    ) -> None:
        """Log moving averages of the losses for a vector field continuous part,
        as the vector field trainers do."""
        if self._continuous_is_vector_field:
            train_loss, val_loss = _ema_losses(
                self._summary,
                train_loss,
                val_loss,
                _EMA_LOSS_DECAY,
                first_epoch_of_run=self.epoch == 0,
            )
        super()._summarize_epoch(
            train_loss, val_loss, epoch_start_time, summarization_kwargs
        )

    def _converged(self, stop_after_epochs: int) -> bool:
        """Stop on the vector field trainers' rule for noisy losses when the
        continuous part is a vector field."""
        if self._continuous_is_vector_field:
            return _converged_on_noisy_loss(self, stop_after_epochs)
        return super()._converged(stop_after_epochs)

    def build_posterior(
        self,
        density_estimator: Optional[MixedDensityEstimator] = None,
        prior: Optional[Distribution] = None,
        sample_with: Literal[
            "mcmc", "rejection", "vi", "importance", "direct"
        ] = "direct",
        mcmc_method: Optional[
            Literal[
                "slice_np",
                "slice_np_vectorized",
                "hmc_pyro",
                "nuts_pyro",
                "slice_pymc",
                "hmc_pymc",
                "nuts_pymc",
            ]
        ] = None,
        vi_method: Optional[Literal["rKL", "fKL", "IW", "alpha"]] = None,
        direct_sampling_parameters: Optional[Dict[str, Any]] = None,
        mcmc_parameters: Optional[Dict[str, Any]] = None,
        vi_parameters: Optional[Dict[str, Any]] = None,
        rejection_sampling_parameters: Optional[Dict[str, Any]] = None,
        importance_sampling_parameters: Optional[Dict[str, Any]] = None,
        posterior_parameters: Optional[
            Union[
                DirectPosteriorParameters,
                MCMCPosteriorParameters,
                VIPosteriorParameters,
                RejectionPosteriorParameters,
                ImportanceSamplingPosteriorParameters,
            ]
        ] = None,
    ) -> NeuralPosterior:
        """Build posterior from the neural density estimator.

        Args:
            density_estimator: The density estimator that the posterior is based on.
                If `None`, use the latest neural density estimator that was trained.
            prior: Prior distribution.
            sample_with: Method to use for sampling from the posterior. Must be one of
                [`direct` | `mcmc` | `rejection` | `vi` | `importance`].
            mcmc_method: Deprecated, removed in sbi v0.29.0: pass
                `MCMCPosteriorParameters(method=...)` instead. Method used for MCMC
                sampling (default `slice_np_vectorized`), one of `slice_np`,
                `slice_np_vectorized`, `hmc_pyro`, `nuts_pyro`, `slice_pymc`,
                `hmc_pymc`, `nuts_pymc`. `slice_np` is a custom
                numpy implementation of slice sampling. `slice_np_vectorized` is
                identical to `slice_np`, but if `num_chains>1`, the chains are
                vectorized for `slice_np_vectorized` whereas they are run sequentially
                for `slice_np`. The samplers ending on `_pyro` are using Pyro, and
                likewise the samplers ending on `_pymc` are using PyMC.
            vi_method: Deprecated, removed in sbi v0.29.0: pass
                `VIPosteriorParameters(vi_method=...)` instead. Method used for VI
                (default `rKL`), one of [`rKL`, `fKL`, `IW`, `alpha`].
            direct_sampling_parameters: Additional kwargs passed to `DirectPosterior`.
            mcmc_parameters: Additional kwargs passed to `MCMCPosterior`.
            vi_parameters: Additional kwargs passed to `VIPosterior`.
            rejection_sampling_parameters: Additional kwargs passed to `
                RejectionPosterior`.
            importance_sampling_parameters: Additional kwargs passed to
                `ImportanceSamplingPosterior`.
            posterior_parameters: Configuration passed to the init method for the
                posterior. Must be one of the following
                - `VIPosteriorParameters`
                - `ImportanceSamplingPosteriorParameters`
                - `MCMCPosteriorParameters`
                - `DirectPosteriorParameters`
                - `RejectionPosteriorParameters`

        Returns:
            Posterior $p(\theta|x)$ with `.sample()` and `.log_prob()` methods.
        """
        if density_estimator is not None:
            assert isinstance(
                density_estimator, MixedDensityEstimator
            ), f"""net must be of type MixedDensityEstimator but is {
                type(density_estimator)
            }."""

        return super().build_posterior(
            density_estimator=density_estimator,
            prior=prior,
            sample_with=sample_with,
            posterior_parameters=posterior_parameters,
            mcmc_method=mcmc_method,
            vi_method=vi_method,
            direct_sampling_parameters=direct_sampling_parameters,
            mcmc_parameters=mcmc_parameters,
            vi_parameters=vi_parameters,
            rejection_sampling_parameters=rejection_sampling_parameters,
            importance_sampling_parameters=importance_sampling_parameters,
        )
