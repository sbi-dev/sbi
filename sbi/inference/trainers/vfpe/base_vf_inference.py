# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from abc import abstractmethod
from copy import deepcopy
from dataclasses import replace
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Literal,
    Optional,
    Self,
    Sequence,
    Tuple,
    Union,
)

import torch
from torch import Tensor, ones
from torch.distributions import Distribution
from torch.utils import data

from sbi import utils as utils
from sbi.inference import MaskedNeuralInference, NeuralInference
from sbi.inference.posteriors import DirectPosterior
from sbi.inference.posteriors.base_posterior import NeuralPosterior
from sbi.inference.posteriors.posterior_parameters import VectorFieldPosteriorParameters
from sbi.inference.potentials.vector_field_potential import (
    VectorFieldBasedPotential,
    vector_field_estimator_based_potential,
)
from sbi.inference.trainers._contracts import (
    LossArgsVF,
    StartIndexContext,
    TrainConfig,
    loss_args_to_kwargs,
)
from sbi.inference.trainers.base import LossArgs, calibration_weights
from sbi.neural_nets.estimators import (
    ConditionalVectorFieldEstimator,
    MaskedConditionalVectorFieldEstimator,
)
from sbi.neural_nets.estimators.base import (
    ConditionalEstimatorBuildFn,
    MaskedConditionalEstimatorBuilder,
)
from sbi.neural_nets.net_builders.estimator_configs import (
    VF_MODELS,
    _PerModelConfigBase,
)
from sbi.neural_nets.net_builders.vector_field_nets import (
    SimformerConfigBase,
    VectorFieldConfigBase,
)
from sbi.sbi_types import TorchTransform, Tracker
from sbi.utils import (
    check_estimator_arg,
    handle_invalid_x,
    npe_msg_on_invalid_x,
    test_posterior_net_for_multi_d_x,
    validate_theta_and_x,
    warn_if_invalid_for_zscoring,
)
from sbi.utils.sbiutils import (
    ImproperEmpirical,
    handle_invalid_inputs_for_simformer,
    mask_sims_from_prior,
    simformer_msg_on_invalid_x,
)
from sbi.utils.torchutils import assert_all_finite
from sbi.utils.user_input_checks import validate_inputs

# TODO: Maybe a mixin could be a good idea for functions which are shared among the two?


def _converged_on_noisy_loss(self, stop_after_epochs: int) -> bool:
    """Return whether the training converged yet and save best model state so far.

    Diffusion or flow matching objectives are inherently more stochastic than MLE
    for e.g. NPE because they additionally add "noise" by construction. We hence
    use a statistical approach to detect convergence on the exponential moving
    average of the validation loss, as logged in `_summary["validation_loss"]`.
    Training is considered converged when the averaged loss is significantly worse
    than its best for a sustained period (more than 2 std deviations above best).
    The best weights are those of the epoch with the lowest averaged loss.

    NOTE: The standard deviation of the averaged loss is computed in a running
        fashion over the most recent 2 × stop_after_epochs values.

    Args:
        stop_after_epochs: How many fruitless epochs to let pass before stopping.

    Returns:
        Whether the training has stopped improving, i.e. has converged.
    """
    converged = False

    assert self._neural_net is not None, "Initialize self._neural_net."
    neural_net = self._neural_net

    # The rule judges the logged moving average of the validation loss, the same
    # series its spread comes from; the raw loss of a single epoch is too noisy.
    # Only this run's epochs count: the summary also holds earlier runs, trained on
    # other data or from other weights.
    run_losses = self._summary["validation_loss"][-self.epoch :]
    val_loss = run_losses[-1]

    # Check if we have a new best loss
    if val_loss < self._best_val_loss:
        self._best_val_loss = val_loss
        self._epochs_since_last_improvement = 0
        self._best_model_state_dict = deepcopy(neural_net.state_dict())
    else:
        # Only start statistical analysis after we have enough data
        if len(run_losses) >= stop_after_epochs:
            # Calculate running statistics of recent losses
            recent_losses = torch.tensor(run_losses[-stop_after_epochs * 2 :])
            loss_std = recent_losses.std().item()

            # Calculate how many standard deviations the current loss is from the
            # best
            diff_to_best = val_loss - self._best_val_loss
            # Consider it "no improvement" if current loss is significantly
            # worse than the best loss (more than 2 std deviations above best)
            # This accounts for natural fluctuations while being sensitive to
            # real degradation. Identical recent losses are no improvement either.
            if loss_std == 0 or diff_to_best / loss_std > 2.0:
                self._epochs_since_last_improvement += 1
            else:
                # Reset counter if loss is within acceptable range
                self._epochs_since_last_improvement = 0
        else:
            return False

    # If no validation improvement over many epochs, stop training.
    if self._epochs_since_last_improvement > stop_after_epochs - 1:
        if self._best_model_state_dict is not None:
            neural_net.load_state_dict(self._best_model_state_dict)
        converged = True

    return converged


def _ema_losses(
    summary: Dict[str, list],
    train_loss: float,
    val_loss: float,
    decay: float,
    first_epoch_of_run: bool,
) -> Tuple[float, float]:
    """Return moving averages of the noisy training and validation losses, given
    the previous averages in `summary` and the current epoch's weight `decay`.

    The averages start anew with each training run, as a new run trains on other
    data or from other weights; a resumed run continues them.
    """

    def ema(key: str, loss: float) -> float:
        if first_epoch_of_run or len(summary[key]) == 0:
            return loss
        return (1.0 - decay) * summary[key][-1] + decay * loss

    return ema("training_loss", train_loss), ema("validation_loss", val_loss)


class _VectorFieldTrainingMixin:
    """Training-loop pieces shared by the vector field trainers (NPSE, FMPE) and
    the masked vector field trainers (Simformer).

    The losses of these methods are noisy: convergence and the logged losses use an
    exponential moving average, and the validation loss is evaluated at a fixed set
    of times.
    """

    _converged = _converged_on_noisy_loss
    _summary: Dict[str, list]
    epoch: int

    @staticmethod
    def _repeat_for_validation_times(
        tensors: Sequence[Optional[Tensor]], validation_times: Tensor
    ) -> Tuple[List[Optional[Tensor]], Tensor]:
        """Repeat a validation batch once per validation time.

        Args:
            tensors: Batch tensors with the batch in the first dimension (or None).
            validation_times: Times `(num_times,)` at which to evaluate the loss.

        Returns:
            The repeated tensors and the matching times, both with
            `num_times * batch_size` elements.
        """
        num_times = validation_times.shape[0]
        repeated = [
            None if t is None else t.repeat(num_times, *([1] * (t.ndim - 1)))
            for t in tensors
        ]
        batch_size = next(t for t in tensors if t is not None).shape[0]
        return repeated, validation_times.repeat_interleave(batch_size, dim=0)

    @staticmethod
    def _mean_over_validation_times(losses: Tensor, validation_times: Tensor) -> Tensor:
        """Average the losses of a repeated validation batch over the times.

        Without this, the validation loss of each sample would be summed over the
        validation times and not be on the scale of the training loss.

        Args:
            losses: Losses `(num_times * batch_size,)` of a batch repeated with
                `_repeat_for_validation_times`.
            validation_times: Times `(num_times,)` at which the loss was evaluated.

        Returns:
            The losses `(batch_size,)` of each sample, averaged over the times.
        """
        return losses.reshape(validation_times.shape[0], -1).mean(dim=0)

    def _train_epoch(
        self,
        train_loader: data.DataLoader,
        clip_max_norm: Optional[float],
        loss_args: LossArgs | None,
    ) -> float:
        """
        Override the parent method for performing a single training epoch over the
        provided training data to set `times` to None as it is only used
        when calculating the validation loss.

        Args:
            train_loader: Dataloader for training.
            clip_max_norm: Value at which to clip the total gradient norm in order to
                prevent exploding gradients. Use None for no clipping.
            loss_args: Additional arguments passed to self._loss fn.

        Returns:
            The average training loss over all samples in the epoch.
        """

        if not isinstance(loss_args, LossArgsVF):
            raise TypeError(
                "Expected type of loss_args to be LossArgsVF,"
                f" but got {type(loss_args)}"
            )

        loss_args = replace(loss_args, **dict(times=None))

        return super()._train_epoch(  # type: ignore[misc]
            train_loader=train_loader,
            clip_max_norm=clip_max_norm,
            loss_args=loss_args,
        )

    def _summarize_epoch(
        self,
        train_loss: float,
        val_loss: float,
        epoch_start_time: float,
        summarization_kwargs: Dict[str, Any],
    ) -> None:
        """
        Override base class method to pass additional arguments through
        summarization_kwargs and log exponential moving average for the validation
        and training losses.

        Args:
            train_loss: The average training loss for the epoch.
            val_loss: The average validation loss for the epoch.
            epoch_start_time: Timestamp when the epoch started, used to compute
                duration.
            summarization_kwargs: Additional keyword arguments for customizing
                the summarization.
        """

        ema_loss_decay = summarization_kwargs.get("ema_loss_decay")
        assert ema_loss_decay is not None and isinstance(ema_loss_decay, float)

        train_loss_ema, val_loss_ema = _ema_losses(
            self._summary,
            train_loss,
            val_loss,
            ema_loss_decay,
            first_epoch_of_run=self.epoch == 0,
        )

        super()._summarize_epoch(  # type: ignore[misc]
            train_loss=train_loss_ema,
            val_loss=val_loss_ema,
            epoch_start_time=epoch_start_time,
            summarization_kwargs=summarization_kwargs,
        )


class VectorFieldTrainer(
    _VectorFieldTrainingMixin, NeuralInference[ConditionalVectorFieldEstimator]
):
    def __init__(
        self,
        prior: Optional[Distribution] = None,
        vector_field_estimator_builder: Union[
            VF_MODELS,
            VectorFieldConfigBase,
            ConditionalEstimatorBuildFn[ConditionalVectorFieldEstimator],
            None,
        ] = None,
        device: str = "cpu",
        logging_level: Optional[Union[int, str]] = None,
        *,
        summary_writer: None = None,
        tracker: Optional[Tracker] = None,
        show_progress_bars: bool = True,
    ):
        """Base class for vector field inference methods. It is used
        both for NPSE and FMPE.

        NOTE: Vector field inference does not support multi-round inference
        with flexible proposals yet. You can try to run multi-round with
        truncated proposals, but note that this is not tested yet.

        Args:
            prior: Prior distribution.
            vector_field_estimator_builder: The vector-field estimator
                used for flow-matching or score-matching inference.
                Subclasses supply a default config. A config must belong to the
                trainer's estimator family. If it is a string
                (deprecated), use a pre-configured network of the provided
                type (one of mlp, ada_mlp, transformer,
                transformer_cross_attn). Alternatively, a function that
                builds a custom neural network can be provided.
            device: Device to run the training on.
            logging_level: Deprecated, it has no effect and goes in sbi v0.29.0.
                Use `logging.getLogger("sbi").setLevel(...)` instead.
            tracker: Tracking adapter used to log training metrics. If None, a
                TensorBoard tracker is used with a default log directory.
            show_progress_bars: Whether to show progress bars during training.
        """

        super().__init__(
            prior=prior,
            device=device,
            logging_level=logging_level,
            summary_writer=summary_writer,
            tracker=tracker,
            show_progress_bars=show_progress_bars,
        )

        check_estimator_arg(vector_field_estimator_builder)

        if isinstance(vector_field_estimator_builder, _PerModelConfigBase):
            if not isinstance(
                vector_field_estimator_builder, self._ALLOWED_CONFIG_TYPE
            ):
                raise TypeError(
                    f"{type(self).__name__} requires a "
                    f"{self._ALLOWED_CONFIG_TYPE.__name__}; got "
                    f"{type(vector_field_estimator_builder).__name__}."
                )
            self._build_neural_net = self._wrap_builder(vector_field_estimator_builder)
        elif not isinstance(vector_field_estimator_builder, str):
            self._build_neural_net = vector_field_estimator_builder

        self._proposal_roundwise = []

    _ALLOWED_CONFIG_TYPE: ClassVar[type[VectorFieldConfigBase]] = VectorFieldConfigBase
    """Config family this trainer accepts, narrowed by each subclass."""

    @abstractmethod
    def _build_default_nn_fn(
        self,
        model: VF_MODELS,
    ) -> ConditionalEstimatorBuildFn[ConditionalVectorFieldEstimator]: ...

    def append_simulations(
        self,
        theta: Tensor,
        x: Tensor,
        proposal: Optional[DirectPosterior] = None,
        exclude_invalid_x: Optional[bool] = None,
        data_device: Optional[str] = None,
    ) -> Self:
        r"""Store parameters and simulation outputs to use them for later training.

        Data are stored as entries in lists for each type of variable (parameter/data).

        Stores $\theta$, $x$, prior_masks (indicating if simulations are coming from the
        prior or not) and an index indicating which round the batch of simulations came
        from.

        Args:
            theta: Parameter sets.
            x: Simulation outputs.
            proposal: The distribution that the parameters $\theta$ were sampled from.
                Pass `None` if the parameters were sampled from the prior. Multi-round
                training is not yet implemented, so anything other than `None` will
                raise an error.
            exclude_invalid_x: Whether invalid simulations are discarded during
                training. For single-round training, it is fine to discard invalid
                simulations, but for multi-round sequential (atomic) training,
                discarding invalid simulations gives systematically wrong results. If
                `None`, it will be `True` in the first round and `False` in later
                rounds. Note that multi-round training is not yet implemented.
            data_device: Where to store the data, default is on the same device where
                the training is happening. If training a large dataset on a GPU with not
                much VRAM can set to 'cpu' to store data on system memory instead.

        Returns:
            VectorFieldTrainer object (returned so that this function is chainable).
        """
        inference_name = self.__class__.__name__
        if proposal is not None:
            raise NotImplementedError(
                f"Multi-round {inference_name} is not yet implemented. "
                f"Please use single-round {inference_name} (`proposal=None`)."
            )
        current_round = 0

        if exclude_invalid_x is None:
            exclude_invalid_x = current_round == 0

        if data_device is None:
            data_device = self._device

        self._check_same_data_device(self._theta_roundwise, data_device)
        theta, x = validate_theta_and_x(
            theta,
            x,
            data_device=data_device,
            training_device=self._device,
            prior=self._prior,
        )

        is_valid_x, num_nans, num_infs = handle_invalid_x(
            x, exclude_invalid_x=exclude_invalid_x
        )

        x = x[is_valid_x]
        theta = theta[is_valid_x]

        # Check for problematic z-scoring
        warn_if_invalid_for_zscoring(x)

        npe_msg_on_invalid_x(
            num_nans,
            num_infs,
            exclude_invalid_x,
            algorithm=f"Single-round {inference_name}",
            nan_padding=self._nan_tolerant_x_embedding() is not None,
        )

        self._data_round_index.append(current_round)
        prior_masks = mask_sims_from_prior(int(current_round > 0), theta.size(0))

        self._theta_roundwise.append(theta)
        self._x_roundwise.append(x)
        self._prior_masks.append(prior_masks)

        self._proposal_roundwise.append(proposal)

        if self._prior is None or isinstance(self._prior, ImproperEmpirical):
            self._set_improper_prior_from_simulations()

        return self

    def train(
        self,
        training_batch_size: int = 200,
        learning_rate: float = 5e-4,
        validation_fraction: float = 0.1,
        stop_after_epochs: int = 20,
        max_num_epochs: int = 2**31 - 1,
        clip_max_norm: Optional[float] = 5.0,
        calibration_kernel: Optional[Callable] = None,
        ema_loss_decay: float = 0.1,
        validation_times: Union[Tensor, int] = 10,
        validation_times_nugget: float = 0.05,
        resume_training: bool = False,
        force_first_round_loss: bool = False,
        discard_prior_samples: bool = False,
        retrain_from_scratch: bool = False,
        show_train_summary: bool = False,
        dataloader_kwargs: Optional[dict] = None,
    ) -> ConditionalVectorFieldEstimator:
        r"""Returns a vector field estimator that approximates the posterior
        $p(\theta|x)$ through a continuous transformation from the base distribution
        to the target posterior.

        NOTE: This method is common for both score-based methods (NPSE) and flow
        matching methods (FMPE).

        The denoising score matching loss has a high
        variance, which makes it more difficult to detect convergence. To reduce this
        variance, we evaluate the validation loss at a fixed set of times. We also use
        the exponential moving average of the training and validation losses, as opposed
        to the other `trainer` classes, which track the loss directly.

        Args:
            training_batch_size: Training batch size.
            learning_rate: Learning rate for Adam optimizer.
            validation_fraction: The fraction of data to use for validation.
            stop_after_epochs: The number of epochs to wait for improvement on the
                validation set before terminating training.
            max_num_epochs: Maximum number of epochs to run. If reached, we stop
                training even when the validation loss is still decreasing. Otherwise,
                we train until validation loss increases (see also `stop_after_epochs`).
            clip_max_norm: Value at which to clip the total gradient norm in order to
                prevent exploding gradients. Use None for no clipping.
            calibration_kernel: A function to calibrate the loss with respect
                to the simulations `x` (optional). See Lueckmann, Gonçalves et al.,
                NeurIPS 2017. Takes a batch of simulations and returns one weight per
                simulation, shape `(batch_dim,)`. If `None`, no calibration is used.
            ema_loss_decay: Loss decay strength for exponential moving average of
                training and validation losses. Early stopping and the choice of
                the best weights use the averaged validation loss.
            validation_times: Diffusion times at which to evaluate the validation loss
                to reduce variance of validation loss.
            validation_times_nugget: As both diffusion and flow matching losses often
                have high variance losses at the end, we add a small nugget to compute
                the validation loss. Default is 0.05 i.e. t_min + 0.05 or t_max - 0.5.
            resume_training: Can be used in case training time is limited, e.g. on a
                cluster. If `True`, the split between train and validation set, the
                optimizer, the number of epochs, and the best validation log-prob will
                be restored from the last time `.train()` was called.
            force_first_round_loss: If `True`, train with maximum likelihood,
                i.e., potentially ignoring the correction for using a proposal
                distribution different from the prior.
            discard_prior_samples: Whether to discard samples simulated in round 1, i.e.
                from the prior. Training may be sped up by ignoring such less targeted
                samples.
            retrain_from_scratch: Whether to retrain the conditional density
                estimator for the posterior from scratch each round.
            show_train_summary: Whether to print the number of epochs and validation
                loss after the training.
            dataloader_kwargs: Additional or updated kwargs to be passed to the training
                and validation dataloaders (like, e.g., a collate_fn)

        Returns:
            Vector field estimator that approximates the posterior.
        """

        train_config = TrainConfig(
            max_num_epochs=max_num_epochs,
            stop_after_epochs=stop_after_epochs,
            learning_rate=learning_rate,
            resume_training=resume_training,
            show_train_summary=show_train_summary,
            training_batch_size=training_batch_size,
            retrain_from_scratch=retrain_from_scratch,
            validation_fraction=validation_fraction,
            clip_max_norm=clip_max_norm,
        )

        # Calibration kernels proposed in Lueckmann, Gonçalves et al., 2017.
        if calibration_kernel is None:

            def default_calibration_kernel(x):
                return ones([len(x)], device=self._device)

            calibration_kernel = default_calibration_kernel

        start_idx = self._get_start_index(
            context=StartIndexContext(
                discard_prior_samples=discard_prior_samples,
                force_first_round_loss=force_first_round_loss,
                resume_training=train_config.resume_training,
            )
        )

        # Set the proposal to the last proposal that was passed by the user. For
        # atomic SNPE, it does not matter what the proposal is. For non-atomic
        # SNPE, we only use the latest data that was passed, i.e. the one from the
        # last proposal.
        proposal = self._proposal_roundwise[-1]

        train_loader, val_loader = self.get_dataloaders(
            start_idx,
            train_config.training_batch_size,
            train_config.validation_fraction,
            train_config.resume_training,
            dataloader_kwargs=dataloader_kwargs,
        )

        self._initialize_neural_network(
            retrain_from_scratch=train_config.retrain_from_scratch,
            start_idx=start_idx,
        )
        if self._neural_net is None:
            raise AttributeError("Initialize self._neural_net.")

        if isinstance(validation_times, int):
            # Use nugget to offset from boundaries for numerical stability
            validation_times = self._neural_net.solve_schedule(
                validation_times,
                t_min=self._neural_net.t_min + validation_times_nugget,
                t_max=self._neural_net.t_max - validation_times_nugget,
            )

        loss_args = LossArgsVF(
            proposal=proposal,
            calibration_kernel=calibration_kernel,
            force_first_round_loss=force_first_round_loss,
            times=validation_times,
        )

        summarization_kwargs = dict(ema_loss_decay=ema_loss_decay)

        return self._run_training_loop(
            train_loader=train_loader,
            val_loader=val_loader,
            train_config=train_config,
            loss_args=loss_args,
            summarization_kwargs=summarization_kwargs,
        )

    def _get_potential_function(
        self, prior: Distribution, estimator: ConditionalVectorFieldEstimator
    ) -> Tuple[VectorFieldBasedPotential, TorchTransform]:
        r"""Gets the potential function gradient for vector field estimators.

        Args:
            prior: The prior distribution.
            estimator: The neural network modelling the vector field.
        Returns:
            The potential function and a transformation that maps
            to unconstrained space.
        """
        potential_fn, theta_transform = vector_field_estimator_based_potential(
            estimator,
            prior,
        )
        return potential_fn, theta_transform

    def _loss_proposal_posterior(
        self,
        theta: Tensor,
        x: Tensor,
        masks: Tensor,
        proposal: Optional[Any],
    ) -> Tensor:
        cls_name = self.__class__.__name__
        raise NotImplementedError(f"Multi-round {cls_name} is not yet implemented.")

    def _loss(
        self,
        theta: Tensor,
        x: Tensor,
        prior_masks: Tensor,
        proposal: Optional[Any],
        calibration_kernel: Callable,
        times: Optional[Tensor] = None,
        force_first_round_loss: bool = False,
    ) -> Tensor:
        r"""Return loss from vector field estimator. Currently only single-round
        training is implemented, i.e., no proposal correction is applied for later
        rounds.

        The loss can be weighted with a calibration kernel.

        Args:
            theta: Parameter sets :math:`\theta`.
            x: Simulation outputs :math:`x`.
            masks: Prior masks. Ignored for now.
            proposal: Proposal distribution. Ignored for now.
            calibration_kernel: Calibration kernel.
            times: Times :math:`t`.
            force_first_round_loss: If `True`, ignore the correction for using a
                proposal distribution different from the prior. Since the
                correction is not implemented yet, `False` will raise an error
                on any round other than the first one.

        Returns:
            Calibration kernel-weighted loss implemented by the vector field estimator.
        """

        if times is not None:
            times = times.to(self._device)

        cls_name = self.__class__.__name__
        if self._round == 0 or force_first_round_loss:
            # First round loss.
            if self._neural_net is None:
                raise AttributeError("Initialize self._neural_net.")
            loss = self._neural_net.loss(theta, x, times=times)
        else:
            raise NotImplementedError(
                f"Multi-round {cls_name} with arbitrary proposals is not implemented"
            )

        assert_all_finite(loss, f"{cls_name} loss")
        return calibration_weights(calibration_kernel, x) * loss

    def _get_losses(self, batch: Sequence[Tensor], loss_args: LossArgs) -> Tensor:
        """
        Compute losses for a batch of data.

        Args:
            batch: A batch of data.
            loss_args: Additional keyword arguments passed to self._loss fn.

        Returns:
            A tensor containing the computed losses for each sample in the batch.
        """

        # Get batches on current device.
        theta_batch, x_batch, prior_masks_batch = (
            batch[0].to(self._device),
            batch[1].to(self._device),
            batch[2].to(self._device),
        )

        if not isinstance(loss_args, LossArgsVF):
            raise TypeError(
                "Expected type of loss_args to be LossArgsVF,"
                f" but got {type(loss_args)}"
            )

        validation_times = loss_args.times
        if validation_times is not None:
            # For validation loss, we evaluate at a fixed set of times to reduce
            # the variance in the validation loss, for improved convergence
            # checks. We evaluate the entire validation batch at all times, so
            # we repeat the batches here to match.
            (theta_batch, x_batch, prior_masks_batch), validation_times_rep = (
                self._repeat_for_validation_times(
                    (theta_batch, x_batch, prior_masks_batch), validation_times
                )
            )
            loss_args = replace(loss_args, times=validation_times_rep)

        losses = self._loss(
            theta=theta_batch,
            x=x_batch,
            prior_masks=prior_masks_batch,
            **loss_args_to_kwargs(loss_args),
        )

        if validation_times is not None:
            losses = self._mean_over_validation_times(losses, validation_times)

        return losses

    def _get_start_index(self, context: StartIndexContext) -> int:
        """
        Determine the starting index for training based on previous rounds.

        Args:
            context: StartIndexContext dataclass values used to determine the starting
                index of the training set.
        Returns:
            The method will return 1 to skip samples from round 0; otherwise,
            it returns 0.
        """

        # Load data from most recent round.
        self._round = max(self._data_round_index)

        if (
            self._round == 0
            and self._neural_net is not None
            and not (context.force_first_round_loss or context.resume_training)
        ):
            raise ValueError(
                "This network has already been trained. To continue training on the "
                "same simulations, call `.train(resume_training=True)`. If you "
                "appended simulations from the prior, call "
                "`.train(force_first_round_loss=True)`. If they were not drawn from "
                "the prior, this trainer cannot use them yet (multi-round training is "
                "not implemented): `force_first_round_loss=True` would give the "
                "proposal posterior, which is usually narrower than the true one."
            )

        # Starting index for the training set (1 = discard round-0 samples).
        start_idx = int(context.discard_prior_samples and self._round > 0)

        return start_idx

    def _initialize_neural_network(
        self,
        retrain_from_scratch: bool,
        start_idx: int,
    ) -> None:
        """
        Initialize the neural network if it is None or retraining from scratch.

        Args:
            retrain_from_scratch: Whether to retrain the conditional density
                estimator for the posterior from scratch each round.
            start_idx: The index of the first round to retrieve simulation data from.
        """

        # First round or if retraining from scratch:
        # Call the `self._build_neural_net` with the rounds' thetas and xs as
        # arguments, which will build the neural network.
        if self._neural_net is None or retrain_from_scratch:
            # Get theta,x to initialize NN
            theta, x, _ = self.get_simulations(starting_round=start_idx)
            # Use only training data for building the neural net (z-scoring transforms)

            assert self._build_neural_net is not None
            self._neural_net = self._build_neural_net(
                theta[self.train_indices].to("cpu"),
                x[self.train_indices].to("cpu"),
            )

            test_posterior_net_for_multi_d_x(
                self._neural_net,
                theta.to("cpu"),
                x.to("cpu"),
            )

            del theta, x


class MaskedVectorFieldTrainer(
    _VectorFieldTrainingMixin,
    MaskedNeuralInference[MaskedConditionalVectorFieldEstimator],
):
    _ALLOWED_CONFIG_TYPE: ClassVar[type[SimformerConfigBase]] = SimformerConfigBase
    """Config family this trainer accepts, narrowed by each subclass."""

    def __init__(
        self,
        vf_estimator: Union[
            SimformerConfigBase,
            MaskedConditionalEstimatorBuilder[MaskedConditionalVectorFieldEstimator],
        ],
        posterior_latent_idx: Optional[list | Tensor] = None,
        posterior_observed_idx: Optional[list | Tensor] = None,
        prior: Optional[Distribution] = None,
        device: str = "cpu",
        logging_level: Optional[Union[int, str]] = None,
        *,
        summary_writer: None = None,
        tracker: Optional[Tracker] = None,
        show_progress_bars: bool = True,
    ):
        r"""Base class for masked vector field inference methods. It is
        used for (Score) Simformer and Flow Matching Simformer.

        NOTE: Masked Vector field inference does not support multi-round inference
        with flexible proposals yet.

        Args:
            vf_estimator: The masked vector field estimator: a Simformer config
                (e.g. `SimformerVEScoreConfig()`), or a function that receives the
                training `inputs` and returns a
                `MaskedConditionalVectorFieldEstimator`.
            posterior_latent_idx: Indices of the variables that are latent in the
                posterior, i.e., those that correspond to $\theta$.
            posterior_observed_idx: Indices of the variables that are observed in the
                posterior, i.e., those that correspond to $x$.
            prior: Optional distribution over the posterior latent variables. It is
                the default prior of `build_posterior` (rejection of samples outside
                its support, iid sampling). Training does not use it.
            device: Device to run the training on.
            logging_level: Deprecated, it has no effect and goes in sbi v0.29.0.
                Use `logging.getLogger("sbi").setLevel(...)` instead.
            summary_writer: Removed in sbi v0.28.0; passing it raises a `TypeError`.
                Use `tracker=TensorBoardTracker(summary_writer)` instead.
            tracker: Tracking adapter used to log training metrics. If None, a
                TensorBoard tracker is used with a default log directory.
            show_progress_bars: Whether to show progress bars during training.
        """

        super().__init__(
            posterior_latent_idx=posterior_latent_idx,
            posterior_observed_idx=posterior_observed_idx,
            prior=prior,
            device=device,
            logging_level=logging_level,
            summary_writer=summary_writer,
            tracker=tracker,
            show_progress_bars=show_progress_bars,
        )

        # The function building the network is attached to `_build_neural_net`. It
        # is called in the first round with the training inputs, which it uses for
        # shape inference and z-scoring.
        if isinstance(vf_estimator, str):
            raise TypeError(
                f"{type(self).__name__} does not take a string for `vf_estimator`. "
                f"Pass a {self._ALLOWED_CONFIG_TYPE.__name__}, e.g. "
                "`SimformerVEScoreConfig()` for `Simformer` or "
                "`SimformerFlowMatchingConfig()` for `FlowMatchingSimformer`."
            )
        check_estimator_arg(vf_estimator)
        if isinstance(vf_estimator, _PerModelConfigBase):
            if not isinstance(vf_estimator, self._ALLOWED_CONFIG_TYPE):
                raise TypeError(
                    f"{type(self).__name__} requires a "
                    f"{self._ALLOWED_CONFIG_TYPE.__name__}; got "
                    f"{type(vf_estimator).__name__}."
                )
            self._build_neural_net = vf_estimator.build
        else:
            self._build_neural_net = vf_estimator

        self._proposal_roundwise = []

    def append_simulations(
        self,
        inputs: Tensor,
        proposal: Optional[DirectPosterior] = None,
        exclude_invalid_x: Optional[bool] = None,
        data_device: Optional[str] = None,
    ) -> "MaskedVectorFieldTrainer":
        r"""Store parameters and simulation outputs to use them for later training.

        Data are stored as entries in lists for each type of variable (parameter/data).

        Stores inputs, invalid_inputs_masks (indicating entires which report NaN or Inf)
        and prior_masks (indicating if simulations are coming from the prior or not),
        and an index indicating which round the batch of simulations came from.

        Args:
            inputs: Simulation outputs.
            proposal: The distribution that the inputs were sampled from.
                Pass `None` if the parameters were sampled from the prior. Multi-round
                training is not yet implemented, so anything other than `None` will
                raise an error.
            exclude_invalid_x: Whether invalid simulations are discarded during
                training. More specifically, if `True` nan or inf entries will be
                forced to be latent (to be infered) in the condition_mask.
                For single-round training, it is fine to discard invalid
                simulations, but for multi-round sequential (atomic) training,
                discarding invalid simulations gives systematically wrong results. If
                `None`, it will be `True` in the first round and `False` in later
                rounds. Note that multi-round training is not yet implemented.
            data_device: Where to store the data, default is on the same device where
                the training is happening. If training a large dataset on a GPU with not
                much VRAM can set to 'cpu' to store data on system memory instead.

        Returns:
            MaskedVectorFieldTrainer object
                (returned so that this function is chainable).
        """

        inference_name = self.__class__.__name__
        assert proposal is None, (
            f"Multi-round {inference_name} is not yet implemented. "
            f"Please use single-round {inference_name}."
        )
        current_round = 0

        if exclude_invalid_x is None:
            exclude_invalid_x = current_round == 0

        if data_device is None:
            data_device = self._device

        self._check_same_data_device(self._inputs_roundwise, data_device)
        inputs = validate_inputs(
            inputs=inputs,
            data_device=data_device,
            training_device=self._device,
        )

        _, num_nans, num_infs = handle_invalid_x(inputs, exclude_invalid_x=False)

        # Check for problematic z-scoring
        warn_if_invalid_for_zscoring(inputs)

        # Warn the user if invalid inputs are found
        simformer_msg_on_invalid_x(
            num_nans,
            num_infs,
            exclude_invalid_x,
            algorithm=f"Single-round {inference_name}",
        )

        self._exclude_invalid_x = exclude_invalid_x
        self._data_round_index.append(current_round)
        prior_masks = mask_sims_from_prior(int(current_round > 0), inputs.size(0))

        self._inputs_roundwise.append(inputs)
        self._prior_masks.append(prior_masks)

        self._proposal_roundwise.append(proposal)

        return self

    def train(
        self,
        training_batch_size: int = 200,
        learning_rate: float = 5e-4,
        validation_fraction: float = 0.1,
        stop_after_epochs: int = 40,
        max_num_epochs: int = 2**31 - 1,
        clip_max_norm: Optional[float] = 5.0,
        calibration_kernel: Optional[Callable] = None,
        ema_loss_decay: float = 0.5,
        validation_times: Union[Tensor, int] = 10,
        validation_times_nugget: float = 0.05,
        resume_training: bool = False,
        force_first_round_loss: bool = False,
        discard_prior_samples: bool = False,
        retrain_from_scratch: bool = False,
        show_train_summary: bool = False,
        dataloader_kwargs: Optional[dict] = None,
    ) -> MaskedConditionalVectorFieldEstimator:
        r"""Returns a masked vector field estimator that approximates any conditional
        distribution through a continuous transformation from the base
        noise distribution to the target.

        NOTE: This method is common for both score-based Simformer and flow
        matching Simformer.

        The denoising score matching loss has a high
        variance, which makes it more difficult to detect convergence. To reduce this
        variance, we evaluate the validation loss at a fixed set of times. We also use
        the exponential moving average of the training and validation losses, as opposed
        to the other `trainer` classes, which track the loss directly.

        Args:
            training_batch_size: Training batch size.
            learning_rate: Learning rate for Adam optimizer.
            validation_fraction: The fraction of data to use for validation.
            stop_after_epochs: The number of epochs to wait for improvement on the
                validation set before terminating training.
            max_num_epochs: Maximum number of epochs to run. If reached, we stop
                training even when the validation loss is still decreasing. Otherwise,
                we train until validation loss increases (see also `stop_after_epochs`).
            clip_max_norm: Value at which to clip the total gradient norm in order to
                prevent exploding gradients. Use None for no clipping.
            calibration_kernel: A function to calibrate the loss with respect
                to the simulations `x` (optional). See Lueckmann, Gonçalves et al.,
                NeurIPS 2017. Takes a batch of simulations and returns one weight per
                simulation, shape `(batch_dim,)`. If `None`, no calibration is used.
            ema_loss_decay: Loss decay strength for exponential moving average of
                training and validation losses. Early stopping and the choice of
                the best weights use the averaged validation loss.
            validation_times: Diffusion times at which to evaluate the validation loss
                to reduce variance of validation loss.
            validation_times_nugget: As both diffusion and flow matching losses often
                have high variance losses at the end, we add a small nugget to compute
                the validation loss. Default is 0.05 i.e. t_min + 0.05 or t_max - 0.5.
            resume_training: Can be used in case training time is limited, e.g. on a
                cluster. If `True`, the split between train and validation set, the
                optimizer, the number of epochs, and the best validation log-prob will
                be restored from the last time `.train()` was called.
            force_first_round_loss: If `True`, train with maximum likelihood,
                i.e., potentially ignoring the correction for using a proposal
                distribution different from the prior.
            discard_prior_samples: Whether to discard samples simulated in round 1, i.e.
                from the prior. Training may be sped up by ignoring such less targeted
                samples.
            retrain_from_scratch: Whether to retrain the conditional density
                estimator for the posterior from scratch each round.
            show_train_summary: Whether to print the number of epochs and validation
                loss after the training.
            dataloader_kwargs: Additional or updated kwargs to be passed to the training
                and validation dataloaders (like, e.g., a collate_fn)

        Returns:
            Masked vector field estimator that approximates the posterior.
        """
        # Load data from most recent round.
        self._round = max(self._data_round_index)

        train_config = TrainConfig(
            max_num_epochs=max_num_epochs,
            stop_after_epochs=stop_after_epochs,
            learning_rate=learning_rate,
            resume_training=resume_training,
            show_train_summary=show_train_summary,
            training_batch_size=training_batch_size,
            retrain_from_scratch=retrain_from_scratch,
            validation_fraction=validation_fraction,
            clip_max_norm=clip_max_norm,
        )

        # Calibration kernels proposed in Lueckmann, Gonçalves et al., 2017.
        if calibration_kernel is None:

            def default_calibration_kernel(x):
                return ones([len(x)], device=self._device)

            calibration_kernel = default_calibration_kernel

        start_idx = self._get_start_index(
            context=StartIndexContext(
                discard_prior_samples=discard_prior_samples,
                force_first_round_loss=force_first_round_loss,
                resume_training=train_config.resume_training,
            )
        )

        # Set the proposal to the last proposal that was passed by the user. For
        # atomic SNPE, it does not matter what the proposal is. For non-atomic
        # SNPE, we only use the latest data that was passed, i.e. the one from the
        # last proposal.
        proposal = self._proposal_roundwise[-1]

        train_loader, val_loader = self.get_dataloaders(
            start_idx,
            train_config.training_batch_size,
            train_config.validation_fraction,
            train_config.resume_training,
            dataloader_kwargs=dataloader_kwargs,
        )

        self._initialize_neural_network(
            retrain_from_scratch=train_config.retrain_from_scratch,
            start_idx=start_idx,
        )
        if self._neural_net is None:
            raise AttributeError("Initialize self._neural_net.")

        if isinstance(validation_times, int):
            validation_times = self._neural_net.solve_schedule(
                validation_times,
                t_min=self._neural_net.t_min + validation_times_nugget,
                t_max=self._neural_net.t_max - validation_times_nugget,
            )

        loss_args = LossArgsVF(
            proposal=proposal,
            calibration_kernel=calibration_kernel,
            force_first_round_loss=force_first_round_loss,
            times=validation_times,
        )

        summarization_kwargs = dict(ema_loss_decay=ema_loss_decay)

        return self._run_training_loop(
            train_loader=train_loader,
            val_loader=val_loader,
            train_config=train_config,
            loss_args=loss_args,
            summarization_kwargs=summarization_kwargs,
        )

    def build_posterior(
        self,
        vector_field_estimator: Optional[MaskedConditionalVectorFieldEstimator] = None,
        edge_mask: Optional[Tensor] = None,
        prior: Optional[Distribution] = None,
        sample_with: Optional[Literal['ode', 'sde']] = None,
        posterior_parameters: Optional[VectorFieldPosteriorParameters] = None,
    ) -> NeuralPosterior:
        r"""Build posterior from the masked vector field estimator given
        the latent and observed indexes passed at init time (or updated
        later)

        Args:
            edge_mask: A boolean mask defining the adjacency matrix of the directed
                acyclic graph (DAG) representing dependencies among variables.
                Expected shape: `(num_variables, num_variables)`, used for all samples.

                - `True` (or `1`): variable `i` depends on variable `j`, i.e., node `i`
                  attends to node `j` (`edge_mask[i, j]`). For a DAG edge `j -> i`,
                  set `edge_mask[i, j] = True`. Self-edges are always added.
                - `False` (or `0`): No edge exists between these variables.
                - if `None`, the edge mask generator used in training is evaluated at
                  the condition mask; by default this is full attention.

            vector_field_estimator: The trained masked vector field estimator to
                use. If `None`, the network trained last is used.
            prior: Distribution over the latent variables. It is used to reject
                samples outside its support and by the iid sampling methods; the
                learned conditional does not depend on it. Defaults to the prior
                passed at initialization.
            sample_with: Method to use for sampling, 'sde' or 'ode'. The 'sde'
                method integrates the reverse-time SDE, while the 'ode' method
                solves the probability flow ODE with a numerical ODE solver.
                Defaults to 'sde' for `Simformer` and to 'ode' for
                `FlowMatchingSimformer`, as for NPSE and FMPE.
            posterior_parameters: Additional parameters passed to
                `VectorFieldPosterior`.
        Returns:
            Posterior $p(\theta|x)$  with `.sample()` and `.log_prob()` methods.
        """

        # Indexes for condition were provided at init
        condition_mask = self._generate_posterior_condition_mask()

        return self.build_conditional(
            condition_mask=condition_mask,
            edge_mask=edge_mask,
            vector_field_estimator=vector_field_estimator,
            prior=self._prior if prior is None else prior,
            sample_with=sample_with,
            conditional_parameters=posterior_parameters,
        )

    def build_likelihood(
        self,
        vector_field_estimator: Optional[MaskedConditionalVectorFieldEstimator] = None,
        edge_mask: Optional[Tensor] = None,
        prior: Optional[Distribution] = None,
        sample_with: Optional[Literal['ode', 'sde']] = None,
        likelihood_parameters: Optional[VectorFieldPosteriorParameters] = None,
    ) -> NeuralPosterior:
        r"""Build likelihood from the masked vector field estimator given
        the latent and observed indexes passed at init time (or updated
        later).

        This method simply consists in calling build_posterior on the negative
        of the condition masked generated from the latent and observed indexes.

        Args:
            edge_mask: A boolean mask defining the adjacency matrix of the directed
                acyclic graph (DAG) representing dependencies among variables.
                Expected shape: `(num_variables, num_variables)`, used for all samples.

                - `True` (or `1`): variable `i` depends on variable `j`, i.e., node `i`
                  attends to node `j` (`edge_mask[i, j]`). For a DAG edge `j -> i`,
                  set `edge_mask[i, j] = True`. Self-edges are always added.
                - `False` (or `0`): No edge exists between these variables.
                - if `None`, the edge mask generator used in training is evaluated at
                  the condition mask; by default this is full attention.

            vector_field_estimator: The trained masked vector field estimator to
                use. If `None`, the network trained last is used.
            prior: Distribution over the latent variables of the likelihood, i.e.,
                over $x$. It is used to reject samples outside its support and by the
                iid sampling methods; the learned conditional does not depend on it.
                The prior passed at initialization is over $\theta$ and is not used.
            sample_with: Method to use for sampling, 'sde' or 'ode'. The 'sde'
                method integrates the reverse-time SDE, while the 'ode' method
                solves the probability flow ODE with a numerical ODE solver.
                Defaults to 'sde' for `Simformer` and to 'ode' for
                `FlowMatchingSimformer`, as for NPSE and FMPE.
            likelihood_parameters: Additional parameters passed to
                `VectorFieldPosterior`.
        Returns:
            Likelihood $p(x|\theta)$  with `.sample()` and `.log_prob()` methods.
        """

        # Indexes for condition were provided at init
        condition_mask = ~self._generate_posterior_condition_mask()

        return self.build_conditional(
            condition_mask=condition_mask,
            edge_mask=edge_mask,
            vector_field_estimator=vector_field_estimator,
            prior=prior,
            sample_with=sample_with,
            conditional_parameters=likelihood_parameters,
        )

    def _get_potential_function(
        self, prior: Distribution, estimator: MaskedConditionalVectorFieldEstimator
    ) -> Tuple[VectorFieldBasedPotential, TorchTransform]:
        r"""Gets the potential function gradient for vector field estimators.

        Args:
            prior: The prior distribution.
            estimator: The neural network modelling the vector field.
        Returns:
            The potential function and a transformation that maps
            to unconstrained space.
        """

        raise NotImplementedError(
            "This method is not implemented for "
            "MaskedVectorFieldTrainer. The trainer is designed for score-based "
            "and flow-matching models which use ODE/SDE-based sampling, and "
            "therefore do not require a potential function for "
            "gradient-based MCMC methods like HMC yet. Please avoid this."
        )

    def _loss(
        self,
        inputs: Tensor,
        condition_masks: Tensor,
        edge_masks: Optional[Tensor],
        prior_masks: Tensor,
        proposal: Optional[Any],
        calibration_kernel: Callable,
        times: Optional[Tensor] = None,
        force_first_round_loss: bool = False,
        loss_mask: Optional[Tensor] = None,
    ) -> Tensor:
        if times is not None:
            times = times.to(self._device)

        cls_name = self.__class__.__name__
        if self._round == 0 or force_first_round_loss:
            # First round loss.
            del prior_masks, proposal  # Not used
            if self._neural_net is None:
                raise AttributeError("Initialize self._neural_net.")
            loss = self._neural_net.loss(
                inputs, condition_masks, edge_masks, times=times, loss_mask=loss_mask
            )
        else:
            raise NotImplementedError(
                f"Multi-round {cls_name} with arbitrary proposals is not implemented"
            )

        assert_all_finite(loss, f"{cls_name} loss")
        return calibration_weights(calibration_kernel, inputs) * loss

    def _get_losses(self, batch: Sequence[Tensor], loss_args: LossArgs) -> Tensor:
        """
        Compute losses for a batch of data.

        Args:
            batch: A batch of data.
            loss_args: Additional keyword arguments passed to self._loss fn.

        Returns:
            A tensor containing the computed losses for each sample in the batch.
        """

        # Get batches on current device.
        inputs_batch, prior_masks_batch = (
            batch[0].to(self._device),
            batch[1].to(self._device),
        )

        if not isinstance(loss_args, LossArgsVF):
            raise TypeError(
                "Expected type of loss_args to be LossArgsVF,"
                f" but got {type(loss_args)}"
            )

        batch_size, num_nodes = inputs_batch.shape[0], inputs_batch.shape[1]
        condition_masks_batch = _batch_mask(
            self._condition_mask_generator(inputs_batch),
            (batch_size, num_nodes),
            "condition mask",
        ).to(self._device)

        # Differently from other sbi methods, we can still allow invalid values
        # Invalid (NaN/Inf) entries are made latent and excluded from the loss.
        inputs_batch, condition_masks_batch, valid_batch = (
            handle_invalid_inputs_for_simformer(
                inputs_batch,
                condition_masks_batch,
                exclude_invalid_x=self._exclude_invalid_x,
            )
        )

        assert condition_masks_batch is not None

        edge_masks_batch = self._edge_mask_generator(condition_masks_batch)
        if edge_masks_batch is not None:
            # A single `(T, T)` edge mask is kept as is rather than expanded per
            # sample: the network applies it to the whole batch without having to
            # check (on the host, i.e. with a device sync) that all masks agree.
            edge_masks_batch = _batch_mask(
                edge_masks_batch,
                (batch_size, num_nodes, num_nodes),
                "edge mask",
                keep_shared=True,
            ).to(self._device)

        validation_times = loss_args.times
        if validation_times is not None:
            # For validation loss, we evaluate at a fixed set of times to reduce
            # the variance in the validation loss, for improved convergence
            # checks. We evaluate the entire validation batch at all times, so
            # we repeat the batches here to match. A shared `(T, T)` edge mask
            # applies to every sample and needs no repeating.
            shared_edge_mask = edge_masks_batch is None or edge_masks_batch.dim() == 2
            repeated, validation_times_rep = self._repeat_for_validation_times(
                (
                    inputs_batch,
                    condition_masks_batch,
                    None if shared_edge_mask else edge_masks_batch,
                    prior_masks_batch,
                    valid_batch,
                ),
                validation_times,
            )
            (
                inputs_batch,
                condition_masks_batch,
                repeated_edge_masks,
                prior_masks_batch,
                valid_batch,
            ) = repeated
            if not shared_edge_mask:
                edge_masks_batch = repeated_edge_masks
            loss_args = replace(loss_args, times=validation_times_rep)

        losses = self._loss(
            inputs=inputs_batch,
            condition_masks=condition_masks_batch,
            edge_masks=edge_masks_batch,
            prior_masks=prior_masks_batch,
            loss_mask=valid_batch,
            **loss_args_to_kwargs(loss_args),
        )

        if validation_times is not None:
            losses = self._mean_over_validation_times(losses, validation_times)

        return losses

    def _get_start_index(self, context: StartIndexContext) -> int:
        """Starting index of the training set; only single-round is supported.

        Args:
            context: StartIndexContext dataclass values used to determine the starting
                index of the training set.

        Returns:
            0, as there is only one round.
        """
        self._round = max(self._data_round_index)

        if self._neural_net is not None and not (
            context.force_first_round_loss or context.resume_training
        ):
            raise ValueError(
                "This network has already been trained. To train on appended "
                "simulations, call `.train(force_first_round_loss=True)`. To continue "
                "training on the same simulations, call "
                "`.train(resume_training=True)`. Or create a new trainer."
            )
        return 0

    def _initialize_neural_network(
        self,
        retrain_from_scratch: bool,
        start_idx: int,
    ) -> None:
        """
        Initialize the neural network if it is None or retraining from scratch.

        Args:
            retrain_from_scratch: Whether to retrain the conditional density
                estimator for the posterior from scratch each round.
            start_idx: The index of the first round to retrieve simulation data from.
        """

        # First round or if retraining from scratch:
        # Call the `self._build_neural_net` with the rounds' thetas and xs as
        # arguments, which will build the neural network.
        if self._neural_net is None or retrain_from_scratch:
            # Get theta,x to initialize NN
            inputs, _ = self.get_simulations(starting_round=start_idx)
            # Use only training data for building the neural net (z-scoring transforms)

            self._neural_net = self._build_neural_net(
                inputs[self.train_indices].to("cpu"),
            )

            del inputs


def _batch_mask(
    mask: Optional[Tensor],
    batch_shape: Tuple[int, ...],
    name: str,
    keep_shared: bool = False,
) -> Tensor:
    """Expand a mask from a mask generator to a batch and check its shape.

    Args:
        mask: Batched mask of shape `batch_shape`, or one mask of shape
            `batch_shape[1:]` that is used for the whole batch.
        batch_shape: Expected shape `(batch_size, *mask_shape)`.
        name: Name of the mask, used in error messages.
        keep_shared: Whether to return a single mask of shape `batch_shape[1:]`
            unchanged instead of expanding it to `batch_shape`.

    Returns:
        Boolean mask of shape `batch_shape`, or of shape `batch_shape[1:]` if
        `keep_shared` is set and a single mask was given.
    """
    if mask is None:
        raise ValueError(
            f"The {name} generator returned None. Please fix your generator."
        )
    mask = torch.as_tensor(mask).bool()
    if tuple(mask.shape) == tuple(batch_shape[1:]):
        if keep_shared:
            return mask
        mask = mask.expand(*batch_shape)
    if tuple(mask.shape) != tuple(batch_shape):
        raise ValueError(
            f"The {name} generator must return a mask of shape "
            f"{tuple(batch_shape[1:])} or {tuple(batch_shape)}, but returned shape "
            f"{tuple(mask.shape)}."
        )
    return mask
