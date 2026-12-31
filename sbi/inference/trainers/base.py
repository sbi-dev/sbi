# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import time
import warnings
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Dict,
    Generic,
    List,
    Literal,
    Optional,
    Self,
    Sequence,
    Tuple,
    Union,
)
from warnings import warn

import torch
from torch import Tensor, nn
from torch.distributions import Distribution
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.optim.adam import Adam
from torch.utils import data
from torch.utils.data.sampler import SubsetRandomSampler
from torch.utils.tensorboard.writer import SummaryWriter

if TYPE_CHECKING:
    from sbi.neural_nets.net_builders.estimator_configs import (
        _PerModelConfigBase,
    )

from sbi.inference.posteriors.base_posterior import NeuralPosterior
from sbi.inference.posteriors.direct_posterior import DirectPosterior
from sbi.inference.posteriors.importance_posterior import ImportanceSamplingPosterior
from sbi.inference.posteriors.mcmc_posterior import MCMCPosterior
from sbi.inference.posteriors.posterior_parameters import (
    DirectPosteriorParameters,
    FilteredDirectPosteriorParameters,
    ImportanceSamplingPosteriorParameters,
    MCMCPosteriorParameters,
    PosteriorParameters,
    RejectionPosteriorParameters,
    VIPosteriorParameters,
    VectorFieldPosteriorParameters,
)
from sbi.inference.posteriors.rejection_posterior import RejectionPosterior
from sbi.inference.posteriors.vector_field_posterior import VectorFieldPosterior
from sbi.inference.posteriors.vi_posterior import VIPosterior
from sbi.inference.potentials.base_potential import BasePotential
from sbi.inference.trainers._contracts import LossArgs, TrainConfig
from sbi.neural_nets.estimators.base import (
    BaseConditionalEstimatorType,
    ConditionalDensityEstimator,
    ConditionalEstimator,
    ConditionalEstimatorType,
    ConditionalVectorFieldEstimator,
    MaskedConditionalEstimator,
    MaskedConditionalEstimatorType,
    MaskedConditionalVectorFieldEstimator,
)
from sbi.sbi_types import TorchTransform, Tracker
from sbi.utils import (
    check_prior,
    get_log_root,
    handle_invalid_x,
    mask_sims_from_prior,
    nle_nre_apt_msg_on_invalid_x,
    validate_theta_and_x,
    warn_if_invalid_for_zscoring,
)
from sbi.utils.pbar import end_progress_line, print_progress
from sbi.utils.removed_names import RENAMED_METHODS
from sbi.utils.sbiutils import (
    ImproperEmpirical,
    _split_train_validation,
    _stacklevel_to_caller,
    get_simulations_since_round,
    load_with_version,
    nan_tolerant_input_net,
    save_with_version,
)
from sbi.utils.simulation_utils import simulate_for_sbi
from sbi.utils.torchutils import (
    BatchedTensorDataset,
    canonical_device,
    check_if_prior_on_device,
    copy_state_dict,
    disable_unsafe_fused_adam,
    infer_module_device,
    process_device,
)
from sbi.utils.tracking import TensorBoardTracker
from sbi.utils.user_input_checks import (
    check_sbi_inputs,
    process_prior,
    process_simulator,
    reject_scalar_prior,
)
from sbi.utils.user_input_checks_utils import move_distribution_to_device


def infer(
    simulator: Callable,
    prior: Distribution,
    method: str,
    num_simulations: int,
    num_workers: int = 1,
    init_kwargs: Optional[Dict] = None,
    train_kwargs: Optional[Dict] = None,
    build_posterior_kwargs: Optional[Dict] = None,
) -> NeuralPosterior:
    r"""Runs simulation-based inference and returns the posterior.

    This function provides a simple interface to run sbi. Inference is run for a single
    round and hence the returned posterior $p(\theta|x)$ can be sampled and evaluated
    for any $x$ (i.e. it is amortized).

    The scope of this function is limited to the most essential features of sbi. For
    more flexibility (e.g. multi-round inference, different density estimators) please
    use the flexible interface described here:
    https://sbi.readthedocs.io/en/latest/advanced_tutorials/02_multiround_inference.html

    Args:
        simulator: A function that takes parameters $\theta$ and maps them to
            simulations, or observations, `x`, $\mathrm{sim}(\theta)\to x$. Any
            regular Python callable (i.e. function or class with `__call__` method)
            can be used.
        prior: A probability distribution that expresses prior knowledge about the
            parameters, e.g. which ranges are meaningful for them. Any
            object with `.log_prob()`and `.sample()` (for example, a PyTorch
            distribution) can be used.
        method: What inference method to use, case-insensitively: any neural
            trainer `sbi.inference` exports, for example 'npe', 'nle', 'nre',
            'npe_a', 'fmpe', 'npse' or 'simformer'. For the Simformer, `theta`
            and `x` are concatenated into one joint input (theta first). The ABC
            methods are not supported, because they take the simulator at
            construction; call `MCABC`/`SMCABC` directly.
        num_simulations: Number of simulation calls. More simulations means a longer
            runtime, but a better posterior estimate.
        num_workers: Number of parallel workers to use for simulations.
        init_kwargs: Additional keyword arguments for the inference method
            which are passed to `__init__`.
        train_kwargs: Additional keyword arguments for training the density estimator.
        build_posterior_kwargs: Additional keyword arguments for `build_posterior`.

    Returns: Posterior over parameters conditional on observations (amortized).
    """

    # Moved here to avoid circular imports at initialization.
    import sbi.inference  # noqa: R0401

    name = method.upper()
    renamed = RENAMED_METHODS.get(name)
    resolved = renamed if renamed is not None else name

    # Before the removal error: advising a spelling `infer` cannot run either would
    # only send the user around the loop again.
    if resolved in sbi.inference._abc_family:
        raise ValueError(
            f"`infer` does not support '{method}'. It trains a neural network on "
            "simulations it draws itself, while the ABC methods take the simulator "
            f"at construction and have no training step. Use {resolved} directly. "
            f"Its `__call__` docstring shows an example."
        )

    if renamed is not None:
        raise ValueError(
            f"method='{method}' was removed from sbi. "
            f"Use method='{renamed.lower()}' instead."
        )

    # Exported names are mixed case (e.g. `Simformer`), so match case-insensitively.
    exported = {
        exported_name.upper(): exported_name for exported_name in sbi.inference.__all__
    }
    try:
        method_fun: Callable = getattr(sbi.inference, exported.get(resolved, resolved))
    except AttributeError as err:
        raise NameError(
            f"Method '{method}' not available. `method` must name a neural trainer "
            "exported by `sbi.inference`, for example 'npe', 'nle', 'nre', 'npe_a', "
            "'fmpe' or 'npse'."
        ) from err

    if (
        init_kwargs is not None
        or build_posterior_kwargs is not None
        or train_kwargs is not None
    ):
        warn(
            "We discourage the use of the simple interface in more complicated "
            "settings. Have a look into the flexible interface, e.g. in our tutorial "
            "(https://sbi.readthedocs.io/en/latest/tutorials/00_getting_started.html).",
            stacklevel=2,
        )
    # Set variables to empty dicts to be able to pass them
    # to the functions later on (if necessary).
    if build_posterior_kwargs is None:
        build_posterior_kwargs = {}
    if train_kwargs is None:
        train_kwargs = {}
    if init_kwargs is None:
        init_kwargs = {}

    prior, _, prior_returns_numpy = process_prior(prior)
    simulator = process_simulator(simulator, prior, prior_returns_numpy)
    check_sbi_inputs(simulator, prior)

    theta, x = simulate_for_sbi(
        simulator=simulator,
        proposal=prior,
        num_simulations=num_simulations,
        num_workers=num_workers,
    )
    if isinstance(method_fun, type) and issubclass(method_fun, MaskedNeuralInference):
        # Masked trainers learn the joint of all variables: theta first, then x.
        if theta.dim() != 2 or x.dim() != 2:
            raise ValueError(
                f"`infer` with method='{method}' needs one-dimensional parameters "
                f"and simulator outputs, but got theta of shape "
                f"{tuple(theta.shape[1:])} and x of shape {tuple(x.shape[1:])} per "
                f"simulation. Flatten them, or use {method_fun.__name__} directly "
                "with joint inputs of shape (batch, num_variables, num_features)."
            )
        num_theta, num_x = theta.shape[1], x.shape[1]
        init_kwargs = {
            "posterior_latent_idx": list(range(num_theta)),
            "posterior_observed_idx": list(range(num_theta, num_theta + num_x)),
            **init_kwargs,
        }
        inference = method_fun(prior=prior, **init_kwargs)
        _ = inference.append_simulations(torch.cat([theta, x], dim=1)).train(
            **train_kwargs
        )
    else:
        inference = method_fun(prior=prior, **init_kwargs)
        _ = inference.append_simulations(theta, x).train(**train_kwargs)
    posterior = inference.build_posterior(**build_posterior_kwargs)

    return posterior


# Posteriors that sample the estimator itself, so the improper prior suffices.
_PARAMETERS_ACCEPTING_IMPROPER_PRIOR = (
    DirectPosteriorParameters,
    FilteredDirectPosteriorParameters,
    VectorFieldPosteriorParameters,
)
_SAMPLER_NAMES = {
    MCMCPosteriorParameters: "MCMC",
    VIPosteriorParameters: "VI",
    RejectionPosteriorParameters: "rejection sampling",
    ImportanceSamplingPosteriorParameters: "importance sampling",
}


class BaseNeuralInference(ABC, Generic[BaseConditionalEstimatorType]):
    "Mixin for NeuralInference objects"

    _train_loss: float
    _val_loss: float
    _prior: Distribution
    _device: str
    _tracker: Tracker
    _summary: Dict[str, list]

    def __init__(
        self,
        prior: Optional[Distribution] = None,
        device: str = "cpu",
        logging_level: Optional[Union[int, str]] = None,
        *,
        summary_writer: None = None,
        tracker: Optional[Tracker] = None,
        show_progress_bars: bool = True,
    ):
        r"""Base class for inference methods.

        Args:
            prior: A probability distribution that expresses prior knowledge about the
                parameters, e.g. which ranges are meaningful for them. Must be a PyTorch
                distribution, see FAQ for details on how to use custom distributions.
            device: torch device on which to train the neural net and on which to
                perform all posterior operations, e.g. gpu or cpu.
            logging_level: Deprecated, it has no effect and goes in sbi v0.29.0.
                Use `logging.getLogger("sbi").setLevel(...)` instead.
            summary_writer: Removed in sbi v0.28.0; passing it raises a `TypeError`.
                Use `tracker=TensorBoardTracker(summary_writer)` instead.
            tracker: Tracking adapter used to log training metrics. If None, a
                TensorBoard tracker is used with a default log directory.
            show_progress_bars: Whether to show a progressbar during simulation and
                sampling.
        """

        self._device = process_device(device)
        check_prior(prior)
        check_if_prior_on_device(self._device, prior)
        self._prior = prior

        self._posterior = None
        self._neural_net = None

        self._show_progress_bars = show_progress_bars

        # Initialize roundwise prior_masks for storage of masks
        # indicating if simulations came from prior.
        self._prior_masks = []

        # Initialize list that indicates the round from which simulations were drawn.
        self._data_round_index = []

        self._round = 0
        self._val_loss = float("Inf")
        self._best_val_loss = float("Inf")
        self._best_model_state_dict = None
        self._epochs_since_last_improvement = 0

        if logging_level is not None:
            warn(
                "`logging_level` has no effect and will be removed in sbi v0.29.0. "
                "Set the level of sbi's loggers instead, e.g. "
                '`logging.getLogger("sbi").setLevel("INFO")`.',
                FutureWarning,
                stacklevel=_stacklevel_to_caller(),
            )
        if summary_writer is not None:
            raise TypeError(
                "`summary_writer` was removed in sbi v0.28.0. Pass "
                "`tracker=TensorBoardTracker(summary_writer)` instead, with "
                "`from sbi.utils.tracking import TensorBoardTracker`."
            )

        self._tracker = self._default_tracker() if tracker is None else tracker

        # Logging during training.
        self._summary = dict(
            epochs_trained=[],
            best_validation_loss=[],
            converged=[],
            validation_loss=[],
            training_loss=[],
            epoch_durations_sec=[],
        )

    def _nan_tolerant_x_embedding(self) -> Optional[nn.Module]:
        """Return the embedding net of `x` if it accepts NaN input, else None.

        For posterior estimators, whose condition is `x`. Before the net is built,
        the embedding net is read from the builder, which the `posterior_*_nn`
        factories and the estimator configs expose.
        """
        if self._neural_net is not None:
            net = getattr(self._neural_net, "embedding_net", None)
        else:
            net = getattr(self._build_neural_net, "condition_embedding_net", None)
        return nan_tolerant_input_net(net)

    @abstractmethod
    def append_simulations(
        self,
        *args,
        **kwargs,
    ) -> Self:
        "Abstract definition to append simulations"
        ...

    @staticmethod
    def _check_same_data_device(
        stored: list[Tensor], data_device: Union[str, torch.device]
    ) -> None:
        """Raise if `data_device` differs from the device of the batches stored.

        For trainers that always use every stored batch. The others may train on the
        latest rounds only, so `get_simulations()` checks the batches they use. Runs
        before the new batch moves to `data_device`, so a rejected batch is never
        copied.

        Args:
            stored: Batches stored by earlier `append_simulations()` calls.
            data_device: Where the next batch would be stored.

        Raises:
            ValueError: If the devices differ.
        """
        if stored and canonical_device(data_device) != canonical_device(
            stored[0].device
        ):
            raise ValueError(
                f"Earlier simulations are stored on {stored[0].device}, but these "
                f"would be stored on {data_device}. Pass the same `data_device` to "
                "every `append_simulations()` call."
            )

    @abstractmethod
    def get_simulations(
        self,
        *args,
        **kwargs,
    ) -> Tuple[Tensor, Tensor] | Tuple[Tensor, Tensor, Tensor]:
        "Abstract definition to get appended simulations"
        # TODO: this could be improved using TypeVarTuple from python >=3.11
        # where one can enforce child classes to take either the tuple of 2
        # (maskedNuerualInference) or tuple of 3 (NeuralInference)
        # at the moment any child can return both
        ...

    def _training_simulations(self, starting_round: int) -> Tuple[Tensor, ...]:
        """Return `get_simulations(starting_round)` for reading only.

        Subclasses can return the stored tensors, to not copy the dataset.
        """
        return self.get_simulations(starting_round)

    def get_dataloaders(
        self,
        starting_round: int = 0,
        training_batch_size: int = 200,
        validation_fraction: float = 0.1,
        resume_training: bool = False,
        dataloader_kwargs: Optional[dict] = None,
    ) -> Tuple[data.DataLoader, data.DataLoader]:
        r"""Return dataloaders for training and validation.

        The loaders read whole batches of the stored simulations. Do not change their
        `dataset` in place.

        Args:
            starting_round: The earliest round to return samples from (we start counting
                from zero).
            training_batch_size: training arg of inference methods.
            validation_fraction: The fraction of data to use for validation.
            resume_training: Whether the current call is resuming training so that no
                new training and validation indices into the dataset have to be created.
            dataloader_kwargs: Additional or updated kwargs to be passed to the training
                and validation dataloaders (like, e.g., a collate_fn).

        Returns:
            Tuple of dataloaders for training and validation.

        Raises:
            ValueError: If `resume_training` is True but the samples differ from those
                of the last call, or if the training or validation split is empty.
        """

        if "collate_fn" in (dataloader_kwargs or {}):
            # A user's `collate_fn` expects rows, and can change them in place.
            simulation_data = self.get_simulations(starting_round)
            dataset = data.TensorDataset(*simulation_data)
        else:
            simulation_data = self._training_simulations(starting_round)
            dataset = BatchedTensorDataset(*simulation_data)
            dataloader_kwargs = dict(dataloader_kwargs or {}, collate_fn=list)

        # Get total number of training examples.
        num_examples = simulation_data[0].size(0)

        if not resume_training:
            self.train_indices, self.val_indices = _split_train_validation(
                num_examples, validation_fraction, "append_simulations"
            )
            self._split_starting_round = starting_round
        else:
            # The saved split indexes the same rows only for the same starting round
            # and number of rows (objects pickled by an earlier sbi store no round).
            saved_rows = len(getattr(self, "train_indices", ())) + len(
                getattr(self, "val_indices", ())
            )
            saved_round = getattr(self, "_split_starting_round", starting_round)
            if saved_rows != num_examples or saved_round != starting_round:
                raise ValueError(
                    "`resume_training=True` continues training on the samples of the "
                    "last `train()` call, but there was no earlier call or the "
                    "samples changed, for example after appending simulations or "
                    "changing `discard_prior_samples`. Call `train()` without "
                    "`resume_training` to train on the current samples."
                )
        num_training_examples = len(self.train_indices)
        num_validation_examples = len(self.val_indices)

        # Create training and validation loaders using a subset sampler.
        # Intentionally use dicts to define the default dataloader args
        # Then, use dataloader_kwargs to override (or add to) any of these defaults
        # https://stackoverflow.com/questions/44784577/in-method-call-args-how-to-override-keyword-argument-of-unpacked-dict
        train_loader_kwargs = {
            "batch_size": min(training_batch_size, num_training_examples),
            "drop_last": True,
            "sampler": SubsetRandomSampler(self.train_indices.tolist()),
        }
        val_loader_kwargs = {
            "batch_size": min(training_batch_size, num_validation_examples),
            "shuffle": False,
            "drop_last": True,
            "sampler": SubsetRandomSampler(self.val_indices.tolist()),
        }
        if dataloader_kwargs is not None:
            train_loader_kwargs = dict(train_loader_kwargs, **dataloader_kwargs)
            val_loader_kwargs = dict(val_loader_kwargs, **dataloader_kwargs)

        train_loader = data.DataLoader(dataset, **train_loader_kwargs)
        val_loader = data.DataLoader(dataset, **val_loader_kwargs)

        return train_loader, val_loader

    @abstractmethod
    def _get_potential_function(
        self,
        prior: Distribution,
        estimator: ConditionalEstimator | MaskedConditionalEstimator,
    ) -> Tuple[BasePotential, TorchTransform]:
        """Abstract definition for subclass-specific potential creation"""
        ...

    @abstractmethod
    def train(
        self,
        training_batch_size: int = 200,
        learning_rate: float = 5e-4,
        validation_fraction: float = 0.1,
        stop_after_epochs: int = 20,
        max_num_epochs: Optional[int] = None,
        clip_max_norm: Optional[float] = 5.0,
        calibration_kernel: Optional[Callable] = None,
        exclude_invalid_x: bool = True,
        discard_prior_samples: bool = False,
        retrain_from_scratch: bool = False,
        show_train_summary: bool = False,
    ) -> NeuralPosterior:
        "Abstract definition for estimator training"
        ...

    def _resolve_prior(
        self,
        prior: Optional[Distribution],
        posterior_parameters: PosteriorParameters,
    ) -> Distribution:
        """Return the prior for the posterior: the passed one, else the stored one.

        Without a passed prior, NPE and the vector field methods fall back to the
        improper prior that `append_simulations()` stores, with a warning. Samplers
        that draw from the prior or evaluate it need a real one.

        Args:
            prior: Prior passed to `build_posterior()`, if any.
            posterior_parameters: Parameters of the posterior to build.

        Returns:
            The prior.

        Raises:
            ValueError: If there is no prior, or only the improper one and the
                sampler needs a real prior.
        """
        passed = prior is not None
        if passed:
            check_prior(prior)
        else:
            prior = self._prior

        improper_prior_works = isinstance(
            posterior_parameters, _PARAMETERS_ACCEPTING_IMPROPER_PRIOR
        )
        if prior is None or (
            isinstance(prior, ImproperEmpirical) and not improper_prior_works
        ):
            cls_name = self.__class__.__name__
            sampler = _SAMPLER_NAMES.get(type(posterior_parameters), "this posterior")
            problem = (
                f"The improper prior does not work for {sampler}."
                if passed
                else f"No prior was passed. {cls_name} needs one for {sampler}."
            )
            raise ValueError(
                f"{problem} Pass the prior you simulated from at initialization, "
                f"`{cls_name}(prior)`, or to `build_posterior(prior=prior)`."
            )
        if not passed and isinstance(prior, ImproperEmpirical):
            warnings.warn(
                "No prior was passed, so the posterior uses an improper prior that is "
                "flat and unbounded. Its samples are not restricted to the bounds of "
                "the prior you simulated from, and its log_prob is not corrected for "
                "leakage. That is fine for a prior whose support is all real numbers. "
                "Otherwise, pass the prior at initialization or to "
                "`build_posterior(prior=prior)`.",
                UserWarning,
                stacklevel=_stacklevel_to_caller(),
            )
        return prior

    def _resolve_estimator(
        self, estimator: Optional[ConditionalEstimator | MaskedConditionalEstimator]
    ) -> Tuple[ConditionalEstimator | MaskedConditionalEstimator, str]:
        """
        Resolves the estimator and determines its device.

        If no estimator is provided, the internal neural net (`self._neural_net`)
        is used and the device is taken from `self._device`. Otherwise, validates
        the passed estimator and infers its device.

        Args:
            estimator: Optional estimator to use.

        Returns:
            A tuple of (estimator, device).
        """

        if estimator is None:
            assert self._neural_net is not None, (
                "Provide an estimator or initialize self._neural_net."
            )
            estimator = self._neural_net
            # If internal net is used device is defined
            device = self._device
        else:
            if not isinstance(
                estimator, (ConditionalEstimator, MaskedConditionalEstimator)
            ):
                raise TypeError(
                    "estimator must be ConditionalEstimator,"
                    f" got {type(estimator).__name__}",
                )
            # Otherwise, infer it from the device of the net parameters.
            device = infer_module_device(estimator, "cpu")

        return estimator, device

    def _resolve_posterior_parameters(
        self,
        sample_with: Literal[
            "mcmc",
            "rejection",
            "vi",
            "importance",
            "direct",
            "sde",
            "ode",
            "filtered_direct",
        ],
        posterior_parameters: Optional[PosteriorParameters],
        **kwargs,
    ) -> PosteriorParameters:
        """
        Resolve posterior parameters based on the sampling strategy.

        If `posterior_parameters` is provided, it is returned directly.

        If `posterior_parameters` is not provided, this method extracts
        sampling-specific parameters from `kwargs` using predefined keys
        to instantiate the appropriate posterior parameters dataclass.

        Raises:
            NotImplementedError: If an unsupported `sample_with` method is provided.
            ValueError: If posterior_parameter and a configuration dictionary are passed
                together.

        Args:
            sample_with: The posterior sampling method to use.
            posterior_parameters: Optional preconstructed posterior parameter object.
            **kwargs: Additional parameters to construct the posterior parameters.

        Returns:
            A dataclass instance containing the resolved posterior
            parameters.
        """

        deprecated_params = self._resolve_deprecated_posterior_parameters(**kwargs)

        if posterior_parameters is not None:
            self._validate_no_duplicate_parameters(deprecated_params)
            self._validate_posterior_parameters_consistency(
                posterior_parameters, **kwargs
            )
        self._raise_deprecation_warning(deprecated_params, **kwargs)
        # An unset `vi_method` in the parameters takes the one passed directly.
        if (
            isinstance(posterior_parameters, VIPosteriorParameters)
            and posterior_parameters.vi_method is None
            and kwargs.get("vi_method") is not None
        ):
            posterior_parameters = replace(
                posterior_parameters, vi_method=kwargs["vi_method"]
            )
        if posterior_parameters is None:
            posterior_parameters = self._build_posterior_parameters(
                sample_with, **kwargs
            )

        return posterior_parameters

    def _build_posterior_parameters(
        self,
        sample_with: Literal[
            "mcmc",
            "rejection",
            "vi",
            "importance",
            "direct",
            "sde",
            "ode",
            "filtered_direct",
        ],
        **kwargs,
    ) -> PosteriorParameters:
        """
        Resolve parameters passed through kwargs and convert into a
        subclass of PosteriorParameters.

        Args:
            sample_with: The posterior sampling method to use.
            **kwargs: Additional parameters to construct the posterior parameters.
        Returns
            A dataclass instance containing the resolved posterior
            parameters.
        """

        if sample_with == "direct":
            params = kwargs.get("direct_sampling_parameters", {}) or {}
            posterior_parameters = DirectPosteriorParameters(**params)
        elif sample_with == "filtered_direct":
            params = kwargs.get("filtered_direct_sampling_parameters", {}) or {}
            posterior_parameters = FilteredDirectPosteriorParameters(**params)
        elif sample_with == "mcmc":
            params = kwargs.get("mcmc_parameters", {}) or {}
            method = kwargs.get("mcmc_method")
            posterior_parameters = MCMCPosteriorParameters(
                **params, **({} if method is None else {"method": method})
            )
        elif sample_with in ("ode", "sde"):
            params = kwargs.get("vectorfield_sampling_parameters", {}) or {}
            posterior_parameters = VectorFieldPosteriorParameters(**params)
        elif sample_with == "rejection":
            params = kwargs.get("rejection_sampling_parameters", {}) or {}
            posterior_parameters = RejectionPosteriorParameters(**params)
        elif sample_with == "vi":
            params = kwargs.get("vi_parameters", {}) or {}
            vi_method = kwargs.get("vi_method")
            posterior_parameters = VIPosteriorParameters(
                **params, **({} if vi_method is None else {"vi_method": vi_method})
            )
        elif sample_with == "importance":
            params = kwargs.get("importance_sampling_parameters", {}) or {}
            posterior_parameters = ImportanceSamplingPosteriorParameters(**params)
        else:
            raise NotImplementedError(
                f"Posterior parameter construction not implemented for '{sample_with}'"
            )

        return posterior_parameters

    def _resolve_deprecated_posterior_parameters(self, **kwargs) -> List[str]:
        """
        Identify deprecated posterior construction parameters
        provided to the method.

        Args:
            **kwargs: Keyword arguments potentially containing deprecated
                      posterior parameters.

        Returns:
            A list of names of deprecated posterior parameters that were provided.
        """

        deprecated_params = {
            "direct_sampling_parameters",
            "filtered_direct_sampling_parameters",
            "mcmc_parameters",
            "vectorfield_sampling_parameters",
            "rejection_sampling_parameters",
            "vi_parameters",
            "importance_sampling_parameters",
        }

        # Check if any deprecated parameters were provided
        provided_deprecated_params = [
            param for param in deprecated_params if kwargs.get(param) is not None
        ]

        return provided_deprecated_params

    def _raise_deprecation_warning(
        self, deprecated_params: List[str], **kwargs
    ) -> None:
        """
        Raise a deprecation warning if deprecated posterior parameters are used.

        `mcmc_method` and `vi_method` count as used whenever they are set, also to
        their old default values.

        Args:
            deprecated_params: List of deprecated posterior parameter names provided.
            **kwargs: Additional keyword arguments.
        """

        deprecated_params = deprecated_params + [
            name
            for name in ("mcmc_method", "vi_method")
            if kwargs.get(name) is not None
        ]

        if deprecated_params:
            warnings.warn(
                f"The following arguments are deprecated and"
                " will be removed in sbi v0.29.0: "
                f"{', '.join(deprecated_params)}. Please use `posterior_parameters`"
                " instead. Refer to this guide for details:\n"
                "https://sbi.readthedocs.io/en/latest/how_to_guide/19_posterior_parameters.html#",
                FutureWarning,
                stacklevel=_stacklevel_to_caller(),
            )

    def _validate_no_duplicate_parameters(self, deprecated_params: List[str]) -> None:
        """
        Validate that deprecated and new-style posterior parameters are not used
        together.

        Args:
            deprecated_params: List of deprecated posterior parameter names provided.

        Raises:
            ValueError: If both deprecated parameters and new-style
                        `posterior_parameters`are used in the same call.
        """

        if deprecated_params:
            raise ValueError(
                f"Cannot use both old-style parameters {deprecated_params} "
                f"and new-style posterior_parameters. Please use only one approach."
            )

    def _validate_posterior_parameters_consistency(
        self, posterior_parameters: PosteriorParameters, **kwargs
    ) -> None:
        """
        This method raises a warning for mismatches between values passed in
        mcmc_method and MCMCPosteriorParameters.method, or vi_method and
        VIPosteriorParameters.vi_method.

        Args:
            posterior_parameters: Configuration passed to the init method for the
                posterior.
            kwargs: keyword arguments passed from build_posterior method.
        """

        if not isinstance(posterior_parameters, PosteriorParameters):
            raise TypeError(
                "posterior_parameters must be PosteriorParameters,"
                f" got {type(posterior_parameters).__name__}",
            )
        elif isinstance(posterior_parameters, MCMCPosteriorParameters):
            mcmc_method = kwargs.get("mcmc_method")
            if mcmc_method is not None and posterior_parameters.method != mcmc_method:
                warnings.warn(
                    f"Conflicting mcmc_method='{mcmc_method}' ignored in favor of "
                    f"posterior_parameters.method='{posterior_parameters.method}'",
                    stacklevel=_stacklevel_to_caller(),
                )
        elif isinstance(posterior_parameters, VIPosteriorParameters):
            vi_method = kwargs.get("vi_method")
            set_method = posterior_parameters.vi_method
            if vi_method is not None and set_method not in (None, vi_method):
                warnings.warn(
                    f"Conflicting vi_method='{vi_method}' ignored in favor of "
                    f"posterior_parameters.vi_method='{posterior_parameters.vi_method}'",
                    stacklevel=_stacklevel_to_caller(),
                )

    def _create_posterior(
        self,
        estimator: ConditionalEstimator | MaskedConditionalEstimator,
        prior: Distribution,
        sample_with: Literal[
            "mcmc",
            "rejection",
            "vi",
            "importance",
            "direct",
            "sde",
            "ode",
        ],
        device: Union[str, torch.device],
        posterior_parameters: PosteriorParameters,
    ) -> NeuralPosterior:
        """
        Create a posterior object using the specified inference method.

        Depending on the value of `sample_with`, this method instantiates one of the
        supported posterior inference strategies.

        Args:
            estimator: The estimator that the posterior is based on.
            prior: A probability distribution that expresses prior knowledge about the
                parameters, e.g. which ranges are meaningful for them. Must be a PyTorch
                distribution, see FAQ for details on how to use custom distributions.
            sample_with: The inference method to use. Must be one of:
                - "mcmc"
                - "rejection"
                - "vi"
                - "importance"
                - "direct"
                - "sde"
                - "ode"
            device: torch device on which to train the neural net and on which to
                perform all posterior operations, e.g. gpu or cpu.
            posterior_parameters: Configuration passed to the init method for the
                posterior. Must be of type PosteriorParameters.

        Returns:
            NeuralPosterior object.
        """

        if isinstance(posterior_parameters, DirectPosteriorParameters):
            posterior_estimator = estimator
            if not isinstance(posterior_estimator, ConditionalDensityEstimator):
                raise TypeError(
                    f"Expected posterior_estimator to be an instance of "
                    " ConditionalDensityEstimator, "
                    f"but got {type(posterior_estimator).__name__} instead."
                )
            posterior = DirectPosterior(
                posterior_estimator=posterior_estimator,
                prior=prior,
                device=device,
                **asdict(posterior_parameters),
            )
        elif isinstance(posterior_parameters, VectorFieldPosteriorParameters):
            vector_field_estimator = estimator
            if not isinstance(vector_field_estimator, ConditionalVectorFieldEstimator):
                raise TypeError(
                    f"Expected vector_field_estimator to be an instance of "
                    " ConditionalVectorFieldEstimator, "
                    f"but got {type(vector_field_estimator).__name__} instead."
                )
            if sample_with not in ("ode", "sde"):
                raise ValueError(
                    f"`sample_with` must be either 'ode' or 'sde', got '{sample_with}'"
                )
            posterior = VectorFieldPosterior(
                vector_field_estimator=vector_field_estimator,
                prior=prior,
                device=device,
                sample_with=sample_with,
                **asdict(posterior_parameters),
            )
        else:
            # Posteriors requiring potential_fn and theta_transform
            potential_fn, theta_transform = self._get_potential_function(
                prior, estimator
            )
            if isinstance(posterior_parameters, MCMCPosteriorParameters):
                posterior = MCMCPosterior(
                    potential_fn=potential_fn,
                    theta_transform=theta_transform,
                    proposal=prior,
                    device=device,
                    **asdict(posterior_parameters),
                )
            elif isinstance(posterior_parameters, RejectionPosteriorParameters):
                posterior = RejectionPosterior(
                    potential_fn=potential_fn,
                    theta_transform=theta_transform,
                    proposal=prior,
                    device=device,
                    **asdict(posterior_parameters),
                )
            elif isinstance(posterior_parameters, VIPosteriorParameters):
                posterior = VIPosterior(
                    potential_fn=potential_fn,
                    theta_transform=theta_transform,
                    prior=prior,
                    device=device,
                    **asdict(posterior_parameters),
                )
            elif isinstance(
                posterior_parameters, ImportanceSamplingPosteriorParameters
            ):
                importance_parameters = asdict(posterior_parameters)
                if importance_parameters["theta_transform"] is None:
                    importance_parameters["theta_transform"] = theta_transform
                posterior = ImportanceSamplingPosterior(
                    potential_fn=potential_fn,
                    proposal=prior,
                    device=device,
                    **importance_parameters,
                )
            else:
                raise NotImplementedError(
                    f"Sampling method not implemented for '{posterior_parameters}'"
                )
        return posterior

    def _run_training_loop(
        self,
        train_loader: data.DataLoader,
        val_loader: data.DataLoader,
        train_config: TrainConfig,
        loss_args: LossArgs | None = None,
        summarization_kwargs: Optional[Dict[str, Any]] = None,
    ) -> BaseConditionalEstimatorType:
        """
        Run the main training loop for the neural network, including epoch-wise
        training, validation, and convergence checking.

        Args:
            train_loader: Dataloader for training.
            val_loader: Dataloader for validation.
            train_config: TrainConfig dataclass configuration for the core training
                path.
            loss_args: Additional arguments passed to self._loss fn.
            summarization_kwargs: Additional kwargs passed to self._summarize_epoch fn.
        """

        if summarization_kwargs is None:
            summarization_kwargs = {}

        assert self._neural_net is not None, "Initialize self._neural_net."

        # Move entire net to device for training.
        self._neural_net.to(self._device)

        if not train_config.resume_training:
            parameters = [p for p in self._neural_net.parameters() if p.requires_grad]
            if not parameters:
                raise TypeError(
                    f"{type(self).__name__} cannot train "
                    f"{type(self._neural_net).__name__}: it has no trainable "
                    "parameters."
                )
            # On CPU, `fused` updates all parameters in one call instead of one by one.
            self.optimizer = Adam(
                parameters,
                lr=train_config.learning_rate,
                fused=True if self._device == "cpu" else None,
            )
            self.epoch, self._val_loss = 0, float("Inf")
            self._best_val_loss = float("Inf")
            self._epochs_since_last_improvement = 0
            self._best_model_state_dict = None

        # A resumed run whose patience is already used up has nothing left to train.
        converged = (
            train_config.resume_training
            and self._epochs_since_last_improvement >= train_config.stop_after_epochs
        )
        while not converged and self.epoch < train_config.max_num_epochs:
            # Train for a single epoch.
            self._neural_net.train()
            epoch_start_time = time.time()
            train_loss = self._train_epoch(
                train_loader, train_config.clip_max_norm, loss_args
            )

            # Calculate validation performance.
            self._neural_net.eval()

            self._val_loss = self._validate_epoch(val_loader, loss_args)

            self._summarize_epoch(
                train_loss, self._val_loss, epoch_start_time, summarization_kwargs
            )

            self.epoch += 1
            self._maybe_show_progress(self._show_progress_bars, self.epoch)

            converged = self._converged(train_config.stop_after_epochs)

        if not converged and self._best_model_state_dict is not None:
            self._neural_net.load_state_dict(self._best_model_state_dict)

        self._report_convergence_at_end(
            converged, self.epoch, train_config.max_num_epochs
        )

        # Update summary.
        self._summary["epochs_trained"].append(self.epoch)
        self._summary["best_validation_loss"].append(self._best_val_loss)
        self._summary["converged"].append(converged)

        # Update TensorBoard and summary dict.
        self._summarize(round_=self._round)

        # Update description for progress bar.
        if train_config.show_train_summary:
            print(self._describe_round(self._round, self._summary))

        # Avoid keeping the gradients in the resulting network, which can
        # cause memory leakage when benchmarking.
        self._neural_net.zero_grad(set_to_none=True)

        return self._neural_net

    def _train_epoch(
        self,
        train_loader: data.DataLoader,
        clip_max_norm: Optional[float],
        loss_args: LossArgs | None,
    ) -> float:
        """
        Perform a single training epoch over the provided training data.

        Args:
            train_loader: Dataloader for training.
            clip_max_norm: Value at which to clip the total gradient norm in order to
                prevent exploding gradients. Use None for no clipping.
            loss_args: Additional arguments passed to self._loss fn.

        Returns:
            The average training loss over all samples in the epoch.
        """

        assert self._neural_net is not None, "Initialize self._neural_net."

        # Collecting the parameters takes time, so do it once and not for every batch.
        parameters = list(self._neural_net.parameters())
        train_loss_sum = 0
        for batch in train_loader:
            self.optimizer.zero_grad()
            if loss_args is None:
                train_losses = self._get_losses(batch=batch)
            else:
                train_losses = self._get_losses(batch=batch, loss_args=loss_args)
            train_loss = torch.mean(train_losses)
            train_loss_sum += train_losses.sum().item()

            train_loss.backward()
            if clip_max_norm is not None:
                clip_grad_norm_(parameters, max_norm=clip_max_norm)
            disable_unsafe_fused_adam(self.optimizer)
            self.optimizer.step()

        train_loss_average = train_loss_sum / (
            len(train_loader) * train_loader.batch_size  # type: ignore
        )

        return train_loss_average

    @abstractmethod
    def _get_losses(self, batch: Sequence[Tensor], loss_args=None) -> Tensor:
        pass

    def _validate_epoch(
        self,
        val_loader: data.DataLoader,
        loss_args: LossArgs | None,
    ) -> float:
        """
        Perform a single validation epoch over the provided validation data.

        Args:
            val_loader: Dataloader for validation.
            loss_args: Additional arguments passed to self._loss fn.

        Returns:
            The average validation loss over all samples in the epoch.
        """

        val_loss_sum = 0
        with torch.no_grad():
            for batch in val_loader:
                if loss_args is None:
                    val_losses = self._get_losses(batch=batch)
                else:
                    val_losses = self._get_losses(batch=batch, loss_args=loss_args)
                val_loss_sum += val_losses.sum().item()

        # Take mean over all validation samples.
        val_loss = val_loss_sum / (
            len(val_loader) * val_loader.batch_size  # type: ignore
        )

        return val_loss

    def _summarize_epoch(
        self,
        train_loss: float,
        val_loss: float,
        epoch_start_time: float,
        summarization_kwargs: Dict[str, Any],
    ) -> None:
        """
        Update internal summaries after a single training epoch.

        Records training and validation losses, as well as the duration of the epoch,
        in `self._summary` dictionary.

        Args:
            train_loss: The average training loss for the epoch.
            val_loss: The average validation loss for the epoch.
            epoch_start_time: Timestamp when the epoch started, used to compute
                duration.
            summarization_kwargs: Additional keyword arguments for customizing
                the summarization.
        """

        self._summary["training_loss"].append(train_loss)
        # Log validation loss for every epoch.
        self._summary["validation_loss"].append(val_loss)
        self._summary["epoch_durations_sec"].append(time.time() - epoch_start_time)

    def _converged(self, stop_after_epochs: int) -> bool:
        """Return whether the training converged yet and save best model state so far.

        Checks for improvement in validation performance over previous epochs.

        Args:
            stop_after_epochs: How many fruitless epochs to let pass before stopping.

        Returns:
            Whether the training has stopped improving, i.e. has converged.
        """
        converged = False

        assert self._neural_net is not None
        neural_net = self._neural_net

        # (Re)-start the epoch count with any improvement.
        if self._val_loss < self._best_val_loss:
            self._best_val_loss = self._val_loss
            self._epochs_since_last_improvement = 0
            self._best_model_state_dict = copy_state_dict(neural_net)
        else:
            self._epochs_since_last_improvement += 1

        # If no validation improvement over many epochs, stop training.
        if self._epochs_since_last_improvement > stop_after_epochs - 1:
            if self._best_model_state_dict is not None:
                neural_net.load_state_dict(self._best_model_state_dict)
            converged = True

        return converged

    def _default_tracker(self) -> Tracker:
        """Return default tracker logging to a TensorBoard directory."""

        method = self.__class__.__name__
        logdir = Path(
            get_log_root(), method, datetime.now().isoformat().replace(":", "_")
        )
        return TensorBoardTracker(SummaryWriter(logdir))

    def _report_convergence_at_end(
        self, converged: bool, epoch: int, max_num_epochs: int
    ) -> None:
        """Report why the training loop stopped.

        Args:
            converged: True if validation loss stopped improving, False if the
                budget ran out.
            epoch: Epoch counter as the training loop left it.
            max_num_epochs: The epoch budget the loop was given.
        """
        end_progress_line()
        if converged:
            print(f"Neural network successfully converged after {epoch} epochs.")
        else:
            warn(
                f"Maximum number of epochs `max_num_epochs={max_num_epochs}` reached, "
                "but network has not yet fully converged. Consider increasing it.",
                stacklevel=_stacklevel_to_caller(),
            )

    @property
    def summary(self):
        """Training statistics, keyed by name.

        `converged` holds one entry per `train()` call: True if validation loss
        stopped improving, False if `max_num_epochs` ran out first, and None for calls
        made by an sbi version that did not record it.
        """
        return self._summary

    def _summarize(
        self,
        round_: int,
    ) -> None:
        """Update the tracker with statistics for a given round.

        During training several performance statistics are added to the summary, e.g.,
        using `self._summary['key'].append(value)`. This function writes these values
        into the tracker.

        Args:
            round: index of round

        Scalar tags:
            - epochs_trained:
                number of epochs trained
            - best_validation_loss:
                best validation loss (for each round).
            - validation_loss:
                validation loss for every epoch (for each round).
            - training_loss
                training loss for every epoch (for each round).
            - epoch_durations_sec
                epoch duration for every epoch (for each round)

        """

        # Add most recent training stats to tracker.
        self._tracker.log_metric(
            name="epochs_trained",
            value=self._summary["epochs_trained"][-1],
            step=round_ + 1,
        )

        self._tracker.log_metric(
            name="best_validation_loss",
            value=self._summary["best_validation_loss"][-1],
            step=round_ + 1,
        )

        # Add validation loss for every epoch.
        # Offset with all previous epochs.
        offset = (
            torch.tensor(self._summary["epochs_trained"][:-1], dtype=torch.int)
            .sum()
            .item()
        )
        for i, vlp in enumerate(self._summary["validation_loss"][offset:]):
            self._tracker.log_metric(
                name="validation_loss",
                value=vlp,
                step=int(offset + i),
            )

        for i, tlp in enumerate(self._summary["training_loss"][offset:]):
            self._tracker.log_metric(
                name="training_loss",
                value=tlp,
                step=int(offset + i),
            )

        for i, eds in enumerate(self._summary["epoch_durations_sec"][offset:]):
            self._tracker.log_metric(
                name="epoch_durations_sec",
                value=eds,
                step=int(offset + i),
            )

        self._tracker.flush()

    @staticmethod
    def _describe_round(round_: int, summary: Dict[str, list]) -> str:
        epochs = summary["epochs_trained"][-1]
        best_validation_loss = summary["best_validation_loss"][-1]

        description = f"""
        -------------------------
        ||||| ROUND {round_ + 1} STATS |||||:
        -------------------------
        Epochs trained: {epochs}
        Best validation performance: {best_validation_loss:.4f}
        -------------------------
        """

        return description

    @staticmethod
    def _maybe_show_progress(show: bool, epoch: int) -> None:
        if show:
            print_progress(f"Training neural network. Epochs trained: {epoch}")

    def save(self, filename: Union[str, Path]) -> None:
        """Save the inference object to a file. Load it with `load()`.

        Args:
            filename: Path to the file.
        """
        save_with_version(self, filename)

    @classmethod
    def load(
        cls,
        filename: Union[str, Path],
        map_location: Optional[Union[str, torch.device]] = None,
    ) -> Self:
        """Load an inference object saved with `save()`.

        The file is unpickled, which can execute arbitrary code. Only load trusted
        files.

        Args:
            filename: Path to the file.
            map_location: Device to load the inference object on, e.g. `"cpu"` for
                an object saved on a GPU. By default, the device it was saved on.

        Returns:
            The loaded inference object.
        """
        inference = load_with_version(filename, cls, map_location)
        # `map_location` moves the tensors, but not the device string and the prior.
        if map_location is not None:
            inference._device = str(torch.device(map_location))
            if inference._prior is not None:
                inference._prior = move_distribution_to_device(
                    inference._prior, inference._device
                )
        return inference

    def __getstate__(self) -> Dict:
        """Returns the state of the object that is supposed to be pickled.

        Attributes that can not be serialized are set to `None`.

        Returns:
            Dictionary containing the state.
        """
        warn(
            "When the inference object is pickled, the behaviour of the loaded object "
            "changes in the following two ways: "
            "1) `.train(..., retrain_from_scratch=True)` is not supported. "
            "2) When the loaded object calls the `.train()` method, it generates a new "
            "tracker instance (instead of appending to the current one).",
            stacklevel=2,
        )
        dict_to_save = {}
        unpicklable_attributes = ["_tracker", "_build_neural_net"]
        for key in self.__dict__:
            if key in unpicklable_attributes:
                dict_to_save[key] = None
            else:
                dict_to_save[key] = self.__dict__[key]
        return dict_to_save

    def __setstate__(self, state_dict: Dict):
        """Sets the state when being loaded from pickle.

        Also creates a new tracker (because the previous one was set to `None`
        during serializing, see `__getstate__()`).

        Args:
            state_dict: State to be restored.
        """
        state_dict["_tracker"] = self._default_tracker()
        # Objects saved before `converged` was recorded carry no such entry, and the
        # outcome of their earlier `train()` calls is unknown.
        summary = state_dict["_summary"]
        summary.setdefault("converged", [None] * len(summary["epochs_trained"]))
        vars(self).update(state_dict)


class NeuralInference(
    BaseNeuralInference[ConditionalEstimatorType], Generic[ConditionalEstimatorType]
):
    """Abstract base class for neural inference methods."""

    def __init__(
        self,
        prior: Optional[Distribution] = None,
        device: str = "cpu",
        logging_level: Optional[Union[int, str]] = None,
        *,
        summary_writer: None = None,
        tracker: Optional[Tracker] = None,
        show_progress_bars: bool = True,
    ):
        # Initialize roundwise (theta, x) for storage of parameters,
        # and simulations.
        super().__init__(
            prior=prior,
            device=device,
            logging_level=logging_level,
            summary_writer=summary_writer,
            tracker=tracker,
            show_progress_bars=show_progress_bars,
        )
        self._theta_roundwise = []
        self._x_roundwise = []
        self._x_shape = None

    # Overridden by subclasses when needed (e.g., LikelihoodEstimatorTrainer).
    _INPUT_IS_THETA: ClassVar[bool] = True

    @classmethod
    def _wrap_builder(
        cls, builder: "_PerModelConfigBase"
    ) -> Callable[[Tensor, Tensor], ConditionalEstimatorType]:
        """Wrap an estimator config as a ``(batch_theta, batch_x)`` callable."""
        input_is_theta = cls._INPUT_IS_THETA

        def build_fn(batch_theta, batch_x):
            if input_is_theta:
                return builder.build(batch_input=batch_theta, batch_condition=batch_x)
            return builder.build(batch_input=batch_x, batch_condition=batch_theta)

        # Lets trainers check the condition's embedding before the net is built.
        build_fn.condition_embedding_net = getattr(builder, "embedding_net", None)
        return build_fn

    def append_simulations(
        self,
        theta: Tensor,
        x: Tensor,
        exclude_invalid_x: bool = False,
        from_round: int = 0,
        algorithm: Optional[str] = None,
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
            exclude_invalid_x: Whether invalid simulations are discarded during
                training. If `False`, The inference algorithm raises an error when
                invalid simulations are found. If `True`, invalid simulations are
                discarded and training can proceed, but this gives systematically wrong
                results.
            from_round: Which round the data stemmed from. Round 0 means from the prior.
                With default settings, this is not used at all for the inference
                algorithm. Only when the user later on requests
                `.train(discard_prior_samples=True)`, we use these indices to find which
                training data stemmed from the prior.
            algorithm: Which algorithm is used. This is used to give a more informative
                warning or error message when invalid simulations are found.
            data_device: Where to store the data, default is on the same device where
                the training is happening. If training a large dataset on a GPU with not
                much VRAM can set to 'cpu' to store data on system memory instead.
        Returns:
            NeuralInference object (returned so that this function is chainable).
        """

        # NLE and NRE posteriors reject a scalar prior: say so before training.
        reject_scalar_prior(self._prior)
        if data_device is None:
            data_device = self._device
        theta, x = validate_theta_and_x(
            theta,
            x,
            data_device=data_device,
            training_device=self._device,
            prior=self._prior,
        )

        is_valid_x, num_nans, num_infs = handle_invalid_x(x, exclude_invalid_x)

        x = x[is_valid_x]
        theta = theta[is_valid_x]

        # Check for problematic z-scoring
        warn_if_invalid_for_zscoring(x)
        nle_nre_apt_msg_on_invalid_x(
            num_nans, num_infs, exclude_invalid_x, algorithm or type(self).__name__
        )

        prior_masks = mask_sims_from_prior(int(from_round), theta.size(0))

        self._theta_roundwise.append(theta)
        self._x_roundwise.append(x)
        self._prior_masks.append(prior_masks)

        self._data_round_index.append(int(from_round))

        return self

    def get_simulations(
        self,
        starting_round: int = 0,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        r"""Returns all $\theta$, $x$, and prior_masks from rounds >= `starting_round`.

        Args:
            starting_round: The earliest round to return samples from (we start counting
                from zero).

        Returns: Parameters, simulation outputs, prior masks.
        """

        theta = get_simulations_since_round(
            self._theta_roundwise, self._data_round_index, starting_round
        )
        x = get_simulations_since_round(
            self._x_roundwise, self._data_round_index, starting_round
        )
        prior_masks = get_simulations_since_round(
            self._prior_masks, self._data_round_index, starting_round
        )

        return theta, x, prior_masks

    def _training_simulations(self, starting_round: int) -> Tuple[Tensor, ...]:
        """Return `get_simulations(starting_round)` for reading only.

        Returns the stored tensors without a copy if there is only one batch, unless a
        subclass overrides `get_simulations()` to choose its training data.
        """
        overridden = type(self).get_simulations is not NeuralInference.get_simulations
        rounds = self._data_round_index
        if overridden or len(rounds) != 1 or rounds[0] < starting_round:
            return self.get_simulations(starting_round)
        return self._theta_roundwise[0], self._x_roundwise[0], self._prior_masks[0]

    def _set_improper_prior_from_simulations(self) -> None:
        """Use an improper prior built from all simulated parameters."""
        theta = self.get_simulations()[0]
        self._prior = ImproperEmpirical(theta).to(self._device)

    def build_posterior(
        self,
        estimator: Optional[ConditionalEstimator],
        prior: Optional[Distribution],
        sample_with: Literal[
            "mcmc", "rejection", "vi", "importance", "direct", "sde", "ode"
        ],
        posterior_parameters: Optional[PosteriorParameters],
        **kwargs,
    ) -> NeuralPosterior:
        r"""Method for building posteriors.

        This method serves as a base method for constructing a posterior based
        on a given estimator and prior. The posterior can be sampled using one of
        several inference methods specified by `sample_with`.

        Args:
            estimator: The estimator that the posterior is based on.
            prior: A probability distribution that expresses prior knowledge about the
                parameters, e.g. which ranges are meaningful for them. Must be a PyTorch
                distribution, see FAQ for details on how to use custom distributions.
            sample_with: The inference method to use. Must be one of:
                - "mcmc"
                - "rejection"
                - "vi"
                - "importance"
                - "direct"
                - "sde"
                - "ode"
            **kwargs: Additional method-specific parameters.

        Returns:
            NeuralPosterior object.
        """

        posterior_parameters = self._resolve_posterior_parameters(
            sample_with, posterior_parameters, **kwargs
        )
        prior = self._resolve_prior(prior, posterior_parameters)
        estimator, device = self._resolve_estimator(estimator)
        estimator = deepcopy(estimator)

        self._posterior = self._create_posterior(
            estimator,
            prior,
            sample_with,
            device,
            posterior_parameters,
        )

        return self._posterior

    def _resolve_estimator(
        self, estimator: Optional[ConditionalEstimator]
    ) -> Tuple[ConditionalEstimator, str]:
        """
        Resolves the estimator and determines its device.

        If no estimator is provided, the internal neural net (`self._neural_net`)
        is used and the device is taken from `self._device`. Otherwise, validates
        the passed estimator and infers its device.

        Args:
            estimator: Optional estimator to use.

        Returns:
            A tuple of (estimator, device).
        """
        resolved_estimator, device = super()._resolve_estimator(estimator)
        assert isinstance(resolved_estimator, (ConditionalEstimator)), (
            f"Expected `estimator` to be a RatioEstimator, ConditionalEstimator "
            f"or None but got {type(resolved_estimator).__name__}. "
            "Ensure that the estimator passed to NeuralInference is of the "
            "correct type. "
        )
        return resolved_estimator, device


class MaskedNeuralInference(
    BaseNeuralInference[MaskedConditionalEstimatorType],
    Generic[MaskedConditionalEstimatorType],
):
    """Abstract base class for masked neural inference methods."""

    _neural_net: Optional[MaskedConditionalEstimatorType]

    _DEFAULT_SAMPLE_WITH: ClassVar[Literal["ode", "sde"]] = "sde"
    """Sampler used when `sample_with` is not given, overridden by subclasses."""

    def __init__(
        self,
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
        r"""Base class for masked inference methods.

        Args:
            posterior_latent_idx: Indices of the variables that are latent in the
                posterior, i.e., those that correspond to $\theta$.
            posterior_observed_idx: Indices of the variables that are observed in the
                posterior, i.e., those that correspond to $x$.
            prior: Optional distribution over the posterior latent variables (those
                in `posterior_latent_idx`). It is the default prior of
                `build_posterior`, where it is used to reject samples outside its
                support and by the iid sampling methods. Training does not use it.
            device: torch device on which to train the neural net and on which to
                perform all posterior operations, e.g. gpu or cpu.
            logging_level: Deprecated, it has no effect and goes in sbi v0.29.0.
                Use `logging.getLogger("sbi").setLevel(...)` instead.
            summary_writer: Removed in sbi v0.28.0; passing it raises a `TypeError`.
                Use `tracker=TensorBoardTracker(summary_writer)` instead.
            show_progress_bars: Whether to show a progressbar during simulation and
                sampling.
        """

        super().__init__(
            prior=prior,
            device=device,
            logging_level=logging_level,
            summary_writer=summary_writer,
            tracker=tracker,
            show_progress_bars=show_progress_bars,
        )

        # Initialize roundwise inputs for storage of parameters and
        # simulations.
        self._inputs_roundwise = []
        self._inputs_shape = None

        # Initialize condition and edge mask generators
        self._condition_mask_generator = self._default_condition_masks_generator
        self._edge_mask_generator = self._default_edge_masks_generator

        # Initialize default posterior idxs, validated early when both are given.
        if posterior_latent_idx is not None and posterior_observed_idx is not None:
            self.generate_condition_mask_from_idx(
                posterior_latent_idx, posterior_observed_idx
            )
        self.posterior_latent_idx = (
            torch.as_tensor(posterior_latent_idx, dtype=torch.long)
            if posterior_latent_idx is not None
            else None
        )
        self.posterior_observed_idx = (
            torch.as_tensor(posterior_observed_idx, dtype=torch.long)
            if posterior_observed_idx is not None
            else None
        )

    def get_simulations(
        self,
        starting_round: int = 0,
    ) -> Tuple[Tensor, Tensor]:
        r"""Returns all inputs and prior_masks from rounds >= `starting_round`.

        Args:
            starting_round: The earliest round to return samples from (we start counting
                from zero).

        Returns: Simulation inputs, prior masks.
        """

        inputs = get_simulations_since_round(
            self._inputs_roundwise, self._data_round_index, starting_round
        )
        prior_masks = get_simulations_since_round(
            self._prior_masks, self._data_round_index, starting_round
        )

        return inputs, prior_masks

    def set_condition_masks_generator(
        self,
        condition_mask_generator: Union[Callable[[Tensor], Tensor], Tensor, list, set],
    ):
        """Set the condition mask generator.

        The condition mask generator is a callable that generates the condition masks
        that will be employed at training time. It can otherwise also accept a fixed
        condition mask or a collection of condition masks which will be drawn
        uniformly for every sample.

        If a callable is passed it must accept as parameter the `inputs` batch of
        shape `(batch_size, num_variables, ...)` and return either a batch of masks
        of shape `(batch_size, num_variables)` or one mask of shape
        `(num_variables,)` that is used for the whole batch. A callable must be
        defined at module level (not a lambda or a local function) for the trainer
        to remain picklable, e.g. for `save()`.

        Args:
            condition_mask_generator: Callable that takes `inputs` and returns a
                boolean tensor, or a fixed boolean tensor of shape
                `(num_variables,)`, or a list/tuple/set of such tensors from which to
                randomly sample. A set is sorted by its mask values, so that the draws
                do not depend on the iteration order of the set.

        Returns:
            MaskedNeuralInference object (returned so that this function is chainable).
        """
        self._condition_mask_generator = _as_mask_generator(
            condition_mask_generator, "condition_mask_generator"
        )
        return self  # Chainable

    def set_edge_masks_generator(
        self, edge_mask_generator: Union[Callable[[Tensor], Tensor], Tensor, list, set]
    ):
        """Set the edge mask generator.

        The edge mask generator is a callable that generates the edge masks
        that will be employed at training time. It can otherwise also accept a fixed
        edge mask or a collection of edge masks which will be drawn uniformly for
        every sample.

        `edge_mask[i, j] = True` means that variable `i` depends on (attends to)
        variable `j`; for a DAG edge `j -> i`, set `edge_mask[i, j] = True`.

        If a callable is passed it must accept the batch of condition masks of shape
        `(batch_size, num_variables)` and return either a batch of edge masks of shape
        `(batch_size, num_variables, num_variables)`, one edge mask of shape
        `(num_variables, num_variables)` for the whole batch, or `None` for full
        attention. A callable must be defined at module level (not a lambda or a
        local function) for the trainer to remain picklable.

        The edge mask generator is also used by `build_conditional`,
        `build_posterior` and `build_likelihood` when no `edge_mask` is passed:
        it is called with the fixed condition mask, so it should be deterministic
        given the condition mask. If several fixed edge masks are drawn at random,
        the `edge_mask` must be passed explicitly when building a conditional.

        Args:
            edge_mask_generator: Callable that takes `condition_mask` and returns a
                boolean tensor (or `None`), or a fixed boolean tensor of shape
                `(num_variables, num_variables)`, or a list/tuple/set of such tensors
                from which to randomly sample. A set is sorted by its mask values.

        Returns:
            MaskedNeuralInference object (returned so that this function is chainable).
        """
        self._edge_mask_generator = _as_mask_generator(
            edge_mask_generator, "edge_mask_generator"
        )
        return self  # Chainable

    def _default_condition_masks_generator(self, inputs):
        """The default condition mask generator employed
        if none is specified by the user. It consists on batch-wise
        Bernoulli masks at p=0.5, with an extra check that ensures
        that the full observed (full True) degenerate case is avoided
        setting a random variable to latent.
        """

        if inputs.dim() <= 2:
            batch_dims = inputs.shape[:-1]
            num_nodes = inputs.shape[-1]
        else:
            batch_dims = inputs.shape[:-2]
            num_nodes = inputs.shape[-2]

        # Generate masks with Bernoulli
        condition_masks = torch.bernoulli(
            torch.full((*batch_dims, num_nodes), 0.5, device=inputs.device)
        ).bool()

        # Find rows that are all True (all observed)
        all_observed = condition_masks.all(dim=-1)

        # If there are any such rows, flip a random element to ensure
        # there's at least one True and one False
        if all_observed.any():
            invalid_indices = torch.where(all_observed)

            # For each invalid row, select a random column to flip
            cols_to_flip = torch.randint(
                num_nodes, (invalid_indices[0].shape[0],), device=inputs.device
            )

            # Create full indices for flipping and apply the flip
            indices_to_flip = invalid_indices + (cols_to_flip,)
            condition_masks[indices_to_flip] = ~condition_masks[indices_to_flip]
        return condition_masks

    def _default_edge_masks_generator(self, condition_mask):
        """The default edge mask generator employed
        if none is specified by the user. It simply pass
        None as a full-attention masks (equivalent to a
        full ones) in order to save memory. `input` is specified
        for compatibility although ignored."""

        return None

    def set_condition_indexes(
        self,
        new_posterior_latent_idx: Union[list, Tensor],
        new_posterior_observed_idx: Union[list, Tensor],
    ):
        """Set the latent and observed condition indexes for posterior inference
        if not passed at init time, or if an update is desired."""

        # Validate early (disjoint, complete, ascending, no duplicates).
        self.generate_condition_mask_from_idx(
            new_posterior_latent_idx, new_posterior_observed_idx
        )
        self.posterior_latent_idx = torch.as_tensor(
            new_posterior_latent_idx, dtype=torch.long
        )
        self.posterior_observed_idx = torch.as_tensor(
            new_posterior_observed_idx, dtype=torch.long
        )

    def _generate_posterior_condition_mask(self):
        if self.posterior_latent_idx is None or self.posterior_observed_idx is None:
            raise ValueError(
                "You did not pass latent and observed variable indexes. "
                "sbi cannot build a posterior or likelihood without knowing "
                "which variables are latent and which are observed. Pass "
                "`posterior_latent_idx` and `posterior_observed_idx` at "
                "initialization, or set them with `set_condition_indexes()`."
            )
        return self.generate_condition_mask_from_idx(
            self.posterior_latent_idx, self.posterior_observed_idx
        )

    def generate_condition_mask_from_idx(
        self,
        latent_idx: Union[list, Tensor],
        observed_idx: Union[list, Tensor],
    ) -> Tensor:
        """Generates a condition mask from the idexes passed as parameters. Can be used
        as a static method for any latent and observed index passed as parameters."""

        # Index checks run on the CPU, whatever the device of the passed indices.
        latent_idx = torch.as_tensor(latent_idx, dtype=torch.long).cpu()
        observed_idx = torch.as_tensor(observed_idx, dtype=torch.long).cpu()

        # The condition mask keeps no order: latent and observed variables are
        # always laid out in ascending node order (also the order of `x_o` and of
        # the samples), so other orders and duplicates would be silently ignored.
        for name, idx in (("latent_idx", latent_idx), ("observed_idx", observed_idx)):
            if idx.dim() != 1:
                raise ValueError(f"{name} must be one-dimensional, got {idx=}.")
            if torch.unique(idx).numel() != idx.numel():
                raise ValueError(f"{name} contains duplicate indices: {idx=}.")
            if idx.numel() > 1 and not bool((idx[1:] > idx[:-1]).all()):
                raise ValueError(
                    f"{name} must be in ascending order, got {idx=}. Samples and "
                    "observations follow the node order of the inputs, so pass "
                    f"{name}={sorted(idx.tolist())} and order `x_o` accordingly."
                )

        # Check for overlap
        if torch.any(torch.isin(latent_idx, observed_idx)):
            raise ValueError(
                f"latent_idx and observed_idx must be disjoint, "
                f"but you provided {latent_idx=} and {observed_idx=}."
            )

        all_idx = torch.cat([latent_idx, observed_idx])
        unique_idx = torch.unique(all_idx)
        num_nodes = unique_idx.numel()
        # Check for completeness
        if not torch.equal(torch.sort(unique_idx).values, torch.arange(num_nodes)):
            raise ValueError(
                f"latent_idx and observed_idx together must cover a complete range of "
                f"integers from 0 to N-1 without gaps."
                f"but you provided {latent_idx=} and {observed_idx=}."
            )

        # If checks pass we can generate the condition mask
        condition_mask = torch.zeros(num_nodes, dtype=torch.bool)
        condition_mask[observed_idx] = True
        return condition_mask.to(self._device)

    def build_conditional(
        self,
        condition_mask: Union[Tensor, list],
        edge_mask: Optional[Tensor] = None,
        vector_field_estimator: Optional[MaskedConditionalVectorFieldEstimator] = None,
        prior: Optional[Distribution] = None,
        sample_with: Optional[Literal['ode', 'sde']] = None,
        conditional_parameters: Optional[PosteriorParameters] = None,
        **kwargs,
    ) -> NeuralPosterior:
        r"""Method for building an arbitrary conditional.

        This method serves as a base method for constructing a conditional based
        on a given estimator and prior. The conditional can be sampled using one of
        several inference methods specified by `sample_with`.

        This method serves the NeuralPosterior object to provide the final conditional,
        despite the name, the returned object will not (necessarely) represent a
        posterior but the appropriate conditional defined by the fixed condition
        mask passed.

        Args:
            condition_mask: A boolean mask indicating the role of each variable.
                Expected shape: `(num_variables,)`, used for all samples.

                - `True` (or `1`): The variable at this position is observed and its
                  features will be used for conditioning.
                - `False` (or `0`): The variable at this position is latent and its
                  features are subject to inference.

            edge_mask: A boolean mask of shape `(num_variables, num_variables)`
                defining which variables attend to which (`edge_mask[i, j] = True`
                means that `i` depends on `j`). If `None`, the edge mask generator
                used in training is evaluated at `condition_mask` (full attention
                by default).
            vector_field_estimator: The estimator that the conditional is based on.
                If `None`, the trained network is used.
            prior: A probability distribution that expresses prior knowledge about the
                parameters, e.g. which ranges are meaningful for them. Must be a PyTorch
                distribution, see FAQ for details on how to use custom distributions.
            sample_with: The inference method to use, "sde" or "ode". Defaults to
                "sde" for the score-based Simformer and to "ode" for the
                flow-matching Simformer, as for NPSE and FMPE.
            **kwargs: Additional method-specific parameters.

        Returns:
            NeuralPosterior object.
        """

        if sample_with is None:
            sample_with = self._DEFAULT_SAMPLE_WITH
        condition_mask = torch.as_tensor(condition_mask, dtype=torch.bool)
        if edge_mask is None:
            edge_mask = self._edge_mask_for_conditional(condition_mask)
        else:
            edge_mask = torch.as_tensor(edge_mask)

        # Sampling with "sde" / "ode" needs no prior, so it may stay None. The prior
        # stored at initialization is over the posterior latents only, so it is
        # not a default here (see `build_posterior`).
        check_prior(prior)
        vf_estimator, device = self._resolve_estimator(
            vector_field_estimator,
            condition_mask,
            edge_mask,
        )
        vf_estimator = deepcopy(vf_estimator)

        conditional_parameters = self._resolve_posterior_parameters(
            sample_with, conditional_parameters, **kwargs
        )

        self._posterior = self._create_posterior(
            vf_estimator,
            prior,
            sample_with,
            device,
            conditional_parameters,
        )

        return self._posterior

    def _edge_mask_for_conditional(self, condition_mask: Tensor) -> Optional[Tensor]:
        """Edge mask of a conditional, taken from the training edge mask generator.

        Args:
            condition_mask: Fixed condition mask of shape `(num_variables,)`.

        Returns:
            Edge mask of shape `(num_variables, num_variables)`, or `None` for full
            attention.
        """
        generator = self._edge_mask_generator
        if isinstance(generator, UniformMaskGenerator):
            if torch.unique(generator.masks, dim=0).shape[0] > 1:
                raise ValueError(
                    "The network was trained with several edge masks drawn at random, "
                    "so the edge mask of a conditional is ambiguous. Pass `edge_mask` "
                    "explicitly."
                )
            return generator.masks[0]

        edge_mask = generator(condition_mask.unsqueeze(0).to(self._device))
        if edge_mask is None:
            return None
        edge_mask = torch.as_tensor(edge_mask, dtype=torch.bool)
        if edge_mask.dim() == 3:
            if edge_mask.shape[0] != 1:
                raise ValueError(
                    "The edge mask generator returned a batch of "
                    f"{edge_mask.shape[0]} edge masks for a single condition mask."
                )
            edge_mask = edge_mask[0]
        return edge_mask

    def _resolve_estimator(
        self,
        estimator: Optional[MaskedConditionalEstimator],
        fixed_condition_mask: Tensor,
        fixed_edge_mask: Optional[Tensor],
    ) -> Tuple[ConditionalEstimator, str]:
        """
        Resolves the masked estimator into an un-masked version and determines its
        device.

        To extract the un-masked estimator condition and edge masks must be provided to
        inform the role of each variable and their dependencies.

        If no estimator is provided, the internal neural net (`self._neural_net`)
        is used and the device is taken from `self._device`. Otherwise, validates
        the passed estimator and infers its device.

        Args:
            estimator: Optional estimator to use.
            fixed_condition_mask: A boolean mask indicating the role of each variable.
                Expected shape: `(num_variables,)`, used for all samples.

                - `True` (or `1`): The variable at this position is observed and its
                  features will be used for conditioning.
                - `False` (or `0`): The variable at this position is latent and its
                  features are subject to inference.

            fixed_edge_mask: A boolean mask defining the adjacency matrix of the
                directed acyclic graph (DAG) representing dependencies among variables.
                Expected shape: `(num_variables, num_variables)`, used for all samples.

                - `True` (or `1`): variable `i` depends on variable `j`, i.e., node `i`
                  attends to node `j` (`edge_mask[i, j]`). For a DAG edge `j -> i`,
                  set `edge_mask[i, j] = True`. Self-edges are always added.
                - `False` (or `0`): No edge exists between these variables.
                - if None, it will be equivalent to a full attention (i.e., full ones)
                  mask, we suggest you to use None instead of ones
                  to save memory resources

        Returns:
            A tuple of (estimator, device).
        """

        resolved_estimator, device = super()._resolve_estimator(estimator)
        assert isinstance(resolved_estimator, MaskedConditionalEstimator), (
            f"Expected `estimator` to be a MaskedConditionalEstimator "
            f"or None but got {type(resolved_estimator).__name__}. "
            "Ensure that the estimator passed to NeuralInference is of the "
            "correct type. "
        )

        assert hasattr(
            resolved_estimator, "build_conditional_vector_field_estimator"
        ), (
            "The masked estimator provided does not implement "
            "build_conditional_vector_field_estimator method to convert to "
            "a un-masked equivalent. This error is probably being raised "
            "because you tried to `build_posterior`, `build_likelihood`, "
            "or `build_conditional` over such estimator. "
            "Please provide a build_conditional_vector_field_estimator method."
        )
        unmasked_resolved_estimator = (
            resolved_estimator.build_conditional_vector_field_estimator(
                fixed_condition_mask=fixed_condition_mask,
                fixed_edge_mask=fixed_edge_mask,
            )
        )

        return unmasked_resolved_estimator, device


def check_if_proposal_has_default_x(
    proposal: Union[Distribution, NeuralPosterior],
) -> None:
    """Check for validity of the provided proposal distribution.

    If the proposal is a `NeuralPosterior`, we check if the default_x is set and
    if it matches the `_x_o_training_focused_on`.
    """
    if isinstance(proposal, NeuralPosterior) and proposal.default_x is None:
        raise ValueError(
            "`proposal.default_x` is None, i.e. there is no "
            "x_o for training. Set it with "
            "`posterior.set_default_x(x_o)`."
        )


class FixedMaskGenerator:
    """Mask generator that returns one fixed mask shared by the whole batch.

    The mask is returned unbatched: the trainer expands condition masks to the
    batch, and keeps a shared edge mask as one mask that attention broadcasts.

    Defined at module level so that trainers using it can be pickled.
    """

    def __init__(self, mask: Tensor):
        self.mask = torch.as_tensor(mask, dtype=torch.bool)

    def __call__(self, inputs: Tensor) -> Tensor:
        return self.mask.to(inputs.device)


class UniformMaskGenerator:
    """Mask generator that draws one of several masks uniformly for every element of
    a batch.

    Defined at module level so that trainers using it can be pickled.
    """

    def __init__(self, masks: Sequence[Tensor]):
        if len(masks) == 0:
            raise ValueError("At least one mask is required.")
        self.masks = torch.stack([torch.as_tensor(m, dtype=torch.bool) for m in masks])

    def __call__(self, inputs: Tensor) -> Tensor:
        idx = torch.randint(len(self.masks), (inputs.shape[0],))
        return self.masks[idx].to(inputs.device)


def _as_mask_generator(
    generator: Union[Callable[[Tensor], Optional[Tensor]], Tensor, list, tuple, set],
    name: str,
) -> Callable[[Tensor], Optional[Tensor]]:
    """Turn a mask, a collection of masks or a callable into a mask generator."""
    if isinstance(generator, Tensor):
        return FixedMaskGenerator(generator)
    if isinstance(generator, (list, tuple, set)):
        masks = [torch.as_tensor(m, dtype=torch.bool) for m in generator]
        if isinstance(generator, set):
            # Sets iterate in hash (memory address) order, which differs between
            # runs. Sort by mask values so that seeded training is reproducible.
            masks = sorted(masks, key=lambda m: m.flatten().int().tolist())
        return UniformMaskGenerator(masks)
    if callable(generator):
        return generator
    raise TypeError(
        f"`{name}` must be a callable, a tensor, or a list, tuple or set of tensors, "
        f"but got {type(generator).__name__}."
    )
