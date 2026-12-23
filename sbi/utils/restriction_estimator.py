# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import warnings
from copy import deepcopy
from math import floor
from numbers import Real
from typing import Any, Callable, Literal, Optional, Self, Tuple, Union

import torch
import torch.nn.functional as F
from nflows.nn import nets
from torch import Tensor, nn, relu
from torch.distributions import Distribution
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.optim.adam import Adam
from torch.utils import data
from torch.utils.data.sampler import WeightedRandomSampler

from sbi.sbi_types import Shape
from sbi.utils.pbar import end_progress_line, print_progress
from sbi.utils.sbiutils import (
    build_z_scored_embedding_net,
    get_simulations_since_round,
    log_prob_or_potential,
    log_prob_within_support,
    within_support,
)
from sbi.utils.torchutils import (
    ensure_theta_batched,
    infer_module_device,
    infer_tensor_device,
    move_tensors,
    process_device,
)
from sbi.utils.typechecks import validate_positive_int
from sbi.utils.user_input_checks import reject_scalar_prior, validate_theta_and_x
from sbi.utils.user_input_checks_utils import move_distribution_to_device


def build_input_layer(
    batch_theta: Tensor,
    z_score_theta: Optional[str] = "independent",
    embedding_net_theta: nn.Module = nn.Identity(),
) -> nn.Module:
    r"""Builds input layer for the `RestrictionEstimator` with option to z-score.

    The classifier used in the `RestrictionEstimator` will receive batches of $\theta$s.

    Args:
        batch_theta: Batch of $\theta$s, used to infer dimensionality and (optional)
            z-scoring.
        z_score_theta: Whether to z-score parameters $\theta$ before passing them into
            the network, can take one of the following:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
        embedding_net_theta: Optional embedding network for $\theta$s.

    Returns:
        Input layer with optional embedding net and z-scoring.
    """
    return build_z_scored_embedding_net(batch_theta, z_score_theta, embedding_net_theta)


def _split_each_class(
    label: Tensor, validation_fraction: float, held_out: Optional[Tensor] = None
) -> Tuple[Tensor, Tensor]:
    """Return random training and validation indices, split within each class.

    The rows in `held_out` always go to validation and count towards
    `validation_fraction`. Of the other rows, a class keeps at least one in
    training, and without `held_out`, a class with two or more rows also keeps one
    in validation. So the validation rows hold a valid simulation whenever two or
    more exist.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError(
            "`validation_fraction` must be strictly between 0 and 1, got "
            f"{validation_fraction}."
        )
    is_held = torch.zeros(len(label), dtype=torch.bool)
    if held_out is not None:
        is_held[held_out] = True
    train_indices, val_indices = [], []
    for value in (0, 1):
        in_class = label == value
        num_class = int(in_class.sum())
        free = torch.nonzero(in_class & ~is_held).squeeze(1)
        free = free[torch.randperm(len(free))]
        num_val = num_class - int((1 - validation_fraction) * num_class)
        num_val -= num_class - len(free)
        num_val = max(0, min(num_val, len(free) - 1))
        val_indices.append(free[:num_val])
        train_indices.append(free[num_val:])
    if held_out is not None:
        val_indices.append(held_out)
    return torch.cat(train_indices), torch.cat(val_indices)


def _class_weights(
    label: Tensor, loss_importance_weights: Union[bool, float]
) -> Tensor:
    """Return the loss weights of the invalid and the valid class."""
    if isinstance(loss_importance_weights, bool):
        valid_fraction = float(label.float().mean())
        # With one class absent, its weight would zero out every loss.
        if loss_importance_weights and 0.0 < valid_fraction < 1.0:
            importance_weights = valid_fraction
        else:
            importance_weights = 0.5
    else:
        importance_weights = float(loss_importance_weights)

    # Factor of two such that the average learning rate remains the same.
    return 2 * torch.tensor([importance_weights, 1 - importance_weights])


class RestrictionEstimator:
    """Classifier to estimate regions of the prior that give good simulation results."""

    def __init__(
        self,
        prior: Distribution,
        model: Union[str, Callable] = "resnet",
        decision_criterion: Union[str, Callable] = "nan",
        hidden_features: int = 100,
        num_blocks: int = 2,
        dropout_probability: float = 0.5,
        z_score: Optional[Literal["independent", "structured", "none"]] = "independent",
        embedding_net: nn.Module = nn.Identity(),
    ) -> None:
        r"""
        Estimator that trains a classifier to restrict the prior.

        The classifier learns to distinguish `valid` simulation outputs from `invalid`
        simulation outputs.

        Reference:
        Deistler et al. (2022): "Energy-efficient network activity from disparate
        circuit parameters"

        Args:
            prior: Prior distribution.
            model: Neural network used to distinguish valid from invalid samples. If it
                is a string, use a pre-configured network of the provided type (either
                mlp or resnet). Alternatively, a function that builds a custom
                neural network can be provided. The function will be called with the
                first batch of parameters (theta,), which can thus be used for shape
                inference and potentially for z-scoring. It needs to return a PyTorch
                `nn.Module` implementing the classifier.
            decision_criterion: Callable that takes in the simulation output $x$ and
                outputs whether $x$ is counted as `valid` simulation (output 1) or as a
                `invalid` simulation (output 0). By default, the function checks
                whether a simulation output $x$ contains at least one `nan` or `inf`.
            hidden_features: Number of hidden units of the classifier if `model` is a
                string.
            num_blocks: Number of hidden layers of the classifier if `model` is a
                string.
            dropout_probability: Dropout probability of the classifier if `model` is
                `resnet`.
            z_score: Whether to z-score the parameters $\theta$ used to train the
                classifier.
            embedding_net: Neural network used to encode the parameters before they are
                passed to the classifier.

        Raises:
            ValueError: If the prior is a scalar distribution, e.g. `Normal(0.0, 1.0)`.
        """
        reject_scalar_prior(prior)
        self._prior = prior
        self._classifier = None

        # The classifier trains on the CPU. `AcceptRejectFunction` evaluates it there
        # for parameters on any device.
        self._device = "cpu"

        if isinstance(model, str):
            self._model = model
            self._hidden_features = hidden_features
            self._num_blocks = num_blocks
            self._dropout_probability = dropout_probability
            self._z_score = z_score
            self._embedding_net = embedding_net

            if model == "resnet":
                self._build_nn = self.build_resnet
            elif model == "mlp":
                self._build_nn = self.build_mlp
            else:
                raise NameError(
                    f"The `model` must be either of [resnet|mlp]. You passed {model}."
                )
        else:
            self._build_nn = model

        self._valid_or_invalid_criterion = decision_criterion

        self._theta_roundwise = []
        self._x_roundwise = []
        self._label_roundwise = []
        self._data_round_index = []
        self._validation_log_probs = []
        # The rows that tune the classifier threshold, and their indices into all
        # simulations.
        self._calibration_indices: Optional[Tensor] = None
        self._first_round_validation_theta: Optional[Tensor] = None
        self._first_round_validation_label: Optional[Tensor] = None

    def build_resnet(self, theta) -> nn.Module:
        classifier = nets.ResidualNet(
            in_features=theta.shape[1],
            out_features=2,
            hidden_features=self._hidden_features,
            context_features=None,
            num_blocks=self._num_blocks,
            activation=relu,
            dropout_probability=self._dropout_probability,
            use_batch_norm=True,
        )
        z_score_theta = self._z_score
        embedding_net_theta = self._embedding_net
        input_layer = build_input_layer(theta, z_score_theta, embedding_net_theta)
        classifier = nn.Sequential(input_layer, classifier)
        return classifier

    def build_mlp(self, theta) -> nn.Module:
        classifier = nn.Sequential(
            nn.Linear(theta.shape[1], self._hidden_features),
            nn.LayerNorm(self._hidden_features),
            nn.ReLU(),
            nn.Linear(self._hidden_features, self._hidden_features),
            nn.LayerNorm(self._hidden_features),
            nn.ReLU(),
            nn.Linear(self._hidden_features, 2),
        )
        z_score_theta = self._z_score
        embedding_net_theta = self._embedding_net
        input_layer = build_input_layer(theta, z_score_theta, embedding_net_theta)
        classifier = nn.Sequential(input_layer, classifier)
        return classifier

    def append_simulations(self, theta: Tensor, x: Tensor) -> "RestrictionEstimator":
        r"""
        Store parameters and simulation outputs to use them for training later.
        Data ar stored as entries in lists for each type of variable (parameter/data).

        Args:
            theta: Parameter sets.
            x: Simulation outputs.

        Returns:
            `RestrictionEstimator` object (returned so that this function is chainable).
        """

        x_is_flat = isinstance(x, Tensor) and x.ndim < 2
        theta, x = validate_theta_and_x(
            theta, x, training_device=self._device, prior=self._prior
        )
        # The criterion gets flat x as passed; x is stored with a column, so batches
        # of either shape concatenate.
        criterion_x = x.squeeze(-1) if x_is_flat else x

        if self._valid_or_invalid_criterion == "nan":
            # A batch may be all invalid: its rows are negative examples.
            label = torch.isfinite(x.reshape(len(x), -1)).all(dim=1)
        else:
            assert isinstance(self._valid_or_invalid_criterion, Callable)
            label = self._valid_or_invalid_criterion(criterion_x)
            if label.shape not in ((len(x),), (len(x), 1)):
                raise ValueError(
                    "`decision_criterion` must return one label per simulation, of "
                    f"shape ({len(x)},), but returned shape {tuple(label.shape)}."
                )

        label = label.reshape(len(x)).long()

        if self._data_round_index:
            self._data_round_index.append(self._data_round_index[-1] + 1)
        else:
            self._data_round_index.append(0)

        self._theta_roundwise.append(theta)
        self._x_roundwise.append(x)
        self._label_roundwise.append(label)

        return self

    def get_simulations(self, starting_round: int = 0) -> Tuple[Tensor, Tensor, Tensor]:
        r"""
        Return all $(\theta, x, label)$ pairs that have been passed to this object.

        The label had been inferred from the `valid_or_invalid_criterion`.
        """
        theta = get_simulations_since_round(
            self._theta_roundwise, self._data_round_index, starting_round
        )
        x = get_simulations_since_round(
            self._x_roundwise, self._data_round_index, starting_round
        )
        label = get_simulations_since_round(
            self._label_roundwise, self._data_round_index, starting_round
        )

        return theta, x, label

    def train(
        self,
        training_batch_size: int = 200,
        learning_rate: float = 5e-4,
        validation_fraction: float = 0.1,
        stop_after_epochs: int = 20,
        max_num_epochs: Optional[int] = None,
        clip_max_norm: Optional[float] = 5.0,
        loss_importance_weights: Union[bool, float] = False,
        subsample_invalid_sims: Union[float, str] = 1.0,
    ) -> torch.nn.Module:
        r"""
        Train the classifier to distinguish parameters with `valid`|`invalid` outputs.

        Args:
            training_batch_size: Training batch size.
            learning_rate: Learning rate for Adam optimizer.
            validation_fraction: The fraction of valid and of invalid simulations to
                use for validation. From the second call on, this includes the
                simulations that the first call held out to tune the threshold of
                `restrict_prior()`. They also decide early stopping, but are never
                trained on.
            stop_after_epochs: The number of epochs to wait for improvement on the
                validation set before terminating training.
            max_num_epochs: Maximum number of epochs to run. If reached, we stop
                training even when the validation loss is still decreasing. If None, we
                train until validation loss increases (see also `stop_after_epochs`).
            clip_max_norm: Value at which to clip the total gradient norm in order to
                prevent exploding gradients. Use None for no clipping.
            loss_importance_weights: If `bool`: whether or not to reweigh the loss such
                that the prior between `valid` and `invalid` simulations is uniform.
                This is one way to deal with imbalanced data (e.g. 99% invalid
                simulations). If you want to reweigh with a custom weight, pass a
                `float`. The value assigned will be the reweighing factor for invalid
                simulations, (1-reweigh_factor) will be the factor for good simulations.
                If `True` and all simulations are valid or all invalid, the loss is
                not reweighed.
            subsample_invalid_sims: Sampling weight of invalid simulations. This can be
                useful when the fraction of invalid simulations is extremely high and
                one wants to train on a larger fraction of valid simulations. This
                factor has to be in [0, 1]. If it is `auto`, invalid simulations are
                downweighted by the ratio of valid to invalid simulations when they
                are the majority, which reduces the imbalance.
        """

        max_num_epochs = 2**31 - 1 if max_num_epochs is None else max_num_epochs
        validate_positive_int(max_num_epochs, "max_num_epochs")

        theta: Tensor = torch.cat(self._theta_roundwise)
        label: Tensor = torch.cat(self._label_roundwise)
        if not label.any():
            raise ValueError(
                "None of the simulations is valid, so the classifier has nothing to "
                "learn. Append simulations with valid outputs before `train()`."
            )

        num_examples = len(theta)
        # Rows that tune the threshold must never be trained on.
        train_indices, val_indices = _split_each_class(
            label, validation_fraction, self._calibration_indices
        )
        num_validation_examples = len(val_indices)
        if num_validation_examples == 0:
            raise ValueError(
                f"Splitting {num_examples} simulations with "
                f"validation_fraction={validation_fraction} gives no validation rows. "
                "Add more simulations with `append_simulations`."
            )

        # The ratio of `valid` and `invalid` simulation outputs might not be balanced.
        # E.g. if there are fewer `valid` datapoints, one might want to sample them
        # more often (i.e. show them to the neural network more often). Such a sampler
        # is implemented below. Also see: https://discuss.pytorch.org/t/29907
        subsample_weights: Tensor = torch.ones(num_examples)
        if subsample_invalid_sims == "auto":
            num_valid = float(label.sum())
            num_invalid = num_examples - num_valid
            # A weight above 1 asks the sampler for more draws than training rows,
            # and it then draws validation rows.
            subsample_invalid = min(1.0, num_valid / max(num_invalid, 1.0))
        elif (
            isinstance(subsample_invalid_sims, Real)
            and 0 <= subsample_invalid_sims <= 1
        ):
            subsample_invalid = float(subsample_invalid_sims)
        else:
            raise ValueError(
                "`subsample_invalid_sims` must be 'auto' or a number in [0, 1], got "
                f"{subsample_invalid_sims!r}."
            )

        subsample_weights[torch.logical_not(label.bool())] = subsample_invalid

        subsample_weights = deepcopy(subsample_weights)
        subsample_weights[val_indices] = 0.0

        # Dataset is shared for training and validation loaders.
        dataset = data.TensorDataset(theta, label)

        # The classifier's batch norm needs at least two rows per batch.
        num_draws = int(subsample_weights.sum())
        if num_draws < 2:
            raise ValueError(
                f"The training split draws {num_draws} rows per epoch, but training "
                "needs at least two: its sampling weights sum to "
                f"{float(subsample_weights.sum()):.3g}. Increase "
                "`subsample_invalid_sims` or add simulations with valid outputs."
            )

        # Create neural_net and validation loaders using a subset sampler.
        train_loader = data.DataLoader(
            dataset,
            batch_size=min(training_batch_size, num_draws),
            drop_last=True,
            sampler=WeightedRandomSampler(
                subsample_weights.tolist(),
                num_draws,
                replacement=False,
            ),
        )
        # Every validation row in the same order, so that epochs are comparable.
        val_loader = data.DataLoader(
            dataset,
            batch_size=min(max(200, training_batch_size), num_validation_examples),
            sampler=val_indices.tolist(),
        )

        if self._calibration_indices is None:
            # The false-negative guarantee of `restrict_prior()` needs prior samples
            # that no `train()` call trains on, so the first call fixes this holdout.
            self._calibration_indices = val_indices
            self._first_round_validation_theta = theta[val_indices]
            self._first_round_validation_label = label[val_indices]

        if self._classifier is None:
            self._classifier = self._build_nn(theta[train_indices])

        optimizer = Adam(
            list(self._classifier.parameters()),
            lr=learning_rate,
        )

        criterion = nn.CrossEntropyLoss(
            _class_weights(label, loss_importance_weights), reduction="none"
        )

        epoch, self._val_log_prob = 0, float("-Inf")
        self._best_val_log_prob = float("-Inf")
        self._epochs_since_last_improvement = 0
        self._best_model_state_dict = None
        converged = False
        while not converged and epoch < max_num_epochs:
            self._classifier.train()
            for parameters, observations in train_loader:
                optimizer.zero_grad()
                outputs = self._classifier(parameters)
                loss = criterion(outputs, observations).mean()
                loss.backward()
                if clip_max_norm is not None:
                    clip_grad_norm_(
                        self._classifier.parameters(),
                        max_norm=clip_max_norm,
                    )
                optimizer.step()

            epoch += 1

            # calculate validation performance
            self._classifier.eval()

            val_loss = 0.0
            with torch.no_grad():
                for parameters, observations in val_loader:
                    outputs = self._classifier(parameters)
                    loss = criterion(outputs, observations)
                    loss[~observations.bool()] *= subsample_invalid
                    val_loss += loss.sum().item()
            self._val_log_prob = -val_loss / num_validation_examples
            self._validation_log_probs.append(self._val_log_prob)

            print_progress(f"Training neural network. Epochs trained: {epoch}")

            converged = self._converged(stop_after_epochs)

        end_progress_line()
        if not converged and self._best_model_state_dict is not None:
            self._classifier.load_state_dict(self._best_model_state_dict)
        return deepcopy(self._classifier)

    def restrict_prior(
        self,
        classifier: Optional[nn.Module] = None,
        allowed_false_negatives: Optional[float] = None,
        reweigh_factor: Optional[float] = None,
    ) -> "RestrictedPrior":
        r"""
        Return the restricted prior.

        The restricted prior (Deistler et al. 2020, in preparation) is the part of the
        prior that can produce `valid` simulations. More formally, the restricted prior
        $p_r(\theta)$ is:

        $p_r(\theta) = c \cdot p(\theta) if \theta \in support(p(\theta|x=`valid`))$
        $p_r(\theta) = 0 otherwise$.

        We sample from the restricted prior by sampling from the prior and then
        rejecting if the classifier predicts that the simulation output can not be
        `valid`.

        Args:
            classifier: Classifier that is used to predict whether parameter sets are
                `valid` or `invalid`.
            allowed_false_negatives: Fraction of false-negative predictions the
                classifier is allowed to make. The threshold of the classifier will be
                tuned such that this criterion is fulfilled. A high value will lead to
                the classifier rejecting more parameter sets, which will give many
                `valid` parameter sets. However, a high value also means that some
                potentially `valid` parameter sets will be missed. Inference is only
                **exact** for `allowed_false_negatives=0.0`. The value specified here
                corresponds approximately to the fraction of parameter sets that will
                be systematically missed by the inference procedure. Must be in
                [0, 1). If None, 0.0 unless `reweigh_factor` is given.
            reweigh_factor: Post-hoc correction factor, used instead of
                `allowed_false_negatives`. Must be in [0, 1). A parameter set is
                accepted if the classifier predicts `valid` with a probability above
                `reweigh_factor`, so a large factor rejects more parameter sets.

        Returns:
            Restricted prior with `.sample()` and `.predict()` methods.

        """
        theta_cal = self._first_round_validation_theta
        label_cal = self._first_round_validation_label
        if theta_cal is None or label_cal is None:
            raise ValueError(
                "`restrict_prior()` tunes the classifier threshold on simulations that "
                "the first `train()` holds out. Call `train()` first."
            )
        if classifier is None:
            assert self._classifier is not None, "Classifier must be trained first."
            classifier_ = self._classifier
        else:
            classifier_ = classifier

        classifier_.eval()
        classifier_.zero_grad(set_to_none=True)

        accept_reject_fn = AcceptRejectFunction(
            classifier_,
            theta_cal,
            label_cal,
            allowed_false_negatives=allowed_false_negatives,
            reweigh_factor=reweigh_factor,
        )

        return RestrictedPrior(self._prior, accept_reject_fn)

    def _converged(self, stop_after_epochs: int) -> bool:
        r"""
        Return whether the training converged yet and save best model state so far.

        Checks for improvement in validation performance over previous epochs.

        Args:
            stop_after_epochs: How many fruitless epochs to let pass before stopping.

        Returns:
            Whether the training has stopped improving, i.e. has converged.
        """
        converged = False

        assert self._classifier is not None, "Classifier must be trained first."
        posterior_nn = self._classifier

        # (Re)-start the epoch count with any improvement.
        if self._val_log_prob > self._best_val_log_prob:
            self._best_val_log_prob = self._val_log_prob
            self._epochs_since_last_improvement = 0
            self._best_model_state_dict = deepcopy(posterior_nn.state_dict())
        else:
            self._epochs_since_last_improvement += 1

        # If no validation improvement over many epochs, stop training.
        if self._epochs_since_last_improvement > stop_after_epochs - 1:
            if self._best_model_state_dict is not None:
                posterior_nn.load_state_dict(self._best_model_state_dict)
            converged = True

        return converged


class DensityThresholder:
    r"""True for $\theta$ whose log-probability under `dist` reaches a threshold.

    Args:
        dist: Distribution with `.log_prob()`.
        log_prob_threshold: Lowest log-probability at which $\theta$ is accepted.
    """

    def __init__(self, dist: Any, log_prob_threshold: float) -> None:
        self._dist = dist
        # A float has no device, so the comparison works wherever `dist` is.
        self._log_prob_threshold = log_prob_threshold

    def __call__(self, theta: Tensor) -> Tensor:
        log_probs = log_prob_or_potential(self._dist, theta)
        # Inclusive, since a flat density puts every sample at the threshold, but
        # never at zero density: float rounding can make the threshold -inf.
        return (log_probs >= self._log_prob_threshold) & (log_probs > float("-inf"))

    def to(self, device: Union[str, torch.device]) -> Self:
        """Move `dist` to `device`, if it is a `Distribution` or has `to()`.

        Args:
            device: Device to move `dist` to.

        Returns:
            The thresholder itself.
        """
        self._dist = move_distribution_to_device(self._dist, process_device(device))
        return self


def get_density_thresholder(
    dist: Any,
    quantile: float = 1e-4,
    num_samples_to_estimate_support: int = 1_000_000,
) -> DensityThresholder:
    r"""Return a thresholder of a density at a particular `1-quantile`.

    Reference:
    Deistler et al. (2022): "Truncated proposals for scalable and hassle-free
    simulation-based inference"

    Args:
        dist: Probability distribution to be thresholded, must have `.sample()` and
            `.log_prob()`, or an MCMC or rejection posterior, whose potential is used.
        quantile: The returned function will be `True` for $\theta$ within the
            `1-quantile` high-probability region of the distribution. In other words:
            `quantile` is the fraction of mass that is excluded from `dist`.
        num_samples_to_estimate_support: The number of samples that are drawn from
            `dist` in order to obtain the threshold. Higher values are more accurate
            but slower.

    Returns:
        `DensityThresholder`, a callable which is true for $\theta$ in the
        `1-quantile` high-probability region of `dist`. Its `to()` moves `dist`.

    Raises:
        ValueError: If `quantile` is not in [0, 1),
            `num_samples_to_estimate_support` is smaller than 1, `dist.log_prob()`
            returns more than one value per sample or gives none of its own samples a
            positive density.
    """
    if not 0.0 <= quantile < 1.0 or num_samples_to_estimate_support < 1:
        raise ValueError(
            "`quantile` must be in [0, 1) and `num_samples_to_estimate_support` at "
            f"least 1, got {quantile} and {num_samples_to_estimate_support}."
        )
    samples = dist.sample((num_samples_to_estimate_support,))
    log_probs = log_prob_or_potential(dist, samples)
    if log_probs.numel() != num_samples_to_estimate_support:
        raise ValueError(
            "`dist.log_prob()` must return one value per sample, got shape "
            f"{tuple(log_probs.shape)}. Wrap a batched distribution in "
            "`torch.distributions.Independent`."
        )
    # A 1D distribution can return shape (N, 1), which `torch.sort` would not sort.
    log_probs = log_probs.reshape(-1)
    # NaN sorts last and could become the cutoff at a high quantile.
    log_probs = log_probs[~torch.isnan(log_probs)]
    if not (log_probs > float("-inf")).any():
        raise ValueError(
            "`dist.log_prob()` gives none of its own samples a positive density."
        )
    sorted_log_probs, _ = torch.sort(log_probs)
    log_prob_threshold = sorted_log_probs[int(quantile * log_probs.numel())].item()
    return DensityThresholder(dist, log_prob_threshold)


class AcceptRejectFunction:
    def __init__(
        self,
        classifier: Any,
        validation_theta: Tensor,
        validation_label: Tensor,
        allowed_false_negatives: Optional[float] = None,
        reweigh_factor: Optional[float] = None,
        print_fp_rate: bool = False,
        safety_margin: Optional[Union[str, float]] = "frequentist",
    ) -> None:
        if allowed_false_negatives is None and reweigh_factor is None:
            allowed_false_negatives = 0.0
        if (
            allowed_false_negatives is not None
            and not 0.0 <= allowed_false_negatives < 1.0
        ):
            raise ValueError(
                "`allowed_false_negatives` must be in [0, 1), got "
                f"{allowed_false_negatives}."
            )
        self._classifier = classifier
        self._validation_theta = validation_theta
        self._validation_label = validation_label
        self._allowed_false_negatives = allowed_false_negatives
        self._reweigh_factor = reweigh_factor
        self._print_fp_rate = print_fp_rate
        self._safety_margin = safety_margin

        if allowed_false_negatives is not None and reweigh_factor is not None:
            raise ValueError(
                "Both `allowed_false_negatives` and `reweigh_factor` are set. You can "
                "only set one of them."
            )
        if reweigh_factor is not None and not 0.0 <= reweigh_factor < 1.0:
            raise ValueError(
                f"`reweigh_factor` must be in [0, 1), got {reweigh_factor}. At 1, "
                "every parameter set is rejected."
            )

        valid_val_theta = validation_theta[validation_label.bool()]
        num_valid = valid_val_theta.shape[0]
        if num_valid == 0 and reweigh_factor is None:
            raise ValueError(
                "The validation data hold no valid simulation, so the threshold for "
                "`allowed_false_negatives` cannot be tuned. With "
                "`RestrictionEstimator`, the first `train()` holds out these "
                "simulations for good: create a new `RestrictionEstimator` with at "
                "least two valid simulations, or pass `reweigh_factor`."
            )
        if reweigh_factor is not None:
            # A fixed threshold needs no scores, and the classifier may not accept
            # an empty batch.
            self._classifier_thr = None
        else:
            classifier_device = infer_module_device(
                classifier, str(valid_val_theta.device)
            )
            with torch.no_grad():
                logits = classifier.forward(valid_val_theta.to(classifier_device))
                clf_probs = F.softmax(logits, dim=1)[:, 1]

            if allowed_false_negatives == 0.0:
                if safety_margin is None:
                    self._classifier_thr = torch.min(clf_probs)
                elif isinstance(safety_margin, float):
                    self._classifier_thr = torch.min(clf_probs) - safety_margin
                elif safety_margin == "frequentist":
                    # We seek the minimum classifier output, not the maximum, as it
                    # usually is in the `German Tank Problem`. Hence, we transform the
                    # outputs with (1-output), apply the estimator, and then transform
                    # back.
                    tf_min_val = torch.max(1.0 - clf_probs)
                    tf_estimate = tf_min_val + tf_min_val / num_valid
                    self._classifier_thr = 1.0 - tf_estimate
                else:
                    raise NameError(f"`safety_margin` {safety_margin} not supported.")
            else:
                assert allowed_false_negatives is not None
                quantile_index = floor(num_valid * allowed_false_negatives)
                self._classifier_thr, _ = torch.kthvalue(clf_probs, quantile_index + 1)

        if self._print_fp_rate:
            self.print_false_positive_rate(
                self.__call__, self._validation_theta, self._validation_label
            )

    def __call__(self, theta: Tensor) -> Tensor:
        classifier_device = infer_module_device(self._classifier, str(theta.device))
        dtype = next(self._classifier.parameters(), theta).dtype
        logits = self._classifier.forward(theta.to(classifier_device, dtype))
        pred = F.softmax(logits, dim=1)[:, 1]
        if self._reweigh_factor is None:
            # Inclusive: on the quantile path, the threshold is the
            # (floor(n * a) + 1)-th smallest P(valid) of the n valid validation
            # samples, so `>=` rejects at most floor(n * a) of them. A classifier
            # certain of every valid sample sets it to 1.0.
            predictions = pred >= self._classifier_thr
        else:
            # Reweighing the odds of `pred` = P(valid) by (1 - r) / r and accepting
            # above 0.5 reduces to p * (1 - r) > (1 - p) * r  <=>  p > r.
            predictions = pred > self._reweigh_factor
        return predictions.bool().to(theta.device)

    def print_false_positive_rate(
        self,
        accept_reject_fn: Callable,
        validation_theta: Tensor,
        validation_label: Tensor,
    ) -> float:
        r"""
        Print and return the rate of false positive predictions on the validation set.

        Returns:
            The false positive rate.
        """
        invalid_val_theta = validation_theta[~validation_label.bool()]
        predictions = accept_reject_fn(invalid_val_theta)
        num_false_positives = int(predictions.sum())
        fraction_false_positives = num_false_positives / invalid_val_theta.shape[0]
        print(
            f"Fraction of false positives: "
            f"{num_false_positives} / {invalid_val_theta.shape[0]} = "
            f"{fraction_false_positives:.3f}"
        )
        return fraction_false_positives


class RestrictedPrior(Distribution):
    """Distribution that restricts the prior distribution to a smaller region."""

    def __init__(
        self,
        prior: Distribution,
        accept_reject_fn: Callable,
        posterior: Optional[Any] = None,
        sample_with: str = "rejection",
        device: Optional[str] = None,
    ) -> None:
        r"""Initialize the simulation-informed prior.

        References:
        - Deistler et al. (2022): *Energy-efficient network activity from disparate
        circuit parameters*
        - Deistler et al. (2022): *Truncated proposals for scalable and hassle-free
        simulation-based inference*

        Args:
            prior: Prior distribution, will be used as proposal distribution whose
                samples will be evaluated by the classifier.
            accept_reject_fn: Callable that returns `True` inside the restricted region
                and `False` outside of it.
            posterior: Posterior distribution. Only used as proposal for `sir`.
            sample_with: Either of [`rejection`|`sir`]. Sets that method that is used
                to sample from the restricted prior. If `sir`, youu must have passed
                a `posterior` at initialization.
            device: Deprecated and ignored. The restricted prior uses the device of
                its prior; move it with `to()`.
        """
        super().__init__(validate_args=False)
        self._prior = prior
        self._accept_reject_fn = accept_reject_fn
        self._posterior = posterior  # Only used for SIR.
        self._sample_with = sample_with
        self.acceptance_rate = None  # Only defined for rejection sampling.
        if device is not None:
            warnings.warn(
                "The `device` argument of `RestrictedPrior` is ignored and will be "
                "removed in sbi v0.29.0. The restricted prior uses the device of its "
                "prior; move it with `.to(device)`.",
                FutureWarning,
                stacklevel=2,
            )

    @property
    def _device(self) -> str:
        """Device of the prior's tensors, or the CPU for a prior without tensors."""
        return infer_tensor_device(self._prior) or "cpu"

    @property
    def batch_shape(self) -> torch.Size:
        """Empty, since `log_prob()` returns one value per parameter vector."""
        return torch.Size()

    @property
    def event_shape(self) -> torch.Size:
        """Shape of one sample: the prior's batch and event shape, flattened."""
        shape = getattr(self._prior, "batch_shape", torch.Size()) + getattr(
            self._prior, "event_shape", torch.Size()
        )
        return torch.Size([shape.numel()]) if shape else shape

    def to(self, device: Union[str, torch.device]) -> Self:
        """Move the restricted prior to `device` in place.

        Moves the prior, the posterior used for `sir`, and an accept/reject callable
        that has a `to()` method, e.g. the one from `get_density_thresholder()`. The
        classifier of an `AcceptRejectFunction` stays on its device and evaluates
        parameters from any device.

        Args:
            device: Device to move the restricted prior to.

        Returns:
            The restricted prior itself.
        """
        device = process_device(device)
        # First: a user callable that refuses the device leaves the prior in place.
        self._accept_reject_fn = move_distribution_to_device(
            self._accept_reject_fn, device
        )
        self._prior = move_distribution_to_device(self._prior, device)
        self._posterior = move_distribution_to_device(self._posterior, device)
        self.acceptance_rate = move_tensors(self.acceptance_rate, device)
        return self

    def __setstate__(self, state: dict) -> None:
        """Set the state when being loaded from pickle.

        `torch.load(..., map_location=...)` remaps the tensors but not a device string
        the prior keeps, e.g. that of a `BoxUniform`, so the prior moves to where its
        tensors are. Other objects may not be restored yet, so they are not touched.

        Args:
            state: State to be restored.
        """
        state.pop("_device", None)  # Stored by older versions; now read from the prior.
        self.__dict__.update(state)
        prior_device = infer_tensor_device(self._prior)
        if prior_device is not None:
            self._prior = move_distribution_to_device(self._prior, prior_device)

    def sample(
        self,
        sample_shape: Shape = torch.Size(),
        sample_with: Optional[str] = None,
        max_sampling_batch_size: int = 10_000,
        oversampling_factor: int = 1024,
        save_acceptance_rate: bool = False,
        show_progress_bars: bool = False,
        print_rejected_frac: bool = True,
    ) -> Tensor:
        """
        Return samples from the `RestrictedPrior`.

        Samples are obtained by sampling from the prior, evaluating them under the
        trained classifier (`RestrictionEstimator`) and using only those that were
        accepted.

        Args:
            sample_shape: Shape of the returned samples.
            sample_with: Either of [`rejection`|`sir`]. Sets that method that is used
                to sample from the restricted prior. If `sir`, youu must have passed
                a `posterior` at initialization.
            max_sampling_batch_size: Batch size for drawing samples from the posterior.
                Takes effect only in the second iteration of the loop below, i.e., in
                case of leakage or `num_samples>max_sampling_batch_size`. Larger batch
                size speeds up sampling.
            oversampling_factor: Number of proposed samples for `sir` from which only
                one is selected based on its importance weight.
            save_acceptance_rate: If `True`, the acceptance rate is saved and such that
                it can potentially be used later in `log_prob()`.
            show_progress_bars: Whether to show a progressbar during sampling.
            print_rejected_frac: Whether to print the rejection rate of the restriction
                estimator during sampling.

        Returns:
            Samples from the `RestrictedPrior`.

        Raises:
            RuntimeError: If `sample_with="sir"` and the restriction rejects every
                posterior sample that SIR draws before it gives up.
        """
        # The samplers import `sbi.utils`, so importing them at module level would
        # make every `sbi.utils` import inside `sbi.samplers` a circular import.
        from sbi.samplers import rejection
        from sbi.samplers.importance.sir import sampling_importance_resampling

        num_samples = torch.Size(sample_shape).numel()
        sample_with = self._sample_with if sample_with is None else sample_with

        if num_samples == 0:
            draw_shape = self.batch_shape + self.event_shape
            return torch.empty((*sample_shape, *draw_shape), device=self._device)

        if sample_with == "rejection":
            samples, acceptance_rate = rejection.accept_reject_sample(
                proposal=lambda sample_shape, **kwargs: self._prior.sample(
                    sample_shape
                ),
                accept_reject_fn=self._accept_reject_fn,
                num_samples=num_samples,
                show_progress_bars=show_progress_bars,
                max_sampling_batch_size=max_sampling_batch_size,
                # SIR needs a posterior; `sample()` has no time limit or bypass.
                alternative_method=(
                    "sample_with='sir'" if self._posterior is not None else None
                ),
                suggest_sampling_options=False,
            )
            # NOTE: This currently requires a float acceptance rate. A previous version
            # of accept_reject_sample returned a float. In favour to batched sampling
            # it now returns a tensor.
            acceptance_rate = acceptance_rate.min().item()

            if save_acceptance_rate:
                self.acceptance_rate = torch.as_tensor(acceptance_rate)
            if print_rejected_frac:
                print(
                    f"The `RestrictedPrior` rejected "
                    f"{(1.0 - acceptance_rate) * 100:.1f}% of prior samples. You will "
                    f"get a speed-up of {(1.0 / acceptance_rate - 1.0) * 100:.1f}%."
                )
        elif sample_with == "sir":
            assert self._posterior is not None, (
                "In order to use SIR sampling, you must provide a `posterior`: "
                "`RestrictionEstimator(..., posterior=posterior)`."
            )

            num_samples = torch.Size(sample_shape).numel()

            samples = sampling_importance_resampling(
                lambda theta: self.log_prob(theta, norm_restricted_prior=False),
                proposal=self._posterior,
                num_samples=num_samples,
                num_candidate_samples=oversampling_factor,
                show_progress_bars=show_progress_bars,
                max_sampling_batch_size=max_sampling_batch_size,
            )
        else:
            raise ValueError("Only [rejection | sir] implemented as `method`")

        return samples.reshape((*sample_shape, -1)).to(self._device)

    def log_prob(
        self,
        theta: Tensor,
        norm_restricted_prior: bool = True,
        track_gradients: Optional[bool] = None,
        prior_acceptance_params: Optional[dict] = None,
    ) -> Tensor:
        r"""Returns the log-probability of the restricted prior.

        Args:
            theta: Parameters $\theta$.
            norm_restricted_prior: Whether to enforce a normalized restricted prior
                density. The normalizing factor is calculated via rejection sampling,
                so if you need speedier but unnormalized log probability estimates set
                here `norm_restricted_prior=False`. The returned log probability is set
                to -∞ outside of the restricted prior support regardless of this
                setting.
            track_gradients: Whether the returned tensor supports tracking gradients.
                Defaults to the caller's grad mode, as for a torch distribution. The
                `accept_reject_fn` is always evaluated without gradients.
            prior_acceptance_params: A `dict` of keyword arguments to override the
                default values of `prior_acceptance()`. Possible options are:
                `num_rejection_samples`, `force_update`, `show_progress_bars`,
                `rejection_sampling_batch_size` and `max_num_draws`. These parameters
                only have an effect if `norm_restricted_prior=True`. Without any
                accepted draw, the log probability is NaN inside the restriction.

        Returns:
            `(len(θ),)`-shaped log probability for θ in the support of the restricted
            prior, -∞ (corresponding to 0 probability) outside.
        """
        theta = ensure_theta_batched(torch.as_tensor(theta))
        if track_gradients is None:
            track_gradients = torch.is_grad_enabled()

        with torch.set_grad_enabled(track_gradients):
            # A univariate prior or an `accept_reject_fn` can return shape (N, 1).
            batch_shape = theta.shape[:-1]
            prior_log_prob = log_prob_within_support(self._prior, theta)
            # The restriction is a mask without a gradient. A classifier needs shape
            # (N, dim), but the FNPE iid score passes (N, 1, dim).
            with torch.no_grad():
                accepted = self._accept_reject_fn(theta.reshape(-1, theta.shape[-1]))
                accepted = accepted.bool().reshape(batch_shape)
            masked_log_prob = prior_log_prob.masked_fill(~accepted, float("-inf"))

            if not norm_restricted_prior:
                return masked_log_prob
            # `sbi.inference` imports `sbi.utils`, so it cannot be imported at the top.
            from sbi.inference.posteriors.base_posterior import (
                _normalize_by_support_mass,
            )

            acceptance = self.prior_acceptance(**(prior_acceptance_params or {}))
            return _normalize_by_support_mass(masked_log_prob, acceptance)

    @torch.no_grad()
    def _within_restriction(self, theta: Tensor) -> Tensor:
        """Whether each θ lies in the base prior's support and in the restriction."""
        flat_theta = theta.reshape(-1, theta.shape[-1])
        in_support = within_support(self._prior, flat_theta).reshape(-1)
        candidates = flat_theta[in_support]
        accepted = in_support.clone()
        if candidates.shape[0]:
            accepted[in_support] = self._accept_reject_fn(candidates).bool().reshape(-1)
        return accepted.reshape(theta.shape[:-1])

    @torch.no_grad()
    def prior_acceptance(
        self,
        num_rejection_samples: int = 10_000,
        force_update: bool = False,
        show_progress_bars: bool = False,
        rejection_sampling_batch_size: int = 10_000,
        max_num_draws: Optional[int] = None,
    ) -> Tensor:
        """
        Return the fraction of prior samples accepted by the classifier.

        It draws from the prior until `num_rejection_samples` draws are accepted or
        `max_num_draws` draws are made, and warns if it accepted none. The rate is
        saved and estimated again when these two arguments change.

        Args:
            num_rejection_samples: Number of accepted draws after which the estimate
                stops.
            force_update: Whether to force update the acceptance rate.
            show_progress_bars: Whether to show progress bars during sampling.
            rejection_sampling_batch_size: Batch size for rejection sampling.
            max_num_draws: Number of draws after which the estimate stops, whatever
                it accepted. Defaults to the larger of `num_rejection_samples` and
                1_000_000.

        Returns:
            Tensor of the estimated acceptance rate.
        """
        if max_num_draws is None:
            max_num_draws = max(num_rejection_samples, 1_000_000)
        key = (num_rejection_samples, max_num_draws)
        # A rate saved by `sample()` has no key and is reused, as before.
        if (
            self.acceptance_rate is None
            or force_update
            or getattr(self, "_acceptance_key", key) != key
        ):
            from sbi.samplers.rejection.rejection import count_accepted

            accepted, drawn = count_accepted(
                proposal=lambda num_draws, _: self._prior.sample((num_draws,)),
                accept_reject_fn=self._accept_reject_fn,
                num_xos=1,
                target_accepted=num_rejection_samples,
                max_num_draws=max_num_draws,
                max_sampling_batch_size=rejection_sampling_batch_size,
                show_progress_bars=show_progress_bars,
            )
            if accepted.item() == 0:
                warnings.warn(
                    f"The `RestrictedPrior` accepted none of {drawn.item()} prior "
                    f"draws, so its acceptance is below about {3 / drawn.item():.1e} "
                    "and `log_prob()` is NaN inside the restriction. Raise "
                    "`max_num_draws` to resolve a smaller acceptance.",
                    stacklevel=2,
                )
            self.acceptance_rate = (accepted / drawn).reshape(()).to(self._device)
            self._acceptance_key = key
        return self.acceptance_rate  # type: ignore

    @property
    def mean(self) -> Tensor:
        """Mean of the restricted prior (not implemented)."""
        raise NotImplementedError("Mean is not implemented for RestrictedPrior.")

    @property
    def variance(self) -> Tensor:
        """Variance of the restricted prior (not implemented)."""
        raise NotImplementedError("Variance is not implemented for RestrictedPrior.")

    @property
    def support(self):
        # Return base prior's support or raise an error
        try:
            return self._prior.support
        except AttributeError as e:
            raise NotImplementedError(
                "Support is not implemented for this RestrictedPrior."
            ) from e
