# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import math
from abc import ABC, abstractmethod
from typing import Optional, Protocol, Tuple, TypeVar, Union

import torch
from torch import Tensor, nn

from sbi.neural_nets.embedding_cache import embed_condition

BaseConditionalEstimatorType = TypeVar(
    'BaseConditionalEstimatorType',
    bound=Union["ConditionalEstimator", "MaskedConditionalEstimator"],
    covariant=True,
)

ConditionalEstimatorType = TypeVar(
    'ConditionalEstimatorType',
    bound="ConditionalEstimator",
    covariant=True,
)

MaskedConditionalEstimatorType = TypeVar(
    'MaskedConditionalEstimatorType',
    bound="MaskedConditionalEstimator",
    covariant=True,
)


class ConditionalEstimatorBuildFn(Protocol[ConditionalEstimatorType]):
    """Protocol for a callable that builds a conditional estimator from data."""

    def __call__(self, theta: Tensor, x: Tensor) -> ConditionalEstimatorType:
        """Build an estimator from theta and x, used for shape inference and
        z-scoring. The returned object should be a ``ConditionalEstimator``
        subclass.

        Args:
            theta: Parameter sets.
            x: Simulation outputs.

        Returns:
            A conditional estimator.
        """
        ...


class MaskedConditionalEstimatorBuilder(Protocol[MaskedConditionalEstimatorType]):
    """Protocol for building a neural network from the data for the density
    estimator."""

    def __call__(self, input: Tensor) -> MaskedConditionalEstimatorType:
        """Build a density estimator from theta and x, which is mainly used for infering
        shape and z-scoring. The density estimator should have the methods `.sample()`
        and `.log_prob()`. The function should return an inheritance
        of `ConditionalEstimator`.

        Args:
            theta: Parameter sets.
            x: Simulation outputs.

        Returns:
            Density Estimator.
        """
        ...


class ConditionalEstimator(nn.Module, ABC):
    r"""Base class for conditional estimators that estimate properties of
    distributions conditional on an input.

    For example, this can be:
    - Conditional density estimator of the posterior $p(\theta|x)$.
    - Conditional density estimator of the likelihood $p(x|\theta)$.
    - Conditional vector field estimator e.g. $\nabla_\theta \log p(\theta|x)$.

    Subclasses of ConditionalEstimator should implement the ``loss(input, condition)``
    method to be compatible with sbi's training procedures.
    """

    def __init__(self, input_shape: Tuple, condition_shape: Tuple) -> None:
        r"""Construct a conditional estimator given shapes.

        Args:
            input_shape: Event shape of the input at which the density is being
                evaluated (and which is also the event_shape of samples).
            condition_shape: Shape of the condition.
        """
        super().__init__()
        self._input_shape = torch.Size(input_shape)
        self._condition_shape = torch.Size(condition_shape)

    @property
    def input_shape(self) -> torch.Size:
        r"""Return the input shape."""
        return self._input_shape

    @property
    def condition_shape(self) -> torch.Size:
        r"""Return the condition shape."""
        return self._condition_shape

    @abstractmethod
    def loss(self, input: Tensor, condition: Tensor, **kwargs) -> Tensor:
        r"""Return the loss for training the estimator.

        Args:
            input: Inputs to evaluate the loss on of shape
                `(batch_dim, *input_event_shape)`.
            condition: Conditions of shape `(batch_dim, *event_shape_condition)`.

        Returns:
            Loss of shape (batch_dim,)
        """
        pass

    def _check_condition_shape(self, condition: Tensor):
        r"""This method checks whether the condition has the correct shape.

        Args:
            condition: Conditions of shape `(batch_dim, *event_shape_condition)`.

        Raises:
            ValueError: If the condition has a dimensionality that does not match
                        the expected input dimensionality.
            ValueError: If the shape of the condition does not match the expected
                        input dimensionality.
        """
        exp_condition_shape = self.condition_shape
        if len(condition.shape) < len(exp_condition_shape):
            raise ValueError(
                "Dimensionality of condition is too small and does not match the "
                f"expected dimensionality {len(exp_condition_shape)}. It should "
                f"be compatible with condition_shape {exp_condition_shape}."
            )
        else:
            condition_shape = condition.shape[
                condition.dim() - len(self.condition_shape) :
            ]
            if condition_shape != exp_condition_shape:
                raise ValueError(
                    f"Shape of condition {condition_shape} does not match the "
                    f"expected input dimensionality {exp_condition_shape}, as "
                    "provided by condition_shape. Please reshape it accordingly."
                )

    def _check_input_shape(self, input: Tensor):
        r"""This method checks whether the input has the correct shape.

        Args:
            input: Inputs to evaluate the log probability on of shape
                    `(sample_dim_input, batch_dim_input, *event_shape_input)`.

        Raises:
            ValueError: If the input has a dimensionality that does not match
                        the expected input dimensionality.
            ValueError: If the shape of the input does not match the expected
                        input dimensionality.
        """
        input_shape = input.shape
        exp_input_shape = self.input_shape
        if len(input_shape) < len(exp_input_shape):
            raise ValueError(
                "Dimensionality of input is too small and does not match the "
                f"expected dimensionality {len(exp_input_shape)}. It should "
                f"be compatible with the provided input_shape {exp_input_shape}."
            )
        else:
            input_shape = input.shape[input.dim() - len(self.input_shape) :]
            if input_shape != exp_input_shape:
                raise ValueError(
                    f"Shape of input {input_shape} does not match the "
                    f"expected input dimensionality {exp_input_shape}, as "
                    "provided by input_shape. Please reshape it accordingly."
                )

    def _broadcast_and_align(
        self, input: Tensor, condition: Tensor
    ) -> Tuple[Tensor, Tensor, int]:
        r"""Ensure input has sample_dim, broadcast batch dims, and expand both.

        Args:
            input: Inputs of shape `(sample_dim, batch_dim, *input_event_shape)`
                or `(batch_dim, *input_event_shape)`.
            condition: Conditions of shape `(batch_dim, *condition_event_shape)`
                or `(sample_dim, batch_dim, *condition_event_shape)`.

        Returns:
            input: Expanded to `(sample_dim, batch_dim, *input_event_shape)`.
            condition: Expanded to `(sample_dim, batch_dim, *condition_event_shape)`.
            batch_dim: The broadcast batch dimension.

        Raises:
            ValueError: If `input` or `condition` does not end in its event shape.
        """
        self._check_input_shape(input)
        self._check_condition_shape(condition)
        input_event_dims = len(self.input_shape)
        condition_event_dims = len(self.condition_shape)

        # Add sample_dim=1 if input lacks it.
        if input.dim() <= input_event_dims + 1:
            input = input.unsqueeze(0)

        sample_dim = input.shape[0]
        input_batch_dim = input.shape[1]

        # Detect whether condition has a sample_dim.
        condition_has_sample_dim = condition.dim() > condition_event_dims + 1
        if condition_has_sample_dim:
            condition_batch_dim = condition.shape[1]
        else:
            condition_batch_dim = condition.shape[0]

        # Broadcast batch dimensions with an informative error.
        try:
            batch_dim = torch.broadcast_shapes(
                (input_batch_dim,), (condition_batch_dim,)
            )[0]
        except RuntimeError as err:
            raise RuntimeError(
                "Expected `input` and `condition` to have broadcastable batch "
                "dimensions: their batch sizes must match, or one of them must be 1. "
                f"Got input={input_batch_dim} and condition={condition_batch_dim}."
            ) from err

        input = input.expand(sample_dim, batch_dim, *self.input_shape)

        if condition_has_sample_dim:
            condition = condition.expand(sample_dim, batch_dim, *self.condition_shape)
        else:
            condition = (
                condition.expand(batch_dim, *self.condition_shape)
                .unsqueeze(0)
                .expand(sample_dim, batch_dim, *self.condition_shape)
            )

        return input, condition, batch_dim


class MaskedConditionalEstimator(nn.Module, ABC):
    r"""Base class for masked conditional estimators that estimate properties of
    distributions conditional on an input.

    For example, this can be:
    - Masked conditional density estimator of the posterior $p(\theta|x)$.
    - Masked conditional density estimator of the likelihood $p(x|\theta)$.
    - Masked conditional vector field estimator e.g. $\nabla_\theta \log p(\theta|x)$.

    Subclasses of ConditionalEstimator should implement the
    ``loss(input, condition_mask, edge_mask, condition)`` method
    to be compatible with sbi's training procedures.
    """

    def __init__(self, input_shape: Tuple) -> None:
        r"""Construct a masked conditional estimator given input shape.

        Args:
            input_shape: Event shape of the input at which the density is being
                evaluated (and which is also the event_shape of samples).
        """
        super().__init__()
        self._input_shape = torch.Size(input_shape)

    @property
    def input_shape(self) -> torch.Size:
        r"""Return the input shape."""
        return self._input_shape

    @abstractmethod
    def loss(
        self,
        input: Tensor,
        condition_mask: Optional[Tensor],
        edge_mask: Optional[Tensor],
        **kwargs,
    ) -> Tensor:
        r"""Return the loss for training the estimator.

        Args:
            input: Inputs to evaluate the loss on of shape
                `(batch_dim, *input_event_shape)`.

        Returns:
            Loss of shape (batch_dim,)
        """
        pass

    def _check_input_shape(self, input: Tensor):
        r"""This method checks whether the input has the correct shape.

        Args:
            input: Inputs to evaluate the log probability on of shape
                    `(sample_dim_input, batch_dim_input, *event_shape_input)`.

        Raises:
            ValueError: If the input has a dimensionality that does not match
                        the expected input dimensionality.
            ValueError: If the shape of the input does not match the expected
                        input dimensionality.
        """
        input_shape = input.shape
        exp_input_shape = self.input_shape
        if len(input_shape) < len(exp_input_shape):
            raise ValueError(
                "Dimensionality of input is too small and does not match the "
                f"expected dimensionality {len(exp_input_shape)}. It should "
                f"be compatible with the provided input_shape {exp_input_shape}."
            )
        else:
            input_shape = input.shape[-len(self.input_shape) :]
            if input_shape != exp_input_shape:
                raise ValueError(
                    f"Shape of input {input_shape} does not match the "
                    f"expected input dimensionality {exp_input_shape}, as "
                    "provided by input_shape. Please reshape it accordingly."
                )


class ConditionalDensityEstimator(ConditionalEstimator):
    r"""Base class for conditional density estimators.

    The density estimator class is a wrapper around neural networks that allows to
    evaluate the `log_prob`, `sample`, and provide the `loss` of $\theta,x$ pairs. Here
    $\theta$ would be the `input` and $x$ would be the `condition`.

    Note:
        We assume that the input to the density estimator is a tensor of shape
        `(sample_dim, batch_dim, *input_shape)`, where `input_shape` is the
        dimensionality of the input. The condition is a tensor of shape
        `(batch_size, *condition_shape)`, where `condition_shape` is the shape of
        the condition tensor.

    """

    def __init__(
        self, net: nn.Module, input_shape: torch.Size, condition_shape: torch.Size
    ) -> None:
        r"""Base class for density estimators.

        Args:
            net: Neural network or any parameterized model that is used to estimate the
                probability density of the input given a condition.
            input_shape: Event shape of the input at which the density is being
                evaluated (and which is also the event_shape of samples).
            condition_shape: Shape of the condition.
        """
        super().__init__(input_shape, condition_shape)
        self.net = net

    @property
    def embedding_net(self) -> Optional[nn.Module]:
        r"""Return the embedding network if it exists."""
        return None

    def _broadcast_and_embed(
        self, input: Tensor, condition: Tensor
    ) -> Tuple[Tensor, Tensor]:
        r"""Embed the condition at its own batch size, then broadcast the embedding.

        Expanding the condition before embedding it would push a fixed condition
        (e.g. one `x_o` evaluated at many `theta`) through the embedding net once
        per input. Embedding first and expanding the embedding gives the same
        values at a fraction of the cost. An embedding net in training mode still
        embeds the expanded condition, because batch norm and dropout depend on the
        rows of the batch.

        Args:
            input: Inputs of shape `(sample_dim, batch_dim, *input_event_shape)`
                or `(batch_dim, *input_event_shape)`.
            condition: Conditions of shape `(batch_dim, *condition_event_shape)`
                or `(sample_dim, batch_dim, *condition_event_shape)`.

        Returns:
            input: Expanded to `(sample_dim, batch_dim, *input_event_shape)`.
            embedded_condition: Embedded condition, flattened to one feature
                dimension and expanded to `(sample_dim, batch_dim, num_features)`.
        """
        input, expanded_condition, batch_dim = self._broadcast_and_align(
            input, condition
        )
        sample_dim = input.shape[0]
        embedding_net = self.embedding_net
        if embedding_net is None:
            embedding_net = nn.Identity()
        if embedding_net.training:
            # Batch norm and dropout depend on the rows of the batch, so training
            # embeds one condition per input, as without broadcasting.
            condition = expanded_condition

        if condition.dim() > len(self.condition_shape) + 1:  # Has a sample_dim.
            leading_shape = condition.shape[:2]
            condition = condition.reshape(-1, *self.condition_shape)
        else:
            leading_shape = (1, condition.shape[0])
        embedded = embed_condition(embedding_net, condition)
        num_features = math.prod(embedded.shape[1:])  # `-1` fails on empty batches.
        embedded = embedded.reshape(*leading_shape, num_features)
        return input, embedded.expand(sample_dim, batch_dim, num_features)

    @abstractmethod
    def log_prob(self, input: Tensor, condition: Tensor, **kwargs) -> Tensor:
        r"""Return the log probabilities of the inputs given a condition or multiple
        i.e. batched conditions.

        Args:
            input: Inputs to evaluate the log probability on of shape
                    `(sample_dim, batch_dim, *event_shape_input)` or
                    `(batch_dim, *event_shape_input)`.
            condition: Conditions of shape
                `(batch_dim, *event_shape_condition)` or
                `(sample_dim, batch_dim, *event_shape_condition)`.

        Returns:
            Sample-wise log probabilities, shape `(sample_dim, batch_dim)`.
            Batch dimensions of input and condition are broadcast.
        """

        pass

    @abstractmethod
    def loss(self, input: Tensor, condition: Tensor, **kwargs) -> Tensor:
        r"""Return the loss for training the density estimator.

        Args:
            input: Inputs to evaluate the loss on of shape
                `(batch_dim, *input_event_shape)`.
            condition: Conditions of shape `(batch_dim, *event_shape_condition)`.

        Returns:
            Loss of shape (batch_dim,)
        """

        pass

    @abstractmethod
    def sample(self, sample_shape: torch.Size, condition: Tensor, **kwargs) -> Tensor:
        r"""Return samples from the density estimator.

        Args:
            sample_shape: Shape of the samples to return.
            condition: Conditions of shape `(batch_dim, *event_shape_condition)`.

        Returns:
            Samples of shape `(*sample_shape, batch_dim, *event_shape_input)`.
        """

        pass

    def sample_and_log_prob(
        self, sample_shape: torch.Size, condition: Tensor, **kwargs
    ) -> Tuple[Tensor, Tensor]:
        r"""Return samples and their density from the density estimator.

        Args:
            sample_shape: Shape of the samples to return.
            condition: Conditions of shape `(batch_dim, *event_shape_condition)`.

        Returns:
            Samples and associated log probabilities.

        Note:
            For some density estimators, computing log_probs for samples is
            more efficient than computing them separately. This method should
            then be overwritten to provide a more efficient implementation.
        """

        samples = self.sample(sample_shape, condition, **kwargs)
        log_probs = self.log_prob(samples, condition, **kwargs)
        return samples, log_probs


class BaseConditionalVectorFieldEstimator:
    """Mixin for conditional vector field estimators."""

    _mean_base: Tensor
    _std_base: Tensor
    _embedding_net: nn.Module
    t_min: float
    t_max: float

    # When implementing custom estimators,
    # the following properties should be set:

    # Whether the score is defined for this estimator.
    # Required for gradient-based methods.
    # It should be set to True only if score is implemented.
    SCORE_DEFINED: bool = True

    # Whether the SDE functions - score, drift and diffusion -
    # are defined for this estimator.
    # Required for SDE sampling.
    SDE_DEFINED: bool = True

    # Whether the marginals are defined for this estimator.
    # Required for iid methods.
    # It should be set to True only if mean_t_fn and std_fn are implemented.
    MARGINALS_DEFINED: bool = True

    # -------------------------- BASE DISTRIBUTION METHODS --------------------------

    # We assume that the base distribution is a Gaussian distribution
    # and that it is the same for ODE and SDE.

    @property
    def mean_base(self) -> Tensor:
        r"""Mean of the base distribution (the initial noise at time t=T)."""
        return self._mean_base

    @property
    def std_base(self) -> Tensor:
        r"""Standard deviation of the base distribution
        (the initial noise at time t=T)."""
        return self._std_base

    @property
    def embedding_net(self) -> nn.Module:
        r"""Return the embedding network if it exists."""
        return self._embedding_net

    # -------------------------- MEAN AND STD FUNCTIONS --------------------------

    def mean_t_fn(self, times: Tensor) -> Tensor:
        r"""Linear coefficient mean_t of the perturbation kernel expectation
        :math:`\mu_t(t) = E[\text{inputs}_t | \text{inputs}_0] = \text{mean}_t(t)
            \cdot \text{inputs}_0`
        specifying the "mean factor" at a given time, which is always multiplied by
        :math:`\text{inputs}_0` to get the mean of the noise distribution, i.e.,
        :math:`p(\text{inputs}_t | \text{inputs}_0) = N(\text{inputs}_t;
                \text{mean}_t(t)*\text{inputs}_0, \text{std}_t(t)).`

        Args:
            times: SDE time variable in [0,1].

        Raises:
            NotImplementedError: Mean_t is not implemented for this estimator.
        """
        raise NotImplementedError("Mean_t is not implemented for this estimator.")

    def std_fn(self, times: Tensor) -> Tensor:
        r"""Standard deviation function std_t(t) of the perturbation kernel at a given
            time,

        .. math::
            p(\text{inputs}_t | \text{inputs}_0) = N(\text{inputs}_t; \text{mean}_t(t)
            \cdot \text{inputs}_0, \text{std}_t(t)^2).

        Args:
            times: SDE time variable in [0,1].

        Raises:
            NotImplementedError: Std_t is not implemented for this estimator.
        """
        raise NotImplementedError("Std_t is not implemented for this estimator.")

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        r"""Drift function :math:`f(t)` of the vector field estimator.

        The drift function :math:`f(t)` and diffusion function :math:`\g(t)`
        enable SDE sampling:

        .. math::
            d\text{inputs}_t = [f(t) - g(t)^2 \nabla_{\text{inputs}_t}
                \log p(\text{inputs}_t | x_o)]dt + \g(t) dW_t

        where :math:`dW_t` is the Wiener process.


        Args:
            input: input parameters :math:`\text{inputs}_t`.
            times: SDE time variable in [0,1].

        Raises:
            NotImplementedError: Drift is not implemented for this estimator.

        """
        raise NotImplementedError("Drift is not implemented for this estimator.")

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        r"""Diffusion function :math:`\g(t)` of the vector field estimator.

        The drift function :math:`f(t)` and diffusion function :math:`\g(t)`
        enable SDE sampling:

        .. math::
            d\text{inputs}_t = [f(t) - g(t)^2 \nabla_{\text{inputs}_t}
                \log p(\text{inputs}_t | x_o)]dt + \g(t) dW_t

        where :math:`dW_t` is the Wiener process.

        Args:
            input: input parameters :math:`\text{inputs}_t`.
            times: SDE time variable in [0,1].

        Raises:
            NotImplementedError: Diffusion is not implemented for this estimator.
        """
        raise NotImplementedError("Diffusion is not implemented for this estimator.")

    # -------------------------- SCHEDULE METHODS --------------------------

    def train_schedule(
        self,
        num_samples: int,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
    ) -> Tensor:
        """Sample times used during training."""
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max

        return (
            torch.rand(num_samples, device=self._mean_base.device) * (t_max - t_min)
            + t_min
        )

    def solve_schedule(
        self,
        num_steps: int,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
    ) -> Tensor:
        """Return a deterministic decreasing time grid in [t_max, t_min]."""
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max

        return torch.linspace(t_max, t_min, num_steps, device=self._mean_base.device)


class ConditionalVectorFieldEstimator(
    ConditionalEstimator, BaseConditionalVectorFieldEstimator, ABC
):
    r"""Base class for vector field estimators. That primarily includes
    score-based and flow matching models.

    The vector field estimator class is a wrapper around neural networks that allows to
    evaluate the `vector_field`, and provide the `loss` of $\theta,x_o$ pairs. Here
    $\theta$ would be the `input` and $x_o$ would be the `condition`.

    Note:
        We assume that the input to the density estimator is a tensor of shape
        `(sample_dim, batch_dim, *input_shape)`, where `input_shape` is the
        dimensionality of the input. The condition is a tensor of shape
        `(batch_dim, *condition_shape)`, where `condition_shape` is the shape of
        the condition tensor.
    """

    def __init__(
        self,
        net: nn.Module,
        input_shape: torch.Size,
        condition_shape: torch.Size,
        t_min: float = 0.0,
        t_max: float = 1.0,
        embedding_net: Optional[nn.Module] = None,
        mean_base: Union[float, Tensor] = 0.0,
        std_base: Union[float, Tensor] = 1.0,
        compose_shift: Optional[Tensor] = None,
        compose_scale: Optional[Tensor] = None,
    ) -> None:
        r"""Base class for vector field estimators.

        Args:
            net: Neural network.
            input_shape: Shape of the input.
            condition_shape: Shape of the condition. If not provided, it will assume a
                            1D input.
            t_min: Minimum time for the vector field estimator.
            t_max: Maximum time for the vector field estimator.
            embedding_net: Embedding network, if provided, it will be used to embed the
                condition.
            mean_base: Mean of the base distribution.
            std_base: Standard deviation of the base distribution.
            compose_shift: Mean of the modeled variable in its original
                coordinates, used in `z = (input - compose_shift) / compose_scale`.
                Given together with `compose_scale`.
            compose_scale: Positive scale of the modeled variable in its original
                coordinates, given together with `compose_shift`.
        """
        super().__init__(input_shape, condition_shape)
        self.net = net

        # We assume that the time range is the same for ODE and SDE.
        self.t_min = t_min
        self.t_max = t_max

        # We assume that the base distribution is a Gaussian distribution
        # and that it is the same for ODE and SDE.
        # We store the mean and std of the base distribution in buffers
        # to transfer them to the device automatically when the model is moved.
        self.register_buffer(
            "_mean_base", torch.empty(1, *self.input_shape).fill_(mean_base)
        )
        self.register_buffer(
            "_std_base", torch.empty(1, *self.input_shape).fill_(std_base)
        )
        self._embedding_net = (
            embedding_net if embedding_net is not None else nn.Identity()
        )

        # Boundary affine for estimators trained and sampled in standardized space.
        self.register_buffer(
            "_theta_shift", torch.zeros(1, *self.input_shape, dtype=torch.float32)
        )
        self.register_buffer(
            "_theta_scale", torch.ones(1, *self.input_shape, dtype=torch.float32)
        )
        self.register_buffer(
            "_compose_standardization", torch.tensor(False), persistent=True
        )
        if (compose_shift is None) != (compose_scale is None):
            raise ValueError(
                "`compose_shift` and `compose_scale` have to be given together."
            )
        if compose_shift is not None and compose_scale is not None:
            shift = compose_shift.reshape(1, *self.input_shape).float()
            scale = compose_scale.reshape(1, *self.input_shape).float()
            self._validate_compose_affine(shift, scale)
            self._theta_shift.copy_(shift)
            self._theta_scale.copy_(scale)
            self._compose_standardization.fill_(True)

    @staticmethod
    def _validate_compose_affine(shift: Tensor, scale: Tensor) -> None:
        if not torch.isfinite(shift).all():
            raise ValueError("`compose_shift` must contain only finite values.")
        if not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError(
                "`compose_scale` must contain only finite, strictly positive values."
            )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        r"""Load legacy checkpoints as compose-off and reject partial affines."""
        compose_names = ("_theta_shift", "_theta_scale", "_compose_standardization")
        present = [n for n in compose_names if prefix + n in state_dict]
        if present and len(present) != len(compose_names):
            missing = [n for n in compose_names if prefix + n not in state_dict]
            raise RuntimeError(
                "Partial composed-standardization checkpoint: present "
                f"{[prefix + n for n in present]} but missing "
                f"{[prefix + n for n in missing]}. Refusing to inject identity "
                "defaults for the missing buffers (that would silently produce a "
                "wrong affine). Load a checkpoint with either all three compose "
                "buffers or none of them."
            )
        if not present:
            state_dict[prefix + "_theta_shift"] = torch.zeros_like(self._theta_shift)
            state_dict[prefix + "_theta_scale"] = torch.ones_like(self._theta_scale)
            state_dict[prefix + "_compose_standardization"] = torch.tensor(
                False, device=self._compose_standardization.device
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if self.compose_enabled:
            self._validate_compose_affine(self._theta_shift, self._theta_scale)
        self._check_compose_internal_stats_unit()
        baseline_check = getattr(self, "_check_compose_baseline_compatible", None)
        if baseline_check is not None:
            baseline_check()

    @abstractmethod
    def forward(
        self, input: Tensor, condition: Tensor, time: Tensor, **kwargs
    ) -> Tensor:
        r"""Forward pass of the score estimator.

        Args:
            input: Input variable :math:`\theta_t`.
            condition: Conditioning variable :math:`x_o`.

        Raises:
            NotImplementedError: This method should be implemented by sub-classes.
        """
        raise NotImplementedError("forward is not implemented for this estimator.")

    @property
    def compose_enabled(self) -> bool:
        r"""Whether composed standardization is active."""
        return bool(getattr(self, "_compose_standardization", False))

    def to_z(self, theta: Tensor) -> Tensor:
        r"""Map original-space parameters to standardized space."""
        return (theta - self._theta_shift) / self._theta_scale

    def from_z(self, z: Tensor) -> Tensor:
        r"""Map standardized parameters back to original space."""
        return self._theta_shift + self._theta_scale * z

    def log_abs_det(self) -> Tensor:
        r"""Return the log absolute determinant of the z-to-theta affine."""
        return torch.log(self._theta_scale).sum()

    def _check_compose_internal_stats_unit(self) -> None:
        r"""Require unit internal statistics when the boundary affine is active."""
        if not self.compose_enabled:
            return
        if not ((self.mean_0 == 0).all() and (self.std_0 == 1).all()):
            raise ValueError(
                "compose_standardization is enabled but the internal input-norm "
                "stats mean_0/std_0 are not unit (0/1)."
            )

    # -------------------------- ODE METHODS --------------------------

    @abstractmethod
    def ode_fn(self, input: Tensor, condition: Tensor, times: Tensor) -> Tensor:
        r"""ODE flow function :math:`v(\theta_t, t, x_o)` of the vector field estimator.

        The target distribution can be sampled from by solving the following ODE:

        .. math::
            d\theta_t = v(\theta_t, t; x_o) dt

        with initial :math:`\theta_1` sampled from the base distribution.

        Args:
            input: variable whose distribution is estimated.
            condition: Conditioning variable.
            times: Time.

        Raises:
            NotImplementedError: This method should be implemented by sub-classes.
        """
        raise NotImplementedError("ODE is not implemented for this estimator.")

    # -------------------------- SDE METHODS --------------------------

    def score(self, input: Tensor, condition: Tensor, t: Tensor) -> Tensor:
        r"""Time-dependent score function

        .. math::
            s(t, \theta_t; x_o) = \nabla_{\theta_t} \log p(\theta_t | x_o)

        Args:
            input: Input parameters :math:`\theta_t`.
            condition: Conditioning variable :math:`x_o`.
            t: Time.

        Raises:
            NotImplementedError: Score is not implemented for this estimator.
        """
        raise NotImplementedError("Score is not implemented for this estimator.")


class MaskedConditionalVectorFieldEstimator(
    MaskedConditionalEstimator, BaseConditionalVectorFieldEstimator, ABC
):
    r"""Base class for masked vector field estimators. That primarily includes
    score-based and flow matching models.

    The vector field estimator class is a wrapper around neural networks that allows to
    evaluate the `masked_vector_field`, and provide the `loss` of inputs over masks.

    Note:
        We assume that the input to the density estimator is a tensor of shape
        (sample_dim, batch_dim, *input_shape), where input_shape is the dimensionality
        of the input.
    """

    def __init__(
        self,
        net: nn.Module,
        input_shape: torch.Size,
        t_min: float = 0.0,
        t_max: float = 1.0,
        embedding_net: Optional[nn.Module] = None,
        mean_base: float = 0.0,
        std_base: float = 1.0,
    ) -> None:
        r"""Base class for masked vector field estimators.

        Args:
            net: Neural network.
            input_shape: Shape of the input.
            t_min: Minimum time for the vector field estimator.
            t_max: Maximum time for the vector field estimator.
            mean_base: Mean of the base distribution.
            std_base: Standard deviation of the base distribution.
        """
        super().__init__(input_shape)
        self.net = net

        # We assume that the time range is the same for ODE and SDE.
        self.t_min = t_min
        self.t_max = t_max

        # We store the mean and std of the base distribution in buffers
        # to transfer them to the device automatically when the model is moved.
        self.register_buffer(
            "_mean_base", torch.empty(1, *self.input_shape).fill_(mean_base)
        )
        self.register_buffer(
            "_std_base", torch.empty(1, *self.input_shape).fill_(std_base)
        )
        self._embedding_net = (
            embedding_net if embedding_net is not None else nn.Identity()
        )

    def build_conditional_vector_field_estimator(
        self, fixed_condition_mask: Tensor, fixed_edge_mask: Optional[Tensor]
    ) -> ConditionalVectorFieldEstimator:
        """Returns a callable that behaves like a ConditionalVectorFieldEstimator
        for a fixed condition_mask and edge_mask.
        """

        return MaskedConditionalVectorFieldEstimatorWrapper(
            self, fixed_condition_mask, fixed_edge_mask
        )

    @abstractmethod
    def forward(
        self,
        input: Tensor,
        time: Tensor,
        condition_mask: Tensor,
        edge_mask: Optional[Tensor],
        **kwargs,
    ) -> Tensor:
        r"""Forward pass of the masked conditional vector field estimator.

        Args:
            input: Input variables of shape (batch_dim, *input_shape).
            time: Time variable tensor.
            condition_mask: Mask tensor indicating observed/latent nodes.
            edge_mask: Mask tensor indicating edges in the graph.
            **kwargs: Additional keyword arguments.
        """
        raise NotImplementedError("forward is not implemented for this estimator.")

    # -------------------------- ODE METHODS --------------------------

    @abstractmethod
    def ode_fn(
        self,
        input: Tensor,
        times: Tensor,
        condition_mask: Tensor,
        edge_mask: Optional[Tensor],
    ) -> Tensor:
        r"""ODE flow function :math:`v(\text{inputs}_t, t, x_o)`
            of the vector field estimator.

        The target distribution can be sampled from by solving the following ODE:

        .. math::
            d\text{inputs}_t = v(\text{inputs}_t, t; x_o) dt

        with initial :math:`\text{inputs}_1` sampled from the base distribution.

        Args:
            input: variable whose distribution is estimated.
            t: Time.

        Raises:
            NotImplementedError: This method should be implemented by sub-classes.
        """
        raise NotImplementedError("ODE is not implemented for this estimator.")

    # -------------------------- SDE METHODS --------------------------

    def score(
        self,
        input: Tensor,
        t: Tensor,
        condition_mask: Tensor,
        edge_mask: Optional[Tensor],
    ) -> Tensor:
        r"""Time-dependent score function

        .. math::
            s(t, \text{inputs}_t; x_o) = \nabla_{\text{inputs}_t}
                \log p(\text{inputs}_t | x_o)

        Args:
            input: Input parameters :math:`\text{inputs}_t`.
            t: Time.

        Raises:
            NotImplementedError: Score is not implemented for this estimator.
        """
        raise NotImplementedError("Score is not implemented for this estimator.")


class MaskedConditionalVectorFieldEstimatorWrapper(ConditionalVectorFieldEstimator):
    r"""Wrapper to adapt masked conditional vector field estimator
    to a conditional vector field estimator interface.

    This wrapper adapts a MaskedConditionalVectorFieldEstimator to the
    ConditionalVectorFieldEstimator interface by taking a fixed edge and condition
    mask. It assembles the input and condition tensors into the full input expected
    by the masked estimator, calls the masked estimator, and then disassembles the
    output to return only the relevant latent part. This allows using a masked estimator
    as if it were a standard conditional estimator for a fixed mask configuration.

    More specifically, this Wrapper:
        1. Flatten inputs removing the trailing feature dimension (if present)
            - Remind that here we are assuming tensors of shape (B, T, F) meaning
              (batch_dim, num_nodes, features) or (B, T) (where F is assumed to be 1)
            - More generally, of shape (..., T, F) and (..., T) if other than batch_dim
              we also have others such as sample_dim.
        2. Assembles the full input tensor expected by the masked estimator
            by placing the provided latent inputs and observed conditions
            in a single tensor compatible with the masked estimator.
        3. Disassembles the output tensor from the masked estimator to return
            only the relevant latent part.
    """

    def __init__(
        self,
        original_estimator: MaskedConditionalVectorFieldEstimator,
        fixed_condition_mask: Tensor,
        fixed_edge_mask: Optional[Tensor] = None,
    ):
        r"""Base class for masked vector field estimator wrapper to adapt it to a
        vector field estimator API.

        Args:
            original_estimator: The MaskedConditionalVectorFieldEstimator instance
                to wrap.
            fixed_condition_mask: 1D tensor indicating which nodes are
                observed/conditioned on (1) or latent/to be inferred (0).
            fixed_edge_mask: 2D tensor indicating dependencies among input
              variables

                - `True` (or `1`): variable `i` depends on variable `j`, i.e., node `i`
                  attends to node `j` (`edge_mask[i, j]`). For a DAG edge `j -> i`,
                  set `edge_mask[i, j] = True`. Self-edges are always added.
                - `False` (or `0`): No edge exists.
                - if None, it will be equivalent to a full attention (i.e., full ones)
                  mask, we suggest you to use None instead of ones
                  to save memory resources

        """
        # Obtain dimensinality of trailing dimensions
        # and check wheter the feature dimension (F) was provided
        T = original_estimator.input_shape[0]
        if len(original_estimator.input_shape) == 2:
            F = original_estimator.input_shape[1]
            self.is_features_dim_missing = False
        else:
            F = 1
            self.is_features_dim_missing = True

        # Input checks for fixed_condition_mask
        if fixed_condition_mask.dim() != 1:
            raise ValueError(
                f"fixed_condition_mask must be 1-dimensional, got shape "
                f"{fixed_condition_mask.shape}."
            )
        if fixed_condition_mask.shape[0] != T:
            raise ValueError(
                f"fixed_condition_mask must have length {T} "
                f"(matching input_shape[0]), got {fixed_condition_mask.shape[0]}."
            )
        if not torch.all((fixed_condition_mask == 0) | (fixed_condition_mask == 1)):
            raise ValueError(
                "fixed_condition_mask must be boolean (0 or 1, True or False) "
                "for all entries."
            )

        # Input checks for fixed_edge_mask
        if fixed_edge_mask is not None:
            if fixed_edge_mask.dim() != 2:
                raise ValueError(
                    f"fixed_edge_mask must be 2-dimensional, got shape "
                    f"{fixed_edge_mask.shape}."
                )
            if fixed_edge_mask.shape[0] != T or fixed_edge_mask.shape[1] != T:
                raise ValueError(
                    f"fixed_edge_mask must have shape ({T}, {T}), got "
                    f"{fixed_edge_mask.shape}."
                )
            if not torch.all((fixed_edge_mask == 0) | (fixed_edge_mask == 1)):
                raise ValueError(
                    "fixed_edge_mask must be boolean (0 or 1, True or False) "
                    "for all entries."
                )

        # Count number of latent and observed nodes
        num_latent = int(torch.sum(fixed_condition_mask == 0).item())
        num_observed = int(torch.sum(fixed_condition_mask == 1).item())

        # Since the rest of sbi interface is not designed to handle
        # the trailing F dimension, we flatten the input and condition tensors
        # Indeed, one of the tasks of this class is to return tensors that lose
        # such trailing dimension F (if present) so that sbi can handle them
        self._new_input_shape = torch.Size((num_latent * F,))
        self._new_condition_shape = torch.Size((num_observed * F,))

        super().__init__(
            net=original_estimator.net,
            input_shape=self._new_input_shape,
            condition_shape=self._new_condition_shape,
            t_min=original_estimator.t_min,
            t_max=original_estimator.t_max,
        )

        self.SCORE_DEFINED = original_estimator.SCORE_DEFINED
        self.SDE_DEFINED = original_estimator.SDE_DEFINED
        self.MARGINALS_DEFINED = original_estimator.MARGINALS_DEFINED

        # Save helpful attributes for later
        self._original_T = T
        self._original_F = F
        self._num_latent = num_latent
        self._num_observed = num_observed

        self._original_estimator = original_estimator

        # Move masks to the correct device and register them as buffers
        self.register_buffer(
            "_fixed_condition_mask",
            fixed_condition_mask.clone().detach(),
        )
        if fixed_edge_mask is not None:
            self.register_buffer("_fixed_edge_mask", fixed_edge_mask.clone().detach())
        else:
            self.register_buffer("_fixed_edge_mask", None)

        # Indices of the latent (0) and observed (1) nodes. They are buffers so that
        # they follow the wrapper to another device; non-persistent, because they are
        # derived from the condition mask.
        latent_idx = (self._fixed_condition_mask == 0).nonzero(as_tuple=True)[0]
        observed_idx = (self._fixed_condition_mask == 1).nonzero(as_tuple=True)[0]
        self.register_buffer("_latent_idx", latent_idx, persistent=False)
        self.register_buffer("_observed_idx", observed_idx, persistent=False)
        # Permutation that puts `cat([latent, observed])` back into node order. It
        # lets us assemble the full input out of place (vmap-safe, no index writes).
        self.register_buffer(
            "_assemble_perm",
            torch.argsort(torch.cat([latent_idx, observed_idx])),
            persistent=False,
        )

        # Get the mean/std for the latent nodes from the original estimator
        if len(original_estimator.input_shape) == 1:
            latent_mean_base_unflattened = original_estimator.mean_base[
                :, self._latent_idx
            ]
            latent_std_base_unflattened = original_estimator.std_base[
                :, self._latent_idx
            ]
        else:
            latent_mean_base_unflattened = original_estimator.mean_base[
                :, self._latent_idx, :
            ]
            latent_std_base_unflattened = original_estimator.std_base[
                :, self._latent_idx, :
            ]

        # And adapt them for its use in the Wrapper
        latent_mean_base_flattened = latent_mean_base_unflattened.flatten(start_dim=1)
        latent_std_base_flattened = latent_std_base_unflattened.flatten(start_dim=1)

        # Register these flattened buffers
        self.register_buffer("_mean_base", latent_mean_base_flattened.clone().detach())
        self.register_buffer("_std_base", latent_std_base_flattened.clone().detach())

        # Get device and move this instance there
        device = next(original_estimator.net.parameters()).device
        self.to(device)

    def forward(
        self, input: Tensor, condition: Tensor, time: Tensor, **kwargs
    ) -> Tensor:
        # Assemble full input from give input and condition
        # Take (..., T*F) and returns (..., T, F) or (..., T) if not required

        # Check shapes are correct
        if input.shape[-1] != self._num_latent * self._original_F:
            raise ValueError(
                f"The last dimension of the input tensor must match the size of the "
                f"latent variables ({self._num_latent}*{self._original_F}), but got "
                f"{input.shape[-1]}. The wrapper expects a flattened tensor of shape "
                f"(..., num_latent * num_features)."
            )

        if condition.shape[-1] != self._num_observed * self._original_F:
            raise ValueError(
                f"The last dimension of the condition tensor must match the size of "
                f"the observed variables ({self._num_observed}*{self._original_F}), "
                f"but got {condition.shape[-1]}. The wrapper expects a flattened "
                f"tensor of shape (..., num_observed * num_features)."
            )

        total_elements = self._original_T * self._original_F
        if input.shape[-1] + condition.shape[-1] != total_elements:
            raise ValueError(
                f"The combined size of the last dimension of input and condition "
                f"({input.shape[-1] + condition.shape[-1]}) does not match the "
                f"total expected size of the original unmasked input "
                f"({total_elements}). Please ensure input and condition shapes are "
                f"correct."
            )

        if input.dim() < 2:
            raise ValueError(
                f"Input tensor must have at least 2 dimensions (batch, features), "
                f"but got {input.dim()} dimensions."
            )
        if condition.dim() < 2:
            raise ValueError(
                f"Condition tensor must have at least 2 dimensions (batch, features), "
                f"but got {condition.dim()} dimensions."
            )

        # Assemble full input from given input and condition
        full_inputs_tensor, batch_shape = self._assemble_full_inputs(input, condition)

        # Prepare condition and edge masks
        B = full_inputs_tensor.shape[0]
        expanded_cond_mask = self._fixed_condition_mask.unsqueeze(0).expand(B, -1)
        # The fixed (T, T) edge mask is shared by the batch; attention broadcasts it.
        expanded_edge_mask = self._fixed_edge_mask

        # Call the original masked estimator's forward method
        full_outputs = self._original_estimator.forward(
            input=full_inputs_tensor,
            time=time,
            condition_mask=expanded_cond_mask,
            edge_mask=expanded_edge_mask,
            **kwargs,
        )

        # Take (B, T, F) or (B, T) and return (B, num_latent*F) and (B, num_observed*F)
        latent_out = self._disassemble_full_outputs(full_outputs, batch_shape)
        return latent_out

    def loss(
        self,
        input: Tensor,
        condition: Tensor,
        **kwargs,
    ) -> Tensor:
        # This is not supposed to be used, tho it is needed for compatibility
        raise NotImplementedError(
            "The loss method of the MaskedConditionalVectorFieldEstimator "
            "is not intended to be used directly. If you want to use "
            "this estimator for a different inference method, "
            "please use the original masked estimator "
            "or implement a suitable loss."
        )

    # -------------------------- ODE METHODS --------------------------

    def ode_fn(self, input: Tensor, condition: Tensor, times: Tensor) -> Tensor:
        # Assemble full input from given input and condition
        full_inputs_tensor, batch_shape = self._assemble_full_inputs(input, condition)

        # Prepare condition and edge masks
        B = full_inputs_tensor.shape[0]
        expanded_cond_mask = self._fixed_condition_mask.unsqueeze(0).expand(B, -1)
        # The fixed (T, T) edge mask is shared by the batch; attention broadcasts it.
        expanded_edge_mask = self._fixed_edge_mask

        # Call original estimator ode
        full_outputs_ode = self._original_estimator.ode_fn(
            full_inputs_tensor,
            times,
            expanded_cond_mask,
            expanded_edge_mask,
        )
        # Disassemble and flatten the output
        latent_out = self._disassemble_full_outputs(full_outputs_ode, batch_shape)
        return latent_out

    # -------------------------- SDE METHODS --------------------------

    def score(self, input: Tensor, condition: Tensor, t: Tensor) -> Tensor:
        # Adjust input [b, 1, d] over condition num trials (iid case)
        if input.ndim == 3 and input.shape[1] == 1:
            input = input.repeat(1, condition.shape[0], 1)

        # Assemble full input from give input and condition
        # input: (B, num_latent * F), condition: (B, num_observed * F)
        full_inputs_tensor, batch_shape = self._assemble_full_inputs(input, condition)

        # Prepare condition and edge masks
        B = full_inputs_tensor.shape[0]
        expanded_cond_mask = self._fixed_condition_mask.unsqueeze(0).expand(B, -1)
        # The fixed (T, T) edge mask is shared by the batch; attention broadcasts it.
        expanded_edge_mask = self._fixed_edge_mask

        # Call the original estimator's score
        full_score_outputs = self._original_estimator.score(
            full_inputs_tensor,
            t,
            expanded_cond_mask,
            expanded_edge_mask,
        )

        # Take B, T, F or B, T and return (B, num_latent*F) and (B, num_observed*F)
        latent_score = self._disassemble_full_outputs(full_score_outputs, batch_shape)
        # Returns (B, num_latent * F)
        return latent_score

    def mean_t_fn(self, times: Tensor) -> Tensor:
        return self._latent_time_statistic(self._original_estimator.mean_t_fn(times))

    def std_fn(self, times: Tensor) -> Tensor:
        return self._latent_time_statistic(self._original_estimator.std_fn(times))

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return self._original_estimator.drift_fn(input, times)

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return self._original_estimator.diffusion_fn(input, times)

    # ------------------------- UTILITIES ------------------------------

    def _latent_time_statistic(self, statistic: Tensor) -> Tensor:
        """Reshape a time-dependent statistic of the masked estimator to the wrapper.

        The masked estimator appends one trailing dimension per dimension of its
        input shape (`(T,)` or `(T, F)`), whereas the wrapper's input shape is
        `(num_latent * F,)`, so it needs exactly one trailing dimension.

        Args:
            statistic: Output of the masked estimator's `mean_t_fn`/`std_fn`, shape
                `(*time_shape, *trailing)`, where `trailing` is either all ones or
                the masked input shape.

        Returns:
            Statistic of shape `(*time_shape, 1)` or `(*time_shape, num_latent * F)`.
        """
        num_trailing = len(self._original_estimator.input_shape)
        time_shape = statistic.shape[: statistic.dim() - num_trailing]
        trailing = statistic.shape[statistic.dim() - num_trailing :]
        if all(size == 1 for size in trailing):
            return statistic.reshape(*time_shape, 1)
        statistic = statistic.expand(
            *time_shape, *self._original_estimator.input_shape
        ).index_select(len(time_shape), self._latent_idx)
        return statistic.reshape(*time_shape, -1)

    def _assemble_full_inputs(
        self, input: Tensor, condition: Tensor
    ) -> Tuple[Tensor, torch.Size]:
        """Place the latent `input` and the observed `condition` into one tensor.

        The batch shapes of `input` and `condition` are broadcast against each other
        (as in the unmasked vector field estimators). If they do not broadcast, the
        condition is tiled along the batch, which requires the batch size of `input`
        to be a multiple of the one of `condition`.

        The assembly is out of place (concatenate, then reorder with a fixed
        permutation), so it also works under `torch.func.vmap`, e.g. for the
        `jac_gauss` iid method.

        Args:
            input: Latent entries, shape `(*batch_input, num_latent * F)`.
            condition: Observed entries, shape `(*batch_condition, num_observed * F)`.

        Returns:
            The full input of shape `(N, T)` (no feature dim) or `(N, T, F)`, and the
            batch shape (with `N` elements) of the outputs.
        """
        node_shape = () if self.is_features_dim_missing else (self._original_F,)
        try:
            batch_shape = torch.broadcast_shapes(input.shape[:-1], condition.shape[:-1])
            input = input.expand(*batch_shape, input.shape[-1])
            condition = condition.expand(*batch_shape, condition.shape[-1])
        except RuntimeError:
            batch_shape = input.shape[:-1]
            num_input = math.prod(batch_shape)
            num_condition = math.prod(condition.shape[:-1])
            if num_condition == 0 or num_input % num_condition != 0:
                raise ValueError(
                    f"The batch shape of the input {tuple(input.shape[:-1])} and of "
                    f"the condition {tuple(condition.shape[:-1])} neither broadcast "
                    "nor is the input batch a multiple of the condition batch."
                ) from None
            condition = condition.reshape(num_condition, -1).repeat(
                num_input // num_condition, 1
            )

        num_batch = math.prod(batch_shape)
        latent_part = input.reshape(num_batch, self._num_latent, *node_shape)
        observed_part = condition.reshape(
            num_batch, self._num_observed, *node_shape
        ).to(latent_part.dtype)

        full_inputs = torch.cat([latent_part, observed_part], dim=1)
        return full_inputs.index_select(1, self._assemble_perm), batch_shape

    def _disassemble_full_outputs(
        self, full_outputs: Tensor, batch_shape: torch.Size
    ) -> Tensor:
        """Return the latent part of `full_outputs`, flattened over the nodes.

        Args:
            full_outputs: Output of the masked estimator, `(N, T)` or `(N, T, F)`.
            batch_shape: Batch shape returned by `_assemble_full_inputs`.

        Returns:
            Latent part of shape `(*batch_shape, num_latent * F)`.
        """
        latent_part = full_outputs.index_select(1, self._latent_idx)
        return latent_part.reshape(*batch_shape, self._num_latent * self._original_F)

    def solve_schedule(
        self,
        num_steps: int,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
    ) -> Tensor:
        """Time schedule used during sampling. Can be overridden by subclasses.

        Returns a uniform time stepping between t_max and t_min by default.

        Args:
            num_steps: Number of discretization steps.
            t_min: Minimum time value. Defaults to self.t_min.
            t_max: Maximum time value. Defaults to self.t_max.

        Returns:
            Tensor of time steps from t_max to t_min.
        """
        t_min = self.t_min if t_min is None else t_min
        t_max = self.t_max if t_max is None else t_max
        return torch.linspace(t_max, t_min, num_steps, device=self._mean_base.device)


class UnconditionalEstimator(nn.Module, ABC):
    r"""Base class for unconditional estimators that estimate properties of
    distributions without conditioning on an input.

    For example, this can be:
    - A density estimator of the pdf $p(x)$.
    - A vector field estimator e.g. $\nabla_x \log p(x)$.

    Subclasses of UnconditionalEstimator should implement the ``loss(input)``
    method to be compatible with sbi's training procedures.
    """

    def __init__(self, input_shape: Tuple) -> None:
        r"""Construct an unconditional estimator given shapes.

        Args:
            input_shape: Event shape of the input at which the density is being
                evaluated (and which is also the event_shape of samples).
        """
        super().__init__()
        self._input_shape = torch.Size(input_shape)

    @property
    def input_shape(self) -> torch.Size:
        r"""Return the input shape."""
        return self._input_shape

    @abstractmethod
    def loss(self, input: Tensor, **kwargs) -> Tensor:
        r"""Return the loss for training the estimator.

        Args:
            input: Inputs to evaluate the loss on of shape
                `(batch_dim, *input_event_shape)`.

        Returns:
            Loss of shape (batch_dim,)
        """
        pass

    def _check_input_shape(self, input: Tensor):
        r"""This method checks whether the input has the correct shape.

        Args:
            input: Inputs to evaluate the log probability on of shape
                    `(sample_dim_input, batch_dim_input, *event_shape_input)`.

        Raises:
            ValueError: If the input has a dimensionality that does not match
                        the expected input dimensionality.
            ValueError: If the shape of the input does not match the expected
                        input dimensionality.
        """
        input_shape = input.shape
        exp_input_shape = self.input_shape
        if len(input_shape) < len(exp_input_shape):
            raise ValueError(
                "Dimensionality of input is too small and does not match the "
                f"expected dimensionality {len(exp_input_shape)}. It should "
                f"be compatible with the provided input_shape {exp_input_shape}."
            )
        else:
            input_shape = input.shape[input.dim() - len(self.input_shape) :]
            if input_shape != exp_input_shape:
                raise ValueError(
                    f"Shape of input {input_shape} does not match the "
                    f"expected input dimensionality {exp_input_shape}, as "
                    "provided by input_shape. Please reshape it accordingly."
                )


class UnconditionalDensityEstimator(UnconditionalEstimator):
    r"""Base class for unconditional density estimators.

    The density estimator class is a wrapper around neural networks that allows to
    evaluate the `log_prob`, `sample`, and provide the `loss` on $x$ values.

    Note:
        We assume that the input to the density estimator is a tensor of shape
        `(sample_dim, batch_dim, *input_shape)`, where `input_shape` is the
        dimensionality of the input.

    """

    def __init__(self, net: nn.Module, input_shape: torch.Size) -> None:
        r"""Base class for density estimators.

        Args:
            net: Neural network or any parameterized model that is used to estimate the
                probability density of the input.
            input_shape: Event shape of the input at which the density is being
                evaluated (and which is also the event_shape of samples).
        """
        super().__init__(input_shape)
        self.net = net

    def log_prob(self, x: Tensor) -> Tensor:
        r"""Return the log probabilities of the inputs

        Args:
            x: Inputs to evaluate the log probability on of shape
                `(sample_dim_input, batch_dim_input, *event_shape_input)`.

        Returns:
            Sample-wise log probabilities.
        """

        return self.net.log_prob(x)

    def sample(self, sample_shape: torch.Size) -> Tensor:
        r"""Return samples from the density estimator.

        Args:
            sample_shape: Shape of the samples to return.

        Returns:
            Samples of shape `(*sample_shape, batch_dim, *event_shape_input)`.
        """

        return self.net.sample(sample_shape)

    def sample_and_log_prob(self, sample_shape: torch.Size) -> Tuple[Tensor, Tensor]:
        r"""Return samples and their density from the density estimator.

        Args:
            sample_shape: Shape of the samples to return.

        Returns:
            Samples and associated log probabilities.

        Note:
            For some density estimators, computing log_probs for samples is
            more efficient than computing them separately. This method should
            then be overwritten to provide a more efficient implementation.
        """

        samples = self.sample(sample_shape)
        log_probs = self.log_prob(samples)
        return samples, log_probs


def __getattr__(name: str):
    """Module-level __getattr__ (PEP 562) for deprecated import names."""
    if name == "ConditionalEstimatorBuilder":
        import warnings

        warnings.warn(
            "`ConditionalEstimatorBuilder` has been renamed to "
            "`ConditionalEstimatorBuildFn`. The old name still works but will be "
            "removed in sbi v0.29.0. Update your import to: "
            "`from sbi.neural_nets.estimators.base import "
            "ConditionalEstimatorBuildFn`.",
            FutureWarning,
            stacklevel=2,
        )
        return ConditionalEstimatorBuildFn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def entries_in_masked_loss(
    condition_mask_broadcast: Tensor, loss_mask: Optional[Tensor]
) -> Tensor:
    """Entries that enter a masked loss: latent, and valid according to `loss_mask`.

    Args:
        condition_mask_broadcast: Condition mask broadcast to the input shape,
            `(B, T)` or `(B, T, F)`; True for observed entries.
        loss_mask: Optional boolean mask of the input shape, or `(B, T)` for
            `(B, T, F)` inputs; False for entries that must not enter the loss.

    Returns:
        Boolean mask of the input shape.
    """
    in_loss = ~condition_mask_broadcast
    if loss_mask is None:
        return in_loss
    loss_mask = loss_mask.bool()
    if loss_mask.dim() < in_loss.dim():
        loss_mask = loss_mask.unsqueeze(-1)
    return in_loss & loss_mask
