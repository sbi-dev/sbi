# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import logging
import warnings
from itertools import chain
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

try:
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.model_loading import ModelSource, prepend_cache_path

    _TABPFN_IMPORT_ERROR: Optional[ImportError] = None
except ImportError as e:
    _TABPFN_IMPORT_ERROR = e

from sbi.neural_nets.estimators.base import ConditionalDensityEstimator
from sbi.neural_nets.estimators.shape_handling import reshape_to_batch_event
from sbi.sbi_types import Shape

_HAS_LOGGED_TABPFN_LICENSE: bool = False
logger = logging.getLogger(__name__)


class TabPFNFlow(ConditionalDensityEstimator):
    r"""TabPFN-based conditional density estimator via autoregressive evaluation.

    This estimator keeps a context dataset and evaluates
    :math:`p(\theta \mid x)` by autoregressive factorization over dimensions of
    :math:`\theta`. Continuous dimensions are modeled with `TabPFNRegressor`,
    discrete dimensions (`discrete_dims`) with `TabPFNClassifier`; the returned
    log-probability is then a density for continuous and a mass for discrete
    dimensions.
    """

    def __init__(
        self,
        input_shape: torch.Size,
        condition_shape: torch.Size,
        embedding_net: Optional[nn.Module] = None,
        regressor_init_kwargs: Optional[Mapping] = None,
        max_context_size: int = 10_000,
        discrete_dims: Sequence[int] = (),
        classifier_init_kwargs: Optional[Mapping] = None,
    ) -> None:
        r"""Initialize a TabPFN-based conditional density estimator.

        Args:
            input_shape: Event shape of the modeled input variable.
            condition_shape: Event shape of the conditioning variable.
            embedding_net: Optional embedding module applied to conditions before
                TabPFN regression. Defaults to identity.
            regressor_init_kwargs: Optional keyword arguments forwarded to
                `TabPFNRegressor`. Defaults to TabPFN v2. The `model_path` key
                accepts version shorthands ``"v2"`` / ``"2"`` / ``"v2.0"``
                (default), ``"v2.5"`` / ``"2.5"``, ``"v2.6"`` / ``"2.6"``, full
                checkpoint filenames, or ``"auto"`` for the latest version.
            max_context_size: Maximum number of context pairs that can be stored.
            discrete_dims: Indices of the flattened input dimensions that are
                discrete. These are modeled with `TabPFNClassifier`, which supports
                at most 10 classes per dimension.
            classifier_init_kwargs: Optional keyword arguments forwarded to
                `TabPFNClassifier`. By default, the classifier uses the same TabPFN
                version and device as the regressor.
        """
        if _TABPFN_IMPORT_ERROR is not None:
            raise ImportError(
                f"TabPFN is required for TabPFNFlow but could not be imported: "
                f"{_TABPFN_IMPORT_ERROR}. Install it with: pip install 'sbi[tabpfn]'"
            ) from _TABPFN_IMPORT_ERROR
        super().__init__(
            net=nn.Identity(),
            input_shape=input_shape,
            condition_shape=condition_shape,
        )
        # Anchor buffer: gives infer_module_device a device to find
        self.register_buffer('_device_anchor', torch.zeros(1))

        self._embedding_net = (
            embedding_net if embedding_net is not None else nn.Identity()
        )
        self._regressor_init_kwargs = dict(regressor_init_kwargs or {})
        self._regressor_init_kwargs["model_path"] = self._resolve_model_path(
            self._regressor_init_kwargs.get("model_path", "v2")
        )
        self._model = TabPFNRegressor(**self._regressor_init_kwargs)
        # Log license information once per process when a TabPFN model is initialized.
        self._log_license(self._model.model_path)

        self.max_context_size = int(max_context_size)
        self._warn_if_context_exceeds_recommended(
            self._model.model_path, self.max_context_size
        )
        self._input_numel = int(torch.Size(input_shape).numel())
        self.discrete_dims = sorted(int(dim) for dim in discrete_dims)
        if any(not 0 <= dim < self._input_numel for dim in self.discrete_dims):
            raise ValueError(
                f"`discrete_dims` must lie in [0, {self._input_numel}), "
                f"got {self.discrete_dims}."
            )
        # Built only when needed, so continuous problems never load its checkpoint.
        self._classifier = None
        if self.discrete_dims:
            classifier_kwargs = dict(classifier_init_kwargs or {})
            classifier_kwargs.setdefault(
                "model_path", self._classifier_path_for(self._model.model_path)
            )
            classifier_kwargs.setdefault("device", self._model.device)
            self._classifier = TabPFNClassifier(**classifier_kwargs)
        # Plain CPU tensors — not buffers. TabPFN's numpy API requires CPU, so these
        # must never be moved with the module to another device.
        self._context_input: Optional[Tensor] = None
        self._context_condition: Optional[Tensor] = None

    @property
    def embedding_net(self) -> nn.Module:
        r"""Return the embedding network."""
        return self._embedding_net

    def to(self, device: Union[str, torch.device]) -> "TabPFNFlow":
        """Move the module to `device` in place.

        Moves the embedding net and device anchor to `device` and updates
        TabPFNRegressor's target device so subsequent fit() calls run on the
        same device.

        Note: Context tensors (_context_input, _context_condition) remain on
        CPU as required by TabPFN's numpy API.
        """
        super().to(device)
        # Sync TabPFNRegressor so its next fit() call uses the correct device.
        self._model.device = device
        if self._classifier is not None:
            self._classifier.device = device
        return self

    def set_context(
        self, input_context: Tensor, condition_context: Tensor
    ) -> "TabPFNFlow":
        r"""Set the context dataset used by the TabPFN autoregressive model.

        Args:
            input_context: Context inputs of shape `(context_batch, *input_shape)`.
                At least two simulations are required.
            condition_context: Context conditions of shape
                `(context_batch, *condition_shape)`.
        """
        input_context = reshape_to_batch_event(
            input_context, event_shape=self.input_shape
        )
        condition_context = reshape_to_batch_event(
            condition_context, event_shape=self.condition_shape
        )

        embedded_condition = self._embed_condition(condition_context)

        self.set_context_flat(
            input_context_flat=input_context.reshape(input_context.shape[0], -1).cpu(),
            condition_context_flat=embedded_condition.reshape(
                embedded_condition.shape[0], -1
            ).cpu(),
        )
        return self

    def _require_context(self) -> Tuple[Tensor, Tensor]:
        """Return stored context tensors or raise if no context is available."""
        if self._context_input is None or self._context_condition is None:
            raise RuntimeError(
                "No context is set. "
                "Call `set_context(input_context, condition_context)` "
                "before calling `sample` or `log_prob`."
            )

        return self._context_input, self._context_condition

    def _embedding_device(self) -> torch.device:
        """Device of the embedding net, or of the estimator for a net without state."""
        net = self._embedding_net
        tensor = next(chain(net.parameters(), net.buffers()), self._device_anchor)
        return tensor.device

    def _embed_condition(self, condition: Tensor) -> Tensor:
        """Validate, embed, flatten, and move conditions to CPU."""
        self._check_condition_shape(condition)
        with torch.no_grad():
            embedded = self._embedding_net(condition.to(self._embedding_device()))
        return embedded.reshape(embedded.shape[0], -1).cpu()

    def embed(self, condition: Tensor) -> Tensor:
        r"""Public wrapper for preparing embedded, flattened conditions."""
        return self._embed_condition(condition)

    def set_context_flat(
        self,
        input_context_flat: Tensor,
        condition_context_flat: Tensor,
    ) -> "TabPFNFlow":
        r"""Set flattened context directly.

        Both tensors must be 2D and are always stored on CPU regardless of input
        device, because TabPFN's numpy API requires CPU tensors.

        Args:
            input_context_flat: 2D tensor of shape `(context_batch, input_numel)`.
                At least two simulations are required.
            condition_context_flat: 2D tensor of shape
                `(context_batch, condition_embed_numel)`.
        """

        if input_context_flat.shape[0] > self.max_context_size:
            raise ValueError(
                "Context batch size exceeds the configured maximum in `set_context`: "
                f"got {input_context_flat.shape[0]}, maximum is "
                f"{self.max_context_size}."
            )

        if input_context_flat.ndim != 2 or condition_context_flat.ndim != 2:
            raise ValueError(
                "Expected 2D flattened context tensors for input and condition, "
                "but got "
                f"shapes {tuple(input_context_flat.shape)} and "
                f"{tuple(condition_context_flat.shape)}."
            )

        if input_context_flat.shape[0] != condition_context_flat.shape[0]:
            raise ValueError(
                "Context input and condition must have the same batch dimension, but "
                f"got {input_context_flat.shape[0]} and "
                f"{condition_context_flat.shape[0]}."
            )

        if input_context_flat.shape[0] < 2:
            raise ValueError(
                "TabPFN needs at least two simulations as context, but got "
                f"{input_context_flat.shape[0]}."
            )

        if input_context_flat.shape[1] != self._input_numel:
            raise ValueError(
                "Expected flattened input context with second dimension "
                f"{self._input_numel}, "
                f"but got {input_context_flat.shape[1]}."
            )

        self._context_input = input_context_flat.to("cpu")
        self._context_condition = condition_context_flat.to("cpu")
        return self

    def _dim_sample_and_log_prob(
        self,
        dim_idx: int,
        train_features: Tensor,
        train_target: Tensor,
        test_features: Tensor,
        test_target: Optional[Tensor],
        with_log_prob: bool,
        eps: float,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        r"""Fit TabPFN for one dimension, then sample and/or evaluate it.

        Args:
            dim_idx: Index of the modeled input dimension.
            train_features: Context features of shape `(context_batch, features)`.
            train_target: Context values of this dimension, shape `(context_batch,)`.
            test_features: Query features of shape `(batch, features)`.
            test_target: Values to evaluate, shape `(batch,)`. If `None`, values are
                sampled instead.
            with_log_prob: Whether to return the log-probabilities of the values.
            eps: Small positive value used to replace `-inf` log-probabilities.

        Returns:
            A tuple `(values, log_probs)`, both of shape `(batch,)` and on CPU;
            `log_probs` is `None` unless `with_log_prob=True`. Sampled values keep
            the dtype of the context (discrete) or of TabPFN's output (continuous).
        """
        num_rows = test_features.shape[0]
        log_eps = torch.log(torch.tensor(eps))

        if (train_target == train_target[0]).all():
            # A constant column is a point mass at that value, which TabPFN's bar
            # distribution cannot represent; skip fitting it.
            constant = train_target[0]
            if test_target is None:
                return constant.expand(num_rows), torch.zeros(num_rows)
            return test_target, torch.where(
                test_target == constant, torch.zeros(num_rows), log_eps
            )

        if dim_idx in self.discrete_dims:
            assert self._classifier is not None
            # Fit on class indices so that any discrete values, not just integers,
            # map exactly back to the context values; `probs[:, k]` is `classes[k]`.
            classes, labels = torch.unique(train_target, return_inverse=True)
            self._classifier.fit(train_features, labels)
            probs = torch.as_tensor(self._classifier.predict_proba(test_features))
            if test_target is None:
                values = classes[torch.multinomial(probs, 1).squeeze(1)]
            else:
                values = test_target
            if not with_log_prob:
                return values, None
            # Values that never occur in the context get probability zero.
            matches = values[:, None] == classes[None, :]
            log_prob = torch.log((probs * matches).sum(dim=1).float())
        else:
            self._model.fit(train_features, train_target)
            pred_dist = self._model.predict(
                test_features, output_type="full", quantiles=[]
            )
            bar_dist = pred_dist["criterion"]
            logits = pred_dist["logits"].to(bar_dist.borders.device)
            values = bar_dist.sample(logits) if test_target is None else test_target
            if not with_log_prob:
                return values, None
            log_prob = -bar_dist(logits, values.to(bar_dist.borders))
            log_prob = log_prob.to("cpu", torch.float32)

        return values, torch.where(log_prob == float("-inf"), log_eps, log_prob)

    def _autoregressive_log_prob(
        self, input_flat: Tensor, condition_flat: Tensor, eps: float = 1e-15
    ) -> Tensor:
        r"""Evaluate autoregressive log probability for flattened inputs.

        Args:
            input_flat: Flattened input tensor of shape `(batch, input_numel)`.
            condition_flat: Flattened embedded conditions of shape
                `(batch, condition_embed_numel)`.
            eps: Small positive value used to replace `-inf` log-probabilities.

        Returns:
            Log probabilities of shape `(batch,)`.
        """
        context_input, context_condition = self._require_context()
        joint_data = torch.cat([context_condition, context_input], dim=1)

        # Conditions arrive on CPU from `_embed_condition`, inputs from the caller.
        test_joint = torch.cat([condition_flat, input_flat.to("cpu")], dim=1)

        dim_condition = context_condition.shape[1]
        log_prob = torch.zeros(input_flat.shape[0])
        for dim_idx in range(self._input_numel):
            target_idx = dim_condition + dim_idx
            _, dim_log_prob = self._dim_sample_and_log_prob(
                dim_idx,
                train_features=joint_data[:, :target_idx],
                train_target=joint_data[:, target_idx],
                test_features=test_joint[:, :target_idx],
                test_target=test_joint[:, target_idx],
                with_log_prob=True,
                eps=eps,
            )
            assert dim_log_prob is not None
            log_prob += dim_log_prob

        return log_prob

    def _autoregressive_sample(
        self,
        condition_flat: Tensor,
        with_log_prob: bool = False,
        eps: float = 1e-15,
        max_attempts: int = 10,
    ) -> tuple[Tensor, Optional[Tensor]]:
        r"""Draw finite autoregressive samples for flattened embedded conditions.

        The bar distribution's tails are unbounded, so a draw can be infinite.
        Rows with a non-finite draw are redrawn as a whole, which samples exactly
        from the model conditioned on finite samples.

        Args:
            condition_flat: Flattened embedded conditions of shape
                `(batch, condition_embed_numel)`.
            with_log_prob: Whether to accumulate and return sample log-probabilities.
            eps: Small positive value used to replace `-inf` log-probabilities.
            max_attempts: Maximum number of draws for each row.

        Returns:
            A tuple `(samples_flat, log_probs)` where `samples_flat` has shape
            `(batch, input_numel)` and `log_probs` is `None` unless
            `with_log_prob=True`.

        Raises:
            RuntimeError: If some rows are still non-finite after `max_attempts`.
        """
        num_rows = condition_flat.shape[0]
        samples = torch.empty(num_rows, self._input_numel, dtype=condition_flat.dtype)
        log_prob = torch.zeros(num_rows) if with_log_prob else None
        todo = torch.arange(num_rows)
        for _ in range(max_attempts):
            drawn, drawn_log_prob = self._autoregressive_draw(
                condition_flat[todo], with_log_prob=with_log_prob, eps=eps
            )
            finite = drawn.isfinite().all(dim=1)
            samples[todo[finite]] = drawn[finite].to(samples)
            if log_prob is not None and drawn_log_prob is not None:
                log_prob[todo[finite]] = drawn_log_prob[finite]
            todo = todo[~finite]
            if todo.numel() == 0:
                return samples, log_prob
        raise RuntimeError(
            f"TabPFNFlow drew non-finite samples for {todo.numel()} rows in "
            f"{max_attempts} attempts."
        )

    def _autoregressive_draw(
        self, condition_flat: Tensor, with_log_prob: bool = False, eps: float = 1e-15
    ) -> tuple[Tensor, Optional[Tensor]]:
        r"""Draw one autoregressive sample per row; non-finite draws become NaN.

        Args:
            condition_flat: Flattened embedded conditions of shape
                `(batch, condition_embed_numel)`.
            with_log_prob: Whether to accumulate and return sample log-probabilities.
            eps: Small positive value used to replace `-inf` log-probabilities.

        Returns:
            A tuple `(samples_flat, log_probs)` where `samples_flat` has shape
            `(batch, input_numel)` and `log_probs` is `None` unless
            `with_log_prob=True`.
        """
        context_input, context_condition = self._require_context()
        joint_data = torch.cat([context_condition, context_input], dim=1)

        dim_condition = context_condition.shape[1]
        autoregressive_inputs = condition_flat
        log_prob = torch.zeros(condition_flat.shape[0]) if with_log_prob else None
        for dim_idx in range(self._input_numel):
            target_idx = dim_condition + dim_idx
            sampled_dim, dim_log_prob = self._dim_sample_and_log_prob(
                dim_idx,
                train_features=joint_data[:, :target_idx],
                train_target=joint_data[:, target_idx],
                test_features=autoregressive_inputs,
                test_target=None,
                with_log_prob=with_log_prob,
                eps=eps,
            )
            if log_prob is not None and dim_log_prob is not None:
                log_prob += dim_log_prob

            # predict() needs CPU inputs; since tabpfn 9.1, samples keep the
            # criterion's device and dtype. Convert before the finiteness check,
            # since a finite draw can overflow in a narrower dtype (e.g. float16).
            sampled_dim = sampled_dim.to(autoregressive_inputs)
            # predict() rejects inf features but treats NaN as missing, so later
            # dims still get a draw; the caller redraws rows containing NaN.
            sampled_dim = torch.where(sampled_dim.isfinite(), sampled_dim, torch.nan)
            autoregressive_inputs = torch.cat(
                [autoregressive_inputs, sampled_dim[:, None]], dim=1
            )

        return autoregressive_inputs[:, dim_condition:], log_prob

    def log_prob(self, input: Tensor, condition: Tensor, eps: float = 1e-15) -> Tensor:
        r"""Return log probabilities of input given condition.

        Args:
            input: Tensor of shape `(sample_dim, batch_dim, *input_shape)`.
            condition: Tensor of shape `(batch_dim, *condition_shape)`.

        Returns:
            Tensor of shape `(sample_dim, batch_dim)`.

        Raises:
            NotImplementedError: If gradients are tracked for `input` or `condition`.
                TabPFN provides none, so gradient-based methods such as `map()` are
                not supported.
        """

        if torch.is_grad_enabled() and (input.requires_grad or condition.requires_grad):
            raise NotImplementedError(
                "TabPFN provides no gradients, so gradient-based methods such as "
                "`map()` are not supported for NPE-PFN."
            )
        self._check_input_shape(input)
        condition_flat = self._embed_condition(condition)

        input_sample_dim = input.shape[0]
        input_batch_dim = input.shape[1]
        condition_batch_dim = condition.shape[0]

        if input_batch_dim != condition_batch_dim:
            raise ValueError(
                f"Batch shape of condition ({condition_batch_dim}) and input "
                f"({input_batch_dim}) do not match."
            )

        input_flat = input.reshape(input_sample_dim * input_batch_dim, -1)
        repeated_condition = condition_flat.repeat(input_sample_dim, 1)

        log_probs_flat = self._autoregressive_log_prob(
            input_flat=input_flat, condition_flat=repeated_condition, eps=eps
        )
        log_probs = log_probs_flat.reshape(input_sample_dim, input_batch_dim)

        return log_probs.to(device=input.device)

    def sample(
        self, sample_shape: Shape, condition: Tensor, eps: float = 1e-15
    ) -> Tensor:
        r"""Return samples from the conditional density estimator.

        Args:
            sample_shape: Shape of the samples to return.
            condition: Conditions of shape `(batch_dim, *condition_shape)`.

        Returns:
            Samples of shape `(*sample_shape, batch_dim, *input_shape)`.
        """
        sample_shape = torch.Size(sample_shape)
        num_samples = sample_shape.numel()
        condition_flat = self._embed_condition(condition)
        batch_dim = condition.shape[0]

        repeated_condition = condition_flat.repeat(num_samples, 1)

        samples_flat, _ = self._autoregressive_sample(repeated_condition, eps=eps)

        samples = samples_flat.reshape((*sample_shape, batch_dim, *self.input_shape))
        return samples.to(device=condition.device)

    def sample_and_log_prob(
        self, sample_shape: torch.Size, condition: Tensor, eps: float = 1e-15, **kwargs
    ) -> Tuple[Tensor, Tensor]:
        r"""Return samples and corresponding log probabilities.

        Args:
            sample_shape: Shape of the samples to return.
            condition: Conditions of shape `(batch_dim, *condition_shape)`.
            eps: Small positive value used to replace `-inf` log-probabilities.
            **kwargs: Unused; accepted for API compatibility.

        Returns:
            A tuple `(samples, log_probs)` with shapes
            `(*sample_shape, batch_dim, *input_shape)` and
            `(*sample_shape, batch_dim)`.
        """
        sample_shape = torch.Size(sample_shape)
        num_samples = sample_shape.numel()
        condition_flat = self._embed_condition(condition)
        batch_dim = condition.shape[0]

        repeated_condition = condition_flat.repeat(num_samples, 1)

        samples_flat, log_probs_flat = self._autoregressive_sample(
            repeated_condition, with_log_prob=True, eps=eps
        )
        if log_probs_flat is None:
            raise RuntimeError("Expected log probabilities when with_log_prob=True.")

        samples = samples_flat.reshape((*sample_shape, batch_dim, *self.input_shape))
        log_probs = log_probs_flat.reshape((*sample_shape, batch_dim))

        return samples.to(device=condition.device), log_probs.to(
            device=condition.device
        )

    def loss(self, input: Tensor, condition: Tensor, **kwargs) -> Tensor:
        r"""Return loss for training."""

        raise NotImplementedError(
            "Loss for potential fine-tuning is not implemented yet."
        )

    @staticmethod
    def _warn_if_context_exceeds_recommended(model_path, max_context_size: int) -> None:
        """Warn if max_context_size exceeds the recommended limit."""
        name = Path(model_path).name.lower()
        if "v2.5" in name or "v2.6" in name:
            recommended = 50_000
        elif "v2" in name:
            recommended = 10_000
        else:
            return
        if max_context_size > recommended:
            warnings.warn(
                f"max_context_size={max_context_size} exceeds the recommended "
                f"maximum of {recommended} for TabPFN version {name}.",
                UserWarning,
                stacklevel=3,
            )

    @staticmethod
    def _resolve_model_path(model_path: str) -> str:
        """Normalize version shorthands and resolve to a cache-prefixed absolute path.

        Accepted shorthands (case-insensitive): "v2"/"2"/"v2.0"/"2.0" (default),
        "v2.5"/"2.5", "v2.6"/"2.6". Bare checkpoint filenames are resolved into
        the platform cache directory. Absolute paths and "auto" pass through unchanged.
        """
        _SHORTHANDS: dict[str, str] = {
            "v2": "tabpfn-v2-regressor.ckpt",
            "2": "tabpfn-v2-regressor.ckpt",
            "v2.0": "tabpfn-v2-regressor.ckpt",
            "2.0": "tabpfn-v2-regressor.ckpt",
            "v2.5": "tabpfn-v2.5-regressor-v2.5_default.ckpt",
            "2.5": "tabpfn-v2.5-regressor-v2.5_default.ckpt",
            "v2.6": "tabpfn-v2.6-regressor-v2.6_default.ckpt",
            "2.6": "tabpfn-v2.6-regressor-v2.6_default.ckpt",
        }
        resolved = _SHORTHANDS.get(str(model_path).strip().lower(), model_path)
        # Prepend cache dir for bare filenames so the model is stored system-wide,
        # not in the current working directory.
        if resolved != "auto" and not Path(resolved).is_absolute():
            return prepend_cache_path(resolved)
        return resolved

    @staticmethod
    def _classifier_path_for(regressor_path: str | Path) -> str:
        """Return the classifier checkpoint of the regressor's TabPFN version.

        Uses the classifier with the regressor's name when TabPFN has one (e.g. both
        `..._default.ckpt`), otherwise that version's default classifier. v3.5
        checkpoints hold both heads, so the regressor's own file is reused. A
        regressor of unknown version (`"auto"`, a custom file) gets `"auto"`.
        """
        name = Path(regressor_path).name
        for get_joint in ("get_v3_5", "get_v3_5_fast"):
            joint = getattr(ModelSource, get_joint, None)
            if joint is not None and name in joint().filenames:
                return str(regressor_path)
        for version in ("v2", "v2_5", "v2_6", "v3"):
            get_regressor = getattr(ModelSource, f"get_regressor_{version}", None)
            if get_regressor is None or name not in get_regressor().filenames:
                continue
            classifier = getattr(ModelSource, f"get_classifier_{version}")()
            same_named = name.replace("regressor", "classifier")
            if same_named in classifier.filenames:
                return prepend_cache_path(same_named)
            return prepend_cache_path(classifier.default_filename)
        return "auto"

    def _log_license(self, model_path: str | Path) -> None:
        # remove ckpt suffix if present for cleaner logging
        model_path = Path(model_path).with_suffix("").with_suffix("")
        global _HAS_LOGGED_TABPFN_LICENSE
        if not _HAS_LOGGED_TABPFN_LICENSE:
            logger.warning(
                f"TabPFN {Path(model_path).name} is a NONCOMMERCIAL model. "
                "Usage of this artifact (including through the sbi package) "
                "is not permitted for commercial tasks unless granted "
                "explicit permission by the model authors (PriorLabs)."
            )  # Aligning with TabPFNv25 license
            _HAS_LOGGED_TABPFN_LICENSE = True
