# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

"""Reuse the embedding of a fixed condition within one sampling call.

Sampling, MAP and VI training evaluate the estimator many times with the same
observation `x_o`. Inside a `reuse_condition_embeddings()` scope, which these methods
open for the duration of one call, `embed_condition` embeds each condition once and
returns the stored embedding afterwards. Nothing outlives the scope.
"""

import functools
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator, Optional, TypeVar, Union

import torch
from torch import Tensor, nn

# Scope state: `None` outside any scope, `_DISABLED` inside a disabled scope, or the
# dict of stored embeddings of the active scope.
_DISABLED = object()
_SCOPE: ContextVar[Optional[Union[dict, object]]] = ContextVar(
    "sbi_condition_embedding_scope", default=None
)
# Bounds memory for conditions that change at every call, e.g. theta in NLE.
_MAX_ENTRIES = 16

_Method = TypeVar("_Method", bound=Callable)


@contextmanager
def reuse_condition_embeddings(enabled: bool = True) -> Iterator[None]:
    """Embed each condition only once inside this scope.

    sbi opens this scope for each call of `sample()`, `sample_batched()`, `map()`
    and `VIPosterior.train()`, so the observation is embedded once per call instead
    of at every step. Pass `enabled=False` to switch this off for everything run
    inside the `with` block, e.g. for an embedding net that is random in eval mode.
    A disabled scope also disables all scopes nested inside it.

    Inside an enabled scope, the embedding of a condition is computed without
    gradients and reused for the same condition tensor, so embedding weights,
    observations and module modes must not change within the scope. Gradients with
    respect to `theta` are unaffected. A condition that requires gradients or an
    embedding net in training mode is embedded as usual. Stored embeddings are
    dropped when the outermost scope exits.

    Args:
        enabled: Whether to reuse embeddings inside the scope.

    Raises:
        TypeError: If `enabled` is not a bool.

    Example:
        ```python
        with reuse_condition_embeddings(False):
            samples = posterior.sample((1000,), x=x_o)
        ```
    """
    if not isinstance(enabled, bool):
        raise TypeError(f"`enabled` must be a bool, got {type(enabled).__name__}.")
    outer = _SCOPE.get()
    if not enabled or outer is _DISABLED:
        state = _DISABLED
    elif outer is None:
        state = {}
    else:
        state = outer
    token = _SCOPE.set(state)
    try:
        yield
    finally:
        _SCOPE.reset(token)
        if outer is None and isinstance(state, dict):
            state.clear()  # Release stored tensors right away.


def _reuses_condition_embeddings(method: _Method) -> _Method:
    """Decorate a method to run inside `reuse_condition_embeddings()`."""

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with reuse_condition_embeddings():
            return method(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


def embed_condition(embedding_net: nn.Module, condition: Tensor) -> Tensor:
    """Return `embedding_net(condition)`, reused within a scope.

    Estimators call this instead of their embedding net. Outside an enabled
    `reuse_condition_embeddings()` scope, it is exactly `embedding_net(condition)`.
    Inside one, the embedding is computed once without gradients and reused for the
    same tensor (same memory, shape, strides, dtype, device, conj/neg bits and
    version counter, so in-place writes give a new embedding). It is computed as
    usual if the embedding net is in training mode, the condition requires gradients
    or is empty, the condition is not a plain tensor (e.g. under `torch.vmap`), or
    inference mode or autocast is enabled.

    Args:
        embedding_net: Network that embeds the condition.
        condition: Condition to embed.

    Returns:
        The embedded condition.
    """
    cache = _SCOPE.get()
    if (
        not isinstance(cache, dict)
        or isinstance(embedding_net, nn.Identity)  # Nothing to save.
        or embedding_net.training
        or condition.requires_grad
        or condition.numel() == 0
        # An embedding stored in inference mode cannot join a graph later on, and
        # autocast changes the output dtype.
        or torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled(condition.device.type)
    ):
        return embedding_net(condition)
    try:
        version = condition._version  # Changes with every in-place write.
    except RuntimeError:  # Inference tensors cannot change outside inference mode.
        version = -1
    try:
        key = (
            id(embedding_net),
            condition.untyped_storage().data_ptr(),
            condition.storage_offset(),
            tuple(condition.shape),
            condition.stride(),
            condition.dtype,
            condition.device,
            condition.is_conj(),  # Lazy conj/neg views share memory and layout.
            condition.is_neg(),
            version,
        )
    except (RuntimeError, NotImplementedError):  # e.g. vmap's batched tensors.
        return embedding_net(condition)
    if key not in cache:
        with torch.no_grad():
            embedded = embedding_net(condition)
        if len(cache) >= _MAX_ENTRIES:
            del cache[next(iter(cache))]  # Oldest first.
        # Keeping the net and the condition alive keeps their id and memory from
        # being reused by other objects while the entry exists.
        cache[key] = (embedding_net, condition, embedded)
    return cache[key][2]
