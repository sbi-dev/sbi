# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from bisect import bisect_right
from itertools import chain
from typing import Optional, Tuple
from warnings import warn

import nflows.nn.nde.made as made
import nflows.transforms.made as transform_made
import numpy as np
import torch
import torch.nn.functional as F
from nflows import distributions as distributions_
from nflows.transforms.autoregressive import (
    AutoregressiveTransform,
    MaskedAffineAutoregressiveTransform,
    MaskedPiecewiseRationalQuadraticAutoregressiveTransform,
)
from torch import Tensor, nn

from sbi.utils.torchutils import canonical_device


@torch.no_grad()
def probe_module(
    module: nn.Module, *inputs: Tensor, method: Optional[str] = None
) -> Tensor:
    """Run one probe call of a module in eval mode.

    Probes check shapes before training. In eval mode, batch norm layers neither
    fail on a batch of one nor update their running statistics, and dropout is off.
    The training modes of all submodules are restored afterwards. The RNG is not
    rewound, so lazy layers initialized by the probe draw fresh random weights.

    Args:
        module: Module to probe. It is moved to the device of the first input.
        *inputs: Inputs to the call.
        method: Name of the method to call, e.g. `"log_prob"`. Defaults to calling
            the module itself.

    Returns:
        The output of the call.
    """
    training_modes = {child: child.training for child in module.modules()}
    try:
        module.to(inputs[0].device).eval()
        call = module if method is None else getattr(module, method)
        return call(*inputs)
    finally:
        for child, training in training_modes.items():
            child.training = training


def get_numel(
    batch_input: Tensor,
    embedding_net: Optional[nn.Module] = None,
    warn_on_1d: bool = False,
) -> int:
    """
    Return number of elements from an embedded batch of inputs.

    Offers option to warn if the embedded input is one-dimensional. The embedding
    runs on a single sample through `probe_module`, i.e., in eval mode.

    Args:
        batch_input: Batch of inputs.
        embedding_net: Optional embedding network.
        warn_on_1d: Whether to warn if the output space is one-dimensional.

    Returns:
        Number of elements after optional embedding.

    """
    if embedding_net is None:
        embedding_net = nn.Identity()

    numel = probe_module(embedding_net, batch_input[:1]).numel()
    if numel == 1 and warn_on_1d:
        warn(
            "In one-dimensional output space, this flow is limited to Gaussians",
            stacklevel=2,
        )

    return numel


def check_net_device(
    net: nn.Module, device: str, message: Optional[str] = None
) -> nn.Module:
    """
    Check whether a net is on the desired device and move it there if not.

    The first parameter or buffer gives the device of the net. A net without either,
    e.g. `nn.Flatten()`, holds no tensors and is returned unchanged.

    Args:
        net: neural network.
        device: desired device.

    Returns:
        Neural network on the desired device.
    """

    first_tensor = next(chain(net.parameters(), net.buffers()), None)
    if first_tensor is None:
        return net
    if canonical_device(first_tensor.device) != canonical_device(device):
        warn(
            message or f"Network is not on the correct device. Moving it to {device}.",
            stacklevel=2,
        )
        return net.to(device)
    else:
        return net


"""
Temporary Patches to fix nflows MADE bug. Remove once upstream bug is fixed.
"""


class MADEWrapper(made.MADE):
    """Implementation of MADE.

    It can use either feedforward blocks or residual blocks (default is residual).
    Optionally, it can use batch norm or dropout within blocks (default is no).
    """

    def __init__(
        self,
        features: int,
        hidden_features: int,
        context_features=None,
        num_blocks=2,
        output_multiplier=1,
        use_residual_blocks=True,
        random_mask=False,
        activation=F.relu,
        dropout_probability=0.0,
        use_batch_norm=False,
    ):
        if use_residual_blocks and random_mask:
            raise ValueError("Residual blocks can't be used with random masks.")
        super().__init__(
            features + 1,
            hidden_features,
            context_features,
            num_blocks,
            output_multiplier,
            use_residual_blocks,
            random_mask,
            activation,
            dropout_probability,
            use_batch_norm,
        )
        self.output_multiplier = output_multiplier

    def forward(self, inputs, context=None):
        # add dummy input to ensure all dims conditioned on context.
        dummy_input = torch.zeros((inputs.shape[:-1] + (1,)), device=inputs.device)
        concat_input = torch.cat((dummy_input, inputs), dim=-1)
        outputs = super().forward(concat_input, context)
        # the final layer of MADE produces self.output_multiplier outputs for each
        # input dimension, in order. We only want the outputs corresponding to the
        # real inputs, so we discard the first self.output_multiplier outputs.
        return outputs[..., self.output_multiplier :]


class TransformMADEWrapper(transform_made.MADE):
    """The MADE of nflows' autoregressive transforms, patched like `MADEWrapper`.

    A zero dummy input in front gives every real input's outputs a path to the
    context.
    """

    def __init__(self, features: int, *args, output_multiplier: int = 1, **kwargs):
        super().__init__(
            features + 1, *args, output_multiplier=output_multiplier, **kwargs
        )
        self.output_multiplier = output_multiplier

    @property
    def is_plain(self) -> bool:
        """Whether every layer is `activation(linear(previous layer))` and nothing else.

        Hooks count as something else, e.g. those of `torch.nn.utils.prune`.
        """
        if self.use_residual_blocks or any(
            block.batch_norm or (block.dropout.training and block.dropout.p > 0)
            for block in self.blocks
        ):
            return False
        layers = [self, self.initial_layer, self.context_layer, self.final_layer]
        layers += [block.linear for block in self.blocks]
        return not any(m._forward_pre_hooks or m._forward_hooks for m in layers)

    def forward(self, inputs: Tensor, context: Optional[Tensor] = None) -> Tensor:
        # The outputs of each feature sit next to each other, so the first k outputs
        # belong to the dummy input.
        k = self.output_multiplier
        if context is None or not self.is_plain:
            dummy_input = inputs.new_zeros(inputs.shape[:-1] + (1,))
            outputs = super().forward(torch.cat((dummy_input, inputs), dim=-1), context)
            return outputs[..., k:]

        # The same function, without module calls, the zero input and its outputs.
        first, final, act = self.initial_layer, self.final_layer, self.activation
        weight = first.weight[:, 1:] * first.mask[:, 1:]
        temps = F.linear(inputs, weight, first.bias) + act(self.context_layer(context))
        temps = act(temps)
        for block in self.blocks:
            linear = block.linear
            temps = act(F.linear(temps, linear.weight * linear.mask, linear.bias))
        return F.linear(temps, final.weight[k:] * final.mask[k:], final.bias[k:])


class _InOrderInverse(AutoregressiveTransform):
    """Autoregressive transform of nflows whose inverse costs about one network pass.

    The inverse of nflows runs the whole network once per feature. But a hidden unit
    of degree m only depends on the first m - 1 features (the dummy input has degree
    1). So its value is final once these are inverted, and it is computed once.
    """

    def inverse(
        self, inputs: Tensor, context: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        net = self.autoregressive_net
        degrees = net.initial_layer.degrees
        if (
            torch.is_grad_enabled()  # The units are written in place below.
            or context is None
            or type(net) is not TransformMADEWrapper  # Its `forward` may differ.
            or not net.is_plain
            # Random masks give each layer its own order.
            or not all(torch.equal(b.linear.degrees, degrees) for b in net.blocks)
        ):
            return super().inverse(inputs, context)

        # All hidden units stay in memory until the end, so large batches are split.
        if len(inputs) > 10_000:
            chunks = zip(inputs.split(10_000), context.split(10_000), strict=True)
            outputs, logabsdet = zip(*(self.inverse(*c) for c in chunks), strict=True)
            return torch.cat(outputs), torch.cat(logabsdet)

        num_rows, num_features = inputs.shape
        k, act = net.output_multiplier, net.activation
        # `Flow.sample` expands a single context without a copy. One row is enough.
        if num_rows > 1 and context.stride(0) == 0:
            context = context[:1]

        # Sort the hidden units by degree. `ends[m]` of them have a degree of at most m.
        degrees, order = degrees.sort(stable=True)
        degrees = degrees.tolist()
        ends = [bisect_right(degrees, m) for m in range(num_features + 1)]
        first, final = net.initial_layer, net.final_layer
        linears = [block.linear for block in net.blocks]
        weights = [(first.weight * first.mask)[order, 1:]]
        weights += [(m.weight * m.mask)[order][:, order] for m in linears]
        biases = [act(net.context_layer(context)).t()[order] + first.bias[order, None]]
        biases += [m.bias[order, None] for m in linears]
        final_weight = (final.weight * final.mask)[k:, order]
        final_bias = final.bias[k:, None]

        # One row per feature or unit, one column per sample.
        outputs = inputs.new_empty(num_features, num_rows)
        hidden = [inputs.new_empty(len(order), num_rows) for _ in weights]
        logabsdet = inputs.new_zeros(num_rows)
        for i in range(num_features):
            # Compute the units of degree i + 1 from features 0 to i - 1.
            new, below = slice(ends[i], ends[i + 1]), outputs[:i]
            for weight, bias, units in zip(weights, biases, hidden, strict=True):
                units[new] = act(
                    torch.addmm(bias[new], weight[new, : len(below)], below)
                )
                below = units[: new.stop]
            out = slice(i * k, (i + 1) * k)
            params = torch.addmm(final_bias[out], final_weight[out, : new.stop], below)
            output, logabsdet_i = self._elementwise_inverse(
                inputs[:, i : i + 1], params.t()
            )
            outputs[i] = output[:, 0]
            logabsdet += logabsdet_i
        return outputs.t(), logabsdet


class AffineAutoregressiveTransform(
    _InOrderInverse, MaskedAffineAutoregressiveTransform
):
    """The transform of MAF."""

    def _unconstrained_scale_and_shift(self, autoregressive_params):
        # nflows reshapes to all features, but the inverse passes one at a time.
        return autoregressive_params.unflatten(-1, (-1, 2)).unbind(-1)


class SplineAutoregressiveTransform(
    _InOrderInverse, MaskedPiecewiseRationalQuadraticAutoregressiveTransform
):
    """The transform of MAF-RQS."""


"""
Temporary Patches to fix nflows MADE bug. Remove once upstream bug is fixed.
"""


class MADEMoGWrapper(distributions_.MADEMoG):
    def __init__(
        self,
        features,
        hidden_features,
        context_features,
        num_blocks=2,
        num_mixture_components=1,
        use_residual_blocks=True,
        random_mask=False,
        activation=F.relu,
        dropout_probability=0.0,
        use_batch_norm=False,
        custom_initialization=False,
    ):
        super().__init__(
            features + 1,
            hidden_features,
            context_features,
            num_blocks,
            num_mixture_components,
            use_residual_blocks,
            random_mask,
            activation,
            dropout_probability,
            use_batch_norm,
            custom_initialization,
        )

    def _log_prob(self, inputs, context=None):
        dummy_input = inputs.new_zeros(inputs.shape[:-1] + (1,))
        concat_inputs = torch.cat((dummy_input, inputs), dim=-1)

        outputs = self._made.forward(concat_inputs, context=context)
        outputs = outputs.reshape(
            *concat_inputs.shape, self._made.num_mixture_components, 3
        )

        logits, means, unconstrained_stds = (
            outputs[..., 0],
            outputs[..., 1],
            outputs[..., 2],
        )
        # remove first dimension of means, unconstrained_stds
        logits = logits[..., 1:, :]
        means = means[..., 1:, :]
        unconstrained_stds = unconstrained_stds[..., 1:, :]

        log_mixture_coefficients = torch.log_softmax(logits, dim=-1)
        stds = F.softplus(unconstrained_stds) + self._made.epsilon

        log_prob = torch.sum(
            torch.logsumexp(
                log_mixture_coefficients
                - 0.5
                * (
                    np.log(2 * np.pi)
                    + 2 * torch.log(stds)
                    + ((inputs[..., None] - means) / stds) ** 2
                ),
                dim=-1,
            ),
            dim=-1,
        )
        return log_prob

    def _sample(self, num_samples, context=None):
        # nflows creates the sampling buffer on the default device.
        with torch.device(next(self.parameters()).device):
            samples = self._made.sample(num_samples, context=context)
        return samples[..., 1:]
