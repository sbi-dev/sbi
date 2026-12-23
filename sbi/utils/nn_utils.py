# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from itertools import chain
from typing import Optional
from warnings import warn

import nflows.nn.nde.made as made
import nflows.transforms.made as transform_made
import numpy as np
import torch
import torch.nn.functional as F
from nflows import distributions as distributions_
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


def get_condition_numel(
    batch_condition: Tensor, embedding_net: Optional[nn.Module] = None
) -> int:
    """Return the number of features of the embedded condition.

    For networks that take a flat vector per simulation as condition. sbi does not
    flatten a multi-dimensional condition on its own: the user chooses how to reduce
    it.

    Args:
        batch_condition: Batch of conditions.
        embedding_net: Optional embedding network.

    Returns:
        Number of features after optional embedding.

    Raises:
        ValueError: If the embedded condition is not one flat vector per simulation.
    """
    if embedding_net is None:
        embedding_net = nn.Identity()
    embedded = probe_module(embedding_net, batch_condition[:1])
    if embedded.ndim != 2:
        raise ValueError(
            "The estimator needs one flat vector per simulation as condition, but got "
            f"shape {tuple(embedded.shape[1:])} per simulation after the embedding "
            "net. sbi does not flatten it for you. Pass an embedding net that returns "
            "a flat vector: `nn.Flatten()` for a few values, or a network such as a "
            'CNN for images, e.g. `posterior_nn("maf", embedding_net=nn.Flatten())`. '
            "In `classifier_nn` for NRE, the arguments are `embedding_net_x` and "
            "`embedding_net_theta`."
        )
    return embedded.numel()


def check_flat_rows(x: Tensor, name: str = "x") -> None:
    """Raise if samples whose density is modeled are not flat rows.

    A trainable embedding cannot reduce a variable whose density is learned, so
    these samples must have shape `(num_samples, num_features)`.

    Args:
        x: Samples.
        name: Name of the variable, for the message.

    Raises:
        ValueError: If `x` has more than two dimensions.
    """
    if x.ndim > 2:
        raise ValueError(
            f"{name} must have shape (num_samples, num_features), but got shape "
            f"{tuple(x.shape)}. Its density is modeled, so no embedding net can "
            f"reduce it. Flatten it with `{name}.reshape(len({name}), -1)`, or pass "
            "it through a trained, frozen embedding net first."
        )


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

    def forward(self, inputs: Tensor, context: Optional[Tensor] = None) -> Tensor:
        dummy_input = inputs.new_zeros(inputs.shape[:-1] + (1,))
        outputs = super().forward(torch.cat((dummy_input, inputs), dim=-1), context)
        # The outputs of each feature sit next to each other, so the first
        # self.output_multiplier outputs belong to the dummy input.
        return outputs[..., self.output_multiplier :]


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
