# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from math import prod
from typing import List, Literal, Optional, Tuple, Union

import torch
from torch import Tensor, nn

from sbi.neural_nets.embedding_nets.fully_connected import FCEmbedding


def _validate_cnn_input_shape(x: Tensor, input_shape: Tuple) -> None:
    """Validate a flat or channel-first CNN input shape.

    Args:
        x: Input tensor with a batch dimension.
        input_shape: Expected shape after the batch dimension.

    Raises:
        ValueError: If the trailing input shape is not supported.
    """
    trailing_shape = tuple(x.shape[1:])
    valid_shapes = (input_shape, (prod(input_shape),))
    if input_shape[0] == 1:
        valid_shapes += (input_shape[1:],)
    if trailing_shape not in valid_shapes:
        raise ValueError(
            "Expected flat or channel-first input with trailing shape "
            f"in {valid_shapes}, but got {trailing_shape}."
        )


def calculate_filter_output_size(input_size, padding, dilation, kernel, stride) -> int:
    """Returns output size of a filter given filter arguments.

    Uses formulas from https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html.
    """

    return int(
        (int(input_size) + 2 * int(padding) - int(dilation) * (int(kernel) - 1) - 1)
        / int(stride)
        + 1
    )


def get_new_cnn_output_size(
    input_shape: Tuple,
    conv_layer: Union[nn.Conv1d, nn.Conv2d],
    pool: Union[nn.MaxPool1d, nn.MaxPool2d],
) -> Union[Tuple[int], Tuple[int, int]]:
    """Returns new output size after applying a given convolution and pooling.

    Args:
        input_shape: tup.
        conv_layer: applied convolutional layers
        pool: applied pooling layer

    Returns:
        new output dimension of the cnn layer.

    """
    assert isinstance(input_shape, Tuple), "input shape must be Tuple."
    assert 0 < len(input_shape) < 3, "input shape must be 1 or 2d."
    assert isinstance(conv_layer.padding, Tuple), "conv layer attributes must be Tuple."
    assert isinstance(pool.padding, int), "pool layer attributes must be integers."

    out_after_conv = [
        calculate_filter_output_size(
            input_shape[i],
            conv_layer.padding[i],
            conv_layer.dilation[i],
            conv_layer.kernel_size[i],
            conv_layer.stride[i],
        )
        for i in range(len(input_shape))
    ]
    out_after_pool = [
        calculate_filter_output_size(
            out_after_conv[i],
            pool.padding,
            pool.dilation,
            pool.kernel_size,
            pool.stride,
        )
        for i in range(len(input_shape))
    ]
    return tuple(out_after_pool)  # pyright: ignore[reportReturnType]


# Maps each `normalization` name to a layer built from (channels, num_groups,
# use_2d_cnn). Used both to validate the name and to build the layer.
_NORM_LAYERS = {
    # One group normalizes over channels and spatial dimensions jointly.
    "layer": lambda channels, num_groups, use_2d_cnn: nn.GroupNorm(1, channels),
    "group": lambda channels, num_groups, use_2d_cnn: nn.GroupNorm(
        num_groups, channels
    ),
    "batch": lambda channels, num_groups, use_2d_cnn: (
        nn.BatchNorm2d(channels) if use_2d_cnn else nn.BatchNorm1d(channels)
    ),
}


class CNNEmbedding(nn.Module):
    """Convolutional embedding network with channel-first 1D or 2D inputs.

    Examples
    --------

    ::

        import torch
        from sbi.neural_nets.embedding_nets import CNNEmbedding

        embedding_net = CNNEmbedding(
            input_shape=(28, 28),
            in_channels=1,
            output_dim=20,
        )

        x = torch.randn(32, 1, 28, 28)
        embeddings = embedding_net(x)

        print(embeddings.shape)
        # torch.Size([32, 20])
    """

    def __init__(
        self,
        input_shape: Tuple,
        in_channels: int = 1,
        out_channels_per_layer: Optional[List] = None,
        num_conv_layers: int = 2,
        num_linear_layers: int = 2,
        num_linear_units: int = 50,
        output_dim: int = 20,
        kernel_size: int = 5,
        pool_kernel_size: int = 2,
        normalization: Optional[Literal["layer", "group", "batch"]] = None,
        num_groups: Optional[int] = None,
    ):
        """Convolutional embedding network.

        Applies `num_conv_layers` blocks of convolution, ReLU and max pooling,
        followed by fully connected layers. A 1D `input_shape` uses `Conv1d` and
        `MaxPool1d`, a 2D `input_shape` uses `Conv2d` and `MaxPool2d`. Each
        convolution (stride 1, padding 1) turns a spatial size `n` into
        `n + 3 - kernel_size`, and each pooling step then divides it by
        `pool_kernel_size`, rounding down.

        Args:
            input_shape: Spatial input shape without batch or channel dimensions, e.g.,
                (28,) for 1D or (28, 28) for 2D. Inputs may be flat or use
                channel-first layout.
            in_channels: Number of input channels, e.g., 3 for RGB images.
            out_channels_per_layer: Number of output channels of each convolutional
                layer, one entry per layer. Defaults to 6 channels in the first
                layer, doubling in each further layer, e.g., `[6, 12]` for two
                layers.
            num_conv_layers: Number of convolutional layers.
            num_linear_layers: Number of fully connected layers, at least 2.
            num_linear_units: Number of hidden units in the fully connected layers.
            output_dim: Number of output units of the final layer.
            kernel_size: Kernel size of every convolutional layer.
            pool_kernel_size: Kernel size of the max pooling after every
                convolutional layer.
            normalization: Normalization between each convolution and its ReLU:
                `"layer"` (over channels and spatial dimensions), `"group"`
                (`num_groups` groups of channels), `"batch"`, or None for none.
                `"batch"` couples the samples of a training batch: in training
                mode, each embedding depends on the other samples in its batch.
            num_groups: Number of channel groups. Required for
                `normalization="group"` and must divide every entry of
                `out_channels_per_layer`; must be None otherwise.

        Unlike `"batch"`, `"layer"` and `"group"` do not depend on the batch
        size (Wu & He, 2018, "Group Normalization"). The default builds the plain
        network of earlier versions, so saved weights still load.

        Raises:
            ValueError: If an option is invalid, e.g., if a `"layer"` or
                `"group"` normalization group would hold a single value, which
                GroupNorm maps to zero regardless of the input.
        """
        super(CNNEmbedding, self).__init__()

        if not isinstance(input_shape, tuple):
            raise TypeError(
                "input_shape must be a tuple, e.g., (28,) or (28, 28), but got "
                f"{type(input_shape).__name__}."
            )
        if not 0 < len(input_shape) < 3:
            raise ValueError(
                "input_shape must have length 1 or 2, e.g., (28,) or (28, 28). "
                "Pass the number of channels as in_channels."
            )

        use_2d_cnn = len(input_shape) == 2
        conv_module = nn.Conv2d if use_2d_cnn else nn.Conv1d
        pool_module = nn.MaxPool2d if use_2d_cnn else nn.MaxPool1d

        if pool_kernel_size < 1:
            raise ValueError(
                f"pool_kernel_size must be at least 1, but got {pool_kernel_size}."
            )
        if num_conv_layers < 1:
            raise ValueError(
                f"num_conv_layers must be at least 1, but got {num_conv_layers}."
            )
        if out_channels_per_layer is None:
            out_channels_per_layer = [6 * 2**ii for ii in range(num_conv_layers)]
        if len(out_channels_per_layer) != num_conv_layers:
            raise ValueError(
                f"out_channels_per_layer has {len(out_channels_per_layer)} entries, "
                f"but num_conv_layers is {num_conv_layers}. Pass one entry per "
                "convolutional layer."
            )
        if normalization is not None and normalization not in _NORM_LAYERS:
            raise ValueError(
                f"normalization must be None or one of {list(_NORM_LAYERS)}, but "
                f"got {normalization!r}."
            )
        if normalization == "group":
            if num_groups is None:
                raise ValueError("normalization='group' requires num_groups.")
            if num_groups < 1:
                raise ValueError(
                    f"num_groups must be at least 1, but got {num_groups}."
                )
            if any(channels % num_groups != 0 for channels in out_channels_per_layer):
                raise ValueError(
                    f"num_groups={num_groups} must divide every entry of "
                    f"out_channels_per_layer={out_channels_per_layer}."
                )
        elif num_groups is not None:
            raise ValueError(
                "num_groups is only used with normalization='group', but got "
                f"normalization={normalization!r} and num_groups={num_groups}."
            )

        # define input shape with channel
        self.input_shape = (in_channels, *input_shape)

        # Construct CNN feature extractor.
        cnn_layers = []
        cnn_output_size = input_shape
        stride = 1
        padding = 1

        for ii in range(num_conv_layers):
            conv_layer = conv_module(
                in_channels=in_channels if ii == 0 else out_channels_per_layer[ii - 1],
                out_channels=out_channels_per_layer[ii],
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )
            pool = pool_module(kernel_size=pool_kernel_size)
            cnn_layers.append(conv_layer)
            # Without a norm, the layer indices and so the state_dict keys stay as
            # in earlier versions.
            if normalization is not None:
                cnn_layers.append(
                    _NORM_LAYERS[normalization](
                        out_channels_per_layer[ii], num_groups, use_2d_cnn
                    )
                )
            cnn_layers += [nn.ReLU(inplace=True), pool]
            # The norm sees the conv output, i.e., the size before pooling.
            conv_output_size = [
                calculate_filter_output_size(
                    size,
                    conv_layer.padding[dim],
                    conv_layer.dilation[dim],
                    conv_layer.kernel_size[dim],
                    conv_layer.stride[dim],
                )
                for dim, size in enumerate(cnn_output_size)
            ]
            # Calculate change of output size of each CNN layer
            cnn_output_size = get_new_cnn_output_size(cnn_output_size, conv_layer, pool)

            if not all(size > 0 for size in cnn_output_size):
                fewer_layers_hint = (
                    f", or set num_conv_layers to at most {ii}" if ii > 0 else ""
                )
                raise ValueError(
                    f"CNN output size {cnn_output_size} is not positive at layer "
                    f"{ii + 1}. Use a smaller kernel_size or pool_kernel_size"
                    f"{fewer_layers_hint}."
                )
            if normalization in ("layer", "group"):
                # num_groups is None for "layer", i.e., a single group.
                values_per_group = (
                    out_channels_per_layer[ii]
                    // (num_groups or 1)
                    * prod(conv_output_size)
                )
                if values_per_group == 1:
                    raise ValueError(
                        f"With normalization={normalization!r}, each normalization "
                        f"group at layer {ii + 1} holds a single value, which "
                        "GroupNorm maps to zero, so the embedding would ignore "
                        "its input. Use fewer groups, more channels or a larger "
                        "conv output (larger input or smaller kernel_size)."
                    )

        self.cnn_subnet = nn.Sequential(*cnn_layers)

        # Construct linear post processing net.
        self.linear_subnet = FCEmbedding(
            input_dim=out_channels_per_layer[-1]
            * torch.prod(torch.tensor(cnn_output_size)),
            output_dim=output_dim,
            num_layers=num_linear_layers,
            num_hiddens=num_linear_units,
        )

    # Defining the forward pass
    def forward(self, x: Tensor) -> Tensor:
        """Embed a batch of inputs.

        Args:
            x: Inputs of shape `(batch_dim, in_channels, *input_shape)`. A flat
                `(batch_dim, in_channels * prod(input_shape))` is also accepted, as
                is `(batch_dim, *input_shape)` when `in_channels` is 1.

        Returns:
            Embeddings of shape `(batch_dim, output_dim)`.

        Raises:
            ValueError: If the trailing shape of `x` is none of the above.
        """
        batch_size = x.size(0)
        _validate_cnn_input_shape(x, self.input_shape)

        # reshape to account for single channel data.
        x = self.cnn_subnet(x.reshape(batch_size, *self.input_shape))
        # flatten for linear layers.
        x = x.reshape(batch_size, -1)
        x = self.linear_subnet(x)
        return x
