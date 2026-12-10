# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import inspect
import math
import warnings
from dataclasses import dataclass, field, fields, replace
from typing import Callable, ClassVar, Literal, Optional, Sequence, Union

import torch
import torch.nn as nn
from torch import Tensor

from sbi.neural_nets.estimators.base import (
    ConditionalVectorFieldEstimator,
    MaskedConditionalVectorFieldEstimator,
)
from sbi.neural_nets.estimators.flowmatching_estimator import (
    FlowMatchingEstimator,
    MaskedFlowMatchingEstimator,
)
from sbi.neural_nets.estimators.score_estimator import (
    MaskedConditionalScoreEstimator,
    MaskedSubVPScoreEstimator,
    MaskedVEScoreEstimator,
    MaskedVPScoreEstimator,
    SubVPScoreEstimator,
    VEScoreEstimator,
    VPScoreEstimator,
)
from sbi.neural_nets.net_builders.estimator_configs import (
    VF_MODELS,
    _VALID_VF_MODELS,
    _PerModelConfigBase,
)
from sbi.utils.nn_utils import get_numel
from sbi.utils.sbiutils import (
    _warn_if_below_resolution,
    build_z_scored_embedding_net,
    z_score_parser,
    z_standardization,
)
from sbi.utils.user_input_checks import check_data_device
from sbi.utils.vector_field_utils import MaskedVectorFieldNet, VectorFieldNet


@torch.no_grad()
def _probe_module(module: nn.Module, *inputs: Tensor) -> Tensor:
    """Run one forward pass in eval mode, restoring training modes and RNG state."""
    training_modes = {child: child.training for child in module.modules()}
    devices = [inputs[0].device] if inputs[0].is_cuda else []
    try:
        module.to(inputs[0].device).eval()
        with torch.random.fork_rng(devices=devices):
            return module(*inputs)
    finally:
        for child, training in training_modes.items():
            child.training = training


def _compute_theta_standardization(
    batch_x: Tensor,
    z_score_x: Optional[str],
    compose_standardization: bool,
):
    """Return internal normalization and optional boundary-affine statistics."""
    if compose_standardization:
        shift, scale = z_standardization(batch_x, structured_dims=False)
        scale = scale.clamp_min(1e-20)
        return torch.zeros_like(shift), torch.ones_like(scale), shift, scale

    z_score_x_bool, structured_x = z_score_parser(z_score_x)
    if z_score_x_bool:
        # std_0 is also the data spread of the Gaussian baseline, so a constant
        # parameter keeps its near-zero spread.
        mean_0, std_0 = z_standardization(
            batch_x, structured_x, unit_std_for_constant=False
        )
    else:
        mean_0, std_0 = 0, 1
    return mean_0, std_0, None, None


# ======= Time Embedding Shared Components =======


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal time embedding as used in Vaswani et al. (2017).

    Can be used for time embedding in both vector field nets.
    """

    def __init__(self, embed_dim: int = 16, max_freq: float = 0.01):
        """Initialize sinusoidal embedding.

        args:
            embed_dim: dimension of the embedding (must be even)
            max_freq: maximum frequency denominator
        """
        super().__init__()
        if embed_dim % 2 != 0:
            raise ValueError("embedding dimension must be even")

        self.embed_dim = embed_dim
        self.max_freq = max_freq
        # compute frequency bands
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2) * (-math.log(max_freq) / embed_dim)
        )
        self.register_buffer("div_term", div_term)
        self.out_features = embed_dim

    def forward(self, t: Tensor) -> Tensor:
        """Embed time using transformer sinusoidal embeddings.

        args:
            t: time tensor of shape (batch_size, 1) or (batch_size,) or scalar ()

        returns:
            time embedding of shape (batch_size, embed_dim) or (embed_dim,)
            for scalar input
        """
        # handle scalar inputs (0-dim tensors)
        if t.ndim == 0:
            # create output for a single time point
            time_embedding = torch.zeros(self.embed_dim, device=t.device)
            time_embedding[0::2] = torch.sin(t * self.div_term)
            time_embedding[1::2] = torch.cos(t * self.div_term)
            return time_embedding.unsqueeze(0)

        # ensure time has the right shape for broadcasting
        if t.ndim == 1:
            t = t.unsqueeze(-1)

        # create embeddings pe(pos, 2i) = sin(pos/1000^(2i/d))
        # pe(pos, 2i+1) = cos(pos/1000^(2i/d))
        time_embedding = torch.zeros(t.shape[:-1] + (self.embed_dim,), device=t.device)
        time_embedding[:, 0::2] = torch.sin(t * self.div_term)
        time_embedding[:, 1::2] = torch.cos(t * self.div_term)

        return time_embedding


class RandomFourierTimeEmbedding(nn.Module):
    """Gaussian random features for encoding time steps."""

    def __init__(
        self, embed_dim: int = 100, scale: float = 30.0, learnable: bool = True
    ):
        super().__init__()
        # Randomly sample weights during initialization. These weights are fixed
        # during optimization and are not trainable.
        self.embed_dim = embed_dim
        self.scale = scale
        if not learnable:
            self.register_buffer("W", torch.randn(embed_dim // 2) * scale)
        else:
            self.W = nn.Parameter(torch.randn(embed_dim // 2) * scale)

    def forward(self, times: Tensor) -> Tensor:
        times_proj = times[:, None] * self.W[None, :] * 2 * torch.pi
        embedding = torch.cat([torch.sin(times_proj), torch.cos(times_proj)], dim=-1)
        return torch.squeeze(embedding, dim=1)


# ======= Neural Network Blocks =======


class AdaMLPBlock(nn.Module):
    r"""Residual MLP block module with adaptive layer norm for conditioning.

    Arguments:
        hidden_features: The dimensionality of the MLP block.
        cond_dim: The number of embedding features.
    """

    def __init__(
        self,
        hidden_features: int,
        cond_dim: int,
        mlp_ratio: int = 1,
        activation: type[nn.Module] = nn.GELU,
    ):
        super().__init__()

        self.ada_ln = nn.Sequential(
            nn.Linear(cond_dim, hidden_features),
            nn.SiLU(),
            nn.Linear(hidden_features, 3 * hidden_features),
        )

        # Initialize the last layer to zero
        self.ada_ln[-1].weight.data.zero_()
        self.ada_ln[-1].bias.data.zero_()

        # MLP block
        self.block = nn.Sequential(
            nn.Linear(hidden_features, hidden_features * mlp_ratio),
            activation(),
            nn.Linear(hidden_features * mlp_ratio, hidden_features),
        )

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """
        Arguments:
            x: The input tensor, with shape (B, D_hidden).
            cond: The conditioning tensor, with shape (B, D_emb).

        Returns:
            The output tensor, with shape (B, D_hidden).
        """

        shift_, scale_, gate_ = self.ada_ln(cond).chunk(3, dim=-1)
        gate_ = gate_ + 1.0  # Gate activation: `lambda x: x + 1`.
        y = (scale_ + 1) * x + shift_
        y = self.block(y)
        y = x + gate_ * y

        return y


class GlobalEmbeddingMLP(nn.Module):
    """
    Global embedding MLP that outputs the conditioning embedding
    that is fed into the AdaMLPBlock.
    This MLP takes in the diffusion/flow timestep and the output from embedding net
    and outputs a single embedding vector.
    The timestep is a scalar for each batch, which is converted into
    either sinusoidal or random fourier embeddings.

    Args:
        cond_emb_dim: The dimensionality of the conditioning embedding.
        time_emb_type: Type of time embedding to use, "sinusoidal" or "random_fourier".
        time_emb_dim: The dimensionality of the time embedding.
        sinusoidal_max_freq: The maximum frequency for sinusoidal embeddings.
        fourier_scale: The scale for random fourier embeddings.
        hidden_features: The dimensionality of the MLP block.
        num_intermediate_layers: Number of intermediate MLP blocks (Linear+GeLU+Linear).
        mlp_ratio: The ratio of the hidden dimension to the intermediate dimension.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        time_emb_type: str = "sinusoidal",
        time_emb_dim: int = 32,
        sinusoidal_max_freq: float = 0.01,
        fourier_scale: float = 30.0,
        hidden_features: int = 100,
        num_intermediate_layers: int = 0,
        mlp_ratio: int = 1,
        activation: type[nn.Module] = nn.GELU,
        use_x_emb: bool = True,
    ):
        super().__init__()
        self.num_intermediate_layers = num_intermediate_layers

        if time_emb_type == "sinusoidal":
            self.time_emb = SinusoidalTimeEmbedding(
                embed_dim=time_emb_dim, max_freq=sinusoidal_max_freq
            )
        elif time_emb_type == "random_fourier":
            self.time_emb = RandomFourierTimeEmbedding(
                embed_dim=time_emb_dim, scale=fourier_scale
            )
        else:
            raise ValueError(f"Unknown time embedding type: {time_emb_type}")

        if use_x_emb:
            input_embed_dim = max(time_emb_dim, input_dim)
            self.input_layer = nn.Linear(
                input_embed_dim + time_emb_dim, hidden_features
            )
        else:
            self.input_layer = nn.Linear(time_emb_dim, hidden_features)

        self.mlp_blocks = nn.ModuleList()

        for _i in range(num_intermediate_layers):
            self.mlp_blocks.append(
                nn.Sequential(
                    activation(),
                    nn.Linear(hidden_features, hidden_features * mlp_ratio),
                    activation(),
                    nn.Linear(hidden_features * mlp_ratio, hidden_features),
                )
            )

        self.output_layer = nn.Linear(hidden_features, output_dim)

    def forward(self, t: Tensor, x_emb: Optional[Tensor] = None) -> Tensor:
        t_emb = self.time_emb(t)
        if x_emb is None:
            cond_emb = t_emb
        else:
            try:
                # Pad x_embed by repeating if smaller than time_emb_dim
                # This is just to have the same number of input weights as the time
                # embedding.
                pad_width = max(0, self.time_emb.embed_dim - x_emb.shape[-1])
                # Calculate the new total length after padding
                target_length = x_emb.shape[-1] + pad_width
                # Repeat/cycle the values along the last dimension
                repeats = (target_length + x_emb.shape[-1] - 1) // x_emb.shape[
                    -1
                ]  # Ceiling division
                cycled = x_emb.repeat(*([1] * (x_emb.ndim - 1)), repeats)
                # Truncate to the target length
                x_emb = cycled[..., :target_length]
                cond_emb = (
                    torch.cat([x_emb, t_emb], dim=-1) if x_emb is not None else t_emb
                )
            except RuntimeError as e:
                if isinstance(x_emb, Tensor):
                    shapes = f"x_emb shape: {x_emb.shape},"
                else:
                    shapes = "x_emb shape: No Tensor,"
                shapes += f"t_emb shape: {t_emb.shape}"
                raise RuntimeError(
                    f"Failed to concatenate embeddings with shapes {shapes}"
                ) from e

        cond_emb = self.input_layer(cond_emb)
        for mlp_block in self.mlp_blocks:
            cond_emb = mlp_block(cond_emb)
        return self.output_layer(cond_emb)


class VectorFieldMLP(VectorFieldNet):
    """MLP for vector field estimation"""

    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        time_emb_dim: int,
        hidden_features: int = 100,
        num_layers: int = 5,
        activation: type[nn.Module] = nn.GELU,
        layer_norm: bool = True,
        skip_connections: bool = True,
        time_emb_type: str = "random_fourier",
        sinusoidal_max_freq: float = 1000.0,
        fourier_scale: float = 30.0,
    ):
        """Initialize vector field MLP.

        Args:
            input_dim: Dimension of the input (theta or state).
            condition_dim: Dimension of the conditioning variable.
            time_emb_dim: Dimension of the time embedding.
            hidden_features: Number of hidden features in each layer.
            num_layers: Number of layers in the network.
            activation: Activation function.
            layer_norm: Whether to use layer normalization.
            skip_connections: Whether to use skip connections.
            time_emb_type: Type of time embedding ("sinusoidal" or "random_fourier").
            sinusoidal_max_freq: Maximum frequency for sinusoidal embeddings.
            fourier_scale: Scale for random fourier embeddings.
        """
        super().__init__()

        self.skip_connections = skip_connections
        self.layer_norm = layer_norm

        # Input layers
        self.input_layer = nn.Linear(input_dim, hidden_features)
        self.condition_layer = nn.Linear(condition_dim, hidden_features)
        self.input_merge_layer = nn.Linear(
            hidden_features + hidden_features, hidden_features
        )

        # Time embedding
        if time_emb_type == "sinusoidal":
            self.time_emb = SinusoidalTimeEmbedding(
                embed_dim=time_emb_dim, max_freq=sinusoidal_max_freq
            )
        elif time_emb_type == "random_fourier":
            self.time_emb = RandomFourierTimeEmbedding(
                embed_dim=time_emb_dim, scale=fourier_scale
            )
        else:
            raise ValueError(f"Unknown time embedding type: {time_emb_type}")

        # Main network layers
        self.activation = activation()
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.Linear(hidden_features, hidden_features))

        # Layer normalization if enabled
        if layer_norm:
            self.layers_norm = nn.ModuleList()
            for _ in range(num_layers):
                self.layers_norm.append(nn.LayerNorm(hidden_features))

        # Time embedding projection
        self.time_linear_layer = nn.Linear(time_emb_dim, hidden_features)

        # Output layer
        self.output_layer = nn.Linear(hidden_features, input_dim)
        nn.init.zeros_(self.output_layer.weight)

    def forward(self, input: Tensor, condition: Tensor, t: Tensor) -> Tensor:
        """Forward pass through the MLP.

        Args:
            input: Input tensor on which the vector field is evaluated.
            condition: Condition for the conditional vector field.
            t: Time embedding.

        Returns:
            Vector field evaluation at the provided points.
        """
        # Process inputs
        input_emb = self.input_layer(input)
        condition_emb = self.condition_layer(condition)
        h = self.input_merge_layer(
            self.activation(torch.cat([input_emb, condition_emb], dim=-1))
        )

        # Process time embedding
        t_emb = self.time_emb(t)
        t_emb = self.time_linear_layer(t_emb)

        # Main network forward pass
        h = self.activation(h)
        for i in range(len(self.layers)):
            h_old = h
            h = self.layers[i](h)
            h = self.activation(h)
            h += t_emb
            if self.skip_connections:
                h += h_old
            if self.layer_norm:
                h = self.layers_norm[i](h)

        return self.output_layer(h)


class VectorFieldAdaMLP(VectorFieldNet):
    """MLP for vector field estimation

    Architecture adapted from "Scalable Diffusion Models with Transformers"
    (Peebles & Xie, 2022) with adaptive layer norm for conditioning.
    """

    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        condition_emb_dim: int,
        time_emb_dim: int,
        hidden_features: int = 100,
        num_layers: int = 5,
        global_mlp_ratio: int = 4,
        num_intermediate_mlp_layers: int = 0,
        adamlp_ratio: int = 4,
        activation: type[nn.Module] = nn.GELU,
        time_emb_type: str = "sinusoidal",
        sinusoidal_max_freq: float = 1000.0,
        fourier_scale: float = 30.0,
    ):
        """Initialize vector field MLP.

        Args:
            input_dim: Dimension of the input (theta or state).
            condition_emb_dim: Dimension of the conditioning variable.
            time_emb_dim: Dimension of the time embedding.
            hidden_features: Number of hidden features in each layer.
            num_layers: Number of layers in the network.
            global_mlp_ratio: Ratio of the hidden dimension to the intermediate
                dimension in the global MLP.
            num_intermediate_mlp_layers: Number of intermediate MLP blocks
                (Linear+GeLU+Linear) in the global MLP.
            adamlp_ratio: Ratio of the hidden dimension to the intermediate
                dimension in the AdaMLPBlock.
            activation: Activation function.
            time_emb_type: Type of time embedding to use, "sinusoidal" or
                "random_fourier".
            sinusoidal_max_freq: The maximum frequency for sinusoidal embeddings.
            fourier_scale: The scale for random fourier embeddings.
        """
        super().__init__()

        self.layers = nn.ModuleList()

        # Global MLP for time and condition embedding
        self.global_mlp = GlobalEmbeddingMLP(
            input_dim=condition_dim,
            output_dim=condition_emb_dim,
            time_emb_dim=time_emb_dim,
            num_intermediate_layers=num_intermediate_mlp_layers,
            mlp_ratio=global_mlp_ratio,
            time_emb_type=time_emb_type,
            sinusoidal_max_freq=sinusoidal_max_freq,
            fourier_scale=fourier_scale,
            activation=activation,
        )
        self.input_dim = hidden_features
        # Input layer
        self.layers.append(nn.Linear(input_dim, hidden_features))

        # Hidden layers
        for _ in range(num_layers):
            self.layers.append(
                AdaMLPBlock(
                    hidden_features=hidden_features,
                    cond_dim=condition_emb_dim,
                    mlp_ratio=adamlp_ratio,
                    activation=activation,
                )
            )

        # Output layer
        self.layers.append(nn.Linear(hidden_features, input_dim, bias=False))
        nn.init.zeros_(self.layers[-1].weight)

    def forward(self, input: Tensor, condition: Tensor, t: Tensor) -> Tensor:
        """Forward pass through the MLP.

        Args:
            input: Parameters (for FMPE) or state (for NPSE).
            condition: Conditioning information.
            t: Time parameter embedding.

        Returns:
            Vector field evaluation at the provided points.
        """

        h = input

        # Get condition embedding
        cond_emb = self.global_mlp(t, x_emb=condition)

        # Forward pass through MLP
        h = self.layers[0](h)  # input to hidden layer

        for layer in self.layers[1:-1]:  # hidden layers
            h = layer(h, cond_emb)

        h = self.layers[-1](h)  # hidden to output

        return h


def _per_head_attn_mask(
    mask: Optional[Tensor], batch_size: int, num_heads: int
) -> Optional[Tensor]:
    """Bring an attention mask into the shape `nn.MultiheadAttention` accepts.

    Args:
        mask: `None`, a mask `(T, T)` shared by the batch, a per-sample mask
            `(B, T, T)`, or an already per-head mask `(B * num_heads, T, T)`.
        batch_size: Batch size `B`.
        num_heads: Number of attention heads.

    Returns:
        `None`, a `(T, T)` mask, or a `(B * num_heads, T, T)` mask.
    """
    if mask is None or mask.dim() == 2:
        return mask
    if mask.dim() != 3:
        raise ValueError(f"Unsupported attention mask shape: {tuple(mask.shape)}.")
    if mask.shape[0] == batch_size * num_heads:
        return mask
    seq_length = mask.shape[-1]
    return (
        mask.unsqueeze(1)
        .expand(batch_size, num_heads, seq_length, seq_length)
        .reshape(batch_size * num_heads, seq_length, seq_length)
    )


class TimeAdditiveBlock(nn.Module):
    def __init__(
        self,
        hidden_features: int,
        cond_dim: int,
        num_heads: int,
        mlp_ratio: int = 2,
        activation: type[nn.Module] = nn.GELU,
    ):
        """Initialize masked time additive transformer block.

        args:
            hidden_dim: dimension of hidden features
            cond_dim: dimension of conditioning features
            num_heads: number of attention heads
            mlp_ratio: ratio for mlp hidden dimension
            activation: activation function
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_features)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_features, num_heads=num_heads, batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_features)
        self.mlp_fc1 = nn.Linear(hidden_features, int(hidden_features * mlp_ratio))
        self.mlp_act = activation()
        self.mlp_time_proj = nn.Linear(cond_dim, int(hidden_features * mlp_ratio))
        self.mlp_fc2 = nn.Linear(int(hidden_features * mlp_ratio), hidden_features)

    def forward(self, x: Tensor, cond: Tensor, mask: Optional[Tensor] = None):
        batch_size, seq_length, _ = x.shape

        # First LayerNorm and self-attention with masking
        x_norm = self.norm1(x)

        mask = _per_head_attn_mask(mask, batch_size, self.attn.num_heads)
        attn_out, _ = self.attn(
            query=x_norm, key=x_norm, value=x_norm, attn_mask=mask, need_weights=False
        )
        x = x + attn_out

        # Second LayerNorm and MLP with time conditioning
        x_norm = self.norm2(x)
        x_mlp = self.mlp_fc1(x_norm)
        time_emb = self.mlp_time_proj(cond).unsqueeze(1)
        x_mlp = x_mlp + time_emb
        x_mlp = self.mlp_act(x_mlp)
        x_mlp = self.mlp_fc2(x_mlp)

        x = x + x_mlp
        return x


class DiTBlock(nn.Module):
    """transformer block with adaptive layer norm for conditioning.

    Architecture adapted from "Scalable Diffusion Models with Transformers"
    (Peebles & Xie, 2022) with adaptive layer norm for conditioning.
    """

    def __init__(
        self,
        hidden_features: int,
        cond_dim: int,
        num_heads: int,
        mlp_ratio: int = 4,
        activation: type[nn.Module] = nn.GELU,
    ):
        """Initialize dit transformer block.

        args:
            hidden_features: dimension of hidden features
            cond_dim: dimension of conditioning features
            num_heads: number of attention heads
            mlp_ratio: ratio for mlp hidden dimension
            activation: activation function
        """
        super().__init__()

        # adaptive layer norm for attention
        self.ada_affine = nn.Sequential(
            nn.Linear(cond_dim, hidden_features * 3),
            nn.SiLU(),
            nn.Linear(
                hidden_features * 3, 6 * hidden_features
            ),  # 3 for attn, 3 for mlp
        )

        # initialize last layer to zero
        self.ada_affine[-1].weight.data.zero_()
        self.ada_affine[-1].bias.data.zero_()

        # attention
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_features,
            num_heads=num_heads,
            batch_first=True,
        )

        # mlp
        self.mlp = nn.Sequential(
            nn.Linear(hidden_features, hidden_features * mlp_ratio),
            activation(),
            nn.Linear(hidden_features * mlp_ratio, hidden_features),
        )

        # layer norms
        self.norm1 = nn.LayerNorm(hidden_features)
        self.norm2 = nn.LayerNorm(hidden_features)

    def forward(self, x: Tensor, cond: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Forward pass through the block.

        args:
            x: input tensor
            cond: conditioning tensor
            mask: attention mask

        returns:
            output tensor
        """
        # get adaptive ln parameters
        ada_params = self.ada_affine(cond)
        attn_shift, attn_scale, attn_gate, mlp_shift, mlp_scale, mlp_gate = (
            ada_params.chunk(6, dim=-1)
        )

        batch_size = x.shape[0]

        # Handle reshaping more carefully to preserve batch dimension
        attn_scale = attn_scale.view(batch_size, 1, -1)
        attn_shift = attn_shift.view(batch_size, 1, -1)
        attn_gate = attn_gate.view(batch_size, 1, -1)
        mlp_scale = mlp_scale.view(batch_size, 1, -1)
        mlp_shift = mlp_shift.view(batch_size, 1, -1)
        mlp_gate = mlp_gate.view(batch_size, 1, -1)

        attn_gate = attn_gate + 1.0  # Gate activation: `lambda x: x + 1`.
        mlp_gate = mlp_gate + 1.0  # Gate activation: `lambda x: x + 1`.

        # attention with adaptive ln
        x_norm = self.norm1(x)
        x_norm = x_norm * (attn_scale + 1) + attn_shift

        # self-attention
        mask = _per_head_attn_mask(mask, batch_size, self.attn.num_heads)
        attn_out, _ = self.attn(
            x_norm, x_norm, x_norm, attn_mask=mask, need_weights=False
        )
        x = x + attn_gate * attn_out

        # mlp with adaptive ln
        x_norm = self.norm2(x)
        x_norm = x_norm * (mlp_scale + 1) + mlp_shift

        # mlp
        mlp_out = self.mlp(x_norm)
        x = x + mlp_gate * mlp_out

        return x


class DiTBlockWithCrossAttention(nn.Module):
    """DiT block with cross-attention on conditioning and adaptive layernorm on time.

    This block implements a transformer block with:
    1. Self-attention on the input
    2. Cross-attention on the conditioning
    3. Adaptive layer normalization based on time embedding
    """

    def __init__(
        self,
        hidden_features: int,
        cond_dim: int,
        time_emb_dim: int,
        num_heads: int,
        mlp_ratio: int = 4,
        activation: type[nn.Module] = nn.GELU,
    ):
        super().__init__()

        # time embedding to adaptive layer norm parameters
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, hidden_features),
            nn.SiLU(),
            nn.Linear(hidden_features, 6 * hidden_features),  # 3 pairs of scale/shift
        )

        # initialize the last layer to zero
        self.time_mlp[-1].weight.data.zero_()
        self.time_mlp[-1].bias.data.zero_()

        # self-attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_features, num_heads=num_heads, batch_first=True
        )

        # project conditioning to hidden dimension
        self.cond_proj = nn.Linear(cond_dim, hidden_features)

        # cross-attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_features,
            num_heads=num_heads,
            batch_first=True,
        )

        # mlp
        self.mlp = nn.Sequential(
            nn.Linear(hidden_features, hidden_features * mlp_ratio),
            activation(),
            nn.Linear(hidden_features * mlp_ratio, hidden_features),
        )

        # layer norms
        self.norm1 = nn.LayerNorm(hidden_features)
        self.norm2 = nn.LayerNorm(hidden_features)
        self.norm3 = nn.LayerNorm(hidden_features)

    def forward(
        self, x: Tensor, cross_attention_condition: Tensor, time_condition: Tensor
    ) -> Tensor:
        """forward pass through the block.

        args:
            x: input tensor (b, d)
            cross_attention_condition: conditioning tensor (b, d)
            time_condition: time embedding tensor (b, d_t)

        returns:
            output tensor (b, d)
        """
        # get adaptive ln parameters from time embedding
        time_params = self.time_mlp(time_condition)
        attn_scale, attn_shift, attn_gate, mlp_scale, mlp_shift, mlp_gate = (
            time_params.chunk(6, dim=-1)
        )

        # unsqueeze to broadcast to sequence dimension
        attn_scale = attn_scale.unsqueeze(1)
        attn_shift = attn_shift.unsqueeze(1)
        attn_gate = attn_gate.unsqueeze(1)
        mlp_scale = mlp_scale.unsqueeze(1)
        mlp_shift = mlp_shift.unsqueeze(1)
        mlp_gate = mlp_gate.unsqueeze(1)

        attn_gate = attn_gate + 1.0  # Gate activation: `lambda x: x + 1`.
        mlp_gate = mlp_gate + 1.0  # Gate activation: `lambda x: x + 1`.

        # self-attention with adaptive ln
        x_norm = self.norm1(x)
        x_norm = x_norm * (attn_scale + 1) + attn_shift

        # self-attention
        self_attn_out, _ = self.self_attn(x_norm, x_norm, x_norm)
        x = x + attn_gate * self_attn_out

        # cross-attention with adaptive ln
        x_norm = self.norm2(x)
        x_norm = x_norm * (mlp_scale + 1) + mlp_shift

        # cross-attention with conditioning (no adaptive ln here)

        # project conditioning to hidden dimension
        cond_emb = self.cond_proj(cross_attention_condition)
        cross_attn_out, _ = self.cross_attn(query=x_norm, key=cond_emb, value=cond_emb)
        x = x + cross_attn_out

        # mlp with adaptive ln
        x_norm = self.norm3(x)
        x_norm = x_norm * (mlp_scale + 1) + mlp_shift

        # mlp
        mlp_out = self.mlp(x_norm)
        x = x + mlp_gate * mlp_out

        return x


class VectorFieldTransformer(VectorFieldNet):
    """Transformer for vector field estimation.

    This class implements a DiT-style transformer architecture
    for vector field estimation, using adaptive layer normalization
    for conditioning.
    """

    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        hidden_features: int = 100,
        num_layers: int = 5,
        num_heads: int = 10,
        mlp_ratio: int = 4,
        time_emb_dim: int = 32,
        time_emb_type: str = "sinusoidal",
        sinusoidal_max_freq: float = 1000.0,
        fourier_scale: float = 30.0,
        activation: type[nn.Module] = nn.GELU,
        is_x_emb_seq: bool = False,
        global_mlp_ratio: int = 4,
        num_intermediate_mlp_layers: int = 0,
        positional_encoding: Optional[nn.Module] = None,
    ):
        """Initialize dit-style transformer vector field network.

        Args:
            input_dim: Dimension of input data (e.g. theta).
            condition_dim: Dimension of conditioning data (e.g. x).
            hidden_features: Dimension of hidden features.
            num_layers: Number of transformer layers.
            num_heads: Number of attention heads.
            mlp_ratio: Ratio for mlp hidden dimension.
            time_emb_dim: Dimension of time embedding.
            time_emb_type: Type of time embedding ('sinusoidal' or
                'random_fourier').
            sinusoidal_max_freq: Maximum frequency for sinusoidal embedding.
            fourier_scale: Scale for fourier embedding.
            activation: Activation function.
            is_x_emb_seq: Whether x_emb is a sequence (if true, cross-attention is
                used).
            global_mlp_ratio: Ratio for global MLP hidden dimension.
            num_intermediate_mlp_layers: Number of intermediate layers in global MLP.
            positional_encoding: Custom positional encoding module. If None, uses
                nn.Embedding.
        """
        super().__init__()

        self.layers = nn.ModuleList()

        # global embedding mlp for conditioning
        self.global_mlp = GlobalEmbeddingMLP(
            input_dim=condition_dim,
            output_dim=hidden_features,
            time_emb_dim=time_emb_dim,
            num_intermediate_layers=num_intermediate_mlp_layers,
            mlp_ratio=global_mlp_ratio,
            time_emb_type=time_emb_type,
            sinusoidal_max_freq=sinusoidal_max_freq,
            fourier_scale=fourier_scale,
            activation=activation,
            use_x_emb=(not is_x_emb_seq),  # x_emb is introduced here if not a sequence
        )

        self.is_x_emb_seq = is_x_emb_seq
        self.input_dim = input_dim
        self.hidden_features = hidden_features

        # input projection
        self.input_proj = nn.Linear(1, hidden_features)

        # This needs some positional encoding
        if positional_encoding is None:
            self.pos_embed_input = nn.Embedding(input_dim, hidden_features)
        else:
            self.pos_embed_input = positional_encoding

        # transformer blocks
        self.blocks = nn.ModuleList([
            (
                DiTBlock(
                    hidden_features=hidden_features,
                    cond_dim=hidden_features,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    activation=activation,
                )
                if not is_x_emb_seq
                else DiTBlockWithCrossAttention(
                    hidden_features=hidden_features,
                    cond_dim=condition_dim,
                    time_emb_dim=hidden_features,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    activation=activation,
                )
            )
            for _ in range(num_layers)
        ])

        # output projection, reshape later
        self.output_proj = nn.Linear(hidden_features, 1)
        nn.init.zeros_(self.output_proj.weight)

    def forward(self, input: Tensor, condition: Tensor, t: Tensor) -> Tensor:
        """Forward pass through the transformer.

        Args:
            input: Input tensor on which the vector field is evaluated.
            condition: Condition for the conditional vector field.
            t: Time embedding.

        Returns:
            Vector field evaluation at the provided points
        """
        # Get condition embedding
        cond_emb = self.global_mlp(
            t, x_emb=condition if not self.is_x_emb_seq else None
        )

        # Project input to hidden dimension using input_proj
        h = self.input_proj(input.unsqueeze(-1))  # [b, d, h]
        pos_emb = self.pos_embed_input(
            torch.arange(input.shape[-1], device=input.device)
        )[None, ...]
        h = h + pos_emb

        # pass through transformer blocks
        for _, block in enumerate(self.blocks):
            if self.is_x_emb_seq:
                h = block(
                    h,
                    cross_attention_condition=condition,
                    time_condition=cond_emb,
                )
            else:
                h = block(h, cond_emb)

        # project to output dimension
        h = self.output_proj(h)
        h = h.squeeze(-1)

        return h


class VectorFieldSimformer(MaskedVectorFieldNet):
    """Simformer for vector field estimation.

    This class implements the Simformer as in Gloeckler et al. (ICML, 2024).
    """

    def __init__(
        self,
        in_features: int,
        num_nodes: int,
        dim_val: int = 64,
        dim_id: int = 32,
        dim_cond: int = 16,
        time_embedding_dim: int = 32,
        hidden_features: int = 100,
        num_layers: int = 4,
        num_heads: int = 4,
        mlp_ratio: int = 2,
        ada_time: bool = False,
        time_emb_type: str = "random_fourier",
        sinusoidal_max_freq: float = 1000.0,
        fourier_scale: float = 30.0,
        activation: type[nn.Module] = nn.GELU,
    ):
        """Initialize a Simformer vector-field network.

        Args:
            in_features: Number of per-node features (F).
            num_nodes: Sequence length / number of nodes (T = m + n).
            dim_val: Value-token embedding dimension.
            dim_id: ID-token embedding dimension.
            dim_cond: Conditioning-token embedding dimension.
            time_embedding_dim: Time embedding dimension.
            hidden_features: Transformer hidden size.
            num_layers: Number of transformer blocks.
            num_heads: Number of attention heads.
            mlp_ratio: Expansion ratio in MLP sub-blocks.
            ada_time: If True, use DiTBlock (adaptive) instead of time-additive.
            time_emb_type: "sinusoidal" or "random_fourier".
            sinusoidal_max_freq: Max freq for sinusoidal time embedding.
            fourier_scale: Scale for random Fourier time embedding.
            activation: Activation class.
        """
        super().__init__()
        # Core dims
        self.in_features = in_features
        self.num_nodes = num_nodes
        self.dim_val = dim_val
        self.dim_id = dim_id
        self.dim_cond = dim_cond
        self.dim_t = time_embedding_dim
        self.dim_hidden = hidden_features
        self.num_layers = num_layers
        self.num_heads = num_heads

        # Tokenize on val
        self.val_linear = nn.Linear(in_features, dim_val)

        # Tokenize on id
        self.id_embedding = nn.Embedding(num_nodes, dim_id)

        # Conditioning parameter
        self.conditioning_parameter = nn.Parameter(torch.randn(1, 1, dim_cond) * 0.5)

        # Time embedding
        if time_emb_type == "sinusoidal":
            self.time_embedding = SinusoidalTimeEmbedding(
                embed_dim=time_embedding_dim, max_freq=sinusoidal_max_freq
            )
        elif time_emb_type == "random_fourier":
            self.time_embedding = RandomFourierTimeEmbedding(
                embed_dim=time_embedding_dim, scale=fourier_scale
            )
        else:
            raise ValueError(
                f"Unknown time_emb_type: {time_emb_type!r}. Must be 'sinusoidal' or "
                "'random_fourier'."
            )

        # Project input tokens to hidden dim
        self.in_proj = nn.Linear(dim_val + dim_id + dim_cond, hidden_features)

        # Transformer blocks
        Block = DiTBlock if ada_time else TimeAdditiveBlock
        self.blocks = nn.ModuleList([
            Block(
                hidden_features=hidden_features,
                cond_dim=time_embedding_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                activation=activation,
            )
            for _ in range(num_layers)
        ])

        # Output projection
        self.out_linear = nn.Linear(hidden_features, in_features)

    def forward(
        self,
        inputs: Tensor,
        t: Tensor,
        condition_mask: Tensor,
        edge_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass through the Simformer.

        Args:
            inputs: Input tensor on which the vector field is evaluated, float, of
                shape `(batch_size, num_variables, in_features)`, or
                `(batch_size, num_variables)` when `in_features == 1`.
            t: Diffusion time, float, of shape `(batch_size,)` or a scalar.
            condition_mask: A boolean mask indicating the role of each variable.
                Expected shape: `(batch_size, num_variables)`.

                    - `True` (or `1`): The variable at this position is observed and its

                    features will be used for conditioning.
                    - `False` (or `0`): The variable at this position is latent and its
                    features are subject to inference.
            edge_mask: A boolean mask defining the adjacency matrix of the directed
                acyclic graph (DAG) representing dependencies among variables.
                Expected shape: `(batch_size, num_variables, num_variables)`, or
                `(num_variables, num_variables)` for one mask shared by the batch.

                    - `True` (or `1`): Attention from query index i to key index j is

                    allowed (i attends to j). See note below.
                    - `False` (or `0`): No edge exists between these variables.
                    - Self-edges (the diagonal) are always added, so every node
                    attends at least to itself.
                    - if None, it will be equivalent to a full attention
                    (i.e., full ones) mask, we suggest you to use None instead of ones
                    to save memory resources

        Returns:
            Vector field evaluation at the provided points
        """

        if self.in_features == 1 and inputs.dim() == 2:
            inputs = inputs.unsqueeze(-1)  # [B, T] -> [B, T, 1]
            to_squeeze = True
        else:
            to_squeeze = False

        B, T, _ = inputs.shape

        device = inputs.device
        if condition_mask.device != device:
            warnings.warn(
                f"condition_mask device ({condition_mask.device}) != inputs device"
                f"({device}), moving condition_mask to {device}.",
                stacklevel=2,
            )
            condition_mask = condition_mask.to(device)
        if edge_mask is not None and edge_mask.device != device:
            warnings.warn(
                f"edge_mask device ({edge_mask.device}) != inputs device"
                f"({device}), moving edge_mask to {device}.",
                stacklevel=2,
            )
            edge_mask = edge_mask.to(device)

        # Tokenize on val
        val_h = self.val_linear(inputs)  # [B, T, dim_val]

        # Tokenize the nodes' id
        ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)  # [B, T]
        id_h = self.id_embedding(ids)  # [B, T, dim_id]

        condition_mask_expanded = condition_mask.unsqueeze(-1).expand(
            B, T, self.dim_cond
        )  # [B, T, dim_cond]

        # Conditioning
        # conditioning_parameter: [1, 1, dim_cond]
        conditioning_h = (
            self.conditioning_parameter.expand(B, T, self.dim_cond)
            * condition_mask_expanded
        )  # [B, T, dim_cond]

        # Time embedding, [B,] or []
        if t.ndim == 0:
            t = t.expand(B)
        t_h = self.time_embedding(t)  # [B, dim_t]

        # Concatenate tokens
        tokens = torch.cat(
            [val_h, id_h, conditioning_h], dim=-1
        )  # [B, T, dim_val + dim_id + dim_cond]

        # Initial projection
        h = self.in_proj(tokens)  # [B, T, dim_hidden]

        # Pass through transformer blocks
        # Mask conventions:
        # - edge_mask[i, j] == 1 means attention from query i to key j is allowed.
        # - torch.nn.MultiheadAttention expects attn_mask with True = masked (no
        #   attention), False = allowed. Therefore we invert edge_mask before passing
        #   it to the blocks.
        # - Self-edges are always added: a node with no allowed key would get a fully
        #   masked attention row, which yields NaN.
        # - A `(T, T)` mask is passed on as is, and attention broadcasts it over
        #   batch and heads; a `(B, T, T)` batch of masks is expanded to all heads
        #   once, not in every block. A batch is not checked for identical masks:
        #   that check would need a host-device sync on every forward pass, so a
        #   mask shared by the batch should be passed as one `(T, T)` mask.
        attn_mask = None
        if edge_mask is not None:
            edge_mask = edge_mask.bool()
            self_edges = torch.eye(T, dtype=torch.bool, device=device)
            attn_mask = ~(edge_mask | self_edges)
            if attn_mask.dim() == 3:
                attn_mask = _per_head_attn_mask(attn_mask, B, self.num_heads)
        t_h = t_h.expand(B, t_h.shape[1])
        for block in self.blocks:
            h = block(h, t_h, attn_mask)

        # Output projection
        out = self.out_linear(h)  # [B, T, F]

        if to_squeeze:
            out = out.squeeze(-1)

        return out


# ======= Factory Functions =======


def build_adamlp_network(
    batch_x: Tensor,
    batch_y: Tensor,
    hidden_features: Union[Sequence[int], int] = 100,
    num_layers: int = 5,
    time_embedding_dim: int = 32,
    condition_emb_dim: int = 100,
    mlp_ratio: int = 4,
    num_intermediate_mlp_layers: int = 0,
    adamlp_ratio: int = 4,
    activation: type[nn.Module] = nn.GELU,
    time_emb_type: str = "sinusoidal",
    sinusoidal_max_freq: float = 1000.0,
    fourier_scale: float = 30.0,
    **kwargs,
) -> VectorFieldAdaMLP:
    """Builds an adaptive vector field MLP network.

    Args:
        batch_x: Batch of xs, used to infer dimensionality.
        batch_y: Batch of embedded conditions, used to infer dimensionality.
        hidden_features: Number of hidden features in each layer.
        num_layers: Number of layers in the network.
        time_embedding_dim: Number of dimensions for time embedding.
        condition_emb_dim: Dimension of the conditioning embedding.
        mlp_ratio: Ratio of hidden dim to intermediate dim in global MLP.
        num_intermediate_mlp_layers: Number of intermediate layers in global MLP.
        adamlp_ratio: Ratio of hidden dim to intermediate dim in AdaMLPBlock.
        activation: Activation function.
        time_emb_type: Type of time embedding ("sinusoidal" or "random_fourier").
        sinusoidal_max_freq: Max frequency for sinusoidal embeddings.
        fourier_scale: Scale for random fourier embeddings.

    Returns:
        An adaptive vector field MLP network.
    """
    del kwargs  # Unused

    # Check inputs and device
    check_data_device(batch_x, batch_y)

    # Get dimensions
    x_numel = get_numel(batch_x)
    y_numel = get_numel(batch_y)

    # Create time embedding dimension
    time_emb_dim = time_embedding_dim

    # Create the vector field network (MLP)
    if isinstance(hidden_features, int):
        hidden_features_int = hidden_features
    else:
        hidden_features_int = hidden_features[0] if len(hidden_features) > 0 else 256

    vectorfield_net = VectorFieldAdaMLP(
        input_dim=x_numel,
        condition_dim=y_numel,
        condition_emb_dim=condition_emb_dim,
        time_emb_dim=time_emb_dim,
        hidden_features=hidden_features_int,
        num_layers=num_layers,
        global_mlp_ratio=mlp_ratio,
        num_intermediate_mlp_layers=num_intermediate_mlp_layers,
        adamlp_ratio=adamlp_ratio,
        activation=activation,
        time_emb_type=time_emb_type,
        sinusoidal_max_freq=sinusoidal_max_freq,
        fourier_scale=fourier_scale,
    )

    return vectorfield_net


def build_standard_mlp_network(
    batch_x: Tensor,
    batch_y: Tensor,
    hidden_features: Union[Sequence[int], int] = 100,
    num_layers: int = 5,
    time_embedding_dim: int = 32,
    activation: type[nn.Module] = nn.GELU,
    layer_norm: bool = True,
    skip_connections: bool = True,
    time_emb_type: str = "sinusoidal",
    sinusoidal_max_freq: float = 1000.0,
    fourier_scale: float = 30.0,
    **kwargs,
) -> VectorFieldMLP:
    """Builds a standard vector field MLP network.

    Args:
        batch_x: Batch of xs, used to infer dimensionality.
        batch_y: Batch of embedded conditions, used to infer dimensionality.
        hidden_features: Number of hidden features in each layer.
        num_layers: Number of layers in the network.
        time_embedding_dim: Number of dimensions for time embedding.
        activation: Activation function.
        layer_norm: Whether to use layer normalization.
        skip_connections: Whether to use skip connections.
        time_emb_type: Type of time embedding ("sinusoidal" or "random_fourier").
        sinusoidal_max_freq: Maximum frequency for sinusoidal embeddings.
        fourier_scale: Scale for random fourier embeddings.
        **kwargs: Additional arguments.

    Returns:
        A vector field MLP network.
    """
    del kwargs  # Unused

    # Check inputs and device
    check_data_device(batch_x, batch_y)

    # Get dimensions
    x_numel = get_numel(batch_x)
    y_numel = get_numel(batch_y)

    # Create time embedding dimension
    time_emb_dim = time_embedding_dim

    # Create the vector field network (MLP)
    if isinstance(hidden_features, int):
        hidden_features_int = hidden_features
    else:
        hidden_features_int = hidden_features[0] if len(hidden_features) > 0 else 256

    vectorfield_net = VectorFieldMLP(
        input_dim=x_numel,
        condition_dim=y_numel,
        time_emb_dim=time_emb_dim,
        hidden_features=hidden_features_int,
        num_layers=num_layers,
        activation=activation,
        layer_norm=layer_norm,
        skip_connections=skip_connections,
        time_emb_type=time_emb_type,
        sinusoidal_max_freq=sinusoidal_max_freq,
        fourier_scale=fourier_scale,
    )

    return vectorfield_net


def build_transformer_network(
    batch_x: Tensor,
    batch_y: Tensor,
    hidden_features: int = 100,
    num_layers: int = 5,
    num_heads: int = 10,
    mlp_ratio: int = 4,
    time_embedding_dim: int = 32,
    time_emb_type: str = "sinusoidal",
    sinusoidal_max_freq: float = 1000.0,
    fourier_scale: float = 30.0,
    activation: type[nn.Module] = nn.GELU,
    is_x_emb_seq: bool = False,
    global_mlp_ratio: int = 4,
    num_intermediate_mlp_layers: int = 0,
    positional_encoding: Optional[nn.Module] = None,
    **kwargs,
) -> VectorFieldTransformer:
    """Builds a vector field transformer network.

    Args:
        batch_x: Batch of xs, used to infer dimensionality.
        batch_y: Batch of embedded conditions, used to infer dimensionality.
        hidden_features: Dimension of hidden features.
        num_layers: Number of transformer layers.
        num_heads: Number of attention heads per block.
        mlp_ratio: Ratio for MLP hidden dimension.
        time_embedding_dim: Number of dimensions for time embedding.
        time_emb_type: Type of time embedding ("sinusoidal" or "random_fourier").
        sinusoidal_max_freq: Max frequency for sinusoidal embeddings.
        fourier_scale: Scale for random fourier embeddings.
        activation: Activation function.
        is_x_emb_seq: Whether x embedding is a sequence (uses cross-attention).
        global_mlp_ratio: Ratio for the global MLP hidden dimension.
        num_intermediate_mlp_layers: Number of intermediate layers in the global MLP.
        positional_encoding: Custom positional encoding module. If None, uses
            nn.Embedding.

    Returns:
        A vector field transformer network.
    """
    del kwargs  # Unused

    # Check inputs and device
    check_data_device(batch_x, batch_y)

    # Get dimensions
    x_numel = get_numel(batch_x)
    if not is_x_emb_seq:
        y_numel = get_numel(batch_y)
    else:
        if batch_y.ndim != 3:
            raise ValueError(
                "If is_x_emb_seq is True, embedding must be sequence of values of shape"
                f" (batch_size, sequence_length, embedding_dim), but got"
                f" {batch_y.shape}"
            )
        y_numel = batch_y.shape[-1]

    # Create the vector field network (Transformer)
    vectorfield_net = VectorFieldTransformer(
        input_dim=x_numel,
        condition_dim=y_numel,
        hidden_features=hidden_features,
        num_layers=num_layers,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        time_emb_dim=time_embedding_dim,
        time_emb_type=time_emb_type,
        sinusoidal_max_freq=sinusoidal_max_freq,
        fourier_scale=fourier_scale,
        activation=activation,
        is_x_emb_seq=is_x_emb_seq,
        global_mlp_ratio=global_mlp_ratio,
        num_intermediate_mlp_layers=num_intermediate_mlp_layers,
        positional_encoding=positional_encoding,
    )

    return vectorfield_net


def build_simformer_network(
    batch_x: Tensor,
    batch_y: Tensor,
    hidden_features: int = 100,
    num_layers: int = 4,
    num_heads: int = 4,
    mlp_ratio: int = 2,
    time_embedding_dim: int = 32,
    dim_val: int = 64,
    dim_id: int = 32,
    dim_cond: int = 16,
    ada_time: bool = False,
    time_emb_type: str = "random_fourier",
    sinusoidal_max_freq: float = 1000.0,
    fourier_scale: float = 30.0,
    activation: type[nn.Module] = nn.GELU,
    **kwargs,
) -> VectorFieldSimformer:
    """Builds a Simformer network.

    Args:
        batch_x: Batch of xs, used to infer input and node dimensions.
        batch_y: Batch of ys, unused, kept for compatibility.
        hidden_features: Dimension of hidden features (dim_hidden in Simformer).
        num_layers: Number of transformer blocks.
        num_heads: Number of attention heads per block.
        mlp_ratio: Ratio for MLP hidden dimension in transformer blocks.
        time_embedding_dim: Number of dimensions for time embedding (dim_t).
        dim_val: Dimension of value token for each node.
        dim_id: Dimension of id embedding for each node.
        dim_cond: Dimension of conditioning token for each node.
        ada_time: Whether to use adaptive time conditioning in transformer blocks.

    Returns:
        A Simformer vector field network.
    """

    if kwargs:
        raise ValueError(
            f"Unknown argument(s) {sorted(kwargs)} for the Simformer network."
        )
    del batch_y  # Unused

    in_features = 1 if batch_x.dim() == 2 else batch_x.shape[-1]
    num_nodes = batch_x.shape[1]

    # Create the vector field network (Simformer)
    vectorfield_net = VectorFieldSimformer(
        in_features=in_features,
        num_nodes=num_nodes,
        dim_val=dim_val,
        dim_id=dim_id,
        dim_cond=dim_cond,
        time_embedding_dim=time_embedding_dim,
        hidden_features=hidden_features,
        num_layers=num_layers,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        ada_time=ada_time,
        time_emb_type=time_emb_type,
        sinusoidal_max_freq=sinusoidal_max_freq,
        fourier_scale=fourier_scale,
        activation=activation,
    )

    return vectorfield_net


# Arguments of the masked estimators that the builder sets itself.
_MASKED_BUILDER_MANAGED_ARGS = frozenset({
    "self",
    "net",
    "input_shape",
    "embedding_net",
    "mean_0",
    "std_0",
    "z_score_shift",
    "z_score_scale",
})


def _finite_z_score_stats(
    batch_x: Tensor, structured: bool, min_std: float = 1e-14
) -> tuple[Tensor, Tensor]:
    """Mean and standard deviation for z-scoring, from the finite entries only.

    Unlike `z_standardization`, rows that contain NaN or Inf are not dropped as a
    whole: every entry uses all of its finite values. This keeps z-scoring usable
    when every simulation has at least one missing entry.

    Args:
        batch_x: Batch of inputs, shape `(N, *input_shape)`.
        structured: Whether to use one mean and std over all entries ("structured")
            instead of one per entry ("independent").
        min_std: Lower bound of the returned standard deviation.

    Returns:
        Mean and standard deviation, of shape `input_shape` (independent) or
        scalars (structured). Entries whose finite values are all equal or vary
        only by rounding, or that have fewer than two finite values, get std one,
        as in `z_standardization`.
    """
    batch_x = batch_x.float()
    finite = torch.isfinite(batch_x)
    values = torch.where(finite, batch_x, torch.zeros_like(batch_x))
    dims = tuple(range(batch_x.dim())) if structured else (0,)
    count = finite.sum(dim=dims)
    too_few = count < 2
    highest = torch.where(finite, batch_x, -torch.inf).amax(dim=dims)
    constant = highest == torch.where(finite, batch_x, torch.inf).amin(dim=dims)
    if too_few.any():
        warnings.warn(
            "Some entries have fewer than two finite values in the data used for "
            "z-scoring; they are not rescaled (std 1).",
            stacklevel=3,
        )
    mean = values.sum(dim=dims) / count.clamp(min=1)
    centered = torch.where(finite, batch_x - mean, torch.zeros_like(batch_x))
    residual = centered.sum(dim=dims) / count.clamp(min=1)
    centered.sub_(residual).masked_fill_(~finite, 0)
    var = centered.pow(2).sum(dim=dims) / (count - 1).clamp(min=1)
    # The float32 mean of equal values is off by rounding, so take the value itself.
    mean = torch.where(constant, highest, mean + residual)
    # A spread below the float resolution of the mean is rounding, not data.
    rounding = var <= (torch.finfo(batch_x.dtype).eps * mean) ** 2
    _warn_if_below_resolution(mean, var.sqrt(), constant | rounding | too_few)
    std = torch.where(constant | rounding | too_few, torch.ones_like(var), var).sqrt()
    return mean, std.clamp(min=min_std)


def _simformer_config_from_kwargs(
    config_cls: type["SimformerConfigBase"],
    net: Union[Literal["simformer"], nn.Module],
    z_score_x: Optional[str],
    kwargs: dict,
) -> "SimformerConfigBase":
    """Assemble a Simformer config from flat keyword arguments.

    Keyword arguments are routed by name: fields of `SimformerNetConfig` go to the
    network config, fields of `config_cls` and other arguments of its estimator
    class (e.g. `t_min`, `weight_fn`, `noise_scale`) go to the estimator config. Any
    other argument raises an error instead of being silently ignored.

    Args:
        config_cls: The Simformer estimator config to build.
        net: "simformer" or a custom network following the MaskedVectorFieldNet
            protocol.
        z_score_x: Whether to z-score the inputs: "independent", "structured",
            "none" or None.
        kwargs: Arguments of the network or of the estimator.

    Returns:
        The assembled estimator config.
    """
    network_fields = {f.name for f in fields(SimformerNetConfig)} - {"extra_kwargs"}
    config_fields = {
        f.name for f in fields(config_cls)
    } - SimformerConfigBase._SHARED_FIELDS
    estimator_args = (
        set(inspect.signature(config_cls._ESTIMATOR_CLS.__init__).parameters)
        - _MASKED_BUILDER_MANAGED_ARGS
    )
    network_kwargs = {k: v for k, v in kwargs.items() if k in network_fields}
    config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
    extra_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k in estimator_args and k not in config_fields
    }
    unknown = set(kwargs) - set(network_kwargs) - set(config_kwargs) - set(extra_kwargs)
    if unknown:
        raise ValueError(
            f"Unknown argument(s) {sorted(unknown)} for {config_cls.__name__}. "
            f"Estimator arguments: {sorted(estimator_args)}; network arguments: "
            f"{sorted(network_fields)}."
        )

    if isinstance(net, str):
        if net != "simformer":
            raise ValueError(f"Unknown architecture: {net}")
        net_config: Union[SimformerNetConfig, nn.Module] = SimformerNetConfig(
            **network_kwargs
        )
    elif isinstance(net, nn.Module):
        if network_kwargs:
            raise ValueError(
                f"Argument(s) {sorted(network_kwargs)} configure the Simformer "
                "network and would be ignored for a custom network. Configure the "
                "network before passing it."
            )
        net_config = net
    else:
        raise ValueError(f"Unknown architecture: {net}")

    return config_cls(
        net=net_config,
        z_score_input=z_score_x if z_score_x is not None else "none",  # type: ignore
        **config_kwargs,
        extra_kwargs=extra_kwargs,
    )


def build_masked_flow_matching_estimator(
    batch_x: Tensor,
    batch_y: Optional[Tensor] = None,
    z_score_x: Optional[str] = "independent",
    net: Union[Literal["simformer"], nn.Module] = "simformer",
    **kwargs,
) -> MaskedFlowMatchingEstimator:
    """Builds a masked flow matching estimator for the Simformer.

    A functional shortcut for `SimformerFlowMatchingConfig(...).build(batch_x)`.

    Args:
        batch_x: Batch of inputs, used to infer dimensionality and z-scoring
            statistics.
        batch_y: Unused, kept for compatibility.
        z_score_x: Whether to z-score the inputs: "independent" (default, as for
            FMPE), "structured" or None. Statistics use the finite values only.
        net: "simformer" or a custom network following the MaskedVectorFieldNet
            protocol.
        **kwargs: Arguments of the estimator (e.g. `noise_scale`,
            `gaussian_baseline`) or of the Simformer network.

    Returns:
        A masked flow matching estimator.
    """
    del batch_y
    kwargs.pop("sde_type", None)  # Flow matching has no SDE.
    config = _simformer_config_from_kwargs(
        SimformerFlowMatchingConfig, net, z_score_x, kwargs
    )
    return config.build(batch_x)  # type: ignore[return-value]


def build_masked_score_matching_estimator(
    batch_x: Tensor,
    batch_y: Optional[Tensor] = None,
    sde_type: str = "ve",
    z_score_x: Optional[str] = "independent",
    net: Union[Literal["simformer"], nn.Module] = "simformer",
    **kwargs,
) -> MaskedConditionalScoreEstimator:
    """Builds a masked score matching estimator for the Simformer.

    A functional shortcut for `SimformerVEScoreConfig(...).build(batch_x)` (or the
    config of the chosen SDE).

    Args:
        batch_x: Batch of inputs, used to infer dimensionality and z-scoring
            statistics.
        batch_y: Unused, kept for compatibility.
        sde_type: SDE type, one of "ve", "vp" or "subvp".
        z_score_x: Whether to z-score the inputs: "independent" (default, as for
            NPSE), "structured" or None. Statistics use the finite values only.
        net: "simformer" or a custom network following the MaskedVectorFieldNet
            protocol.
        **kwargs: Arguments of the estimator (e.g. `sigma_min`, `sigma_max`,
            `beta_min`, `t_min`, `weight_fn`) or of the Simformer network.

    Returns:
        A masked score matching estimator.
    """
    del batch_y
    config = _simformer_config_from_kwargs(
        _simformer_score_config_cls(sde_type), net, z_score_x, kwargs
    )
    return config.build(batch_x)  # type: ignore[return-value]


@dataclass(frozen=True, eq=False, repr=False)
class VectorFieldNetConfigBase(_PerModelConfigBase):
    """Base configuration for the networks a vector-field estimator wraps.

    Args:
        hidden_features: Width of the hidden layers.
        num_layers: Number of layers.
        time_embedding_dim: Number of dimensions of the time embedding.
        activation: Activation function.
        time_emb_type: Type of time embedding.
        sinusoidal_max_freq: Maximum frequency of the sinusoidal embedding.
        fourier_scale: Scale of the random Fourier embedding.
        extra_kwargs: Additional keyword arguments forwarded to the network
            build function, for settings that have no field of their own.
    """

    hidden_features: int = 100
    num_layers: int = 5
    time_embedding_dim: int = 32
    activation: type[nn.Module] = nn.GELU
    time_emb_type: Literal["sinusoidal", "random_fourier"] = "sinusoidal"
    sinusoidal_max_freq: float = 1000.0
    fourier_scale: float = 30.0

    _BUILD_FN: ClassVar[Callable[..., VectorFieldNet]]
    """Network build function this config feeds, set by each subclass."""

    def __post_init__(self):
        self._reject_if_abstract(VectorFieldNetConfigBase, "MLPConfig()")
        if not isinstance(self.hidden_features, int) or isinstance(
            self.hidden_features, bool
        ):
            raise TypeError("`hidden_features` must be an int.")
        super().__post_init__()

    def build(self, batch_input: Tensor, batch_condition: Tensor) -> VectorFieldNet:
        """Build the network.

        Args:
            batch_input: Batch of the modeled variable, used for shape
                inference.
            batch_condition: Batch of the embedded conditioning variable, used
                for shape inference. The estimator owns the embedding net, so
                the network never holds one.

        Returns:
            A ``VectorFieldNet``.
        """
        self._warn_unknown_extra_kwargs(self._BUILD_FN)
        return self._BUILD_FN(
            batch_x=batch_input, batch_y=batch_condition, **self._build_kwargs()
        )


@dataclass(frozen=True, eq=False, repr=False)
class MLPConfig(VectorFieldNetConfigBase):
    """Standard vector-field MLP.

    Args:
        layer_norm: Whether to apply layer normalization.
        skip_connections: Whether to use skip connections between layers.
    """

    layer_norm: bool = True
    skip_connections: bool = True

    _BUILD_FN: ClassVar[Callable[..., VectorFieldNet]] = staticmethod(
        build_standard_mlp_network
    )


@dataclass(frozen=True, eq=False, repr=False)
class AdaMLPConfig(VectorFieldNetConfigBase):
    """MLP with adaptive layer normalization conditioned on time.

    Args:
        condition_emb_dim: Dimension of the condition embedding.
        num_intermediate_mlp_layers: Number of intermediate blocks in the global
            embedding MLP.
        adamlp_ratio: Ratio of the hidden dimension in each AdaMLP block.
        mlp_ratio: Ratio of the hidden dimension in the global embedding MLP.
    """

    condition_emb_dim: int = 100
    num_intermediate_mlp_layers: int = 0
    adamlp_ratio: int = 4
    mlp_ratio: int = 4

    _BUILD_FN: ClassVar[Callable[..., VectorFieldNet]] = staticmethod(
        build_adamlp_network
    )


@dataclass(frozen=True, eq=False, repr=False)
class TransformerConfig(VectorFieldNetConfigBase):
    """Diffusion transformer.

    Args:
        num_heads: Number of attention heads per block.
        mlp_ratio: Ratio of the hidden dimension in each block's MLP.
        is_x_emb_seq: Whether the embedded condition is a sequence, which
            selects cross-attention instead of adaptive layer normalization.
        num_intermediate_mlp_layers: Number of intermediate blocks in the global
            embedding MLP.
        global_mlp_ratio: Ratio of the hidden dimension in the global embedding MLP.
    """

    num_heads: int = 10
    mlp_ratio: int = 4
    is_x_emb_seq: bool = False
    num_intermediate_mlp_layers: int = 0
    global_mlp_ratio: int = 4

    _BUILD_FN: ClassVar[Callable[..., VectorFieldNet]] = staticmethod(
        build_transformer_network
    )


@dataclass(frozen=True, eq=False, repr=False)
class VectorFieldConfigBase(_PerModelConfigBase):
    """Base configuration for vector-field estimators (FMPE / NPSE).

    The estimator and the network it wraps are configured separately: the
    subclass selects the estimator, and ``net`` selects the architecture.

    Args:
        net: Network config or a custom `VectorFieldNet` that accepts the
            embedded condition.
        z_score_input: Whether to z-score the modeled variable, one of `none`,
            `independent`, or `structured`.
        z_score_condition: Whether to z-score the conditioning variable, same
            options as `z_score_input`.
        embedding_net: Embedding network for the conditioning variable.
        compose_standardization: Whether to train and sample in per-dimension
            standardized coordinates of the modeled variable. Requires
            `z_score_input="independent"`.
        extra_kwargs: Additional keyword arguments forwarded to the estimator
            constructor, for settings that have no field of their own. Network
            settings belong in ``net.extra_kwargs``.
    """

    net: Union[VectorFieldNetConfigBase, VectorFieldNet] = field(
        default_factory=MLPConfig
    )
    z_score_input: Literal["none", "independent", "structured"] = "independent"
    z_score_condition: Literal["none", "independent", "structured"] = "independent"
    embedding_net: nn.Module = field(default_factory=nn.Identity)
    compose_standardization: bool = False

    _ESTIMATOR_CLS: ClassVar[type[ConditionalVectorFieldEstimator]]
    """Estimator class this config builds, set by each subclass."""

    _SHARED_FIELDS: ClassVar[frozenset] = frozenset({
        "net",
        "z_score_input",
        "z_score_condition",
        "embedding_net",
        "compose_standardization",
        "extra_kwargs",
    })

    def __post_init__(self):
        self._reject_if_abstract(VectorFieldConfigBase, "FlowMatchingConfig()")
        if not isinstance(self.net, (VectorFieldNetConfigBase, VectorFieldNet)):
            raise TypeError(
                "`net` must be a VectorFieldNetConfigBase or a VectorFieldNet."
            )
        if self.compose_standardization and self.z_score_input != "independent":
            raise ValueError(
                "`compose_standardization=True` requires `z_score_input='independent'`."
            )
        super().__post_init__()

    def _build_kwargs(self) -> dict:
        """The estimator-specific fields, with ``extra_kwargs`` merged in."""
        d = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in self._SHARED_FIELDS
        }
        d.update(self.extra_kwargs)
        return d

    def build(
        self, batch_input: Tensor, batch_condition: Tensor
    ) -> ConditionalVectorFieldEstimator:
        """Build the vector-field estimator.

        Args:
            batch_input: Batch of the modeled variable, used for shape
                inference and z-scoring.
            batch_condition: Batch of the conditioning variable, used for shape
                inference and z-scoring.

        Returns:
            A ``ConditionalVectorFieldEstimator``.

        Raises:
            ValueError: If a custom network does not accept the embedded condition
                or return the expected input shape.
        """
        check_data_device(batch_input, batch_condition)

        if isinstance(self.net, VectorFieldNetConfigBase):
            embedded_condition = _probe_module(self.embedding_net, batch_condition[:1])
            vectorfield_net = self.net.build(batch_input, embedded_condition)
        else:
            vectorfield_net = self.net
            probe_size = min(2, len(batch_input), len(batch_condition))
            embedded_condition = _probe_module(
                self.embedding_net, batch_condition[:probe_size]
            )
            probe_input = batch_input[:probe_size]
            try:
                output = _probe_module(
                    vectorfield_net,
                    probe_input,
                    embedded_condition,
                    probe_input.new_full((probe_size,), 0.5),
                )
                if not isinstance(output, Tensor) or output.shape != probe_input.shape:
                    raise ValueError("The custom network must return the input shape.")
            except (RuntimeError, TypeError, ValueError) as error:
                raise ValueError(
                    "Custom VectorFieldNet must accept input shape "
                    f"{tuple(batch_input.shape[1:])} and embedded condition shape "
                    f"{tuple(embedded_condition.shape[1:])}, "
                    "and return the input shape."
                ) from error

        mean_0, std_0, compose_shift, compose_scale = _compute_theta_standardization(
            batch_input, self.z_score_input, self.compose_standardization
        )

        embedding_net = build_z_scored_embedding_net(
            batch_condition, self.z_score_condition, self.embedding_net
        )

        return self._ESTIMATOR_CLS(
            net=vectorfield_net,
            input_shape=batch_input[0].shape,
            condition_shape=batch_condition[0].shape,
            embedding_net=embedding_net,
            mean_0=mean_0,
            std_0=std_0,
            compose_shift=compose_shift,
            compose_scale=compose_scale,
            **self._build_kwargs(),
        )


@dataclass(frozen=True, eq=False, repr=False)
class FlowMatchingConfig(VectorFieldConfigBase):
    """Flow-matching estimator, used by ``FMPE``.

    Args:
        gaussian_baseline: Whether to use the analytical Gaussian baseline
            velocity, so that the network only learns the residual.
    """

    gaussian_baseline: bool = False

    _ESTIMATOR_CLS: ClassVar[type[ConditionalVectorFieldEstimator]] = (
        FlowMatchingEstimator
    )

    def __post_init__(self):
        super().__post_init__()
        if self.compose_standardization and self.gaussian_baseline:
            raise ValueError(
                "`compose_standardization=True` and `gaussian_baseline=True` "
                "cannot be used together."
            )


@dataclass(frozen=True, eq=False, repr=False)
class ScoreConfigBase(VectorFieldConfigBase):
    """Base configuration for the score-matching estimators, used by ``NPSE``.

    Subclasses select the SDE.
    """

    def __post_init__(self):
        self._reject_if_abstract(ScoreConfigBase, "VEScoreConfig()")
        super().__post_init__()


@dataclass(frozen=True, eq=False, repr=False)
class VEScoreConfig(ScoreConfigBase):
    """Variance-exploding score estimator.

    Args:
        sigma_min: Lowest noise level.
        sigma_max: Highest noise level.
        train_schedule: Distribution the training times are drawn from.
        solve_schedule: Spacing of the time steps used when solving.
        lognormal_mean: Mean of the lognormal training schedule.
        lognormal_std: Standard deviation of the lognormal training schedule.
        power_law_exponent: Exponent of the power-law solve schedule.
    """

    sigma_min: float = 1e-4
    sigma_max: float = 10.0
    train_schedule: Literal["uniform", "lognormal"] = "uniform"
    solve_schedule: Literal["uniform", "power_law"] = "uniform"
    lognormal_mean: float = -1.2
    lognormal_std: float = 1.2
    power_law_exponent: float = 7.0

    _ESTIMATOR_CLS: ClassVar[type[ConditionalVectorFieldEstimator]] = VEScoreEstimator


@dataclass(frozen=True, eq=False, repr=False)
class _BetaScoreConfigBase(ScoreConfigBase):
    """Shared noise schedule of the variance-preserving score estimators.

    Args:
        beta_min: Lowest value of the noise schedule.
        beta_max: Highest value of the noise schedule.
    """

    beta_min: float = 0.01
    beta_max: float = 10.0


@dataclass(frozen=True, eq=False, repr=False)
class VPScoreConfig(_BetaScoreConfigBase):
    """Variance-preserving score estimator."""

    _ESTIMATOR_CLS: ClassVar[type[ConditionalVectorFieldEstimator]] = VPScoreEstimator


@dataclass(frozen=True, eq=False, repr=False)
class SubVPScoreConfig(_BetaScoreConfigBase):
    """Sub-variance-preserving score estimator."""

    _ESTIMATOR_CLS: ClassVar[type[ConditionalVectorFieldEstimator]] = (
        SubVPScoreEstimator
    )


_VF_NET_CONFIGS: dict[str, type[VectorFieldNetConfigBase]] = {
    "mlp": MLPConfig,
    "ada_mlp": AdaMLPConfig,
    "transformer": TransformerConfig,
}

_SDE_CONFIGS: dict[str, type[ScoreConfigBase]] = {
    "ve": VEScoreConfig,
    "vp": VPScoreConfig,
    "subvp": SubVPScoreConfig,
}


@dataclass(frozen=True, eq=False, repr=False)
class SimformerNetConfig(_PerModelConfigBase):
    """Transformer network of the Simformer (`VectorFieldSimformer`).

    Every variable is one token; attention between tokens follows the edge mask.

    Args:
        hidden_features: Width of the transformer (dimension of each token).
        num_layers: Number of transformer blocks.
        num_heads: Number of attention heads per block.
        mlp_ratio: Ratio of the hidden dimension in each block's MLP.
        time_embedding_dim: Number of dimensions of the time embedding.
        dim_val: Dimension of the value embedding of each token.
        dim_id: Dimension of the identity embedding of each token.
        dim_cond: Dimension of the embedding of the condition state of each token.
        ada_time: Whether to condition the blocks on time with adaptive layer
            normalization instead of adding the time embedding.
        activation: Activation function.
        time_emb_type: Type of time embedding.
        sinusoidal_max_freq: Maximum frequency of the sinusoidal embedding.
        fourier_scale: Scale of the random Fourier embedding.
        extra_kwargs: Additional keyword arguments forwarded to
            `build_simformer_network`.
    """

    hidden_features: int = 100
    num_layers: int = 4
    num_heads: int = 4
    mlp_ratio: int = 2
    time_embedding_dim: int = 32
    dim_val: int = 64
    dim_id: int = 32
    dim_cond: int = 16
    ada_time: bool = False
    activation: type[nn.Module] = nn.GELU
    time_emb_type: Literal["sinusoidal", "random_fourier"] = "random_fourier"
    sinusoidal_max_freq: float = 1000.0
    fourier_scale: float = 30.0

    def __post_init__(self):
        if not isinstance(self.hidden_features, int) or isinstance(
            self.hidden_features, bool
        ):
            raise TypeError("`hidden_features` must be an int.")
        super().__post_init__()

    def build(self, batch_inputs: Tensor) -> VectorFieldSimformer:
        """Build the network.

        Args:
            batch_inputs: Batch of the joint inputs, `(batch, num_variables)` or
                `(batch, num_variables, num_features)`, used for shape inference.

        Returns:
            A `VectorFieldSimformer`.
        """
        self._warn_unknown_extra_kwargs(build_simformer_network)
        return build_simformer_network(
            batch_x=batch_inputs, batch_y=batch_inputs, **self._build_kwargs()
        )


@dataclass(frozen=True, eq=False, repr=False)
class SimformerConfigBase(_PerModelConfigBase):
    """Base configuration of the Simformer estimators (`Simformer`,
    `FlowMatchingSimformer`).

    The estimator and the network it wraps are configured separately: the
    subclass selects the estimator, and ``net`` the network. Unlike FMPE and NPSE,
    there is no condition and no embedding net: every variable is a token of the
    transformer.

    Args:
        net: Network config, or a custom network following the
            `MaskedVectorFieldNet` protocol.
        z_score_input: Whether to z-score the inputs, one of `none`, `independent`
            or `structured`. Statistics use the finite values only. The
            standardization is internal to the estimator; inputs and outputs stay
            in the original space.
        extra_kwargs: Additional keyword arguments forwarded to the estimator
            constructor, for settings that have no field of their own (e.g.
            `t_min`, `t_max`, `weight_fn` for score matching, `noise_scale` for
            flow matching). Network settings belong in ``net``.
    """

    net: Union[SimformerNetConfig, nn.Module] = field(
        default_factory=SimformerNetConfig
    )
    z_score_input: Literal["none", "independent", "structured"] = "independent"

    _ESTIMATOR_CLS: ClassVar[type[MaskedConditionalVectorFieldEstimator]]
    """Estimator class this config builds, set by each subclass."""

    _SHARED_FIELDS: ClassVar[frozenset] = frozenset({
        "net",
        "z_score_input",
        "extra_kwargs",
    })

    _SHADOWED_EXTRA_KWARGS: ClassVar[frozenset[str]] = frozenset({
        "input_shape",
        "embedding_net",
        "mean_0",
        "std_0",
        "z_score_x",
    })

    def __post_init__(self):
        self._reject_if_abstract(SimformerConfigBase, "SimformerVEScoreConfig()")
        if not isinstance(self.net, (SimformerNetConfig, nn.Module)):
            raise TypeError(
                "`net` must be a SimformerNetConfig or a network following the "
                "MaskedVectorFieldNet protocol."
            )
        super().__post_init__()

    def _build_kwargs(self) -> dict:
        """The estimator-specific fields, with ``extra_kwargs`` merged in."""
        d = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in self._SHARED_FIELDS
        }
        d.update(self.extra_kwargs)
        return d

    def build(self, batch_inputs: Tensor) -> MaskedConditionalVectorFieldEstimator:
        """Build the masked vector-field estimator.

        Args:
            batch_inputs: Batch of the joint inputs, `(batch, num_variables)` or
                `(batch, num_variables, num_features)`, used for shape inference
                and z-scoring.

        Returns:
            A `MaskedConditionalVectorFieldEstimator`.
        """
        if isinstance(self.net, SimformerNetConfig):
            vectorfield_net = self.net.build(batch_inputs)
        else:
            vectorfield_net = self.net

        z_score_bool, structured = z_score_parser(self.z_score_input)
        mean_0, std_0 = (
            _finite_z_score_stats(batch_inputs, structured)
            if z_score_bool
            else (0.0, 1.0)
        )
        return self._ESTIMATOR_CLS(
            net=vectorfield_net,  # type: ignore[arg-type]
            input_shape=batch_inputs[0].shape,
            mean_0=mean_0,
            std_0=std_0,
            **self._build_kwargs(),
        )


@dataclass(frozen=True, eq=False, repr=False)
class SimformerFlowMatchingConfig(SimformerConfigBase):
    """Flow-matching Simformer estimator, used by ``FlowMatchingSimformer``.

    Args:
        gaussian_baseline: Whether to use the analytical Gaussian baseline
            velocity, so that the network only learns the residual.
    """

    gaussian_baseline: bool = False

    _ESTIMATOR_CLS: ClassVar[type[MaskedConditionalVectorFieldEstimator]] = (
        MaskedFlowMatchingEstimator
    )


@dataclass(frozen=True, eq=False, repr=False)
class SimformerScoreConfigBase(SimformerConfigBase):
    """Base configuration of the score-based Simformer estimators, used by
    ``Simformer``. Subclasses select the SDE.
    """

    def __post_init__(self):
        self._reject_if_abstract(SimformerScoreConfigBase, "SimformerVEScoreConfig()")
        super().__post_init__()


@dataclass(frozen=True, eq=False, repr=False)
class SimformerVEScoreConfig(SimformerScoreConfigBase):
    """Variance-exploding score-based Simformer estimator.

    Args:
        sigma_min: Lowest noise level.
        sigma_max: Highest noise level.
    """

    sigma_min: float = 1e-4
    sigma_max: float = 10.0

    _ESTIMATOR_CLS: ClassVar[type[MaskedConditionalVectorFieldEstimator]] = (
        MaskedVEScoreEstimator
    )


@dataclass(frozen=True, eq=False, repr=False)
class _SimformerBetaScoreConfigBase(SimformerScoreConfigBase):
    """Shared noise schedule of the variance-preserving Simformer estimators.

    Args:
        beta_min: Lowest value of the noise schedule.
        beta_max: Highest value of the noise schedule.
    """

    beta_min: float = 0.01
    beta_max: float = 10.0


@dataclass(frozen=True, eq=False, repr=False)
class SimformerVPScoreConfig(_SimformerBetaScoreConfigBase):
    """Variance-preserving score-based Simformer estimator."""

    _ESTIMATOR_CLS: ClassVar[type[MaskedConditionalVectorFieldEstimator]] = (
        MaskedVPScoreEstimator
    )


@dataclass(frozen=True, eq=False, repr=False)
class SimformerSubVPScoreConfig(_SimformerBetaScoreConfigBase):
    """Sub-variance-preserving score-based Simformer estimator."""

    _ESTIMATOR_CLS: ClassVar[type[MaskedConditionalVectorFieldEstimator]] = (
        MaskedSubVPScoreEstimator
    )


_SIMFORMER_SDE_CONFIGS: dict[str, type[SimformerScoreConfigBase]] = {
    "ve": SimformerVEScoreConfig,
    "vp": SimformerVPScoreConfig,
    "subvp": SimformerSubVPScoreConfig,
}


def _simformer_score_config_cls(sde_type: str) -> type[SimformerScoreConfigBase]:
    """Return the score-based Simformer config class of an SDE given its name."""
    try:
        return _SIMFORMER_SDE_CONFIGS[sde_type]
    except KeyError:
        raise ValueError(
            f"Unknown SDE type: {sde_type}. Must be one of "
            f"{sorted(_SIMFORMER_SDE_CONFIGS)}."
        ) from None


def _vf_net_config_from_model(model: str) -> VectorFieldNetConfigBase:
    """Return the default network config of an architecture given its name.

    Args:
        model: Name of the architecture.

    Returns:
        A default-constructed config for that architecture. The cross-attention
        name selects the transformer with a sequence condition.
    """
    if model == "transformer_cross_attn":
        return TransformerConfig(is_x_emb_seq=True)
    try:
        return _VF_NET_CONFIGS[model]()
    except KeyError:
        raise ValueError(
            f"Unknown vector field model {model!r}. "
            f"Must be one of {sorted(_VALID_VF_MODELS)}."
        ) from None


def _score_config_from_sde_type(sde_type: str) -> ScoreConfigBase:
    """Return the default score config of an SDE given its name.

    Args:
        sde_type: Name of the SDE.

    Returns:
        A default-constructed config for that SDE.
    """
    try:
        return _SDE_CONFIGS[sde_type]()
    except KeyError:
        raise ValueError(
            f"Unknown SDE type {sde_type!r}. Must be one of {sorted(_SDE_CONFIGS)}."
        ) from None


def _vf_config_from_factory_kwargs(
    estimator_config: "VectorFieldConfigBase",
    model: Union[VF_MODELS, VectorFieldNet],
    named_net: dict,
    named_estimator: dict,
    extra: dict,
    factory_defaults: dict,
) -> "VectorFieldConfigBase":
    """Assemble a vector-field config from a factory's arguments.

    Flat factory arguments are split between the estimator and network configs.
    Named arguments at factory defaults preserve config defaults. ``None`` also
    preserves defaults for named network and known extra arguments. Unknown
    arguments warn and are forwarded to the network builder.

    Args:
        estimator_config: Default config of the estimator to configure.
        model: Name of the architecture, or a ready ``VectorFieldNet``.
        named_net: The factory's named arguments that belong to the network.
        named_estimator: The factory's named arguments that belong to the
            estimator.
        extra: The factory's ``**kwargs``.
        factory_defaults: Defaults of the named arguments, under config field names.

    Returns:
        The assembled estimator config.
    """
    net_config = _vf_net_config_from_model(model) if isinstance(model, str) else model
    is_config = isinstance(net_config, VectorFieldNetConfigBase)
    named_net = {
        name: value
        for name, value in named_net.items()
        if value is not None and value != factory_defaults[name]
    }
    named_estimator = {
        name: value
        for name, value in named_estimator.items()
        if value != factory_defaults[name]
    }

    net_fields = (
        {f.name for f in fields(net_config)} - {"extra_kwargs"} if is_config else set()
    )
    estimator_fields = {
        f.name for f in fields(estimator_config)
    } - VectorFieldConfigBase._SHARED_FIELDS
    net_family_fields = {
        f.name
        for config_cls in set(_VF_NET_CONFIGS.values())
        for f in fields(config_cls)
        if f.name != "extra_kwargs"
    }
    estimator_family_fields = {
        f.name
        for config_cls in {FlowMatchingConfig, *_SDE_CONFIGS.values()}
        for f in fields(config_cls)
    } - VectorFieldConfigBase._SHARED_FIELDS
    net_kwargs, estimator_kwargs, unknown, ignored = {}, {}, {}, []
    for name, value in extra.items():
        if value is None and (
            name in net_family_fields or name in estimator_family_fields
        ):
            continue
        if name in net_fields:
            net_kwargs[name] = value
        elif name in estimator_fields:
            estimator_kwargs[name] = value
        elif name in net_family_fields or name in estimator_family_fields:
            ignored.append(name)
        else:
            unknown[name] = value
    if ignored:
        raise ValueError(
            f"Argument(s) {sorted(ignored)} are not used by "
            f"{type(estimator_config).__name__} with {type(net_config).__name__} "
            "and would be silently ignored. Configure the estimator and network "
            "directly with their per-model configs."
        )
    if unknown:
        warnings.warn(
            f"Unknown kwargs passed to {type(estimator_config).__name__}: "
            f"{sorted(unknown)}. These will be forwarded to the underlying "
            f"builder. If this is unintentional, check for typos.",
            stacklevel=3,
        )

    if is_config:
        net_config = replace(
            net_config, **named_net, **net_kwargs, extra_kwargs=unknown
        )
    else:
        unused_kwargs = set(named_net)
        unused_kwargs.update(net_kwargs)
        unused_kwargs.update(unknown)
        ignored = sorted(unused_kwargs)
        if ignored:
            raise ValueError(
                f"Argument(s) {ignored} are not used by a custom "
                f"`VectorFieldNet` and would be silently ignored. Configure "
                f"the network before passing it."
            )

    return replace(
        estimator_config, net=net_config, **named_estimator, **estimator_kwargs
    )
