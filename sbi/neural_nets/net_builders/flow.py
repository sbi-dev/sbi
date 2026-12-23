# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from functools import partial
from typing import List, Literal, Optional, Sequence, Tuple, Union

import torch
import zuko
from nflows import distributions as distributions_
from nflows import flows, transforms
from nflows.nn import nets
from nflows.transforms.autoregressive import AutoregressiveTransform
from nflows.transforms.splines import (
    rational_quadratic,  # pyright: ignore[reportAttributeAccessIssue]
)
from torch import Tensor, nn, relu, tanh, tensor, uint8
from torch.distributions import Distribution, constraints
from zuko.lazy import Flow, LazyDistribution

from sbi.neural_nets.estimators import NFlowsFlow, ZukoFlow, ZukoUnconditionalFlow
from sbi.neural_nets.estimators.tabpfn_flow import TabPFNFlow
from sbi.sbi_types import TorchTransform
from sbi.utils.nn_utils import (
    MADEMoGWrapper,
    TransformMADEWrapper,
    check_flat_rows,
    get_condition_numel,
    get_numel,
)
from sbi.utils.sbiutils import (
    NFlowsTorchTransform,
    _apply_to_transform,
    assert_transform_to_unconstrained_supported,
    biject_transform_zuko,
    build_z_scored_embedding_net,
    mcmc_transform,
    standardizing_transform,
    standardizing_transform_zuko,
    z_score_parser,
)
from sbi.utils.torchutils import create_alternating_binary_mask
from sbi.utils.user_input_checks import check_data_device

nflow_specific_kwargs = ["num_bins", "num_components", "tail_bound"]


def build_made(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: int = 50,
    num_mixture_components: int = 10,
    embedding_net: nn.Module = nn.Identity(),
    x_dist: Optional[Distribution] = None,
    **kwargs,
) -> NFlowsFlow:
    """Builds MADE p(x|y).

    Args:
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
            - `transform_to_unconstrained`: map xs to unconstrained space with a
            bijection derived from the support of `x_dist`, then z-score them
            independently in that space.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x except `transform_to_unconstrained`.
        hidden_features: Number of hidden features.
        num_mixture_components: Number of mixture components.
        embedding_net: Optional embedding network for y.
        x_dist: Distribution over x, e.g. the prior in NPE. Required with
            `z_score_x="transform_to_unconstrained"`, ignored otherwise.
        kwargs: Additional arguments that are passed by the build function but are not
            relevant for mades and are therefore ignored.

    Returns:
        Neural network.
    """
    check_data_device(batch_x, batch_y)
    x_numel = get_numel(batch_x, embedding_net=None)
    y_numel = get_condition_numel(batch_y, embedding_net=embedding_net)

    transform = transforms.CompositeTransform(
        _prepare_nflows_x_transforms(z_score_x, batch_x, x_dist)
    )

    embedding_net = build_z_scored_embedding_net(batch_y, z_score_y, embedding_net)

    distribution = MADEMoGWrapper(
        features=x_numel,
        hidden_features=hidden_features,
        context_features=y_numel,
        num_blocks=5,
        num_mixture_components=num_mixture_components,
        use_residual_blocks=True,
        random_mask=False,
        activation=relu,
        dropout_probability=0.0,
        use_batch_norm=False,
        custom_initialization=True,
    )

    neural_net = flows.Flow(transform, distribution, embedding_net)
    flow = NFlowsFlow(
        neural_net, input_shape=batch_x[0].shape, condition_shape=batch_y[0].shape
    )

    return flow


def _condition_every_feature(
    transform: AutoregressiveTransform, made_kwargs: dict
) -> AutoregressiveTransform:
    """Replace the transform's MADE so that the first feature also sees the context.

    nflows' MADE gives the first feature's outputs only a bias.
    """
    transform.autoregressive_net = TransformMADEWrapper(
        **made_kwargs,
        output_multiplier=transform._output_dim_multiplier(),  # pyright: ignore[reportPrivateUsage]
    )
    return transform


def build_maf(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: int = 50,
    num_transforms: int = 5,
    embedding_net: nn.Module = nn.Identity(),
    num_blocks: int = 2,
    dropout_probability: float = 0.0,
    use_batch_norm: bool = False,
    x_dist: Optional[Distribution] = None,
    **kwargs,
) -> NFlowsFlow:
    """Builds MAF p(x|y).

    Args:
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
            - `transform_to_unconstrained`: map xs to unconstrained space with a
            bijection derived from the support of `x_dist`, then z-score them
            independently in that space.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x except `transform_to_unconstrained`.
        hidden_features: Number of hidden features.
        num_transforms: Number of transforms.
        embedding_net: Optional embedding network for y.
        num_blocks: number of blocks used for residual net for context embedding.
        dropout_probability: dropout probability for regularization in residual net.
        use_batch_norm: whether to use batch norm in residual net. Defaults to False.
            It is recommended to keep this False: BatchNorm normalises across the
            batch and violates the iid assumption used in SBI objective functions.
        x_dist: Distribution over x, e.g. the prior in NPE. Required with
            `z_score_x="transform_to_unconstrained"`, ignored otherwise.
        kwargs: Additional arguments that are passed by the build function but are not
            relevant for maf and are therefore ignored.

    Returns:
        Neural network.
    """
    check_data_device(batch_x, batch_y)
    x_numel = get_numel(
        batch_x,
        embedding_net=None,
        warn_on_1d=True,  # warn if output space is 1D.
    )
    y_numel = get_condition_numel(batch_y, embedding_net=embedding_net)

    made_kwargs = dict(
        features=x_numel,
        hidden_features=hidden_features,
        context_features=y_numel,
        num_blocks=num_blocks,
        use_residual_blocks=False,
        random_mask=False,
        activation=tanh,
        dropout_probability=dropout_probability,
        use_batch_norm=use_batch_norm,
    )
    transform_list = []
    for _ in range(num_transforms):
        block = [
            _condition_every_feature(
                transforms.MaskedAffineAutoregressiveTransform(**made_kwargs),
                made_kwargs,
            ),
            transforms.RandomPermutation(features=x_numel),
        ]
        transform_list += block

    transform_list = (
        _prepare_nflows_x_transforms(z_score_x, batch_x, x_dist) + transform_list
    )

    embedding_net = build_z_scored_embedding_net(batch_y, z_score_y, embedding_net)

    # Combine transforms
    transform = transforms.CompositeTransform(transform_list)

    distribution = get_base_dist(x_numel, **kwargs)
    neural_net = flows.Flow(transform, distribution, embedding_net)
    flow = NFlowsFlow(
        neural_net, input_shape=batch_x[0].shape, condition_shape=batch_y[0].shape
    )

    return flow


def build_maf_rqs(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: int = 50,
    num_transforms: int = 5,
    embedding_net: nn.Module = nn.Identity(),
    num_blocks: int = 2,
    num_bins: int = 10,
    tails: Optional[str] = "linear",
    tail_bound: float = 3.0,
    dropout_probability: float = 0.0,
    use_batch_norm: bool = False,
    min_bin_width: float = rational_quadratic.DEFAULT_MIN_BIN_WIDTH,
    min_bin_height: float = rational_quadratic.DEFAULT_MIN_BIN_HEIGHT,
    min_derivative: float = rational_quadratic.DEFAULT_MIN_DERIVATIVE,
    x_dist: Optional[Distribution] = None,
    **kwargs,
) -> NFlowsFlow:
    """Builds MAF p(x|y), where the diffeomorphisms are rational-quadratic
    splines (RQS).

    Args:
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
            - `transform_to_unconstrained`: map xs to unconstrained space with a
            bijection derived from the support of `x_dist`, then z-score them
            independently in that space.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x except `transform_to_unconstrained`.
        hidden_features: Number of hidden features.
        num_transforms: Number of transforms.
        embedding_net: Optional embedding network for y.
        num_blocks: number of blocks used for residual net for context embedding.
        num_bins: Number of bins of the RQS.
        tails: Must be 'linear': the RQS transformation is only applied on domain
            [-B, B], outside of it the identity is returned. None (a spline on
            [0, 1] only) raises, as it does not fit the Gaussian base distribution.
        tail_bound: RQS transformation is applied on domain [-B, B],
            `tail_bound` is equal to B.
        dropout_probability: dropout probability for regularization in residual net.
        use_batch_norm: whether to use batch norm in residual net. Defaults to False.
            It is recommended to keep this False: BatchNorm normalises across the
            batch and violates the iid assumption used in SBI objective functions.
        min_bin_width: Minimum bin width.
        min_bin_height: Minimum bin height.
        min_derivative: Minimum derivative at knot values of bins.
        x_dist: Distribution over x, e.g. the prior in NPE. Required with
            `z_score_x="transform_to_unconstrained"`, ignored otherwise.
        kwargs: Additional arguments that are passed by the build function but are not
            relevant for maf and are therefore ignored.

    Returns:
        Neural network.
    """
    if tails is None:
        raise ValueError(
            "build_maf_rqs does not support tails=None: the spline then only covers "
            "[0, 1], while z-scored data and the Gaussian base distribution extend "
            "beyond it. Use tails='linear'."
        )
    check_data_device(batch_x, batch_y)
    x_numel = get_numel(
        batch_x,
        embedding_net=None,
        warn_on_1d=True,  # warn if output space is 1D.
    )
    y_numel = get_condition_numel(batch_y, embedding_net=embedding_net)

    made_kwargs = dict(
        features=x_numel,
        hidden_features=hidden_features,
        context_features=y_numel,
        num_blocks=num_blocks,
        use_residual_blocks=False,
        random_mask=False,
        activation=tanh,
        dropout_probability=dropout_probability,
        use_batch_norm=use_batch_norm,
    )
    transform_list = []
    for _ in range(num_transforms):
        block = [
            _condition_every_feature(
                transforms.MaskedPiecewiseRationalQuadraticAutoregressiveTransform(
                    **made_kwargs,
                    num_bins=num_bins,
                    tails=tails,
                    tail_bound=tail_bound,
                    min_bin_width=min_bin_width,
                    min_bin_height=min_bin_height,
                    min_derivative=min_derivative,
                ),
                made_kwargs,
            ),
            transforms.RandomPermutation(features=x_numel),
        ]
        transform_list += block

    transform_list = (
        _prepare_nflows_x_transforms(z_score_x, batch_x, x_dist) + transform_list
    )

    embedding_net = build_z_scored_embedding_net(batch_y, z_score_y, embedding_net)

    # Combine transforms.
    transform = transforms.CompositeTransform(transform_list)

    distribution = get_base_dist(x_numel, **kwargs)
    neural_net = flows.Flow(transform, distribution, embedding_net)
    flow = NFlowsFlow(
        neural_net, input_shape=batch_x[0].shape, condition_shape=batch_y[0].shape
    )

    return flow


def build_nsf(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: int = 50,
    num_transforms: int = 5,
    num_bins: int = 10,
    embedding_net: nn.Module = nn.Identity(),
    tail_bound: float = 3.0,
    hidden_layers_spline_context: int = 1,
    num_blocks: int = 2,
    dropout_probability: float = 0.0,
    use_batch_norm: bool = False,
    x_dist: Optional[Distribution] = None,
    **kwargs,
) -> NFlowsFlow:
    """Builds NSF p(x|y).

    Args:
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
            - `transform_to_unconstrained`: map xs to unconstrained space with a
            bijection derived from the support of `x_dist`, then z-score them
            independently in that space.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x except `transform_to_unconstrained`.
        hidden_features: Number of hidden features.
        num_transforms: Number of transforms.
        num_bins: Number of bins used for the splines.
        embedding_net: Optional embedding network for y.
        tail_bound: tail bound for each spline.
        hidden_layers_spline_context: number of hidden layers of the spline context net
            for one-dimensional x.
        num_blocks: number of blocks used for residual net for context embedding.
        dropout_probability: dropout probability for regularization in residual net.
        use_batch_norm: whether to use batch norm in residual net. Defaults to False.
            It is recommended to keep this False: BatchNorm normalises across the
            batch and violates the iid assumption used in SBI objective functions.
        x_dist: Distribution over x, e.g. the prior in NPE. Required with
            `z_score_x="transform_to_unconstrained"`, ignored otherwise.
        kwargs: Additional arguments that are passed by the build function but are not
            relevant for maf and are therefore ignored.

    Returns:
        Neural network.
    """
    check_data_device(batch_x, batch_y)
    x_numel = get_numel(batch_x, embedding_net=None)
    y_numel = get_condition_numel(batch_y, embedding_net=embedding_net)

    # Define mask function to alternate between predicted x-dimensions.
    def mask_in_layer(i):
        return create_alternating_binary_mask(features=x_numel, even=(i % 2 == 0))

    # If x is just a scalar then use a dummy mask and learn spline parameters using the
    # conditioning variables only.
    if x_numel == 1:
        # Conditioner ignores the data and uses the conditioning variables only.
        conditioner = partial(
            ContextSplineMap,
            hidden_features=hidden_features,
            context_features=y_numel,
            hidden_layers=hidden_layers_spline_context,
        )
    else:
        # Use conditional resnet as spline conditioner.
        conditioner = partial(
            nets.ResidualNet,
            hidden_features=hidden_features,
            context_features=y_numel,
            num_blocks=num_blocks,
            activation=relu,
            dropout_probability=dropout_probability,
            use_batch_norm=use_batch_norm,
        )

    # Stack spline transforms.
    transform_list = []
    for i in range(num_transforms):
        block: List[transforms.Transform] = [
            transforms.PiecewiseRationalQuadraticCouplingTransform(
                mask=mask_in_layer(i) if x_numel > 1 else tensor([1], dtype=uint8),
                transform_net_create_fn=conditioner,
                num_bins=num_bins,
                tails="linear",
                tail_bound=tail_bound,
                apply_unconditional_transform=False,
            )
        ]
        # Add LU transform only for high D x. Permutation makes sense only for more than
        # one feature.
        if x_numel > 1:
            block.append(
                transforms.LULinear(x_numel, identity_init=True),
            )
        transform_list += block

    transform_list = (
        _prepare_nflows_x_transforms(z_score_x, batch_x, x_dist) + transform_list
    )

    embedding_net = build_z_scored_embedding_net(batch_y, z_score_y, embedding_net)

    distribution = get_base_dist(x_numel, **kwargs)

    # Combine transforms.
    transform = transforms.CompositeTransform(transform_list)
    neural_net = flows.Flow(transform, distribution, embedding_net)
    flow = NFlowsFlow(
        neural_net, input_shape=batch_x[0].shape, condition_shape=batch_y[0].shape
    )

    return flow


def build_zuko_nice(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: Union[Sequence[int], int] = 50,
    num_transforms: int = 5,
    embedding_net: nn.Module = nn.Identity(),
    randmask: bool = False,
    **kwargs,
) -> ZukoFlow:
    """
    Build a Non-linear Independent Components Estimation (NICE) flow.

    Affine transformations are used by default, instead of the additive transformations
    used by Dinh et al. (2014) originally.

    References:
        | NICE: Non-linear Independent Components Estimation (Dinh et al., 2014)
        | https://arxiv.org/abs/1410.8516

    Arguments:
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x.
        hidden_features: Hidden-layer widths (an int gives two layers). Defaults to 50.
        num_transforms: The number of transformations in the flow. Defaults to 5.
        embedding_net: The embedding network to use. Defaults to nn.Identity().
        randmask: Whether to use random masks in the flow. Defaults to False.
        **kwargs: Additional keyword arguments to pass to the flow constructor.
    """
    which_nf = "NICE"
    additional_kwargs = {"randmask": randmask, **kwargs}
    flow = build_zuko_flow(
        which_nf,
        batch_x,
        batch_y,
        z_score_x,
        z_score_y,
        hidden_features,
        num_transforms,
        embedding_net,
        **additional_kwargs,
    )

    return flow


def build_zuko_maf(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: Union[Sequence[int], int] = 50,
    num_transforms: int = 5,
    embedding_net: nn.Module = nn.Identity(),
    randperm: bool = False,
    **kwargs,
) -> ZukoFlow:
    """
    Build a Masked Autoregressive Flow (MAF).

    References:
        | Masked Autoregressive Flow for Density Estimation (Papamakarios et al., 2017)
        | https://arxiv.org/abs/1705.07057

    Arguments:
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x.
        hidden_features: Hidden-layer widths (an int gives two layers). Defaults to 50.
        num_transforms: The number of transformations in the flow. Defaults to 5.
        embedding_net: The embedding network to use. Defaults to nn.Identity().
        randperm: Whether to use random permutations in the flow. Defaults to False.
        **kwargs: Additional keyword arguments to pass to the flow constructor.
    """
    which_nf = "MAF"
    additional_kwargs = {"randperm": randperm, **kwargs}
    flow = build_zuko_flow(
        which_nf,
        batch_x,
        batch_y,
        z_score_x,
        z_score_y,
        hidden_features,
        num_transforms,
        embedding_net,
        **additional_kwargs,
    )

    return flow


def build_zuko_nsf(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: Union[Sequence[int], int] = 50,
    num_transforms: int = 3,
    embedding_net: nn.Module = nn.Identity(),
    num_bins: int = 10,
    randperm: bool = False,
    **kwargs,
) -> ZukoFlow:
    """
    Build a Neural Spline Flow (NSF) with monotonic rational-quadratic spline
    transformations.

    By default, transformations are fully autoregressive. Coupling transformations
    can be obtained by setting :py:`passes=2`.

    Warning:
        Spline transformations are defined over the domain :math:`[-5, 5]`. Any feature
        outside of this domain is not transformed. It is recommended to standardize
        features (zero mean, unit variance) before training.

    References:
        | Neural Spline Flows (Durkan et al., 2019)
        | https://arxiv.org/abs/1906.04032

    Arguments:
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x.
        hidden_features: Hidden-layer widths (an int gives two layers). Defaults to 50.
        num_transforms: The number of transformations in the flow. Defaults to 3.
        embedding_net: The embedding network to use. Defaults to nn.Identity().
        num_bins: The number of bins in the spline transformations. Defaults to 10.
        randperm: Whether to use random permutations in the flow. Defaults to False.
        **kwargs: Additional keyword arguments to pass to the flow constructor.
    """
    which_nf = "NSF"
    additional_kwargs = {"bins": num_bins, "randperm": randperm, **kwargs}
    flow = build_zuko_flow(
        which_nf,
        batch_x,
        batch_y,
        z_score_x,
        z_score_y,
        hidden_features,
        num_transforms,
        embedding_net,
        **additional_kwargs,
    )

    return flow


def build_zuko_ncsf(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal["none"] = "none",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: Union[Sequence[int], int] = 50,
    num_transforms: int = 5,
    embedding_net: nn.Module = nn.Identity(),
    num_bins: int = 10,
    randperm: bool = False,
    **kwargs,
) -> ZukoFlow:
    r"""
    Build a Neural Circular Spline Flow (NCSF).

    Circular spline transformations are obtained by composing circular domain shifts
    with regular spline transformations. Features are assumed to lie in the half-open
    interval :math:`[-\pi, \pi[`.

    References:
        | Normalizing Flows on Tori and Spheres (Rezende et al., 2020)
        | https://arxiv.org/abs/2002.02428

    Arguments:
        batch_x: Batch of xs, used to infer dimensionality.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Must be `none`: a z-score would move xs off :math:`[-\pi, \pi[`.
        z_score_y: Whether to z-score ys passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
        hidden_features: Hidden-layer widths (an int gives two layers). Defaults to 50.
        num_transforms: The number of transformations in the flow. Defaults to 5.
        embedding_net: The embedding network to use. Defaults to nn.Identity().
        num_bins: The number of bins in the spline transformations. Defaults to 10.
        randperm: Whether to use random permutations in the flow. Defaults to False.
        **kwargs: Additional keyword arguments to pass to the flow constructor.
    """
    which_nf = "NCSF"
    additional_kwargs = {"bins": num_bins, "randperm": randperm, **kwargs}
    flow = build_zuko_flow(
        which_nf,
        batch_x,
        batch_y,
        z_score_x,
        z_score_y,
        hidden_features,
        num_transforms,
        embedding_net,
        **additional_kwargs,
    )

    return flow


def build_zuko_sospf(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: Union[Sequence[int], int] = 50,
    num_transforms: int = 5,
    embedding_net: nn.Module = nn.Identity(),
    degree: int = 4,
    polynomials: int = 3,
    randperm: bool = False,
    **kwargs,
) -> ZukoFlow:
    """
    Build a Sum-of-Squares Polynomial Flow (SOSPF).

    References:
        | Sum-of-Squares Polynomial Flow (Jaini et al., 2019)
        | https://arxiv.org/abs/1905.02325

    Arguments:
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x.
        hidden_features: Hidden-layer widths (an int gives two layers). Defaults to 50.
        num_transforms: The number of transformations in the flow. Defaults to 5.
        embedding_net: The embedding network to use. Defaults to nn.Identity().
        degree: The degree of the polynomials. Defaults to 4.
        polynomials: The number of polynomials. Defaults to 3.
        randperm: Whether to use random permutations in the flow. Defaults to False.
        **kwargs: Additional keyword arguments to pass to the flow constructor.
    """
    which_nf = "SOSPF"
    additional_kwargs = {
        "degree": degree,
        "polynomials": polynomials,
        "randperm": randperm,
        **kwargs,
    }
    flow = build_zuko_flow(
        which_nf,
        batch_x,
        batch_y,
        z_score_x,
        z_score_y,
        hidden_features,
        num_transforms,
        embedding_net,
        **additional_kwargs,
    )

    return flow


def build_zuko_naf(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: Union[Sequence[int], int] = 50,
    num_transforms: int = 5,
    embedding_net: nn.Module = nn.Identity(),
    randperm: bool = False,
    signal: int = 16,
    **kwargs,
) -> ZukoFlow:
    """
    Build a Neural Autoregressive Flow (NAF).

    Warning:
        Invertibility is only guaranteed for features within the interval :math:`[-10,
        10]`. It is recommended to standardize features (zero mean, unit variance)
        before training.

    References:
        | Neural Autoregressive Flows (Huang et al., 2018)
        | https://arxiv.org/abs/1804.00779

    Arguments:
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x.
        hidden_features: Hidden-layer widths (an int gives two layers). Defaults to 50.
        num_transforms: The number of transformations in the flow. Defaults to 5.
        embedding_net: The embedding network to use. Defaults to nn.Identity().
        randperm: Whether features are randomly permuted between transformations or not.
            If :py:`False`, features are in ascending (descending) order for even
            (odd) transformations.
        signal: The number of signal features of the monotonic network.
        **kwargs: Additional keyword arguments to pass to the flow constructor.
    """
    which_nf = "NAF"
    additional_kwargs = {
        "randperm": randperm,
        "signal": signal,
        # "network": network,
        **kwargs,
    }
    flow = build_zuko_flow(
        which_nf,
        batch_x,
        batch_y,
        z_score_x,
        z_score_y,
        hidden_features,
        num_transforms,
        embedding_net,
        **additional_kwargs,
    )

    return flow


def build_zuko_unaf(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: Union[Sequence[int], int] = 50,
    num_transforms: int = 5,
    embedding_net: nn.Module = nn.Identity(),
    randperm: bool = False,
    signal: int = 16,
    **kwargs,
) -> ZukoFlow:
    """
    Build an Unconstrained Neural Autoregressive Flow (UNAF).

    Warning:
        Invertibility is only guaranteed for features within the interval :math:`[-10,
        10]`. It is recommended to standardize features (zero mean, unit variance)
        before training.

    References:
        | Unconstrained Monotonic Neural Networks (Wehenkel et al., 2019)
        | https://arxiv.org/abs/1908.05164

    Arguments:
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x.
        hidden_features: Hidden-layer widths (an int gives two layers). Defaults to 50.
        num_transforms: The number of transformations in the flow. Defaults to 5.
        embedding_net: The embedding network to use. Defaults to nn.Identity().
        randperm: Whether features are randomly permuted between transformations or not.
            If :py:`False`, features are in ascending (descending) order for even
            (odd) transformations.
        signal: The number of signal features of the monotonic network.
        **kwargs: Additional keyword arguments to pass to the flow constructor.
    """
    which_nf = "UNAF"
    additional_kwargs = {
        "randperm": randperm,
        "signal": signal,
        # "network": network,
        **kwargs,
    }
    flow = build_zuko_flow(
        which_nf,
        batch_x,
        batch_y,
        z_score_x,
        z_score_y,
        hidden_features,
        num_transforms,
        embedding_net,
        **additional_kwargs,
    )

    return flow


def build_zuko_gf(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: Union[Sequence[int], int] = 50,
    num_transforms: int = 5,
    embedding_net: nn.Module = nn.Identity(),
    components: int = 8,
    **kwargs,
) -> ZukoFlow:
    """
    Build a Gaussianization Flow (GF).

    Warning:
        Invertibility is only guaranteed for features within the interval :math:`[-10,
        10]`. It is recommended to standardize features (zero mean, unit variance)
        before training.

    References:
        | Gaussianization Flows (Meng et al., 2020)
        | https://arxiv.org/abs/2003.01941

    Arguments:
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x.
        hidden_features: Hidden-layer widths (an int gives two layers). Defaults to 50.
        num_transforms: The number of transformations in the flow. Defaults to 5.
        embedding_net: The embedding network to use. Defaults to nn.Identity().
        components: The number of components in the Gaussian mixture model.
        **kwargs: Additional keyword arguments to pass to the flow constructor.
    """
    which_nf = "GF"
    additional_kwargs = {"components": components, **kwargs}
    flow = build_zuko_flow(
        which_nf,
        batch_x,
        batch_y,
        z_score_x,
        z_score_y,
        hidden_features,
        num_transforms,
        embedding_net,
        **additional_kwargs,
    )

    return flow


def build_zuko_bpf(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: Union[Sequence[int], int] = 50,
    num_transforms: int = 5,
    embedding_net: nn.Module = nn.Identity(),
    degree: int = 16,
    randperm: bool = False,
    **kwargs,
) -> ZukoFlow:
    """
    Build a Bernstein polynomial flow (BPF).

    Warning:
        Invertibility is only guaranteed for features within the interval :math:`[-10,
        10]`. It is recommended to standardize features (zero mean, unit variance)
        before training.

    References:
        | Short-Term Density Forecasting of Low-Voltage Load using
        | Bernstein-Polynomial Normalizing Flows (Arpogaus et al., 2022)
        | https://arxiv.org/abs/2204.13939

    Arguments:
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x.
        hidden_features: Hidden-layer widths (an int gives two layers). Defaults to 50.
        num_transforms: The number of transformations in the flow. Defaults to 5.
        embedding_net: The embedding network to use. Defaults to nn.Identity().
        degree: The degree :math:`M` of the Bernstein polynomial.
        randperm: Whether to use random permutations in the flow. Defaults to False.
        **kwargs: Additional keyword arguments to pass to the flow constructor.
    """
    which_nf = "BPF"
    additional_kwargs = {"degree": degree, "randperm": randperm, **kwargs}
    flow = build_zuko_flow(
        which_nf,
        batch_x,
        batch_y,
        z_score_x,
        z_score_y,
        hidden_features,
        num_transforms,
        embedding_net,
        **additional_kwargs,
    )

    return flow


def build_zuko_flow(
    which_nf: str,
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ] = "independent",
    z_score_y: Literal["none", "independent", "structured"] = "independent",
    hidden_features: Union[Sequence[int], int] = 50,
    num_transforms: int = 5,
    embedding_net: nn.Module = nn.Identity(),
    x_dist: Optional[Distribution] = None,
    **kwargs,
) -> ZukoFlow:
    """
    Fundamental building blocks to build a Zuko normalizing flow model.

    The following cases are considered in the if statements down below:

    z_score_x is `independent, `structured` or None, in which case we just use
        the normal standardizing transform.
    z_score_x is `transform_to_unconstrained`, in this case, we check if `x_dist` is
        provided and has a support property. If `x_dist` is not valid (i.e. None
        or has no support property), we raise an error.

    Args:
        which_nf (str): The type of normalizing flow to build.
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        batch_y: Batch of ys, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
            - `transform_to_unconstrained`: Transforms to
            an unbounded space if bounds from `x_dist` are given.
        z_score_y: Whether to z-score ys passing into the network, same options as
            z_score_x except `transform_to_unconstrained`.
        hidden_features: Hidden-layer widths (an int gives two layers). Defaults to 50.
        num_transforms: The number of transformations in the flow. Defaults to 5.
        embedding_net: The embedding network to use. Defaults to nn.Identity().
        x_dist: The distribution over x, used to determine the bounds for the
            unconstrained transformation.
            - In Neural Posterior Estimation (NPE), `x_dist` typically corresponds
            to the prior over x (e.g., a `BoxUniform`).
            - For Neural Likelihood Estimation (NLE) or Neural Ratio Estimation (NRE),
            `x_dist` may instead be a user-specified distribution. However, make sure
            all the data lies within the support of the distribution if you want to
            use the `transform_to_unconstrained` option for NLE and NRE.
        **kwargs: Additional keyword arguments to pass to the flow constructor.

    Returns:
        ZukoFlow: The constructed Zuko normalizing flow model.

    Raises:
        ValueError: If `batch_x` has more than two dimensions.
    """
    check_data_device(batch_x, batch_y)
    check_flat_rows(batch_x, name="batch_x")
    x_numel = get_numel(batch_x, embedding_net=None)
    y_numel = get_condition_numel(batch_y, embedding_net=embedding_net)

    # Keep only zuko kwargs
    kwargs = {k: v for k, v in kwargs.items() if k not in nflow_specific_kwargs}

    hidden_features = _zuko_hidden_layers(hidden_features)

    # Get base transforms from specified flow
    base, base_transforms = _get_base_and_transforms(
        which_nf, x_numel, y_numel, hidden_features, num_transforms, **kwargs
    )

    # Get x transforms (z-score or logit transform)
    x_transforms = _prepare_x_transforms(which_nf, z_score_x, batch_x, x_dist)

    # Combine all transforms
    transforms = x_transforms + base_transforms

    # Maybe add y-z-scoring via embedding network
    embedding_net = build_z_scored_embedding_net(batch_y, z_score_y, embedding_net)

    # Create final neural network
    neural_net = zuko.flows.Flow(transforms, base)

    flow = ZukoFlow(
        neural_net,
        embedding_net,
        input_shape=batch_x[0].shape,
        condition_shape=batch_y[0].shape,
    )

    return flow


def build_tabpfn_flow(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Literal["none", "independent", "structured"] = "none",
    z_score_y: Literal["none", "independent", "structured"] = "none",
    embedding_net: nn.Module = nn.Identity(),
    regressor_init_kwargs: Optional[dict] = None,
    max_context_size: int = 10_000,
    discrete_dims: Optional[Sequence[int]] = None,
    classifier_init_kwargs: Optional[dict] = None,
    **kwargs,
) -> TabPFNFlow:
    r"""Build a TabPFN-based conditional density estimator.

    This builder initializes a `TabPFNFlow` and sets its context dataset directly from
    `batch_x` and `batch_y`.

    Args:
        batch_x: Batch of xs, used to infer input shape and set context inputs.
        batch_y: Batch of ys, used to infer condition shape and set context conditions.
        z_score_x: Included for API consistency. Must be `none`.
        z_score_y: Whether to z-score ys before passing them to `embedding_net`.
            If `embedding_net` is `nn.Identity`, this must be `none`.
        embedding_net: Optional embedding network for y.
        regressor_init_kwargs: Keyword arguments passed to `TabPFNRegressor`.
        max_context_size: Maximum number of context samples stored in the estimator.
            If `batch_x`/`batch_y` are larger, a random subset of
            `max_context_size` samples is used (seed it with `torch.manual_seed`).
        discrete_dims: Indices of the flattened dimensions of x modeled with
            `TabPFNClassifier` instead of `TabPFNRegressor`. If `None`, every
            integer-valued dimension with at most 10 distinct values in all of
            `batch_x` (the classifier's class limit) is treated as discrete. Pass
            `[]` to model all dimensions as continuous.
        classifier_init_kwargs: Keyword arguments passed to `TabPFNClassifier`.
        **kwargs: Additional keyword arguments passed by higher-level builders and
            ignored for TabPFN.

    Returns:
        Initialized `TabPFNFlow` with context set.
    """

    # TODO This is a sensible default for now because TabPFN handles substantial
    # preprocessing internally, so the outer API defaults to no x z-scoring for NPE-PFN.
    if z_score_x != "none":
        raise ValueError(
            "`build_tabpfn_flow` currently supports only `z_score_x='none'`, "
            f"got '{z_score_x}'. TabPFN performs extensive preprocessing internally."
        )

    # Use all simulations here, not just the stored context: `filtered_direct`
    # later picks contexts from all of them.
    if discrete_dims is None:
        discrete_dims = _infer_tabpfn_discrete_dims(batch_x)
    embedding_net = build_z_scored_embedding_net(batch_y, z_score_y, embedding_net)
    flow = TabPFNFlow(
        input_shape=batch_x[0].shape,
        condition_shape=batch_y[0].shape,
        embedding_net=embedding_net,
        regressor_init_kwargs=regressor_init_kwargs,
        max_context_size=max_context_size,
        discrete_dims=discrete_dims,
        classifier_init_kwargs=classifier_init_kwargs,
    )
    flow.set_context(*_random_context_subset(batch_x, batch_y, max_context_size))

    return flow


def _random_context_subset(
    theta: Tensor, x: Tensor, max_context_size: int
) -> Tuple[Tensor, Tensor]:
    """Return a random subset of at most `max_context_size` pairs as TabPFN context.

    The subset follows the global torch RNG, so `torch.manual_seed` makes it
    reproducible.
    """
    if theta.shape[0] <= max_context_size:
        return theta, x
    keep = torch.randperm(theta.shape[0])[:max_context_size]
    return theta[keep], x[keep]


def _zuko_hidden_layers(hidden_features: Union[Sequence[int], int]) -> List[int]:
    """Return the hidden-layer widths that zuko expects for each transform's network.

    An int is the width of two hidden layers, zuko's own default depth. A sequence
    is copied, so that changing the result leaves the caller's config unchanged.
    """
    if isinstance(hidden_features, int):
        return [hidden_features] * 2
    return list(hidden_features)


def _infer_tabpfn_discrete_dims(batch_x: Tensor) -> list[int]:
    """Return the integer-valued dimensions that TabPFNClassifier can model."""
    max_num_classes = 10  # TabPFNClassifier's limit.
    batch_x = batch_x.reshape(batch_x.shape[0], -1)
    # Exact check: `_is_discrete`'s relative tolerance passes large fractional values.
    is_integer = (batch_x == batch_x.round()).all(dim=0)
    return [
        dim
        for dim in range(batch_x.shape[1])
        if is_integer[dim] and batch_x[:, dim].unique().numel() <= max_num_classes
    ]


def _get_base_and_transforms(
    which_nf: str,
    x_numel: int,
    y_numel: int,
    hidden_features: Sequence[int],
    num_transforms: int,
    **kwargs,
) -> Tuple[LazyDistribution, tuple]:
    """
    Build the base zuko flow and extract its transforms.

    Args:
        which_nf: The type of normalizing flow to build.
        x_numel: Number of elements in x.
        y_numel: Number of elements in y.
        hidden_features: Hidden-layer widths of each transform's network.
        num_transforms: Number of transforms.
        **kwargs: Additional arguments for flow constructor.

    Returns:
        tuple of flow base and its transforms.
    """
    build_nf = getattr(zuko.flows, which_nf)
    flow: Flow = build_nf(
        features=x_numel,
        context=y_numel,
        hidden_features=hidden_features,
        transforms=num_transforms,
        **kwargs,
    )

    return flow.base, tuple(flow.transform.transforms)


def _prepare_x_transforms(
    which_nf: str,
    z_score_x: Literal[
        "none", "independent", "structured", "transform_to_unconstrained"
    ],
    batch_x: Tensor,
    x_dist: Optional[Distribution],
) -> tuple:
    """
    Prepare transforms to prepend for x processing.

    Args:
        which_nf: The type of normalizing flow the transforms are prepended to.
        z_score_x: Type of x preprocessing.
        batch_x: Batch of x data.
        x_dist: Distribution for unconstrained transformation.

    Returns:
        Tuple of transforms to prepend (empty tuple if no preprocessing).

    Raises:
        ValueError: If an NCSF gets any x preprocessing.
    """
    if which_nf == "NCSF" and z_score_x not in (None, "none"):
        raise ValueError(
            "NCSF models data on [-pi, pi), which any transform of x would move. "
            f"Use z_score_x='none' instead of {z_score_x!r}."
        )
    transforms = ()
    z_score_x_bool, structured_x = z_score_parser(z_score_x)
    if z_score_x == "transform_to_unconstrained":
        transform_to_unconstrained = biject_transform_zuko(
            _unconstraining_transform(x_dist, batch_x)
        )
        transforms = (transform_to_unconstrained,)
    elif z_score_x_bool:
        z_score_transform = standardizing_transform_zuko(batch_x, structured_x)
        transforms = (z_score_transform,)

    return transforms


def _unconstraining_transform(
    x_dist: Optional[Distribution], batch_x: Tensor
) -> TorchTransform:
    """Return the map from the support of `x_dist` to unconstrained space, on the
    device and with the dtype of `batch_x`."""
    if x_dist is None:
        raise ValueError(
            "`z_score_x='transform_to_unconstrained'` requires a distribution "
            "provided through `x_dist`."
        )
    if not hasattr(x_dist, "support"):
        raise ValueError(
            "`x_dist` requires a `.support` attribute for "
            "an unconstrained transformation."
        )
    # The shape of `x_dist` must broadcast to the shape of one modeled value.
    dist_shape, x_shape = x_dist.batch_shape + x_dist.event_shape, batch_x.shape[1:]
    try:
        fits = torch.broadcast_shapes(dist_shape, x_shape) == x_shape
    except RuntimeError:
        fits = False
    if not fits:
        raise ValueError(
            f"`x_dist` has shape {tuple(dist_shape)}, but the modeled "
            f"variable has shape {tuple(batch_x.shape[1:])}. For MNPE and MNLE, "
            "`x_dist` must cover only the continuous columns."
        )
    transform = mcmc_transform(x_dist, device=batch_x.device)
    _apply_to_transform(
        transform,
        lambda t: t.to(batch_x.dtype) if t.is_floating_point() else t,
    )
    return transform


def _on_support_bound(support: constraints.Constraint, x: Tensor) -> Tensor:
    """Return where `x` lies exactly on a lower or upper bound of `support`."""
    while hasattr(support, "base_constraint"):
        support = support.base_constraint
    if isinstance(support, constraints._Cat):
        lengths = support.lengths or [1] * len(support.cseq)
        parts = x.split(lengths, dim=support.dim)
        pairs = zip(support.cseq, parts, strict=True)
        return torch.cat([_on_support_bound(c, p) for c, p in pairs], dim=support.dim)
    on_bound = torch.zeros_like(x, dtype=torch.bool)
    for name in ("lower_bound", "upper_bound"):
        bound = getattr(support, name, None)
        if bound is not None:
            on_bound |= x == torch.as_tensor(bound, dtype=x.dtype, device=x.device)
    return on_bound


def _prepare_nflows_x_transforms(
    z_score_x: Optional[str], batch_x: Tensor, x_dist: Optional[Distribution]
) -> List[transforms.Transform]:
    """Return the nflows transforms for x, e.g. the map to unconstrained space
    followed by a z-score there, so splines on [-3, 3] see data of unit scale."""
    if z_score_x == "transform_to_unconstrained":
        unconstrain = NFlowsTorchTransform(_unconstraining_transform(x_dist, batch_x))
        with torch.no_grad():
            unconstrained_x, _ = unconstrain(batch_x)
        # A value on a bound maps to about -87 in float32 and would dominate the
        # z-score, so rows with one are left out of the statistics.
        on_bound = _on_support_bound(x_dist.support, batch_x)  # type: ignore[union-attr]
        inside = ~on_bound.reshape(len(batch_x), -1).any(dim=1)
        if inside.any():
            unconstrained_x = unconstrained_x[inside]
        return [unconstrain, standardizing_transform(unconstrained_x)]
    z_score_x_bool, structured_x = z_score_parser(z_score_x)
    if z_score_x_bool:
        return [standardizing_transform(batch_x, structured_x)]
    return []


def build_zuko_unconditional_flow(
    which_nf: str,
    batch_x: Tensor,
    z_score_x: Literal["none", "independent", "structured"],
    hidden_features: Union[Sequence[int], int] = 50,
    num_transforms: int = 5,
    **kwargs,
) -> ZukoUnconditionalFlow:
    """
    Fundamental building blocks to build a Zuko normalizing flow model.

    Args:
        which_nf (str): The type of normalizing flow to build.
        batch_x: Batch of xs, used to infer dimensionality and (optional) z-scoring.
        z_score_x: Whether to z-score xs passing into the network, can be one of:
            - `none`, or None: do not z-score.
            - `independent`: z-score each dimension independently.
            - `structured`: treat dimensions as related, therefore compute mean and std
            over the entire batch, instead of per-dimension. Should be used when each
            sample is, for example, a time series or an image.
        hidden_features: Hidden-layer widths (an int gives two layers), ignored by
            GF, which has no network without a condition. Defaults to 50.
        num_transforms: The number of transformations in the flow. Defaults to 5.
        **kwargs: Additional keyword arguments to pass to the flow constructor.

    Returns:
        ZukoUnconditionalFlow: The constructed Zuko normalizing flow model.

    Raises:
        ValueError: If `batch_x` has more than two dimensions.
    """

    # check_data_device(batch_x)
    assert_transform_to_unconstrained_supported(
        z_score_x,
        "build_zuko_unconditional_flow",
        "Unconditional / marginal flows do not implement it; "
        "use one of 'none', 'independent', or 'structured' instead.",
    )
    check_flat_rows(batch_x, name="batch_x")
    # Scalar samples get a feature axis.
    batch_x = batch_x.reshape(batch_x.shape[0], -1)
    x_numel = batch_x.shape[1]

    # keep only zuko kwargs
    kwargs = {k: v for k, v in kwargs.items() if k not in nflow_specific_kwargs}

    hidden_features = _zuko_hidden_layers(hidden_features)

    base, base_transforms = _get_base_and_transforms(
        which_nf, x_numel, 0, hidden_features, num_transforms, **kwargs
    )

    # z-score first, so that the flow transforms see standardized data.
    transforms = (
        _prepare_x_transforms(which_nf, z_score_x, batch_x, x_dist=None)
        + base_transforms
    )

    neural_net = zuko.flows.Flow(transforms, base)

    flow = ZukoUnconditionalFlow(neural_net, input_shape=torch.Size([x_numel]))

    return flow


class ContextSplineMap(nn.Module):
    """
    Neural network from `context` to the spline parameters.

    We cannot use the resnet as conditioner to learn each dimension conditioned
    on the other dimensions (because there is only one). Instead, we learn the
    spline parameters directly. In the case of conditional density estimation,
    we make the spline parameters conditional on the context. This is
    implemented in this class.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: int,
        context_features: int,
        hidden_layers: int,
    ):
        """
        Initialize neural network that learns to predict spline parameters.

        Args:
            in_features: Unused since there is no `conditioner` in 1D.
            out_features: Number of spline parameters.
            hidden_features: Number of hidden units.
            context_features: Number of context features.
        """
        super().__init__()
        # `self.hidden_features` is only defined such that nflows can infer
        # a scaling factor for initializations.
        self.hidden_features = hidden_features

        # ReLUs between the layers make the map from context features to spline
        # parameters nonlinear.
        layer_list = [nn.Linear(context_features, hidden_features), nn.ReLU()]
        # Add hidden layers, each with its own weights.
        for _ in range(hidden_layers):
            layer_list += [nn.Linear(hidden_features, hidden_features), nn.ReLU()]
        # Add output layer.
        layer_list += [nn.Linear(hidden_features, out_features)]
        self.spline_predictor = nn.Sequential(*layer_list)

    def __call__(self, inputs: Tensor, context: Tensor, *args, **kwargs) -> Tensor:
        """
        Return parameters of the spline given the context.

        Args:
            inputs: Unused. It would usually be the other dimensions, but in
                1D, there are no other dimensions.
            context: Context features.

        Returns:
            Spline parameters.
        """
        return self.spline_predictor(context)


def get_base_dist(
    num_dims: int, dtype: torch.dtype = torch.float32, **kwargs
) -> distributions_.Distribution:
    """Returns the base distribution for a flow with given float dtype."""

    base = distributions_.StandardNormal((num_dims,))
    base._log_z = base._log_z.to(dtype)
    return base
