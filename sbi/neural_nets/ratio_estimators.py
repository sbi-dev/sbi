# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from sbi.neural_nets.embedding_cache import embed_condition
from sbi.neural_nets.estimators.base import ConditionalEstimator


class RatioEstimator(ConditionalEstimator):
    r"""Base class for ratio estimators.

    The ratio estimator class is a wrapper around neural networks that enables
    evaluation of `unnormalized_log_ratio` for `theta`, `x` pairs. It also
    provides a method for combining `theta` and `x` into a single tensor.

    Note:
        We assume that the input to the ratio estimator is a tensor of shape
        `(sample_dim, batch_dim, *event_shape)` where `sample_dim` are iid draws,
        `batch_dim` are independent (not necessarily identically distributed)
        draws, and `event_shape` can be totally dependent.

        It is also possible that `sample_dim` and `batch_dim` are not present.
        Note: `dim` implies 1 dim, `shape` could be more than 1 dim.

        See: https://bochang.me/blog/posts/pytorch-distributions/
    """

    def __init__(
        self,
        net: nn.Module,
        theta_shape: torch.Size | tuple[int, ...],
        x_shape: torch.Size | tuple[int, ...],
        embedding_net_theta: nn.Module = nn.Identity(),
        embedding_net_x: nn.Module = nn.Identity(),
    ) -> None:
        r"""Class for ratio estimators that concatenate theta and x embeddings.

        Args:
            net: neural network taking in combined, embedded `theta` and `x`
            theta_shape: event_shape for theta
            x_shape: event_shape for x
            embedding_net_theta
            embedding_net_x
        """

        super().__init__(input_shape=theta_shape, condition_shape=x_shape)
        self.net = net
        self.theta_shape = self.input_shape
        self.x_shape = self.condition_shape
        self.embedding_net_theta = embedding_net_theta
        self.embedding_net_x = embedding_net_x

    def _check_x_shape_suffix(self, x: Tensor) -> None:
        r"""This method checks whether x has the correct shape.

        Args:
            x: Tensor of shape `(*batch_shape, *x_shape)`.

        Raises:
            ValueError: If the x has a dimensionality that does not match
                        the expected input dimensionality.
            ValueError: If the shape of the x does not match the expected
                        input dimensionality.
        """
        return self._check_condition_shape(x)

    def _check_theta_shape_suffix(self, theta: Tensor) -> None:
        r"""This method checks whether theta has the correct shape.

        Args:
            theta: Tensor of shape `(*batch_shape, *theta_shape)`.

        Raises:
            ValueError: If the theta has a dimensionality that does not match
                        the expected input dimensionality.
            ValueError: If the shape of the theta does not match the expected
                        input dimensionality.
        """
        return self._check_input_shape(theta)

    def _get_shape_prefix(
        self, theta: Tensor, x: Tensor
    ) -> torch.Size | tuple[int, ...]:
        r"""Return the broadcast batch shape of theta and x.

        Args:
            theta: Tensor of shape `(*batch_shape_theta, *theta_shape)`.
            x: Tensor of shape `(*batch_shape_x, *x_shape)`.

        Raises:
            ValueError: If the batch shapes do not broadcast.
        """
        theta_prefix = theta.shape[: theta.dim() - len(self.theta_shape)]
        x_prefix = x.shape[: x.dim() - len(self.x_shape)]
        try:
            return torch.broadcast_shapes(theta_prefix, x_prefix)
        except RuntimeError as err:
            raise ValueError(
                f"{tuple(theta_prefix)=} and {tuple(x_prefix)=} do not broadcast. "
                "Make them agree, or give one of them size 1 in that dimension."
            ) from err

    def combine_theta_and_x(self, theta: Tensor, x: Tensor) -> Tensor:
        """Embed theta and x, broadcast the embeddings, and concatenate them.

        `theta` and `x` are embedded at their own batch shapes and only the
        embeddings are broadcast. For example, theta of shape
        `(1, batch_dim, *theta_shape)` and x of shape `(num_trials, 1, *x_shape)`
        embed `batch_dim` thetas and `num_trials` xs, not all their combinations.
        An embedding net in training mode embeds every pair, because batch norm and
        dropout depend on the rows of the batch.

        Args:
            theta: parameters of shape `(*batch_shape_theta, *theta_shape)`, for
                example `(sample_dim, batch_dim, *theta_shape)`.
            x: data of shape `(*batch_shape_x, *x_shape)`, where `batch_shape_x`
                broadcasts with `batch_shape_theta`.

        Returns:
            combined: shape `(*batch_shape, combined_event_dim)`, where
                `batch_shape` is the broadcast of both batch shapes.
        """
        self._check_theta_shape_suffix(theta)
        self._check_x_shape_suffix(x)
        prefix_shape = self._get_shape_prefix(theta, x)
        # Batch norm and dropout depend on the rows of the batch, so embedding nets in
        # training mode embed one row per pair, as without broadcasting.
        if self.embedding_net_theta.training:
            theta = theta.expand(*prefix_shape, *self.theta_shape)
        if self.embedding_net_x.training:
            x = x.expand(*prefix_shape, *self.x_shape)
        theta_prefix = theta.shape[: theta.dim() - len(self.theta_shape)]
        x_prefix = x.shape[: x.dim() - len(self.x_shape)]
        embedded_theta = self.embedding_net_theta(theta.reshape(-1, *self.theta_shape))
        embedded_x = embed_condition(self.embedding_net_x, x.reshape(-1, *self.x_shape))
        # Flatten the features explicitly: `-1` fails on empty batches.
        theta_features = math.prod(embedded_theta.shape[1:])
        x_features = math.prod(embedded_x.shape[1:])
        embedded_theta = embedded_theta.reshape(*theta_prefix, theta_features)
        embedded_x = embedded_x.reshape(*x_prefix, x_features)
        return torch.cat(
            [
                embedded_theta.expand(*prefix_shape, theta_features),
                embedded_x.expand(*prefix_shape, x_features),
            ],
            dim=-1,
        )

    def unnormalized_log_ratio(self, theta: Tensor, x: Tensor) -> Tensor:
        r"""Return the unnormalized log ratios of the thetas given an x, or multiple
        (batched) xs.

        The batch shapes of `theta` and `x` are broadcast, see
        `combine_theta_and_x`.

        Args:
            theta: parameters of shape `(*batch_shape_theta, *theta_shape)`, for
                example `(sample_dim, batch_dim, *theta_shape)`.
            x: data of shape `(*batch_shape_x, *x_shape)`, where `batch_shape_x`
                broadcasts with `batch_shape_theta`.

        Returns:
            Sample-wise unnormalized log ratios with the broadcast batch shape.
            Just like log_prob, the last dimension should be squeezed.
        """

        z = self.combine_theta_and_x(theta, x)
        # Evaluate the classifier on a flat batch of pairs: layers such as
        # `nn.BatchNorm1d` read dim 1 of a 3-D input as channels.
        log_ratios = self.net(z.reshape(-1, z.shape[-1]))
        return log_ratios.reshape(z.shape[:-1])

    def forward(self, *args, **kwargs) -> Tensor:
        r"""Wraps `unnormalized_log_ratio`"""
        return self.unnormalized_log_ratio(*args, **kwargs)

    def loss(self, input: Tensor, condition: Tensor, **kwargs) -> Tensor:
        """Not implemented for ratio estimators.

        The NRE variants build their loss from `unnormalized_log_ratio` over
        contrastive pairs, so each trainer defines its own `_loss`.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "Ratio estimators do not implement `loss`; the NRE trainers compute it "
            "from `unnormalized_log_ratio`."
        )
