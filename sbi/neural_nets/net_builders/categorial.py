# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import warnings
from typing import Optional

from torch import Tensor, nn, tensor, unique

from sbi.neural_nets.estimators import (
    CategoricalMADE,
    CategoricalMassEstimator,
)
from sbi.neural_nets.estimators.mixed_density_estimator import _is_discrete
from sbi.utils.sbiutils import build_z_scored_embedding_net
from sbi.utils.user_input_checks import check_data_device


def build_categoricalmassestimator(
    batch_x: Tensor,
    batch_y: Tensor,
    z_score_x: Optional[str] = "none",
    z_score_y: Optional[str] = "independent",
    num_hidden: int = 20,
    num_layers: int = 2,
    num_categories_per_variable: Optional[Tensor] = None,
    embedding_net: nn.Module = nn.Identity(),
    dropout_probability: float = 0.0,
):
    """Returns a density estimator for a categorical random variable.

    Args:
        batch_x: A batch of input data.
        batch_y: A batch of condition data.
        z_score_x: Whether to z-score the input data.
        z_score_y: Whether to z-score the condition data.
        num_hidden: Number of hidden units per layer.
        num_layers: Number of hidden layers.
        embedding_net: Embedding net for y.
        num_categories_per_variable: number of categories for each variable.
        dropout_probability: dropout probability for regularization. default is 0.0.

    Raises:
        ValueError: If the embedded `batch_y` has no feature axis, e.g. a
            `(batch,)` condition with the default identity embedding.
    """

    if z_score_x != "none":
        raise ValueError("Categorical input should not be z-scored.")
    if num_categories_per_variable is None:
        warnings.warn(
            "Inferring num_categories from batch_x. Ensure all categories are present.",
            stacklevel=2,
        )

    check_data_device(batch_x, batch_y)

    embedded_row = embedding_net.to(batch_y.device)(batch_y[:1])
    if embedded_row.ndim < 2:
        raise ValueError(
            "The embedded condition must have shape (batch, features), got "
            f"{tuple(embedded_row.shape)} for one row. Reshape one-dimensional "
            "conditions to (batch, 1) or use an embedding net that returns "
            "(batch, features)."
        )
    y_numel = embedded_row.numel()

    embedding_net = build_z_scored_embedding_net(batch_y, z_score_y, embedding_net)

    if num_categories_per_variable is None:
        batch_x_discrete = batch_x[:, _is_discrete(batch_x)]
        inferred_categories = tensor([
            unique(col).numel() for col in batch_x_discrete.T
        ])
        num_categories_per_variable = inferred_categories
    # get all the unique values for each column
    categorical_values = [unique(col) for col in batch_x.T]

    categorical_net = CategoricalMADE(
        num_categories=num_categories_per_variable,
        categorical_values=categorical_values,
        num_hidden_features=num_hidden,
        num_context_features=y_numel,
        num_blocks=num_layers,
        embedding_net=embedding_net,
        dropout_probability=dropout_probability,
    )

    return CategoricalMassEstimator(
        categorical_net, input_shape=batch_x[0].shape, condition_shape=batch_y[0].shape
    )
