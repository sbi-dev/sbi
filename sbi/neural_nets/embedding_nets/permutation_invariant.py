# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import warnings
from typing import Optional

import torch
from torch import Tensor, nn

from sbi.neural_nets.embedding_nets.fully_connected import FCEmbedding


class PermutationInvariantEmbedding(nn.Module):
    """Permutation invariant embedding network.

    Takes as input a tensor with (batch, permutation_dim, input_dim)
    and outputs (batch, output_dim).

    The class attribute ``accepts_nan_input = True`` marks NaN input as padding
    by design; sbi derives NaN-tolerant `x_o` validation from it and checks the
    padding with `validate_nan_input`.

    References:
    Chan et al. (2018): "A likelihood-free inference framework for population genetic
    data using exchangeable neural networks"
    Radev et al. (2020): "BayesFlow: Learning complex stochastic models with invertible
    neural networks"
    """

    accepts_nan_input = True

    def __init__(
        self,
        trial_net: nn.Module,
        trial_net_output_dim: int,
        aggregation_fn: Optional[str] = "sum",
        num_hiddens: int = 100,
        num_layers: int = 2,
        output_dim: int = 20,
        aggregation_dim: int = 1,
    ):
        """Permutation invariant multi-layer NN.

        Applies the trial_net to every trial to obtain trial embeddings.
        It then aggregates the trial embeddings across the aggregation dimension to
        construct a permutation invariant embedding across iid trials.
        The resulting embedding is processed further using an additional fully
        connected net. The input to the final embedding net is the aggregated
        trial_net output plus log(1 + N), with N the number of real trials:
        (batch, trial_net_output_dim + 1).

        If the data x has varying number of trials per batch element, missing trials
        should be encoded as NaNs. In the forward pass, the trial_net is applied only
        to the real trials.

        Args:
            trial_net: Network to process one trial. The combining_operation is
                applied to its output. Takes as input (batch, input_dim), where
                input_dim is the dimensionality of a single trial. Produces output
                (batch, latent_dim).
                Remark: This network should be large enough as it acts on all (iid)
                inputs separately and needs enough capacity to process the information
                of all inputs.
            trial_net_output_dim: Dimensionality of the output of the trial_net.
            aggregation_fn: Function to aggregate the trial embeddings. Defaults to
                taking the sum over the non-nan values.
            num_layers: Number of fully connected layer, minimum of 2.
            num_hiddens: Number of hidden dimensions in fully-connected layers.
            output_dim: Dimensionality of the output.
            aggregation_dim: Dimension along which to aggregate the trial embeddings.
                Only 1 is supported, for input (batch, trials, features).

        Raises:
            ValueError: If `aggregation_dim` is not 1.
        """
        super().__init__()
        if aggregation_dim != 1:
            raise ValueError(
                "Only aggregation_dim=1 is supported, for input of shape "
                f"(batch, trials, features); got {aggregation_dim}."
            )
        self.trial_net = trial_net
        self.trial_net_output_dim = trial_net_output_dim
        self.aggregation_dim = aggregation_dim
        if not isinstance(aggregation_fn, str):
            raise TypeError(
                "aggregation_fn must be a string, but got "
                f"{type(aggregation_fn).__name__}."
            )
        if aggregation_fn not in ("mean", "sum"):
            raise ValueError("aggregation_fn must be 'mean' or 'sum'.")
        self.aggregation_fn = aggregation_fn

        # construct fully connected layers
        self.fc_subnet = FCEmbedding(
            input_dim=trial_net_output_dim + 1,  # +1 to encode number of trials
            output_dim=output_dim,
            num_layers=num_layers,
            num_hiddens=num_hiddens,
        )

    def _nan_padding_issue(self, x: Tensor) -> Optional[str]:
        """Describe NaN in `x` that is not padding of whole trials, else None."""
        if x.dim() == 2:  # single observation without batch dimension
            x = x.unsqueeze(0)
        is_nan = torch.isnan(x)
        is_padded_trial = is_nan.all(-1)
        if (is_nan.any(-1) & ~is_padded_trial).any():
            return (
                "Some trials have NaN in only some of their features. The embedding "
                "sets these NaN to 0."
            )
        if is_padded_trial.all(dim=self.aggregation_dim).any():
            return (
                "Some observations have only padded trials. The embedding treats "
                "them as observations with zero trials."
            )
        return None

    def validate_nan_input(self, x: Tensor) -> None:
        """Raise unless NaN in `x` only marks padded trials.

        A padded trial has all features NaN, and each observation needs at least
        one real trial.
        """
        issue = self._nan_padding_issue(x)
        if issue is not None:
            raise ValueError(
                f"{issue} NaN may only mark padded trials, with all features NaN, "
                "and each observation needs at least one real trial."
            )

    def forward(self, x: Tensor) -> Tensor:
        """Network forward pass.
        Args:
            x: Input tensor (batch_size, permutation_dim, input_dim)
        Returns:
            Network output (batch_size, output_dim).
        Raises:
            ValueError: If `x` contains inf, or the trial_net returns NaN or inf.
        """

        if not getattr(self, "_warned_nan_padding", False):
            issue = self._nan_padding_issue(x)
            if issue is not None:
                warnings.warn(
                    f"{issue} NaN should only mark padded trials, with all features "
                    "NaN.",
                    stacklevel=1,
                )
                self._warned_nan_padding = True

        # A trial is padding if all its features are NaN.
        is_real_trial = ~torch.isnan(x).all(-1)
        trial_counts = is_real_trial.sum(dim=self.aggregation_dim).unsqueeze(-1)

        # nan_to_num below would turn inf into a finite number.
        if torch.isinf(x).any():
            raise ValueError(
                "Input contains inf. Only NaN is allowed, to mark padded trials."
            )

        # Apply the trial net to the real trials only, as a (num_real, input_dim) batch:
        # padded trials would change the statistics of batch normalization layers.
        real_trials = torch.nan_to_num(x[is_real_trial], nan=0.0)
        if len(real_trials) > 0:
            real_embeddings = self.trial_net(real_trials)
        else:  # not every trial net accepts an empty batch
            real_embeddings = x.new_zeros(0, self.trial_net_output_dim)
        # aggregate in float32 or higher, also if the trial net returns half precision
        real_embeddings = real_embeddings.to(
            torch.promote_types(real_embeddings.dtype, torch.float32)
        )
        # the embeddings of padded trials are zeros
        trial_embeddings = real_embeddings.new_zeros(
            *is_real_trial.shape, real_embeddings.shape[-1]
        )
        trial_embeddings[is_real_trial] = real_embeddings

        # Take mean over permutation dimension divide by number of trials
        # (instead of just taking torch.mean) to account for masking. Observations
        # without real trials get a zero embedding, as with "sum".
        if self.aggregation_fn == "mean":
            combined_embedding = trial_embeddings.sum(
                dim=self.aggregation_dim
            ) / trial_counts.clamp(min=1)
        else:
            combined_embedding = trial_embeddings.sum(dim=self.aggregation_dim)

        if not torch.isfinite(combined_embedding).all():
            raise ValueError(
                "Non-finite value in the aggregated trial embedding: the trial_net "
                "returned NaN or inf."
            )

        # The raw count would be of order 100 next to inputs of order 1.
        log_trial_counts = torch.log1p(trial_counts.to(combined_embedding.dtype))
        return self.fc_subnet(torch.cat([combined_embedding, log_trial_counts], dim=1))
