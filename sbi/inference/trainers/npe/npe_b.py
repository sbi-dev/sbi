# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from typing import Any, Literal, Optional, Union

import torch
from torch import Tensor
from torch.distributions import Distribution

import sbi.utils as utils
from sbi.inference.trainers._contracts import StartIndexContext
from sbi.inference.trainers.npe.npe_base import (
    PosteriorEstimatorTrainer,
)
from sbi.neural_nets.estimators.base import (
    ConditionalDensityEstimator,
    ConditionalEstimatorBuildFn,
)
from sbi.neural_nets.estimators.shape_handling import reshape_to_sample_batch_event
from sbi.neural_nets.net_builders.estimator_configs import DensityConfigBase
from sbi.sbi_types import Tracker
from sbi.utils.sbiutils import del_entries


class NPE_B(PosteriorEstimatorTrainer):
    r"""Neural Posterior Estimation algorithm (NPE-B) as in Lueckmann et al. (2017) [1].

    NPE-B (also known as SNPE-B) trains a neural network to directly approximate
    the posterior $p(\theta|x)$ using an importance-weighted loss. Unlike NPE-A,
    this importance weighting ensures convergence to the true posterior in multi-round
    inference, and it is not limited to Gaussian proposals. NPE-B can use flexible
    density estimators like normalizing flows.

    For single-round inference, NPE-A, NPE-B, and NPE-C are equivalent and use
    plain NLL loss.

    In multi-round inference, invalid simulations that the first round discards make
    the posterior somewhat too wide. To avoid this, pass `discard_prior_samples=True`
    to `train()` in later rounds.

    [1] *Flexible statistical inference for mechanistic models of neural
        dynamics*, Lueckmann, Gonçalves et al., NeurIPS 2017.
        https://arxiv.org/abs/1711.01861

    Example
    --------

    ::

        import torch
        from sbi.inference import NPE_B
        from sbi.utils import BoxUniform

        # 1. Setup simulator, prior, and observation
        prior = BoxUniform(low=torch.zeros(3), high=torch.ones(3))
        x_o = torch.randn(1, 3)  # Observed data

        def simulator(theta):
            return theta + torch.randn_like(theta) * 0.1

        # 2. Multi-round inference
        inference = NPE_B(prior=prior)
        proposal = prior

        for round_idx in range(5):
            theta = proposal.sample((100,))
            x = simulator(theta)
            density_estimator = inference.append_simulations(
                theta, x, proposal=proposal
            ).train()
            posterior = inference.build_posterior(density_estimator)
            proposal = posterior.set_default_x(x_o)

        # 3. Sample from final posterior
        samples = posterior.sample((1000,), x=x_o)
    """

    def __init__(
        self,
        prior: Optional[Distribution] = None,
        density_estimator: Union[
            Literal["nsf", "maf", "mdn", "made"],
            DensityConfigBase,
            ConditionalEstimatorBuildFn[ConditionalDensityEstimator],
            None,
        ] = None,
        device: str = "cpu",
        logging_level: Optional[Union[int, str]] = None,
        *,
        summary_writer: None = None,
        tracker: Optional[Tracker] = None,
        show_progress_bars: bool = True,
    ):
        r"""Initialize NPE-B.

        Args:
            prior: A probability distribution that expresses prior knowledge about the
                parameters, e.g. which ranges are meaningful for them.
            density_estimator: If it is a string (deprecated), use a pre-configured
                network of the provided type (one of nsf, maf, mdn, made). If it is
                a per-model config, its ``build()`` method will be
                called with the first batch of simulations. Alternatively, a function
                that builds a custom neural network can be provided. If None, it
                uses ``MAFConfig()``.
            device: Training device, e.g., "cpu", "cuda" or "cuda:{0, 1, ...}".
            logging_level: Deprecated, it has no effect and goes in sbi v0.29.0.
                Use `logging.getLogger("sbi").setLevel(...)` instead.
            summary_writer: Removed in sbi v0.28.0; passing it raises a `TypeError`.
                Use `tracker=TensorBoardTracker(summary_writer)` instead.
            tracker: Tracking adapter used to log training metrics. If None, a
                TensorBoard tracker is used with a default log directory.
            show_progress_bars: Whether to show a progressbar during training.
        """

        kwargs = del_entries(locals(), entries=("self", "__class__"))
        super().__init__(**kwargs)

    def _get_start_index(self, context: StartIndexContext) -> int:
        """Return the start index, and keep it: the loss mixes only the appends used."""
        self._start_idx = super()._get_start_index(context)
        return self._start_idx

    def _log_prob_proposal_posterior(
        self,
        theta: Tensor,
        x: Tensor,
        masks: Tensor,
        proposal: Optional[Any],
    ) -> Tensor:
        """
        Return importance-weighted log probability (Lueckmann, Goncalves et al., 2017).

        Args:
            theta: Batch of parameters θ.
            x: Batch of data.
            masks: Mask that is True for prior samples in the batch in order to train
                them with prior loss.
            proposal: Proposal distribution.

        Returns:
            Importance-weighted log-probability of the proposal posterior.
        """

        # Evaluate prior
        # we accept prior log prob to be -Inf at theta
        # meaning that theta is out of the prior range (the weight is thus 0)
        # A 1-D prior or proposal without `Independent` returns shape (N, 1).
        num_theta = theta.shape[0]
        log_prior = self._prior.log_prob(theta).reshape(num_theta)
        utils.assert_not_nan_or_plus_inf(
            log_prior, "prior log probs of proposal samples"
        )

        # Evaluate proposal
        # (the training set is a mixture of the proposals of the appends it uses,
        # each weighted by its number of samples; `None` stands for the prior)
        appends = [
            (theta_k.size(0), self._prior if density is None else density)
            for theta_k, density, round_k in zip(
                self._theta_roundwise,
                self._proposal_roundwise,
                self._data_round_index,
                strict=True,
            )
            if round_k >= self._start_idx
        ]
        prop = torch.tensor([n for n, _ in appends], device=theta.device)
        log_prop = torch.log(prop / prop.sum()).repeat(theta.size(0), 1)

        log_previous_proposals = torch.zeros(
            (theta.size(0), len(appends)), device=theta.device
        )
        for k, (_, density) in enumerate(appends):
            # we accept the k th proposal log prob to be -Inf at theta
            # meaning that theta is out of the k th proposal range
            log_previous_proposals[:, k] = density.log_prob(theta).reshape(num_theta)
            utils.assert_not_nan_or_plus_inf(
                log_previous_proposals[:, k], "proposal log probs of proposal samples"
            )

        log_proposal = torch.logsumexp(log_prop + log_previous_proposals, dim=1)

        # Normalized importance weights, in log space: exp() of a log prob underflows
        # to 0 in float32 for high-dimensional theta.
        # Samples outside the prior support (log_prior == -inf) get weight 0.
        out_of_support = torch.isneginf(log_prior)
        if out_of_support.all():
            zero_loss = sum(
                (
                    p.sum() * 0.0
                    for p in self._neural_net.parameters()
                    if p.requires_grad
                ),
                start=torch.zeros((), device=theta.device, dtype=theta.dtype),
            )
            return zero_loss.to(device=theta.device, dtype=theta.dtype).expand(
                num_theta
            )

        log_weights = torch.where(
            out_of_support, float("-inf"), log_prior - log_proposal
        )
        # Scale by `num_theta` so that the batch `.mean()` in `NPE_Base` computes the
        # self-normalized importance-weighted average (sum of normalized weights = 1),
        # independent of mini-batch size.
        importance_weights = num_theta * torch.softmax(log_weights, dim=0)

        # Evaluate the estimator only on positive-weight rows so zero-weight rows
        # (which may have -inf MDN log_prob) contribute neither loss nor gradients.
        positive = importance_weights > 0
        theta_pos = reshape_to_sample_batch_event(theta[positive], theta.shape[1:])
        # BatchNorm layers fail on a singleton batch in training mode; temporarily
        # switch them to eval mode for that single-row forward pass.
        bn_training = []
        if theta_pos.shape[1] == 1:
            for mod in self._neural_net.modules():
                if (
                    isinstance(
                        mod,
                        (
                            torch.nn.BatchNorm1d,
                            torch.nn.BatchNorm2d,
                            torch.nn.BatchNorm3d,
                        ),
                    )
                    and mod.training
                ):
                    mod.eval()
                    bn_training.append(mod)
        try:
            pos_log_probs = self._neural_net.log_prob(theta_pos, x[positive]).squeeze(
                dim=0
            )
        finally:
            for mod in bn_training:
                mod.train()

        posterior_log_probs = torch.zeros(
            num_theta, device=pos_log_probs.device, dtype=pos_log_probs.dtype
        )
        posterior_log_probs[positive] = pos_log_probs

        return importance_weights * posterior_log_probs
