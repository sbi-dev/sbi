# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import warnings
from typing import Any, Callable, Dict, Literal, Optional, Union

import torch
from torch import Tensor, eye, ones
from torch.distributions import Distribution, MultivariateNormal, Uniform

from sbi.inference.posteriors.direct_posterior import DirectPosterior
from sbi.inference.trainers.npe.npe_base import (
    PosteriorEstimatorTrainer,
    _z_scored_prior_mog,
)
from sbi.neural_nets.estimators.base import (
    ConditionalDensityEstimator,
    ConditionalEstimatorBuildFn,
)
from sbi.neural_nets.estimators.mixture_density_estimator import (
    MixtureDensityEstimator,
)
from sbi.neural_nets.estimators.mog import MoG, MoGNotFiniteError
from sbi.neural_nets.estimators.shape_handling import (
    reshape_to_batch_event,
    reshape_to_sample_batch_event,
)
from sbi.neural_nets.net_builders.estimator_configs import DensityConfigBase
from sbi.sbi_types import Tracker
from sbi.utils import (
    batched_mixture_mv,
    batched_mixture_vmv,
    check_dist_class,
    clamp_and_warn,
    del_entries,
    repeat_rows,
)
from sbi.utils.sbiutils import log_prob_within_support
from sbi.utils.torchutils import assert_all_finite

_DEGENERATE_MOG_LOSS_MSG = (
    "The multi-round loss of NPE with a mixture density network gives NaN or Inf: "
    "some mixture components of the posterior estimate are so ill-conditioned that "
    "float32 round-off breaks the closed-form loss. With a bounded prior, such "
    "components can follow strong leakage in earlier rounds, i.e., most of the "
    "posterior estimate lies outside the prior bounds (see the warning 'Only x% "
    "proposal samples are accepted' when sampling the proposal). Truncated proposals "
    "(TSNPE) can keep leakage from growing over rounds, and single-round NPE avoids "
    "this loss, see "
    "https://sbi.readthedocs.io/en/latest/faq/question_01_leakage.html"
)


class NPE_C(PosteriorEstimatorTrainer):
    r"""Neural Posterior Estimation algorithm (NPE-C) as in Greenberg et al. (2019) [1].

    NPE-C (also known as APT - Automatic Posterior Transformation, aka SNPE-C) trains
    a neural network over multiple rounds to directly approximate the posterior for a
    specific observation x_o. In the first round, NPE-C is equivalent to other NPE
    methods and is fully amortized (direct inference for any new observation). After
    the first round, NPE-C automatically selects between two loss variants depending
    on the chosen density estimator: the non-atomic loss (for Mixture of Gaussians),
    which computes the proposal posterior in closed form, or the atomic loss (for
    flows), which approximates it with atoms. With either loss, the posterior estimate
    can leak more and more mass outside the prior bounds over the rounds. Truncated
    proposals (TSNPE) can keep it from growing, see the FAQ on leakage.

    For single-round inference, NPE-A, NPE-B, and NPE-C are equivalent and use
    plain NLL loss.

    [1] *Automatic Posterior Transformation for Likelihood-free Inference*,
        Greenberg et al., ICML 2019, https://arxiv.org/abs/1905.07488.

    Example
    --------

    ::

        import torch
        from sbi.inference import NPE_C
        from sbi.utils import BoxUniform

        # 1. Setup simulator, prior, and observation
        prior = BoxUniform(low=torch.zeros(3), high=torch.ones(3))
        x_o = torch.randn(1, 3)  # Observed data

        def simulator(theta):
            return theta + torch.randn_like(theta) * 0.1

        # 2. Multi-round inference
        inference = NPE_C(prior=prior)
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
        r"""Initialize NPE-C.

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
        # State of the MoG loss, set in `_initialize_neural_network()`.
        self._proposal_mog: Optional[MoG] = None
        self._prior_mog: Optional[MoG] = None

    def train(
        self,
        num_atoms: int = 10,
        training_batch_size: int = 200,
        learning_rate: float = 5e-4,
        validation_fraction: float = 0.1,
        stop_after_epochs: int = 20,
        max_num_epochs: int = 2**31 - 1,
        clip_max_norm: Optional[float] = 5.0,
        calibration_kernel: Optional[Callable] = None,
        resume_training: bool = False,
        force_first_round_loss: bool = False,
        discard_prior_samples: bool = False,
        use_combined_loss: bool = False,
        retrain_from_scratch: bool = False,
        show_train_summary: bool = False,
        dataloader_kwargs: Optional[Dict] = None,
    ) -> ConditionalDensityEstimator:
        r"""Return density estimator that approximates the distribution $p(\theta|x)$.

        Args:
            num_atoms: Number of atoms to use for classification.
            training_batch_size: Training batch size.
            learning_rate: Learning rate for Adam optimizer.
            validation_fraction: The fraction of data to use for validation.
            stop_after_epochs: The number of epochs to wait for improvement on the
                validation set before terminating training.
            max_num_epochs: Maximum number of epochs to run. If reached, we stop
                training even when the validation loss is still decreasing. Otherwise,
                we train until validation loss increases (see also
                ``stop_after_epochs``).
            clip_max_norm: Value at which to clip the total gradient norm in order to
                prevent exploding gradients. Use None for no clipping.
            calibration_kernel: A function to calibrate the loss with respect to the
                simulations ``x``. See Lueckmann, Gonçalves et al., NeurIPS 2017.
            resume_training: Can be used in case training time is limited, e.g. on a
                cluster. If ``True``, the split between train and validation set, the
                optimizer, the number of epochs, and the best validation log-prob will
                be restored from the last time ``.train()`` was called.
            force_first_round_loss: If ``True``, train with maximum likelihood,
                i.e., potentially ignoring the correction for using a proposal
                distribution different from the prior.
            discard_prior_samples: Whether to discard samples simulated in round 1, i.e.
                from the prior. Training may be sped up by ignoring such less targeted
                samples.
            use_combined_loss: Whether to train the neural net also on prior samples
                using maximum likelihood in addition to training it on all samples using
                atomic loss. The extra MLE loss helps prevent density leaking with
                bounded priors.
            retrain_from_scratch: Whether to retrain the conditional density
                estimator for the posterior from scratch each round.
            show_train_summary: Whether to print the number of epochs and validation
                loss and leakage after the training.
            dataloader_kwargs: Additional or updated kwargs to be passed to the training
                and validation dataloaders (like, e.g., a collate_fn)

        Returns:
            Density estimator that approximates the distribution $p(\theta|x)$.
        """

        if len(self._data_round_index) == 0:
            raise RuntimeError(
                "No simulations found. You must call .append_simulations() "
                "before calling .train()."
            )
        # WARNING: sneaky trick ahead. We proxy the parent's `train` here,
        # requiring the signature to have `num_atoms`, save it for use below, and
        # continue. It's sneaky because we are using the object (self) as a namespace
        # to pass arguments between functions, and that's implicit state management.
        self._num_atoms = num_atoms
        self._use_combined_loss = use_combined_loss
        kwargs = del_entries(
            locals(),
            entries=("self", "__class__", "num_atoms", "use_combined_loss"),
        )

        self._round = max(self._data_round_index)

        if self._round > 0:
            # Set the proposal to the last proposal that was passed by the user. For
            # atomic SNPE, it does not matter what the proposal is. For non-atomic
            # SNPE, we only use the latest data that was passed, i.e. the one from the
            # last proposal.
            proposal = self._proposal_roundwise[-1]
            self.use_non_atomic_loss = self._multiround_loss_is_per_row(proposal)

            if force_first_round_loss:
                algorithm = "maximum-likelihood"
            else:
                algorithm = "non-atomic" if self.use_non_atomic_loss else "atomic"
            print(f"Using {type(self).__name__} with {algorithm} loss")

        density_estimator = super().train(**kwargs)
        if self._round > 0 and self.use_non_atomic_loss and not force_first_round_loss:
            self._warn_if_pairs_not_normalizable(training_batch_size)
        return density_estimator

    def _initialize_neural_network(
        self, retrain_from_scratch: bool, start_idx: int
    ) -> None:
        """Initialize the network, then the state of the MoG loss.

        The state of the MoG loss depends on the network's z-score, so it is set
        after the network is (re)built.
        """
        super()._initialize_neural_network(retrain_from_scratch, start_idx)
        if self._round > 0 and self.use_non_atomic_loss:
            self._set_prior_state()
            self._proposal_mog = self._proposal_mog_in_z_space(
                self._proposal_roundwise[-1]
            )

    def _proposal_mog_in_z_space(self, proposal: DirectPosterior) -> MoG:
        """Return the proposal's MoG at its default_x in the network's z-scored space.

        The proposal's estimator can have another z-score than the network, e.g.
        after `retrain_from_scratch=True`, so its MoG is mapped from that z-scored
        space into the network's.

        Args:
            proposal: The proposal of the latest round.

        Returns:
            MoG of the proposal on the training device.
        """
        assert isinstance(self._neural_net, MixtureDensityEstimator)
        proposal_estimator = proposal.posterior_estimator
        assert isinstance(proposal_estimator, MixtureDensityEstimator)
        assert proposal.default_x is not None, "Proposal must have default_x set"
        with torch.no_grad():
            mog = proposal_estimator.get_uncorrected_mog(proposal.default_x)
            mog = self._neural_net.transform_mog_from(proposal_estimator, mog)
            return mog.to(self._device)

    def _warn_if_pairs_not_normalizable(self, batch_size: int) -> None:
        """Warn if the trained estimator has pairs that the MoG loss gives zero weight.

        Args:
            batch_size: Number of simulations to evaluate at once.
        """
        assert isinstance(self._neural_net, MixtureDensityEstimator)
        assert self._proposal_mog is not None
        _, x, _ = self.get_simulations(starting_round=self._round)
        precisions_p = self._proposal_mog.precisions
        with torch.no_grad():
            for x_batch in torch.split(x, batch_size):
                precisions_d = self._neural_net.get_uncorrected_mog(
                    x_batch.to(self._device)
                ).precisions
                _, _, normalizable = self._precisions_proposal_posterior(
                    precisions_p, precisions_d
                )
                if not normalizable.all():
                    # Without a prior term, a pair's precision is the sum of two
                    # positive definite matrices: it fails only numerically.
                    cause = (
                        "are not positive definite in float32: their components are "
                        "extremely ill-conditioned"
                        if self._prior_mog is None
                        else "still have infinite mass: the proposal and the density "
                        "estimator are both wider than the prior"
                    )
                    warnings.warn(
                        f"After training, some components of the MoG proposal "
                        f"posterior {cause}. The loss gives them zero weight, so the "
                        "posterior estimate may be biased. A flow density estimator "
                        "does not use this closed-form loss.",
                        stacklevel=3,
                    )
                    return

    def _set_prior_state(self) -> None:
        r"""Set the prior state that is used at each training step of the MoG loss.

        The proposal posterior is
        $pp(\theta|x) = 1/Z * q(\theta|x) * prop(\theta) / p(\theta)$.
        The MoG loss evaluates it in the network's z-scored space, so the prior is
        mapped into that space too. A uniform prior is constant on its support and
        drops out of the loss, so only a Gaussian prior is stored.
        """
        assert isinstance(self._neural_net, MixtureDensityEstimator)
        prior_mog = _z_scored_prior_mog(self._prior, self._neural_net)
        self._prior_mog = prior_mog.to(self._device) if prior_mog is not None else None

    def _multiround_loss_is_per_row(self, proposal: Optional[Any]) -> bool:
        """Return whether the MoG closed-form correction applies to `proposal`.

        The correction is a product of Gaussians, so it needs a MoG proposal, a MoG
        density estimator and a Gaussian or uniform prior. Unlike the atomic loss it
        has no cross-row dependence.

        Args:
            proposal: The distribution the parameters of a round were sampled from.

        Returns:
            Whether the non-atomic loss applies.
        """
        return (
            isinstance(proposal, DirectPosterior)
            # A round-2+ NPE-A proposal holds a `ProposalCorrectedMDN`, which must not
            # pass: the MoG loss would read the uncorrected density of its wrapped MDN.
            and isinstance(proposal.posterior_estimator, MixtureDensityEstimator)
            and isinstance(self._neural_net, MixtureDensityEstimator)
            and check_dist_class(
                self._prior, class_to_check=(Uniform, MultivariateNormal)
            )[0]
        )

    def _log_prob_proposal_posterior(
        self,
        theta: Tensor,
        x: Tensor,
        masks: Tensor,
        proposal: DirectPosterior,
    ) -> Tensor:
        """Return the log-probability of the proposal posterior.

        If the proposal is a MoG, the density estimator is a MoG, and the prior is
        either Gaussian or uniform, we use non-atomic loss. Else, use atomic loss.

        Args:
            theta: Batch of parameters θ.
            x: Batch of data.
            masks: Mask that is True for prior samples in the batch in order to train
                them with prior loss.
            proposal: Proposal distribution.

        Returns: Log-probability of the proposal posterior.
        """

        if self.use_non_atomic_loss:
            return self._log_prob_proposal_posterior_mog(theta, x)
        else:
            return self._log_prob_proposal_posterior_atomic(theta, x, masks)

    def _log_prob_proposal_posterior_atomic(
        self, theta: Tensor, x: Tensor, masks: Tensor
    ):
        """Return log probability of the proposal posterior for atomic proposals.

        We have two main options when evaluating the proposal posterior.
            (1) Generate atoms from the proposal prior.
            (2) Generate atoms from a more targeted distribution, such as the most
                recent posterior.
        If we choose the latter, it is likely beneficial not to do this in the first
        round, since we would be sampling from a randomly-initialized neural density
        estimator.

        Args:
            theta: Batch of parameters θ.
            x: Batch of data.
            masks: Mask that is True for prior samples in the batch in order to train
                them with prior loss.

        Returns:
            Log-probability of the proposal posterior.
        """
        batch_size = theta.shape[0]

        num_atoms = int(
            clamp_and_warn("num_atoms", self._num_atoms, min_val=2, max_val=batch_size)
        )

        # Each set of parameter atoms is evaluated using the same x,
        # so we repeat rows of the data x, e.g. [1, 2] -> [1, 1, 2, 2]
        repeated_x = repeat_rows(x, num_atoms)

        # To generate the full set of atoms for a given item in the batch,
        # we sample without replacement num_atoms - 1 times from the rest
        # of the theta in the batch.
        probs = ones(batch_size, batch_size) * (1 - eye(batch_size)) / (batch_size - 1)

        choices = torch.multinomial(probs, num_samples=num_atoms - 1, replacement=False)
        contrasting_theta = theta[choices]

        # We can now create our sets of atoms from the contrasting parameter sets
        # we have generated.
        atomic_theta = torch.cat((theta[:, None, :], contrasting_theta), dim=1).reshape(
            batch_size * num_atoms, -1
        )

        # Get (batch_size * num_atoms) log prob prior evals.
        log_prob_prior = log_prob_within_support(self._prior, atomic_theta)
        log_prob_prior = log_prob_prior.reshape(batch_size, num_atoms)
        if torch.isneginf(log_prob_prior).any():
            raise ValueError(
                "Some of the parameters passed to `append_simulations()` lie outside "
                "of the support of the prior. The atomic loss divides by the prior "
                "density, which is zero there. Remove these simulations, or use a "
                "prior that covers them."
            )
        assert_all_finite(log_prob_prior, "prior eval")

        # Evaluate large batch giving (batch_size * num_atoms) log prob posterior evals.
        atomic_theta = reshape_to_sample_batch_event(
            atomic_theta, atomic_theta.shape[1:]
        )
        repeated_x = reshape_to_batch_event(
            repeated_x, self._neural_net.condition_shape
        )
        log_prob_posterior = self._neural_net.log_prob(atomic_theta, repeated_x)
        assert_all_finite(log_prob_posterior, "posterior eval")
        log_prob_posterior = log_prob_posterior.reshape(batch_size, num_atoms)

        # Compute unnormalized proposal posterior.
        unnormalized_log_prob = log_prob_posterior - log_prob_prior

        # Normalize proposal posterior across discrete set of atoms.
        log_prob_proposal_posterior = unnormalized_log_prob[:, 0] - torch.logsumexp(
            unnormalized_log_prob, dim=-1
        )
        assert_all_finite(log_prob_proposal_posterior, "proposal posterior eval")

        # XXX This evaluates the posterior on _all_ prior samples
        if self._use_combined_loss:
            theta = reshape_to_sample_batch_event(theta, self._neural_net.input_shape)
            x = reshape_to_batch_event(x, self._neural_net.condition_shape)
            log_prob_posterior_non_atomic = self._neural_net.log_prob(theta, x)
            # squeeze to remove sample dimension, which is always one during the loss
            # evaluation of `SNPE_C` (because we have one theta vector per x vector).
            log_prob_posterior_non_atomic = log_prob_posterior_non_atomic.squeeze(dim=0)
            masks = masks.reshape(-1)
            log_prob_proposal_posterior = (
                masks * log_prob_posterior_non_atomic + log_prob_proposal_posterior
            )

        return log_prob_proposal_posterior

    def _log_prob_proposal_posterior_mog(self, theta: Tensor, x: Tensor) -> Tensor:
        """Return log-probability of the proposal posterior for MoG proposal.

        For MoG proposals and MoG density estimators, this can be done in closed form
        and does not require atomic loss.

        Notation:

        m are mean vectors.
        prec are precision matrices.
        cov are covariance matrices.

        _p at the end indicates that it is the proposal.
        _d indicates that it is the density estimator.
        _pp indicates the proposal posterior.

        All tensors will have shapes (batch_dim, num_components, ...)

        Args:
            theta: Batch of parameters θ.
            x: Batch of data.

        Returns:
            Log-probability of the proposal posterior.
        """
        # The proposal MoG at its default_x, in the network's z-scored space.
        mog_p = self._proposal_mog
        assert mog_p is not None
        norm_logits_p = mog_p.log_weights  # Already normalized
        m_p = mog_p.means
        prec_p = mog_p.precisions

        assert isinstance(self._neural_net, MixtureDensityEstimator)
        theta = self._neural_net._transform_input(theta)

        # Numerical failures (non-finite parameters, matrices that are not positive
        # definite in float32) get one error that names their usual cause. Other
        # errors of the network, e.g. of its embedding, keep their own.
        try:
            # Get the density estimator MoG at the training data x
            mog_d = self._neural_net.get_uncorrected_mog(x)
        except MoGNotFiniteError as e:
            raise ValueError(_DEGENERATE_MOG_LOSS_MSG) from e
        try:
            # Compute the MoG parameters of the proposal posterior.
            (
                logits_pp,
                m_pp,
                prec_pp,
                cov_pp,
            ) = self._automatic_posterior_transformation(
                norm_logits_p,
                m_p,
                prec_p,
                mog_d.log_weights,  # Already normalized
                mog_d.means,
                mog_d.precisions,
            )

            # Create MoG for proposal posterior and compute log_prob
            # We need precision_factors for MoG, compute via Cholesky
            precf_pp = torch.linalg.cholesky(prec_pp, upper=True)
            mog_pp = MoG(
                logits=logits_pp,
                means=m_pp,
                precisions=prec_pp,
                precision_factors=precf_pp,
            )
        except (MoGNotFiniteError, torch.linalg.LinAlgError) as e:
            raise ValueError(_DEGENERATE_MOG_LOSS_MSG) from e

        # Compute the log_prob of theta under the product.
        log_prob_proposal_posterior = mog_pp.log_prob(theta)
        if not torch.isfinite(log_prob_proposal_posterior).all():
            raise ValueError(_DEGENERATE_MOG_LOSS_MSG)

        return log_prob_proposal_posterior

    def _automatic_posterior_transformation(
        self,
        logits_p: Tensor,
        means_p: Tensor,
        precisions_p: Tensor,
        logits_d: Tensor,
        means_d: Tensor,
        precisions_d: Tensor,
    ):
        r"""Returns the MoG parameters of the proposal posterior.

        The proposal posterior is:
        $pp(\theta|x) = 1/Z * q(\theta|x) * prop(\theta) / p(\theta)$
        In words: proposal posterior = posterior estimate * proposal / prior.

        If the posterior estimate and the proposal are MoG and the prior is either
        Gaussian or uniform, we can solve this in closed-form. The is implemented in
        this function.

        This function implements Appendix A1 from Greenberg et al. 2019.

        We have to build L*K components. How do we do this?
        Example: proposal has two components, density estimator has three components.
        Let's call the two components of the proposal i,j and the three components
        of the density estimator x,y,z. We have to multiply every component of the
        proposal with every component of the density estimator. So, what we do is:
        1) for the proposal, build: i,i,i,j,j,j. Done with torch.repeat_interleave()
        2) for the density estimator, build: x,y,z,x,y,z. Done with torch.repeat()
        3) Multiply them with simple matrix operations.

        Args:
            logits_p: Component weight of each Gaussian of the proposal.
            means_p: Mean of each Gaussian of the proposal.
            precisions_p: Precision matrix of each Gaussian of the proposal.
            logits_d: Component weight for each Gaussian of the density estimator.
            means_d: Mean of each Gaussian of the density estimator.
            precisions_d: Precision matrix of each Gaussian of the density estimator.

        Returns: (Component weight, mean, precision matrix, covariance matrix) of each
            Gaussian of the proposal posterior. Has L*K terms (proposal has L terms,
            density estimator has K terms).

        Raises:
            ValueError: If no term of a row has a positive definite precision.
        """

        precisions_pp, covariances_pp, normalizable = (
            self._precisions_proposal_posterior(precisions_p, precisions_d)
        )

        means_pp = self._means_proposal_posterior(
            covariances_pp, means_p, precisions_p, means_d, precisions_d
        )

        logits_pp = self._logits_proposal_posterior(
            means_pp,
            precisions_pp,
            covariances_pp,
            logits_p,
            means_p,
            precisions_p,
            logits_d,
            means_d,
            precisions_d,
        )

        # A pair whose precision is not positive definite has infinite mass; it gets
        # zero weight (MoG rejects -inf logits).
        if not normalizable.any(dim=1).all():
            if self._prior_mog is None:
                # Without a prior term, a pair's precision is the sum of two positive
                # definite matrices: it fails only numerically.
                raise ValueError(_DEGENERATE_MOG_LOSS_MSG)
            raise ValueError(
                "No component of the MoG proposal posterior is normalizable for some "
                "rows: the proposal and the density estimator are both wider than the "
                "prior. A flow density estimator does not use this closed-form loss."
            )
        logits_pp = logits_pp.masked_fill(
            ~normalizable, torch.finfo(logits_pp.dtype).min / 2
        )

        return logits_pp, means_pp, precisions_pp, covariances_pp

    def _precisions_proposal_posterior(
        self, precisions_p: Tensor, precisions_d: Tensor
    ):
        """Return the precisions and covariances of the proposal posterior.

        Args:
            precisions_p: Precision matrices of the proposal distribution.
            precisions_d: Precision matrices of the density estimator.

        Returns: (Precisions, Covariances, Normalizable) of the proposal posterior.
            L*K terms. Normalizable marks the terms whose precision is positive
            definite; the others get the identity as precision and covariance.
        """

        num_comps_p = precisions_p.shape[1]
        num_comps_d = precisions_d.shape[1]

        precisions_p_rep = precisions_p.repeat_interleave(num_comps_d, dim=1)
        precisions_d_rep = precisions_d.repeat(1, num_comps_p, 1, 1)

        precisions_pp = precisions_p_rep + precisions_d_rep
        if self._prior_mog is not None:
            precisions_pp -= self._prior_mog.precisions[0, 0]

        normalizable = torch.linalg.cholesky_ex(precisions_pp).info == 0
        identity = eye(
            precisions_pp.shape[-1],
            dtype=precisions_pp.dtype,
            device=precisions_pp.device,
        )
        precisions_pp = torch.where(
            normalizable[..., None, None], precisions_pp, identity
        )
        covariances_pp = torch.inverse(precisions_pp)

        return precisions_pp, covariances_pp, normalizable

    def _means_proposal_posterior(
        self,
        covariances_pp: Tensor,
        means_p: Tensor,
        precisions_p: Tensor,
        means_d: Tensor,
        precisions_d: Tensor,
    ):
        """Return the means of the proposal posterior.

        means_pp = C_ix * (P_i * m_i + P_x * m_x - P_o * m_o).

        Args:
            covariances_pp: Covariance matrices of the proposal posterior.
            means_p: Means of the proposal distribution.
            precisions_p: Precision matrices of the proposal distribution.
            means_d: Means of the density estimator.
            precisions_d: Precision matrices of the density estimator.

        Returns: Means of the proposal posterior. L*K terms.
        """

        num_comps_p = precisions_p.shape[1]
        num_comps_d = precisions_d.shape[1]

        # First, compute the product P_i * m_i and P_j * m_j
        prec_m_prod_p = batched_mixture_mv(precisions_p, means_p)
        prec_m_prod_d = batched_mixture_mv(precisions_d, means_d)

        # Repeat them to allow for matrix operations: same trick as for the precisions.
        prec_m_prod_p_rep = prec_m_prod_p.repeat_interleave(num_comps_d, dim=1)
        prec_m_prod_d_rep = prec_m_prod_d.repeat(1, num_comps_p, 1)

        # Means = C_ij * (P_i * m_i + P_x * m_x - P_o * m_o).
        summed_cov_m_prod_rep = prec_m_prod_p_rep + prec_m_prod_d_rep
        if self._prior_mog is not None:
            summed_cov_m_prod_rep -= batched_mixture_mv(
                self._prior_mog.precisions, self._prior_mog.means
            )

        means_pp = batched_mixture_mv(covariances_pp, summed_cov_m_prod_rep)

        return means_pp

    @staticmethod
    def _logits_proposal_posterior(
        means_pp: Tensor,
        precisions_pp: Tensor,
        covariances_pp: Tensor,
        logits_p: Tensor,
        means_p: Tensor,
        precisions_p: Tensor,
        logits_d: Tensor,
        means_d: Tensor,
        precisions_d: Tensor,
    ):
        """Return the component weights (i.e. logits) of the proposal posterior.

        Args:
            means_pp: Means of the proposal posterior.
            precisions_pp: Precision matrices of the proposal posterior.
            covariances_pp: Covariance matrices of the proposal posterior.
            logits_p: Component weights (i.e. logits) of the proposal distribution.
            means_p: Means of the proposal distribution.
            precisions_p: Precision matrices of the proposal distribution.
            logits_d: Component weights (i.e. logits) of the density estimator.
            means_d: Means of the density estimator.
            precisions_d: Precision matrices of the density estimator.

        Returns: Component weights of the proposal posterior. L*K terms.
        """

        num_comps_p = precisions_p.shape[1]
        num_comps_d = precisions_d.shape[1]

        # Compute log(alpha_i * beta_j)
        logits_p_rep = logits_p.repeat_interleave(num_comps_d, dim=1)
        logits_d_rep = logits_d.repeat(1, num_comps_p)
        logit_factors = logits_p_rep + logits_d_rep

        # Compute sqrt(det()/(det()*det()))
        logdet_covariances_pp = torch.logdet(covariances_pp)
        logdet_covariances_p = -torch.logdet(precisions_p)
        logdet_covariances_d = -torch.logdet(precisions_d)

        # Repeat the proposal and density estimator terms such that there are LK terms.
        # Same trick as has been used above.
        logdet_covariances_p_rep = logdet_covariances_p.repeat_interleave(
            num_comps_d, dim=1
        )
        logdet_covariances_d_rep = logdet_covariances_d.repeat(1, num_comps_p)

        log_sqrt_det_ratio = 0.5 * (
            logdet_covariances_pp
            - (logdet_covariances_p_rep + logdet_covariances_d_rep)
        )

        # Compute for proposal, density estimator, and proposal posterior:
        # mu_i.T * P_i * mu_i
        exponent_p = batched_mixture_vmv(precisions_p, means_p)
        exponent_d = batched_mixture_vmv(precisions_d, means_d)
        exponent_pp = batched_mixture_vmv(precisions_pp, means_pp)

        # Extend proposal and density estimator exponents to get LK terms.
        exponent_p_rep = exponent_p.repeat_interleave(num_comps_d, dim=1)
        exponent_d_rep = exponent_d.repeat(1, num_comps_p)
        exponent = -0.5 * (exponent_p_rep + exponent_d_rep - exponent_pp)

        logits_pp = logit_factors + log_sqrt_det_ratio + exponent

        return logits_pp
