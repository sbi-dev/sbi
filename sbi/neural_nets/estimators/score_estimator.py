# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import math
import warnings
from typing import Callable, Literal, Optional, Union

import torch
from torch import Tensor, nn

from sbi.neural_nets.estimators.base import (
    ConditionalVectorFieldEstimator,
    MaskedConditionalVectorFieldEstimator,
    entries_in_masked_loss,
)
from sbi.utils.vector_field_utils import MaskedVectorFieldNet, VectorFieldNet


class ConditionalScoreEstimator(ConditionalVectorFieldEstimator):
    r"""Score matching for score-based generative models (e.g., denoising diffusion).
    The estimator neural network (this class) learns the score function, i.e., gradient
    of the conditional probability density with respect to the input, which can be used
    to generate samples from the target distribution by solving the SDE starting from
    the base (Gaussian) distribution.

    See [2]_ for the denoising diffusion formulation and [3]_ for the
    noise-conditional score network formulation.

    We assume the following SDE:

    .. math::
        dx = A(t) x \, dt + B(t) \, dW,

    where A(t) and B(t) are the drift and diffusion functions, respectively, and dW is
    a Wiener process. This will lead to marginal distribution of the form:

    .. math::
        p(x_t | x_0) = N(x_t; \text{mean}_t(t) \cdot x_0, \text{std}_t(t)^2),

    where mean_t(t) and std_t(t) are the conditional mean and standard deviation at a
    given time t, respectively. `std_fn` returns the standard deviation, so the second
    argument of N is its square.

    References
    ----------
    .. [1] Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S.,
           & Poole, B. (2020).
           "Score-based generative modeling through stochastic differential equations"
           *Advances in Neural Information Processing Systems*
           https://arxiv.org/abs/2011.13456

    .. [2] Ho, J., Jain, A., & Abbeel, P. (2020).
           "Denoising diffusion probabilistic models"
           *Advances in Neural Information Processing Systems, 33, 6840-6851*
           https://arxiv.org/abs/2006.11239

    .. [3] Song, Y., & Ermon, S. (2019).
           "Generative modeling by estimating gradients of the data distribution"
           *Advances in Neural Information Processing Systems, 32*
           https://arxiv.org/abs/1907.05600

    NOTE: This will follow the "noise matching" approach, we could also train a
    "denoising" network aiming to predict the original input given the noised input. We
    can still approx. the score by Tweedie's formula, but training might be easier.
    """

    # Whether the score is defined for this estimator.
    # Required for gradient-based methods.
    SCORE_DEFINED: bool = True
    # Whether the SDE functions - score, drift and diffusion -
    #  are defined for this estimator.
    SDE_DEFINED: bool = True
    # Whether the marginals are defined for this estimator.
    # Required for iid methods.
    MARGINALS_DEFINED: bool = True

    def __init__(
        self,
        net: VectorFieldNet,
        input_shape: torch.Size,
        condition_shape: torch.Size,
        embedding_net: Optional[nn.Module] = None,
        weight_fn: Union[str, Callable] = "max_likelihood",
        beta_min: float = 0.01,
        beta_max: float = 10.0,
        mean_0: Union[Tensor, float] = 0.0,
        std_0: Union[Tensor, float] = 1.0,
        t_min: float = 1e-3,
        t_max: float = 1.0,
        compose_shift: Optional[Tensor] = None,
        compose_scale: Optional[Tensor] = None,
    ) -> None:
        r"""Score estimator class that estimates the
        conditional score function, i.e.,
        gradient of the density p(xt|x0).

        Args:
            net: Score estimator neural network with call signature: input, condition,
                and time (in [0,1])].
            input_shape: Shape of the input, i.e., the parameters.
            condition_shape: Shape of the conditioning variable.
            embedding_net: Network to embed the conditioning variable before passing it
                to the score network. If None, the identity function is used.
            weight_fn: Function to compute the weights over time. Can be one of the
                following:
                - "identity": constant weights (1.),
                - "max_likelihood": weights proportional to the diffusion function, or
                - a custom function that returns a Callable.
            mean_0: Starting mean of the target distribution.
            std_0: Starting standard deviation of the target distribution.
            t_min: Minimum time for diffusion (0 can be numerically unstable).
            t_max: Maximum time for diffusion.
            compose_shift: Shift of the boundary affine, given together with
                `compose_scale`.
            compose_scale: Scale of the boundary affine, given together with
                `compose_shift`.
        """

        # Starting mean and std of the target distribution (otherwise assumes 0,1).
        # This will be used to precondition the score network to improve training.
        if not isinstance(mean_0, Tensor):
            mean_0 = torch.tensor([mean_0])
        if not isinstance(std_0, Tensor):
            std_0 = torch.tensor([std_0])

        super().__init__(
            net,
            input_shape,
            condition_shape,
            mean_base=0.0,  # Will be updated after initialization
            std_base=1.0,  # Will be updated after initialization
            embedding_net=embedding_net,
            t_min=t_min,
            t_max=t_max,
            compose_shift=compose_shift,
            compose_scale=compose_scale,
        )

        # Min/max values for noise variance beta
        self.beta_min = beta_min
        self.beta_max = beta_max

        # Set lambdas (variance weights) function.
        self._set_weight_fn(weight_fn)
        self.register_buffer("mean_0", mean_0.clone().detach())
        self.register_buffer("std_0", std_0.clone().detach())
        self._check_compose_internal_stats_unit()

        # Now that input_shape and mean_0, std_0 is set, we can compute the proper mean
        # and std for the "base" distribution.
        # Create t on the correct device to avoid CPU/GPU mismatch
        t_tensor = torch.as_tensor([t_max], device=self.mean_0.device)
        # `clone()`: these are buffers, and `load_state_dict` cannot write into the
        # stride-0 view `broadcast_to` returns.
        self._mean_base = torch.broadcast_to(
            self.approx_marginal_mean(t_tensor), (1, *input_shape)
        ).clone()
        self._std_base = torch.broadcast_to(
            self.approx_marginal_std(t_tensor), (1, *input_shape)
        ).clone()

    def forward(self, input: Tensor, condition: Tensor, time: Tensor) -> Tensor:
        r"""Forward pass of the score estimator
        network to compute the conditional score
        at a given time.

        Args:
            input: Inputs to evaluate the score estimator on of shape
                    `(sample_dim_input, batch_dim_input, *event_shape_input)`.
            condition: Conditions of shape
                `(batch_dim_condition, *event_shape_condition)`.
            time: Time variable in [0,1] of shape
                `(batch_dim_time, *event_shape_time)`.

        Returns:
            Score (gradient of the density) at a given time, matches input shape.
        """
        # Continue with standard processing (broadcast shapes etc.)
        batch_shape_input = input.shape[: -len(self.input_shape)]
        batch_shape_cond = condition.shape[: -len(self.condition_shape)]
        batch_shape = torch.broadcast_shapes(
            batch_shape_input,
            batch_shape_cond,
        )

        # embed the conditioning variable
        condition_emb = self._embedding_net(condition)

        input = torch.broadcast_to(input, batch_shape + self.input_shape)
        condition_emb = torch.broadcast_to(
            condition_emb, batch_shape + condition_emb.shape[len(batch_shape_cond) :]
        )
        time = torch.broadcast_to(time, batch_shape)

        # Time dependent mean and std of the target distribution to z-score the input
        # and to approximate the score at the end of the diffusion.
        mean = self.approx_marginal_mean(time)
        std = self.approx_marginal_std(time)

        # As input to the neural net we want to have something that changes proportional
        # to how the scores change
        time_enc = self.std_fn(time)

        # Time dependent z-scoring! Keeps input at similar scales
        input_enc = (input - mean) / std

        # Score prediction by the network
        # NOTE: To simplify usage of external networks, we will flatten the tensors
        # batch_shape to a single batch dimension.
        input_enc = input_enc.reshape(-1, *input_enc.shape[len(batch_shape) :])
        condition_emb = condition_emb.reshape(
            -1, *condition_emb.shape[len(batch_shape) :]
        )
        time_enc = time_enc.reshape(-1)
        score_pred = self.net(input_enc, condition_emb, time_enc)
        score_pred = score_pred.reshape(*batch_shape, *score_pred.shape[1:])

        # Combine the network output with the analytic Gaussian score through the
        # preconditioning hook. Subclasses (e.g. EDMScoreEstimator) can override
        # `_precondition_score` to use different coefficients; the default reproduces
        # the behaviour of the VP, SubVP and VE estimators.
        return self._precondition_score(score_pred, input, mean, std, time)

    def _precondition_score(
        self,
        net_output: Tensor,
        input: Tensor,
        mean: Tensor,
        std: Tensor,
        time: Tensor,
    ) -> Tensor:
        r"""Combine the raw network output with the analytic Gaussian score.

        The network predicts a residual that is combined with the closed-form
        Gaussian score ``(input - mean) / std**2`` (which becomes exact as
        ``t -> t_max``) through a skip connection. The residual is scaled by
        ``mean_t_fn(t) / std_fn(t)`` so that the learned part dominates at the start
        of the diffusion and the Gaussian part dominates at the end.

        This method is the seam for alternative preconditioning schemes. Subclasses
        such as ``EDMScoreEstimator`` can override it to supply their own
        coefficients; the default implementation reproduces the behaviour of the VP,
        SubVP and VE estimators exactly.

        Args:
            net_output: Raw output of the score network.
            input: The (noised) input the score is evaluated at.
            mean: Approximate marginal mean at ``time`` (``approx_marginal_mean``).
            std: Approximate marginal standard deviation at ``time``
                (``approx_marginal_std``).
            time: Diffusion time.

        Returns:
            Preconditioned score estimate, matching the shape of ``input``.
        """
        # Approximate score becoming exact for t -> t_max, "skip connection".
        score_gaussian = (input - mean) / std**2
        # The learnable part is largely scaled at the beginning of the diffusion,
        # while the Gaussian part dominates at the end.
        scale = self.mean_t_fn(time) / self.std_fn(time)
        return -scale * net_output - score_gaussian

    def score(self, input: Tensor, condition: Tensor, t: Tensor) -> Tensor:
        """Score function of the score estimator.

        Args:
            input: variable whose distribution is estimated.
            condition: Conditioning variable.
            t: Time.

        Returns:
            Score function value.
        """
        return self(input=input, condition=condition, time=t)

    def loss(
        self,
        input: Tensor,
        condition: Tensor,
        times: Optional[Tensor] = None,
        control_variate=True,
        control_variate_threshold=0.3,
    ) -> Tensor:
        r"""Defines the denoising score matching loss (e.g., from Song et al., ICLR
        2021). A random diffusion time is sampled from [0,1], and the network is trained
        to predict the score of the true conditional distribution given the noised
        input, which is equivalent to predicting the (scaled) Gaussian noise added to
        the input.

        Args:
            input: Input variable i.e. theta.
            condition: Conditioning variable.
            times: SDE time variable in [t_min, t_max]. If None, sampled via
                train_schedule() (which may be overridden by subclasses).
            control_variate: Whether to use a control variate to reduce the variance of
                the stochastic loss estimator.
            control_variate_threshold: Threshold for the control variate. If the std
                exceeds this threshold, the control variate is not used. This is because
                the control variate assumes a Taylor expansion of the score around the
                mean, which is not valid for large std.

        Returns:
            MSE between target score and network output, scaled by the weight function.

        """
        if self.compose_enabled:
            input = self.to_z(input)

        # Sample times from the Markov chain, use batch dimension
        if times is None:
            times = self.train_schedule(input.shape[0])
        times = times.to(input.device)

        # Sample noise.
        eps = torch.randn_like(input)

        # Compute mean and standard deviation.
        mean = self.mean_fn(input, times)
        std = self.std_fn(times)

        # Get noised input, i.e., p(xt|x0).
        input_noised = mean + std * eps

        # Compute true cond. score: -(noised_input - mean) / (std**2).
        score_target = -eps / std

        # Predict score from noised input and diffusion time.
        score_pred = self.forward(input_noised, condition, times)

        # Compute weights over time.
        weights = self.weight_fn(times)

        # Mean, so that the gradient norm does not grow with the parameter dimension.
        loss = torch.mean((score_pred - score_target) ** 2.0, dim=-1)

        # For times -> 0 this loss has high variance a standard method to reduce the
        # variance is to use a control variate i.e. a term that has zero expectation but
        # is strongly correlated with our objective.
        # Such a term can be derived by performing a 0 th order taylor expansion score
        # network around the mean (https://arxiv.org/pdf/2101.03288 for details).
        # NOTE: As it is a taylor expansion it will only work well for small std.

        if control_variate:
            score_mean_pred = self.forward(mean, condition, times)
            s = torch.squeeze(std, -1)

            # Loss terms that depend on eps, reduced with the same mean as the loss.
            term1 = 2 / s * torch.mean(eps * score_mean_pred, dim=-1)
            term2 = torch.mean(eps**2, dim=-1) / s**2
            # Analytical expectation of term2: E[mean(eps**2)] = 1.
            term3 = 1.0 / s**2

            control_variate = term3 - term1 - term2

            control_variate = torch.where(
                s < control_variate_threshold, control_variate, 0.0
            )

            loss = loss + control_variate

        return weights * loss

    def approx_marginal_mean(self, times: Tensor) -> Tensor:
        r"""Approximate the marginal mean of the target distribution at a given time.

        Args:
            times: SDE time variable in [0,1].

        Returns:
            Approximate marginal mean at a given time.
        """
        return self.mean_t_fn(times) * self.mean_0

    def approx_marginal_std(self, times: Tensor) -> Tensor:
        r"""Approximate the marginal standard deviation of the target distribution at a
        given time.

        Args:
            times: SDE time variable in [0,1].

        Returns:
            Approximate marginal standard deviation at a given time.
        """
        var = self.mean_t_fn(times) ** 2 * self.std_0**2 + self.std_fn(times) ** 2
        return torch.sqrt(var)

    def mean_fn(self, x0: Tensor, times: Tensor) -> Tensor:
        r"""Mean function of the SDE, which just multiplies the specific "mean factor"
        by the original input x0, to get the mean of the noise distribution, i.e.,
        p(xt|x0) = N(xt; mean_t(t)*x0, std_t(t)).

        Args:
            x0: Initial input data.
            times: SDE time variable in [0,1].

        Returns:
            Mean of the noise distribution at a given time.
        """
        return self.mean_t_fn(times) * x0

    def std_fn(self, times: Tensor) -> Tensor:
        r"""Standard deviation function of the noise distribution at a given time,

        i.e., p(xt|x0) = N(xt; mean_t(t)*x0, std_t(t)).

        Args:
            times: SDE time variable in [0,1].

        Raises:
            NotImplementedError: This method is implemented in each individual SDE
            classes.
        """
        raise NotImplementedError

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        r"""Drift function, f(x,t), of the SDE described by dx = f(x,t)dt + g(x,t)dW.

        Args:
            input: Original data, x0.
            times: SDE time variable in [0,1].

        Raises:
            NotImplementedError: This method is implemented in each individual SDE
            classes.
        """
        raise NotImplementedError

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        r"""Diffusion function, g(x,t), of the SDE described by
                              dx = f(x,t)dt + g(x,t)dW.

        Args:
            input: Original data, x0.
            times: SDE time variable in [0,1].

        Raises:
            NotImplementedError: This method is implemented in each individual SDE
            classes.
        """
        raise NotImplementedError

    def noise_schedule(self, times: Tensor) -> Tensor:
        """
        Map time to noise magnitude (beta for VP/SubVP, sigma for VE).

        This base implementation returns a linear beta schedule suitable for
        VP/SubVP SDEs where times are expected in [0, 1]. Subclasses
        (e.g., VEScoreEstimator) override for different schedules.

        Args:
            times: SDE times in [0, 1] for VP/SubVP, or [t_min, t_max] for VE.

        Returns:
            Beta (or sigma) schedule values at the given times.
        """
        return self.beta_min + (self.beta_max - self.beta_min) * times

    def train_schedule(
        self,
        num_samples: int,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
    ) -> Tensor:
        """
        Return diffusion times for training. Samples uniformly in [t_min, t_max].

        Can be overridden by subclasses (e.g., VEScoreEstimator supports lognormal).

        Args:
            num_samples: Number of time samples (typically batch size).
            t_min: Minimum time value. Defaults to self.t_min.
            t_max: Maximum time value. Defaults to self.t_max.

        Returns:
            Tensor of random times in [t_min, t_max].
        """
        t_min = self.t_min if t_min is None else t_min
        t_max = self.t_max if t_max is None else t_max

        return (
            torch.rand(num_samples, device=self._mean_base.device) * (t_max - t_min)
            + t_min
        )

    def solve_schedule(
        self,
        num_steps: int,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
    ) -> Tensor:
        """
        Return a deterministic monotonic time grid for evaluation/solving.

        Can be overridden by subclasses (e.g., VEScoreEstimator supports power_law).

        Args:
            num_steps: Number of discretization steps.
            t_min: Minimum time value. Defaults to self.t_min.
            t_max: Maximum time value. Defaults to self.t_max.

        Returns:
            Tensor of shape (num_steps,) with times from t_max to t_min.
        """
        t_min = self.t_min if t_min is None else t_min
        t_max = self.t_max if t_max is None else t_max

        return torch.linspace(t_max, t_min, num_steps, device=self._mean_base.device)

    def _set_weight_fn(self, weight_fn: Union[str, Callable]):
        """Set the weight function.

        Args:
            weight_fn: Function to compute the weights over time. Can be one of the
            following:
                - "identity": constant weights (1.),
                - "max_likelihood": weights proportional to the diffusion function, or
                - a custom function that returns a Callable.
        """
        if weight_fn == "identity":
            self.weight_fn = self._identity_weight_fn
        elif weight_fn == "max_likelihood":
            self.weight_fn = self._max_likelihood_weight_fn
        elif weight_fn == "variance":
            self.weight_fn = self._variance_weight_fn
        elif callable(weight_fn):
            self.weight_fn = weight_fn
        else:
            raise ValueError(f"Weight function {weight_fn} not recognized.")

    def _identity_weight_fn(self, times):
        """Return ones for any time t."""
        return 1

    def _max_likelihood_weight_fn(self, times):
        """Return weights proportional to the diffusion function."""
        return self.diffusion_fn(torch.ones((1,), device=times.device), times) ** 2

    def _variance_weight_fn(self, times):
        """Return weights as the variance."""
        return self.std_fn(times).reshape(times.shape) ** 2

    def ode_fn(self, input: Tensor, condition: Tensor, times: Tensor) -> Tensor:
        """ODE flow function of the score estimator.

        For reference, see Equation 13 in [1]_.

        Args:
            input: variable whose distribution is estimated.
            condition: Conditioning variable.
            times: Time.

        Returns:
            ODE flow function value at a given time.
        """
        score = self.score(input=input, condition=condition, t=times)
        f = self.drift_fn(input, times)
        g = self.diffusion_fn(input, times)
        v = f - 0.5 * g**2 * score
        return v


class MaskedConditionalScoreEstimator(MaskedConditionalVectorFieldEstimator):
    r"""Score matching for score-based generative models (e.g., denoising diffusion).
    The estimator neural network (this class) learns the score function, i.e., gradient
    of the conditional probability density with respect to the input, which can be used
    to generate samples from the target distribution by solving the SDE starting from
    the base (Gaussian) distribution.

    We assume the following SDE:
                        dx = A(t)xdt + B(t)dW,
    where A(t) and B(t) are the drift and diffusion functions, respectively, and dW is
    a Wiener process. This will lead to marginal distribution of the form:
                        p(xt|x0) = N(xt; mean_t(t)*x0, std_t(t)),
    where mean_t(t) and std_t(t) are the conditional mean and standard deviation at a
    given time t, respectively.

    References
    ----------
    .. [1] Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S.,
           & Poole, B. (2020).
           "Score-based generative modeling through stochastic differential equations"
           *Advances in Neural Information Processing Systems*
           https://arxiv.org/abs/2011.13456

    .. [2] Ho, J., Jain, A., & Abbeel, P. (2020).
           "Denoising diffusion probabilistic models"
           *Advances in Neural Information Processing Systems, 33, 6840-6851*
           https://arxiv.org/abs/2006.11239

    .. [3] Song, Y., & Ermon, S. (2019).
           "Generative modeling by estimating gradients of the data distribution"
           *Advances in Neural Information Processing Systems, 32*
           https://arxiv.org/abs/1907.05600

    NOTE: This will follow the "noise matching" approach, we could also train a
    "denoising" network aiming to predict the original input given the noised input. We
    can still approx. the score by Tweedie's formula, but training might be easier.
    """

    # Whether the score is defined for this estimator.
    # Required for gradient-based methods.
    SCORE_DEFINED: bool = True
    # Whether the SDE functions - score, drift and diffusion -
    #  are defined for this estimator.
    SDE_DEFINED: bool = True
    # Whether the marginals are defined for this estimator.
    # Required for iid methods.
    MARGINALS_DEFINED: bool = True

    def __init__(
        self,
        net: Union[MaskedVectorFieldNet, nn.Module],
        input_shape: torch.Size,
        embedding_net: Optional[nn.Module] = None,
        weight_fn: Union[str, Callable] = "max_likelihood",
        mean_0: Union[Tensor, float] = 0.0,
        std_0: Union[Tensor, float] = 1.0,
        t_min: float = 1e-3,
        t_max: float = 1.0,
    ) -> None:
        r"""Score estimator class that estimates the
        conditional score function, i.e.,
        gradient of the density p(xt|x0).

        Args:
            net: Score estimator neural network with call signature: input, condition,
                and time (in [0,1])].
            input_shape: Shape of the input.
            embedding_net: Network to embed the conditioning variable before passing it
                to the score network.
            weight_fn: Function to compute the weights over time. Can be one of the
                following:
                - "identity": constant weights (1.),
                - "max_likelihood": weights proportional to the diffusion function, or
                - a custom function that returns a Callable.
            mean_0: Starting mean of the target distribution.
            std_0: Starting standard deviation of the target distribution.
            t_min: Minimum time for diffusion (0 can be numerically unstable).
            t_max: Maximum time for diffusion.
        """
        if not isinstance(mean_0, Tensor):
            mean_0 = torch.tensor([mean_0])
        if not isinstance(std_0, Tensor):
            std_0 = torch.tensor([std_0])
        super().__init__(
            net,
            input_shape,
            mean_base=0.0,  # Will be updated after initialization
            std_base=1.0,  # Will be updated after initialization
            embedding_net=embedding_net,
            t_min=t_min,
            t_max=t_max,
        )

        # Set lambdas (variance weights) function.
        self._set_weight_fn(weight_fn)
        self.register_buffer("mean_0", mean_0.clone().detach())
        self.register_buffer("std_0", std_0.clone().detach())

        # We estimate the mean and std of the source distribution at time t_max.
        t_tensor = torch.as_tensor([t_max], device=self.mean_0.device)
        mean_t = self.approx_marginal_mean(t_tensor)
        std_t = self.approx_marginal_std(t_tensor)
        # `broadcast_to` returns a view with shared storage. Clone so these buffers are
        # writable (e.g. when restoring checkpoints via `load_state_dict`).
        mean_t = torch.broadcast_to(mean_t, (1, *input_shape)).clone()
        std_t = torch.broadcast_to(std_t, (1, *input_shape)).clone()

        # Update the base distribution parameters
        self._mean_base = mean_t
        self._std_base = std_t

    @property
    def embedding_net(self):
        r"""Return the embedding network."""
        return self._embedding_net

    def forward(
        self,
        input: Tensor,
        time: Tensor,
        condition_mask: Tensor,
        edge_mask: Optional[Tensor],
    ) -> Tensor:
        r"""Forward pass of the score estimator
        network to compute the conditional score
        at a given time.

        Args:
            input: Original data, x0.
            time: SDE time variable in [t_min, t_max].
            condition_masks: A boolean mask indicating the role of each node.

                - `True` (or `1`): The node at this position is observed and its

                features will be used for conditioning.
                - `False` (or `0`): The node at this position is latent and its
                parameters are subject to inference.
            edge_masks: A boolean mask defining the adjacency matrix of the directed
                acyclic graph (DAG) representing dependencies among nodes.

                - `True` (or `1`): variable `i` depends on variable `j`, i.e., node `i`
                  attends to node `j` (`edge_mask[i, j]`). For a DAG edge `j -> i`,
                  set `edge_mask[i, j] = True`. Self-edges are always added.
                - `False` (or `0`): No edge exists between these nodes.

        Returns:
            Score (gradient of the density) at a given time, matches input shape.
        """

        # Compute time-dependent mean and std for z-scoring
        # Handle scalar time (ndim=0) by unsqueezing to [1] for broadcasting
        if time.ndim == 0:
            time = time.unsqueeze(0)
        mean = self.approx_marginal_mean(time)  # [B, 1, F] or broadcastable
        std = self.approx_marginal_std(time)  # [B, 1, F] or broadcastable

        # Ensure mean and std are broadcastable to input shape
        while mean.dim() < input.dim():
            mean = mean.unsqueeze(-1)
        while std.dim() < input.dim():
            std = std.unsqueeze(-1)

        # Z-score the input: latent entries with the marginal statistics at time t,
        # observed (clean, never noised) entries with the data statistics.
        input_enc = (input - mean) / std
        is_observed = condition_mask.bool()
        if is_observed.dim() == 1:  # [T] -> [1, T]
            is_observed = is_observed.unsqueeze(0)
        if input.dim() == 3:  # [B, T] -> [B, T, 1] for inputs with features
            is_observed = is_observed.unsqueeze(-1)
        input_enc = torch.where(
            is_observed, (input - self.mean_0) / self.std_0, input_enc
        )

        # "Skip connection" Gaussian score
        score_gaussian = (input - mean) / (std**2)

        # Model prediction
        score_pred = self.net(input_enc, time, condition_mask, edge_mask)  # [B, T, F]

        # Output pre-conditioned score (same scaling as in reference)
        scale = self.mean_t_fn(time) / self.std_fn(time)

        # Ensure scale is broadcastable to [B, T, F]
        while scale.dim() < input.dim():
            scale = scale.unsqueeze(-1)

        output_score = -scale * score_pred - score_gaussian

        return output_score

    def score(
        self,
        input: Tensor,
        t: Tensor,
        condition_mask: Tensor,
        edge_mask: Optional[Tensor],
    ) -> Tensor:
        r"""Score function of the score estimator.

        Args:
            input: Original data, x0.
            t: SDE time variable in [t_min, t_max].
            condition_mask: A boolean mask indicating the role of each variable.
                Expected shape: `(batch_size, num_variables)`.

                - `True` (or `1`): The variable at this position is observed and its

                features will be used for conditioning.
                - `False` (or `0`): The variable at this position is latent and its
                features are subject to inference.
            edge_mask: A boolean mask defining the adjacency matrix of the directed
                acyclic graph (DAG) representing dependencies among variables.
                Expected shape: `(batch_size, num_variables, num_variables)`.

                - `True` (or `1`): variable `i` depends on variable `j`, i.e., node `i`
                  attends to node `j` (`edge_mask[i, j]`). For a DAG edge `j -> i`,
                  set `edge_mask[i, j] = True`. Self-edges are always added.
                - `False` (or `0`): No edge exists between these variables.
                - if None, it will be equivalent to a full attention (i.e., full ones)

                mask, we suggest you to use None instead of ones
                to save memory resources

        Returns:
            Score function value.
        """
        return self(
            input=input, time=t, condition_mask=condition_mask, edge_mask=edge_mask
        )

    def loss(
        self,
        input: Tensor,
        condition_mask: Tensor,
        edge_mask: Optional[Tensor],
        times: Optional[Tensor] = None,
        control_variate: bool = True,
        control_variate_threshold: float = 0.3,
        rebalance_loss: bool = True,
        loss_mask: Optional[Tensor] = None,
    ) -> Tensor:
        r"""Defines the denoising score matching loss (e.g., from Song et al., ICLR
        2021). A random diffusion time is sampled from [0,1], and the network is trained
        to predict thescore of the true conditional distribution given the noised input,
        which is equivalent to predicting the (scaled) Gaussian noise added to the
        input.

        Args:
            input: Original data
                Shape: [B, T, F]
            times: SDE time variable in [t_min, t_max]. Uniformly sampled if None.
            condition_mask: A boolean mask indicating the role of each variable.
                Expected shape: `(batch_size, num_variables)`.

                - `True` (or `1`): The variable at this position is observed and its

                features will be used for conditioning.
                - `False` (or `0`): The variable at this position is latent and its
                features are subject to inference.
            edge_mask: A boolean mask defining the adjacency matrix of the directed
                acyclic graph (DAG) representing dependencies among variables.
                Expected shape: `(batch_size, num_variables, num_variables)`.

                - `True` (or `1`): variable `i` depends on variable `j`, i.e., node `i`
                  attends to node `j` (`edge_mask[i, j]`). For a DAG edge `j -> i`,
                  set `edge_mask[i, j] = True`. Self-edges are always added.
                - `False` (or `0`): No edge exists between these variables.
                - if None, it will be equivalent to a full attention (i.e., full ones)

                mask, we suggest you to use None instead of ones
                to save memory resources
            control_variate: Whether to use a control variate to reduce the variance of
                the stochastic loss estimator.
            control_variate_threshold: Threshold for the control variate. If the std
                exceeds this threshold, the control variate is not used. This is because
                the control variate assumes a Taylor expansion of the score around the
                mean, which is not valid for large std.
            rebalance_loss: If True, the loss for each batch item is divided by the
                number of latent (unobserved) entries in that item (nodes times
                features). This is useful when the number of latent variables varies
                across the batch, as it prevents items with more latent variables
                from dominating the loss.
            loss_mask: Optional boolean mask of the shape of `input` (or
                `(batch_size, num_variables)`); entries that are `False` (e.g.,
                missing values) are excluded from the loss. If None, all latent
                entries count.

        Returns:
            MSE between target score and network output, scaled by the weight function.

        """
        input_shape = input.shape
        B = input_shape[0]  # Batch size
        T = input_shape[1]  # Variables (nodes)

        # Sample times if not provided
        if times is None:
            times = self.train_schedule(B)

        # Sample noise
        eps = torch.randn_like(input)  # [B, T, F]

        # Compute mean and std for the SDE
        mean_t = self.mean_fn(input, times)  # [B, T, F]
        while mean_t.dim() < input.dim():
            mean_t = mean_t.unsqueeze(-1)
        std_t = self.std_fn(times)  # [B, 1, 1] or [B, 1] or [B]
        while std_t.dim() < input.dim():
            std_t = std_t.unsqueeze(-1)
        std_t = std_t.expand_as(input)  # [B, T, F]

        # Get noised input
        input_noised = mean_t + std_t * eps  # [B, T, F]

        # True score
        score_target = -eps / std_t

        condition_mask = condition_mask.bool()
        # Ensure condition_mask is broadcastable to input shape
        # input: [B, T] or [B, T, F]
        # condition_mask: [T] or [B, T]
        # We want to broadcast condition_mask to [B, T] for masking

        # Always ensure condition_mask is [B, T]
        if condition_mask.dim() == 1:
            # [T] -> [B, T]
            condition_mask_broadcast = condition_mask.unsqueeze(0).expand(B, T)
        elif condition_mask.dim() == 2:
            # [B, T]
            condition_mask_broadcast = condition_mask
        else:
            raise ValueError(
                f"condition_mask has incorrect dimensions: {condition_mask.shape} "
                f"condition_mask should have shape [T] or [B, T], where T is "
                f"the number of nodes and B is the batch size."
            )

        # Now broadcast to input shape
        if input.dim() == 2:
            # [B, T]
            pass
        elif input.dim() == 3:
            # [B, T, F]
            condition_mask_broadcast = condition_mask_broadcast.unsqueeze(-1).expand_as(
                input
            )
        else:
            raise ValueError(
                f"input has incorrect dimensions: {input.shape} "
                f"input should have shape [B, T] or [B, T, F]"
            )

        # Where mask is True (observed), use input; else use input_noised
        input_noised = torch.where(condition_mask_broadcast, input, input_noised)

        if edge_mask is not None:
            edge_mask = edge_mask.bool()
            # A [T, T] mask is shared by the whole batch and passed on as is; the
            # network broadcasts it. A [B, T, T] mask holds one mask per sample.
            if edge_mask.dim() not in (2, 3):
                raise ValueError(
                    f"edge_mask has incorrect dimensions: {edge_mask.shape}"
                    f"edge_mask should have shape [T, T] or [B, T, T], where T is "
                    f"the number of nodes and B is the batch size."
                )

        # Model prediction
        score_pred = self.forward(
            input_noised,  # [B, T, F]
            times,  # [B,]
            condition_mask,  # [B, T]
            edge_mask,  # [T, T] or [B, T, T]
        )  # [B, T, F]

        # Compute MSE loss over the latent entries that are valid
        in_loss = entries_in_masked_loss(condition_mask_broadcast, loss_mask)
        loss = (score_pred - score_target) ** 2.0
        loss = torch.where(in_loss, loss, torch.zeros_like(loss))

        # Since sbi expects loss-per-batch, I sum on both T and F
        if loss.dim() == 3:
            loss = loss.sum(dim=(-2, -1), keepdim=True)  # [B, 1, 1]
        elif loss.dim() == 2:
            loss = loss.sum(dim=-1, keepdim=True)  # [B, 1]
        else:
            raise ValueError(f"Unexpected loss shape: {loss.shape}")

        # For times -> 0 this loss has high variance; a standard method to reduce the
        # variance is to use a control variate, i.e., a term that has zero expectation
        # but is strongly correlated with our objective.
        # Such a term can be derived by performing a 0th order Taylor expansion of the
        # score network around the mean
        # (see https://arxiv.org/pdf/2101.03288 for details).
        # NOTE: As it is a Taylor expansion, it will only work well for small std.

        if control_variate:
            # Compute the score at the noise-free network input (eps = 0): latent
            # entries at their mean, observed entries at their clean values, exactly
            # as in `input_noised` above.
            input_mean = torch.where(condition_mask_broadcast, input, mean_t)
            score_mean_pred = self.forward(
                input_mean, times, condition_mask, edge_mask
            )  # [B, T, F]

            # Control variate terms, computed element-wise and only for unobserved
            # (latent) entries. Summing them over all entries below matches the
            # per-entry reduction of the MSE above, for both [B, T] and [B, T, F]
            # inputs. (Reducing over the last dim first and broadcasting back would
            # count each term T times for [B, T] inputs and inflate the variance.)
            # Same entries as the MSE: an entry without an MSE term would only add
            # variance.
            mask_f = in_loss  # [B, T] or [B, T, F]

            # term 1: 2/s * eps * score_mean_pred
            term1 = 2 / std_t * eps * score_mean_pred
            # term 2: eps^2 / s^2
            term2 = eps**2 / std_t**2
            # term 3: analytical expectation of term 2, E[eps^2 / s^2] = 1 / s^2
            term3 = 1.0 / std_t**2

            control_variate_term = (term3 - term1 - term2) * mask_f

            # Only apply control variate where std is small
            control_variate_term = torch.where(
                std_t < control_variate_threshold,
                control_variate_term,
                torch.zeros_like(control_variate_term),
            )

            # Sum over T and F to match loss shape [B, 1, 1]
            if control_variate_term.dim() == 3:
                control_variate_term = control_variate_term.sum(
                    dim=(-2, -1), keepdim=True
                )
            else:
                control_variate_term = control_variate_term.sum(dim=-1, keepdim=True)

            # Add to loss
            loss = loss + control_variate_term  # [B, 1, 1]

        if rebalance_loss:
            # Number of entries (nodes times features) in the loss, per batch item
            num_elements = in_loss.flatten(1).sum(-1).clamp(min=1)
            loss = loss / num_elements.view(-1, *([1] * (loss.dim() - 1)))

        # Compute weights
        weights = self.weight_fn(times)
        if not isinstance(weights, torch.Tensor):
            weights = torch.tensor(weights, device=input.device, dtype=loss.dtype)

        # Ensure weights are broadcastable to [B, 1, 1]
        while weights.dim() < loss.dim():
            weights = weights.unsqueeze(-1)

        # Scale loss by weights
        loss = weights.clone().detach() * loss

        if loss.dim() == 3:
            loss = loss.squeeze(dim=(-2, -1))
        elif loss.dim() == 2:
            loss = loss.squeeze(dim=-1)
        else:
            raise ValueError(f"Unexpected loss shape: {loss.shape}")

        return loss

    def approx_marginal_mean(self, times: Tensor) -> Tensor:
        r"""Approximate the marginal mean of the target distribution at a given time.

        Args:
            times: SDE time variable in [0,1].

        Returns:
            Approximate marginal mean at a given time.
        """
        return self.mean_t_fn(times) * self.mean_0

    def approx_marginal_std(self, times: Tensor) -> Tensor:
        r"""Approximate the marginal standard deviation of the target distribution at a
        given time.

        Args:
            times: SDE time variable in [0,1].

        Returns:
            Approximate marginal standard deviation at a given time.
        """
        vars = self.mean_t_fn(times) ** 2 * self.std_0**2 + self.std_fn(times) ** 2
        return torch.sqrt(vars)

    def mean_fn(self, x0: Tensor, times: Tensor) -> Tensor:
        r"""Mean function of the SDE, which just multiplies the specific "mean factor"
        by the original input x0, to get the mean of the noise distribution, i.e.,
        p(xt|x0) = N(xt; mean_t(t)*x0, std_t(t)).

        Args:
            x0: Initial input data.
            times: SDE time variable in [0,1].

        Returns:
            Mean of the noise distribution at a given time.
        """
        return self.mean_t_fn(times) * x0

    def _set_weight_fn(self, weight_fn: Union[str, Callable]):
        r"""Set the weight function.

        Args:
            weight_fn: Function to compute the weights over time. Can be one of the
            following:
                - "identity": constant weights (1.),
                - "max_likelihood": weights proportional to the diffusion function, or
                - a custom function that returns a Callable.
        """
        if weight_fn == "identity":
            self.weight_fn = self._identity_weight_fn
        elif weight_fn == "max_likelihood":
            self.weight_fn = self._max_likelihood_weight_fn
        elif weight_fn == "variance":
            self.weight_fn = self._variance_weight_fn
        elif callable(weight_fn):
            self.weight_fn = weight_fn
        else:
            raise ValueError(f"Weight function {weight_fn} not recognized.")

    def std_fn(self, times: Tensor) -> Tensor:
        r"""Standard deviation function of the noise distribution at a given time,

        i.e., p(xt|x0) = N(xt; mean_t(t)*x0, std_t(t)).

        Args:
            times: SDE time variable in [0,1].

        Raises:
            NotImplementedError: This method is implemented in each individual SDE
            classes.
        """
        raise NotImplementedError

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        r"""Drift function, f(x,t), of the SDE described by dx = f(x,t)dt + g(x,t)dW.

        Args:
            input: Original data, x0.
            times: SDE time variable in [0,1].

        Raises:
            NotImplementedError: This method is implemented in each individual SDE
            classes.
        """
        raise NotImplementedError

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        r"""Diffusion function, g(x,t), of the SDE described by
                              dx = f(x,t)dt + g(x,t)dW.

        Args:
            input: Original data, x0.
            times: SDE time variable in [0,1].

        Raises:
            NotImplementedError: This method is implemented in each individual SDE
            classes.
        """
        raise NotImplementedError

    def noise_schedule(self, times: Tensor) -> Tensor:
        """
        Create a mapping from time to noise magnitude (beta/sigma) used in the SDE.

        This method acts as a fallback in case derivative classes do not
        implement it on their own. We implement here a linear beta schedule defined
        by the input `times`, which represents the normalized time steps t in [0, 1].

        Args:
            times: SDE times in [0, 1].

        Returns:
            Tensor: Generated beta schedule at a given time.

        """
        return self.beta_min + (self.beta_max - self.beta_min) * times

    def train_schedule(
        self,
        num_samples: int,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
    ) -> Tensor:
        """
        Sample diffusion times used during training.

        Can be overriden by subclasses. We implement here a uniform sampling of
        time within the range [t_min, t_max]. The `times` tensor will be put on
        the same device as the stored network.

        Args:
            num_samples: Number of samples to generate.
            t_min: The minimum time value. Defaults to self.t_min.
            t_max: The maximum time value. Defaults to self.t_max.

        Returns:
            Tensor: A tensor of time variables sampled in the range [t_min,t_max].

        """
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max

        return (
            torch.rand(num_samples, device=self._mean_base.device) * (t_max - t_min)
            + t_min
        )

    def solve_schedule(
        self,
        num_steps: int,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
    ) -> Tensor:
        """
        Time grid used to solve the reverse SDE and evaluate the loss function.

        This grid is deterministic and decreasing. We implement here a uniform time
        stepping within the range [t_max, t_min]. The `times` tensor will be put on
        the same device as the stored network.

        Args:
            num_steps: Number of time steps to generate.
            t_min: The minimum time value. Defaults to self.t_min.
            t_max: The maximum time value. Defaults to self.t_max.

        Returns:
            Tensor: A tensor of time steps within the range [t_max, t_min].

        """
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max

        times = torch.linspace(t_max, t_min, num_steps, device=self._mean_base.device)

        return times

    def _identity_weight_fn(self, times):
        """Return ones for any time t."""
        return 1

    def _max_likelihood_weight_fn(self, times):
        """Return weights proportional to the diffusion function."""
        return self.diffusion_fn(torch.ones((1,), device=times.device), times) ** 2

    def _variance_weight_fn(self, times):
        """Return weights as the variance."""
        return self.std_fn(times) ** 2

    def ode_fn(
        self,
        input: Tensor,
        times: Tensor,
        condition_mask: Tensor,
        edge_mask: Tensor,
    ) -> Tensor:
        r"""ODE flow function of the score estimator.

        For reference, see Equation 13 in [1]_.

        Args:
            input: variable whose distribution is estimated.
            times: Time.
            condition_mask: Mask indicating which nodes are observed (conditioned on)
                or latent (conditioned off).
            edge_mask: Mask for edges in the DAG, i.e., dependencies between
                variables (nodes).

        Returns:
            ODE flow function value at a given time.
        """
        score = self.score(
            input=input, t=times, condition_mask=condition_mask, edge_mask=edge_mask
        )
        f = self.drift_fn(input, times)
        g = self.diffusion_fn(input, times)
        v = f - 0.5 * g**2 * score
        return v


class VariancePreservingSDE:
    """
    Mixin for variance preserving SDE.

    Expects the child class to define:
        - self.input_shape
        - self.beta_max
        - self.beta_min
    """

    input_shape: torch.Size
    beta_max: float
    beta_min: float

    def mean_t_fn(self, times: Tensor) -> Tensor:
        """Conditional mean function for variance preserving SDEs.
        Args:
            times: SDE time variable in [0,1].

        Returns:
            Conditional mean at a given time.
        """
        phi = torch.exp(
            -0.25 * times**2.0 * (self.beta_max - self.beta_min)
            - 0.5 * times * self.beta_min
        )
        for _ in range(len(self.input_shape)):
            phi = phi.unsqueeze(-1)
        return phi

    def std_fn(self, times: Tensor) -> Tensor:
        """Standard deviation function for variance preserving SDEs.
        Args:
            times: SDE time variable in [0,1].

        Returns:
            Standard deviation at a given time.
        """
        std = -torch.expm1(
            -0.5 * times**2.0 * (self.beta_max - self.beta_min) - times * self.beta_min
        )
        for _ in range(len(self.input_shape)):
            std = std.unsqueeze(-1)
        return torch.sqrt(std)

    def noise_schedule(self, times: Tensor) -> Tensor:
        """Linear beta schedule for variance preserving SDEs."""
        return self.beta_min + (self.beta_max - self.beta_min) * times

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        """Drift function for variance preserving SDEs.

        Args:
            input: Original data, x0.
            times: SDE time variable in [0,1].

        Returns:
            Drift function at a given time.
        """
        phi = -0.5 * self.noise_schedule(times)
        while len(phi.shape) < len(input.shape):
            phi = phi.unsqueeze(-1)
        return phi * input

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        """Diffusion function for variance preserving SDEs.

        Args:
            input: Original data, x0.
            times: SDE time variable in [0,1].

        Returns:
            Drift function at a given time.
        """
        g = torch.sqrt(self.noise_schedule(times))
        while len(g.shape) < len(input.shape):
            g = g.unsqueeze(-1)
        return g


class VPScoreEstimator(ConditionalScoreEstimator, VariancePreservingSDE):
    """Class for score estimators with variance preserving SDEs (i.e., DDPM).

    The SDE defining the diffusion process is characterized by the following hyper-
    parameters.

    Args:
        beta_min: This defines the smallest noise rate (i.e. how much the input is
            "scaled" down in contrast to how much noise is added) in the subVPSDE.
            Ideally, this would be 0, but score matching losses as employed in most
            diffusion models can become unstable if beta_min is zero. A small positive
            value is chosen to stabilize training (the smaller, the closer to an ODE;
            the larger, the easier to train but the noisier the resulting samples).
        beta_max: This defines the largest noise rate in the variance-preserving SDE.
            It sets the maximum variance introduced by the diffusion process; when
            integrated over [0, T], the marginal distribution at time T should
            approximate N(0, I).

    NOTE: Together with t_min and t_max they ultimately define the loss function.
        Changing these might also require changing t_min and t_max to find a good
        tradeoff between bias and variance.
    """

    def __init__(
        self,
        net: VectorFieldNet,
        input_shape: torch.Size,
        condition_shape: torch.Size,
        embedding_net: Optional[nn.Module] = None,
        weight_fn: Union[str, Callable] = "max_likelihood",
        beta_min: float = 0.01,
        beta_max: float = 10.0,
        mean_0: Union[Tensor, float] = 0.0,
        std_0: Union[Tensor, float] = 1.0,
        t_min: float = 1e-3,
        t_max: float = 1.0,
        compose_shift: Optional[Tensor] = None,
        compose_scale: Optional[Tensor] = None,
    ) -> None:
        super().__init__(
            net,
            input_shape,
            condition_shape,
            embedding_net=embedding_net,
            weight_fn=weight_fn,
            beta_min=beta_min,
            beta_max=beta_max,
            mean_0=mean_0,
            std_0=std_0,
            t_min=t_min,
            t_max=t_max,
            compose_shift=compose_shift,
            compose_scale=compose_scale,
        )

    def mean_t_fn(self, times: Tensor) -> Tensor:
        return VariancePreservingSDE.mean_t_fn(self, times)

    def std_fn(self, times: Tensor) -> Tensor:
        return VariancePreservingSDE.std_fn(self, times)

    def noise_schedule(self, times: Tensor) -> Tensor:
        return VariancePreservingSDE.noise_schedule(self, times)

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return VariancePreservingSDE.drift_fn(self, input, times)

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return VariancePreservingSDE.diffusion_fn(self, input, times)


class MaskedVPScoreEstimator(MaskedConditionalScoreEstimator, VariancePreservingSDE):
    """Class for score estimators with variance preserving SDEs (i.e., DDPM)."""

    def __init__(
        self,
        net: VectorFieldNet,
        input_shape: torch.Size,
        embedding_net: Optional[nn.Module] = None,
        weight_fn: Union[str, Callable] = "max_likelihood",
        beta_min: float = 0.01,
        beta_max: float = 10.0,
        mean_0: Union[Tensor, float] = 0.0,
        std_0: Union[Tensor, float] = 1.0,
        t_min: float = 1e-3,
        t_max: float = 1.0,
    ) -> None:
        self.beta_min = beta_min
        self.beta_max = beta_max
        super().__init__(
            net,
            input_shape,
            embedding_net=embedding_net,
            weight_fn=weight_fn,
            mean_0=mean_0,
            std_0=std_0,
            t_min=t_min,
            t_max=t_max,
        )

    def mean_t_fn(self, times: Tensor) -> Tensor:
        return VariancePreservingSDE.mean_t_fn(self, times)

    def std_fn(self, times: Tensor) -> Tensor:
        return VariancePreservingSDE.std_fn(self, times)

    def noise_schedule(self, times: Tensor) -> Tensor:
        return VariancePreservingSDE.noise_schedule(self, times)

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return VariancePreservingSDE.drift_fn(self, input, times)

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return VariancePreservingSDE.diffusion_fn(self, input, times)


class SubVariancePreservingSDE:
    """
    Mixin for sub variance preserving SDE.

    Expects the child class to define:
        - self.input_shape
        - self.beta_max
        - self.beta_min
    """

    input_shape: torch.Size
    beta_max: float
    beta_min: float

    def mean_t_fn(self, times: Tensor) -> Tensor:
        """Conditional mean function for sub-variance preserving SDEs.
        Args:
            times: SDE time variable in [0,1].

        Returns:
            Conditional mean at a given time.
        """
        phi = torch.exp(
            -0.25 * times**2.0 * (self.beta_max - self.beta_min)
            - 0.5 * times * self.beta_min
        )
        for _ in range(len(self.input_shape)):
            phi = phi.unsqueeze(-1)
        return phi

    def std_fn(self, times: Tensor) -> Tensor:
        """Standard deviation function for variance preserving SDEs.
        Args:
            times: SDE time variable in [0,1].

        Returns:
            Standard deviation at a given time.
        """
        std = -torch.expm1(
            -0.5 * times**2.0 * (self.beta_max - self.beta_min) - times * self.beta_min
        )
        for _ in range(len(self.input_shape)):
            std = std.unsqueeze(-1)
        return std

    def noise_schedule(self, times: Tensor) -> Tensor:
        """Linear beta schedule for sub-variance preserving SDEs."""
        return self.beta_min + (self.beta_max - self.beta_min) * times

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        """Drift function for sub-variance preserving SDEs.

        Args:
            input: Original data, x0.
            times: SDE time variable in [0,1].

        Returns:
            Drift function at a given time.
        """
        phi = -0.5 * self.noise_schedule(times)

        while len(phi.shape) < len(input.shape):
            phi = phi.unsqueeze(-1)

        return phi * input

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        """Diffusion function for sub-variance preserving SDEs.

        Args:
            input: Original data, x0.
            times: SDE time variable in [0,1].

        Returns:
            Diffusion function at a given time.
        """
        g = torch.sqrt(
            torch.abs(
                self.noise_schedule(times)
                * (
                    -torch.expm1(
                        -2 * self.beta_min * times
                        - (self.beta_max - self.beta_min) * times**2
                    )
                )
            )
        )

        while len(g.shape) < len(input.shape):
            g = g.unsqueeze(-1)

        return g


class SubVPScoreEstimator(ConditionalScoreEstimator, SubVariancePreservingSDE):
    """Class for score estimators with sub-variance preserving SDEs.

    The SDE defining the diffusion process is characterized by the following hyper-
    parameters.

    Args:
        beta_min: This defines the smallest noise rate (i.e. how much the input is
            "scaled" down in contrast to how much noise is added) in the subVPSDE.
            Ideally, this would be 0, but score matching losses as employed in most
            diffusion models can become unstable if beta_min is zero. A small positive
            value is chosen to stabilize training (the smaller, the closer to an ODE;
            the larger, the easier to train but the noisier the resulting samples).
        beta_max: This defines the largest noise rate in the variance-preserving SDE.
            It sets the maximum variance introduced by the diffusion process; when
            integrated over [0, T], the marginal distribution at time T should
            approximate N(0, I).

    NOTE: Together with t_min and t_max they ultimately define the loss function.
        Changing these might also require changing t_min and t_max to find a good
        tradeoff between bias and variance.
    """

    def __init__(
        self,
        net: VectorFieldNet,
        input_shape: torch.Size,
        condition_shape: torch.Size,
        embedding_net: Optional[nn.Module] = None,
        weight_fn: Union[str, Callable] = "max_likelihood",
        beta_min: float = 0.01,
        beta_max: float = 10.0,
        mean_0: float = 0.0,
        std_0: float = 1.0,
        t_min: float = 1e-2,
        t_max: float = 1.0,
        compose_shift: Optional[Tensor] = None,
        compose_scale: Optional[Tensor] = None,
    ) -> None:
        super().__init__(
            net,
            input_shape,
            condition_shape,
            embedding_net=embedding_net,
            weight_fn=weight_fn,
            beta_min=beta_min,
            beta_max=beta_max,
            mean_0=mean_0,
            std_0=std_0,
            t_min=t_min,
            t_max=t_max,
            compose_shift=compose_shift,
            compose_scale=compose_scale,
        )

    def mean_t_fn(self, times: Tensor) -> Tensor:
        return SubVariancePreservingSDE.mean_t_fn(self, times)

    def std_fn(self, times: Tensor) -> Tensor:
        return SubVariancePreservingSDE.std_fn(self, times)

    def noise_schedule(self, times: Tensor) -> Tensor:
        return SubVariancePreservingSDE.noise_schedule(self, times)

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return SubVariancePreservingSDE.drift_fn(self, input, times)

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return SubVariancePreservingSDE.diffusion_fn(self, input, times)


class MaskedSubVPScoreEstimator(
    MaskedConditionalScoreEstimator, SubVariancePreservingSDE
):
    """Class for score estimators with sub-variance preserving SDEs."""

    def __init__(
        self,
        net: VectorFieldNet,
        input_shape: torch.Size,
        embedding_net: Optional[nn.Module] = None,
        weight_fn: Union[str, Callable] = "max_likelihood",
        beta_min: float = 0.01,
        beta_max: float = 10.0,
        mean_0: float = 0.0,
        std_0: float = 1.0,
        t_min: float = 1e-2,
        t_max: float = 1.0,
    ) -> None:
        self.beta_min = beta_min
        self.beta_max = beta_max
        super().__init__(
            net,
            input_shape,
            embedding_net=embedding_net,
            weight_fn=weight_fn,
            mean_0=mean_0,
            std_0=std_0,
            t_min=t_min,
            t_max=t_max,
        )

    def mean_t_fn(self, times: Tensor) -> Tensor:
        return SubVariancePreservingSDE.mean_t_fn(self, times)

    def std_fn(self, times: Tensor) -> Tensor:
        return SubVariancePreservingSDE.std_fn(self, times)

    def noise_schedule(self, times: Tensor) -> Tensor:
        return SubVariancePreservingSDE.noise_schedule(self, times)

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return SubVariancePreservingSDE.drift_fn(self, input, times)

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return SubVariancePreservingSDE.diffusion_fn(self, input, times)


class VarianceExplodingSDE:
    """
    Mixin for variance exploding SDE.

    Expects the child class to define:
        - self.input_shape
        - self.sigma_min
        - self.sigma_max
    """

    # Expected attributes at child
    input_shape: torch.Size
    sigma_max: float
    sigma_min: float

    def mean_t_fn(self, times: Tensor) -> Tensor:
        """Conditional mean function for variance exploding SDEs, which is always 1.

        Args:
            times: SDE time variable in [0,1].

        Returns:
            Conditional mean at a given time.
        """
        phi = torch.ones_like(times, device=times.device)
        for _ in range(len(self.input_shape)):
            phi = phi.unsqueeze(-1)
        return phi

    def std_fn(self, times: Tensor) -> Tensor:
        """Standard deviation function for variance exploding SDEs.

        Args:
            times: SDE time variable in [0,1].

        Returns:
            Standard deviation at a given time.
        """
        std = self.sigma_min * (self.sigma_max / self.sigma_min) ** times
        for _ in range(len(self.input_shape)):
            std = std.unsqueeze(-1)
        return std

    def noise_schedule(self, times: Tensor) -> Tensor:
        """Noise schedule used in the SDE drift and diffusion coefficients.
        Note that for VE, this method returns the same as std_fn().

        Args:
            times: SDE time variable in [0,1].

        Returns:
            Noise magnitude (sigma) at a given time.
        """
        std = self.sigma_min * (self.sigma_max / self.sigma_min) ** times
        return std

    def _sigma_schedule(self, times: Tensor) -> Tensor:
        """Backward-compatible alias for VE noise schedule."""
        return self.noise_schedule(times)

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        """Drift function for variance exploding SDEs.

        Args:
            input: Original data, x0.
            times: SDE time variable in [0,1].

        Returns:
            Drift function at a given time.
        """
        return torch.tensor([0.0], device=input.device)

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        """Diffusion function for variance exploding SDEs.

        Args:
            input: Original data, x0.
            times: SDE time variable in [0,1].

        Returns:
            Diffusion function at a given time.
        """
        sigma_scale = self.sigma_max / self.sigma_min
        sigmas = self.noise_schedule(times)
        g = sigmas * math.sqrt((2 * math.log(sigma_scale)))

        while len(g.shape) < len(input.shape):
            g = g.unsqueeze(-1)
        return g.to(input.device)


class VEScoreEstimator(ConditionalScoreEstimator, VarianceExplodingSDE):
    """Class for score estimators with variance exploding SDEs (i.e., NCSN / SMLD).

    The SDE defining the diffusion process is characterized by the following hyper-
    parameters.

    Args:
        sigma_min: Smallest noise level in the diffusion process. Ideally 0, but
            denoising score matching losses have exploding variance at 0, so a small
            positive value is used.
        sigma_max: Final standard deviation after full diffusion. Should be large
            enough that x_T ~ N(0, sigma_max) approximately.
        train_schedule: Time sampling strategy for training. "uniform" samples
            uniformly in [t_min, t_max]. "lognormal" uses log-normal sigma sampling
            per Karras et al. (2022), concentrating on intermediate noise levels.
        solve_schedule: Time discretization for ODE/SDE integration. "uniform" uses
            uniform linspace. "power_law" uses power-law spacing per Karras et al.
            (2022) Eq. 5, concentrating steps near low noise levels.
        lognormal_mean: Mean of log-normal distribution for train_schedule="lognormal".
            Default -1.2 from Karras et al. (2022).
        lognormal_std: Std of log-normal distribution for train_schedule="lognormal".
            Default 1.2 from Karras et al. (2022).
        power_law_exponent: Exponent (rho) for solve_schedule="power_law". Larger
            values concentrate more steps near low noise. Default 7 from Karras et al.

    Note:
        Together with t_min and t_max, these parameters define the loss function.
        Changing them might require adjusting t_min/t_max for optimal bias-variance
        tradeoff.

    References:
        Karras et al. (2022) "Elucidating the Design Space of Diffusion-Based
        Generative Models" https://arxiv.org/abs/2206.00364

    """

    def __init__(
        self,
        net: VectorFieldNet,
        input_shape: torch.Size,
        condition_shape: torch.Size,
        embedding_net: Optional[nn.Module] = None,
        weight_fn: Union[str, Callable] = "max_likelihood",
        sigma_min: float = 1e-4,
        sigma_max: float = 10.0,
        mean_0: float = 0.0,
        std_0: float = 1.0,
        t_min: float = 1e-3,
        t_max: float = 1.0,
        train_schedule: Literal["uniform", "lognormal"] = "uniform",
        solve_schedule: Literal["uniform", "power_law"] = "uniform",
        lognormal_mean: float = -1.2,
        lognormal_std: float = 1.2,
        power_law_exponent: float = 7.0,
        compose_shift: Optional[Tensor] = None,
        compose_scale: Optional[Tensor] = None,
    ) -> None:
        # Validate sigma bounds (required for VE SDE math and log computations).
        if sigma_min <= 0:
            raise ValueError(f"sigma_min must be positive, got {sigma_min}")
        if sigma_max <= sigma_min:
            raise ValueError(
                f"sigma_max ({sigma_max}) must be greater than sigma_min ({sigma_min})"
            )

        # Validate schedule type strings at runtime.
        valid_train_schedules = ("uniform", "lognormal")
        if train_schedule not in valid_train_schedules:
            raise ValueError(
                f"train_schedule must be one of {valid_train_schedules}, "
                f"got '{train_schedule}'"
            )
        valid_solve_schedules = ("uniform", "power_law")
        if solve_schedule not in valid_solve_schedules:
            raise ValueError(
                f"solve_schedule must be one of {valid_solve_schedules}, "
                f"got '{solve_schedule}'"
            )

        # Validate lognormal parameters (only when schedule is used).
        if train_schedule == "lognormal" and lognormal_std <= 0:
            raise ValueError(f"lognormal_std must be positive, got {lognormal_std}")

        # Validate power-law exponent (only when schedule is used).
        if solve_schedule == "power_law" and power_law_exponent <= 0:
            raise ValueError(
                f"power_law_exponent must be positive, got {power_law_exponent}"
            )

        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self._train_schedule_type = train_schedule
        self._solve_schedule_type = solve_schedule
        # Log-normal distribution parameters from Karras et al. (2022).
        self.lognormal_mean = lognormal_mean
        self.lognormal_std = lognormal_std
        # Power-law exponent controls step concentration near low noise.
        self.power_law_exponent = power_law_exponent
        super().__init__(
            net,
            input_shape,
            condition_shape,
            embedding_net=embedding_net,
            weight_fn=weight_fn,
            mean_0=mean_0,
            std_0=std_0,
            t_min=t_min,
            t_max=t_max,
            compose_shift=compose_shift,
            compose_scale=compose_scale,
        )

        self._warn_on_inappropriate_config()

    def _warn_on_inappropriate_config(self) -> None:
        """Warn at construction time if config parameters cause known issues."""
        if self._train_schedule_type == "lognormal":
            # Analytically compute the fraction of lognormal samples that will
            # be clamped to [sigma_min, sigma_max] via the normal CDF.
            log_sigma_min = math.log(self.sigma_min)
            log_sigma_max = math.log(self.sigma_max)
            z_lo = (log_sigma_min - self.lognormal_mean) / self.lognormal_std
            z_hi = (log_sigma_max - self.lognormal_mean) / self.lognormal_std
            frac_inside = 0.5 * (
                math.erf(z_hi / math.sqrt(2)) - math.erf(z_lo / math.sqrt(2))
            )
            frac_clamped = 1.0 - frac_inside
            if frac_clamped > 0.05:
                warnings.warn(
                    f"Lognormal schedule: ~{100 * frac_clamped:.1f}% of samples "
                    f"will be clamped to [{self.sigma_min}, {self.sigma_max}]. "
                    f"Consider adjusting lognormal_mean={self.lognormal_mean} or "
                    f"lognormal_std={self.lognormal_std}.",
                    UserWarning,
                    stacklevel=3,
                )

    def mean_t_fn(self, times: Tensor) -> Tensor:
        return VarianceExplodingSDE.mean_t_fn(self, times)

    def std_fn(self, times: Tensor) -> Tensor:
        return VarianceExplodingSDE.std_fn(self, times)

    def noise_schedule(self, times: Tensor) -> Tensor:
        return VarianceExplodingSDE.noise_schedule(self, times)

    def train_schedule(
        self,
        num_samples: int,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
    ) -> Tensor:
        """
        Return diffusion times for training.

        When train_schedule="uniform" (default): samples uniformly in [t_min, t_max].
        When train_schedule="lognormal": uses log-normal sigma sampling per
        Karras et al. (2022) "Elucidating the Design Space of Diffusion-Based
        Generative Models", which concentrates training on intermediate noise levels.

        Args:
            num_samples: Number of time samples (typically batch size).
            t_min: Minimum time value. Defaults to self.t_min.
            t_max: Maximum time value. Defaults to self.t_max.

        Returns:
            Tensor of times in [t_min, t_max].

        Raises:
            ValueError: If t_min >= t_max.
        """
        t_min = self.t_min if t_min is None else t_min
        t_max = self.t_max if t_max is None else t_max

        if t_min >= t_max:
            raise ValueError(f"t_min ({t_min}) must be less than t_max ({t_max}).")

        if self._train_schedule_type == "uniform":
            # Uniform sampling (same as base class)
            return (
                torch.rand(num_samples, device=self._mean_base.device) * (t_max - t_min)
                + t_min
            )

        # lognormal
        # Sample sigma from log-normal distribution
        # sigma = exp(P_mean + P_std * z) where z ~ N(0,1)
        log_sigma = self.lognormal_mean + self.lognormal_std * torch.randn(
            num_samples, device=self._mean_base.device
        )

        # Clamp in log-space BEFORE exponentiation to prevent NaN from
        # log(negative) when converting back to time. This is more numerically
        # stable than clamping sigma directly.
        log_sigma_min = math.log(self.sigma_min)
        log_sigma_max = math.log(self.sigma_max)
        log_sigma_clamped = torch.clamp(log_sigma, log_sigma_min, log_sigma_max)

        # Convert log_sigma to a unit fraction in [0, 1], then rescale to
        # [t_min, t_max] so that caller-supplied bounds are respected.
        log_ratio = log_sigma_max - log_sigma_min  # = log(sigma_max / sigma_min)
        unit = (log_sigma_clamped - log_sigma_min) / log_ratio  # in [0, 1]
        times = unit * (t_max - t_min) + t_min
        # Clamp at boundaries.
        return torch.clamp(times, t_min, t_max)

    def solve_schedule(
        self,
        num_steps: int,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
    ) -> Tensor:
        """
        Return a deterministic time grid for ODE/SDE integration.

        When solve_schedule="uniform" (default): uniform linspace from t_max to t_min.
        When solve_schedule="power_law": power-law discretization per Karras et al.
        (2022), Eq. 5, which concentrates steps near low noise levels where fine
        details are resolved.

        Args:
            num_steps: Number of discretization steps.
            t_min: Minimum time value. Defaults to self.t_min.
            t_max: Maximum time value. Defaults to self.t_max.

        Returns:
            Tensor of shape (num_steps,) with times from t_max to t_min.

        Raises:
            ValueError: If t_min >= t_max.
        """
        t_min = self.t_min if t_min is None else t_min
        t_max = self.t_max if t_max is None else t_max

        if t_min >= t_max:
            raise ValueError(f"t_min ({t_min}) must be less than t_max ({t_max}).")

        if self._solve_schedule_type == "uniform":
            # Uniform spacing (same as base class)
            return torch.linspace(
                t_max, t_min, num_steps, device=self._mean_base.device
            )

        # power_law
        # Power-law sigma schedule (Karras et al. 2022, Eq. 5):
        # σ_i = (σ_max^(1/ρ) + i/(N-1) * (σ_min^(1/ρ) - σ_max^(1/ρ)))^ρ
        rho = self.power_law_exponent
        rho_inv = 1.0 / rho

        # Compute sigma values using power-law interpolation
        steps = torch.linspace(0, 1, num_steps, device=self._mean_base.device)
        sigma_max_inv_rho = self.sigma_max**rho_inv
        sigma_min_inv_rho = self.sigma_min**rho_inv
        sigmas = (
            sigma_max_inv_rho + steps * (sigma_min_inv_rho - sigma_max_inv_rho)
        ) ** rho

        # Convert sigma to unit fraction in [0, 1], then rescale to
        # [t_min, t_max] (descending: t_max -> t_min).
        log_ratio = math.log(self.sigma_max / self.sigma_min)
        unit = torch.log(sigmas / self.sigma_min) / log_ratio  # in [0, 1]
        times = unit * (t_max - t_min) + t_min

        # Pin exact boundary values.
        times[0] = t_max
        if num_steps > 1:
            times[-1] = t_min

        return times

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return VarianceExplodingSDE.drift_fn(self, input, times)

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return VarianceExplodingSDE.diffusion_fn(self, input, times)


class MaskedVEScoreEstimator(MaskedConditionalScoreEstimator, VarianceExplodingSDE):
    def __init__(
        self,
        net: VectorFieldNet,
        input_shape: torch.Size,
        embedding_net: nn.Module = nn.Identity(),
        weight_fn: Union[str, Callable] = "max_likelihood",
        sigma_min: float = 1e-4,
        sigma_max: float = 10.0,
        mean_0: Union[Tensor, float] = 0.0,
        std_0: Union[Tensor, float] = 1.0,
        t_min: float = 1e-3,
        t_max: float = 1.0,
    ) -> None:
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        super().__init__(
            net,
            input_shape,
            embedding_net=embedding_net,
            weight_fn=weight_fn,
            mean_0=mean_0,
            std_0=std_0,
            t_min=t_min,
            t_max=t_max,
        )

    def mean_t_fn(self, times: Tensor) -> Tensor:
        return VarianceExplodingSDE.mean_t_fn(self, times)

    def std_fn(self, times: Tensor) -> Tensor:
        return VarianceExplodingSDE.std_fn(self, times)

    def noise_schedule(self, times: Tensor) -> Tensor:
        return VarianceExplodingSDE.noise_schedule(self, times)

    def _sigma_schedule(self, times: Tensor) -> Tensor:
        return VarianceExplodingSDE._sigma_schedule(self, times)

    def drift_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return VarianceExplodingSDE.drift_fn(self, input, times)

    def diffusion_fn(self, input: Tensor, times: Tensor) -> Tensor:
        return VarianceExplodingSDE.diffusion_fn(self, input, times)
