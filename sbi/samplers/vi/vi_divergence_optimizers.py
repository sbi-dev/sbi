# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Callable, Dict, List, Optional, Tuple, Type, Union

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Distribution
from torch.optim.adadelta import Adadelta
from torch.optim.adagrad import Adagrad
from torch.optim.adam import Adam
from torch.optim.adamax import Adamax
from torch.optim.adamw import AdamW
from torch.optim.asgd import ASGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    CyclicLR,
    ExponentialLR,
    LambdaLR,
    StepLR,
)
from torch.optim.rmsprop import RMSprop
from torch.optim.sgd import SGD

from sbi.neural_nets.estimators import ZukoUnconditionalFlow
from sbi.samplers.vi.vi_utils import (
    LearnableGaussian,
    TransformedZukoFlow,
    detach_and_deepcopy,
    filter_kwargs_for_func,
)
from sbi.sbi_types import Array
from sbi.utils.sbiutils import has_prior_restriction
from sbi.utils.torchutils import set_validate_args
from sbi.utils.user_input_checks import check_prior
from sbi.utils.user_input_checks_utils import move_distribution_to_device

# Type alias for variational distributions (Zuko-based flows and LearnableGaussian)
VariationalDistribution = Union[
    ZukoUnconditionalFlow,
    TransformedZukoFlow,
    LearnableGaussian,
]

_VI_method = {}


def raise_if_outside_support(
    log_potential: Tensor, vi_method: str, prior: Optional[Distribution]
) -> None:
    """Raise if a VI particle has zero target density under a `RestrictedPrior`.

    Without a restriction, such a particle comes from a link that rounds onto the
    support's boundary, and the step is rolled back instead.
    """
    if has_prior_restriction(prior) and torch.isneginf(log_potential).any():
        raise ValueError(
            f"VI with {vi_method} drew a parameter where the potential is -inf, for "
            "example outside the restriction of the `RestrictedPrior`. q has mass "
            f"there, so {vi_method} is infinite. Use `posterior.set_vi_method()` with "
            "'IW', 'fKL' or 'alpha' (alpha < 1) and single-x `train()`, which leave "
            "out such parameters, or sample with MCMC or rejection sampling."
        )


class DivergenceOptimizer(ABC):
    """This is a wrapper round a PyTorch optimizer and scheduler, which will be used to
    learn the variational distribution. It further contains some methods to evaluate
    convergence and to recover a valid state if something went wrong.

    This class contains one abstract method `_generate_loss_function` which must be
    implemented und determines the loss function used within variational inference."""

    def __init__(
        self,
        potential_fn: 'BasePotential',  # noqa: F821 # type: ignore
        q: VariationalDistribution,
        prior: Optional[Distribution] = None,
        n_particles: int = 256,
        clip_value: float = 5.0,
        optimizer: Type[
            Union[SGD, Adam, Adadelta, RMSprop, Adagrad, Adamax, AdamW, ASGD]
        ] = Adam,
        scheduler: Type[
            Union[
                CosineAnnealingLR,
                ExponentialLR,
                CosineAnnealingWarmRestarts,
                CyclicLR,
                LambdaLR,
                StepLR,
            ]
        ] = ExponentialLR,
        eps: float = 1e-5,
        **kwargs,
    ):
        """This is a wrapper around a PyTorch optimizer which is used to minimize some
            loss for variational inference.

        Args:
            potential_fn: Potential function of the target i.e. the posterior density up
                to normalization constant.
            q: Variational distribution. Must be a Zuko-based flow
                (ZukoUnconditionalFlow, TransformedZukoFlow) or LearnableGaussian.
            prior: Prior distribution, which will be used within the warmup, if given.
                Note that this will not affect the potential_fn, so make sure to have
                the same prior within it.
            n_particles: Number of samples used to estimate gradients.
            clip_value: Norm value on which gradients are clipped.
            optimizer: Base class for a pytorch optimizer. We support one of [SGD, Adam,
                Adadelta, RMSprop, Adagrad, Adamax, AdamW, ASGD].
            scheduler: Base class for a pytorch scheduler. We support one of
                [CosineAnnealingLR, ExponentialLR, CosineAnnealingWarmRestarts,
                CyclicLR, LambdaLR, StepLR]. Note that you may have to pass additional
                arguments of the scheduling method, this can be passed within the
                keyword arguments.
            eps: This value determines the sensitivity of the convergence checks.
            kwargs: All additional arguments associated with optimizer, scheduler such
                as learning_rates, gamma-values and so on. We refer to the documentation
                of each of the supported optimizers or schedulers for details.

        """

        self.potential_fn = potential_fn
        self.q = q
        check_prior(prior)
        self.prior = prior
        self.device = potential_fn.device
        self.to(self.device)

        self.n_particles = n_particles
        self.clip_value = clip_value
        self.learning_rate = kwargs.setdefault("lr", 1e-3)
        self.retain_graph = kwargs.get("retain_graph", False)
        self._kwargs = kwargs

        if prior is not None:
            set_validate_args(self.prior, False)  # type: ignore

        # Manage modules - only add q if it's an nn.Module (not for external dists)
        from torch.nn import Module as TorchModule

        if isinstance(self.q, TorchModule):
            self.modules = nn.ModuleList([self.q])
            self.modules.train()
        else:
            # For external distributions (not nn.Module), don't use ModuleList
            self.modules = None

        # Ensure that distribution has parameters and that these are on the right device
        if not hasattr(self.q, "parameters"):
            raise ValueError(
                "The variational distribution has no parameters to optimize."
            )
        self.to(self.device)

        # Keep a state to resolve invalid values
        self.state_dict = [para.data.clone() for para in self.q.parameters()]

        # Init optimizer and scheduler with correct arguments
        opt_kwargs = filter_kwargs_for_func(optimizer.__init__, kwargs)
        kwargs.pop("lr")  # This is just because CyclicLR Scheduler ...
        scheduler_kwargs = filter_kwargs_for_func(scheduler.__init__, kwargs)

        self._optimizer = optimizer(self.q.parameters(), **opt_kwargs)
        # Its state before any step, to restore on a rollback.
        self._fresh_optimizer_state = deepcopy(self._optimizer.state_dict())
        self._scheduler = scheduler(self._optimizer, **scheduler_kwargs)
        # Loss and summary
        self.eps = eps
        self.num_step = 0
        self._num_updates = 0
        self.warm_up_was_done = False
        self.losses = torch.ones(2000)
        self.moving_average = torch.ones(2000)
        self.moving_std = torch.ones(2000)
        self.moving_slope = torch.ones(2000)

        # Hyperparameters to change adaptively
        self.HYPER_PARAMETERS = ["n_particles", "clip_value", "eps"]

    @abstractmethod
    def _loss(self, *args, **kwargs) -> Tuple[Tensor, Tensor]:
        """This should be overwritten based on the `_generate_loss_function`. And is
        the function that is evaluate to compute the loss."""
        raise NotImplementedError("Child classes implement the loss.")

    def to(self, device: str) -> None:
        """This will move all parameters to the correct device, both for likelihood and
        posterior"""

        self.device = device
        self.potential_fn.to(self.device)
        if hasattr(self.q, "to"):
            self.q.to(self.device)
        if self.prior is not None:
            self.prior = move_distribution_to_device(self.prior, self.device)

    def warm_up(self, num_steps: int, method: str = "prior") -> None:
        """This initializes q to follow the prior. This can increase training stability.

        Args:
            num_steps: Number of steps to train.
            method: Method for warmup. Only "prior" is supported.

        Raises:
            NotImplementedError: If an unsupported method is specified.

        """
        if method != "prior":
            raise NotImplementedError(
                f"Only 'prior' warmup method is supported. Got: {method}"
            )
        if self.prior is None:
            raise ValueError("Prior must be provided for warmup.")

        initial_target = self.prior

        for _ in range(num_steps):
            self._optimizer.zero_grad()

            # Use sample_and_log_prob if available, otherwise use rsample + log_prob
            if hasattr(self.q, "sample_and_log_prob"):
                samples, logq = self.q.sample_and_log_prob(torch.Size((32,)))
            else:
                # Fallback for external distributions without sample_and_log_prob
                samples = self.q.rsample(torch.Size((32,)))
                logq = self.q.log_prob(samples)

            logp = initial_target.log_prob(samples)
            loss = -torch.mean(logp - logq)

            loss.backward(retain_graph=self.retain_graph)
            self._optimizer.step()

        # Adam's moments from the warm-up loss would scale the first steps of the
        # actual loss, which can have much smaller gradients.
        self._reset_optimizer_state()
        # Denote that warmup was already done
        self.warm_up_was_done = True

    def update_state(self) -> None:
        """This updates the current state."""
        for state_para, para in zip(self.state_dict, self.q.parameters(), strict=False):
            if torch.isfinite(para).all():
                state_para.data = para.data.clone()
            else:
                nn.init.uniform_(para, a=-0.5, b=0.5)

    def resolve_state(self, warm_up_rounds: int = 100) -> None:
        """In case the parameters become nan, this method will try to fix the current
        state

        Args:
            warm_up_rounds: Number of warm_up_round one should do after failure.
        """
        for state_para, para in zip(self.state_dict, self.q.parameters(), strict=False):
            para.data = state_para.data.clone().to(para.device)
        self._reset_optimizer_state()
        if self.prior is not None:
            self.warm_up(warm_up_rounds)

    def _reset_optimizer_state(self) -> None:
        """Restores the optimizer's state from before any step, with its settings."""
        # A copy, as the optimizer updates it in place (Adagrad builds one in its
        # constructor). The live parameter groups stay, with a scheduler's settings.
        param_groups = self._optimizer.param_groups
        optimizer_state = deepcopy(self._fresh_optimizer_state)
        optimizer_state["param_groups"] = self._optimizer.state_dict()["param_groups"]
        self._optimizer.load_state_dict(optimizer_state)
        self._optimizer.param_groups = param_groups

    def loss(self, x_o: Tensor) -> Tuple[Tensor, Tensor]:
        """Computes the loss function which is optimized.
        Args:
            x_o: Observed data as input.

        Returns:
            surrogated_loss : The loss that will be differentiated, hence this must be
                differentiable by PyTorch
            loss : This loss will be displayed and used to determine convergence. This
                should not  be differentiable.
        """
        return self._loss(x_o)

    def step(self, x_o: Tensor) -> None:
        """Performs one gradient step

        Args:
            x_o: Observation which is used.

        """
        self._optimizer.zero_grad()
        surrogate_loss, loss = self.loss(x_o.to(self.device))
        # Gradients for q only, not for parameters of the potential.
        q_params = [
            p
            for group in self._optimizer.param_groups
            for p in group["params"]
            if p.requires_grad
        ]
        surrogate_loss.backward(retain_graph=self.retain_graph, inputs=q_params)
        grad_norm = nn.utils.clip_grad.clip_grad_norm_(
            self.q.parameters(), self.clip_value
        )
        # A finite surrogate can have nan gradients, e.g. from a potential
        # `log(density * mask)` for a particle outside the support.
        rolled_back = not (torch.isfinite(surrogate_loss) and torch.isfinite(grad_norm))
        if rolled_back:
            self.resolve_state()
            # q restarts towards the prior, so its earlier losses no longer apply.
            self._clear_loss_stats()
        else:
            self._optimizer.step()
            self.update_loss_stats(loss.cpu())
        self._scheduler.step()
        # Counted apart from num_step, which skips non-finite losses and restarts on a
        # rollback. A rolled-back q is no snapshot.
        self._num_updates += 1
        if not rolled_back and (self._num_updates % 50) == 0:
            self.update_state()

    def converged(self, considered_values: int = 50) -> bool:
        """Determines convergence based on an estimate of the slope of the loss
        function. If it is smaller than `eps` then this function will return true.

        Args:
            considered_values: Window over which we will average.

        Returns:
            bool: True if converged, else false.

        """
        if self.num_step < considered_values:
            return False
        else:
            m = self.moving_slope[
                self.num_step - considered_values : self.num_step
            ].mean()
            return abs(m).item() < self.eps

    def reset_loss_stats(self) -> None:
        """Resets the loss statistics, and restarts the snapshot schedule from the
        current q."""
        self._clear_loss_stats()
        self._num_updates = 0
        # Rebuilt, as `update` may have swapped q for one with other parameters.
        self.state_dict = [para.data.clone() for para in self.q.parameters()]

    def _clear_loss_stats(self) -> None:
        self.losses = torch.ones(2000)
        self.moving_average = torch.ones(2000)
        self.moving_std = torch.ones(2000)
        self.moving_slope = torch.ones(2000)
        self.num_step = 0

    def update_loss_stats(self, loss: Tensor, window: int = 20) -> None:
        """Updates current loss statistics of the optimizer

        A non-finite loss is left out, so it neither enters the running statistics
        nor counts towards the convergence window.

        Args:
            loss: New loss value
            window: Window size for running statistics
        """
        if not torch.isfinite(loss):
            return

        if self.num_step >= len(self.losses):
            self.losses = torch.hstack([self.losses, torch.zeros(2000)])
            self.moving_average = torch.hstack([self.moving_average, torch.zeros(2000)])
            self.moving_std = torch.hstack([self.moving_std, torch.zeros(2000)])
            self.moving_slope = torch.hstack([self.moving_slope, torch.zeros(2000)])

        if self.num_step == 0:
            self.losses[self.num_step] = loss
            self.moving_average[self.num_step] = loss
        else:
            self.losses[self.num_step] = loss
            self.moving_average[self.num_step] = (
                self.moving_average[self.num_step - 1]
                + (loss - self.losses[max(self.num_step - window, 0)]) / window
            )
            self.moving_std[self.num_step] = abs(
                self.moving_std[self.num_step - 1]
                + (loss - self.losses[max(self.num_step - window, 0)]) / window
                - self.moving_std[self.num_step - 1] / (window - 1)
            )
            self.moving_slope[self.num_step] = (
                loss - self.moving_average[max(self.num_step - window, 0)]
            ) / window

        self.num_step += 1

    def get_loss_stats(self) -> Tuple[Array, Array]:
        """Returns current loss statistics, NaN before the first finite loss."""
        if self.num_step == 0:
            nan = torch.tensor(float("nan"))
            return nan, nan
        return (
            self.moving_average[self.num_step - 1],
            self.moving_std[self.num_step - 1],
        )

    def update(self, kwargs: Dict):
        """Updates the hyperparameters and scheduler/optimizer kwargs"""
        for key, val in kwargs.items():
            if key == "retain_graph":
                self.retain_graph = val
            if key == "learning_rate":
                self.learning_rate = val
            if key in self.HYPER_PARAMETERS:
                setattr(self, key, val)

            if key == "self":
                posterior = kwargs[key]
                self.q = posterior.q
                self.potential_fn = posterior.potential_fn
                self.prior = posterior._prior

        if "self" in kwargs:
            kwargs.pop("self")

        if "optimizer" in kwargs:
            opt_type = kwargs.pop("optimizer")
        else:
            opt_type = type(self._optimizer)
        if "scheduler" in kwargs:
            sched_type = kwargs.pop("scheduler")
        else:
            sched_type = type(self._scheduler)

        kwargs["lr"] = self.learning_rate
        opt_kwargs = filter_kwargs_for_func(opt_type.__init__, kwargs)
        kwargs.pop("lr")  # This is just because CyclicLR Scheduler ...
        scheduler_kwargs = filter_kwargs_for_func(sched_type.__init__, kwargs)

        self._optimizer = opt_type(self.q.parameters(), **opt_kwargs)
        self._fresh_optimizer_state = deepcopy(self._optimizer.state_dict())
        self._scheduler = sched_type(self._optimizer, **scheduler_kwargs)


def register_VI_method(
    name: Optional[str] = None,
) -> Callable:
    """Registers a new VI method, by adding a new Divergence Optimizer class.

    Args:
        cls: Class to add
        name: Associated name
    """

    def _register(cls: "DivergenceOptimizer") -> "DivergenceOptimizer":
        cls_name = cls.__class__.__name__ if name is None else name
        if cls_name in _VI_method:
            raise ValueError(f"The VI method {cls_name} is already registered")
        else:
            _VI_method[cls_name] = cls
        return cls

    return _register


def get_VI_method(name: str):
    """Returns a specific DivergenceOptimizer using the specified VI method.

    Args:
        name: The name of the method

    Returns:
        DivergenceOptimizer: An divergence optimizer.

    """
    return _VI_method[name]


def get_default_VI_method() -> List[str]:
    return list(_VI_method.keys())


@register_VI_method(name="rKL")
class ElboOptimizer(DivergenceOptimizer):
    r"""This will learn the variational posterior by minimizing the reverse KL
    divergence between q and p i.e. $D_KL(q(\theta)||p(\theta|x_o))$, by maximizing the
    ELBO (Evidence Lower Bound).
    """

    def __init__(self, *args, stick_the_landing: bool = False, **kwargs):
        """See `DivergenceOptimizer` for all the base arguments.

        Args:
            stick_the_landing: This will reduce the variance of the estimator,especially
                near convergence. Yet for normalizing flows this adds additional cost as
                it requires to evaluate the inverse pass which often can be avoided
                through caching. See [1] for details.

        References:
            [1] Sticking the Landing: Simple, Lower-Variance Gradient Estimators for
                Variational Inference, Geoffrey Roeder, Yuhuai Wu, David Duvenaud, 2017,
                https://arxiv.org/abs/1703.09194.

        """
        super().__init__(*args, **kwargs)

        self.stick_the_landing = stick_the_landing
        self._surrogate_q = detach_and_deepcopy(self.q)

        self.eps = 1e-5
        self.HYPER_PARAMETERS += ["stick_the_landing"]

    def _loss(self, xo: Tensor) -> Tuple[Tensor, Tensor]:
        return self._compute_elbo_loss(xo)

    def _detach_log_q(self) -> bool:
        """Whether log q is evaluated with detached parameters (path gradient)."""
        return self.stick_the_landing

    def _compute_elbo_loss(self, x_o: Tensor) -> Tuple[Tensor, Tensor]:
        """Computes the ELBO"""
        elbo_particles = self.generate_elbo_particles(x_o)
        raise_if_outside_support(elbo_particles, "the reverse KL (rKL)", self.prior)
        loss = -elbo_particles.mean()
        return loss, loss.clone().detach()

    def generate_elbo_particles(
        self, x_o: Tensor, num_samples: Optional[int] = None
    ) -> Tensor:
        """Generates individual ELBO particles i.e. logp(theta, x_o) - logq(theta)."""
        if num_samples is None:
            num_samples = self.n_particles

        if self._detach_log_q():
            # Path gradient replaces log_q, so only need samples (not log_q from q).
            if hasattr(self.q, "sample_and_log_prob"):
                samples, _ = self.q.sample_and_log_prob(torch.Size((num_samples,)))
            else:
                samples = self.q.rsample(torch.Size((num_samples,)))
            self.update_surrogate_q()
            log_q = self._surrogate_q.log_prob(samples)
        elif hasattr(self.q, "sample_and_log_prob"):
            samples, log_q = self.q.sample_and_log_prob(torch.Size((num_samples,)))
        else:
            samples = self.q.rsample(torch.Size((num_samples,)))
            log_q = self.q.log_prob(samples)

        self.potential_fn = self.potential_fn.bind(x_o, x_is_iid=True)
        log_potential = self.potential_fn(samples, track_gradients=True)
        elbo = log_potential - log_q
        return elbo

    def to(self, device: str) -> None:
        """Move parameters, potential, prior and surrogate q to `device`."""
        super().to(device)
        if hasattr(self, "_surrogate_q") and hasattr(self._surrogate_q, "to"):
            self._surrogate_q.to(self.device)

    def update(self, kwargs: Dict) -> None:
        """Update hyperparameters and rebuild `_surrogate_q` if `q` changed."""
        old_q = self.q
        super().update(kwargs)
        if self.q is not old_q:
            self._surrogate_q = detach_and_deepcopy(self.q)

    def update_surrogate_q(self) -> None:
        """Updates the surrogate with new parameters."""
        for param, param_surro in zip(
            self.q.parameters(), self._surrogate_q.parameters(), strict=True
        ):
            param_surro.data = param.data
            param_surro.requires_grad = False


@register_VI_method(name="IW")
class IWElboOptimizer(ElboOptimizer):
    r"""This learns the variational posterior by minimizing the importance weighted
    ELBO, which is a tighter bound to the evidence but also promotes a support covering
    behaviour.

    NOTE: The gradient estimates of this loss lose signal-to-noise ratio as K grows,
    especially for K > n_particles. Use `dreg=True` against this; `stick_the_landing`
    alone gives a biased gradient for this objective (Tucker et al., 2018).

    NOTE: Technically this does not minimize a valid divergence between q and p, yet it
    does optimizer q as proposal for sampling importance resampling.

    References:
        Importance Weighted Autoencoders, Yuri Burda, Roger Grosse, Ruslan
        Salakhutdinov, 2016, https://arxiv.org/abs/1509.00519.
    """

    def __init__(self, *args, K: int = 8, dreg: bool = False, **kwargs):
        """See `DivergenceOptimizer` for all the base arguments.



        Args:
            K: Number of samples used within estimating a single gradient. In total
                n_particles x K samples are used.
            dreg: Doubly reparmeterized gradient estimator as proposed in [1]. It is
                based on the `stick_the_landing` already present but leads to an
                unbiased estimate on this objective in contrast.

        References:
            [1] _Doubly Reparameterized Gradient Estimators for Monte Carlo Objectives_,
                George Tucker, Dieterich Lawson, Shixiang Gu, Chris J. Maddison, 2018,
                https://arxiv.org/abs/1810.04152.


        """
        super().__init__(*args, **kwargs)
        self.K = K
        self.loss_name = "iwelbo"
        self.eps = 1e-7
        self.dreg = dreg
        self.HYPER_PARAMETERS += ["K", "dreg"]

    def _detach_log_q(self) -> bool:
        # Read on every step, so `dreg` set later through `update` takes effect.
        return self.stick_the_landing or self.dreg

    def _loss(self, x_o: Tensor) -> Tuple[Tensor, Tensor]:
        """Computes the IWELBO loss.

        Args:
            x_o: Observation

        Returns:
            surrogate_loss: Loss to differentiate.
            loss: Loss to display.

        """
        elbo_particles = self.generate_elbo_particles(x_o, self.n_particles * self.K)
        elbo_particles = elbo_particles.reshape(self.n_particles, self.K)
        weights = self.get_importance_weight(elbo_particles.clone().detach())
        # Outside the support, the weight is 0: 0 * log 0 = 0, not 0 * -inf = nan. A
        # group with every particle outside has no estimate and is left out; with no
        # group left, the loss is nan and the step rolls back.
        outside = torch.isneginf(elbo_particles.detach())
        empty = outside.all(-1, keepdim=True)
        weights = torch.where(empty, 0.0, weights)
        elbo_particles_masked = torch.where(outside, 0.0, elbo_particles)
        num_groups = (~empty).sum()
        surrogate_loss = -(weights * elbo_particles_masked).sum() / num_groups
        bounds = torch.logsumexp(elbo_particles.detach(), -1, keepdim=True)
        loss = -torch.where(empty, 0.0, bounds - np.log(self.K)).sum() / num_groups
        return surrogate_loss, loss

    def get_importance_weight(self, elbo_particles: Tensor) -> Tensor:
        """Generates importance weights in a numerically stable fashion.

        Args:
            elbo_particles: ELements contain log potential - log q.

        Returns:
            Tensor: Normalized importance weights.

        """
        logweights = elbo_particles
        normalized_weights = torch.exp(
            logweights - torch.logsumexp(logweights, -1).unsqueeze(-1)
        )
        if self.dreg:
            normalized_weights = normalized_weights**2
        return normalized_weights


@register_VI_method(name="fKL")
class ForwardKLOptimizer(DivergenceOptimizer):
    r"""This learns the variational posterior by minimizing the forward KL divergence
    i.e. $D_KL(p(\theta|x_o)|| q(\theta))$. The typically necessary samples from the
    posterior are not required by using importance sampling techniques.

    NOTE: Whereas in the rKL and IWELBO n_particles mainly reduces the variance, in this
    case it also decreases the bias. Using n_particles=1 is not useful.

    References:
        [1] _Variational Refinement for Importance Sampling Using the Forward
            Kullback-Leibler Divergence_, Ghassen Jerfel, Serena Wang, Clara Fannjiang,
            Katherine A. Heller, Yian Ma, Michael I. Jordan, 2021,
            https://arxiv.org/abs/2106.15980.
    """

    def __init__(
        self,
        *args,
        proposal: str = "q",
        weight_transform: Callable = lambda x: x,
        **kwargs,
    ):
        r"""See `DivergenceOptimizer` for base arguments.

        Args:
            proposal: The proposal used we currently support only [`q`]
            weight_transform: This is a transformation that is applied to the importance
                weight $w(\theta) = p(\theta, x_o)/q(\theta)$, scaled so that the
                largest weight of the particles is 1. For example it may be useful to
                clamp the weights by a certain rule to reduce variance.


        """
        super().__init__(*args, **kwargs)

        self.proposal = proposal
        self.weight_transform = weight_transform
        self._loss_name = "forward_kl"
        self.HYPER_PARAMETERS += ["weight_transform", "proposal"]
        self.eps = 1e-5

    def _loss(self, xo: Tensor) -> Tuple[Tensor, Tensor]:
        # Zuko flows always support reparameterized sampling via sample_and_log_prob
        return self._loss_q_proposal(xo)

    def _loss_q_proposal(self, x_o: Tensor) -> Tuple[Tensor, Tensor]:
        """This gives an importance sampling estimate of the forward KL divergence.

        Args:
            x_o: Observation.

        Returns:
            Tuple[Tensor, Tensor]: Surrogate loss to differentiate and to display.

        """
        samples = self.q.sample((self.n_particles,))
        if hasattr(self.q, "clear_cache"):
            self.q.clear_cache()
        logq = self.q.log_prob(samples)
        self.potential_fn = self.potential_fn.bind(x_o, x_is_iid=True)
        logp = self.potential_fn(samples)
        with torch.no_grad():
            logweights = logp - logq
            # Only relative weights matter; the shift keeps exp() from underflowing.
            weights = self.weight_transform((logweights - logweights.max()).exp())
            weights /= weights.sum()

        surrogate = -torch.sum(weights * logq)
        # Particles outside the support (log p = -inf) have no KL term, and a weight
        # that `weight_transform` gave them must not shrink the others.
        inside = logweights.isfinite()
        inside_weights = torch.where(inside, weights, 0.0)
        loss = (inside_weights * torch.where(inside, logweights, 0.0)).sum()
        loss = loss / inside_weights.sum()
        return surrogate, loss.detach()


@register_VI_method(name="alpha")
class RenyiDivergenceOptimizer(ElboOptimizer):
    r"""This learns the variational posterior by minimizing Rényi alpha divergences. For
    alpha=0 this is equivalent to the IWELBO with n_particles=1 and K=n_particles.
    For alpha=1 this is equivalent to the `ElboOptimizer`.

    NOTE: For alpha < 1 the divergence is more mass covering, for alpha > 1 the
    divergence is more mode seeking.

    NOTE: For small alpha, for example alpha=0.1, you may need to turn on
    stick_the_landing or dreg.

    References:
        [1] _Rényi Divergence Variational Inference_, Yingzhen Li, Richard E. Turner,
            2016,https://arxiv.org/abs/1602.02311.
    """

    def __init__(
        self,
        *args,
        alpha: float = 0.5,
        unbiased: bool = False,
        dreg: bool = False,
        **kwargs,
    ):
        """See `ElboOptimizer` for the base arguments.

        Args:
            alpha: Determines the alpha divergence to which is used. For alpha < 1 the
                divergence is more mass covering, for alpha > 1 the divergence is more
                mode seeking.
            unbiased: Deprecated since v0.28.0, removed in v0.30.0. Instead of the
                biased estimate of the bound [1], use an unbiased estimate of
                exp((1 - alpha) * bound). Its gradient is the biased one, scaled by
                (1 - alpha) times that estimate, so the step size depends on the
                potential's normalizing constant. Only for alpha < 1, without `dreg`.
            dreg: Doubly reparameterized gradient estimator [2], with the weights of
                [3] for the bound. Unlike `stick_the_landing`, its gradient is
                unbiased.

        Reference:
            [1] _Rényi Divergence Variational Inference_, Yingzhen Li, Richard E.
                Turner, 2016,https://arxiv.org/abs/1602.02311.
            [2] _Doubly Reparameterized Gradient Estimators for Monte Carlo Objectives_,
                George Tucker, Dieterich Lawson, Shixiang Gu, Chris J. Maddison, 2018,
                https://arxiv.org/abs/1810.04152.
            [3] _Alpha-divergence Variational Inference Meets Importance Weighted
                Auto-Encoders: Methodology and Asymptotics_, Kamélia Daudel, Joe
                Benton, Yuyang Shi, Arnaud Doucet, 2022,
                https://arxiv.org/abs/2210.06226.

        """
        self.alpha = alpha
        self.unbiased = unbiased
        super().__init__(*args, **kwargs)
        self.HYPER_PARAMETERS += ["alpha", "unbiased", "dreg"]
        self.eps = 1e-5
        self.dreg = dreg

    def _detach_log_q(self) -> bool:
        # Read on every step, so `dreg` set later through `update` takes effect.
        return self.stick_the_landing or self.dreg

    def _loss(self, xo: Tensor) -> Tuple[Tensor, Tensor]:
        # Zuko flows always support reparameterized sampling via sample_and_log_prob
        if not self.unbiased:
            return self.loss_alpha(xo)
        else:
            return self.loss_alpha_unbiased(xo)

    def loss_alpha_unbiased(self, x_o: Tensor) -> Tuple[Tensor, Tensor]:
        """Unbiased estimate of a surrogate RVB.

        Raises:
            ValueError: If alpha >= 1, or with `dreg=True`.
        """
        if self.alpha >= 1:
            raise ValueError(
                f"`unbiased=True` needs alpha < 1, got alpha={self.alpha}: for "
                "alpha > 1 the estimate can be infinite, for alpha = 1 constant."
            )
        if self.dreg:
            raise ValueError("`unbiased=True` does not support `dreg=True`.")
        warnings.warn(
            "`unbiased=True` is deprecated since sbi v0.28.0 and will be removed in "
            "v0.30.0: its gradient is the biased one, scaled by a factor that "
            "overflows or underflows for unnormalized potentials. Use "
            "`unbiased=False`.",
            FutureWarning,
            stacklevel=2,
        )
        elbo_particles = self.generate_elbo_particles(x_o)
        _, mean_log_weights = self.get_importance_weight(elbo_particles)
        surrogate_loss = -torch.exp(mean_log_weights)
        loss = -mean_log_weights / (1 - self.alpha)
        return surrogate_loss, loss.clone().detach()

    def loss_alpha(self, x_o: Tensor) -> Tuple[Tensor, Tensor]:
        """Rényi variational bound (RVB)."""
        elbo_particles = self.generate_elbo_particles(x_o)
        if self.alpha >= 1:
            raise_if_outside_support(
                elbo_particles, f"alpha = {self.alpha}", self.prior
            )
        weights, mean_log_weights = self.get_importance_weight(
            elbo_particles.clone().detach()
        )
        # Outside the support, the weight is 0: 0 * log 0 = 0, not 0 * -inf = nan.
        outside = (weights == 0) & torch.isneginf(elbo_particles.detach())
        elbo_particles_masked = torch.where(outside, 0.0, elbo_particles)
        surrogate_loss = -torch.sum(weights * elbo_particles_masked)
        if self.alpha == 1:  # The bound is the ELBO, where the formula gives 0 / 0.
            loss = -elbo_particles.detach().mean()
        else:
            loss = -mean_log_weights / (1 - self.alpha)
        return surrogate_loss, loss

    def get_importance_weight(self, elbo_particles: Tensor) -> Tuple[Tensor, Tensor]:
        """Computes normalized importance weights for the RVB gradients."""
        logweights = (1 - self.alpha) * elbo_particles
        mean_log_weights = torch.logsumexp(logweights, 0) - np.log(self.n_particles)
        weights = torch.softmax(logweights, 0)
        if self.dreg:
            # DReG weights of the VR bound [3].
            weights = self.alpha * weights + (1 - self.alpha) * weights**2
        return weights, mean_log_weights
