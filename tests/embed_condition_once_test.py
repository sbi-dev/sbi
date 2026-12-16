# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

"""Estimators embed the condition at its own batch size, then broadcast the embedding.

A fixed condition evaluated at many inputs (one `x_o` at many `theta`, or one `theta`
at many iid trials) must go through the embedding net once, not once per input.
"""

from typing import List

import pytest
import torch
from torch import Tensor, nn

from sbi.inference.potentials import (
    likelihood_estimator_based_potential,
    posterior_estimator_based_potential,
    ratio_estimator_based_potential,
)
from sbi.neural_nets import classifier_nn, likelihood_nn, posterior_nn
from sbi.utils import BoxUniform
from sbi.utils.sbiutils import match_theta_and_x_batch_shapes

THETA_DIM, X_DIM = 3, 4
NUM_THETA, NUM_TRIALS = 7, 5
prior = BoxUniform(-torch.ones(THETA_DIM), torch.ones(THETA_DIM))


def _mlp(in_dim: int, out_dim: int = 6) -> nn.Module:
    return nn.Sequential(nn.Linear(in_dim, 16), nn.Tanh(), nn.Linear(16, out_dim))


def _count_rows(module: nn.Module) -> List[int]:
    """Record the number of rows (vectors) embedded by every call to `module`."""
    rows = []

    def hook(_module, args, _output):
        rows.append(args[0].numel() // args[0].shape[-1])

    module.register_forward_hook(hook)
    return rows


def _mixed_x(num: int) -> Tensor:
    """Data with one continuous (positive) and one binary column."""
    return torch.cat([torch.rand(num, 1) + 0.1, torch.randint(0, 2, (num, 1))], dim=1)


def _build_npe(model: str):
    torch.manual_seed(0)
    theta, x = prior.sample((50,)), torch.randn(50, X_DIM)
    estimator = posterior_nn(model, embedding_net=_mlp(X_DIM))(theta, x)
    return estimator.eval()


def _build_mnle():
    torch.manual_seed(0)
    theta, x = prior.sample((50,)), _mixed_x(50)
    estimator = likelihood_nn("mnle", embedding_net=_mlp(THETA_DIM))(theta, x)
    return estimator.eval()


NPE_MODELS = ["maf", "nsf", "zuko_maf", "zuko_nsf", "mdn"]


@pytest.mark.parametrize("model", NPE_MODELS)
def test_density_estimator_embeds_each_condition_once(model):
    estimator = _build_npe(model)
    rows = _count_rows(estimator.embedding_net)
    theta = prior.sample((NUM_THETA, 2))  # (sample_dim, batch_dim, THETA_DIM)
    log_probs = estimator.log_prob(theta, torch.randn(2, X_DIM))
    assert log_probs.shape == (NUM_THETA, 2)
    assert rows == [2]


def test_mixed_estimator_embeds_each_condition_once():
    estimator = _build_mnle()
    # The discrete and the mixed estimator share the embedding net and each embed
    # the condition once.
    rows = _count_rows(estimator.embedding_net)
    log_probs = estimator.log_prob(
        _mixed_x(NUM_TRIALS * 2).reshape(NUM_TRIALS, 2, 2), prior.sample((2,))
    )
    assert log_probs.shape == (NUM_TRIALS, 2)
    assert rows == [2, 2]


@pytest.mark.parametrize("batch_dim", [1, 2])
def test_mixed_estimator_sample_embeds_each_condition_once(batch_dim):
    estimator = _build_mnle()
    rows = _count_rows(estimator.embedding_net)
    samples = estimator.sample((NUM_TRIALS,), prior.sample((batch_dim,)))
    assert samples.shape == (NUM_TRIALS, batch_dim, 2)
    # Once by the mixed estimator and once by its discrete part.
    assert rows == [batch_dim, batch_dim]


@pytest.mark.parametrize("model", ["maf", "nsf", "zuko_maf", "zuko_nsf", "mnle"])
def test_broadcast_condition_matches_expanded_condition(model):
    """Values and gradients match those of the condition expanded before embedding.

    A condition with a sample dimension is embedded row by row, as all conditions
    were before. MDNs embedded first already and take no condition sample dimension.
    """
    if model == "mnle":
        estimator = _build_mnle()
        input = _mixed_x(NUM_TRIALS * 2).reshape(NUM_TRIALS, 2, 2)
        condition = prior.sample((2,))
        grad_input = False  # The discrete part of the input has no gradient.
    else:
        estimator = _build_npe(model)
        input, condition = prior.sample((NUM_THETA, 2)), torch.randn(2, X_DIM)
        grad_input = True

    def log_probs_and_grads(expand_condition: bool):
        input_ = input.clone().requires_grad_(grad_input)
        condition_ = condition.clone().requires_grad_(True)
        if expand_condition:
            log_probs = estimator.log_prob(
                input_, condition_.expand(input.shape[0], *condition.shape)
            )
        else:
            log_probs = estimator.log_prob(input_, condition_)
        log_probs.sum().backward()
        return log_probs, input_.grad, condition_.grad

    broadcast = log_probs_and_grads(expand_condition=False)
    reference = log_probs_and_grads(expand_condition=True)
    for new, old in zip(broadcast, reference, strict=True):
        if old is not None:
            assert torch.allclose(new, old, atol=1e-5)


@pytest.mark.parametrize("model", ["maf", "nsf", "zuko_maf"])
def test_flow_training_loss_unchanged(model):
    """`loss` equals the flow library's own log-prob of the batch, in train mode."""
    estimator = _build_npe(model).train()
    torch.manual_seed(1)
    theta, x = prior.sample((20,)), torch.randn(20, X_DIM)
    if model.startswith("zuko"):
        reference = -estimator.net(estimator.embedding_net(x)).log_prob(theta)
    else:
        reference = -estimator.net.log_prob(theta, context=x)
    assert torch.allclose(estimator.loss(theta, x), reference, atol=1e-5)


def test_npe_iid_potential_embeds_each_observation_once():
    estimator = _build_npe("maf")
    rows = _count_rows(estimator.embedding_net)
    potential, _ = posterior_estimator_based_potential(estimator, prior)
    x_o = torch.randn(NUM_TRIALS, X_DIM)
    potential.bind(x_o, x_is_iid=True)(prior.sample((NUM_THETA,)))
    assert rows == [NUM_TRIALS]


def test_mnle_iid_potential_embeds_each_theta_once():
    estimator = _build_mnle()
    rows = _count_rows(estimator.embedding_net)
    potential, _ = likelihood_estimator_based_potential(estimator, prior)
    potential.bind(_mixed_x(NUM_TRIALS), x_is_iid=True)(prior.sample((NUM_THETA,)))
    assert rows == [NUM_THETA, NUM_THETA]


@pytest.fixture
def ratio_estimator():
    torch.manual_seed(0)
    theta, x = prior.sample((50,)), torch.randn(50, X_DIM)
    build_fn = classifier_nn(
        "mlp", embedding_net_theta=_mlp(THETA_DIM), embedding_net_x=_mlp(X_DIM)
    )
    return build_fn(theta, x).eval()


@pytest.mark.parametrize("num_x", [1, NUM_TRIALS])
def test_ratio_potential_embeds_each_theta_and_x_once(ratio_estimator, num_x):
    theta_rows = _count_rows(ratio_estimator.embedding_net_theta)
    x_rows = _count_rows(ratio_estimator.embedding_net_x)
    potential, _ = ratio_estimator_based_potential(ratio_estimator, prior)
    potential.bind(torch.randn(num_x, X_DIM), x_is_iid=True)(prior.sample((NUM_THETA,)))
    assert theta_rows == [NUM_THETA]
    assert x_rows == [num_x]


def test_ratio_potential_matches_repeated_x(ratio_estimator):
    """iid and paired potentials match the ratios of explicitly repeated pairs."""
    potential, _ = ratio_estimator_based_potential(ratio_estimator, prior)
    theta = prior.sample((NUM_THETA,)).requires_grad_(True)
    x_o = torch.randn(NUM_TRIALS, X_DIM).requires_grad_(True)

    iid = potential.bind(x_o, x_is_iid=True)(theta, track_gradients=True)
    theta_rep, x_rep = match_theta_and_x_batch_shapes(theta, x_o)
    reference = ratio_estimator(theta_rep, x_rep).reshape(NUM_TRIALS, -1).sum(0)
    reference = reference + prior.log_prob(theta)
    assert torch.allclose(iid, reference, atol=1e-5)
    grads = torch.autograd.grad(iid.sum(), (theta, x_o))
    reference_grads = torch.autograd.grad(reference.sum(), (theta, x_o))
    for grad, reference_grad in zip(grads, reference_grads, strict=True):
        assert torch.allclose(grad, reference_grad, atol=1e-5)

    paired = potential.bind(x_o[:1], x_is_iid=False)(theta)
    reference = ratio_estimator(theta, x_o[:1].expand(NUM_THETA, -1))
    assert torch.allclose(paired, reference + prior.log_prob(theta), atol=1e-5)


def test_ratio_estimator_broadcasts_and_rejects_mismatched_batches(ratio_estimator):
    theta, x = prior.sample((NUM_THETA,)), torch.randn(NUM_TRIALS, X_DIM)
    log_ratios = ratio_estimator(theta.unsqueeze(0), x.unsqueeze(1))
    assert log_ratios.shape == (NUM_TRIALS, NUM_THETA)
    with pytest.raises(ValueError, match="do not broadcast"):
        ratio_estimator(theta, x)


def _old_ratio_potential(net, theta: Tensor, x_o: Tensor, iid: bool) -> Tensor:
    """The potential computed on explicitly repeated, matched batches."""
    if iid:
        theta_rep, x_rep = match_theta_and_x_batch_shapes(theta, x_o)
        log_ratios = net(theta_rep, x_rep).reshape(x_o.shape[0], -1).sum(0)
    else:
        log_ratios = net(theta, x_o.expand(theta.shape[0], -1)).reshape(-1)
    return log_ratios + prior.log_prob(theta)


@pytest.mark.parametrize("train_mode", [False, True])
@pytest.mark.parametrize("iid", [True, False])
@pytest.mark.parametrize(
    "model, batch_norm_kwargs",
    [("mlp", {"norm_layer": nn.BatchNorm1d}), ("resnet", {"use_batch_norm": True})],
)
def test_ratio_potential_with_batch_norm_classifier(
    model, batch_norm_kwargs, iid, train_mode
):
    """BatchNorm classifiers see a flat batch of pairs, as before."""
    torch.manual_seed(0)
    build_fn = classifier_nn(model, embedding_net_x=_mlp(X_DIM), **batch_norm_kwargs)
    net = build_fn(prior.sample((50,)), torch.randn(50, X_DIM)).train(train_mode)
    potential, _ = ratio_estimator_based_potential(net, prior)
    # NUM_THETA differs from the hidden width, so 3-D inputs would break BatchNorm.
    theta = prior.sample((NUM_THETA,))
    x_o = torch.randn(NUM_TRIALS if iid else 1, X_DIM)
    new = potential.bind(x_o, x_is_iid=iid)(theta)
    assert torch.allclose(new, _old_ratio_potential(net, theta, x_o, iid), atol=1e-5)


class _MatchedBatchRatio(nn.Module):
    """A custom ratio estimator that needs matched theta and x batches."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(THETA_DIM + X_DIM, 1)

    def forward(self, theta: Tensor, x: Tensor) -> Tensor:
        return self.linear(torch.cat([theta, x], dim=-1)).squeeze(-1)


@pytest.mark.parametrize("num_x, iid", [(1, False), (1, True), (NUM_TRIALS, True)])
def test_ratio_potential_with_custom_matched_batch_module(num_x, iid):
    net = _MatchedBatchRatio()
    potential, _ = ratio_estimator_based_potential(net, prior)
    theta, x_o = prior.sample((NUM_THETA,)), torch.randn(num_x, X_DIM)
    new = potential.bind(x_o, x_is_iid=iid)(theta)
    assert torch.allclose(new, _old_ratio_potential(net, theta, x_o, iid), atol=1e-6)


def _batch_norm_mlp(in_dim: int, out_dim: int = 6) -> nn.Module:
    """An MLP with batch norm, in eval mode because the builders embed one row."""
    layers = [nn.Linear(in_dim, 16), nn.BatchNorm1d(16), nn.Linear(16, out_dim)]
    return nn.Sequential(*layers).eval()


@pytest.mark.parametrize("model", ["maf", "zuko_maf"])
def test_train_mode_embeds_expanded_condition(model):
    """In training mode, batch norm sees one condition per input, as before."""
    torch.manual_seed(0)
    theta, x = prior.sample((50,)), torch.randn(50, X_DIM)
    estimator = posterior_nn(model, embedding_net=_batch_norm_mlp(X_DIM))(theta, x)
    estimator.train()
    theta, x_o = prior.sample((NUM_THETA, 1)), torch.randn(1, X_DIM)
    log_probs = estimator.log_prob(theta, x_o)
    reference = estimator.log_prob(theta, x_o.expand(NUM_THETA, 1, X_DIM))
    assert torch.allclose(log_probs, reference, atol=1e-5)


def test_ratio_estimator_train_mode_embeds_every_pair():
    torch.manual_seed(0)
    build_fn = classifier_nn("mlp", embedding_net_x=_batch_norm_mlp(X_DIM))
    net = build_fn(prior.sample((50,)), torch.randn(50, X_DIM)).train()
    theta, x_o = prior.sample((NUM_THETA,)), torch.randn(1, X_DIM)
    log_ratios = net(theta, x_o)
    reference = net(theta, x_o.expand(NUM_THETA, X_DIM))
    assert torch.allclose(log_ratios, reference, atol=1e-5)
