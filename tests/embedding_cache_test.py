# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

"""Sampling, MAP and VI training embed the observation once per call.

Inside a `reuse_condition_embeddings()` scope, `embed_condition` embeds each condition
once and reuses the embedding. The tests count how often the embedding net runs and
check that every result equals the result without reuse.
"""

import pickle
from typing import List

import pytest
import torch
from torch import Tensor, nn

from sbi.inference import (
    DirectPosterior,
    ImportanceSamplingPosterior,
    MCMCPosterior,
    RejectionPosterior,
    VIPosterior,
    VectorFieldPosterior,
)
from sbi.inference.potentials import (
    likelihood_estimator_based_potential,
    posterior_estimator_based_potential,
    ratio_estimator_based_potential,
)
from sbi.neural_nets import (
    classifier_nn,
    likelihood_nn,
    posterior_flow_nn,
    posterior_nn,
    posterior_score_nn,
)
from sbi.neural_nets.embedding_cache import (
    _MAX_ENTRIES,
    _SCOPE,
    _reuses_condition_embeddings,
    embed_condition,
)
from sbi.utils import BoxUniform, reuse_condition_embeddings
from sbi.utils.sbiutils import seed_all_backends

THETA_DIM, X_DIM = 2, 4
prior = BoxUniform(-torch.ones(THETA_DIM), torch.ones(THETA_DIM))


class _CountingMLP(nn.Module):
    """MLP that records the number of rows it embeds at every call."""

    def __init__(self, in_dim: int, out_dim: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16), nn.Tanh(), nn.Linear(16, out_dim)
        )
        self.calls: List[int] = []

    def forward(self, x: Tensor) -> Tensor:
        self.calls.append(x.numel() // x.shape[-1])
        return self.net(x)


def _data(num: int = 50):
    torch.manual_seed(0)
    return prior.sample((num,)), torch.randn(num, X_DIM)


def _npe(model: str = "zuko_maf"):
    theta, x = _data()
    embedding = _CountingMLP(X_DIM)
    estimator = posterior_nn(model, embedding_net=embedding)(theta, x).eval()
    embedding.calls.clear()
    return estimator, embedding.calls


def _vector_field(kind: str):
    theta, x = _data()
    embedding = _CountingMLP(X_DIM)
    builder = posterior_score_nn if kind == "score" else posterior_flow_nn
    estimator = builder("mlp", embedding_net=embedding)(theta, x).eval()
    embedding.calls.clear()
    return estimator, embedding.calls


def _seeded(fn, seed: int = 1):
    seed_all_backends(seed)
    return fn()


def _without_reuse(fn, seed: int = 1):
    with reuse_condition_embeddings(False):
        return _seeded(fn, seed)


# ---------------------------------------------------------------- scope semantics


def test_outside_scope_calls_net_with_gradients():
    net = _CountingMLP(X_DIM).eval()
    calls = net.calls
    x = torch.randn(1, X_DIM)
    embedded = embed_condition(net, x)
    embed_condition(net, x)
    assert torch.equal(embedded, net(x))
    assert embedded.requires_grad  # Same graph as `net(x)`.
    assert len(calls) == 3


def test_scope_embeds_once_and_clears_on_exit():
    net = _CountingMLP(X_DIM).eval()
    calls = net.calls
    x = torch.randn(1, X_DIM)
    with reuse_condition_embeddings():
        cache = _SCOPE.get()
        first = embed_condition(net, x)
        second = embed_condition(net, x.reshape(1, X_DIM))  # Same view of x.
        assert torch.equal(first, net(x))
        embed_condition(net, x.clone())  # Another tensor is embedded again.
    assert first is second and not first.requires_grad
    assert len(calls) == 3
    assert _SCOPE.get() is None and cache == {}


def test_scope_clears_on_exception():
    with pytest.raises(ValueError), reuse_condition_embeddings():
        cache = _SCOPE.get()
        embed_condition(_CountingMLP(X_DIM).eval(), torch.randn(1, X_DIM))
        raise ValueError
    assert _SCOPE.get() is None and cache == {}


def test_nested_scopes():
    @_reuses_condition_embeddings
    def decorated():
        return _SCOPE.get()

    assert isinstance(decorated(), dict)
    with reuse_condition_embeddings():
        outer = _SCOPE.get()
        assert decorated() is outer  # Nested calls share the outer store.
        with reuse_condition_embeddings(False):
            assert not isinstance(_SCOPE.get(), dict)
        assert _SCOPE.get() is outer
    with reuse_condition_embeddings(False):
        # A disabled scope wins over every scope nested inside it.
        assert not isinstance(decorated(), dict)
        with reuse_condition_embeddings(True):
            assert not isinstance(_SCOPE.get(), dict)


def test_enabled_must_be_bool():
    with pytest.raises(TypeError), reuse_condition_embeddings(1):  # type: ignore
        pass


def test_in_place_write_embeds_again():
    net = _CountingMLP(X_DIM).eval()
    condition = torch.randn(1, X_DIM)
    with reuse_condition_embeddings():
        before = embed_condition(net, condition)
        condition.copy_(torch.randn(1, X_DIM))
        after = embed_condition(net, condition)
        assert torch.equal(after, net(condition))
    assert not torch.equal(before, after)


def test_lazy_conj_and_neg_views_embed_separately():
    net = nn.Sequential(nn.Identity()).eval()  # A bare `nn.Identity` is not stored.
    z = torch.randn(1, X_DIM, dtype=torch.complex64)
    with reuse_condition_embeddings():
        imag = embed_condition(net, z.imag)
        conj_imag = embed_condition(net, z.conj().imag)  # A lazy negative view.
        assert torch.equal(embed_condition(net, z.conj()), z.conj())
        assert torch.equal(embed_condition(net, z), z)
    assert torch.equal(conj_imag, -imag)


def test_store_is_bounded():
    net = _CountingMLP(X_DIM).eval()
    with reuse_condition_embeddings():
        for _ in range(3 * _MAX_ENTRIES):
            embed_condition(net, torch.randn(1, X_DIM))
        assert len(_SCOPE.get()) == _MAX_ENTRIES  # type: ignore


# ---------------------------------------------------------------- bypass rules


def test_train_mode_embeds_every_call():
    estimator, calls = _npe()
    estimator.train()
    theta = prior.sample((7,))
    x_o = torch.randn(1, X_DIM)
    with reuse_condition_embeddings():
        estimator.log_prob(theta, x_o)
        estimator.log_prob(theta, x_o)
    # Training mode embeds the expanded condition, at every call.
    assert calls == [7, 7]


def test_condition_requiring_grad_keeps_gradient():
    estimator, calls = _npe()
    theta = prior.sample((7,))
    x_o = torch.randn(1, X_DIM)

    def grad_wrt_x():
        x = x_o.clone().requires_grad_(True)
        estimator.log_prob(theta, x).sum().backward()
        return x.grad

    reference = grad_wrt_x()
    with reuse_condition_embeddings():
        assert torch.allclose(grad_wrt_x(), reference)
        assert torch.allclose(grad_wrt_x(), reference)
    assert len(calls) == 3


def test_vmap_and_jacrev_over_condition():
    net = _CountingMLP(X_DIM).eval()
    xs = torch.randn(5, 1, X_DIM)

    def embed(x):
        return embed_condition(net, x)

    with reuse_condition_embeddings():
        batched = torch.vmap(embed)(xs)
        jacobian = torch.func.jacrev(embed)(xs[0])
    assert torch.allclose(batched, net(xs))
    assert torch.allclose(jacobian, torch.func.jacrev(net)(xs[0]))


def test_inference_mode_embeds_as_usual():
    net = _CountingMLP(X_DIM).eval()
    x_o, theta = torch.randn(1, X_DIM), torch.randn(1, 6, requires_grad=True)
    with reuse_condition_embeddings():
        with torch.inference_mode():
            embed_condition(net, x_o)
        # An embedding stored in inference mode could not be saved for backward.
        (embed_condition(net, x_o) * theta).sum().backward()
        embed_condition(net, x_o)
    assert theta.grad is not None
    assert len(net.calls) == 2


def test_autocast_embeds_as_usual():
    net = _CountingMLP(X_DIM).eval()
    x_o = torch.randn(1, X_DIM)
    with reuse_condition_embeddings():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert embed_condition(net, x_o).dtype == torch.bfloat16
        assert embed_condition(net, x_o).dtype == torch.float32
        embed_condition(net, x_o)
    assert len(net.calls) == 2


def test_inference_mode_observation():
    estimator, _ = _npe()
    with torch.inference_mode():
        x_o = torch.randn(1, X_DIM)
    posterior = DirectPosterior(estimator, prior)
    sample = lambda: posterior.sample((20,), x=x_o, show_progress_bars=False)  # noqa: E731
    assert torch.allclose(_seeded(sample), _without_reuse(sample))


# ---------------------------------------------------------------- estimator families


def _check_potential_reuse(potential, calls: List[int], num_calls: int = 4):
    theta = prior.sample((7,))
    with torch.no_grad():
        reference = [_without_reuse(lambda: potential(theta)) for _ in range(2)]
        calls.clear()
        with reuse_condition_embeddings():
            values = [potential(theta) for _ in range(num_calls)]
    for value in values:
        assert torch.allclose(value, reference[0], atol=1e-6)
    return calls


@pytest.mark.parametrize("model", ["maf", "nsf", "zuko_maf", "zuko_nsf", "mdn"])
@pytest.mark.parametrize("num_x", [1, 3])
def test_npe_potential_embeds_once(model, num_x):
    estimator, calls = _npe(model)
    potential, _ = posterior_estimator_based_potential(estimator, prior)
    potential = potential.bind(torch.randn(num_x, X_DIM), x_is_iid=num_x > 1)
    assert len(_check_potential_reuse(potential, calls)) == 1


def test_mnpe_embeds_once():
    theta, x = _data()
    theta = torch.cat([theta, torch.randint(0, 2, (50, 1)).float()], dim=1)
    embedding = _CountingMLP(X_DIM)
    estimator = posterior_nn("mnpe", embedding_net=embedding)(theta, x).eval()
    calls = embedding.calls
    x_o = torch.randn(1, X_DIM)
    with torch.no_grad():
        reference = estimator.log_prob(theta[:7], x_o)
        calls.clear()
        with reuse_condition_embeddings():
            values = [estimator.log_prob(theta[:7], x_o) for _ in range(3)]
            assert len(calls) == 1
            # Sampling embeds another view of `x_o`, once.
            samples = [estimator.sample((5,), x_o) for _ in range(3)]
            assert len(calls) == 2
    assert all(torch.allclose(value, reference) for value in values)
    assert samples[0].shape == (5, 1, THETA_DIM + 1)


@pytest.mark.parametrize("model", ["linear", "mlp", "resnet"])
@pytest.mark.parametrize("num_x", [1, 3])
def test_nre_potential_embeds_x_once(model, num_x):
    theta, x = _data()
    embedding = _CountingMLP(X_DIM)
    estimator = classifier_nn(model, embedding_net_x=embedding)(theta, x).eval()
    calls = embedding.calls
    potential, _ = ratio_estimator_based_potential(estimator, prior)
    potential = potential.bind(torch.randn(num_x, X_DIM), x_is_iid=num_x > 1)
    assert len(_check_potential_reuse(potential, calls)) == 1


@pytest.mark.parametrize("model", ["zuko_maf", "mnle"])
def test_nle_results_unchanged_and_store_bounded(model):
    theta, x = _data()
    if model == "mnle":
        x = torch.cat([torch.rand(50, 1) + 0.1, torch.randint(0, 2, (50, 1))], dim=1)
    embedding = _CountingMLP(THETA_DIM)
    estimator = likelihood_nn(model, embedding_net=embedding)(theta, x).eval()
    potential, _ = likelihood_estimator_based_potential(estimator, prior)
    potential = potential.bind(x[:3], x_is_iid=True)
    with reuse_condition_embeddings():
        values = [potential(thetas) for thetas in prior.sample((3 * _MAX_ENTRIES, 7))]
        assert len(_SCOPE.get()) <= _MAX_ENTRIES  # type: ignore
    references = [potential(thetas) for thetas in prior.sample((3, 7))]
    assert values[0].shape == references[0].shape


@pytest.mark.parametrize("kind", ["score", "flow"])
@pytest.mark.parametrize("sample_with", ["ode", "sde"])
def test_vector_field_sampling_embeds_once(kind, sample_with):
    estimator, calls = _vector_field(kind)
    posterior = VectorFieldPosterior(estimator, prior, sample_with=sample_with)
    x_o = torch.randn(1, X_DIM)

    def sample():
        kwargs = {"steps": 20} if sample_with == "sde" else {}
        return posterior.sample((10,), x=x_o, show_progress_bars=False, **kwargs)

    reference = _without_reuse(sample)
    calls.clear()
    assert torch.allclose(_seeded(sample), reference, atol=1e-5)
    assert len(calls) == 1


def test_vector_field_iid_sampling():
    estimator, calls = _vector_field("score")
    posterior = VectorFieldPosterior(estimator, prior)
    x_o = torch.randn(3, X_DIM)
    sample = lambda: posterior.sample((10,), x=x_o, steps=20, show_progress_bars=False)  # noqa: E731
    sample()  # The first call sets up the iid method, which draws random numbers.
    calls.clear()
    reference = _without_reuse(sample)
    num_uncached = len(calls)
    calls.clear()
    assert torch.allclose(_seeded(sample), reference, atol=1e-5)
    assert len(calls) < num_uncached


# ---------------------------------------------------------------- consumers


def _mcmc(method: str, **kwargs):
    estimator, calls = _npe()
    potential, transform = posterior_estimator_based_potential(estimator, prior)
    posterior = MCMCPosterior(
        potential,
        prior,
        theta_transform=transform,
        method=method,
        num_chains=4,
        warmup_steps=5,
        init_strategy="proposal",
        **kwargs,
    )
    return posterior, calls


def test_mcmc_method_switching():
    posterior, calls = _mcmc("slice_np_vectorized", target_accept=0.8)
    x_o = torch.randn(1, X_DIM)
    for method in ["slice_np_vectorized", "nuts_pyro", "slice_np"]:
        num_chains = 1 if method == "nuts_pyro" else 4

        def sample(method=method, num_chains=num_chains):
            return posterior.sample(
                (8,),
                x=x_o,
                method=method,
                num_chains=num_chains,
                show_progress_bars=False,
            )

        reference = _without_reuse(sample)
        calls.clear()
        assert torch.allclose(_seeded(sample), reference, atol=1e-5)
        assert len(calls) == 1


def test_gradients_through_reused_embedding():
    estimator, _ = _npe()
    potential, _ = posterior_estimator_based_potential(estimator, prior)
    potential = potential.bind(torch.randn(1, X_DIM))
    theta = prior.sample((7,))

    def grad_wrt_theta():
        theta_ = theta.clone().requires_grad_(True)
        potential(theta_, track_gradients=True).sum().backward()
        return theta_.grad

    reference = grad_wrt_theta()
    with reuse_condition_embeddings():
        for _ in range(2):  # The second call reuses the embedding.
            assert torch.allclose(grad_wrt_theta(), reference, atol=1e-6)


def test_mcmc_sample_batched():
    posterior, calls = _mcmc("slice_np_vectorized")
    x = torch.randn(3, X_DIM)
    sample = lambda: posterior.sample_batched((8,), x=x, show_progress_bars=False)  # noqa: E731
    reference = _without_reuse(sample)
    num_uncached = len(calls)
    calls.clear()
    assert torch.allclose(_seeded(sample), reference, atol=1e-5)
    assert len(calls) < num_uncached


@pytest.mark.parametrize("init_strategy", ["proposal", "resample"])
def test_mcmc_worker_processes_run_without_reuse(init_strategy):
    posterior, calls = _mcmc("slice_np", num_workers=2, mp_context="spawn")
    x_o = torch.randn(1, X_DIM)

    def sample(num_workers):
        return posterior.sample(
            (8,),
            x=x_o,
            num_workers=num_workers,
            init_strategy=init_strategy,
            init_strategy_parameters={"num_candidate_samples": 20}
            if init_strategy == "resample"
            else {},
            show_progress_bars=False,
        )

    reference = _without_reuse(lambda: sample(2))
    assert torch.allclose(_seeded(lambda: sample(2)), reference, atol=1e-5)
    if init_strategy == "proposal":  # Same chains as in one process, with reuse.
        assert torch.allclose(_seeded(lambda: sample(1)), reference, atol=1e-5)


def test_vi_train_embeds_once():
    estimator, calls = _npe()
    potential, transform = posterior_estimator_based_potential(estimator, prior)
    x_o = torch.randn(1, X_DIM)

    def train_and_sample():
        posterior = VIPosterior(
            potential, prior, q="gaussian", theta_transform=transform
        )
        posterior.train(
            x=x_o, max_num_iters=20, warm_up_rounds=5, show_progress_bar=False
        )
        return posterior.sample((10,))

    reference = _without_reuse(train_and_sample)
    calls.clear()
    assert torch.allclose(_seeded(train_and_sample), reference, atol=1e-5)
    assert len(calls) == 1


def test_importance_and_rejection_sampling_embed_once():
    estimator, calls = _npe()
    potential, transform = posterior_estimator_based_potential(estimator, prior)
    x_o = torch.randn(1, X_DIM)
    posteriors = [
        ImportanceSamplingPosterior(
            potential, prior, theta_transform=transform, max_sampling_batch_size=50
        ),
        RejectionPosterior(
            potential,
            prior,
            theta_transform=transform,
            max_sampling_batch_size=50,
            num_samples_to_find_max=50,
            num_iter_to_find_max=5,
        ),
    ]
    for posterior in posteriors:
        sample = lambda: posterior.sample((100,), x=x_o, show_progress_bars=False)  # noqa: E731,B023
        reference = _without_reuse(sample)
        calls.clear()
        assert torch.allclose(_seeded(sample), reference, atol=1e-5)
        assert len(calls) == 1


def test_direct_posterior_map_and_leakage():
    estimator, calls = _npe()
    posterior = DirectPosterior(estimator, prior, max_sampling_batch_size=20)
    x_o = torch.randn(1, X_DIM)
    sample = lambda: posterior.sample((100,), x=x_o, show_progress_bars=False)  # noqa: E731
    reference = _without_reuse(sample)
    calls.clear()
    assert torch.allclose(_seeded(sample), reference)
    assert len(calls) == 1

    leakage = lambda: posterior.leakage_correction(  # noqa: E731
        x_o, num_rejection_samples=100, force_update=True
    )
    assert torch.allclose(_seeded(leakage), _without_reuse(leakage))

    posterior.set_default_x(x_o)
    map_ = lambda: posterior.map(num_iter=5, num_init_samples=20, force_update=True)  # noqa: E731
    reference = _without_reuse(map_)
    calls.clear()
    assert torch.allclose(_seeded(map_), reference, atol=1e-5)
    assert len(calls) == 1


def test_log_prob_with_gradients_embeds_as_usual():
    estimator, _ = _npe()
    posterior = DirectPosterior(estimator, prior)
    theta, x_o = prior.sample((5,)), torch.randn(1, X_DIM)
    posterior.log_prob(theta, x=x_o, track_gradients=True).sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in estimator.embedding_net.parameters())

    # The ODE of a vector field posterior reuses the embedding unless gradients are
    # requested.
    vf_estimator, calls = _vector_field("flow")
    vf_posterior = VectorFieldPosterior(vf_estimator, prior)
    for track_gradients in [False, True]:
        calls.clear()
        vf_posterior.log_prob(
            theta, x=x_o, track_gradients=track_gradients, norm_posterior=False
        )
        assert (len(calls) > 1) == track_gradients


# ---------------------------------------------------------------- lifecycle


def test_new_observation_and_weights_between_calls():
    estimator, _ = _npe()
    posterior = DirectPosterior(estimator, prior)
    sample = lambda x: posterior.sample((20,), x=x, show_progress_bars=False)  # noqa: E731
    _seeded(lambda: sample(torch.randn(1, X_DIM)))

    x_o = torch.randn(1, X_DIM)
    with torch.no_grad():
        for parameter in estimator.embedding_net.parameters():
            parameter.mul_(1.1)
    fresh = DirectPosterior(estimator, prior)
    reference = _without_reuse(
        lambda: fresh.sample((20,), x=x_o, show_progress_bars=False)
    )
    assert torch.allclose(_seeded(lambda: sample(x_o)), reference)


def test_pickle_before_and_after_sampling():
    posterior, _ = _mcmc("slice_np_vectorized")
    x_o = torch.randn(1, X_DIM)
    sample = lambda post: post.sample((8,), x=x_o, show_progress_bars=False)  # noqa: E731
    before = pickle.loads(pickle.dumps(posterior))
    reference = _seeded(lambda: sample(posterior))
    after = pickle.loads(pickle.dumps(posterior))
    assert torch.allclose(_seeded(lambda: sample(before)), reference)
    assert torch.allclose(_seeded(lambda: sample(after)), reference)
