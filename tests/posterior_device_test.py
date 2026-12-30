# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

"""`posterior.to()` moves a posterior in place and keeps its state."""

from __future__ import annotations

import functools
import math
from dataclasses import asdict

import pytest
import torch
import torch.distributions.transforms as torch_tf
from torch.distributions import (
    Dirichlet,
    Distribution,
    Independent,
    MultivariateNormal,
    Normal,
    constraints,
)

from sbi.inference import (
    FMPE,
    NLE,
    NPE,
    NPE_A,
    EnsemblePosterior,
    MCMCPosterior,
    VIPosterior,
)
from sbi.inference.posteriors.npe_a_posterior import NPE_A_Posterior
from sbi.inference.posteriors.posterior_parameters import (
    ImportanceSamplingPosteriorParameters,
    MCMCPosteriorParameters,
    RejectionPosteriorParameters,
    VIPosteriorParameters,
    VectorFieldPosteriorParameters,
)
from sbi.inference.posteriors.vi_posterior import _same_support
from sbi.utils import BoxUniform
from sbi.utils.torchutils import process_device
from sbi.utils.user_input_checks_utils import (
    CustomPriorWrapper,
    copy_distribution_to_device,
    move_distribution_to_device,
)
from tests.user_input_checks_test import UserNumpyUniform

NUM_DIM = 2
MCMC_FAST = MCMCPosteriorParameters(
    num_chains=1, thin=1, warmup_steps=1, init_strategy="proposal"
)
# `log_prob()` arguments that fill the posterior's cache of a normalization estimate.
CACHED_LOG_PROB_KWARGS = {
    "direct": dict(leakage_correction_params=dict(num_rejection_samples=100)),
    "importance": dict(normalization_constant_params=dict(num_samples=100)),
    "vector_field": dict(leakage_correction_params=dict(num_rejection_samples=100)),
}


def _prior(name: str):
    if name == "box":
        return BoxUniform(-2 * torch.ones(NUM_DIM), 2 * torch.ones(NUM_DIM))
    return MultivariateNormal(torch.zeros(NUM_DIM), torch.eye(NUM_DIM))


def _simulate(prior, num_simulations: int = 100):
    theta = prior.sample((num_simulations,))
    return theta, theta + 0.1 * torch.randn_like(theta)


def _train(prior_name: str):
    """NPE and FMPE trained for one epoch on a `BoxUniform` or a torch prior."""
    prior = _prior(prior_name)
    theta, x = _simulate(prior)
    npe = NPE(prior, show_progress_bars=False)
    npe.append_simulations(theta, x).train(max_num_epochs=1)
    fmpe = FMPE(prior, show_progress_bars=False)
    fmpe.append_simulations(theta, x).train(max_num_epochs=1)
    return npe, fmpe


@pytest.fixture(scope="module")
def trained_on_cpu():
    """`_train`, once per prior, for tests that keep the estimators on the CPU."""
    return functools.cache(_train)


def _build(kind: str, npe, fmpe):
    if kind == "direct":
        return npe.build_posterior()
    if kind == "rejection":
        # NPE can have wider tails than the Gaussian prior, so a long search for the
        # envelope finds one that accepts almost no draw.
        return npe.build_posterior(
            posterior_parameters=RejectionPosteriorParameters(
                num_samples_to_find_max=100, num_iter_to_find_max=0
            )
        )
    if kind == "importance":
        return npe.build_posterior(
            posterior_parameters=ImportanceSamplingPosteriorParameters()
        )
    if kind == "mcmc":
        return npe.build_posterior(posterior_parameters=MCMC_FAST)
    if kind == "mcmc_posterior_proposal":
        # A previous-round posterior as proposal, as in multi-round NLE or NRE.
        proposal = npe.build_posterior().set_default_x(torch.zeros(1, NUM_DIM))
        return MCMCPosterior(
            npe.build_posterior().potential_fn, proposal=proposal, **asdict(MCMC_FAST)
        )
    if kind == "vi":
        posterior = npe.build_posterior(
            posterior_parameters=VIPosteriorParameters(q="gaussian")
        )
        posterior.set_default_x(torch.zeros(1, NUM_DIM))
        posterior.train(
            max_num_iters=5,
            check_for_convergence=False,
            quality_control=False,
            show_progress_bar=False,
        )
        return posterior
    if kind == "vector_field":
        return fmpe.build_posterior(
            posterior_parameters=VectorFieldPosteriorParameters(iid_method="fnpe")
        )
    raise ValueError(kind)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("prior_name", ["box", "mvn"])
@pytest.mark.parametrize(
    "kind",
    [
        "direct",
        "rejection",
        "importance",
        "mcmc",
        "mcmc_posterior_proposal",
        "vi",
        "vector_field",
    ],
)
def test_to_moves_posterior_and_keeps_state(
    trained_on_cpu, kind: str, prior_name: str, device: str
):
    """`.to()` returns the posterior and keeps default x, MAP, transform and prior;
    sample, potential and MAP then run on the device."""
    # `.to()` moves the estimators in place, so a GPU case trains its own.
    npe, fmpe = trained_on_cpu(prior_name) if device == "cpu" else _train(prior_name)
    posterior = _build(kind, npe, fmpe)
    x_o = torch.zeros(1, NUM_DIM)
    posterior.set_default_x(x_o)
    map_kwargs = dict(num_iter=2, num_to_optimize=1, num_init_samples=1)
    map_ = posterior.map(init_method=torch.zeros(1, NUM_DIM), **map_kwargs)
    theta = torch.zeros(1, NUM_DIM)
    log_prob_kwargs = CACHED_LOG_PROB_KWARGS.get(kind)
    if log_prob_kwargs is not None:
        log_prob = posterior.log_prob(theta, **log_prob_kwargs)
    description = str(posterior)
    transform = posterior.theta_transform
    iid_method = getattr(posterior.potential_fn, "iid_method", None)
    shares_prior = {
        attr: getattr(posterior, attr) is posterior.potential_fn.prior
        for attr in ("prior", "_prior", "proposal")
        if hasattr(posterior, attr)
    }
    device = process_device(device)

    assert posterior.to(device) is posterior

    assert torch.equal(posterior.default_x, x_o.to(device))
    # A dropped cache would run gradient ascent again from the new init.
    new_init = torch.ones(1, NUM_DIM, device=device)
    cached_map = posterior.map(init_method=new_init, **map_kwargs)
    assert torch.equal(cached_map, map_.to(device))
    assert str(posterior) == description
    if log_prob_kwargs is not None:
        # A new estimate from 100 samples would differ.
        moved_log_prob = posterior.log_prob(theta.to(device), **log_prob_kwargs)
        assert torch.allclose(moved_log_prob.cpu(), log_prob, atol=1e-4)
    assert posterior.theta_transform is transform
    assert getattr(posterior.potential_fn, "iid_method", None) == iid_method
    for attr, shared in shares_prior.items():
        assert (getattr(posterior, attr) is posterior.potential_fn.prior) == shared
    device_type = torch.device(device).type
    samples = posterior.sample((2,), show_progress_bars=False)
    assert samples.device.type == device_type
    assert posterior.potential(samples).device.type == device_type
    new_map = posterior.map(init_method=samples[:1], force_update=True, **map_kwargs)
    assert new_map.device.type == device_type
    if device != "cpu":
        posterior.to("cpu")
        assert posterior.sample((2,), show_progress_bars=False).device.type == "cpu"


def test_ensemble_to_keeps_default_x_and_transform(trained_on_cpu):
    """`.to()` keeps the ensemble's default x and the transform it was built with."""
    npe, _ = trained_on_cpu("box")
    transform = torch_tf.IndependentTransform(
        torch_tf.AffineTransform(torch.zeros(NUM_DIM), torch.ones(NUM_DIM)), 1
    )
    ensemble = EnsemblePosterior(
        [npe.build_posterior(), npe.build_posterior()],
        weights=[3.0, 1.0],
        theta_transform=transform,
    )
    x_o = torch.zeros(1, NUM_DIM)
    ensemble.set_default_x(x_o)

    assert ensemble.to("cpu") is ensemble

    assert torch.equal(ensemble.default_x, x_o)
    assert ensemble.theta_transform is transform
    theta = torch.zeros(3, NUM_DIM)
    assert ensemble.potential(theta).shape == (3,)
    map_ = ensemble.map(init_method=theta, num_iter=2, num_to_optimize=1)
    assert map_.shape == (1, NUM_DIM)


def test_to_keeps_ode_options_of_bound_vector_field_potential(trained_on_cpu):
    """A bound vector field potential keeps the ODE options given to `bind()`."""
    _, fmpe = trained_on_cpu("box")
    potential = fmpe.build_posterior().potential_fn.bind(
        torch.zeros(1, NUM_DIM), atol=1e-3, rtol=1e-3, exact=False
    )
    theta = torch.zeros(3, NUM_DIM)
    torch.manual_seed(0)
    before = potential(theta)

    potential.to("cpu")

    torch.manual_seed(0)
    assert torch.equal(potential(theta), before)


class _CustomNormal(Distribution):
    """A custom prior that declares no parameters in `arg_constraints`."""

    arg_constraints = {}
    support = constraints.real_vector

    def __init__(self, loc: float | torch.Tensor = 0.0, scale: float = 1.0):
        self.loc, self.scale = loc, scale
        super().__init__(event_shape=torch.Size([NUM_DIM]), validate_args=False)

    def log_prob(self, value):
        return Normal(self.loc, self.scale).log_prob(value).sum(-1)


@pytest.mark.parametrize("loc", [4.0, torch.full((NUM_DIM,), 4.0)])
def test_move_keeps_custom_prior_without_declared_parameters(loc):
    """Such a prior moves in place and is not rebuilt with its default arguments."""
    prior = _CustomNormal(loc=loc, scale=2.0)

    assert move_distribution_to_device(prior, "meta") is prior


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_vi_posterior_with_user_q_retrains_after_move(trained_on_cpu, device: str):
    """A VI posterior with a user `q` retrains from scratch after `.to()`, and moving a
    posterior built from it leaves the source's initial distribution in place."""
    npe, _ = trained_on_cpu("box")
    loc = torch.zeros(NUM_DIM, requires_grad=True)
    scale = torch.ones(NUM_DIM, requires_grad=True)
    q = Independent(Normal(loc, scale), 1)
    train_kwargs = dict(
        max_num_iters=2,
        check_for_convergence=False,
        quality_control=False,
        show_progress_bar=False,
    )
    potential_fn = npe.build_posterior().potential_fn
    prior = potential_fn.prior
    x_o = torch.zeros(1, NUM_DIM)
    source = VIPosterior(potential_fn, prior, q=q, parameters=[loc, scale])
    source.set_default_x(x_o).train(**train_kwargs)
    copy = VIPosterior(potential_fn, prior, q=source).set_default_x(x_o)
    device = process_device(device)

    copy.to(device)

    source_snapshot = source._q_spec.init_snapshot
    assert source_snapshot is not copy._q_spec.init_snapshot
    assert all(p.device.type == "cpu" for p in source_snapshot.parameters())
    copy.train(retrain_from_scratch=True, **train_kwargs)
    samples = copy.sample((2,), show_progress_bars=False)
    assert samples.device.type == torch.device(device).type


def _quadratic_potential(theta, x_o):
    return -(theta**2).sum(-1)


@pytest.mark.gpu
@pytest.mark.parametrize("potential_holds_prior", [False, True])
def test_vi_copy_on_another_device_leaves_the_source_prior(
    trained_on_cpu, potential_holds_prior
):
    """A copy on another device leaves the source's prior and estimator in place,
    also when the source's potential holds them, as from `build_posterior()`."""
    if potential_holds_prior:
        potential = trained_on_cpu("box")[0].build_posterior().potential_fn
        prior = potential.prior
    else:
        potential = _quadratic_potential
        prior = BoxUniform(torch.zeros(NUM_DIM), torch.ones(NUM_DIM))
    source = VIPosterior(potential, prior, q="gaussian")

    VIPosterior(source.potential_fn, prior, q=source, device=process_device("gpu"))

    assert prior.base_dist.low.device.type == "cpu"
    if potential_holds_prior:
        assert source.potential_fn.prior is prior
        estimator = source.potential_fn.posterior_estimator
        assert all(p.device.type == "cpu" for p in estimator.parameters())


@pytest.mark.gpu
@pytest.mark.parametrize("prior_name", ["box", "mvn"])
def test_to_leaves_the_prior_of_other_posteriors(prior_name: str):
    """Two posteriors of one trainer share its prior; moving one leaves the other,
    the trainer and the user's prior on the CPU."""
    prior = _prior(prior_name)
    npe = NPE(prior, show_progress_bars=False)
    npe.append_simulations(*_simulate(prior)).train(max_num_epochs=1)
    x_o = torch.zeros(1, NUM_DIM)
    first, second = npe.build_posterior(), npe.build_posterior()

    second.to(process_device("gpu"))

    assert prior.sample((1,)).device.type == "cpu"
    assert first.sample((2,), x=x_o, show_progress_bars=False).device.type == "cpu"
    rebuilt = npe.build_posterior()
    assert rebuilt.sample((2,), x=x_o, show_progress_bars=False).device.type == "cpu"
    moved = second.sample((2,), x=x_o, show_progress_bars=False)
    assert moved.device.type != "cpu"


@pytest.mark.gpu
def test_to_leaves_a_prior_that_only_the_posterior_holds():
    """With a callable potential, the VI posterior holds the user's prior itself."""
    prior = _prior("box")
    posterior = VIPosterior(_quadratic_potential, prior, q="gaussian")

    posterior.to(process_device("gpu"))

    assert prior.sample((1,)).device.type == "cpu"
    assert posterior._prior.sample((1,)).device.type != "cpu"


@pytest.mark.parametrize("prior_name", ["box", "mvn"])
def test_npe_a_accepts_a_loaded_proposal(prior_name: str, tmp_path):
    """A loaded or moved posterior holds a copy of the prior, with the same support."""
    prior = _prior(prior_name)
    npe_a = NPE_A(prior, num_components=1, show_progress_bars=False)
    theta, x = _simulate(prior)
    npe_a.append_simulations(theta, x).train(max_num_epochs=1)
    npe_a.build_posterior().save(tmp_path / "posterior.pt")
    proposal = NPE_A_Posterior.load(tmp_path / "posterior.pt")
    proposal.set_default_x(torch.zeros(1, NUM_DIM))

    npe_a.append_simulations(theta, x, proposal=proposal)


class _NormalWithoutSupport(MultivariateNormal):
    """A custom prior can leave `support` undefined, whatever its density does."""

    @property
    def support(self):
        raise NotImplementedError


@pytest.mark.parametrize(
    "prior, other",
    [
        (_prior("box"), BoxUniform(-torch.ones(NUM_DIM), torch.ones(NUM_DIM))),
        (
            _prior("mvn"),
            _NormalWithoutSupport(torch.zeros(NUM_DIM), torch.eye(NUM_DIM)),
        ),
    ],
    ids=["other-box", "unknown"],
)
def test_npe_a_rejects_a_proposal_with_another_support(prior, other):
    """The proposal correction ignores a difference in the support."""
    npe_a = NPE_A(prior, num_components=1, show_progress_bars=False)
    theta, x = _simulate(prior)
    npe_a.append_simulations(theta, x).train(max_num_epochs=1)
    proposal = npe_a.build_posterior(prior=other)
    proposal.set_default_x(torch.zeros(1, NUM_DIM))

    with pytest.raises(ValueError, match="another support"):
        npe_a.append_simulations(theta, x, proposal=proposal)


@pytest.mark.gpu
def test_same_support_accepts_a_copy_on_another_device():
    """The GPU rounds differently, which shows where the support maps close to 0."""
    prior = BoxUniform(-3 * torch.ones(NUM_DIM), torch.ones(NUM_DIM))
    moved = copy_distribution_to_device(prior, process_device("gpu"))

    assert _same_support(prior, moved)
    assert _same_support(moved, prior)


@pytest.mark.parametrize("low", [0.0, 1e6])
def test_same_support_rejects_a_shifted_box(low: float):
    """A shift by half the width counts, also far from 0."""
    prior = BoxUniform(torch.tensor([low]), torch.tensor([low + 1.0]))
    shifted = BoxUniform(torch.tensor([low + 0.5]), torch.tensor([low + 1.5]))
    same = BoxUniform(torch.tensor([low]), torch.tensor([low + 1.0]))

    assert not _same_support(prior, shifted)
    with torch.device("meta"):  # The default device does not matter.
        assert _same_support(prior, same)


def test_same_support_rejects_a_simplex_for_a_box():
    """Their maps from the real space have different output shapes."""
    box = BoxUniform(torch.zeros(NUM_DIM), torch.ones(NUM_DIM))

    assert not _same_support(box, Dirichlet(torch.ones(NUM_DIM)))


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Prior is lacking")
def test_cpu_only_prior_builds_after_gpu_training():
    """A wrapped NumPy prior cannot move to the GPU, but the posterior can move back.
    Its estimated mean is a CPU tensor."""
    prior = CustomPriorWrapper(
        UserNumpyUniform(torch.zeros(NUM_DIM), torch.ones(NUM_DIM), return_numpy=True),
        event_shape=torch.Size([NUM_DIM]),
    )
    trainer = NLE(device="gpu", show_progress_bars=False)
    trainer.append_simulations(*_simulate(prior)).train(max_num_epochs=1)

    posterior = trainer.build_posterior(prior=prior, posterior_parameters=MCMC_FAST)

    x_o = torch.zeros(1, NUM_DIM)
    samples = posterior.to("cpu").sample((2,), x=x_o, show_progress_bars=False)
    assert samples.device.type == "cpu"


def test_prior_that_cannot_be_copied_moves_in_place():
    """`deepcopy` fails for a prior that holds a module; it still has to move."""
    prior = _CustomNormal(loc=torch.zeros(NUM_DIM))
    prior.xp = math

    assert copy_distribution_to_device(prior, "meta") is prior
    assert prior.loc.device.type == "meta"


@pytest.mark.gpu
@pytest.mark.parametrize("prior_name", ["box", "mvn"])
@pytest.mark.parametrize("method", [NPE, NPE_A, NLE, FMPE])
def test_build_posterior_takes_a_cpu_prior_after_gpu_training(method, prior_name: str):
    """The posterior gets a copy of the prior on its own device."""
    prior = _prior(prior_name)
    theta, x = _simulate(prior)
    trainer = method(device="gpu", show_progress_bars=False)
    trainer.append_simulations(theta, x).train(max_num_epochs=1)
    kwargs = dict(posterior_parameters=MCMC_FAST) if method is NLE else {}

    posterior = trainer.build_posterior(prior=prior, **kwargs)

    x_o = torch.zeros(1, NUM_DIM)
    samples = posterior.sample((2,), x=x_o, show_progress_bars=False)
    assert samples.device.type == torch.device(process_device("gpu")).type
    assert prior.sample((1,)).device.type == "cpu"
