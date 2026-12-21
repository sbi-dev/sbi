# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import io
import warnings
from dataclasses import asdict
from typing import Tuple, Union

import pytest
import torch
import torch.distributions.transforms as torch_tf
from torch import eye, ones, zeros
from torch.distributions import MultivariateNormal

from sbi import utils as utils
from sbi.inference.abc import MCABC as ABC
from sbi.inference.posteriors.ensemble_posterior import (
    EnsemblePosterior,
    EnsemblePotential,
)
from sbi.inference.posteriors.importance_posterior import ImportanceSamplingPosterior
from sbi.inference.posteriors.mcmc_posterior import MCMCPosterior
from sbi.inference.posteriors.npe_a_posterior import NPE_A_Posterior
from sbi.inference.posteriors.posterior_parameters import (
    DirectPosteriorParameters,
    FilteredDirectPosteriorParameters,
    ImportanceSamplingPosteriorParameters,
    MCMCPosteriorParameters,
    RejectionPosteriorParameters,
    VIPosteriorParameters,
    VectorFieldPosteriorParameters,
)
from sbi.inference.posteriors.vi_posterior import VIPosterior
from sbi.inference.potentials.base_potential import BasePotential
from sbi.inference.potentials.likelihood_based_potential import (
    LikelihoodBasedPotential,
    likelihood_estimator_based_potential,
)
from sbi.inference.potentials.posterior_based_potential import PosteriorBasedPotential
from sbi.inference.potentials.ratio_based_potential import (
    RatioBasedPotential,
    ratio_estimator_based_potential,
)
from sbi.inference.trainers.nle import NLE
from sbi.inference.trainers.npe import NPE, NPE_A, NPE_C, NPE_PFN
from sbi.inference.trainers.nre import NRE_A, NRE_B, NRE_C
from sbi.inference.trainers.vfpe import FMPE, NPSE
from sbi.neural_nets.embedding_nets import FCEmbedding
from sbi.neural_nets.estimators.mog import MoG
from sbi.neural_nets.factory import (
    classifier_nn,
    embedding_net_warn_msg,
    likelihood_nn,
    posterior_nn,
)
from sbi.neural_nets.net_builders.estimator_configs import TabPFNConfig
from sbi.simulators.linear_gaussian import diagonal_linear_gaussian, linear_gaussian
from sbi.utils import BoxUniform, RestrictionEstimator
from sbi.utils.sbiutils import seed_all_backends
from sbi.utils.torchutils import gpu_available, process_device
from sbi.utils.user_input_checks import process_x, validate_theta_and_x
from tests.test_utils import mps_fallback_disabled

pytestmark = pytest.mark.skipif(
    not gpu_available(), reason="No CUDA or MPS device available."
)


def _collect_transform_tensors(transform):
    from sbi.utils.sbiutils import _apply_to_transform

    tensors = []

    def collect(tensor):
        tensors.append(tensor)
        return tensor

    _apply_to_transform(transform, collect)
    return tensors


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize(
    "method, model, sampling_method",
    [
        (NPE_C, "maf", "direct"),
        (NPE_C, "mdn", "rejection"),
        pytest.param(NPE_C, "maf", "slice_np_vectorized", marks=pytest.mark.mcmc),
        pytest.param(NPE_C, "mdn", "slice_np", marks=pytest.mark.mcmc),
        pytest.param(NLE, "nsf", "slice_np_vectorized", marks=pytest.mark.mcmc),
        pytest.param(NLE, "mdn", "slice_np", marks=pytest.mark.mcmc),
        (NLE, "nsf", "rejection"),
        (NLE, "maf", "importance"),
        pytest.param(NRE_A, "mlp", "slice_np_vectorized", marks=pytest.mark.mcmc),
        pytest.param(NRE_A, "mlp", "slice_np", marks=pytest.mark.mcmc),
        (NRE_B, "resnet", "rejection"),
        (NRE_B, "resnet", "importance"),
        pytest.param(NRE_B, "resnet", "slice_np", marks=pytest.mark.mcmc),
        (NRE_C, "resnet", "rejection"),
        (NRE_C, "resnet", "importance"),
        pytest.param(NRE_C, "resnet", "nuts_pymc", marks=pytest.mark.mcmc),
    ],
)
@pytest.mark.parametrize(
    "training_device, prior_device",
    [
        ("gpu", "gpu"),
        pytest.param("cpu", "gpu", marks=pytest.mark.xfail(raises=AssertionError)),
        pytest.param("gpu", "cpu", marks=pytest.mark.xfail(raises=AssertionError)),
    ],
)
@pytest.mark.parametrize("prior_type", ["gaussian", "uniform"])
def test_training_and_mcmc_on_device(
    method,
    model,
    sampling_method,
    training_device,
    prior_device,
    prior_type,
    mcmc_params_fast: MCMCPosteriorParameters,
):
    """Test training on devices.

    This test does not check training speeds.

    """

    training_device = process_device(training_device)
    data_device = "cpu"
    prior_device = process_device(prior_device)

    num_dim = 2
    num_samples = 10
    max_num_epochs = 10
    num_rounds = 2  # test proposal sampling in round 2.
    num_simulations_per_round = [200, num_samples]
    # use more warmup steps to avoid Infs during MCMC in round two.
    mcmc_params_fast = mcmc_params_fast.with_param(warmup_steps=20)

    x_o = zeros(1, num_dim).to(data_device)
    likelihood_shift = -1.0 * ones(num_dim).to(prior_device)
    likelihood_cov = 0.3 * eye(num_dim).to(prior_device)

    if prior_type == "gaussian":
        prior_mean = zeros(num_dim).to(prior_device)
        prior_cov = eye(num_dim).to(prior_device)
        prior = MultivariateNormal(loc=prior_mean, covariance_matrix=prior_cov)
    else:
        prior = BoxUniform(
            low=-2 * torch.ones(num_dim),
            high=2 * torch.ones(num_dim),
            device=prior_device,
        )

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    # MDN takes neither argument, and the builder rejects unused arguments.
    flow_kwargs = (
        dict() if model == "mdn" else dict(num_transforms=2, dtype=torch.float32)
    )
    if method in [NPE_A, NPE_C]:
        kwargs = dict(density_estimator=posterior_nn(model=model, **flow_kwargs))
        train_kwargs = dict()
    elif method == NLE:
        kwargs = dict(density_estimator=likelihood_nn(model=model, **flow_kwargs))
        train_kwargs = dict()
    elif method in (NRE_A, NRE_B, NRE_C):
        kwargs = dict(classifier=classifier_nn(model=model))
        train_kwargs = dict()
    else:
        raise ValueError()

    inferer = method(
        prior=prior, show_progress_bars=False, device=training_device, **kwargs
    )

    proposals = [prior]

    for _ in range(num_rounds):
        theta = proposals[-1].sample((num_simulations_per_round[_],))
        x = simulator(theta).to(data_device)
        theta = theta.to(data_device)

        data_kwargs = (
            dict(proposal=proposals[-1]) if method in [NPE_A, NPE_C] else dict()
        )
        estimator = inferer.append_simulations(
            theta, x, data_device=data_device, **data_kwargs
        ).train(max_num_epochs=max_num_epochs, **train_kwargs)

        # mcmc cases
        if sampling_method in ["slice_np", "slice_np_vectorized", "nuts_pymc"]:
            posterior = inferer.build_posterior(
                posterior_parameters=mcmc_params_fast.with_param(method=sampling_method)
            )
        elif sampling_method in ["rejection", "direct"]:
            # all other cases: rejection, direct
            posterior = inferer.build_posterior(
                prior=prior
                if sampling_method == "rejection" and method == NPE_C
                else None,
                sample_with=sampling_method,
            )
        else:
            # build potential for NLE or NRE and construct ImportanceSamplingPosterior
            if method == NLE:
                potential_fn, theta_transform = likelihood_estimator_based_potential(
                    estimator, prior
                )
            elif method in [NRE_A, NRE_B, NRE_C]:
                potential_fn, theta_transform = ratio_estimator_based_potential(
                    estimator, prior
                )
            else:
                raise ValueError()
            posterior = ImportanceSamplingPosterior(
                potential_fn, prior, theta_transform
            )
        proposals.append(posterior.set_default_x(x_o))

    # Check for default device for inference object
    weights_device = next(inferer._neural_net.parameters()).device
    assert torch.device(training_device) == weights_device
    samples = proposals[-1].sample(sample_shape=(num_samples,))
    proposals[-1].potential(samples)


@pytest.mark.parametrize("shape_x", [(3, 1)])
@pytest.mark.parametrize(
    "shape_theta", [(3, 2), pytest.param((2, 1), marks=pytest.mark.xfail)]
)
def test_validate_theta_and_x_shapes(
    shape_x: Tuple[int], shape_theta: Tuple[int]
) -> None:
    """Test validate_theta_and_x with different shapes."""
    x = torch.empty(shape_x)
    theta = torch.empty(shape_theta)

    validate_theta_and_x(theta, x, training_device="cpu")


def test_validate_theta_and_x_tensor() -> None:
    """Test whether validate_theta_and_x raises Exceptio when list is passed."""
    x = torch.empty((1, 1))
    theta = torch.ones((1, 1)).tolist()

    with pytest.raises(AssertionError):
        validate_theta_and_x(theta, x, training_device="cpu")


def test_validate_theta_and_x_type() -> None:
    """Test whether validate_theta_and_x raises Exceptio when empty x is passed."""
    x = torch.empty((1, 1))
    theta = torch.empty((1, 1), dtype=int)

    with pytest.raises(AssertionError):
        validate_theta_and_x(theta, x, training_device="cpu")


@pytest.mark.gpu
@pytest.mark.parametrize("training_device", ["cpu", "gpu"])
@pytest.mark.parametrize("data_device", ["cpu", "gpu"])
def test_validate_theta_and_x_device(training_device: str, data_device: str) -> None:
    training_device = process_device(training_device)
    data_device = process_device(data_device)

    theta = torch.empty((1, 1)).to(data_device)
    x = torch.empty((1, 1)).to(data_device)

    theta, x = validate_theta_and_x(
        theta, x, data_device=data_device, training_device=training_device
    )

    assert str(theta.device) == data_device, (
        f"Data and parameters must be on the same device but:"
        f"data device='{data_device}' and training_device='{training_device}'."
    )


@pytest.mark.gpu
@pytest.mark.parametrize("inference_method", [NPE_A, NPE_C, NRE_A, NRE_B, NRE_C, NLE])
@pytest.mark.parametrize("data_device", ("cpu", "gpu"))
@pytest.mark.parametrize("training_device", ("cpu", "gpu"))
@pytest.mark.parametrize("embedding_device", ("cpu", "gpu"))
def test_train_with_different_data_and_training_device(
    inference_method, data_device: str, training_device: str, embedding_device: str
) -> None:
    data_device = process_device(data_device)
    training_device = process_device(training_device)
    embedding_device = process_device(embedding_device)

    num_dim = 2
    num_simulations = 32
    prior = BoxUniform(
        -torch.ones(num_dim), torch.ones(num_dim), device=training_device
    )
    simulator = diagonal_linear_gaussian

    # moving embedding net to device to mimic user with large custom embedding.
    embedding_net = FCEmbedding(input_dim=num_dim, output_dim=num_dim).to(
        embedding_device
    )

    if inference_method in [NRE_A, NRE_B, NRE_C]:
        net_builder_fun = classifier_nn
        kwargs = dict(model="mlp", embedding_net_x=embedding_net)
    elif inference_method == NLE:
        net_builder_fun = likelihood_nn
        kwargs = dict(model="mdn", embedding_net=embedding_net)
    elif inference_method == NPE_A:
        net_builder_fun = posterior_nn
        kwargs = dict(model="mdn_snpe_a", embedding_net=embedding_net)
    else:
        net_builder_fun = posterior_nn
        kwargs = dict(model="mdn", embedding_net=embedding_net)

    # warning must be issued when embedding not on cpu.
    if embedding_device != "cpu":
        with pytest.warns(UserWarning, match=embedding_net_warn_msg):
            net_builder = net_builder_fun(**kwargs)
    else:
        net_builder = net_builder_fun(**kwargs)

    inference = inference_method(
        prior, net_builder, show_progress_bars=False, device=training_device
    )

    theta = prior.sample((num_simulations,))
    x = simulator(theta).to(data_device)
    theta = theta.to(data_device)
    x_o = torch.zeros(x.shape[1])
    inference = inference.append_simulations(theta, x, data_device=data_device)

    estimator = inference.train(max_num_epochs=2)

    # Check for default device for inference object
    weights_device = next(inference._neural_net.parameters()).device
    assert torch.device(training_device) == weights_device

    # Check device inference in posterior class
    posterior = inference.build_posterior(
        # use data_device as switch to test both device inference cases.
        density_estimator=estimator if data_device == "cpu" else None,
        prior=prior,
    ).set_default_x(x_o)
    assert posterior._device == str(weights_device), (
        "inferred posterior device not correct."
    )


@pytest.mark.parametrize("inference_method", [NPE_A, NPE_C, NRE_A, NRE_B, NRE_C, NLE])
def test_nograd_after_inference_train(inference_method) -> None:
    """Test that no gradients are present after training."""
    num_dim = 2
    prior = BoxUniform(-torch.ones(num_dim), torch.ones(num_dim))
    simulator = diagonal_linear_gaussian

    inference = inference_method(
        prior,
        **(
            dict(classifier="resnet")
            if inference_method in [NRE_A, NRE_B, NRE_C]
            else dict(
                density_estimator=("mdn_snpe_a" if inference_method == NPE_A else "maf")
            )
        ),
        show_progress_bars=False,
    )

    num_simulations = 32
    theta = prior.sample((num_simulations,))
    x = simulator(theta)
    inference = inference.append_simulations(theta, x)

    posterior_estimator = inference.train(max_num_epochs=2)

    def check_no_grad(model):
        for p in model.parameters():
            assert p.grad is None

    check_no_grad(posterior_estimator)
    check_no_grad(inference._neural_net)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("num_dim", (1, 3))
# NOTE: macOS MPS fails for nsf with num_dim > 1
# might be related to https://github.com/pytorch/pytorch/issues/89127
@pytest.mark.parametrize("q", ("maf", "nsf", "gaussian_diag", "gaussian"))
@pytest.mark.parametrize("vi_method", ("rKL", "fKL", "IW", "alpha"))
def test_vi_on_gpu(num_dim: int, q: str, vi_method: str):
    """Test VI on Gaussian, comparing to ground truth target via c2st.

    Args:
        num_dim: parameter dimension of the gaussian model
        vi_method: different vi methods
    """

    device = process_device("gpu")

    # Skip the test for nsf on mps:0 as it results in NaNs.
    if device == "mps:0" and num_dim > 1 and q == "nsf":
        return

    # Good run where everything is on the correct device.
    class FakePotential(BasePotential):
        def __call__(self, theta, **kwargs):
            return torch.ones(len(theta), dtype=torch.float32, device=device)

        def bind(self, x_o: torch.Tensor, x_is_iid: bool = True) -> "FakePotential":
            """Create new potential with x bound, without mutable state."""

            bound = FakePotential(prior=self.prior, device=self.device)
            x_o = process_x(x_o).to(self.device)
            bound._x_o = x_o
            bound._x_is_iid = x_is_iid
            return bound

    potential_fn = FakePotential(
        prior=MultivariateNormal(
            zeros(num_dim, device=device), eye(num_dim, device=device)
        ),
        device=device,
    )
    theta_transform = torch_tf.identity_transform

    posterior = VIPosterior(
        potential_fn=potential_fn, theta_transform=theta_transform, q=q, device=device
    )
    posterior.set_default_x(torch.zeros((num_dim,), dtype=torch.float32).to(device))
    posterior.vi_method = vi_method

    posterior.train(min_num_iters=9, max_num_iters=10, warm_up_rounds=10)
    samples = posterior.sample((1,))
    logprobs = posterior.log_prob(samples)

    assert str(samples.device) == device, (
        f"The devices after training do not match: {samples.device} vs {device}"
    )
    assert str(logprobs.device) == device, (
        f"The devices after training do not match: {logprobs.device} vs {device}"
    )


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("num_dim", (2,))
@pytest.mark.parametrize("flow_type", ("nsf", "maf"))
def test_amortized_vi_on_gpu(num_dim: int, flow_type: str):
    """Test amortized VI on GPU.

    Args:
        num_dim: parameter dimension
        flow_type: flow architecture for the conditional flow
    """
    device = process_device("gpu")

    # Skip nsf on mps as it can cause NaN issues
    if device == "mps:0" and flow_type == "nsf":
        return

    prior = MultivariateNormal(
        zeros(num_dim, device=device), eye(num_dim, device=device)
    )

    class FakePotential(BasePotential):
        def __call__(self, theta, **kwargs):
            return torch.ones(len(theta), dtype=torch.float32, device=device)

        def bind(self, x_o: torch.Tensor, x_is_iid: bool = True) -> "FakePotential":
            """Create new potential with x bound, without mutable state."""

            bound = FakePotential(prior=self.prior, device=self.device)
            x_o = process_x(x_o).to(self.device)
            bound._x_o = x_o
            bound._x_is_iid = x_is_iid
            return bound

    potential_fn = FakePotential(prior=prior, device=device)

    # Generate mock simulation data on device
    theta = prior.sample((500,))
    x = theta + 0.1 * torch.randn_like(theta)

    posterior = VIPosterior(
        potential_fn=potential_fn,
        prior=prior,
        device=device,
    )

    # Train amortized VI
    posterior.train_amortized(
        theta=theta,
        x=x,
        max_num_iters=50,
        show_progress_bar=False,
        flow_type=flow_type,
        num_transforms=2,
        hidden_features=16,
    )

    # Test sampling
    x_o = zeros(1, num_dim, device=device)
    samples = posterior.sample((10,), x=x_o)
    logprobs = posterior.log_prob(samples, x=x_o)

    assert str(samples.device) == device, (
        f"Sample device mismatch: {samples.device} vs {device}"
    )
    assert str(logprobs.device) == device, (
        f"Log prob device mismatch: {logprobs.device} vs {device}"
    )

    # Test batched sampling
    x_batch = torch.randn(3, num_dim, device=device)
    samples_batched = posterior.sample_batched((5,), x=x_batch)
    assert str(samples_batched.device) == device, (
        f"Batched sample device mismatch: {samples_batched.device} vs {device}"
    )
    assert samples_batched.shape == (5, 3, num_dim)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "arg_device, device",
    [
        ("cpu", None),
        ("gpu", None),
        ("cpu", "cpu"),
        ("gpu", "gpu"),
        (torch.device("cpu"), torch.device("cpu")),
        pytest.param("gpu", "cpu", marks=pytest.mark.xfail),
        pytest.param("cpu", "gpu", marks=pytest.mark.xfail),
    ],
)
def test_boxuniform_device_handling(arg_device, device):
    """Test mismatch between device passed via low / high and device kwarg.

    Also tests torch.device as argument of process_device."""

    arg_device = process_device(arg_device)
    # `device=None` asks BoxUniform to infer the device from low and high, so it must
    # stay None rather than being resolved to the CPU.
    device = None if device is None else process_device(device)

    prior = BoxUniform(
        low=zeros(1).to(arg_device), high=ones(1).to(arg_device), device=device
    )
    NPE_C(prior=prior, device=arg_device)


@pytest.mark.gpu
@pytest.mark.parametrize("method", [NPE_A, NPE_C])
def test_multiround_mdn_training_on_device(method: Union[NPE_A, NPE_C]):
    num_dim = 2
    num_rounds = 2
    num_simulations = 1000
    device = process_device("gpu")
    # NPE-A's correction needs the Gaussian prior's precision to stay positive
    # definite.
    prior = MultivariateNormal(
        torch.zeros(num_dim, device=device), torch.eye(num_dim, device=device)
    )
    simulator = diagonal_linear_gaussian

    estimator = "mdn_snpe_a" if method == NPE_A else "mdn"

    trainer = method(prior, density_estimator=estimator, device=device)

    theta = prior.sample((num_simulations,))
    x = simulator(theta)

    proposal = prior
    for r in range(num_rounds):
        final_round = dict(final_round=r == num_rounds - 1) if method == NPE_A else {}
        trainer.append_simulations(theta, x, proposal=proposal).train(
            max_num_epochs=20, **final_round
        )
        proposal = trainer.build_posterior().set_default_x(torch.zeros(num_dim))
        theta = proposal.sample((num_simulations,))
        x = simulator(theta)


@pytest.mark.gpu
def test_npe_a_corrected_posterior_to_device():
    """`.to()` must move the proposal correction along with the estimator."""
    device = process_device("gpu")
    prior = BoxUniform(-3 * ones(2), 3 * ones(2))
    theta = prior.sample((200,))
    # The correction is analytical, so the estimator does not need training.
    estimator = posterior_nn("mdn")(theta, theta + 0.5 * torch.randn_like(theta))
    posterior = NPE_A_Posterior(
        estimator,
        prior,
        proposal_mog=MoG.from_gaussian(torch.tensor([1.0, -1.0]), 3 * eye(2)),
    )
    posterior.set_default_x(torch.tensor([[0.5, 0.5]]))
    theta = torch.zeros(1, 2)
    expected = posterior.log_prob(theta, norm_posterior=False)

    posterior.to(device)
    theta = theta.to(device)
    log_prob = posterior.log_prob(theta, norm_posterior=False)
    assert torch.allclose(log_prob.cpu(), expected, atol=1e-4)
    assert torch.allclose(posterior.potential(theta).cpu(), expected, atol=1e-4)
    posterior.sample((10,), show_progress_bars=False)
    posterior.map(num_iter=10, show_progress_bars=False)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "training_device, inference_device", [("cpu", "gpu"), ("gpu", "cpu")]
)
def test_conditioned_posterior_on_gpu(
    training_device: str,
    inference_device: str,
    mcmc_params_fast: MCMCPosteriorParameters,
):
    """Test that training and sampling device can be interchanged

    for conditional posteriors.

    Args:
        training_device: device for training
        inference_device: device for inference
        mcmc_params_fast: MCMCPosteriorParameters dataclass for mcmc posterior
    """

    # Training.
    training_device = process_device(training_device)
    num_dims = 3

    proposal = BoxUniform(
        low=-torch.ones(num_dims), high=torch.ones(num_dims), device=training_device
    )

    trainer = NPE_C(device=training_device, show_progress_bars=False)

    num_simulations = 100
    theta = proposal.sample((num_simulations,))
    x = torch.randn_like(theta)
    x_o = torch.zeros(1, num_dims).to(training_device)
    trainer = trainer.append_simulations(theta, x)

    estimator = trainer.train(max_num_epochs=2)

    # Inference.
    inference_device = process_device(inference_device)
    condition_o = torch.ones(1, 1, device=inference_device)
    estimator.to(inference_device)
    proposal.to(inference_device)
    prior = BoxUniform(
        low=-torch.ones(num_dims - 1),
        high=torch.ones(num_dims - 1),
        device=inference_device,
    )

    potential_fn, prior_transform = likelihood_estimator_based_potential(
        estimator, proposal
    )
    conditioned_potential_fn = potential_fn.condition_on_theta(
        condition_o, dims_global_theta=[0, 1]
    )

    prior_transform = utils.mcmc_transform(prior, device=inference_device)

    conditional_posterior = MCMCPosterior(
        potential_fn=conditioned_potential_fn,
        theta_transform=prior_transform,
        proposal=prior,
        device=inference_device,
        **asdict(mcmc_params_fast),
    ).set_default_x(x_o)

    conditional_posterior.to(inference_device)
    samples = conditional_posterior.sample((1,), x=x_o.to(inference_device))
    assert str(samples.device).split(":")[0] == inference_device.split(":")[0], (
        "Samples are not on the correct device"
    )
    conditional_posterior.potential_fn(samples)
    map_ = conditional_posterior.map()
    assert str(map_.device).split(":")[0] == inference_device.split(":")[0], (
        "MAP is not on the correct device"
    )


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("device_inference", ["cpu", "gpu"])
def test_direct_posterior_on_gpu(device: str, device_inference: str):
    """Test that training and sampling device can be interchanged.

    Args:
        device: device to train the model on.
        device_inference: device to run the inference on.
    """
    device = process_device(device)
    num_dims = 3

    prior = BoxUniform(
        low=-torch.ones(num_dims, device=device),
        high=torch.ones(num_dims, device=device),
    )
    x_o = torch.zeros(1, num_dims).to(device)

    inference = NPE()
    estimator = inference.append_simulations(
        torch.randn((100, num_dims)), torch.randn((100, num_dims))
    ).train(max_num_epochs=1)
    posterior = inference.build_posterior(
        density_estimator=estimator, prior=prior, sample_with="direct"
    )
    posterior.set_default_x(x_o)

    device_inference = process_device(device_inference)
    posterior.to(device_inference)
    sample = posterior.sample((1,), x=x_o.to(device_inference))
    assert str(sample.device).split(":")[0] == device_inference.split(":")[0], (
        "Samples are not on the correct device."
    )


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize(
    "potential",
    [
        LikelihoodBasedPotential,
        PosteriorBasedPotential,
        RatioBasedPotential,
        EnsemblePotential,
    ],
)
def test_to_method_on_potentials(device: str, potential: Union[ABC, BasePotential]):
    """Test .to() method on potential.

    Args:
        device: device where to move the model.
        potential: potential to train the model on.
    """

    device = process_device(device)
    prior = BoxUniform(-torch.ones(3), torch.ones(3))
    inference = NPE()
    estimator = inference.append_simulations(
        torch.randn((100, 3)), torch.randn((100, 2))
    ).train(max_num_epochs=1)

    x_o = torch.tensor([0.1, 0.2]).to(device)
    if potential == EnsemblePotential:
        potential_fn = potential(
            [
                RatioBasedPotential(estimator, prior),
                PosteriorBasedPotential(estimator, prior),
            ],
            prior=prior,
            weights=torch.tensor([0.1, 0.9]),
        ).bind(x_o)
    else:
        potential_fn = potential(estimator, prior)
    potential_fn.to(device)

    assert str(potential_fn.device).split(":")[0] == device.split(":")[0], (
        "Device attribute of potential_fn is not correct"
    )
    assert potential_fn.prior.mean.device.type == device.split(":")[0], (
        "Device of potential_fn.prior is not correct"
    )


@pytest.mark.gpu
def test_map_moves_tensor_starts_to_the_posterior_device():
    """CPU prior samples are valid MAP starts for a posterior on the GPU."""
    device = process_device("gpu")
    prior = BoxUniform(-torch.ones(2), torch.ones(2))
    theta = prior.sample((100,))
    x = theta + 0.1 * torch.randn_like(theta)
    trainer = NPE(prior)
    trainer.append_simulations(theta, x).train(max_num_epochs=1)
    posterior = trainer.build_posterior()
    posterior.to(device)
    posterior.set_default_x(zeros(1, 2))
    cpu_starts = BoxUniform(-torch.ones(2), torch.ones(2)).sample((10,))
    theta_map = posterior.map(init_method=cpu_starts, num_iter=2, num_to_optimize=5)
    assert theta_map.device.type == torch.device(device).type


@pytest.mark.gpu
def test_importance_posterior_log_prob_across_devices():
    """The normalization constant works after `.to()`, with x from any device."""
    device = process_device("gpu")
    prior = BoxUniform(-ones(2), ones(2))
    posterior = ImportanceSamplingPosterior(
        lambda theta, x_o: -((theta - x_o) ** 2).sum(-1), proposal=prior
    )
    theta, x_o = zeros(1, 2), zeros(1, 2)

    posterior.log_prob(theta, x=x_o)
    posterior.to(device)
    log_prob = posterior.log_prob(theta.to(device), x=x_o.to(device))
    assert log_prob.device.type == device.split(":")[0]
    assert torch.isfinite(log_prob).all()
    assert torch.isfinite(posterior.estimate_normalization_constant(x_o)).all()


@pytest.mark.gpu
@pytest.mark.parametrize("move_with_to", [True, False])
def test_ensemble_posterior_on_gpu(move_with_to: bool):
    """Ensemble potential, log_prob and MAP run on the device after reweighting."""
    device = process_device("gpu")
    prior = BoxUniform(-torch.ones(2), torch.ones(2))
    theta = prior.sample((100,))
    x = theta + 0.1 * torch.randn_like(theta)
    posteriors = []
    for _ in range(2):
        trainer = NPE(prior)
        trainer.append_simulations(theta, x).train(max_num_epochs=1)
        posteriors.append(trainer.build_posterior())
    if move_with_to:
        ensemble = EnsemblePosterior(posteriors)
        ensemble.to(device)
    else:
        with pytest.raises(ValueError, match="ensemble.to"):
            EnsemblePosterior(posteriors, device="gpu")
        for posterior in posteriors:
            posterior.to(device)
        ensemble = EnsemblePosterior(posteriors, device="gpu")
    ensemble.set_default_x(torch.zeros(1, 2, device=device))
    ensemble.weights = [3.0, 1.0]
    theta_o = torch.zeros(3, 2, device=device)

    device_type = torch.device(device).type
    assert ensemble.potential(theta_o).device.type == device_type
    assert ensemble.log_prob(theta_o).device.type == device_type
    map_ = ensemble.map(num_iter=5, num_init_samples=20, num_to_optimize=5)
    assert map_.device.type == device_type


@pytest.fixture(
    scope="module",
    params=[
        pytest.param((FMPE, "cpu"), id="FMPE-cpu"),
        pytest.param((FMPE, "gpu"), id="FMPE-gpu"),
        pytest.param((NPSE, "cpu"), id="NPSE-cpu"),
        pytest.param((NPSE, "gpu"), id="NPSE-gpu"),
    ],
)
def trained_vf_for_device_test(request):
    """Train vector field model once per (trainer, device) combination."""
    seed_all_backends(1)
    vf_trainer, device_str = request.param
    device = process_device(device_str)
    num_dims = 2
    num_simulations = 1000
    prior = BoxUniform(-torch.ones(num_dims), torch.ones(num_dims), device=device)
    theta = prior.sample((num_simulations,))
    x = theta + 0.1 * torch.randn_like(theta)
    inference = vf_trainer(prior=prior, device=device)
    inference.append_simulations(theta, x).train(max_num_epochs=10)
    return vf_trainer, inference, device


@pytest.mark.gpu
@pytest.mark.parametrize("device_inference", ["cpu", "gpu"])
@pytest.mark.parametrize("num_trials", [1, 2])
def test_vector_field_methods_degvice_handling(
    trained_vf_for_device_test, device_inference: str, num_trials: int
):
    """Test VectorFieldPosterior on different training and inference devices.

    Tests both ode and sde sampling for both FMPE and NPSE.
    Tests iid methods for num_trials = 2.
    """
    vf_trainer, inference, _ = trained_vf_for_device_test
    device_inference = process_device(device_inference)
    num_dims = 2

    iid_methods = ["fnpe"]
    if vf_trainer == NPSE and num_trials > 1:
        if mps_fallback_disabled(device_inference):
            warnings.warn(
                "Testing only fnpe: the Gaussian iid methods need "
                "aten::_linalg_eigh.eigenvalues, which MPS does not implement. "
                "Re-run with PYTORCH_ENABLE_MPS_FALLBACK=1 to cover them.",
                UserWarning,
                stacklevel=1,
            )
        else:
            iid_methods = ["fnpe", "gauss", "auto_gauss", "jac_gauss"]

    posterior = inference.build_posterior(
        sample_with="sde" if num_trials > 1 else "ode"
    )

    # faster but inaccurate log_prob computation
    posterior.potential_fn.neural_ode.update_params(exact=False, atol=1e-4, rtol=1e-4)

    posterior.to(device_inference)
    assert posterior.device == device_inference, (
        f"VectorFieldPosterior is not in device {device_inference}."
    )

    x_o = torch.zeros(num_trials, num_dims).to(device_inference)
    if num_trials > 1:
        for iid_method in iid_methods:
            samples = posterior.sample(
                (2,),
                x=x_o,
                iid_method=iid_method,
                steps=10,
                reject_outside_prior=False,
            )
            assert samples.device.type == device_inference.split(":")[0], (
                f"Samples are not on device {device_inference}. "
                f"{vf_trainer.__name__} with {iid_method}"
            )
    else:
        samples = posterior.sample((2,), x=x_o)
        assert samples.device.type == device_inference.split(":")[0], (
            f"Samples are not on device {device_inference}. {vf_trainer.__name__}"
        )

        log_probs = posterior.log_prob(samples, x=x_o)
        assert log_probs.device.type == device_inference.split(":")[0], (
            f"log_prob was not correctly moved to {device_inference}. "
            f"{vf_trainer.__name__}"
        )


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("prior_device", ["cpu", "gpu"])
@pytest.mark.parametrize(
    "posterior_parameters",
    [
        # A filter smaller than the simulation budget runs the k-NN context filter.
        FilteredDirectPosteriorParameters(filter_size=10),
        DirectPosteriorParameters(),
        ImportanceSamplingPosteriorParameters(),
    ],
    ids=["filtered_direct", "direct", "importance"],
)
def test_npe_pfn_on_device(prior_device, posterior_parameters):
    """NPE_PFN should work correctly when prior/data come from different devices.

    TabPFN always runs on CPU, so the estimator context must remain on CPU
    regardless of where the prior or observations live.
    """
    pytest.importorskip("tabpfn")
    prior_device = process_device(prior_device)
    num_dim = 2
    num_simulations = 30

    prior = BoxUniform(
        low=-2 * torch.ones(num_dim).to(prior_device),
        high=2 * torch.ones(num_dim).to(prior_device),
        device=prior_device,
    )
    theta = prior.sample((num_simulations,)).to("cpu")
    x = theta + torch.randn_like(theta)
    x_o = torch.zeros(1, num_dim)

    # A z-scoring embedding holds buffers that move with the posterior.
    inferer = NPE_PFN(
        prior=prior,
        density_estimator=TabPFNConfig(z_score_condition="independent"),
        device=prior_device,
    )
    inferer.append_simulations(theta, x)
    posterior = inferer.build_posterior(posterior_parameters=posterior_parameters)
    posterior.set_default_x(x_o)

    expected_device = prior_device.split(":")[0]

    samples = posterior.sample((5,))
    assert samples.shape == (5, num_dim)
    assert samples.device.type == expected_device, (
        f"Samples are on {samples.device}, expected {prior_device}."
    )

    log_probs = posterior.log_prob(samples)
    assert log_probs.shape == (5,)
    assert log_probs.device.type == expected_device, (
        f"log_prob is on {log_probs.device}, expected {prior_device}."
    )
    assert posterior.potential(samples).device.type == expected_device

    assert (
        posterior.potential_fn.posterior_estimator._context_input.device.type == "cpu"
    ), "TabPFN context must always remain on CPU."

    other_device = process_device("gpu") if expected_device == "cpu" else "cpu"
    posterior.to(other_device)
    samples = posterior.sample((5,))
    assert samples.device.type == torch.device(other_device).type
    assert (
        posterior.potential_fn.posterior_estimator._context_input.device.type == "cpu"
    )


@pytest.mark.gpu
def test_mdn_device_transform():
    """MDN with transform_to_unconstrained moves transform tensors on .to()."""
    from sbi.neural_nets.net_builders.mdn import build_mdn

    device = process_device("gpu")
    prior = BoxUniform(-2 * torch.ones(2), 2 * torch.ones(2))
    bx, by = prior.sample((512,)), torch.randn(512, 3)
    est = build_mdn(bx, by, z_score_x="transform_to_unconstrained", x_dist=prior)
    est.to(device)

    transform_tensors = _collect_transform_tensors(est._prior_transform)
    assert transform_tensors, "expected the prior transform to hold tensors"
    for t in transform_tensors:
        assert t.device.type == device.split(":")[0], (
            f"transform tensor on {t.device}, expected {device}"
        )

    theta = prior.sample((5,)).to(device)
    cond = torch.randn(1, 3).to(device)
    lp = est.log_prob(theta.unsqueeze(1), cond)
    assert lp.device.type == device.split(":")[0]
    s = est.sample((10,), cond)
    assert s.device.type == device.split(":")[0]


@pytest.mark.gpu
@pytest.mark.parametrize("builder_name", ["build_zuko_maf", "build_nsf", "build_made"])
def test_flow_device_transform(builder_name):
    """Zuko's and nflows' unconstraining transform follows accelerator device moves."""
    from sbi.neural_nets.net_builders import flow
    from sbi.utils.sbiutils import CallableTransform

    builder = getattr(flow, builder_name)
    device = process_device("gpu")
    prior = BoxUniform(-2 * torch.ones(2), 2 * torch.ones(2))
    bx, by = prior.sample((512,)), torch.randn(512, 3)
    est = builder(bx, by, z_score_x="transform_to_unconstrained", x_dist=prior)
    est.to(device)

    wrappers = [
        module for module in est.modules() if isinstance(module, CallableTransform)
    ]
    assert len(wrappers) == 1
    assert all(
        tensor.device.type == device.split(":")[0]
        for tensor in _collect_transform_tensors(wrappers[0].transform)
    )

    theta = prior.sample((5,)).to(device)
    cond = torch.randn(1, 3).to(device)
    assert est.log_prob(theta.unsqueeze(1), cond).device.type == device.split(":")[0]
    assert est.sample((10,), cond).device.type == device.split(":")[0]


@pytest.mark.gpu
@pytest.mark.parametrize(
    "posterior_parameters",
    [
        pytest.param(DirectPosteriorParameters(), id="direct"),
        pytest.param(RejectionPosteriorParameters(), id="rejection"),
        pytest.param(ImportanceSamplingPosteriorParameters(), id="importance"),
        pytest.param(
            MCMCPosteriorParameters(num_chains=1, warmup_steps=1, thin=1), id="mcmc"
        ),
        pytest.param(VIPosteriorParameters(q="gaussian"), id="vi"),
        pytest.param(VectorFieldPosteriorParameters(), id="vector_field"),
    ],
)
def test_torch_load_map_location_reconciles_device(posterior_parameters):
    """A posterior saved on the GPU and loaded with `map_location="cpu"` runs on CPU.

    `torch.load` remaps the tensors. `NeuralPosterior.__setstate__` must update the
    device strings of the posterior, its potential and its prior to match.
    """
    device = process_device("gpu")
    num_dim = 2
    prior = BoxUniform(-ones(num_dim, device=device), ones(num_dim, device=device))
    theta = prior.sample((200,))
    x = theta + 0.1 * torch.randn_like(theta)

    is_vector_field = isinstance(posterior_parameters, VectorFieldPosteriorParameters)
    trainer_cls = FMPE if is_vector_field else NPE
    trainer = trainer_cls(prior=prior, device=device, show_progress_bars=False)
    trainer.append_simulations(theta, x).train(max_num_epochs=1)
    posterior = trainer.build_posterior(posterior_parameters=posterior_parameters)
    posterior.set_default_x(zeros(1, num_dim, device=device))
    if isinstance(posterior, VIPosterior):
        posterior.train(
            max_num_iters=10,
            check_for_convergence=False,
            quality_control=False,
            show_progress_bar=False,
        )

    buffer = io.BytesIO()
    torch.save(posterior, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=False, map_location="cpu")

    assert loaded._device == "cpu", f"_device is {loaded._device!r}"
    assert loaded.potential_fn.device == "cpu", (
        f"potential_fn.device is {loaded.potential_fn.device!r}"
    )
    assert loaded.potential_fn.prior.device == "cpu", (
        f"prior.device is {loaded.potential_fn.prior.device!r}"
    )
    samples = loaded.sample((10,))
    assert samples.device.type == "cpu", f"samples on {samples.device}"
    potential = loaded.potential(samples)
    assert potential.device.type == "cpu", f"potential on {potential.device}"


def _restricted_prior_on(device: str):
    prior = BoxUniform(-2 * ones(2, device=device), 2 * ones(2, device=device))
    theta = prior.sample((300,))
    x = theta.clone()
    x[theta[:, 0] > 1.0] = float("nan")
    restriction = RestrictionEstimator(prior=prior)
    restriction.append_simulations(theta, x).train(max_num_epochs=5)
    return prior, restriction


@pytest.mark.gpu
def test_restricted_prior_on_gpu():
    """A restricted prior of a prior on the GPU samples there and moves with `to()`."""
    device = process_device("gpu")
    _, restriction = _restricted_prior_on(device)
    restricted_prior = restriction.restrict_prior()

    samples = restricted_prior.sample((10,))
    assert samples.device.type == torch.device(device).type
    log_prob = restricted_prior.log_prob(samples, norm_restricted_prior=False)
    assert log_prob.device.type == torch.device(device).type

    restricted_prior.to("cpu")
    assert restricted_prior.sample((10,)).device.type == "cpu"


@pytest.mark.gpu
def test_restricted_prior_with_density_thresholder_moves_with_to():
    """`to()` also moves the distribution of a `get_density_thresholder`."""
    device = process_device("gpu")
    thresholder = utils.get_density_thresholder(
        MultivariateNormal(zeros(2), eye(2)), num_samples_to_estimate_support=1_000
    )
    restricted_prior = utils.RestrictedPrior(
        BoxUniform(-2 * ones(2), 2 * ones(2)), thresholder
    )

    restricted_prior.to(device)
    samples = restricted_prior.sample((10,))
    assert samples.device.type == torch.device(device).type


@pytest.mark.gpu
def test_torch_load_map_location_moves_restricted_prior_proposal():
    """A mapped load moves a `RestrictedPrior` proposal along with the posterior."""
    device = process_device("gpu")
    prior, restriction = _restricted_prior_on(device)
    restricted_prior = restriction.restrict_prior()
    trainer = NPE(prior=prior, device=device, show_progress_bars=False)
    theta = prior.sample((200,))
    trainer.append_simulations(theta, theta + 0.1 * torch.randn_like(theta))
    trainer.train(max_num_epochs=1)
    posterior = MCMCPosterior(
        trainer.build_posterior().potential_fn,
        proposal=restricted_prior,
        num_chains=1,
        thin=1,
        warmup_steps=1,
        init_strategy="proposal",
    )

    buffer = io.BytesIO()
    torch.save(posterior, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=False, map_location="cpu")

    assert loaded.proposal.sample((10,)).device.type == "cpu"
    samples = loaded.sample((2,), x=zeros(1, 2), show_progress_bars=False)
    assert samples.device.type == "cpu"


@pytest.mark.gpu
def test_within_support_across_devices():
    """`within_support` handles distributions and samples on different devices."""
    device = process_device("gpu")
    prior_cpu = BoxUniform(-torch.ones(2), torch.ones(2))
    samples_gpu = torch.tensor([[0.0, 0.0], [2.0, 2.0]], device=device)
    mask = utils.within_support(prior_cpu, samples_gpu)
    assert mask.device.type == torch.device(device).type
    assert torch.equal(mask, torch.tensor([True, False], device=device))

    prior_gpu = BoxUniform(-torch.ones(2, device=device), torch.ones(2, device=device))
    samples_cpu = torch.tensor([[0.0, 0.0], [2.0, 2.0]])
    mask_cpu = utils.within_support(prior_gpu, samples_cpu)
    assert mask_cpu.device.type == "cpu"
    assert torch.equal(mask_cpu, torch.tensor([True, False]))


@pytest.mark.gpu
def test_diagnostics_with_posterior_on_device():
    """`run_sbc` and `run_tarp` support CPU inputs with posteriors on an accelerator."""
    from sbi.diagnostics import check_tarp, run_sbc, run_tarp
    from sbi.diagnostics.sbc import check_prior_vs_dap

    device = process_device("gpu")
    prior_device = BoxUniform(
        -torch.ones(2, device=device), torch.ones(2, device=device)
    )
    theta_train = prior_device.sample((50,))
    x_train = theta_train + 0.1 * torch.randn_like(theta_train)

    trainer = NPE(prior=prior_device, device=device, show_progress_bars=False)
    trainer.append_simulations(theta_train, x_train)
    trainer.train(max_num_epochs=1)
    posterior = trainer.build_posterior()

    # Simulator outputs on CPU
    prior_cpu = BoxUniform(-torch.ones(2), torch.ones(2))
    thetas_cpu = prior_cpu.sample((10,))
    xs_cpu = thetas_cpu + 0.1 * torch.randn_like(thetas_cpu)

    # Test run_sbc
    ranks, dap_samples = run_sbc(
        thetas_cpu, xs_cpu, posterior, num_posterior_samples=5, show_progress_bar=False
    )
    assert dap_samples.device.type == "cpu"
    assert dap_samples.shape == (10, 2)
    assert ranks.shape == (10, 2)
    check_prior_vs_dap(prior_cpu.sample((10,)), dap_samples)

    # Test run_tarp with auto-generated references
    ecp, alpha = run_tarp(
        thetas_cpu, xs_cpu, posterior, num_posterior_samples=5, show_progress_bar=False
    )
    atc, ks_pval = check_tarp(ecp, alpha, num_tarp_samples=thetas_cpu.shape[0])
    assert isinstance(atc, float)

    # Test run_tarp with explicit CPU references and z_scoring
    refs_cpu = torch.zeros_like(thetas_cpu)
    ecp_z, alpha_z = run_tarp(
        thetas_cpu,
        xs_cpu,
        posterior,
        num_posterior_samples=5,
        references=refs_cpu,
        z_score_theta=True,
        show_progress_bar=False,
    )
    atc_z, ks_pval_z = check_tarp(ecp_z, alpha_z, num_tarp_samples=thetas_cpu.shape[0])
    assert isinstance(atc_z, float)
