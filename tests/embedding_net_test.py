# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import math
import pickle
import warnings
from copy import deepcopy
from typing import Callable

import pytest
import torch
from torch import Tensor, eye, nn, ones, zeros
from torch.distributions import MultivariateNormal

from sbi import utils
from sbi.inference import NLE, NPE, NRE, simulate_for_sbi
from sbi.inference.posteriors.posterior_parameters import (
    MCMCPosteriorParameters,
)
from sbi.neural_nets import classifier_nn, likelihood_nn, posterior_nn
from sbi.neural_nets.embedding_nets import (
    CNNEmbedding,
    CausalCNNEmbedding,
    FCEmbedding,
    LRUEmbedding,
    PermutationInvariantEmbedding,
    ResNetEmbedding1D,
    ResNetEmbedding2D,
    SpectralConvEmbedding,
    TransformerEmbedding,
)
from sbi.neural_nets.embedding_nets.lru import LRU, _SCAN_SUPPORTED, LRUBlock
from sbi.neural_nets.net_builders.mixed_nets import build_mnle
from sbi.simulators.linear_gaussian import (
    linear_gaussian,
    true_posterior_linear_gaussian_mvn_prior,
)
from sbi.utils.metrics import check_c2st
from sbi.utils.nn_utils import get_numel
from sbi.utils.torchutils import process_device
from sbi.utils.user_input_checks import (
    check_sbi_inputs,
    process_prior,
    process_simulator,
)
from sbi.utils.user_input_checks import (
    test_posterior_net_for_multi_d_x as check_posterior_net,
)


@pytest.mark.parametrize(
    "method",
    [
        pytest.param("NPE"),
        pytest.param("NLE", marks=pytest.mark.mcmc),
        pytest.param("NRE", marks=pytest.mark.mcmc),
    ],
)
@pytest.mark.parametrize("num_dim", [1, 2])
@pytest.mark.parametrize("embedding_net", ["mlp"])
def test_embedding_net_api(
    method, num_dim: int, embedding_net: str, mcmc_params_fast: MCMCPosteriorParameters
):
    """Tests the API when using a preconfigured embedding net."""
    model_map = {"NPE": "maf", "NLE": "maf", "NRE": "resnet"}
    model = model_map[method]
    x_o = zeros(1, num_dim)

    # likelihood_mean will be likelihood_shift+theta
    likelihood_shift = -1.0 * ones(num_dim)
    likelihood_cov = 0.3 * eye(num_dim)

    prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))

    def simulator(theta):
        return linear_gaussian(theta, likelihood_shift, likelihood_cov)

    if embedding_net == "mlp":
        embedding = FCEmbedding(input_dim=num_dim)
    else:
        raise NameError(f"{embedding_net} not supported.")

    _test_embedding_forward_pass(embedding, (num_dim,), 20)

    posterior_parameters = mcmc_params_fast if method in ("NLE", "NRE") else None
    _train_and_infer_with_embedding(
        prior,
        x_o,
        simulator,
        embedding,
        model,
        method,
        posterior_parameters=posterior_parameters,
    )


def test_fc_embedding_output_takes_negative_values():
    """A final ReLU would make every output non-negative."""
    embedding = FCEmbedding(input_dim=2, output_dim=20)

    assert (embedding(torch.randn(100, 2)) < 0).any()


def test_mnle_combined_embedding_output_takes_negative_values():
    """MNLE's default combined embedding must not end in a ReLU either."""
    x = torch.cat([torch.rand(50, 1) + 0.1, torch.randint(0, 2, (50, 1))], dim=1)
    embedding = build_mnle(x, torch.randn(50, 2)).continuous_net.embedding_net

    # Its input is the discrete column of x and the two condition dims.
    assert (embedding(torch.randn(100, 3)) < 0).any()


@pytest.mark.parametrize("num_xo_batch", [1, 2])
@pytest.mark.parametrize("num_trials", [1, 2])
@pytest.mark.parametrize("num_dim", [1, 2])
@pytest.mark.parametrize("posterior_method", ["direct", "mcmc"])
def test_embedding_api_with_multiple_trials(
    num_xo_batch, num_trials, num_dim, posterior_method
):
    """Tests the API when using iid trial-based data."""
    prior = utils.BoxUniform(-2.0 * ones(num_dim), 2.0 * ones(num_dim))

    num_thetas = 100
    theta = prior.sample((num_thetas,))

    # simulate iid x.
    iid_theta = theta.reshape(num_thetas, 1, num_dim).repeat(1, num_trials, 1)
    x = torch.randn_like(iid_theta) + iid_theta
    x_o = zeros(num_xo_batch, num_trials, num_dim)

    output_dim = 5
    single_trial_net = FCEmbedding(input_dim=num_dim, output_dim=output_dim)
    embedding_net = PermutationInvariantEmbedding(
        single_trial_net,
        trial_net_output_dim=output_dim,
    )

    density_estimator = posterior_nn("maf", embedding_net=embedding_net)
    inference = NPE(prior, density_estimator=density_estimator)

    _ = inference.append_simulations(theta, x).train(max_num_epochs=5)

    if posterior_method == "direct":
        posterior = inference.build_posterior().set_default_x(x_o)
    elif posterior_method == "mcmc":
        posterior = inference.build_posterior(
            sample_with=posterior_method
        ).set_default_x(x_o)
    if num_xo_batch == 1:
        s = posterior.sample((1,), x=x_o)
        _ = posterior.potential(s)
    else:
        s = posterior.sample_batched((1,), x=x_o)
        if posterior_method == "direct":
            _ = posterior.log_prob_batched(s, x=x_o)
        else:
            # The sets of trials are combined as iid observations.
            _ = posterior.potential(s.squeeze(0))


@pytest.mark.parametrize("input_shape", [(32,), (32, 32), (32, 64)])
@pytest.mark.parametrize("num_channels", (1, 2, 3))
def test_1d_and_2d_cnn_embedding_net(input_shape, num_channels):
    embedding_net = CNNEmbedding(input_shape, in_channels=num_channels, output_dim=20)

    num_dim = input_shape[0]

    def simulator2d(theta):
        x = MultivariateNormal(
            loc=theta, covariance_matrix=0.5 * torch.eye(num_dim)
        ).sample()

        x = x.unsqueeze(2).repeat(1, 1, input_shape[1])
        if num_channels > 1:
            x = x.unsqueeze(1).repeat(
                1, num_channels, *[1 for _ in range(len(input_shape))]
            )
        return x

    def simulator1d(theta):
        x = torch.rand_like(theta) + theta
        if num_channels > 1:
            x = x.unsqueeze(1).repeat(
                1, num_channels, *[1 for _ in range(len(input_shape))]
            )
        return x

    if len(input_shape) == 1:
        simulator = simulator1d
        xo = torch.ones(1, num_channels, *input_shape).squeeze(1)
    else:
        simulator = simulator2d
        xo = torch.ones(1, num_channels, *input_shape).squeeze(1)

    prior = MultivariateNormal(torch.zeros(num_dim), torch.eye(num_dim))
    _test_embedding_forward_pass(embedding_net, (num_channels, *input_shape), 20)
    _train_and_infer_with_embedding(prior, xo, simulator, embedding_net, "maf", "NPE")


@pytest.mark.parametrize(
    ("embedding_cls", "input_shape", "kwargs"),
    [
        (CNNEmbedding, (32, 32), {}),
        (CNNEmbedding, (32,), {"num_conv_layers": 3}),
        (CausalCNNEmbedding, (64,), {"pool_kernel_size": 2}),
    ],
)
def test_cnn_embedding_input_layout(embedding_cls, input_shape, kwargs):
    """CNN embeddings accept strided inputs and reject channel-last inputs."""
    embedding_net = embedding_cls(input_shape, in_channels=3, **kwargs)
    channel_last_input = torch.randn(4, *input_shape, 3)
    non_contiguous_input = channel_last_input.movedim(-1, 1)

    assert not non_contiguous_input.is_contiguous()
    channel_first_embedding = embedding_net(non_contiguous_input)
    assert channel_first_embedding.shape == (4, 20)
    torch.testing.assert_close(
        embedding_net(non_contiguous_input.flatten(start_dim=1)),
        channel_first_embedding,
    )

    with pytest.raises(ValueError, match="Expected flat or channel-first input"):
        embedding_net(channel_last_input)


def test_cnn_embedding_rejects_kernel_larger_than_input():
    """In 2D, two negative output sizes have a positive product; still raise."""
    with pytest.raises(ValueError, match="smaller kernel_size"):
        CNNEmbedding((4, 4), kernel_size=9)


@pytest.mark.parametrize("input_shape", [(32,), (16, 16)])
@pytest.mark.parametrize(
    ("normalization", "num_groups", "norm_type", "expected_groups"),
    [
        (None, None, None, None),
        ("layer", None, nn.GroupNorm, 1),
        ("group", 4, nn.GroupNorm, 4),
        ("batch", None, nn.BatchNorm1d, None),
    ],
)
def test_cnn_embedding_normalization(
    input_shape, normalization, num_groups, norm_type, expected_groups
):
    """Each normalization adds the expected norm after every convolution."""
    if normalization == "batch" and len(input_shape) == 2:
        norm_type = nn.BatchNorm2d
    embedding_net = CNNEmbedding(
        input_shape,
        in_channels=2,
        out_channels_per_layer=[8, 8, 16],
        num_conv_layers=3,
        kernel_size=3,
        normalization=normalization,
        num_groups=num_groups,
    )
    layers = list(embedding_net.cnn_subnet)
    conv_indices = [
        ii
        for ii, layer in enumerate(layers)
        if isinstance(layer, (nn.Conv1d, nn.Conv2d))
    ]
    assert len(conv_indices) == 3
    for ii in conv_indices:
        after_conv = layers[ii + 1]
        if norm_type is None:
            assert isinstance(after_conv, nn.ReLU)
            continue
        assert type(after_conv) is norm_type
        if expected_groups is not None:
            assert after_conv.num_groups == expected_groups
        assert isinstance(layers[ii + 2], nn.ReLU)

    embedding = embedding_net(torch.randn(5, 2, *input_shape))
    assert embedding.shape == (5, 20)


@pytest.mark.parametrize("normalization", [None, "layer"])
def test_cnn_embedding_accepts_tuple_kernel_size(normalization):
    """A per-dimension kernel_size gives the per-dimension output size."""
    embedding_net = CNNEmbedding(
        (16, 16),
        kernel_size=(3, 5),  # pyright: ignore[reportArgumentType]
        normalization=normalization,
    )
    assert embedding_net(torch.randn(4, 1, 16, 16)).shape == (4, 20)


def test_cnn_embedding_default_keeps_plain_layers():
    """Default arguments keep the layer list, so old state_dicts still load."""
    keys = set(CNNEmbedding((32, 32)).cnn_subnet.state_dict())
    assert keys == {"0.weight", "0.bias", "3.weight", "3.bias"}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"normalization": "instance"}, "normalization must be"),
        ({"normalization": "group"}, "requires num_groups"),
        ({"normalization": "group", "num_groups": 4}, "num_groups=4 must divide"),
        ({"normalization": "group", "num_groups": 0}, "at least 1"),
        ({"num_groups": 2}, "only used with normalization='group'"),
        ({"normalization": "layer", "num_groups": 2}, "only used with"),
    ],
)
def test_cnn_embedding_rejects_invalid_block_options(kwargs, match):
    """Invalid normalization or group count raise."""
    with pytest.raises(ValueError, match=match):
        CNNEmbedding((32,), **kwargs)


@pytest.mark.parametrize(
    ("out_channels", "normalization", "num_groups"),
    [([6], "group", 6), ([1], "layer", None)],
)
def test_cnn_embedding_rejects_single_value_norm_groups(
    out_channels, normalization, num_groups
):
    """A norm group of one value is always zero, so it must raise."""
    with pytest.raises(ValueError, match="holds a single value"):
        CNNEmbedding(
            (1,),
            out_channels_per_layer=out_channels,
            num_conv_layers=1,
            kernel_size=3,
            pool_kernel_size=1,
            normalization=normalization,
            num_groups=num_groups,
        )


def _batch_norm_cnn_of_spatial_size_one():
    return CNNEmbedding(
        (1,),
        out_channels_per_layer=[6],
        num_conv_layers=1,
        kernel_size=3,
        pool_kernel_size=1,
        normalization="batch",
    )


def _assert_probe_left_batch_norm_untouched(embedding_net, running_mean):
    batch_norm = embedding_net.cnn_subnet[1]
    assert embedding_net.training and batch_norm.training
    assert torch.equal(batch_norm.running_mean, running_mean)
    assert batch_norm.num_batches_tracked == 0


@pytest.mark.parametrize("model", ["maf", "mdn"])
def test_npe_builds_with_batch_norm_cnn_of_spatial_size_one(model):
    """Building NPE probes the embedding with one sample; batch norm must not fail."""
    embedding_net = _batch_norm_cnn_of_spatial_size_one()
    running_mean = embedding_net.cnn_subnet[1].running_mean.clone()

    posterior_nn(model, embedding_net=embedding_net)(
        torch.randn(10, 2), torch.randn(10, 1)
    )

    _assert_probe_left_batch_norm_untouched(embedding_net, running_mean)


def test_posterior_net_shape_check_leaves_batch_norm_untouched():
    """The trainer's shape check runs before the split; it must not train stats."""
    theta, x = torch.randn(10, 2), torch.randn(10, 1)
    embedding_net = _batch_norm_cnn_of_spatial_size_one()
    estimator = posterior_nn("maf", embedding_net=embedding_net)(theta, x)
    running_mean = embedding_net.cnn_subnet[1].running_mean.clone()

    check_posterior_net(estimator, theta.unsqueeze(0), x)

    _assert_probe_left_batch_norm_untouched(embedding_net, running_mean)


def test_shape_probe_draws_fresh_weights_for_lazy_layers():
    """Two lazy embeddings probed in a row must not get identical weights."""
    x = torch.randn(4, 3)
    first, second = nn.LazyLinear(5), nn.LazyLinear(5)
    get_numel(x, first)
    get_numel(x, second)
    assert not torch.equal(first.weight, second.weight)


def test_causal_cnn_embedding_rejects_dilation_list_longer_than_layers():
    """Extra dilations must raise instead of being silently dropped."""
    with pytest.raises(ValueError, match="dilation has 3 entries"):
        CausalCNNEmbedding(
            (64,), pool_kernel_size=2, num_conv_layers=2, dilation=[1, 2, 4]
        )


@pytest.mark.parametrize("input_shape", [(2,), (128,)])
@pytest.mark.parametrize("num_layers", [2, 4])
@pytest.mark.parametrize("num_hiddens", [32, 64])
@pytest.mark.parametrize("layer_norm", [True, False])
@pytest.mark.parametrize("activation", [nn.ReLU, nn.GELU])
def test_1d_fc_embedding_net(
    input_shape, num_layers, num_hiddens, layer_norm, activation
):
    embedding_net = FCEmbedding(
        input_shape[0], 20, num_layers, num_hiddens, layer_norm, activation
    )

    num_dim = input_shape[0]

    def simulator1d(theta):
        return torch.rand_like(theta) + theta

    if len(input_shape) == 1:
        simulator = simulator1d
        xo = torch.ones(1, *input_shape)

    prior = MultivariateNormal(torch.zeros(num_dim), torch.eye(num_dim))
    _test_embedding_forward_pass(embedding_net, input_shape, 20)
    _train_and_infer_with_embedding(prior, xo, simulator, embedding_net, "mdn", "NPE")


@pytest.mark.parametrize("input_shape", [(3, 30), (2, 3, 30)])
@pytest.mark.parametrize("modes", (4, 8))
@pytest.mark.parametrize("conv_channels", (8, 5))
@pytest.mark.parametrize("num_layers", (2, 3))
def test_spectral_conf_embedding(input_shape, modes, conv_channels, num_layers):
    n_points = input_shape[-1]
    in_channels = input_shape[-2]
    embedding_net = SpectralConvEmbedding(
        modes=modes,
        in_channels=in_channels,
        conv_channels=conv_channels,
        num_layers=num_layers,
    )

    def simulator(theta, input_shape=input_shape):
        x = torch.rand_like(theta) + theta
        return repeat_to_match_shape(x, input_shape)

    def repeat_to_match_shape(x, input_shape):
        batch_size = x.shape[0]  # First dimension is batch
        target_shape = (batch_size, *input_shape)
        x_expanded = x.view(batch_size, *([1] * (len(input_shape) - 1)), -1)
        return x_expanded.expand(target_shape)

    xo = torch.ones((1, n_points))
    xo = repeat_to_match_shape(xo, input_shape)

    prior = MultivariateNormal(torch.zeros(n_points), torch.eye(n_points))

    _test_embedding_forward_pass(embedding_net, input_shape, 2 * modes)
    _train_and_infer_with_embedding(prior, xo, simulator, embedding_net, "mdn", "NPE")


@pytest.mark.gpu
def test_spectral_conv_embedding_on_gpu():
    """The Fourier matrices follow the device of the input."""
    embedding_net = SpectralConvEmbedding(
        in_channels=2, modes=4, conv_channels=3, num_layers=2
    )
    x = torch.randn(3, 2, 16)
    expected = embedding_net(x)

    device = process_device("gpu")
    output = embedding_net.to(device)(x.to(device))

    assert torch.allclose(output.cpu(), expected, atol=1e-5)


BASE_CONFIG = {
    "pos_emb_base": 10e4,
    "rms_norm_eps": 1e-05,
    "mlp_activation": "gelu",
    "is_causal": True,
    "vit": False,
    "num_hidden_layers": 4,
    "num_attention_heads": 6,
    "num_key_value_heads": 6,
    "intermediate_size": 64,
    "ffn": "mlp",
    "head_dim": None,
    "feature_space_dim": 12 * 2,
    "attention_dropout": 0.5,
}


@pytest.mark.parametrize(
    "config",
    [
        {**BASE_CONFIG, "pos_emb": "rotary"},
        {**BASE_CONFIG, "pos_emb": "none"},
        {**BASE_CONFIG, "pos_emb": "positional"},
        {
            **BASE_CONFIG,
            "pos_emb": "positional",
            "ffn": "moe",
            "num_local_experts": 4,
            "num_experts_per_tok": 1,
        },
    ],
)
@pytest.mark.parametrize("seq_length", (24, 13, 5))
def test_transformer_embedding(config, seq_length):
    embedding_net = TransformerEmbedding(**config)

    def simulator(theta):
        x = MultivariateNormal(
            loc=theta, covariance_matrix=0.5 * torch.eye(config["feature_space_dim"])
        )
        return x.sample().unsqueeze(1).repeat(1, seq_length, 1)

    xo = torch.ones(1, seq_length, config["feature_space_dim"])

    prior = MultivariateNormal(
        torch.zeros(config["feature_space_dim"]), torch.eye(config["feature_space_dim"])
    )
    _test_embedding_forward_pass(
        embedding_net,
        (seq_length, config["feature_space_dim"]),
        config["feature_space_dim"] // 2,
    )
    _train_and_infer_with_embedding(prior, xo, simulator, embedding_net, "mdn", "NPE")


@pytest.mark.parametrize(
    "config",
    (
        {
            **BASE_CONFIG,
            "vit": True,
            "image_size": 32,
            "patch_size": 8,
            "num_channels": 3,
        },
    ),
)
@pytest.mark.parametrize("img_shape", ((3, 32, 24), (3, 64, 64)))
def test_transformer_vitembedding(config, img_shape):
    embedding_net = TransformerEmbedding(**config)

    def simulator(theta):
        x = MultivariateNormal(
            loc=theta, covariance_matrix=0.5 * torch.eye(img_shape[0])
        )
        return (
            x.sample()
            .unsqueeze(-1)
            .unsqueeze(-1)
            .repeat(1, 1, img_shape[1], img_shape[2])
        )

    xo = torch.ones(1, img_shape[0], img_shape[1], img_shape[2])

    prior = MultivariateNormal(torch.zeros(img_shape[0]), torch.eye(img_shape[0]))

    _test_embedding_forward_pass(
        embedding_net,
        img_shape,
        config["feature_space_dim"] // 2,
    )
    _train_and_infer_with_embedding(prior, xo, simulator, embedding_net, "mdn", "NPE")


@pytest.mark.parametrize("seq_length", (10, 20))
def test_transformer_embedding_scalar_timeseries(seq_length):
    net = TransformerEmbedding(
        pos_emb="rotary",
        feature_space_dim=32,
        num_attention_heads=4,
        num_key_value_heads=4,
        vit=False,
        head_dim=None,
        intermediate_size=64,
        num_hidden_layers=2,
        attention_dropout=0.1,
    )

    def simulator(theta):
        batch = theta.shape[0]
        return torch.randn(batch, seq_length) + theta[:, 0:1]

    xo = torch.randn(1, seq_length)  # shape: (1, T)
    prior = MultivariateNormal(torch.zeros(1), torch.eye(1))

    _test_embedding_forward_pass(net, (seq_length,), 16)
    _train_and_infer_with_embedding(prior, xo, simulator, net, "mdn", "NPE")


def test_transformer_embedding_attention_mask_cache():
    """Repeated calls with a padding mask match uncached calls."""
    net = TransformerEmbedding(
        feature_space_dim=16,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=1,
    ).eval()
    x = torch.randn(3, 6, 16)
    mask = torch.ones(3, 6)
    padded = mask.clone()
    padded[:, 4:] = 0

    for attention_mask in (mask, mask, padded, None, padded, mask):
        out = net(x, attention_mask=attention_mask)
        expected = net(x, attention_mask=attention_mask, cache_attention_mask=False)
        assert torch.allclose(out, expected)


def _train_and_infer_with_embedding(
    prior: utils.BoxUniform | MultivariateNormal,
    xo: Tensor,
    simulator: Callable,
    net: nn.Module,
    model: str,
    method: str,
    posterior_parameters: MCMCPosteriorParameters | None = None,
):
    """Train a small inference pipeline and smoke test posterior sampling."""

    builders = {"NPE": posterior_nn, "NLE": likelihood_nn, "NRE": classifier_nn}
    trainers = {"NPE": NPE, "NLE": NLE, "NRE": NRE}

    num_simulations = 100
    theta = prior.sample(torch.Size((num_simulations,)))
    x = simulator(theta)

    net_key = "embedding_net_x" if method == "NRE" else "embedding_net"
    estimator = builders[method](model=model, **{net_key: net})

    trainer_key = "classifier" if method == "NRE" else "density_estimator"
    trainer = trainers[method](
        prior,
        **{trainer_key: estimator},
        show_progress_bars=False,
    )

    original = [p.detach().clone() for p in net.parameters()]

    _ = trainer.append_simulations(theta, x).train(max_num_epochs=2)

    assert any(
        not torch.equal(o, p) for o, p in zip(original, net.parameters(), strict=True)
    ), "Embedding net params unchanged, gradients did not flow."

    posterior = trainer.build_posterior(
        posterior_parameters=posterior_parameters
    ).set_default_x(xo)

    s = posterior.sample((1,))
    _ = posterior.potential(s)


def _test_embedding_forward_pass(
    net: nn.Module, input_shape: tuple, expected_output_dim: int
):
    """Fast test that embedding produces correct output shape."""
    x = torch.randn(4, *input_shape)
    output = net(x)
    assert output.shape == (4, expected_output_dim)
    assert torch.isfinite(output).all(), "Embedding output contains NaN or Inf"


@pytest.mark.parametrize("input_shape", [(32,), (64,)])
@pytest.mark.parametrize("num_channels", (1, 2, 3))
def test_1d_causal_cnn_embedding_net(input_shape, num_channels):
    embedding_net = CausalCNNEmbedding(
        input_shape, in_channels=num_channels, pool_kernel_size=2, output_dim=20
    )

    num_dim = input_shape[0]

    def simulator2d(theta):
        x = MultivariateNormal(
            loc=theta, covariance_matrix=0.5 * torch.eye(num_dim)
        ).sample()
        x = x.unsqueeze(2).repeat(1, 1, input_shape[1])
        if num_channels > 1:
            x = x.unsqueeze(1).repeat(
                1, num_channels, *[1 for _ in range(len(input_shape))]
            )
        return x

    def simulator1d(theta):
        x = torch.rand_like(theta) + theta
        if num_channels > 1:
            x = x.unsqueeze(1).repeat(
                1, num_channels, *[1 for _ in range(len(input_shape))]
            )
        return x

    if len(input_shape) == 1:
        simulator = simulator1d
        xo = torch.ones(1, num_channels, *input_shape).squeeze(1)
    else:
        simulator = simulator2d
        xo = torch.ones(1, num_channels, *input_shape).squeeze(1)

    prior = MultivariateNormal(torch.zeros(num_dim), torch.eye(num_dim))

    _test_embedding_forward_pass(embedding_net, (num_channels, *input_shape), 20)
    _train_and_infer_with_embedding(prior, xo, simulator, embedding_net, "mdn", "NPE")


@pytest.mark.slow
def test_npe_with_with_iid_embedding_varying_num_trials(trial_factor=50):
    """Test inference accuracy with embeddings for varying number of trials.

    Test c2st accuracy and permutation invariance for up to 20 trials.
    """
    num_dim = 2
    max_num_trials = 20
    prior = torch.distributions.MultivariateNormal(
        torch.zeros(num_dim), torch.eye(num_dim)
    )

    # Scale number of training samples with num_trials.
    num_thetas = 5000 + trial_factor * max_num_trials

    theta = prior.sample(sample_shape=torch.Size((num_thetas,)))
    num_trials = torch.randint(1, max_num_trials + 1, size=(num_thetas,))

    # simulate iid x, pad smaller number of trials with nans.
    x = ones(num_thetas, max_num_trials, 2) * float("nan")

    for i in range(num_thetas):
        th = theta[i].repeat(num_trials[i], 1)
        x[i, : num_trials[i]] = torch.randn_like(th) + th

    # build embedding net
    output_dim = 5
    single_trial_net = FCEmbedding(input_dim=num_dim, output_dim=output_dim)
    embedding_net = PermutationInvariantEmbedding(
        single_trial_net,
        trial_net_output_dim=output_dim,
        output_dim=output_dim,
        aggregation_fn="sum",
    )

    # test embedding net
    assert embedding_net(x[:3]).shape == (3, output_dim)

    density_estimator = posterior_nn(
        model="mdn",
        embedding_net=embedding_net,
        z_score_theta="independent",
    )
    inference = NPE(prior, density_estimator=density_estimator)

    # do not exclude invalid x, as we padded with nans.
    _ = inference.append_simulations(theta, x, exclude_invalid_x=False).train(
        training_batch_size=100
    )
    posterior = inference.build_posterior()

    num_samples = 1000
    # test different number of trials
    num_test_trials = torch.linspace(1, max_num_trials, 5, dtype=torch.int)
    for num_trials in num_test_trials:
        # x_o must have the same number of trials as x, thus we pad with nans.
        x_o = ones(1, max_num_trials, num_dim) * float("nan")
        x_o[:, :num_trials] = 0.0

        # get reference samples from true posterior
        reference_samples = true_posterior_linear_gaussian_mvn_prior(
            x_o[0, :num_trials, :],  # omit nans
            likelihood_shift=torch.zeros(num_dim),
            likelihood_cov=torch.eye(num_dim),
            prior_cov=prior.covariance_matrix,
            prior_mean=prior.loc,
        ).sample((num_samples,))

        # test inference accuracy and permutation invariance
        num_repeats = 2
        for _ in range(num_repeats):
            trial_permuted_x_o = x_o[:, torch.randperm(x_o.shape[1]), :]
            samples = posterior.sample((num_samples,), x=trial_permuted_x_o)
            check_c2st(
                samples, reference_samples, alg=f"iid-NPE with {num_trials} trials"
            )


@pytest.mark.parametrize("aggregation_fn", ("mean", "sum"))
def test_permutation_invariant_embedding_ignores_padding_per_observation(
    aggregation_fn,
):
    """Padded trials are ignored per observation, independent of the batch."""
    embedding = PermutationInvariantEmbedding(
        FCEmbedding(input_dim=2, output_dim=4),
        trial_net_output_dim=4,
        aggregation_fn=aggregation_fn,
    )
    x = torch.randn(2, 3, 2)
    x[0, 1:] = float("nan")

    batched = embedding(x)

    # Batched and single-observation float32 sums differ by rounding (~1e-7).
    assert torch.allclose(batched[0], embedding(x[:1, :1])[0], atol=1e-6)
    assert torch.allclose(batched[1], embedding(x[1:])[0], atol=1e-6)


@pytest.mark.parametrize("num_trials", (1, 3))
def test_permutation_invariant_embedding_applies_trial_net_to_each_trial(num_trials):
    """The trial_net gets (batch, input_dim), which a CNN needs, unlike an MLP."""
    trial_net = CNNEmbedding(input_shape=(32,), output_dim=4)
    embedding = PermutationInvariantEmbedding(trial_net, trial_net_output_dim=4)
    x = torch.randn(5, num_trials, 32)

    aggregate = sum(trial_net(x[:, i]) for i in range(num_trials))
    log_trial_count = torch.full((5, 1), math.log1p(num_trials))
    expected = embedding.fc_subnet(torch.cat([aggregate, log_trial_count], dim=1))
    assert torch.allclose(embedding(x), expected, atol=1e-5)


def test_permutation_invariant_embedding_padding_keeps_batch_norm_statistics():
    """Padded trials change neither the embedding nor the running statistics."""
    trial_net = CNNEmbedding(input_shape=(32,), output_dim=4, normalization="batch")
    embedding = PermutationInvariantEmbedding(trial_net, trial_net_output_dim=4)
    embedding_padded = deepcopy(embedding)
    x = torch.randn(5, 2, 32)
    x_padded = torch.cat([x, torch.full((5, 3, 32), float("nan"))], dim=1)

    # Modules are in training mode, so batch norm uses and updates batch statistics.
    assert torch.allclose(embedding_padded(x_padded), embedding(x), atol=1e-5)
    buffers = dict(embedding.named_buffers())
    assert any("running_mean" in name for name in buffers)
    for name, buffer in embedding_padded.named_buffers():
        assert torch.allclose(buffer, buffers[name], atol=1e-6), name


def test_permutation_invariant_embedding_without_any_real_trial():
    """A batch of only padded trials gets a zero aggregate, also with a CNN."""
    embedding = PermutationInvariantEmbedding(
        CNNEmbedding(input_shape=(32,), output_dim=4), trial_net_output_dim=4
    )
    with pytest.warns(UserWarning, match="only padded trials"):
        output = embedding(torch.full((2, 3, 32), float("nan")))
    assert torch.allclose(output, embedding.fc_subnet(torch.zeros(2, 5)), atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_permutation_invariant_embedding_aggregates_in_float32(dtype):
    """Half-precision trial embeddings are promoted before the aggregation."""
    embedding = PermutationInvariantEmbedding(nn.Identity(), trial_net_output_dim=2)
    x = torch.randn(3, 4, 2, dtype=dtype)
    x[0, 2:] = float("nan")
    assert torch.allclose(embedding(x), embedding(x.float()), atol=1e-6)


def test_permutation_invariant_embedding_appends_log_trial_count():
    """The fc_subnet gets log(1 + N) of the real trials, not N of order 100."""
    embedding = PermutationInvariantEmbedding(
        FCEmbedding(input_dim=2, output_dim=4), trial_net_output_dim=4
    )
    fc_inputs = []
    embedding.fc_subnet.register_forward_hook(
        lambda _module, inputs, _output: fc_inputs.append(inputs[0])
    )
    x = torch.randn(2, 100, 2)
    x[1, 10:] = float("nan")

    embedding(x)

    expected = torch.log1p(torch.tensor([100.0, 10.0]))
    assert torch.allclose(fc_inputs[0][:, -1], expected)


@pytest.mark.parametrize(
    "pattern", ("padded_trial", "partially_nan_trial", "no_real_trial")
)
def test_permutation_invariant_embedding_warns_on_invalid_padding(pattern):
    """NaN outside whole padded trials must not silently become data; warn once."""
    trial_net_output_dim = 4
    embedding = PermutationInvariantEmbedding(
        FCEmbedding(input_dim=2, output_dim=trial_net_output_dim),
        trial_net_output_dim=trial_net_output_dim,
        aggregation_fn="mean",
    )
    x = torch.randn(2, 3, 2)
    x[0, 1:] = float("nan")
    if pattern == "partially_nan_trial":
        x[1, 0, 0] = float("nan")
    elif pattern == "no_real_trial":
        x[1] = float("nan")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = embedding(x)
        embedding(x)

    issued = [w for w in caught if "should only mark padded trials" in str(w.message)]
    assert len(issued) == (0 if pattern == "padded_trial" else 1)
    if pattern == "no_real_trial":
        # Zero aggregate and zero trial count; "mean" must not divide by zero.
        fc_input = torch.zeros(1, trial_net_output_dim + 1)
        assert torch.allclose(output[1], embedding.fc_subnet(fc_input)[0], atol=1e-6)


def test_permutation_invariant_embedding_rejects_inf():
    """Inf in a real trial raises instead of passing as a huge finite embedding."""
    embedding = PermutationInvariantEmbedding(
        FCEmbedding(input_dim=2, output_dim=4), trial_net_output_dim=4
    )
    x = torch.randn(2, 3, 2)
    x[0, 1, 0] = float("inf")
    x[:, 2] = float("nan")

    with pytest.raises(ValueError, match="Input contains inf"):
        embedding(x)


@pytest.mark.parametrize("input_shape", [(32, 32), (32, 64), (111, 111)])
@pytest.mark.parametrize("num_channels", (1, 2, 3))
@pytest.mark.parametrize("change_c_mode", ["conv", "zeros"])
@pytest.mark.parametrize("n_stages", [1, 3, 4])
@pytest.mark.slow
def test_2d_ResNet_cnn_embedding_net(
    input_shape, num_channels, change_c_mode, n_stages
):
    c_stages = [16, 32, 64, 128]
    blocks_per_stage = [2, 2, 2, 2]

    embedding_net = ResNetEmbedding2D(
        c_in=num_channels,
        n_stages=n_stages,
        change_c_mode=change_c_mode,
        c_out=20,
        c_stages=c_stages[:n_stages],
        blocks_per_stage=blocks_per_stage[:n_stages],
    )

    num_dim = input_shape[0]

    def simulator2d(theta):
        x = MultivariateNormal(
            loc=theta, covariance_matrix=0.5 * torch.eye(num_dim)
        ).sample()
        x = x.unsqueeze(2).repeat(1, 1, input_shape[1])
        if num_channels > 1:
            x = x.unsqueeze(1).repeat(
                1, num_channels, *[1 for _ in range(len(input_shape))]
            )
        return x

    simulator = simulator2d
    xo = torch.ones(1, num_channels, *input_shape).squeeze(1)

    prior = MultivariateNormal(torch.zeros(num_dim), torch.eye(num_dim))

    _test_embedding_forward_pass(embedding_net, (num_channels, *input_shape), 20)
    _train_and_infer_with_embedding(prior, xo, simulator, embedding_net, "mdn", "NPE")


def test_2d_resnet_embedding_optimizer_built_first_covers_head():
    """The head exists before the first call, so an optimizer built first trains it."""
    net = ResNetEmbedding2D(c_in=1, n_stages=1, blocks_per_stage=[1], c_stages=[4])
    optimizer = torch.optim.Adam(net.parameters())
    net(torch.randn(2, 1, 8, 8))
    optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert all(id(p) in optimized for p in net.parameters())


@pytest.mark.parametrize("input_shape", [(2,), (128,)])
@pytest.mark.parametrize("n_blocks", (1, 20))
@pytest.mark.parametrize("c_internal", (2, 20))
@pytest.mark.parametrize("c_hidden_final", (2, 20))
def test_1d_ResNet_fc_embedding_net(input_shape, n_blocks, c_internal, c_hidden_final):
    embedding_net = ResNetEmbedding1D(
        c_in=input_shape[0],
        c_out=20,
        n_blocks=n_blocks,
        c_internal=c_internal,
        c_hidden_final=c_hidden_final,
    )

    num_dim = input_shape[0]

    def simulator1d(theta):
        return torch.rand_like(theta) + theta

    if len(input_shape) == 1:
        simulator = simulator1d
        xo = torch.ones(1, *input_shape)

    prior = MultivariateNormal(torch.zeros(num_dim), torch.eye(num_dim))

    _test_embedding_forward_pass(embedding_net, input_shape, 20)
    _train_and_infer_with_embedding(prior, xo, simulator, embedding_net, "mdn", "NPE")


requires_lru_scan = pytest.mark.skipif(
    not _SCAN_SUPPORTED, reason="The LRU scan mode needs a newer torch."
)
LRU_MODES = ["loop", pytest.param("scan", marks=requires_lru_scan)]


@pytest.mark.parametrize("mode", LRU_MODES)
@pytest.mark.parametrize(
    "bidirectional", [True, False], ids=["one-directional", "bi-directional"]
)
@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:Torchinductor")
def test_lru_isolated(
    bidirectional: bool,
    mode: str,
    input_dim: int = 7,
    state_dim: int = 11,
    r_min: float = 0.1,
    r_max: float = 1.0,
    phase_max: float = 2 * torch.pi,
    batch_size: int = 16,
    sequence_len: int = 50,
):
    """Run some random data through an LRU layer."""
    lru = LRU(
        input_dim=input_dim,
        state_dim=state_dim,
        r_min=r_min,
        r_max=r_max,
        phase_max=phase_max,
        bidirectional=bidirectional,
        mode=mode,
    )

    x = torch.randn(batch_size, sequence_len, input_dim)

    y = lru(x)
    assert isinstance(y, Tensor)
    assert torch.is_floating_point(y), "Output tensor is not a real tensor"
    assert y.shape == (batch_size, sequence_len, input_dim)


@pytest.mark.parametrize(
    "bidirectional", [True, False], ids=["one-directional", "bi-directional"]
)
@pytest.mark.parametrize("mode", LRU_MODES)
@pytest.mark.parametrize(
    "apply_input_normalization",
    [True, False],
    ids=["input-normalization", "no-input-normalization"],
)
@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:Torchinductor")
def test_lru_block_isolated(
    bidirectional: bool,
    mode: str,
    apply_input_normalization: bool,
    hidden_dim: int = 7,
    state_dim: int = 11,
    r_min: float = 0.5,
    r_max: float = 1.0,
    phase_max: float = 2 * torch.pi,
    dropout: float = 0.5,
    batch_size: int = 16,
    sequence_len: int = 50,
):
    """Run some random data through an LRUBlock."""

    lru_block = LRUBlock(
        hidden_dim=hidden_dim,
        state_dim=state_dim,
        r_min=r_min,
        r_max=r_max,
        phase_max=phase_max,
        bidirectional=bidirectional,
        mode=mode,
        dropout=dropout,
        apply_input_normalization=apply_input_normalization,
    )

    x = torch.randn(batch_size, sequence_len, hidden_dim)

    y = lru_block(x)
    assert isinstance(y, Tensor)
    assert torch.is_floating_point(y), "Output tensor is not a real tensor"
    assert y.shape == (batch_size, sequence_len, hidden_dim)


@pytest.mark.parametrize(
    "bidirectional", [True, False], ids=["one-directional", "bi-directional"]
)
@pytest.mark.parametrize("mode", LRU_MODES)
@pytest.mark.parametrize(
    "aggregate_fcn", ["last_step", "mean"], ids=["last-step", "mean"]
)
@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:Torchinductor")
def test_lru_embedding_net_isolated(
    bidirectional: bool,
    mode: str,
    aggregate_fcn: str,
    output_dim: int = 5,
    input_dim: int = 7,
    state_dim: int = 11,
    hidden_dim: int = 19,
    num_blocks: int = 2,
    r_min: float = 0.0,
    r_max: float = 1.0,
    phase_max: float = 2 * torch.pi,
    dropout: float = 0.5,
    batch_size: int = 16,
    sequence_len: int = 50,
):
    """Run some random data through an LRUEmbedding network."""
    embedding_net = LRUEmbedding(
        input_dim=input_dim,  # = observation_dim
        output_dim=output_dim,
        state_dim=state_dim,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        r_min=r_min,
        r_max=r_max,
        phase_max=phase_max,
        bidirectional=bidirectional,
        mode=mode,
        dropout=dropout,
        apply_input_normalization=True,
        aggregate_fcn=aggregate_fcn,
    )

    x = torch.randn(batch_size, sequence_len, input_dim)

    x_embed = embedding_net(x)
    assert isinstance(x_embed, Tensor)
    assert torch.is_floating_point(x_embed), "Output tensor is not a real tensor"
    assert x_embed.shape == (batch_size, output_dim)


@pytest.mark.parametrize("aggregate_fcn", ["last_step", "mean"])
def test_lru_embedding_net_is_picklable(aggregate_fcn: str):
    """Every aggregation preset must survive pickling, since posteriors get pickled."""
    embedding_net = LRUEmbedding(
        input_dim=3, output_dim=4, num_blocks=1, aggregate_fcn=aggregate_fcn
    )
    x = torch.randn(2, 5, 3)

    reloaded = pickle.loads(pickle.dumps(embedding_net))

    assert torch.allclose(reloaded(x), embedding_net(x))


def test_lru_pipeline(embedding_feat_dim: int = 17):
    """Smoke-test an entire pipeline run using the LRU embedding."""

    def _simulator(thetas: Tensor, num_time_steps=500, dt=0.002, eps=0.05) -> Tensor:
        """Create a simple simulator for a one-mass dampened spring system."""
        assert thetas.shape[-1] == 2, "Expected 2 parameters: k, d"
        init_state = torch.tensor([[0.2], [0.5]])

        xs = []
        # Create the matrices for the ODE, given the parameters.
        k, d = thetas
        m = 1.0
        omega = torch.sqrt(k / m)  # eigen frequency [Hz]
        zeta = d / (2.0 * torch.sqrt(m * k))  # damping ratio [-]
        A = torch.tensor([[0, 1], [-(omega**2), -2.0 * zeta * omega]])
        B = torch.tensor([[0], [1.0 / m]])

        # Set a fixed initial position and velocity.
        x = init_state.clone()
        u = torch.tensor([[1.3]])

        # Simulate.
        for _ in range(num_time_steps):
            # Compute the ODE's right hand side.
            x_dot = A @ x + B @ u

            # Integrate one step (forward Euler Maruyama).
            x = x + x_dot * dt + eps * math.sqrt(dt) * torch.randn((2, 1))
            xs.append(x.T.clone())

        return torch.cat(xs, dim=0)

    traj = _simulator(torch.tensor([15.0, 0.7]))
    assert traj.shape == (500, 2)

    # Create the embedding.
    embedding_net = LRUEmbedding(input_dim=2, output_dim=embedding_feat_dim)

    # DSt prior distribution for the parameters.
    prior = utils.BoxUniform(
        low=torch.tensor([10.0, 0.5]), high=torch.tensor([20.0, 1.0])
    )

    # Make a SBI-wrapper on the simulator object for compatibility.
    prior, _, prior_returns_numpy = process_prior(prior)
    simulator_wrapper = process_simulator(_simulator, prior, prior_returns_numpy)
    check_sbi_inputs(simulator_wrapper, prior)

    # Instantiate the neural density estimator.
    neural_posterior = posterior_nn(model="maf", embedding_net=embedding_net)

    # Setup the inference procedure with NPE.
    inferer = NPE(prior=prior, density_estimator=neural_posterior)

    # Run the inference procedure on one round.
    theta, x = simulate_for_sbi(simulator_wrapper, prior, num_simulations=10)
    density_estimator = inferer.append_simulations(theta, x).train(
        training_batch_size=5, max_num_epochs=3
    )
    posterior = inferer.build_posterior(density_estimator)

    # Generate posterior samples.
    true_parameter = torch.tensor([15.0, 0.7])
    x_observed = _simulator(true_parameter)
    samples = posterior.set_default_x(x_observed).sample((10,))

    assert samples.shape == (10, 2)


@requires_lru_scan
@pytest.mark.filterwarnings("ignore:Torchinductor")
def test_scan(
    input_dim: int = 3,
    output_dim: int = 3,
    state_dim: int = 4,
    hidden_dim: int = 2,
    batch_size: int = 5,
    sequence_len: int = 3,
):
    """Test the scan forward pass of the LRU layer, should be equal to the loop."""
    # causal
    torch.compiler.reset()
    embedding = LRUEmbedding(
        input_dim=input_dim,
        output_dim=output_dim,
        state_dim=state_dim,
        hidden_dim=hidden_dim,
        num_blocks=1,
        bidirectional=False,
    )
    x = torch.randn(batch_size, sequence_len, hidden_dim) * 0.1
    init_state = torch.zeros(batch_size, state_dim)
    y_scan = embedding.lru_blocks[0].lru._forward_scan(x, state=init_state)
    y_loop = embedding.lru_blocks[0].lru._forward_loop(x, state=init_state)
    assert torch.allclose(y_scan, y_loop, atol=1e-5)

    # causal non zero initial state
    torch.compiler.reset()
    embedding = LRUEmbedding(
        input_dim=input_dim,
        output_dim=output_dim,
        state_dim=state_dim,
        hidden_dim=hidden_dim,
        num_blocks=1,
        bidirectional=False,
    )
    x = torch.randn(batch_size, sequence_len, hidden_dim) * 0.1
    init_state = torch.randn(batch_size, state_dim)
    y_scan = embedding.lru_blocks[0].lru._forward_scan(x, state=init_state)
    y_loop = embedding.lru_blocks[0].lru._forward_loop(x, state=init_state)
    assert torch.allclose(y_scan, y_loop, atol=1e-5)

    # bidirectional
    torch.compiler.reset()
    embedding = LRUEmbedding(
        input_dim=input_dim,
        output_dim=output_dim,
        state_dim=state_dim,
        hidden_dim=hidden_dim,
        num_blocks=1,
        bidirectional=True,
    )
    x = torch.randn(batch_size, sequence_len, hidden_dim) * 0.1
    init_state = torch.zeros(batch_size, state_dim * 2)
    y_scan = embedding.lru_blocks[0].lru._forward_scan(x, state=init_state)
    y_loop = embedding.lru_blocks[0].lru._forward_loop(x, state=init_state)
    assert torch.allclose(y_scan, y_loop, atol=1e-5)

    # bidirectional non zero initial state
    torch.compiler.reset()
    embedding = LRUEmbedding(
        input_dim=input_dim,
        output_dim=output_dim,
        state_dim=state_dim,
        hidden_dim=hidden_dim,
        num_blocks=1,
        bidirectional=True,
    )
    x = torch.randn(batch_size, sequence_len, hidden_dim) * 0.1
    init_state = torch.randn(batch_size, state_dim * 2)
    y_scan = embedding.lru_blocks[0].lru._forward_scan(x, state=init_state)
    y_loop = embedding.lru_blocks[0].lru._forward_loop(x, state=init_state)
    assert torch.allclose(y_scan, y_loop, atol=1e-5)

    torch.compiler.reset()


LRU_DEFAULTS = dict(
    input_dim=4,
    state_dim=8,
    r_min=0.0,
    r_max=1.0,
    phase_max=torch.pi,
    bidirectional=False,
    mode="loop",
)


def test_lru_rejects_invalid_state_dim():
    """The check read `input_dim`, so an invalid `state_dim` passed silently."""
    with pytest.raises(ValueError, match="state_dim"):
        LRU(**{**LRU_DEFAULTS, "state_dim": -5})


def test_lru_forward_rejects_invalid_mode():
    """`forward()`'s `match mode` must stay in sync with the constructor."""
    layer = LRU(**LRU_DEFAULTS)

    with pytest.raises(ValueError, match="mode"):
        layer.forward(torch.randn(2, 6, LRU_DEFAULTS["input_dim"]), mode="invalid")
