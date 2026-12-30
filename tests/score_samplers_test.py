# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

from __future__ import annotations

import math
import warnings
from typing import Tuple

import pytest
import torch
from torch import Tensor
from torch.distributions import Gamma, Independent, MultivariateNormal, Normal, Uniform

from sbi.inference.posteriors import VectorFieldPosterior
from sbi.inference.potentials.vector_field_adaptor import (
    AffineClassifierFreeGuidance,
    AffineClassifierFreeGuidanceConfig,
    CombinedIIDScore,
    FactorizedNPEScoreFunction,
    GaussCorrectedScoreFn,
    IntervalGuidance,
    IntervalGuidanceConfig,
    JacCorrectedScoreFn,
    PriorGuide,
    PriorGuideConfig,
    UniversalGuidance,
    UniversalGuidanceConfig,
    compute_score,
    ensure_lam_positive_definite,
)
from sbi.inference.potentials.vector_field_potential import (
    vector_field_estimator_based_potential,
)
from sbi.neural_nets import posterior_flow_nn, posterior_score_nn
from sbi.samplers.score import Diffuser
from sbi.samplers.score.correctors import get_corrector
from sbi.samplers.score.predictors import get_predictor
from sbi.simulators.linear_gaussian import true_posterior_linear_gaussian_mvn_prior
from sbi.utils import BoxUniform, MultipleIndependent
from sbi.utils.vector_field_utils import (
    VectorFieldNet,
    add_diag_or_dense,
    solve_diag_or_dense,
)


def build_random_priors(num_dim: int):
    # Diag normal prior
    prior1 = Independent(Normal(torch.zeros(num_dim), torch.ones(num_dim)), 1)
    # Uniform prior
    prior2 = Independent(Uniform(torch.zeros(num_dim), torch.ones(num_dim)), 1)
    prior2_2 = BoxUniform(torch.zeros(num_dim), torch.ones(num_dim))
    # Multivariate normal prior
    prior3 = MultivariateNormal(torch.zeros(num_dim), torch.eye(num_dim))
    # Gamma prior - analytical not implemented but should fall back to general case
    prior4 = Independent(Gamma(torch.ones(num_dim), torch.ones(num_dim)), 1)
    # Multiple independent prior
    if num_dim == 1:
        prior5 = Independent(Normal(torch.zeros(1), torch.ones(1)), 1)
    else:
        prior5 = MultipleIndependent([
            Normal(torch.zeros(1), torch.ones(1)) for _ in range(num_dim)
        ])

    priors = [prior1, prior2, prior2_2, prior3, prior4, prior5]

    return priors


@pytest.mark.parametrize("sde_type", ["vp", "ve", "subvp"])
@pytest.mark.parametrize(
    "iid_method",
    [
        "fnpe",
        "gauss",
        "auto_gauss",
        "jac_gauss",
    ],
)
@pytest.mark.parametrize("num_dim", [1, 2, 3])
def test_score_fn_iid_on_different_priors(sde_type, iid_method, num_dim):
    """Test that the iid methods work with the most common priors that are used in
    practice (or are implemented in this library).

    This is mostly because "gauss" based methods do need to perform analytical
    integration over the prior (which is automatically done in this library). It ensures
    that it doesn't lead to any errors, but does not test the correctness of the
    integration!
    """
    mean0 = torch.zeros(num_dim)
    std0 = torch.ones(num_dim)
    score_fn = _build_gaussian_score_estimator(sde_type, (num_dim,), mean0, std0)

    priors = build_random_priors(num_dim)
    x_o_iid = torch.ones((5, 1))
    score_fn = score_fn.bind(x_o_iid, x_is_iid=True, iid_method=iid_method)
    inputs = torch.ones((1, 1, num_dim))
    time = torch.ones(1)
    for prior in priors:
        score_fn.prior = prior
        output = score_fn.gradient(inputs, time=time)

        assert output.shape == (1, 1, num_dim), (
            f"Expected shape {(1, 1, num_dim)}, got {output.shape}"
        )
        assert torch.isfinite(output).all(), "Output contains non-finite values"


@pytest.mark.parametrize("sde_type", ["vp", "ve", "subvp"])
@pytest.mark.parametrize(
    "guidance_method",
    [
        ("affine_classifier_free", {"likelihood_scale": 0.1}),
        ("affine_classifier_free", {"likelihood_scale": 10.0, "prior_scale": 1.0}),
        (
            "affine_classifier_free",
            {
                "likelihood_scale": 0.1,
                "prior_scale": 1.0,
                "prior_shift": 1.0,
                "likelihood_shift": 1.0,
            },
        ),
        ("universal", {"guidance_fn": lambda x, t, y, z: x}),
        (
            "universal",
            {
                "guidance_fn": lambda x, t, y, z: x + 1.0,
                "guidance_fn_score": lambda x, t, y, z: x,
            },
        ),
        ("interval", {"lower_bound": 0.0, "upper_bound": 1.0}),
        ("interval", {"lower_bound": None, "upper_bound": 1.0}),
        ("interval", {"lower_bound": -1.0, "upper_bound": None}),
    ],
)
@pytest.mark.parametrize("num_dim", [1, 2, 3])
def test_score_fn_guidance_general(sde_type, guidance_method, num_dim):
    """ """
    mean0 = torch.zeros(num_dim)
    std0 = torch.ones(num_dim)
    score_fn = _build_gaussian_score_estimator(sde_type, (num_dim,), mean0, std0)
    x_o = torch.ones((1, 1))
    guidance_name, guidance_params = guidance_method
    score_fn = score_fn.bind(
        x_o, guidance_method=guidance_name, guidance_params=guidance_params
    )
    inputs = torch.ones((1, 1, num_dim))
    time = torch.ones(1)

    priors = build_random_priors(num_dim)
    for prior in priors:
        score_fn.prior = prior
        output = score_fn.gradient(inputs, time=time)

    assert output.shape == (1, 1, num_dim), (
        f"Expected shape {(1, 1, num_dim)}, got {output.shape}"
    )
    assert torch.isfinite(output).all(), "Output contains non-finite values"


@pytest.mark.parametrize("estimator_type", ["ve", "fmpe"])
@pytest.mark.parametrize("guidance", ["affine_classifier_free", "universal"])
def test_neutral_guidance_returns_the_score(estimator_type, guidance):
    """Guidance that changes nothing returns the score, not FMPE's velocity."""
    num_dim = 2
    prior = MultivariateNormal(torch.zeros(num_dim), torch.eye(num_dim))
    theta = prior.sample((100,))
    x = theta + 0.1 * torch.randn_like(theta)
    estimator = _build_estimator(estimator_type, theta, x)
    # The zero-initialized output layer would make the net output zero.
    for parameter in estimator.net.parameters():
        torch.nn.init.normal_(parameter, std=0.1)

    if guidance == "affine_classifier_free":
        guided = AffineClassifierFreeGuidance(
            estimator, prior, AffineClassifierFreeGuidanceConfig()
        )
    else:
        guided = UniversalGuidance(
            estimator,
            prior,
            UniversalGuidanceConfig(
                guidance_fn=lambda input, condition, m, std: input.sum(-1) * 0.0,
                guidance_fn_score=lambda input, condition, m, std: input * 0.0,
            ),
        )

    inputs, conditions = torch.randn(4, num_dim), torch.randn(4, num_dim)
    time = torch.tensor([0.5])
    with torch.no_grad():
        torch.testing.assert_close(
            guided.score(inputs, conditions, time),
            estimator.score(inputs, conditions, time),
        )


@pytest.mark.parametrize("covariance_type", ["diag", "full"])
def test_prior_guide_score_does_not_depend_on_the_batch_layout(covariance_type):
    """The sampler passes inputs of shape (samples, 1, dim) to the guidance."""
    train_prior = MultivariateNormal(torch.zeros(2), torch.eye(2))
    test_prior = MultivariateNormal(torch.ones(2), 0.5 * torch.eye(2))
    theta = train_prior.sample((100,))
    estimator = posterior_score_nn(sde_type="ve")(theta, theta)
    guidance = PriorGuide(
        estimator,
        train_prior,
        PriorGuideConfig(
            train_prior=train_prior,
            test_prior=test_prior,
            K=2,
            covariance_type=covariance_type,
            num_steps=50,
        ),
    )
    inputs, conditions = torch.randn(5, 2), torch.randn(5, 2)
    time = torch.tensor([0.5])

    with torch.no_grad():
        torch.testing.assert_close(
            guidance(inputs[:, None], conditions[:, None], time)[:, 0],
            guidance(inputs, conditions, time),
        )


@pytest.mark.parametrize("estimator_type", ["ve", "vp", "fmpe"])
@pytest.mark.parametrize("num_observations", [1, 3])
def test_prior_guide_score_is_exact_for_gaussians(estimator_type, num_observations):
    """For posteriors N(8, 0.25) per observation, combined by `gauss` with the true
    precision, and the prior ratio N(0, 0.5), whose tail holds the posterior,
    prior_guide returns the exact score of the guided posterior."""
    prior = MultivariateNormal(torch.zeros(1), torch.eye(1))
    theta = torch.randn(100, 1)
    estimator = _build_estimator(estimator_type, theta, theta)
    _use_exact_gaussian_score(estimator, posterior_var=0.25)
    if num_observations > 1:
        precision = torch.full((1, 1), 4.0)
        estimator = CombinedIIDScore(
            estimator,
            GaussCorrectedScoreFn(estimator, prior, posterior_precision=precision),
        )
    guidance = PriorGuide(
        estimator,
        prior,
        PriorGuideConfig(train_prior=prior, test_prior=prior, K=1, num_steps=1),
    )
    guidance.weights, guidance.means, guidance.cov = (
        torch.ones(1),
        torch.zeros(1, 1),
        torch.full((1, 1), 0.5),
    )
    # Each observation multiplies the prior N(0, 1) by a likelihood of precision 3.
    posterior_precision = 1 + 3 * num_observations
    posterior_mean = num_observations * 8.0 * 4 / posterior_precision
    guided_var = 1 / (posterior_precision + 1 / 0.5)
    guided_mean = guided_var * posterior_precision * posterior_mean
    x_o = torch.full((num_observations, 1), 8.0)

    for time in (torch.tensor([0.05]), torch.tensor([0.5]), torch.tensor([0.9])):
        m, s = estimator.mean_t_fn(time), estimator.std_fn(time)
        theta = m * guided_mean + torch.tensor([-0.5, 0.0, 0.7]).reshape(3, 1, 1)
        exact = -(theta - m * guided_mean) / (m**2 * guided_var + s**2)
        torch.testing.assert_close(guidance(theta, x_o, time), exact, atol=1e-4, rtol=0)


@pytest.mark.parametrize("estimator_type", ["ve", "vp", "subvp", "fmpe"])
def test_interval_guidance_samples_the_truncated_posterior(estimator_type):
    """With the exact score of N(0, sd^2), a lower bound at 0 gives the half-normal."""
    posterior_sd = 0.5
    estimator = _build_estimator(
        estimator_type, torch.randn(100, 1), torch.randn(100, 1)
    )
    _use_exact_gaussian_score(estimator, posterior_sd**2)
    posterior = VectorFieldPosterior(
        estimator, MultivariateNormal(torch.zeros(1), torch.eye(1)), sample_with="sde"
    )
    samples = posterior.sample(
        (2000,),
        x=torch.zeros(1, 1),
        guidance_method="interval",
        guidance_params={"lower_bound": 0.0, "upper_bound": None},
        show_progress_bars=False,
    )

    half_normal_mean = posterior_sd * math.sqrt(2 / math.pi)
    half_normal_sd = posterior_sd * math.sqrt(1 - 2 / math.pi)
    # Measured over seeds: bias up to 0.04 sd, sd ratio from 0.97 to 1.04.
    assert abs(samples.mean() - half_normal_mean) < 0.06 * posterior_sd
    assert abs(samples.std() / half_normal_sd - 1) < 0.08


def test_interval_guidance_takes_one_bound_per_dimension():
    """Tensor bounds hold one bound per dimension; an infinite bound is no bound."""
    prior = MultivariateNormal(torch.zeros(2), torch.eye(2))
    theta = prior.sample((100,))
    estimator = posterior_score_nn(sde_type="vp")(theta, theta)
    inputs, x_o, time = 2 + torch.randn(5, 1, 2), torch.zeros(1, 2), torch.tensor([0.5])

    def guided_score(**bounds) -> Tensor:
        config = IntervalGuidanceConfig(**bounds)
        return IntervalGuidance(estimator, prior, config)(inputs, x_o, time)

    inf = float("inf")
    with torch.no_grad():
        per_dimension = guided_score(
            lower_bound=torch.tensor([-0.2, -inf]), upper_bound=torch.tensor([0.3, inf])
        )
        masked = guided_score(
            lower_bound=-0.2, upper_bound=0.3, mask=torch.tensor([True, False])
        )
    torch.testing.assert_close(per_dimension, masked)


@pytest.mark.parametrize("iid_method", ["fnpe", "gauss", "auto_gauss", "jac_gauss"])
def test_guidance_adjusts_the_combined_iid_posterior_once(iid_method):
    """A prior shift moves the score of three iid observations once, not three times."""
    estimator = _build_estimator("vp", torch.randn(100, 1), torch.randn(100, 1))
    _use_exact_gaussian_score(estimator, posterior_var=0.5)
    potential, _ = vector_field_estimator_based_potential(
        estimator, MultivariateNormal(torch.zeros(1), torch.eye(1))
    )
    budget = {"precision_est_budget": 100, "precision_initial_sampler_steps": 5}
    iid_kwargs = {
        "x_is_iid": True,
        "iid_method": iid_method,
        "iid_params": budget if iid_method == "auto_gauss" else None,
    }
    x_o, theta, time = torch.randn(3, 1), torch.randn(4, 1, 1), torch.tensor([0.4])

    plain = potential.bind(x_o, **iid_kwargs).gradient(theta, time)
    guided = potential.bind(
        x_o,
        guidance_method="affine_classifier_free",
        guidance_params={"prior_shift": 1.0},
        **iid_kwargs,
    ).gradient(theta, time)

    torch.testing.assert_close(guided - plain, torch.ones_like(plain))


@pytest.mark.parametrize(
    "num_trials, bind_kwargs, raises",
    (
        (1, {}, False),
        (
            1,
            {
                "guidance_method": "universal",
                "guidance_params": {
                    "guidance_fn": lambda x, c, m, s: -(x**2),
                    "guidance_fn_score": lambda x, c, m, s: -2 * x,
                },
            },
            False,
        ),
        (3, {"x_is_iid": True, "iid_method": "fnpe"}, True),
        (
            1,
            {
                "guidance_method": "prior_guide",
                "guidance_params": {
                    "train_prior": MultivariateNormal(torch.zeros(1), torch.eye(1)),
                    "test_prior": MultivariateNormal(torch.ones(1), torch.eye(1)),
                    "num_steps": 10,
                },
            },
            True,
        ),
    ),
)
def test_autograd_scores_refuse_inference_mode(num_trials, bind_kwargs, raises):
    """`torch.inference_mode()` silently drops autograd steps, so scores that need
    them (iid prior scores, autograd guidance) must raise; the others must work."""
    estimator = _build_estimator("vp", torch.randn(100, 1), torch.randn(100, 1))
    _use_exact_gaussian_score(estimator, posterior_var=0.5)
    potential, _ = vector_field_estimator_based_potential(
        estimator, MultivariateNormal(torch.zeros(1), torch.eye(1))
    )
    potential = potential.bind(torch.randn(num_trials, 1), **bind_kwargs)
    theta, time = torch.randn(4, 1, 1), torch.tensor([0.4])
    if raises:
        with torch.inference_mode(), pytest.raises(RuntimeError, match="no_grad"):
            potential.gradient(theta, time)
    else:
        with torch.inference_mode():
            score = potential.gradient(theta, time)
        torch.testing.assert_close(score, potential.gradient(theta, time))


def test_prior_score_errors_propagate():
    """Only a missing gradient or `log_prob` gives a zero prior score. Other errors
    must raise: a zero score would silently give wrong iid samples."""

    class BrokenPrior(MultivariateNormal):
        def log_prob(self, value):
            raise RuntimeError("wrong device")

    theta = torch.randn(4, 1, 2)
    for low in (-torch.ones(2), (-torch.ones(2)).requires_grad_()):
        score = compute_score(BoxUniform(low, torch.ones(2)), theta)
        torch.testing.assert_close(score, torch.zeros(4, 1, 2))
    with pytest.raises(RuntimeError, match="wrong device"):
        compute_score(BrokenPrior(torch.zeros(2), torch.eye(2)), theta)


def test_fnpe_is_deprecated():
    """Combining iid observations with fnpe warns; other uses do not."""
    score_fn = _build_gaussian_score_estimator("vp", (2,), torch.ones(2), torch.ones(2))
    with pytest.warns(FutureWarning, match="auto_gauss"):
        score_fn.bind(torch.ones((5, 1)), x_is_iid=True, iid_method="fnpe")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        score_fn.bind(torch.ones((5, 1)), x_is_iid=True)
        score_fn.bind(torch.ones((1, 1)), x_is_iid=True, iid_method="fnpe")


def test_gaussian_iid_methods_share_the_option_enable_lam_psd():
    """All Gaussian iid methods take `enable_lam_psd`; the old name of `jac_gauss`
    warns and does the same."""
    # The score of a posterior wider than the prior makes the correction necessary.
    estimator = _build_estimator("vp", torch.randn(100, 1), torch.randn(100, 1))
    _use_exact_gaussian_score(estimator, posterior_var=3.0)
    potential, _ = vector_field_estimator_based_potential(
        estimator, MultivariateNormal(torch.zeros(1), torch.eye(1))
    )
    x_o, theta, time = torch.randn(3, 1), torch.randn(4, 1, 1), torch.tensor([0.4])

    def score(iid_method, **iid_params):
        bound = potential.bind(
            x_o, x_is_iid=True, iid_method=iid_method, iid_params=iid_params
        )
        return bound.gradient(theta, time)

    budget = {"precision_est_budget": 100, "precision_initial_sampler_steps": 5}
    score("gauss", enable_lam_psd=False)
    score("auto_gauss", enable_lam_psd=False, **budget)
    disabled = score("jac_gauss", enable_lam_psd=False)
    assert not torch.allclose(disabled, score("jac_gauss"))
    with pytest.warns(FutureWarning, match="enable_lam_psd"):
        deprecated = score("jac_gauss", ensure_lam_psd=False)
    torch.testing.assert_close(deprecated, disabled)


@pytest.mark.parametrize(
    "num_trials, magnitude, prior_scale",
    (
        pytest.param(5, 1e7, 1.0, id="large-lam"),
        pytest.param(2048, 2.0**20, 2.0**20, id="many-trials"),
    ),
)
def test_ensure_lam_positive_definite_survives_float32_cancellation(
    num_trials, magnitude, prior_scale
):
    """`Lam` must stay invertible when the precision sum cancels to rank one.

    An absolute nugget of 0.01 is lost in float32, at the magnitude of `Lam` for
    `large-lam` and at the magnitude of each posterior precision for `many-trials`.
    """
    ones = torch.ones(2)
    prior_precision = prior_scale * torch.eye(2).expand(1, 1, 2, 2)
    # Chosen such that (1 - N) * prior + sum(posterior) = magnitude * ones ones^T.
    posterior_precision = (
        (magnitude * torch.outer(ones, ones) + (num_trials - 1) * prior_precision)
        / num_trials
    ).expand(1, num_trials, 2, 2)

    prior_precision, posterior_precision = ensure_lam_positive_definite(
        prior_precision, posterior_precision, num_trials, precision_nugget=0.01
    )
    lam = add_diag_or_dense(
        (1 - num_trials) * prior_precision,
        posterior_precision.sum(1, keepdim=True),
        batch_dims=2,
    ).squeeze(1)

    eigenvalues = torch.linalg.eigvalsh(lam)
    assert (eigenvalues[:, 0] / eigenvalues[:, -1] > 5e-6).all()
    assert torch.isfinite(solve_diag_or_dense(lam, torch.ones(1, 2), 1)).all()


def test_ensure_lam_positive_definite_survives_float32_cancellation_diagonal():
    """A diagonal `Lam` that cancels to zero must become positive.

    At a precision of 1e7, float32 cannot represent an absolute nugget of 0.01.
    """
    num_trials = 4
    prior_precision = torch.full((1, 1, 2), 2.0**24)
    # Chosen such that (1 - N) * prior + sum(posterior) = 0.
    posterior_precision = torch.full((1, num_trials, 2), 3 * 2.0**22)

    _, posterior_precision = ensure_lam_positive_definite(
        prior_precision, posterior_precision, num_trials, precision_nugget=0.01
    )
    lam = (1 - num_trials) * prior_precision + posterior_precision.sum(1, keepdim=True)

    assert (lam > 0).all()


def test_ensure_lam_positive_definite_keeps_well_conditioned_tall_data():
    """The guard changes a well-conditioned `Lam` by about one rounding unit per trial.

    The summed precisions are huge, `Lam` is not. Values are exact in float32.
    """
    num_trials, prior_precision_value = 2048, 2.0**20
    prior_precision = prior_precision_value * torch.eye(2).expand(1, 1, 2, 2)
    posterior_precision = (prior_precision_value + 1) * torch.eye(2)
    posterior_precision = posterior_precision.expand(1, num_trials, 2, 2)

    _, corrected = ensure_lam_positive_definite(
        prior_precision, posterior_precision, num_trials, precision_nugget=0.01
    )

    assert torch.allclose(corrected, posterior_precision, rtol=1e-6)


def test_ensure_lam_positive_definite_floor():
    """With `eigenvalue_floor`, a positive `Lam` eigenvalue below it is raised to it,
    the other eigenvalue stays, and every trial gets the same correction."""
    num_trials = 2
    basis = torch.linalg.qr(torch.randn(2, 2, dtype=torch.float64)).Q
    lam = basis @ torch.diag(torch.tensor([0.2, 3.0], dtype=torch.float64)) @ basis.mT
    prior_precision = torch.eye(2, dtype=torch.float64).expand(1, 1, 2, 2)
    posterior_precision = ((lam + prior_precision) / num_trials).expand(1, 2, 2, 2)

    _, corrected = ensure_lam_positive_definite(
        prior_precision,
        posterior_precision,
        num_trials,
        eigenvalue_floor=torch.tensor([1.0]),
    )

    corrected_lam = corrected.sum(1) - (num_trials - 1) * prior_precision[:, 0]
    eigenvalues = torch.linalg.eigvalsh(corrected_lam)
    assert torch.allclose(eigenvalues, torch.tensor([[1.0, 3.0]], dtype=torch.float64))
    # The correction is split equally over the trials.
    correction = corrected - posterior_precision
    assert torch.allclose(correction[:, 0], correction[:, 1])


@pytest.mark.parametrize("eigenvalue_floor", (None, 1.0))
def test_ensure_lam_positive_definite_gradient(eigenvalue_floor):
    """At a repeated eigenvalue of a mixed-sign `Lam`, the gradient of the correction
    matches central differences along a random symmetric perturbation (issue #2197).
    """
    num_trials, dtype = 3, torch.float64
    basis = torch.linalg.qr(torch.randn(3, 3, dtype=dtype)).Q
    lam = basis @ torch.diag(torch.tensor([-0.25, -0.25, 2.0], dtype=dtype)) @ basis.mT
    perturbation = torch.randn(3, 3, dtype=dtype)
    perturbation = perturbation + perturbation.mT
    prior_precision = torch.eye(3, dtype=dtype).expand(1, 1, 3, 3)

    def correction(step: float | Tensor) -> Tensor:
        # Such that (1 - N) * prior + sum(posterior) = lam + step * perturbation.
        posterior_sum = lam + step * perturbation + (num_trials - 1) * prior_precision
        posterior_precision = (posterior_sum / num_trials).expand(1, num_trials, 3, 3)
        _, corrected = ensure_lam_positive_definite(
            prior_precision,
            posterior_precision,
            num_trials,
            eigenvalue_floor=eigenvalue_floor,
        )
        return ((corrected - posterior_precision) * perturbation).sum()

    step = torch.zeros((), dtype=dtype, requires_grad=True)
    (derivative,) = torch.autograd.grad(correction(step), step)
    finite_difference = (correction(1e-5) - correction(-1e-5)) / 2e-5
    assert torch.allclose(derivative, finite_difference, rtol=1e-6)


@pytest.mark.parametrize("sde_type", ["vp", "ve", "subvp"])
@pytest.mark.parametrize("iid_method", ["gauss", "jac_gauss"])
@pytest.mark.parametrize("x_shape", [(2,), (2, 1)])
def test_iid_score_is_exact_for_linear_gaussian(sde_type, iid_method, x_shape):
    """`gauss` and `jac_gauss` must reproduce the exact iid posterior score.

    With exact single-trial scores, a Gaussian prior and a Gaussian likelihood, both
    methods (`gauss` given the true posterior precision) must reproduce the score of
    the diffused posterior given all trials, at every diffusion time, also for
    matrix-shaped observations. Runs in float64 so that the comparison is exact up to
    rounding on any CPU.
    """
    num_dim, num_trials = 2, 5
    dtype = torch.float64
    prior_mean = torch.zeros(num_dim, dtype=dtype)
    prior_cov = torch.eye(num_dim, dtype=dtype)
    likelihood_shift = -torch.ones(num_dim, dtype=dtype)
    likelihood_cov = 0.5 * torch.eye(num_dim, dtype=dtype)
    prior = MultivariateNormal(prior_mean, prior_cov)
    x_o = torch.randn(num_trials, num_dim, dtype=dtype)

    # Single-trial posterior N(A (x - shift) + b, S) of the linear Gaussian model.
    prior_precision = torch.inverse(prior_cov)
    likelihood_precision = torch.inverse(likelihood_cov)
    posterior_cov = torch.inverse(prior_precision + likelihood_precision)
    A = posterior_cov @ likelihood_precision
    b = posterior_cov @ prior_precision @ prior_mean

    def diffused_gaussian_score(theta, mean, cov, m, s):
        precision = torch.inverse(m**2 * cov + s**2 * torch.eye(num_dim, dtype=dtype))
        return -(theta - m * mean) @ precision

    estimator = posterior_score_nn(
        sde_type=sde_type, model=_ZeroNet(), embedding_net=torch.nn.Identity()
    )(prior.sample((100,)), torch.randn(100, *x_shape, dtype=dtype)).to(dtype)

    def exact_single_trial_score(input: Tensor, condition: Tensor, t: Tensor):
        mean = (condition.flatten(1) - likelihood_shift) @ A.T + b
        m, s = estimator.mean_t_fn(t), estimator.std_fn(t)
        return diffused_gaussian_score(input, mean, posterior_cov, m, s)

    estimator.score = exact_single_trial_score

    if iid_method == "gauss":
        score_fn = GaussCorrectedScoreFn(
            estimator,
            prior,
            posterior_precision=torch.inverse(posterior_cov),
        )
    else:
        score_fn = JacCorrectedScoreFn(estimator, prior)

    posterior = true_posterior_linear_gaussian_mvn_prior(
        x_o, likelihood_shift, likelihood_cov, prior_mean, prior_cov
    )
    for t in [estimator.t_min, 0.01, 0.1, 0.5, 0.9, estimator.t_max]:
        time = torch.tensor([t], dtype=dtype)
        m, s = estimator.mean_t_fn(time), estimator.std_fn(time)
        theta = m * posterior.mean + s * torch.randn(64, 1, num_dim, dtype=dtype)

        expected = diffused_gaussian_score(
            theta, posterior.mean, posterior.covariance_matrix, m, s
        )
        score = score_fn(theta, x_o.reshape(num_trials, *x_shape), time)
        assert torch.allclose(score, expected, rtol=1e-8), t


def test_jac_gauss_bounds_score_for_wrong_jacobian():
    """A trained Jacobian near the noise end can make one trial's I + s^2 J slightly
    negative, so that `Lam` nearly cancels to a small positive eigenvalue (1e-4 here).
    The floor raises it to m^2 / s^2, split equally over the trials' precisions; the
    score then follows in closed form."""
    num_dim, posterior_var = 2, 0.5
    prior = MultivariateNormal(torch.zeros(num_dim), torch.eye(num_dim))
    estimator = posterior_flow_nn()(prior.sample((100,)), torch.randn(100, num_dim))
    x_o = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
    time = torch.tensor([0.9])
    m, s = estimator.mean_t_fn(time), estimator.std_fn(time)
    inputs = s * torch.randn(64, 1, num_dim)
    _use_exact_gaussian_score(estimator, posterior_var)
    exact_score = estimator.score
    expected = JacCorrectedScoreFn(estimator, prior)(inputs, x_o, time)

    # Along e1, Lam = 1 / posterior_var - 1 - (m / s)^2 / delta with the exact prior
    # and second trial; delta puts it at 1e-4.
    delta = (m / s).item() ** 2 / (1 / posterior_var - 1 - 1e-4)
    exact_cov0 = (m**2 * posterior_var / (m**2 * posterior_var + s**2)).item()

    def wrong_score(input: Tensor, condition: Tensor, t: Tensor) -> Tensor:
        residual = (input - m * condition)[..., :1]
        error = torch.zeros(condition.shape[0], 1)
        error[0] = -(exact_cov0 + delta) / s.item() ** 2
        return exact_score(input, condition, t) + torch.cat(
            (error * residual, torch.zeros_like(residual)), dim=-1
        )

    estimator.score = wrong_score
    scores = JacCorrectedScoreFn(estimator, prior)(inputs, x_o, time)

    # Along e1: trial precisions m^2 / s^2 / cov0 (cov0 = -delta for trial 0), each
    # raised by half the floor's lift, and the prior's 1 + m^2 / s^2.
    m2, s2, theta = (m**2).item(), (s**2).item(), inputs[:, 0, 0]
    floor = m2 / s2
    lift = (floor - 1e-4) / 2
    slope = -1 / (m2 * posterior_var + s2)
    trial0 = (floor / -delta + lift) * (slope - (exact_cov0 + delta) / s2)
    trial1 = (floor / exact_cov0 + lift) * slope
    residuals = theta[:, None] - m.item() * x_o[:, 0]
    prior_term = (1 + floor) * -theta / (m2 + s2)
    rhs = trial0 * residuals[:, 0] + trial1 * residuals[:, 1] - prior_term
    along_e1 = rhs / floor
    torch.testing.assert_close(scores[:, 0, 0], along_e1, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(scores[:, 0, 1], expected[:, 0, 1])


def test_jac_gauss_survives_float32_cancellation():
    """For a posterior much narrower than the noise, I + s^2 J rounds to zero."""
    num_dim, posterior_var = 2, 1e-4
    prior = MultivariateNormal(torch.zeros(num_dim), torch.eye(num_dim))
    estimator = posterior_flow_nn()(prior.sample((100,)), torch.randn(100, num_dim))
    _use_exact_gaussian_score(estimator, posterior_var)
    score_fn = JacCorrectedScoreFn(estimator, prior)
    inputs, x_o = torch.randn(4, 1, num_dim), torch.zeros(3, num_dim)

    scores = score_fn(inputs, x_o, torch.tensor([estimator.effective_t_max]))

    assert torch.isfinite(scores).all()


@pytest.mark.parametrize("sde_type", ["vp", "ve", "subvp"])
@pytest.mark.parametrize("predictor", ("euler_maruyama",))
@pytest.mark.parametrize("corrector", (None, "gibbs", "langevin"))
@pytest.mark.parametrize("input_event_shape", ((1,), (4,)))
@pytest.mark.parametrize("mu", (-1.0, 0.0, 1.0))
@pytest.mark.parametrize("std", (1.0, 0.1))
def test_gaussian_score_sampling(
    sde_type, predictor, corrector, input_event_shape, mu, std
):
    mean0 = mu * torch.ones(input_event_shape)
    std0 = std * torch.ones(input_event_shape)

    score_fn = _build_gaussian_score_estimator(sde_type, input_event_shape, mean0, std0)

    sampler = Diffuser(score_fn, predictor, corrector)

    t_min = score_fn.vector_field_estimator.t_min
    t_max = score_fn.vector_field_estimator.t_max
    ts = torch.linspace(t_max, t_min, 500)
    samples = sampler.run(1_000, ts)

    mean_est = samples.mean(0)
    std_est = samples.std(0)

    assert torch.allclose(mean_est, mean0, atol=1e-1)
    assert torch.allclose(std_est, std0, atol=1e-1)


@pytest.mark.parametrize("sde_type", ["vp", "ve", "subvp"])
@pytest.mark.parametrize(
    "predictor, corrector", [("heun", None), ("euler_maruyama", "langevin")]
)
@pytest.mark.parametrize("t_end", [0.0, 1e-6])
def test_sampling_on_time_grid_ending_near_zero(sde_type, predictor, corrector, t_end):
    """The VP and sub-VP scores diverge at t=0 and need a noise scale that stays
    positive in float32 just above it."""
    score_fn = _build_gaussian_score_estimator(
        sde_type, (2,), torch.ones(2), torch.ones(2)
    )
    ts = torch.linspace(score_fn.vector_field_estimator.t_max, t_end, 50)

    sampler = Diffuser(score_fn, predictor, corrector)
    samples = sampler.run(100, ts, show_progress_bars=False)

    assert torch.isfinite(samples).all()


@pytest.mark.parametrize("sde_type", ["vp", "ve", "subvp"])
def test_langevin_corrector_approaches_gaussian_marginal(sde_type):
    """With an exact score, many small steps bring any start close to the marginal."""
    score_fn = _build_gaussian_score_estimator(
        sde_type, (2,), torch.ones(2), 0.5 * torch.ones(2)
    )
    estimator = score_fn.vector_field_estimator
    t0, t1 = torch.tensor(0.6), torch.tensor(0.65)
    mean = estimator.approx_marginal_mean(t0.reshape(1))
    std = estimator.approx_marginal_std(t0.reshape(1))
    predictor = get_predictor("euler_maruyama", score_fn)
    corrector = get_corrector("langevin", predictor, num_steps=1_000)

    samples = corrector((mean + 3 * std).expand(5_000, 1, 2), t0, t1)

    z = (samples - mean) / std
    assert torch.allclose(z.mean(0), torch.zeros(2), atol=0.1)
    assert torch.allclose(z.std(0), torch.ones(2), atol=0.1)


def test_langevin_corrector_does_not_follow_low_noise_score_error():
    """A trained score's error is roughly constant in noise units, so it grows like
    1 / std(t) at low noise. The Langevin step must shrink with the noise so that
    the corrector does not follow this error."""
    mean0, std0 = torch.ones(2), 0.5 * torch.ones(2)
    score_fn = _build_gaussian_score_estimator("ve", (2,), mean0, std0)
    estimator = score_fn.vector_field_estimator
    exact_gradient = score_fn.gradient

    def gradient_with_error(theta, time=None, track_gradients=False):
        noise_std = estimator.std_fn(time.reshape(1)).reshape(-1)[0]
        return exact_gradient(theta, time) + 0.02 / noise_std

    score_fn.gradient = gradient_with_error
    ts = torch.linspace(estimator.t_max, estimator.t_min, 500)
    samples = Diffuser(score_fn, "euler_maruyama", "langevin").run(
        1000, ts, show_progress_bars=False
    )

    assert torch.allclose(samples.mean(0), mean0, atol=0.2)


@pytest.mark.parametrize("sde_type", ["vp", "ve", "subvp"])
def test_heun_matches_exact_gaussian_flow(sde_type):
    """For a Gaussian target with exact score, the probability flow ODE keeps each
    sample's z-score. Heun must reproduce this map, and halving the step size must
    cut its error about fourfold (twofold for first-order Euler)."""
    score_fn = _build_gaussian_score_estimator(
        sde_type, (2,), torch.ones(2), 0.5 * torch.ones(2)
    )
    estimator = score_fn.vector_field_estimator
    t_max = torch.tensor([estimator.t_max])
    t_min = torch.tensor([estimator.t_min])

    def error(steps: int) -> Tensor:
        torch.manual_seed(0)
        ts = torch.linspace(estimator.t_max, estimator.t_min, steps)
        path = Diffuser(score_fn, "heun").run(
            100, ts, show_progress_bars=False, save_intermediate=True
        )
        start, end = path[:, 0], path[:, -1]
        z = (start - estimator.approx_marginal_mean(t_max)) / (
            estimator.approx_marginal_std(t_max)
        )
        exact = (
            estimator.approx_marginal_mean(t_min)
            + estimator.approx_marginal_std(t_min) * z
        )
        return (end - exact).abs().max()

    error_coarse, error_fine = error(65), error(129)

    assert error_fine < 1e-2
    assert error_coarse / error_fine > 3.0


def test_fnpe_batched_observations_keep_base_distribution():
    """fnpe only contracts the sampler when it composes iid observations, not for a
    batch of independent observations as in `sample_batched`."""
    score_fn = _build_gaussian_score_estimator("vp", (2,), torch.ones(2), torch.ones(2))
    score_fn = score_fn.bind(torch.ones((100, 1)), x_is_iid=False, iid_method="fnpe")

    assert score_fn.init_std_scale == 1.0


def test_fnpe_divergence_error_names_cause():
    """Diverged fnpe sampling for many iid observations raises an error that names
    the cause and the fixes."""
    estimator = _build_gaussian_score_estimator(
        "vp", (2,), torch.ones(2), torch.ones(2)
    ).vector_field_estimator
    prior = Independent(Normal(torch.zeros(2), 10 * torch.ones(2)), 1)
    posterior = VectorFieldPosterior(estimator, prior, iid_method="fnpe")

    with pytest.raises(RuntimeError, match=r"No finite sample.*\(1000 here\)"):
        posterior.sample((100,), x=torch.ones((1000, 1)), steps=100)


def test_sample_returns_partial_results_flat(monkeypatch):
    """A short rejection batch must not be reshaped to the requested count."""
    estimator = _build_gaussian_score_estimator(
        "vp", (2,), torch.ones(2), torch.ones(2)
    ).vector_field_estimator
    prior = Independent(Normal(torch.zeros(2), torch.ones(2)), 1)
    posterior = VectorFieldPosterior(estimator, prior, sample_with="ode")

    def partial_sample(**kwargs):
        return torch.randn(3, 1, 2), torch.tensor(0.5)

    monkeypatch.setattr(
        "sbi.inference.posteriors.vector_field_posterior.rejection.accept_reject_sample",
        partial_sample,
    )

    samples = posterior.sample((10,), x=torch.ones(1), return_partial_on_timeout=True)
    assert samples.shape == (3, 2)


@pytest.mark.parametrize(
    "diverged, value",
    (
        pytest.param((slice(None), 0), float("nan"), id="one-observation-all-nan"),
        pytest.param((..., 0), float("inf"), id="every-sample-partly-inf"),
    ),
)
def test_sample_batched_raises_when_samples_diverge(monkeypatch, diverged, value):
    """Sampling raises when one observation has no finite sample, also if the
    other observations are fine or each sample is only partly non-finite."""
    estimator = _build_gaussian_score_estimator(
        "vp", (2,), torch.ones(2), torch.ones(2)
    ).vector_field_estimator
    prior = Independent(Normal(torch.zeros(2), torch.ones(2)), 1)
    posterior = VectorFieldPosterior(estimator, prior)
    run = Diffuser.run

    def run_with_diverged_entries(self, *args, **kwargs):
        samples = run(self, *args, **kwargs)
        samples[diverged] = value
        return samples

    monkeypatch.setattr(Diffuser, "run", run_with_diverged_entries)

    with pytest.raises(RuntimeError, match="No finite sample"):
        posterior.sample_batched(
            (10,), x=torch.ones((3, 1)), steps=5, reject_outside_prior=False
        )


def test_predictor_and_corrector_instances_sample_the_given_x():
    """Instances built for one observation keep their settings but sample the `x`
    passed to `sample()`, like their names do."""
    estimator = _build_estimator("vp", torch.randn(100, 1), torch.randn(100, 1))
    _use_exact_gaussian_score(estimator, posterior_var=0.5)
    prior = MultivariateNormal(torch.zeros(1), torch.eye(1))
    posterior = VectorFieldPosterior(estimator, prior)
    other_x = posterior.potential_fn.bind(torch.full((1, 1), -2.0))
    predictor = get_predictor("euler_maruyama", other_x, eta=0.5)
    corrector = get_corrector("langevin", predictor, num_steps=2)

    def sample(**kwargs):
        torch.manual_seed(0)
        return posterior.sample((10,), x=torch.full((1, 1), 2.0), steps=10, **kwargs)

    by_instance = sample(predictor=predictor, corrector=corrector)
    by_name = sample(
        predictor="euler_maruyama",
        predictor_params={"eta": 0.5},
        corrector="langevin",
        corrector_params={"num_steps": 2},
    )
    torch.testing.assert_close(by_instance, by_name)

    # Both also share one bound predictor, and a corrector can bring its own.
    diffuser = Diffuser(posterior.potential_fn, predictor, corrector)
    assert diffuser.corrector.predictor is diffuser.predictor
    diffuser = Diffuser(posterior.potential_fn, "heun", corrector)
    assert diffuser.corrector.predictor.eta == 0.5


def test_fnpe_uses_custom_prior_score_weight():
    """A custom prior score weight replaces the default one."""
    estimator = _build_gaussian_score_estimator(
        "vp", (2,), torch.ones(2), torch.ones(2)
    ).vector_field_estimator
    prior = Independent(Normal(torch.zeros(2), torch.ones(2)), 1)
    args = (torch.randn(4, 1, 2), torch.ones(5, 1), torch.tensor([0.5]))

    default = FactorizedNPEScoreFunction(estimator, prior)
    no_prior = FactorizedNPEScoreFunction(
        estimator, prior, prior_score_weight=torch.zeros_like
    )

    assert not torch.allclose(no_prior(*args), default(*args))


def _build_estimator(estimator_type: str, theta: Tensor, x: Tensor):
    """Default FMPE ("fmpe") or NPSE (any `sde_type`) estimator."""
    if estimator_type == "fmpe":
        return posterior_flow_nn()(theta, x)
    return posterior_score_nn(sde_type=estimator_type)(theta, x)


def _use_exact_gaussian_score(estimator, posterior_var: float) -> None:
    """Replace the score of `estimator` by the exact score of N(x, posterior_var I),
    with one row per observation, as the iid methods expect."""

    def exact_score(input: Tensor, condition: Tensor, t: Tensor) -> Tensor:
        m, s = estimator.mean_t_fn(t), estimator.std_fn(t)
        return -(input - m * condition) / (m**2 * posterior_var + s**2)

    estimator.score = exact_score


class _ZeroNet(VectorFieldNet):
    """Vector field net that predicts zero everywhere."""

    def __init__(self):
        super().__init__()
        self.dummy_param_for_device_detection = torch.nn.Linear(1, 1)

    def forward(self, input, condition, time):
        return torch.zeros_like(input)


def _build_gaussian_score_estimator(
    sde_type: str,
    input_event_shape: Tuple[int],
    mean0: Tensor,
    std0: Tensor,
):
    """Helper function for all tests that deal with shapes of density estimators."""

    # Use discrete thetas such that categorical density estimators can also use them.
    building_thetas = (
        torch.randn((1000, *input_event_shape), dtype=torch.float32) * std0 + mean0
    )
    building_xs = torch.ones((1000, 1))

    # Note the precondition predicts a correct Gaussian score by default if the neural
    # net predicts 0!
    score_estimator = posterior_score_nn(
        sde_type=sde_type,
        model=_ZeroNet(),
        embedding_net=torch.nn.Identity(),
    )(building_thetas, building_xs)

    score_fn, _ = vector_field_estimator_based_potential(score_estimator, prior=None)

    return score_fn.bind(torch.ones((1,)))


def test_langevin_corrector_scores_at_current_time():
    """The Langevin corrector scores at the samples' current time t0, not t1."""
    from sbi.samplers.score.correctors import LangevinCorrector

    queried_times = []

    class _RecordingGradient:
        def gradient(self, theta: Tensor, t: Tensor) -> Tensor:
            queried_times.append(t)
            return torch.zeros_like(theta)

    class _RecordingPredictor:
        device = "cpu"
        potential_fn = _RecordingGradient()

    corrector = LangevinCorrector(
        predictor=_RecordingPredictor(),
        num_steps=1,
        step_size=0.1,
    )

    corrector(torch.zeros(1, 2), t0=torch.tensor(0.3), t1=torch.tensor(0.5))

    assert [float(t) for t in queried_times] == [pytest.approx(0.3)]

    # A batch of times that are all zero is skipped, as a scalar zero is.
    theta = torch.ones(4, 2)
    assert corrector(theta, t0=torch.zeros(4), t1=torch.ones(4)) is theta
    # Other batches would broadcast to wrong steps when the sizes happen to match.
    with pytest.raises(ValueError, match="one time"):
        corrector(theta, t0=torch.full((4,), 0.3), t1=torch.full((4,), 0.5))

    # A negative step, from swapped times or settings, would give NaN samples.
    corrector.step_size = -0.1
    with pytest.raises(ValueError, match="negative"):
        corrector(theta, t0=torch.tensor(0.3), t1=torch.tensor(0.5))
