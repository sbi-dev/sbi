# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import logging
import warnings
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.distributions import (
    Categorical,
    Independent,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    Uniform,
)

from sbi.inference import DirectPosterior
from sbi.inference.posteriors.rejection_posterior import RejectionPosterior
from sbi.inference.potentials.base_potential import CustomPotentialWrapper
from sbi.neural_nets import posterior_nn
from sbi.samplers.rejection import (
    LowAcceptanceError,
    accept_reject_sample,
    rejection_sample,
)
from sbi.utils import BoxUniform, RestrictedPrior
from sbi.utils.sbiutils import log_prob_or_potential, warn_if_outside_prior_support


class DummyProposal:
    def __call__(self, shape, **kwargs):
        return torch.randn(shape[0], 1)

    def sample(self, shape, **kwargs):
        return torch.randn(shape[0], 1)

    def log_prob(self, x, **kwargs):
        return -0.5 * x.pow(2).sum(dim=-1)


def always_reject_fn(x):
    return torch.zeros(x.shape[0], dtype=torch.bool)


def test_accept_reject_sample_timeout():
    proposal = DummyProposal()
    with pytest.raises(RuntimeError, match="rejection sampling exceeded"):
        accept_reject_sample(
            proposal=proposal,
            accept_reject_fn=always_reject_fn,
            num_samples=5,
            max_sampling_time=0.01,
        )


@pytest.mark.parametrize(
    "accept, suggest_options, blames, bypass",
    (
        (True, True, False, False),
        (False, True, True, True),
        (False, False, True, False),
    ),
)
def test_accept_reject_sample_timeout_blames_only_low_acceptance(
    accept, suggest_options, blames, bypass
):
    """The timeout error blames low acceptance only after a low-acceptance batch.

    A fake clock lets each batch take one second, so the deadline of half a second
    always runs out during the first batch.
    """
    clock = [0.0]

    def slow_proposal(shape, **kwargs):
        clock[0] += 1.0
        return torch.randn(shape[0], 1)

    fake_time = SimpleNamespace(time=lambda: clock[0])
    with (
        patch("sbi.samplers.rejection.rejection.time", fake_time),
        pytest.raises(RuntimeError, match="rejection sampling exceeded") as error,
    ):
        accept_reject_sample(
            proposal=slow_proposal,
            accept_reject_fn=lambda x: torch.full((x.shape[0],), accept),
            num_samples=20,
            max_sampling_batch_size=10,
            max_sampling_time=0.5,
            suggest_sampling_options=suggest_options,
        )
    assert ("low acceptance" in str(error.value)) == blames
    assert isinstance(error.value, LowAcceptanceError) == blames
    assert ("reject_outside_prior" in str(error.value)) == bypass


def test_rejection_sample_timeout():
    proposal = DummyProposal()

    def dummy_potential_fn(x):
        return torch.full((x.shape[0],), -1e6)

    with pytest.raises(RuntimeError, match="rejection sampling exceeded"):
        rejection_sample(
            potential_fn=dummy_potential_fn,
            proposal=proposal,
            num_samples=5,
            max_sampling_time=0.01,
            m=1e12,
        )


def test_reject_outside_prior_support_behavior():
    class UniformProposal:
        def sample(self, shape, **kwargs):
            return torch.rand(shape[0], 1)

        def __call__(self, shape, **kwargs):
            return self.sample(shape, **kwargs)

        def log_prob(self, x, **kwargs):
            inside = (x >= 0.0) & (x <= 1.0)
            return torch.where(
                inside.squeeze(-1),
                torch.zeros(x.shape[0]),
                torch.full((x.shape[0],), -float("inf")),
            )

    class BadProposal:
        def sample(self, shape, **kwargs):
            return torch.full((shape[0], 1), 5.0)

        def __call__(self, shape, **kwargs):
            return self.sample(shape, **kwargs)

        def log_prob(self, x, **kwargs):
            return -0.5 * x.pow(2).sum(dim=-1)

    class SimplePotential:
        device = "cpu"

        def __call__(self, theta, x_o=None):
            return torch.zeros(theta.shape[0])

        def bind(self, x_o, x_is_iid=True):
            return self

        def to(self, device):
            self.device = device
            return self

    bounded_posterior = RejectionPosterior(
        potential_fn=SimplePotential(),
        proposal=UniformProposal(),
    )
    bounded_posterior.set_default_x(torch.zeros(1))

    with patch(
        "sbi.inference.posteriors.rejection_posterior.rejection_sample"
    ) as patched:
        patched.return_value = (torch.rand(5, 1), torch.tensor(1.0))
        samples = bounded_posterior.sample((5,), reject_outside_prior=True)

    assert torch.all((samples >= 0.0) & (samples <= 1.0))

    unbounded_posterior = RejectionPosterior(
        potential_fn=SimplePotential(),
        proposal=BadProposal(),
    )
    unbounded_posterior.set_default_x(torch.zeros(1))

    with patch(
        "sbi.inference.posteriors.rejection_posterior.rejection_sample"
    ) as patched:
        patched.return_value = (torch.full((5, 1), 5.0), torch.tensor(1.0))
        no_reject = unbounded_posterior.sample((5,), reject_outside_prior=False)

    assert torch.all(no_reject == 5.0)


def test_rejection_posterior_keeps_partial_results_flat():
    prior = BoxUniform(torch.zeros(2), torch.ones(2))
    potential = CustomPotentialWrapper(
        lambda theta, x_o: torch.zeros(theta.shape[0]), prior=prior
    )
    posterior = RejectionPosterior(potential_fn=potential, proposal=prior)
    with patch(
        "sbi.inference.posteriors.rejection_posterior.rejection_sample"
    ) as patched:
        patched.return_value = (torch.rand(2, 2), torch.tensor(0.5))
        samples = posterior.sample((4,), x=torch.zeros(1))
    assert samples.shape == (2, 2)


def test_accept_reject_sample_counts_accepted_samples_over_batches():
    """Two observations that accept on alternate draws stop once each has its
    samples, and keep only as many as requested."""
    draws = iter(range(100))

    def proposal(sample_shape, **kwargs):
        values = torch.tensor([float(next(draws)) for _ in range(sample_shape[0])])
        return values.reshape(-1, 1, 1).expand(-1, 2, 1)

    def accept_alternating(theta):
        values = theta[:, 0, 0].long()
        return torch.stack((values % 2 == 0, values % 2 == 1), dim=1)

    samples, acceptance_rate = accept_reject_sample(
        proposal=proposal,
        accept_reject_fn=accept_alternating,
        num_samples=2,
        num_xos=2,
        max_sampling_batch_size=1,
    )

    assert next(draws) == 4, "The loop must stop after four draws."
    assert samples[:, :, 0].T.tolist() == [[0, 2], [1, 3]]
    assert acceptance_rate.tolist() == [0.5, 0.5]


def test_accept_reject_sample_partial_return():
    """Test that return_partial_on_timeout returns collected samples."""

    def accept_rare_fn(x):
        # Accept only 1% of samples to ensure we don't finish
        return torch.rand(x.shape[0]) < 0.01

    proposal = DummyProposal()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        samples, acceptance = accept_reject_sample(
            proposal=proposal,
            accept_reject_fn=accept_rare_fn,
            num_samples=10000,  # Request many samples
            max_sampling_time=0.001,  # Very short timeout
            return_partial_on_timeout=True,
        )
        # Should have some samples (not all 10000)
        assert samples.shape[0] > 0
        assert samples.shape[0] < 10000
        # Same event shape as a complete run, without an extra x_o dim.
        assert samples.shape[1:] == (1,)
        # Should have issued a warning
        assert len(w) == 1
        assert "partial results" in str(w[0].message).lower()


def _accept_reject(num_samples):
    proposal = Uniform(-torch.ones(1), torch.ones(1))
    samples, _ = accept_reject_sample(
        proposal=proposal.sample,
        accept_reject_fn=lambda theta: theta[:, 0] > 0.99,  # About 0.5 %.
        num_samples=num_samples,
    )
    return samples


def _rejection(num_samples):
    proposal = Independent(Normal(torch.zeros(1), torch.ones(1)), 1)
    # The target is the proposal, so `m` alone sets the acceptance: 1/200 = 0.5 %.
    samples, _ = rejection_sample(
        proposal.log_prob, proposal, num_samples=num_samples, m=200.0
    )
    return samples


@pytest.mark.parametrize(
    "sample", (_accept_reject, _rejection), ids=("accept_reject", "rejection")
)
@pytest.mark.parametrize(
    ("num_samples", "expect_warning"),
    (
        # The second batch finishes sampling with samples to spare, so none remain
        # to warn about.
        (10, False),
        (1000, True),
    ),
)
def test_low_acceptance_warning_only_while_samples_remain(
    caplog, sample, num_samples, expect_warning
):
    torch.manual_seed(0)

    with caplog.at_level(logging.WARNING):
        samples = sample(num_samples)

    assert samples.shape == (num_samples, 1)
    assert ("may take a long time" in caplog.text) is expect_warning


def _accept_all(theta):
    return torch.ones(theta.shape[:2], dtype=torch.bool)


@pytest.mark.parametrize(
    "proposal, shape",
    (
        (Normal(0.0, 1.0), (0, 1)),
        (
            MixtureSameFamily(
                Categorical(torch.ones(2)),
                Independent(Normal(torch.zeros(2, 2), 1.0), 1),
            ),
            (0, 2),
        ),
    ),
)
def test_rejection_sample_zero_samples(proposal, shape):
    samples, acceptance_rate = rejection_sample(
        lambda theta: torch.zeros(theta.shape[0]), proposal, num_samples=0
    )
    assert samples.shape == shape
    assert torch.isnan(acceptance_rate)


def test_zero_sample_requests_keep_the_sample_shape():
    samples, _ = accept_reject_sample(
        proposal=lambda shape, condition: torch.randn(shape[0], 3, 1),
        accept_reject_fn=_accept_all,
        num_samples=0,
        proposal_sampling_kwargs={"condition": torch.zeros(3, 2)},
    )
    assert samples.shape == (0, 3, 1)

    prior = BoxUniform(torch.zeros(2), torch.ones(2))
    restricted = RestrictedPrior(prior, _accept_all)
    assert restricted.sample((0, 4)).shape == (0, 4, 2)
    assert RestrictedPrior(restricted, _accept_all).sample((0,)).shape == (0, 2)

    estimator = posterior_nn("maf", hidden_features=8, num_transforms=1)(
        prior.sample((10,)), torch.randn(10, 2)
    )
    posterior = DirectPosterior(estimator, prior)
    assert posterior.sample((0, 4), x=torch.zeros(2)).shape == (0, 4, 2)
    assert posterior.sample_batched((0,), x=torch.zeros(3, 2)).shape == (0, 3, 2)


def test_rejection_sample_raises_without_finite_envelope():
    """A search that never meets the target's support gives no envelope."""
    target = BoxUniform(5 * torch.ones(2), 6 * torch.ones(2))
    with pytest.raises(RuntimeError, match="no finite maximum"):
        rejection_sample(
            lambda theta: target.log_prob(theta) + 0 * theta.sum(-1),
            BoxUniform(torch.zeros(2), torch.ones(2)),
            num_samples=1,
            num_samples_to_find_max=10,
            num_iter_to_find_max=1,
        )


def test_rejection_sample_under_no_grad():
    target = Independent(Normal(torch.zeros(2), torch.ones(2)), 1)
    with torch.no_grad():
        samples, _ = rejection_sample(
            target.log_prob,
            BoxUniform(-5 * torch.ones(2), 5 * torch.ones(2)),
            num_samples=5,
            num_samples_to_find_max=100,
            num_iter_to_find_max=5,
        )
    assert samples.shape == (5, 2)


def test_accept_reject_sample_stops_without_progress():
    """Stops after a million draws when one observation accepts nothing, even if
    the batch size is small."""

    def accept_first_observation_only(theta):
        return torch.tensor([True, False]).expand(theta.shape[0], 2)

    with pytest.raises(
        LowAcceptanceError, match="no sample after 100000[0-9] draws"
    ) as error:
        accept_reject_sample(
            proposal=lambda shape, **kwargs: torch.randn(shape[0], 2, 1),
            accept_reject_fn=accept_first_observation_only,
            num_samples=1,
            num_xos=2,
            max_sampling_batch_size=1000,
        )
    assert not error.value.timed_out
    assert error.value.num_accepted[1] == 0
    assert error.value.acceptance_rate[1] == 0.0
    assert error.value.num_drawn >= 1_000_000
    assert error.value.num_samples == 1


@pytest.mark.parametrize("num_batches", (None, 10))
def test_accept_reject_sample_returns_first_accepted_draws(num_batches, monkeypatch):
    """Each observation gets its first accepted draws in order, also when finished
    observations are skipped and a timeout after `num_batches` cuts the result."""
    rates = torch.tensor([0.9, 0.02, 0.5])
    accepted = [[], [], []]
    num_calls = 0
    clock = SimpleNamespace(time=lambda: float(num_calls))
    monkeypatch.setattr("sbi.samplers.rejection.rejection.time", clock)

    def proposal(shape, condition):
        # A draw is its observation and an id that no other draw has.
        nonlocal num_calls
        num_calls += 1
        ids = 100_000 * num_calls + torch.arange(shape[0] * len(condition))
        ids = ids.reshape(*shape, len(condition), 1).float()
        return torch.cat([condition.expand(*shape, *condition.shape), ids], dim=-1)

    def accept_reject_fn(theta):
        are_accepted = torch.rand(theta.shape[:-1]) < rates[theta[..., 0].long()]
        for column in range(theta.shape[1]):
            kept = theta[are_accepted[:, column], column]
            accepted[int(theta[0, column, 0])].append(kept)
        return are_accepted

    context = (
        pytest.warns(UserWarning, match="partial") if num_batches else nullcontext()
    )
    with context:
        samples, _ = accept_reject_sample(
            proposal=proposal,
            accept_reject_fn=accept_reject_fn,
            num_samples=200,
            max_sampling_batch_size=50,
            proposal_sampling_kwargs={"condition": torch.arange(3.0)[:, None]},
            max_sampling_time=num_batches,
            return_partial_on_timeout=True,
            skip_finished_xos=True,
        )
    assert len(accepted[0]) < len(accepted[1])  # The fast observation was skipped.
    expected = [torch.cat(draws)[:200] for draws in accepted]
    num_expected = min(len(draws) for draws in expected)
    assert (num_expected < 200) == (num_batches is not None)
    expected = torch.stack([draws[:num_expected] for draws in expected], dim=1)
    assert torch.equal(samples, expected)


def test_accept_reject_sample_skips_finished_observations():
    """Draws no more for an observation that has its samples, and the error reports the
    acceptance rate over its own draws."""
    batches = []

    def proposal(shape, condition):
        batches.append(condition.flatten().tolist())
        return condition.expand(*shape, *condition.shape)

    with pytest.raises(LowAcceptanceError) as error:
        accept_reject_sample(
            proposal=proposal,
            accept_reject_fn=lambda theta: theta[..., 0] == 0.0,
            num_samples=5,
            proposal_sampling_kwargs={"condition": torch.tensor([[0.0], [1.0]])},
            skip_finished_xos=True,
        )
    assert batches[0] == [0.0, 1.0]
    assert all(batch == [1.0] for batch in batches[1:])
    assert error.value.acceptance_rate == [1.0, 0.0]


def test_warn_if_outside_prior_support():
    """Test the warning utility for samples outside prior support."""
    prior = Uniform(torch.zeros(2), torch.ones(2))

    # Samples inside prior - no warning expected
    samples_inside = torch.rand(100, 2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        warn_if_outside_prior_support(prior, samples_inside)
        assert len(w) == 0

    # Samples mostly outside prior - warning expected
    samples_outside = torch.rand(100, 2) + 2.0  # All outside [0, 1]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        warn_if_outside_prior_support(prior, samples_outside)
        assert len(w) == 1
        assert "outside the prior support" in str(w[0].message)

    # Samples just below threshold (5%) - no warning expected
    samples_mixed = torch.rand(100, 2)
    samples_mixed[:4] = 2.0  # 4% outside
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        warn_if_outside_prior_support(prior, samples_mixed, threshold=0.05)
        assert len(w) == 0

    # Samples just above threshold - warning expected
    samples_mixed = torch.rand(100, 2)
    samples_mixed[:6] = 2.0  # 6% outside
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        warn_if_outside_prior_support(prior, samples_mixed, threshold=0.05)
        assert len(w) == 1


def test_envelope_search_gets_gradients_from_a_posterior_proposal():
    """Without the proposal's gradient, the search underestimates the envelope."""
    prior = MultivariateNormal(torch.zeros(2), torch.eye(2))
    theta, x = prior.sample((50,)), torch.randn(50, 2)
    posterior = DirectPosterior(posterior_nn("maf")(theta, x), prior)
    posterior.set_default_x(torch.zeros(1, 2))
    theta = prior.sample((3,)).requires_grad_(True)

    log_prob = log_prob_or_potential(posterior, theta, track_gradients=True)

    assert log_prob.requires_grad
