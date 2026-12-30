# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import warnings
from typing import get_args

import numpy as np
import pytest
import torch
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.pyplot import close, figure, get_fignums, subplots
from scipy.stats import binom
from torch.utils.tensorboard.writer import SummaryWriter

import sbi.analysis.plot as plt
from sbi.analysis import (
    LabeledSamples,
    conditional_marginal_plot,
    conditional_pairplot,
    marginal_plot,
    pairplot,
    plot_summary,
    plot_tarp,
    pp_plot_lc2st,
    sbc_rank_plot,
)
from sbi.analysis.plotting_classes import (
    FigOptions,
    HistDiagOptions,
    HistOffDiagOptions,
    PlotOffDiagOptions,
)
from sbi.inference import NLE, NPE, NRE
from sbi.utils import BoxUniform
from sbi.utils.torchutils import process_device
from sbi.utils.tracking import TensorBoardTracker


@pytest.mark.parametrize("samples", (torch.randn(100, 1),))
@pytest.mark.parametrize("limits", ([(-1, 1)], None))
def test_pairplot1D(samples, limits):
    fig, axs = pairplot(**{k: v for k, v in locals().items() if v is not None})
    assert isinstance(fig, Figure)
    assert isinstance(axs, Axes)
    close()


def test_pairplot_accepts_numpy_limits():
    limits = np.array([[-1.0, 1.0], [-2.0, 2.0]])

    fig, axes = pairplot(
        samples=torch.randn(100, 2),
        limits=limits,
        fig_kwargs=FigOptions(x_lim_add_eps=0.0),
    )

    assert axes[0, 0].get_xlim() == pytest.approx((-1.0, 1.0))
    assert axes[0, 1].get_xlim() == pytest.approx((-2.0, 2.0))
    assert axes[0, 1].get_ylim() == pytest.approx((-1.0, 1.0))
    close(fig)


@pytest.mark.parametrize("samples", (torch.randn(100, 2),))
@pytest.mark.parametrize("limits", ([(-1, 1)], None))
def test_nan_inf(samples, limits):
    samples[0, 0] = np.nan
    samples[5, 1] = np.inf
    samples[3, 0] = -np.inf
    fig, axs = pairplot(**{k: v for k, v in locals().items() if v is not None})
    assert isinstance(fig, Figure)
    assert isinstance(axs[0, 0], Axes)
    close()


@pytest.mark.parametrize("samples", (torch.randn(100, 2), [torch.randn(100, 3)] * 2))
@pytest.mark.parametrize("points", (torch.ones(1, 3),))
@pytest.mark.parametrize("limits", ([(-3, 3)], None))
@pytest.mark.parametrize("subset", (None, [0, 1]))
@pytest.mark.parametrize("upper", ("scatter",))
@pytest.mark.parametrize(
    "lower,lower_kwargs", [(None, None), ("scatter", {"mpl_kwargs": {"s": 10}})]
)
@pytest.mark.parametrize("diag", ("hist",))
@pytest.mark.parametrize("figsize", ((5, 5),))
@pytest.mark.parametrize("labels", (None, ["a", "b", "c"]))
@pytest.mark.parametrize("ticks", (None, [[-3, 0, 3], [-3, 0, 3], [0, 1, 2, 3]]))
@pytest.mark.parametrize("offdiag", (None,))
@pytest.mark.parametrize("diag_kwargs", (None, {"mpl_kwargs": {"bins": 10}}))
@pytest.mark.parametrize("upper_kwargs", (None,))
@pytest.mark.parametrize("fig_kwargs", (None, {"points_labels": ["a"], "legend": True}))
def test_pairplot(
    samples,
    points,
    limits,
    subset,
    upper,
    lower,
    diag,
    figsize,
    labels,
    ticks,
    offdiag,
    diag_kwargs,
    upper_kwargs,
    lower_kwargs,
    fig_kwargs,
):
    fig, axs = pairplot(**{k: v for k, v in locals().items() if v is not None})
    assert isinstance(fig, Figure)
    assert isinstance(axs, np.ndarray)
    assert isinstance(axs[0, 0], Axes)
    close()


@pytest.mark.parametrize("style", get_args(plt.LowerLiteral))
def test_pairplot_offdiag_cells_plot_column_on_x(style):
    """Both triangles draw x = column, y = row, inside the cell's axis limits."""
    rng = np.random.default_rng(0)
    d0 = rng.uniform(-0.9, 0.9, 500)
    samples = np.stack([d0, 10 + 0.5 * d0 + rng.uniform(-0.3, 0.3, 500)], axis=1)
    _, axes = pairplot(samples, limits=[[-1, 1], [9, 11]], upper=style, lower=style)
    for ax in (axes[0, 1], axes[1, 0]):
        (x0, x1), (y0, y1), drawn = ax.get_xlim(), ax.get_ylim(), ax.dataLim
        assert drawn.width > 0 and drawn.height > 0
        assert x0 <= drawn.x0 and drawn.x1 <= x1
        assert y0 <= drawn.y0 and drawn.y1 <= y1
        # Densities and contours are empty if the samples miss the cell's limits.
        for image in ax.images:
            assert np.nan_to_num(np.asarray(image.get_array(), dtype=float)).max() > 0
        if ax.collections:
            assert sum(len(p.vertices) for c in ax.collections for p in c.get_paths())
    close()


@pytest.mark.parametrize("samples", (torch.randn(100, 2), [torch.randn(100, 2)] * 2))
@pytest.mark.parametrize("labels", (None, ["a", "b"]))
@pytest.mark.parametrize("legend", (True, False))
@pytest.mark.parametrize("offdiag", ("hist", "scatter"))
@pytest.mark.parametrize("samples_labels", (["a", "b"], None))
@pytest.mark.parametrize("points_labels", (["a", "b"], None))
@pytest.mark.parametrize("points", (None, torch.ones(2)))
def test_pairplot_dep(
    samples, labels, legend, offdiag, samples_labels, points_labels, points
):
    # uses old style keywords, checks backward compatibility
    with pytest.warns(FutureWarning, match="v0.29.0"):
        fig, axs = pairplot(**{k: v for k, v in locals().items() if v is not None})

    assert isinstance(fig, Figure)
    assert isinstance(axs, np.ndarray)
    assert isinstance(axs[0, 0], Axes)
    close()


@pytest.mark.parametrize(
    "plot_call, expected",
    [
        (lambda s: pairplot(s, legend=True), "['legend']"),
        (lambda s: marginal_plot(s, legend=True), "['legend']"),
        (
            lambda s: pairplot(s, legend=True, upper_kwargs={}),
            "ignores ['upper_kwargs']",
        ),
        (
            lambda s: marginal_plot(s, legend=True, diag_kwargs={}),
            "ignores ['diag_kwargs']",
        ),
        (
            lambda s: pairplot(LabeledSamples(s, name="a"), legend=True),
            "ignores ['LabeledSamples names']",
        ),
        (lambda s: pairplot(s, legend=True, diag="bar"), "ignores ['diag']"),
        (
            lambda s: marginal_plot(s, legend=True, diag="scatter"),
            "ignores ['diag']",
        ),
        (
            lambda s: pairplot(
                s, legend=True, diag="scatter", upper="scatter", upper_kwargs={}
            ),
            "ignores ['upper_kwargs']",
        ),
        (
            lambda s: pairplot(
                [s, s],
                legend=True,
                diag=["scatter", "hist"],
                upper=["scatter", "hist"],
                upper_kwargs={},
            ),
            "ignores ['upper_kwargs']",
        ),
        (
            lambda s: pairplot(s, legend=True, diag=None, upper="scatter"),
            "ignores ['diag']",
        ),
        (
            lambda s: pairplot(
                s,
                legend=True,
                diag="scatter",
                upper=["scatter", "hist"],
                upper_kwargs={},
            ),
            "ignores ['upper_kwargs']",
        ),
        (lambda s: pairplot(s, offdiag="hist"), "`offdiag`"),
        (lambda s: plt.pairplot_dep(s), "`pairplot_dep`"),
        (lambda s: plt.marginal_plot_dep(s), "`marginal_plot_dep`"),
        (lambda s: PlotOffDiagOptions(), "`PlotOffDiagOptions`"),
    ],
    ids=[
        "pairplot",
        "marginal_plot",
        "pairplot_ignored",
        "marginal_plot_ignored",
        "labeled_samples_ignored",
        "pairplot_diag_ignored",
        "marginal_plot_diag_ignored",
        "pairplot_scatter_diag_drawn",
        "per_sample_styles_drawn",
        "no_diag_under_scatter_ignored",
        "extra_upper_entries_unused",
        "offdiag",
        "pairplot_dep",
        "marginal_plot_dep",
        "PlotOffDiagOptions",
    ],
)
def test_deprecated_plotting_warns_once_at_the_caller(plot_call, expected):
    """Each deprecated entry point warns once, names v0.29.0 and points at the
    caller, so that Python's default warning filters show it."""
    with pytest.warns(FutureWarning) as record:
        plot_call(torch.randn(50, 2))
    ours = [w for w in record if "v0.29.0" in str(w.message)]
    assert len(ours) == 1
    assert ours[0].filename == __file__
    assert expected in str(ours[0].message)
    close()


@pytest.mark.parametrize("method", (NPE, NLE, NRE))
def test_plot_summary(method, tmp_path):
    num_dim = 1
    prior = BoxUniform(low=-2 * torch.ones(num_dim), high=2 * torch.ones(num_dim))
    num_simulations = 6

    summary_writer = SummaryWriter(tmp_path)
    tracker = TensorBoardTracker(summary_writer)

    def simulator(theta):
        return theta + 1.0 + torch.randn_like(theta) * 0.1

    inference = method(prior=prior, tracker=tracker)

    theta = prior.sample((num_simulations,))
    x = simulator(theta)

    train_kwargs = (
        dict(max_num_epochs=5, validation_fraction=0.5, num_atoms=2)
        if method == NRE
        else dict(max_num_epochs=1)
    )
    _ = inference.append_simulations(theta, x).train(**train_kwargs)
    fig, axes = plot_summary(inference)
    assert isinstance(fig, Figure) and isinstance(axes[0], Axes)
    close()


@pytest.fixture
def mock_inference(mocker, tmp_path):
    """Patch event-data loading so unit tests don't need real tensorboard logs."""
    steps = list(range(10))
    scalars = {
        "training_loss": {"step": steps, "value": [1.0 / (i + 1) for i in steps]},
        "validation_loss": {"step": steps, "value": [1.2 / (i + 1) for i in steps]},
    }
    mocker.patch(
        "sbi.analysis.tensorboard_output._get_event_data_from_log_dir",
        return_value={"scalars": scalars},
    )
    return tmp_path


@pytest.mark.parametrize(
    "overlay, plot_kwargs, colors, expected_n_axes",
    (
        (False, None, None, 2),
        (True, None, None, 1),
        (True, {"color": "red"}, None, 1),
        (True, {"color": "red"}, ["blue", "green"], 1),
        (False, {"label": "loss"}, None, 2),
    ),
)
def test_plot_summary_overlay_kwargs_precedence(
    mock_inference, overlay, plot_kwargs, colors, expected_n_axes
):
    """Cover overlay shape, plot_kwargs forwarding, and the colors-vs-plot_kwargs
    collision regression: passing both must not raise TypeError, and `colors`
    must take precedence."""
    fig, axes = plot_summary(
        mock_inference,
        tags=["training_loss", "validation_loss"],
        overlay=overlay,
        colors=colors,
        plot_kwargs=plot_kwargs,
        verbose=False,
    )
    assert axes.shape == (expected_n_axes,)
    if colors is not None:
        # colors wins over plot_kwargs["color"]
        lines = axes[0].get_lines()
        assert [line.get_color() for line in lines] == colors
    if plot_kwargs is not None and "label" in plot_kwargs:
        assert all(ax.get_lines()[0].get_label() == "loss" for ax in axes)
    close()


def test_plot_summary_warns_when_any_tag_hits_scalar_limit(mocker, tmp_path, caplog):
    """The subsampling warning fires when a later tag reaches the scalar limit."""
    scalars = {
        "training_loss": {"step": [0], "value": [1.0]},
        "validation_loss": {"step": [0, 1], "value": [1.0, 0.5]},
    }
    mocker.patch(
        "sbi.analysis.tensorboard_output._get_event_data_from_log_dir",
        return_value={"scalars": scalars},
    )
    plot_summary(
        tmp_path,
        tags=["training_loss", "validation_loss"],
        tensorboard_scalar_limit=2,
        verbose=False,
    )
    assert "subsampling" in caplog.text
    close()


@pytest.mark.parametrize("passed", ("fig", "axes", "both"))
def test_plot_summary_into_passed_fig_or_axes(mock_inference, passed):
    """Curves land in the passed figure/axes when only one of them is given, and
    passed axes keep their layout."""
    if passed == "fig":
        fig = figure()
        kwargs = {"fig": fig}
    else:
        fig, axes = subplots(1, 2)
        fig.subplots_adjust(wspace=0.05)
        kwargs = {"axes": axes} if passed == "axes" else {"fig": fig, "axes": axes}
    out_fig, _ = plot_summary(
        mock_inference,
        tags=["training_loss", "validation_loss"],
        verbose=False,
        **kwargs,
    )
    assert out_fig is fig
    assert len(fig.axes) == 2
    assert all(len(ax.get_lines()) == 1 for ax in fig.axes)
    if passed != "fig":
        assert fig.subplotpars.wspace == 0.05
    close("all")


@pytest.mark.parametrize("kwarg", ("colors", "labels", "ylabel"))
def test_plot_summary_length_validation(mock_inference, kwarg):
    """colors/labels/ylabel with wrong length must raise ValueError, not IndexError."""
    with pytest.raises(ValueError, match=f"`{kwarg}` must have length 2"):
        plot_summary(
            mock_inference,
            tags=["training_loss", "validation_loss"],
            **{kwarg: ["only_one_entry"]},
            verbose=False,
        )


def test_plot_summary_length_validation_aggregates_errors(mock_inference):
    """Multiple wrong-length kwargs are reported in one ValueError, not iteratively."""
    with pytest.raises(ValueError) as exc:
        plot_summary(
            mock_inference,
            tags=["training_loss", "validation_loss"],
            colors=["red"],
            labels=["only_one"],
            ylabel=["a", "b", "c"],
            verbose=False,
        )
    msg = str(exc.value)
    assert "`colors`" in msg and "`labels`" in msg and "`ylabel`" in msg


@pytest.mark.parametrize(
    "overlay, n_axes_passed",
    [
        (False, 1),  # overlay=False, expects len(tags)=2 axes, got 1
        (False, 3),  # overlay=False, expects len(tags)=2 axes, got 3
        (True, 2),  # overlay=True, expects 1 axis, got 2
    ],
)
def test_plot_summary_axes_length_validation(mock_inference, overlay, n_axes_passed):
    """Mismatched user-provided `axes` must raise ValueError, not silently misbehave."""
    fig, axes = subplots(1, n_axes_passed)
    with pytest.raises(ValueError, match="`axes` must have length"):
        plot_summary(
            mock_inference,
            tags=["training_loss", "validation_loss"],
            overlay=overlay,
            fig=fig,
            axes=axes,
            verbose=False,
        )
    close(fig)


@pytest.mark.parametrize("num_parameters", (2, 4, 10))
@pytest.mark.parametrize("num_cols", (2, 3, 4))
@pytest.mark.parametrize("custom_figure", (False, True))
@pytest.mark.parametrize("plot_type", ("hist", "cdf", "cdf-diff"))
def test_sbc_rank_plot(num_parameters, num_cols, custom_figure, plot_type):
    """Test sbc plots with different num_parameters, subplot shapes and plot types."""

    num_sbc_runs = 100
    num_posterior_samples = 100
    # Create uniform bins.
    ranks = np.random.randint(
        1, num_posterior_samples + 1, size=(num_sbc_runs, num_parameters)
    )

    # Test passing custom figure.
    if custom_figure:
        fig, ax = subplots(1, num_parameters, figsize=(5, 18))
    else:
        fig, ax = None, None

    fig, ax = sbc_rank_plot(
        ranks,
        num_posterior_samples,
        plot_type=plot_type,
        fig=fig,
        ax=ax,
        **dict(num_cols=num_cols, params_in_subplots=True),
    )
    if not custom_figure:
        if num_parameters > num_cols:
            assert ax.shape == (
                int(np.ceil(num_parameters / num_cols)),
                num_cols,
            )
        else:
            assert ax.shape == (num_parameters,)
    close()


def test_sbc_rank_plot_into_passed_axes():
    """1D ranks in a list plot into a passed Axes and leave the list unchanged.

    The Axes belong to a figure made without pyplot: pyplot must not take it over,
    which fails on Matplotlib 3.10.
    """
    ranks = [torch.randint(0, 101, (100,))]
    ax = Figure().subplots()
    fignums = get_fignums()

    sbc_rank_plot(ranks, 100, plot_type="hist", ax=ax)

    assert len(ax.patches) > 0
    assert get_fignums() == fignums
    assert isinstance(ranks[0], torch.Tensor)


@pytest.mark.parametrize("plot_type", ("hist", "cdf"))
def test_sbc_rank_plot_into_passed_fig(plot_type):
    """A passed fig without ax gets the subplots."""
    fig = figure()
    ranks = np.random.default_rng(0).integers(0, 101, size=(100, 2))

    fig_out, ax = sbc_rank_plot(ranks, 100, plot_type=plot_type, fig=fig)

    assert fig_out is fig
    assert all(axis.figure is fig for axis in np.atleast_1d(ax))
    close()


def test_sbc_rank_plot_hist_keeps_y_ticks_of_shared_axes():
    """Hiding the histogram's y ticks must not clear them on axes sharing its y."""
    fig, ax = subplots(1, 2, sharey=True)
    ranks = np.random.default_rng(0).integers(0, 101, size=(100, 1))
    sbc_rank_plot(ranks, 100, plot_type="hist", fig=fig, ax=ax[:1])
    assert len(ax[1].get_yticks()) > 0
    close()


@pytest.mark.parametrize("plot_type", ("hist", "cdf", "cdf-diff"))
def test_sbc_rank_plot_bins_over_full_rank_range(plot_type):
    """Ranks, curves and bands use [0, N]; ranks are not stretched to fill it."""
    num_posterior_samples, num_sbc_runs, num_bins = 100, 200, 10
    # Over-dispersed posterior: all ranks lie in [30, 70].
    ranks = np.linspace(30, 70, num_sbc_runs).round()[:, None]
    _, ax = sbc_rank_plot(
        ranks, num_posterior_samples, num_bins=num_bins, plot_type=plot_type
    )
    ax = np.atleast_1d(ax)[0]
    band = ax.collections[0].get_paths()[0].vertices
    assert (band[:, 0].min(), band[:, 0].max()) == (0, num_posterior_samples)
    if plot_type == "hist":
        assert ax.patches[0].get_x() == 0 and ax.patches[0].get_height() == 0
        # Bins 0-8 hold 10 of the 101 integer ranks, the last bin 11.
        expected = binom(num_sbc_runs, np.array([10, 11]) / 101).ppf([0.005, 0.995])
        assert (band[:, 1].min(), band[:, 1].max()) == tuple(expected)
    else:
        x, y = ax.lines[0].get_data()
        assert ax.get_xlim() == (0, num_posterior_samples) == (x.min(), x.max())
        if plot_type == "cdf":
            assert np.all(y[: len(y) // 4] == 0)
            # The curve runs from 0 at rank 0 to 1 at rank N.
            assert (y[0], y[-1]) == (0, 1)
        else:
            assert np.abs(y).max() > 0.2
    close()


@pytest.mark.parametrize("plot_type", ("hist", "cdf", "cdf-diff"))
def test_sbc_rank_plot_bands_for_uniform_integer_ranks(plot_type):
    """Bins over [0, 10] hold one of the 11 integer ranks each, the last bin two."""
    np.testing.assert_allclose(
        plt._uniform_rank_bin_probs(10, 10), [1 / 11] * 9 + [2 / 11]
    )
    num_sbc_runs = 220
    ranks = np.tile(np.arange(11), 20)[:, None]  # every rank exactly 20 times
    _, ax = sbc_rank_plot(ranks, 10, num_bins=10, plot_type=plot_type)
    ax = np.atleast_1d(ax)[0]
    band = ax.collections[0].get_paths()[0].vertices
    if plot_type == "hist":
        # One flat band that holds the 99% interval of the 1-rank and 2-rank bins.
        expected = binom(num_sbc_runs, np.array([1, 2]) / 11).ppf([0.005, 0.995])
        assert (band[:, 1].min(), band[:, 1].max()) == tuple(expected)
    else:
        # At the right edge of bin 8 (x = 9), the CDF of uniform integer ranks is
        # 9 / 11.
        in_bin_8 = band[band[:, 0] == 9, 1]
        expected = binom(num_sbc_runs, 9 / 11).ppf([0.005, 0.995]) / num_sbc_runs
        if plot_type == "cdf-diff":
            expected -= 9 / 11
            np.testing.assert_allclose(ax.lines[0].get_ydata(), 0, atol=1e-12)
        np.testing.assert_allclose((in_bin_8.min(), in_bin_8.max()), expected)
    close()


@pytest.mark.parametrize("params_in_subplots", (True, False))
def test_sbc_rank_plot_cdf_diff_axis_fits_large_deviations(params_in_subplots):
    """The cdf-diff y-axis grows to show deviations beyond 0.5 instead of clipping."""
    # All ranks 0: the empirical CDF is 1 from the first bin on, about 0.9 above
    # the uniform CDF there.
    _, ax = sbc_rank_plot(
        np.zeros((200, 2)),
        100,
        num_bins=10,
        plot_type="cdf-diff",
        params_in_subplots=params_in_subplots,
    )
    for axis in np.atleast_1d(ax):
        largest = max(np.abs(line.get_ydata()).max() for line in axis.lines)
        assert largest == pytest.approx(1 - 10 / 101)
        assert axis.get_ylim() == (-1.0, 1.0)
    close()


@pytest.mark.parametrize("plot_type", ("cdf", "cdf-diff"))
def test_sbc_rank_plot_single_axis_shows_y_tick_labels(plot_type):
    """All parameters in one axis: hiding labels for earlier curves must not hide
    the y tick labels of the axis."""
    ranks = np.random.default_rng(0).integers(0, 101, size=(100, 2))
    fig, ax = sbc_rank_plot(ranks, 100, plot_type=plot_type)
    fig.canvas.draw()
    assert any(label.get_visible() for label in ax.get_yticklabels())
    close()


@pytest.mark.parametrize("params_in_subplots", (False, True))
def test_sbc_rank_plot_cdf_hides_y_labels_on_request(params_in_subplots):
    ranks = np.random.default_rng(0).integers(0, 101, size=(100, 2))
    fig, ax = sbc_rank_plot(
        ranks, 100, params_in_subplots=params_in_subplots, show_ylabel=False
    )
    fig.canvas.draw()
    for axis in np.atleast_1d(ax):
        assert axis.get_ylabel() == ""
        assert not any(label.get_visible() for label in axis.get_yticklabels())
    close()


def test_sbc_rank_plot_cdf_diff_axis_fits_small_deviations():
    """Small deviations and the band fill the axis instead of a fixed (-0.5, 0.5)."""
    ranks = np.random.default_rng(0).integers(0, 101, size=(1000, 2))
    _, ax = sbc_rank_plot(ranks, 100, plot_type="cdf-diff")
    band = ax.collections[0].get_paths()[0].vertices[:, 1]
    largest = max(
        np.abs(band).max(), *(np.abs(line.get_ydata()).max() for line in ax.lines)
    )
    _, top = ax.get_ylim()
    assert largest < top <= 1.1 * largest + 0.05
    close()


def test_sbc_rank_plot_cdf_diff_axis_ignores_hidden_band():
    # With 5 runs the band reaches beyond 0.5; the curve deviates by 0.4, which
    # gets 10% headroom and rounds up to 0.45.
    _, ax = sbc_rank_plot(
        np.full((5, 1), 50.0),
        100,
        num_bins=5,
        plot_type="cdf-diff",
        show_uniform_region=False,
    )
    assert ax.get_ylim() == (-0.45, 0.45)
    close()


@pytest.mark.parametrize("plot_type", ("hist", "cdf", "cdf-diff"))
@pytest.mark.parametrize(
    "ranks_labels",
    (["NPE", "NLE"], ["NPE", "NPE"], ["expected under uniformity", "NLE"]),
)
def test_sbc_rank_plot_legend_names_each_rank_set(plot_type, ranks_labels):
    rng = np.random.default_rng(0)
    ranks = [rng.integers(0, 101, size=(100, 2)) for _ in range(2)]
    _, ax = sbc_rank_plot(ranks, 100, plot_type=plot_type, ranks_labels=ranks_labels)
    legend_texts = [text.get_text() for text in ax[0].get_legend().get_texts()]
    assert legend_texts == [*ranks_labels, "expected under uniformity"]
    assert ax[1].get_legend() is None
    close()


def test_sbc_rank_plot_hist_colors():
    """Compared rank sets get distinct colors, as in the cdf plots; a single set of
    ranks is firebrick, as in Talts et al., or takes one color per parameter."""
    rng = np.random.default_rng(0)
    ranks = [rng.integers(0, 101, size=(100, 2)) for _ in range(2)]
    _, ax = sbc_rank_plot(ranks, 100, plot_type="hist")
    legend_patches = ax[0].get_legend().get_patches()[:2]
    legend_colors = [to_hex(patch.get_facecolor()) for patch in legend_patches]
    assert legend_colors == [to_hex("C0"), to_hex("C1")]
    close()

    for colors, expected in (
        (None, ["firebrick", "firebrick"]),
        (["red", "blue"], ["red", "blue"]),
    ):
        _, ax = sbc_rank_plot(ranks[0], 100, plot_type="hist", colors=colors)
        bar_colors = [to_hex(axis.patches[0].get_facecolor()) for axis in ax]
        assert bar_colors == [to_hex(color) for color in expected]
        close()


@pytest.mark.parametrize("plot_type", ("hist", "cdf", "cdf-diff"))
@pytest.mark.parametrize(
    "legend_kwargs, expected",
    (
        ({"labels": ["a", "b", "band"]}, ["a", "b", "band"]),
        ({"handles": [Line2D([], [], label="reference")]}, ["reference"]),
    ),
)
def test_sbc_rank_plot_legend_kwargs_override_entries(
    plot_type, legend_kwargs, expected
):
    rng = np.random.default_rng(0)
    ranks = [rng.integers(0, 101, size=(100, 1)) for _ in range(2)]
    _, ax = sbc_rank_plot(ranks, 100, plot_type=plot_type, legend_kwargs=legend_kwargs)
    legend_texts = [text.get_text() for text in ax[0].get_legend().get_texts()]
    assert legend_texts == expected
    close()


@pytest.mark.parametrize("num_parameters, above", ((3, True), (1, False)))
def test_sbc_rank_plot_legend_above_only_when_it_fits(num_parameters, above):
    """The legend row goes above the subplots, or inside when it would leave the
    figure, as for one parameter in the default figure size."""
    rng = np.random.default_rng(0)
    ranks = [rng.integers(0, 101, size=(100, num_parameters)) for _ in range(4)]
    fig, ax = sbc_rank_plot(ranks, 100, plot_type="hist")
    legend = ax[0].get_legend().get_window_extent()
    axes = ax[0].get_window_extent()
    assert fig.bbox.contains(legend.x1, legend.y1)
    assert (legend.y0 >= axes.y1) == above
    close()


@pytest.mark.parametrize("show_uniform_region", (True, False))
def test_sbc_rank_plot_hist_draws_the_band_once(show_uniform_region):
    rng = np.random.default_rng(0)
    ranks = [rng.integers(0, 101, size=(100, 2)) for _ in range(2)]
    _, ax = sbc_rank_plot(
        ranks, 100, plot_type="hist", show_uniform_region=show_uniform_region
    )
    for axis in ax:
        assert len(axis.collections) == int(show_uniform_region)
    close()


def test_sbc_rank_plot_legend_keeps_entries_already_on_the_axes():
    fig, ax = subplots(1, 1)
    ax.bar([10], [0.5], label="reference")  # a container, not an artist
    rng = np.random.default_rng(0)
    ranks = [rng.integers(0, 101, size=(100, 1)) for _ in range(2)]
    sbc_rank_plot(ranks, 100, plot_type="cdf", fig=fig, ax=np.array([ax]))
    legend_texts = [text.get_text() for text in ax.get_legend().get_texts()]
    assert "reference" in legend_texts
    close()


@pytest.mark.parametrize("bad_rank", (-1.0, 11.0, np.nan))
def test_sbc_rank_plot_rejects_ranks_outside_0_to_n(bad_rank):
    with pytest.raises(ValueError, match="num_posterior_samples"):
        sbc_rank_plot(np.full((10, 1), bad_rank), 10)


def test_sbc_rank_plot_bins_float32_ranks_like_the_bands():
    """float32 ranks, as returned by run_sbc, fall into the same bins as the band."""
    # For N = 14 and 50 bins, rank 7 lies on a bin edge that rounds differently
    # in float32 and float64.
    ranks = torch.arange(15, dtype=torch.float32).repeat(10)[:, None]
    _, ax = sbc_rank_plot(ranks, 14, num_bins=50, plot_type="cdf-diff")
    np.testing.assert_allclose(ax.lines[0].get_ydata(), 0, atol=1e-12)
    close()


def test_plotting_dataclass_overrides_defaults(mocker):
    """
    Verify that custom keyword arguments in `HistOffDiagOptions` correctly
    override the default values when passed to `pairplot`.
    """

    posterior_samples = torch.randn(100, 3)
    hist_off_diag_options = HistOffDiagOptions(
        np_hist_kwargs=dict(bins=40), mpl_kwargs=dict(origin="upper")
    )

    spy = mocker.spy(plt, "plt_hist_2d")
    _ = pairplot(
        samples=posterior_samples,
        upper="hist",
        upper_kwargs=hist_off_diag_options,
    )

    assert spy.call_count > 0

    args, _ = spy.call_args
    off_diag_kwargs = args[5]

    # Default values set in HistOffDiagOptions dataclass
    assert off_diag_kwargs["mpl_kwargs"]["cmap"] == 'viridis'
    assert off_diag_kwargs["np_hist_kwargs"]["density"] is False

    # Updated values
    assert off_diag_kwargs["mpl_kwargs"]["origin"] == 'upper'
    assert off_diag_kwargs["np_hist_kwargs"]["bins"] == 40

    close()


def test_plotting_fails_for_insufficient_sample_label_length():
    """
    Ensure that `pairplot` raises a `ValueError` when the number of provided
    sample labels is fewer than the number of sample dimensions.
    """

    posterior_samples = torch.randn(100, 3)
    fig_options = FigOptions(legend=True, samples_labels=[])

    with pytest.raises(ValueError, match="Provide at least as many labels as samples."):
        _ = pairplot(samples=posterior_samples, fig_kwargs=fig_options)

    close()


def test_pairplot_warns_on_offdiag_argument():
    """
    Verify that `pairplot` raises a warning when using the `offdiag` argument.
    """

    posterior_samples = torch.randn(100, 3)

    with pytest.warns():
        _ = pairplot(samples=posterior_samples, offdiag="contour")

    close()


def test_pairplot_raises_error_on_offdiag_and_upper_conflict():
    """
    Verify that `pairplot` raises a ValueError when using the `offdiag`
    and `upper` argument together.
    """

    posterior_samples = torch.randn(100, 3)

    with pytest.raises(ValueError):
        _ = pairplot(samples=posterior_samples, offdiag="contour", upper="scatter")

    close()


def _labeled_samples() -> LabeledSamples:
    return LabeledSamples(
        torch.randn(100, 2),
        name="posterior",
        dim_labels=["theta_0", "theta_1"],
        limits=[(-1.0, 1.0)],
        ticks=[(-0.5, 0.5)],
    )


def test_pairplot_uses_labeled_samples_metadata():
    ls = _labeled_samples()
    _, axes = pairplot(ls)
    assert axes[1, 1].get_xlabel() == "theta_1"
    assert axes[1, 1].get_xlim() == pytest.approx((-1.0, 1.0), abs=1e-4)
    assert axes[1, 1].get_xticks().tolist() == pytest.approx([-0.5, 0.5])
    close()

    # Explicit arguments take precedence over the container.
    _, axes = pairplot(ls, labels=["a", "b"], limits=[(-9.0, 9.0)], ticks=[(-8.0, 8.0)])
    assert axes[1, 1].get_xlabel() == "b"
    assert axes[1, 1].get_xlim() == pytest.approx((-9.0, 9.0), abs=1e-4)
    assert axes[1, 1].get_xticks().tolist() == pytest.approx([-8.0, 8.0])
    close()


@pytest.mark.parametrize(
    "samples_labels, expected",
    (
        (None, ["posterior", "samples_1"]),
        (["a", "b"], ["a", "b"]),
        (["samples_0", "samples_1"], ["samples_0", "samples_1"]),
    ),
)
def test_pairplot_legend_labels_from_labeled_samples(samples_labels, expected):
    _, axes = pairplot(
        [_labeled_samples(), torch.randn(100, 2)],
        fig_kwargs=dict(legend=True, samples_labels=samples_labels),
    )
    assert [t.get_text() for t in axes[-1, 0].get_legend().get_texts()] == expected
    close()


@pytest.mark.parametrize(
    "triangles, legend_cell",
    ((dict(upper="hist"), (-1, 0)), (dict(upper=None, lower="hist"), (0, -1))),
)
def test_pairplot_legend_cell_has_no_axis_labels(triangles, legend_cell):
    """The legend goes into an empty cell without that cell's axis labels."""
    _, axes = pairplot(torch.randn(100, 3), fig_kwargs=dict(legend=True), **triangles)
    legend_ax = axes[legend_cell]
    assert legend_ax.get_legend() is not None
    assert (legend_ax.get_xlabel(), legend_ax.get_ylabel()) == ("", "")
    close()


@pytest.mark.parametrize(
    "kwargs", (dict(dim_labels=["a"]), dict(limits=[(-1.0, 1.0)] * 3))
)
def test_labeled_samples_validation(kwargs):
    with pytest.raises(ValueError):
        LabeledSamples(torch.randn(10, 2), **kwargs)


def test_pairplot_raises_on_dimensionality_mismatch():
    with pytest.raises(ValueError, match="same number of dimensions"):
        pairplot([torch.randn(10, 2), torch.randn(10, 3)])
    close()


@pytest.mark.parametrize("square_subplots", (True, False))
def test_plotting_subplot_aspect(square_subplots):
    """
    Verify that the subplot aspect ratio is set correctly based on the
    `square_subplots` option in `FigOptions`.
    """

    posterior_samples = torch.randn(100, 3)
    fig_options = FigOptions(square_subplots=square_subplots)

    _, axes = pairplot(samples=posterior_samples, fig_kwargs=fig_options)

    axes = axes.flatten()

    for ax in axes:
        aspect = ax.get_box_aspect()
        if square_subplots:
            assert aspect == 1.0
        else:
            assert aspect is None

    close()


valid_diag_kwargs = [{}, HistDiagOptions(), None, [{}, HistDiagOptions(), None]]
valid_off_diag_kwargs = [
    {},
    HistOffDiagOptions(),
    None,
    [{}, HistOffDiagOptions(), None],
]

invalid_kwargs_inputs = [False]


@pytest.mark.parametrize(
    "kwargs",
    [
        # invalid cases
        *[
            pytest.param(
                {"diag_kwargs": value}, marks=pytest.mark.xfail(raises=TypeError)
            )
            for value in invalid_kwargs_inputs
        ],
        *[
            pytest.param(
                {"upper_kwargs": value}, marks=pytest.mark.xfail(raises=TypeError)
            )
            for value in invalid_kwargs_inputs
        ],
        *[
            pytest.param(
                {"lower_kwargs": value}, marks=pytest.mark.xfail(raises=TypeError)
            )
            for value in invalid_kwargs_inputs
        ],
        # valid cases
        *[({"diag_kwargs": v}) for v in valid_diag_kwargs],
        *[({"lower_kwargs": v}) for v in valid_off_diag_kwargs],
        *[({"upper_kwargs": v}) for v in valid_off_diag_kwargs],
    ],
)
def test_plotting_kwargs_validation(kwargs):
    """
    Validate that `pairplot` correctly enforces the types of `diag_kwargs`,
    `upper_kwargs`, and `lower_kwargs`.
    """
    posterior_samples = torch.randn(100, 3)

    _ = pairplot(samples=posterior_samples, **kwargs)

    close()


valid_diag_options = get_args(plt.DiagLiteral) + (None, ["hist", None])
valid_upper_options = get_args(plt.UpperLiteral) + (None, ["scatter", None])
valid_lower_options = get_args(plt.LowerLiteral) + (None, ["hist", None])

invalid_inputs = ["", [""]]


@pytest.mark.parametrize(
    "kwargs",
    [
        # invalid inputs
        *[
            pytest.param({"diag": value}, marks=pytest.mark.xfail(raises=ValueError))
            for value in invalid_inputs
        ],
        *[
            pytest.param({"upper": value}, marks=pytest.mark.xfail(raises=ValueError))
            for value in invalid_inputs
        ],
        *[
            pytest.param({"lower": value}, marks=pytest.mark.xfail(raises=ValueError))
            for value in invalid_inputs
        ],
        # valid inputs
        *[({"diag": value}) for value in valid_diag_options],
        *[({"upper": value}) for value in valid_upper_options],
        *[({"lower": value}) for value in valid_lower_options],
    ],
)
def test_plotting_style_arguments_validation(kwargs):
    """
    Check that the `pairplot` function correctly validates plotting
    style arguments.
    """

    posterior_samples = torch.randn(100, 3)

    _ = pairplot(samples=posterior_samples, **kwargs)

    close()


def test_marginal_plot_validates_diag_style():
    """`marginal_plot` rejects an unknown `diag` style instead of drawing nothing."""
    with pytest.raises(ValueError, match="Expected diag"):
        marginal_plot(torch.randn(100, 3), diag="cond")


@pytest.mark.filterwarnings("error:__array:DeprecationWarning")
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"diag": "kde", "upper": "kde"},
        {"upper": "contour"},
        {"diag_kwargs": {"mpl_kwargs": {"bins": 20}}},
    ],
    ids=["default", "kde", "contour", "int_bins"],
)
def test_pairplot_without_numpy_deprecation_warnings(kwargs):
    """The plot functions get numpy limits, so numpy never converts torch tensors."""
    pairplot(torch.randn(100, 2), **kwargs)
    close()


@pytest.mark.parametrize("spread", (0.0, 1e-4), ids=["spike", "near_spike"])
@pytest.mark.parametrize("plot", (pairplot, marginal_plot))
def test_hist_of_a_spike_uses_fallback_bins(plot, spread):
    """More than half the samples at (nearly) one value give a zero or tiny
    Freedman-Diaconis bin width, so the histogram uses the fallback bins."""
    samples = torch.cat([spread * torch.randn(80, 1), torch.randn(20, 1)])
    _, axes = plot(samples)
    edges = np.unique(np.ravel(axes)[0].patches[0].get_path().vertices[:, 0])
    assert len(edges) - 1 == plt._FALLBACK_NUM_BINS
    close()


@pytest.mark.parametrize("bins", (10, np.int64(10)), ids=["int", "numpy_int"])
@pytest.mark.parametrize("plot", (pairplot, marginal_plot))
def test_hist_int_bins_is_the_number_of_bins(plot, bins):
    """An integer `bins` gives that many bins over the limits, as in matplotlib and
    the 2D histogram."""
    samples = torch.rand(1000, 2)
    diag_kwargs = {"mpl_kwargs": {"bins": bins, "histtype": "bar"}}
    _, axes = plot(samples, limits=[[0, 1]], diag_kwargs=diag_kwargs)
    bars = np.ravel(axes)[0].patches
    assert len(bars) == 10
    assert bars[0].get_x() == pytest.approx(0.0, abs=1e-12)
    assert bars[-1].get_x() + bars[-1].get_width() == pytest.approx(1.0)
    close()


@pytest.mark.parametrize("bins", (0, -1, np.int64(0)))
def test_hist_rejects_non_positive_int_bins(bins):
    """A non-positive integer `bins` raises, as in matplotlib."""
    diag_kwargs = {"mpl_kwargs": {"bins": bins}}
    with pytest.raises(ValueError, match="bins must be a positive integer"):
        pairplot(torch.rand(100, 1), limits=[[0, 1]], diag_kwargs=diag_kwargs)
    close()


@pytest.mark.parametrize(
    "bins, num_bins",
    ((10, 10), (np.int64(10), 10), (None, plt._FALLBACK_NUM_BINS)),
    ids=["int", "numpy_int", "default"],
)
def test_hist_of_constant_samples_has_bins_of_positive_width(bins, num_bins):
    """Constant samples give equal inferred limits, which are widened so that the
    bins have positive width and the density is finite."""
    mpl_kwargs = {"histtype": "bar", "density": True}
    if bins is not None:
        mpl_kwargs["bins"] = bins
    _, axes = pairplot(
        torch.full((100, 1), 0.5), diag_kwargs={"mpl_kwargs": mpl_kwargs}
    )
    bars = np.ravel(axes)[0].patches
    assert len(bars) == num_bins
    assert all(bar.get_width() > 0 for bar in bars)
    assert np.isfinite([bar.get_height() for bar in bars]).all()
    close()


def test_hist_2d_of_a_spike_uses_fallback_bins():
    """The opt-in Freedman-Diaconis 2D histogram also falls back for a spike."""
    samples = torch.cat([torch.zeros(80, 2), torch.randn(20, 2)])
    upper_kwargs = {
        "bin_heuristic": "Freedman-Diaconis",
        "np_hist_kwargs": {"bins": None},
    }
    _, axes = pairplot(samples, upper_kwargs=upper_kwargs)
    shape = axes[0, 1].images[0].get_array().shape
    assert shape == (plt._FALLBACK_NUM_BINS, plt._FALLBACK_NUM_BINS)
    close()


def test_hist_2d_bins_over_float_limits():
    """The 2D histogram bins over the limits as Python floats, as before the numpy
    limits: float32 bin edges move samples that lie on an edge to another bin."""
    samples = torch.stack([torch.arange(50) / 50, torch.zeros(50)], dim=1)
    limits = torch.tensor([[0.0, 1.0], [-1.0, 1.0]])
    _, axes = pairplot(samples, limits=limits, diag=None)
    # The upper panel plots dimension 1 on x and dimension 0 on y.
    expected, _, _ = np.histogram2d(
        samples[:, 1].numpy(),
        samples[:, 0].numpy(),
        bins=50,
        range=[limits[1].tolist(), limits[0].tolist()],
    )
    assert np.array_equal(axes[0, 1].images[0].get_array(), expected.T)
    close()


@pytest.mark.parametrize(
    "plot, dims, subset, centers, axes_shape",
    [
        (marginal_plot, 2, None, [0, 50], None),
        (marginal_plot, 1, None, [0], None),
        (marginal_plot, 2, [0], [0], None),
        (pairplot, 2, [0], [0], None),
        (marginal_plot, 2, None, [0, 50], (1, 2)),
        (pairplot, 2, [0], [0], (1, 1)),
    ],
    ids=[
        "marginal_plot",
        "marginal_plot_1d",
        "marginal_plot_subset",
        "pairplot_subset",
        "marginal_plot_caller_axes",
        "pairplot_subset_caller_axes",
    ],
)
def test_plot_panels_show_their_own_dimension(plot, dims, subset, centers, axes_shape):
    """Each panel of a one-row or single-panel plot shows its own dimension, also
    on axes passed by the caller."""
    samples = torch.stack([torch.randn(500), torch.randn(500) + 50], dim=1)[:, :dims]
    fig, axes = subplots(*axes_shape, squeeze=False) if axes_shape else (None, None)
    _, axes = plot(samples, subset=subset, fig=fig, axes=axes)
    for ax, center in zip(np.ravel(axes), centers, strict=True):
        extent = ax.patches[0].get_path().get_extents()
        assert center - 10 < extent.x0 < extent.x1 < center + 10
    close()


@pytest.mark.parametrize(
    "plot, dims, subset",
    [(marginal_plot, 3, None), (marginal_plot, 1, None), (pairplot, 2, [0])],
    ids=["marginal_plot", "marginal_plot_1d", "pairplot_subset"],
)
def test_plot_overlays_on_returned_axes(plot, dims, subset):
    """Passing the returned axes back draws a second sample set on the same panels."""
    samples = torch.randn(100, dims)
    fig, axes = plot(samples, subset=subset)
    _, axes_overlay = plot(samples + 1, subset=subset, fig=fig, axes=axes)
    assert axes_overlay is axes
    for ax in np.ravel(axes):
        assert len(ax.patches) == 2
    close()


def test_plot_rejects_wrong_number_of_axes():
    """Axes with too few panels raise a ValueError."""
    fig, axes = subplots(1, 2)
    with pytest.raises(ValueError, match="must hold 3 panels"):
        marginal_plot(torch.randn(100, 3), fig=fig, axes=axes)
    close()


# --- Tests for discrete_indices support ---


def _make_mixed_samples(n: int = 200, dim: int = 4) -> torch.Tensor:
    """Helper: first 2 dims continuous, rest discrete."""
    samples = torch.randn(n, dim)
    for i in range(2, dim):
        samples[:, i] = torch.randint(0, 4, (n,)).float()
    return samples


@pytest.mark.parametrize("diag", ("hist", "kde", "scatter", "bar"))
@pytest.mark.parametrize("upper", ("scatter", "kde", "contour", "hist"))
def test_pairplot_discrete_indices(diag, upper):
    """pairplot with discrete_indices should not crash for any diag/upper combo."""
    samples = _make_mixed_samples()
    fig, _ = pairplot(samples, discrete_indices=[2, 3], diag=diag, upper=upper)
    assert isinstance(fig, Figure)
    close()


@pytest.mark.parametrize("upper", (None, "hist"), ids=["one_row", "grid"])
def test_discrete_diagonal_keeps_disabled_samples_hidden(upper):
    """A sample set with `diag=None` stays hidden on a discrete dimension."""
    samples = torch.randint(0, 4, (200, 2)).float()
    _, axes = pairplot(
        [samples, samples], diag=[None, "hist"], upper=upper, discrete_indices=[0]
    )
    # One sample set draws one bar per distinct value.
    assert len(np.ravel(axes)[0].patches) == len(torch.unique(samples[:, 0]))
    close()


@pytest.mark.parametrize(
    "samples_fn, pairplot_kwargs",
    [
        pytest.param(
            lambda: torch.randint(0, 5, (200, 3)).float(),
            dict(discrete_indices=[0, 1, 2], diag="kde", upper="kde"),
            id="all_discrete",
        ),
        pytest.param(
            lambda: _make_mixed_samples(n=200, dim=3),
            dict(discrete_indices=[2], diag="kde", upper="scatter", lower="contour"),
            id="lower_triangle",
        ),
        pytest.param(
            lambda: [_make_mixed_samples(n=100, dim=3)] * 2,
            dict(discrete_indices=[2], diag="kde", upper="scatter"),
            id="multiple_samples",
        ),
        pytest.param(
            lambda: _make_mixed_samples(),
            dict(discrete_indices=[2, 3], subset=[0, 2], diag="kde", upper="kde"),
            id="subset",
        ),
    ],
)
def test_pairplot_discrete_edge_cases(samples_fn, pairplot_kwargs):
    """Edge cases: all-discrete, lower triangle, multiple samples, subset."""
    fig, _ = pairplot(samples_fn(), **pairplot_kwargs)
    assert isinstance(fig, Figure)
    close()


@pytest.mark.parametrize("kwarg", ("diag_kwargs", "upper_kwargs", "lower_kwargs"))
def test_pairplot_warns_on_unknown_kwarg_keys(kwarg):
    """A typo in diag/upper/lower kwargs warns instead of being silently ignored."""
    plot_arg = kwarg.removesuffix("_kwargs")
    with pytest.warns(UserWarning, match="unknown keys in plot kwargs"):
        pairplot(torch.randn(100, 3), **{plot_arg: "hist", kwarg: {"typo_kwarg": 1}})
    close()


def test_pairplot_kde_percentile_levels_are_known_keys():
    """`percentile` and `levels` are KDE options, not unknown keys."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*unknown keys in plot kwargs")
        pairplot(
            torch.randn(100, 2),
            upper="kde",
            upper_kwargs=dict(percentile=True, levels=[0.68, 0.95]),
        )
    close()


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_plots_accept_device_and_grad_tensors(device):
    """Plot inputs may live on any device and require grad; a 1-D point is valid.

    Plotting omits infinite samples without modifying the caller's tensor.
    """
    device = process_device(device)
    samples = torch.randn(50, 2, device=device)
    samples[0, 0] = float("inf")
    samples.requires_grad_(True)
    point = torch.zeros(2, device=device, requires_grad=True)
    limits = torch.tensor([[-3.0, 3.0]], device=device, requires_grad=True)
    ticks = [torch.tensor([-2.0, 2.0], device=device, requires_grad=True)]
    alpha = torch.linspace(0, 1, 10, device=device, requires_grad=True)

    pairplot(samples, points=point)
    assert torch.isinf(samples[0, 0])
    pairplot(samples, points=[point], limits=limits, ticks=ticks)
    marginal_plot(samples, points=point, limits=limits, ticks=ticks)
    sbc_rank_plot(torch.randint(0, 50, (20, 2), device=device), 50)
    plot_tarp(alpha, alpha)

    density = torch.distributions.MultivariateNormal(
        torch.zeros(2, device=device), scale_tril=torch.eye(2, device=device)
    )
    condition = torch.zeros(1, 2, device=device, requires_grad=True)
    conditional_marginal_plot(density, condition, limits=limits, resolution=10)
    conditional_pairplot(
        density, condition, [[-3.0, 3.0]], points=[point], ticks=ticks, resolution=10
    )
    cpu_density = torch.distributions.MultivariateNormal(
        torch.zeros(2), scale_tril=torch.eye(2)
    )
    conditional_pairplot(cpu_density, condition, [[-3.0, 3.0]], resolution=10)
    close("all")


def test_pp_plot_lc2st_draws_one_curve_per_estimator():
    """An array is one estimator with pooled folds; a list holds one per entry."""
    rng = np.random.default_rng(0)
    # Shapes as LC2ST returns them: (n_folds, n_eval) and (n_trials, n_folds, n_eval).
    # One fold of zeros and one of ones: the pooled CDF is 0.5 below alpha = 1.
    probs = [np.stack([np.zeros(50), np.ones(50)]), rng.uniform(size=(2, 50))]
    probs_null = rng.uniform(size=(5, 2, 50))

    curves = {}
    for name, scores in (("array", probs[0]), ("list", probs)):
        _, ax = subplots()
        pp_plot_lc2st(scores, probs_null, conf_alpha=0.05, ax=ax)
        # The first line is the true null curve.
        curves[name] = [line.get_ydata() for line in ax.lines[1:]]
    close("all")

    assert len(curves["array"]) == 1
    assert len(curves["list"]) == 2
    for curve in (curves["array"][0], curves["list"][0]):
        np.testing.assert_array_equal(curve, [0.5] * 99 + [1.0])
    assert not np.array_equal(curves["list"][0], curves["list"][1])


@pytest.mark.parametrize("argument", ["labels", "colors"])
def test_pp_plot_rejects_labels_or_colors_of_wrong_length(argument: str):
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=f"1 {argument} for 2 estimators"):
        pp_plot_lc2st(
            [rng.uniform(size=50), rng.uniform(size=50)],
            rng.uniform(size=(5, 50)),
            conf_alpha=0.05,
            **{argument: ["red"]},
        )
