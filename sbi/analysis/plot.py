# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import copy
from dataclasses import replace
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    cast,
    get_args,
)
from warnings import warn

import matplotlib as mpl
import numpy as np
import torch
from matplotlib import cm
from matplotlib import pyplot as plt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import Normalize, to_rgba
from matplotlib.figure import Figure, FigureBase
from matplotlib.patches import Rectangle
from scipy.stats import binom, gaussian_kde, iqr
from torch import Tensor

from sbi.analysis.conditional_density import eval_conditional_density
from sbi.analysis.plotting_classes import (
    DEFAULT_SAMPLES_LABELS,
    DiagOptions,
    FigOptions,
    LabeledSamples,
    OffDiagOptions,
    get_default_diag_kwargs,
    get_default_offdiag_kwargs,
)
from sbi.utils.analysis_utils import pp_vals
from sbi.utils.plotting_helpers import (
    convert_to_list_of_numpy,
    ensure_numpy,
    handle_nan_infs,
    to_list_kwargs,
    to_list_string,
    update,
)
from sbi.utils.torchutils import infer_tensor_device

UpperLiteral = Literal["hist", "scatter", "contour", "kde"]
LowerLiteral = Literal["hist", "scatter", "contour", "kde"]
DiagLiteral = Literal["hist", "scatter", "kde", "bar"]
K = TypeVar("K")
KwargsType = Union[List[Optional[Union[Dict, K]]], Dict, K, None]
SampleArray = Union[np.ndarray, torch.Tensor, LabeledSamples]
SamplesType = Union[SampleArray, List[SampleArray]]
PreparedSamples = Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor]


def marginal_plot(
    samples: SamplesType,
    points: Optional[
        Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor]
    ] = None,
    limits: Optional[Union[List, torch.Tensor, np.ndarray]] = None,
    subset: Optional[List[int]] = None,
    diag: Optional[Union[List[Optional[str]], str]] = "hist",
    figsize: Optional[Tuple] = (10, 2),
    labels: Optional[List[str]] = None,
    ticks: Optional[Union[List, torch.Tensor]] = None,
    diag_kwargs: KwargsType[DiagOptions] = None,
    fig_kwargs: Optional[Union[Dict, FigOptions]] = None,
    fig: Optional[FigureBase] = None,
    axes: Optional[Axes] = None,
    **kwargs: Optional[Any],
) -> Tuple[FigureBase, Axes]:
    """
    Plot samples in a row showing 1D marginals of selected dimensions.

    Each of the plots can be interpreted as a 1D-marginal of the distribution
    that the samples were drawn from.

    Args:
        samples: Samples used to build the histogram. Either raw arrays or
            ``LabeledSamples`` containers carrying dimension labels, limits, and
            ticks. Explicit function arguments take precedence over the metadata
            stored on the containers.
        points: List of additional points to scatter.
        limits: Array containing the plot xlim for each parameter dimension. If None,
            just use the min and max of the passed samples
        subset: List containing the dimensions to plot. E.g. subset=[1,3] will plot
            plot only the 1st and 3rd dimension but will discard the 0th and 2nd (and,
            if they exist, the 4th, 5th and so on).
        diag: Plotting style for 1D marginals, {hist, scatter, kde, None}.
        figsize: Size of the entire figure.
        labels: List of strings specifying the names of the parameters.
        ticks: Position of the ticks.
        diag_kwargs: Additional arguments to adjust the diagonal plot,
            see the source code in `KdeDiagOptions`, `HistDiagOptions` or
            `ScatterDiagOptions`.
        fig_kwargs: Additional arguments to adjust the overall figure,
            see the source code in `FigOptions`.
        fig: matplotlib figure to plot on.
        axes: matplotlib axes corresponding to fig.
        **kwargs: Deprecated, will be removed in v0.29.0. Pass `FigOptions` fields
            in `fig_kwargs` and plot styles in `diag_kwargs` instead.
    Returns: figure and axis of posterior distribution plot
    """

    sample_data, labels, limits, ticks, sample_names = _unpack_labeled_samples(
        samples, labels, limits, ticks
    )

    _validate_plotting_style(diag, DiagLiteral, "diag")

    # backwards compatibility
    if len(kwargs) > 0:
        _warn_deprecated_kwargs(
            "marginal_plot",
            kwargs,
            ignored={
                "diag_kwargs": diag_kwargs,
                "fig_kwargs": fig_kwargs,
            },
            samples=sample_data,
            diag=diag,
            sample_names=sample_names,
        )
        return _marginal_plot_dep(
            samples=sample_data,
            points=points,
            limits=limits,
            subset=subset,
            diag=diag,
            figsize=figsize,
            labels=labels,
            ticks=ticks,
            fig=fig,
            axes=axes,
            **kwargs,
        )

    sample_data, _, limits = prepare_for_plot(sample_data, limits)

    # prepare kwargs and functions of the subplots
    diag_kwargs_filled, diag_func = _prepare_kwargs(
        plot=diag,
        samples=sample_data,
        get_plot_funcs=get_diag_funcs,
        get_default_kwargs=get_default_diag_kwargs,
        plot_kwargs=diag_kwargs,
    )

    # prepare fig_kwargs
    fig_kwargs_filled = _prepare_fig_kwargs(fig_kwargs, sample_data, sample_names)

    # generate plot
    return _arrange_grid(
        diag_func,
        [None],
        [None],
        diag_kwargs_filled,
        [None],
        [None],
        sample_data,
        points,
        limits,
        subset,
        figsize,
        labels,
        ticks,
        fig,
        axes,
        fig_kwargs_filled,
    )


def pairplot(
    samples: SamplesType,
    points: Optional[
        Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor]
    ] = None,
    limits: Optional[Union[List, torch.Tensor, np.ndarray]] = None,
    subset: Optional[List[int]] = None,
    upper: Optional[Union[List[Optional[UpperLiteral]], UpperLiteral]] = "hist",
    lower: Optional[Union[List[Optional[LowerLiteral]], LowerLiteral]] = None,
    diag: Optional[Union[List[Optional[DiagLiteral]], DiagLiteral]] = "hist",
    figsize: Tuple = (10, 10),
    labels: Optional[List[str]] = None,
    ticks: Optional[Union[List, torch.Tensor]] = None,
    offdiag: Optional[Union[List[Optional[str]], str]] = None,
    diag_kwargs: KwargsType[DiagOptions] = None,
    upper_kwargs: KwargsType[OffDiagOptions] = None,
    lower_kwargs: KwargsType[OffDiagOptions] = None,
    fig_kwargs: Optional[Union[Dict, FigOptions]] = None,
    fig: Optional[FigureBase] = None,
    axes: Optional[Axes] = None,
    discrete_indices: Optional[List[int]] = None,
    **kwargs: Optional[Any],
) -> Tuple[FigureBase, Axes]:
    """
    Plot samples in a 2D grid showing marginals and pairwise marginals.

    Each of the diagonal plots can be interpreted as a 1D-marginal of the distribution
    that the samples were drawn from. Each upper-diagonal plot can be interpreted as a
    2D-marginal of the distribution.

    Args:
        samples: Samples used to build the histogram. Either raw arrays or
            ``LabeledSamples`` containers carrying dimension labels, limits, and
            ticks. Explicit function arguments take precedence over the metadata
            stored on the containers.
        points: List of additional points to scatter.
        limits: Array containing the plot xlim for each parameter dimension. If None,
            just use the min and max of the passed samples
        subset: List containing the dimensions to plot. E.g. subset=[1,3] will plot
            plot only the 1st and 3rd dimension but will discard the 0th and 2nd (and,
            if they exist, the 4th, 5th and so on).
        upper: Plotting style for upper diagonal, {hist, scatter, contour, kde,
            None}.
        lower: Plotting style for lower diagonal, {hist, scatter, contour, kde,
            None}.
        diag: Plotting style for diagonal, {hist, scatter, kde, bar}.
        figsize: Size of the entire figure.
        labels: List of strings specifying the names of the parameters.
        ticks: Position of the ticks.
        offdiag: Deprecated, will be removed in v0.29.0. Use `upper` instead.
        diag_kwargs: Additional arguments to adjust the diagonal plot,
            see the source code in `KdeDiagOptions`, `HistDiagOptions`,
            `ScatterDiagOptions` or `BarDiagOptions`.
        upper_kwargs: Additional arguments to adjust the upper diagonal plot,
            see the source code in `KdeOffDiagOptions`, `HistOffDiagOptions`,
            `ScatterOffDiagOptions` or `ContourOffDiagOptions`.
        lower_kwargs: Additional arguments to adjust the lower diagonal plot,
            see the source code in `KdeOffDiagOptions`, `HistOffDiagOptions`,
            `ScatterOffDiagOptions` or `ContourOffDiagOptions`.
        fig_kwargs: Additional arguments to adjust the overall figure,
            see the source code in `FigOptions`
        fig: matplotlib figure to plot on.
        axes: matplotlib axes corresponding to fig.
        discrete_indices: List of dimension indices that contain discrete values.
            When provided, discrete dimensions automatically use bar charts on the
            diagonal (instead of kde/hist) and scatter with jitter on the
            off-diagonal (instead of kde/contour). This prevents crashes from
            KDE on integer-valued data.
        **kwargs: Deprecated, will be removed in v0.29.0. Pass `FigOptions` fields
            in `fig_kwargs` and plot styles in the `*_kwargs` arguments instead.

    Returns: figure and axis of posterior distribution plot
    """

    sample_data, labels, limits, ticks, sample_names = _unpack_labeled_samples(
        samples, labels, limits, ticks
    )

    upper = _prepare_upper(offdiag, upper)  # type: ignore

    plotting_styles = [
        (diag, DiagLiteral, "diag"),
        (upper, UpperLiteral, "upper"),
        (lower, LowerLiteral, "lower"),
    ]

    for plotting_style, literal, argument_name in plotting_styles:
        _validate_plotting_style(plotting_style, literal, argument_name)

    # Backwards compatibility
    if len(kwargs) > 0:
        _warn_deprecated_kwargs(
            "pairplot",
            kwargs,
            ignored={
                "lower": lower,
                "diag_kwargs": diag_kwargs,
                "upper_kwargs": upper_kwargs,
                "lower_kwargs": lower_kwargs,
                "fig_kwargs": fig_kwargs,
                "discrete_indices": discrete_indices,
            },
            samples=sample_data,
            diag=diag,
            sample_names=sample_names,
            upper=upper,
        )
        return _pairplot_dep(
            samples=sample_data,
            points=points,
            limits=limits,
            subset=subset,
            offdiag=offdiag,
            diag=diag,
            figsize=figsize,
            labels=labels,
            ticks=ticks,
            upper=upper,
            fig=fig,
            axes=axes,
            **kwargs,
        )

    sample_data, dim, limits = prepare_for_plot(sample_data, limits, points)

    # prepare figure kwargs
    fig_kwargs_filled = _prepare_fig_kwargs(fig_kwargs, sample_data, sample_names)

    # Prepare diag
    diag_kwargs_filled, diag_func = _prepare_kwargs(
        plot=diag,  # type: ignore
        samples=sample_data,
        get_plot_funcs=get_diag_funcs,
        get_default_kwargs=get_default_diag_kwargs,
        plot_kwargs=diag_kwargs,
    )

    # Prepare upper
    upper_kwargs_filled, upper_func = _prepare_kwargs(
        plot=upper,  # type: ignore
        samples=sample_data,
        get_plot_funcs=get_offdiag_funcs,
        get_default_kwargs=get_default_offdiag_kwargs,
        plot_kwargs=upper_kwargs,
    )

    # Prepare lower
    lower_kwargs_filled, lower_func = _prepare_kwargs(
        plot=lower,  # type: ignore
        samples=sample_data,
        get_plot_funcs=get_offdiag_funcs,
        get_default_kwargs=get_default_offdiag_kwargs,
        plot_kwargs=lower_kwargs,
    )

    return _arrange_grid(
        diag_func,
        upper_func,
        lower_func,
        diag_kwargs_filled,
        upper_kwargs_filled,
        lower_kwargs_filled,
        sample_data,
        points,
        limits,
        subset,
        figsize,
        labels,
        ticks,
        fig,
        axes,
        fig_kwargs_filled,
        discrete_indices=discrete_indices,
    )


# Plotting functions

# For a spike, where more than half the samples (nearly) share one value, the
# Freedman-Diaconis bin width is zero or tiny. Histograms that would get more bins
# than `_MAX_NUM_BINS` use `_FALLBACK_NUM_BINS` bins instead.
_MAX_NUM_BINS = 10_000
_FALLBACK_NUM_BINS = 50


def plt_hist_1d(
    ax: Axes,
    samples: np.ndarray,
    limits: torch.Tensor,
    diag_kwargs: Dict,
) -> None:
    """Plot 1D histogram."""
    hist_kwargs = copy.deepcopy(diag_kwargs["mpl_kwargs"])
    if "bins" not in hist_kwargs or hist_kwargs["bins"] is None:
        if diag_kwargs["bin_heuristic"] == "Freedman-Diaconis":
            # The Freedman-Diaconis heuristic
            binsize = 2 * iqr(samples) * len(samples) ** (-1 / 3)
            if binsize > (limits[1] - limits[0]) / _MAX_NUM_BINS:
                hist_kwargs["bins"] = np.arange(limits[0], limits[1] + binsize, binsize)
            else:
                hist_kwargs["bins"] = _FALLBACK_NUM_BINS
        else:
            # TODO: add more bin heuristics
            pass
    if isinstance(hist_kwargs["bins"], int):
        hist_kwargs["bins"] = np.linspace(limits[0], limits[1], hist_kwargs["bins"])
    ax.hist(samples, **hist_kwargs)


def plt_kde_1d(
    ax: Axes,
    samples: np.ndarray,
    limits: torch.Tensor,
    diag_kwargs: Dict,
) -> None:
    """Run 1D kernel density estimation on samples and plot it on a given axes."""
    density = gaussian_kde(samples, bw_method=diag_kwargs["bw_method"])
    xs = np.linspace(limits[0], limits[1], diag_kwargs["bins"])
    ys = density(xs)
    ax.plot(xs, ys, **diag_kwargs["mpl_kwargs"])


def plt_scatter_1d(
    ax: Axes,
    samples: np.ndarray,
    limits: torch.Tensor,
    diag_kwargs: Dict,
) -> None:
    """Plot vertical lines for each sample. Note: limits are not used."""
    for single_sample in samples:
        ax.axvline(single_sample, **diag_kwargs["mpl_kwargs"])


def plt_bar_1d(
    ax: Axes,
    samples: np.ndarray,
    limits: torch.Tensor,
    diag_kwargs: Dict,
) -> None:
    """Bar chart for discrete-valued dimension."""
    values, counts = np.unique(samples, return_counts=True)
    freqs = counts / counts.sum()
    bar_kwargs = copy.deepcopy(diag_kwargs["mpl_kwargs"])
    width = diag_kwargs.get("width", 0.8)
    ax.bar(values, freqs, width=width, **bar_kwargs)


def plt_hist_2d(
    ax: Axes,
    samples_col: np.ndarray,
    samples_row: np.ndarray,
    limits_col: Union[torch.Tensor, List],
    limits_row: Union[torch.Tensor, List],
    offdiag_kwargs: Dict,
):
    """Plot 2D histogram."""
    hist_kwargs = copy.deepcopy(offdiag_kwargs)

    # Python floats: with float32 limits, numpy bins in float32, which moves samples
    # that lie on a bin edge.
    if isinstance(limits_col, (torch.Tensor, np.ndarray)):
        limits_col = limits_col.tolist()
    if isinstance(limits_row, (torch.Tensor, np.ndarray)):
        limits_row = limits_row.tolist()

    if (
        "bins" not in hist_kwargs["np_hist_kwargs"]
        or hist_kwargs["np_hist_kwargs"]["bins"] is None
    ):
        if hist_kwargs["bin_heuristic"] == "Freedman-Diaconis":
            # The Freedman-Diaconis heuristic applied to each direction
            n_bins = []
            for samples_dim, limits_dim in (
                (samples_col, limits_col),
                (samples_row, limits_row),
            ):
                binsize = 2 * iqr(samples_dim) * len(samples_dim) ** (-1 / 3)
                width = limits_dim[1] - limits_dim[0]
                if binsize > width / _MAX_NUM_BINS:
                    n_bins.append(int(width / binsize))
                else:
                    n_bins.append(_FALLBACK_NUM_BINS)
            hist_kwargs["np_hist_kwargs"]["bins"] = n_bins
        else:
            # TODO: add more bin heuristics
            pass
    hist, xedges, yedges = np.histogram2d(
        samples_col,
        samples_row,
        range=[
            [limits_col[0], limits_col[1]],
            [limits_row[0], limits_row[1]],
        ],
        **hist_kwargs["np_hist_kwargs"],
    )
    ax.imshow(
        hist.T,
        extent=(
            xedges[0],
            xedges[-1],
            yedges[0],
            yedges[-1],
        ),
        **hist_kwargs["mpl_kwargs"],
    )


def plt_kde_2d(
    ax: Axes,
    samples_col: np.ndarray,
    samples_row: np.ndarray,
    limits_col: torch.Tensor,
    limits_row: torch.Tensor,
    offdiag_kwargs: Dict,
) -> None:
    """Run 2D Kernel Density Estimation and plot it on given axis."""
    X, Y, Z = get_kde(samples_col, samples_row, limits_col, limits_row, offdiag_kwargs)

    ax.imshow(
        Z,
        extent=(
            limits_col[0].item(),
            limits_col[1].item(),
            limits_row[0].item(),
            limits_row[1].item(),
        ),
        **offdiag_kwargs["mpl_kwargs"],
    )


def plt_contour_2d(
    ax: Axes,
    samples_col: np.ndarray,
    samples_row: np.ndarray,
    limits_col: torch.Tensor,
    limits_row: torch.Tensor,
    offdiag_kwargs: Dict,
) -> None:
    """2D Contour based on Kernel Density Estimation."""

    X, Y, Z = get_kde(samples_col, samples_row, limits_col, limits_row, offdiag_kwargs)

    ax.contour(
        X,
        Y,
        Z,
        extent=(
            limits_col[0],
            limits_col[1],
            limits_row[0],
            limits_row[1],
        ),
        levels=offdiag_kwargs["levels"],
        **offdiag_kwargs["mpl_kwargs"],
    )


def plt_scatter_2d(
    ax: Axes,
    samples_col: np.ndarray,
    samples_row: np.ndarray,
    limits_col: torch.Tensor,
    limits_row: torch.Tensor,
    offdiag_kwargs: Dict,
) -> None:
    """Scatter plot 2D. Note: limits are not used"""
    ax.scatter(
        samples_col,
        samples_row,
        **offdiag_kwargs["mpl_kwargs"],
    )


def plt_plot_2d(
    ax: Axes,
    samples_col: np.ndarray,
    samples_row: np.ndarray,
    limits_col: torch.Tensor,
    limits_row: torch.Tensor,
    offdiag_kwargs: Dict,
) -> None:
    """Plot 2D trajectory. Note: limits are not used."""

    ax.plot(
        samples_col,
        samples_row,
        **offdiag_kwargs["mpl_kwargs"],
    )


def get_kde(
    samples_col: np.ndarray,
    samples_row: np.ndarray,
    limits_col: torch.Tensor,
    limits_row: torch.Tensor,
    offdiag_kwargs: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D Kernel Density Estimation."""

    density = gaussian_kde(
        np.array([samples_col, samples_row]),
        bw_method=offdiag_kwargs["bw_method"],
    )
    X, Y = np.meshgrid(
        np.linspace(
            limits_col[0],
            limits_col[1],
            offdiag_kwargs["bins"],
        ),
        np.linspace(
            limits_row[0],
            limits_row[1],
            offdiag_kwargs["bins"],
        ),
    )
    positions = np.vstack([X.ravel(), Y.ravel()])
    Z = np.reshape(density(positions).T, X.shape)
    if offdiag_kwargs.get("percentile") and offdiag_kwargs.get("levels") is not None:
        Z = probs2contours(Z, offdiag_kwargs["levels"])
    else:
        Z = (Z - Z.min()) / (Z.max() - Z.min())
    return X, Y, Z


def get_diag_funcs(
    diag_list: List[Optional[str]],
) -> List[
    Union[
        Callable[
            [
                Axes,
                np.ndarray,
                torch.Tensor,
                Dict,
            ],
            None,
        ],
        None,
    ]
]:
    """make a list of the functions for the diagonal plots."""
    diag_funcs = []
    for diag in diag_list:
        if diag == "hist":
            diag_funcs.append(plt_hist_1d)
        elif diag == "kde":
            diag_funcs.append(plt_kde_1d)
        elif diag == "scatter":
            diag_funcs.append(plt_scatter_1d)
        elif diag == "bar":
            diag_funcs.append(plt_bar_1d)
        else:
            diag_funcs.append(None)

    return diag_funcs


def get_offdiag_funcs(
    off_diag_list: List[Optional[str]],
) -> List[
    Union[
        Callable[
            [
                Axes,
                np.ndarray,
                torch.Tensor,
                Dict,
            ],
            None,
        ],
        None,
    ]
]:
    """make a list of the functions for the off-diagonal plots."""
    offdiag_funcs = []
    for offdiag in off_diag_list:
        if offdiag == "hist" or offdiag == "hist2d":
            offdiag_funcs.append(plt_hist_2d)
        elif offdiag == "kde" or offdiag == "kde2d":
            offdiag_funcs.append(plt_kde_2d)
        elif offdiag == "contour" or offdiag == "contourf":
            offdiag_funcs.append(plt_contour_2d)
        elif offdiag == "scatter":
            offdiag_funcs.append(plt_scatter_2d)
        elif offdiag == "plot":
            offdiag_funcs.append(plt_plot_2d)
        else:
            offdiag_funcs.append(None)
    return offdiag_funcs


def _format_subplot(
    ax: Axes,
    current: str,
    limits: Union[List[List[float]], torch.Tensor],
    ticks: Optional[Union[List, torch.Tensor]],
    labels_dim: List[str],
    fig_kwargs: FigOptions,
    row: int,
    col: int,
    dim: int,
    flat: bool,
    excl_lower: bool,
) -> None:
    """
    Format subplot according to fig_kwargs and other arguments
    Args:
        ax: matplotlib axis
        current: str, 'diag','upper' or 'lower'
        limits: list of lists, limits for each dimension
        ticks: list of lists, ticks for each dimension
        labels_dim: list of strings, labels for each dimension
        fig_kwargs: FigOptions dataclass
        row: int, row index
        col: int, column index
        dim: int, number of dimensions
        flat: bool, whether the plot is flat (1 row)
        excl_lower: bool, whether lower triangle is empty

    """

    # Background color
    if (
        current in fig_kwargs.fig_bg_colors
        and fig_kwargs.fig_bg_colors[current] is not None
    ):
        ax.set_facecolor(fig_kwargs.fig_bg_colors[current])
    # Limits
    if isinstance(limits, Tensor):
        assert limits.dim() == 2, "Limits should be a 2D tensor."
        limits = limits.tolist()
    if current == "diag":
        eps = fig_kwargs.x_lim_add_eps
        ax.set_xlim((limits[col][0] - eps, limits[col][1] + eps))
    else:
        ax.set_xlim((limits[col][0], limits[col][1]))

    if current != "diag":
        ax.set_ylim((limits[row][0], limits[row][1]))

    # Ticks
    if ticks is not None:
        ax.set_xticks((ticks[col][0], ticks[col][1]))  # pyright: ignore[reportCallIssue]
        if current != "diag":
            ax.set_yticks((ticks[row][0], ticks[row][1]))  # pyright: ignore[reportCallIssue]

    # make square
    if fig_kwargs.square_subplots:
        ax.set_box_aspect(1)
    # Despine
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_position(("outward", fig_kwargs.despine["offset"]))

    # Formatting axes
    if current == "diag":  # diagonals
        if excl_lower or col == dim - 1 or flat:
            _format_axis(
                ax,
                xhide=False,
                xlabel=labels_dim[col],
                yhide=True,
                tickformatter=fig_kwargs.tickformatter,
            )
        else:
            _format_axis(ax, xhide=True, yhide=True)
    else:  # off-diagonals
        if row == dim - 1:
            _format_axis(
                ax,
                xhide=False,
                xlabel=labels_dim[col],
                yhide=True,
                tickformatter=fig_kwargs.tickformatter,
            )
        else:
            _format_axis(ax, xhide=True, yhide=True)
    if fig_kwargs.tick_labels is not None:
        ax.set_xticklabels((  # pyright: ignore[reportCallIssue]
            str(fig_kwargs.tick_labels[col][0]),
            str(fig_kwargs.tick_labels[col][1]),
        ))


def _place_legend_in_empty_cell(ax, handles, labels, legend_kw):
    """Place a legend in an empty off-diagonal cell, hiding spines, ticks and labels."""
    ax.axis("on")
    ax.set_xticks([])
    ax.set_yticks([])
    # A bottom-row cell got its x-label before it was turned off.
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(handles, labels, **legend_kw)


def _format_axis(
    ax: Axes,
    xhide: bool = True,
    yhide: bool = True,
    xlabel: str = "",
    ylabel: str = "",
    tickformatter=None,
) -> Axes:
    """Format axis spines and ticks."""
    for loc in ["right", "top", "left", "bottom"]:
        ax.spines[loc].set_visible(False)
    if xhide:
        ax.set_xlabel("")
        ax.xaxis.set_ticks_position("none")
        ax.xaxis.set_tick_params(labelbottom=False)
    if yhide:
        ax.set_ylabel("")
        ax.yaxis.set_ticks_position("none")
        ax.yaxis.set_tick_params(labelleft=False)
    if not xhide:
        ax.set_xlabel(xlabel)
        ax.xaxis.set_ticks_position("bottom")
        ax.xaxis.set_tick_params(labelbottom=True)
        if tickformatter is not None:
            ax.xaxis.set_major_formatter(tickformatter)
        ax.spines["bottom"].set_visible(True)  # pyright: ignore[reportCallIssue]
    if not yhide:
        ax.set_ylabel(ylabel)
        ax.yaxis.set_ticks_position("left")
        ax.yaxis.set_tick_params(labelleft=True)
        if tickformatter is not None:
            ax.yaxis.set_major_formatter(tickformatter)
        ax.spines["left"].set_visible(True)
    return ax


def probs2contours(
    probs: np.ndarray,
    levels: Union[List, torch.Tensor, np.ndarray],
) -> np.ndarray:
    """Takes an array of probabilities and produces an array of contours at specified
    percentile levels.
    Args:
        probs: Probability array. doesn't have to sum to 1, but it is assumed it
            contains all the mass
        levels: Percentile levels, have to be in [0.0, 1.0]. Specifies contour levels
            that include a given proportion of samples, i.e., 0.1 specifies where the
            top 10% of the density is.
    Returns:
        contours: Array of same shape as probs with percentile labels. Values in output
        array denote labels which percentile bin the probability mass belongs to.

    Example: for levels = [0.1, 0.5], output array will take on values [1.0, 0.5, 0.1],
    where elements labeled "0.1" correspond to the top 10% of the density, "0.5"
    corresponds to between top 50% to 10%, etc.
    """
    # make sure all contour levels are in [0.0, 1.0]
    levels = np.asarray(levels)
    assert np.all(levels <= 1.0) and np.all(levels >= 0.0)

    # flatten probability array
    shape = probs.shape
    probs = probs.flatten()

    # sort probabilities in descending order
    idx_sort = probs.argsort()[::-1]
    idx_unsort = idx_sort.argsort()
    probs = probs[idx_sort]

    # cumulative probabilities
    cum_probs = probs.cumsum()
    cum_probs /= cum_probs[-1]

    # create contours at levels
    contours = np.ones_like(cum_probs)
    levels = np.sort(levels)[::-1]
    for level in levels:
        contours[cum_probs <= level] = level

    # make sure contours have the order and the shape of the original
    # probability array
    contours = np.reshape(contours[idx_unsort], shape)

    return contours


def infer_limits(
    samples: List[np.ndarray],
    dim: int,
    points: Optional[List[np.ndarray]] = None,
    eps: float = 0.1,
) -> List[List[float]]:
    """Infer limits for the plot.

    Args:
        samples: List of set of samples.
        dim: Dimension of the samples.
        points: List of points.
        eps: Relative margin for the limits.
    """
    limits = []
    for d in range(dim):
        # get min and max across all sets of samples
        min_val = min(np.min(sample[:, d]) for sample in samples)
        max_val = max(np.max(sample[:, d]) for sample in samples)
        # include points in the limits
        if points is not None:
            min_val = min(min_val, min(np.min(point[:, d]) for point in points))
            max_val = max(max_val, max(np.max(point[:, d]) for point in points))
        # add margin
        max_min_range = max_val - min_val
        epsilon_range = eps * max_min_range
        limits.append([min_val - epsilon_range, max_val + epsilon_range])
    return limits


def prepare_for_plot(
    samples: Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor],
    limits: Optional[Union[List, torch.Tensor, np.ndarray]] = None,
    points: Optional[
        Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor]
    ] = None,
) -> Tuple[List[np.ndarray], int, torch.Tensor]:
    """
    Ensures correct formatting for samples and limits, and returns dimension
    of the samples.
    """

    samples = convert_to_list_of_numpy(samples)
    if points is not None:
        points = [np.atleast_2d(p) for p in convert_to_list_of_numpy(points)]

    samples = handle_nan_infs(samples)

    dim = samples[0].shape[1]
    if any(s.shape[1] != dim for s in samples):
        raise ValueError("All sample sets must have the same number of dimensions.")

    if limits is None or len(limits) == 0:
        limits = infer_limits(samples, dim, points)
    else:
        limits = [ensure_numpy(lim) for lim in limits]
        limits = [limits[0] for _ in range(dim)] if len(limits) == 1 else limits

    limits = torch.as_tensor(np.array(limits))
    return samples, dim, limits


def _unpack_labeled_samples(
    samples: SamplesType,
    labels: Optional[List[str]],
    limits: Optional[Union[List, torch.Tensor, np.ndarray]],
    ticks: Optional[Union[List, torch.Tensor]],
) -> Tuple[
    PreparedSamples,
    Optional[List[str]],
    Optional[Union[List, torch.Tensor, np.ndarray]],
    Optional[Union[List, torch.Tensor]],
    Optional[List[Optional[str]]],
]:
    """Replace ``LabeledSamples`` by their data and fill in missing plot arguments.

    Explicit arguments take precedence. Otherwise, the first container that defines
    ``dim_labels``, ``limits`` or ``ticks`` provides the value.

    Returns:
        Sample data, labels, limits, ticks, and per-sample names for the legend
        (``None`` if no container was passed).
    """
    sample_list = samples if isinstance(samples, list) else [samples]
    containers = [s for s in sample_list if isinstance(s, LabeledSamples)]
    if not containers:
        return samples, labels, limits, ticks, None  # type: ignore[return-value]

    def first_defined(attr: str) -> Any:
        values = (getattr(c, attr) for c in containers)
        return next((v for v in values if v is not None), None)

    data = [s.data if isinstance(s, LabeledSamples) else s for s in sample_list]
    names = [s.name if isinstance(s, LabeledSamples) else None for s in sample_list]
    if labels is None:
        labels = first_defined("dim_labels")
    if limits is None:
        limits = first_defined("limits")
    if ticks is None:
        ticks = first_defined("ticks")
    return data, labels, limits, ticks, names  # type: ignore[return-value]


def prepare_for_conditional_plot(condition, opts):
    """
    Ensures correct formatting for limits. Returns the margins just inside
    the domain boundaries, and the dimension of the samples.
    """
    # Dimensions
    dim = condition.shape[-1]

    # Both the diagonal and the off-diagonal evaluate on the density's device.
    density = opts["density"]
    device = getattr(density, "_device", None) or infer_tensor_device(density)
    opts["condition"] = condition.to(device or condition.device)

    # Prepare limits
    limits = [ensure_numpy(lim) for lim in opts["limits"]]
    if len(limits) == 1:
        limits = [limits[0] for _ in range(dim)]
    limits = torch.as_tensor(np.array(limits))

    # Infer the margin. This is to avoid that we evaluate the posterior **exactly**
    # at the boundary.
    limits_diffs = limits[:, 1] - limits[:, 0]
    eps_margins = limits_diffs / 1e5

    return dim, limits, eps_margins


def get_conditional_diag_func(opts, limits, eps_margins, resolution):
    """
    Returns the diag_func which returns the 1D marginal conditional plot for
    the parameter indexed by row.
    """

    def diag_func(row, **kwargs):
        p_vector = ensure_numpy(
            eval_conditional_density(
                opts["density"],
                opts["condition"],
                limits,
                row,
                row,
                resolution=resolution,
                eps_margins1=eps_margins[row],
                eps_margins2=eps_margins[row],
            )
        )
        plt.plot(
            np.linspace(
                limits[row, 0],
                limits[row, 1],
                resolution,
            ),
            p_vector,
            c=opts["samples_colors"][0],
        )

    return diag_func


def _validate_plotting_style(
    plotting_style: Union[List[Optional[str]], str, None],
    style_literal: str,
    argument_name: str,
):
    """
    This method validates if the plotting style that is passed is None or among the
    allowed plotting styles defined in style_literal.

    Args:
        plotting_style: The plotting style that is selected.
        style_literal: Allowed plotting styles.
        argument_name: The name of the argument being validated.
    """

    allowed_styles = get_args(style_literal)

    if isinstance(plotting_style, list):
        for i, val in enumerate(plotting_style):
            if val is not None and val not in allowed_styles:
                raise ValueError(
                    f"Expected {argument_name} at index {i} to be None or one"
                    f" of {allowed_styles} but got {val}."
                )
    elif plotting_style is not None and plotting_style not in allowed_styles:
        raise ValueError(
            f"Expected {argument_name} to be None, a list or one"
            f" of {allowed_styles} but got {plotting_style}."
        )


def _prepare_kwargs(
    plot: Optional[Union[List[Optional[str]], str]],
    samples: Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor],
    get_plot_funcs: Callable,
    get_default_kwargs: Callable,
    plot_kwargs: KwargsType,
) -> Tuple[List[Optional[Dict]], List[Optional[Callable]]]:
    """
    Prepares a list of plotting functions and their corresponding kwargs per sample.

    Args:
        plot: Plot type(s) to use (e.g., 'scatter', 'kde', etc.).
        samples: Input samples to be plotted.
        get_plot_funcs: Function that maps plot names to callable plot functions.
        get_default_kwargs: Function that generates default kwargs for each plot type.
        plot_kwargs: User-specified overrides for the plot kwargs.

    Returns:
        - List of merged keyword arguments for each sample.
        - List of corresponding plot functions.
    """

    plot_list = to_list_string(plot, len(samples))
    plot_kwargs_list = to_list_kwargs(plot_kwargs, len(samples))
    plot_func = get_plot_funcs(plot_list)
    plot_kwargs_filled = []
    for i, (plot_i, plot_kwargs_i) in enumerate(
        zip(plot_list, plot_kwargs_list, strict=False)
    ):
        plot_kwarg_filled_i = get_default_kwargs(plot_i, i)
        if plot_kwargs_i is not None and plot_kwarg_filled_i:
            unknown_keys = set(plot_kwargs_i.keys()) - set(plot_kwarg_filled_i.keys())
            if unknown_keys:
                warn(
                    f"Ignoring unknown keys in plot kwargs: {sorted(unknown_keys)}. "
                    f"Valid keys are: {sorted(plot_kwarg_filled_i.keys())}. "
                    "Pass matplotlib keywords inside `mpl_kwargs`.",
                    UserWarning,
                    stacklevel=3,
                )
        plot_kwarg_filled_i = update(plot_kwarg_filled_i, plot_kwargs_i)
        plot_kwargs_filled.append(plot_kwarg_filled_i)

    return plot_kwargs_filled, plot_func


def _prepare_fig_kwargs(
    fig_kwargs: Optional[Union[Dict, FigOptions]],
    samples: Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor],
    sample_names: Optional[List[Optional[str]]] = None,
) -> FigOptions:
    """
    Converts user-provided figure keyword arguments into a FigOptions dataclass.

    This function ensures that figure configuration is consistently represented as a
    ``FigOptions`` dataclass, regardless of whether the user supplies no options,
    a dictionary of keyword arguments, or an existing ``FigOptions`` instance.

    Args:
        fig_kwargs: User-provided figure keyword arguments.
        samples: Input samples to be plotted.
        sample_names: Per-sample names taken from ``LabeledSamples`` containers.
            Used as legend labels when the names were not configured explicitly.

    Raises:
        ValueError: If the number of sample labels is less than
            the number of samples when a legend is specified.

    Returns:
        FigOptions dataclass.
    """

    if fig_kwargs is None:
        fig_kwargs = FigOptions()
    elif isinstance(fig_kwargs, dict):
        fig_kwargs = FigOptions(**fig_kwargs)

    sample_labels = fig_kwargs.samples_labels
    if sample_names is not None and fig_kwargs.legend and sample_labels is None:
        sample_labels = [
            name if name is not None else f"samples_{idx}"
            for idx, name in enumerate(sample_names)
        ]
    if sample_labels is None:
        sample_labels = list(DEFAULT_SAMPLES_LABELS)

    if fig_kwargs.legend and len(sample_labels) < len(samples):
        raise ValueError("Provide at least as many labels as samples.")

    return replace(fig_kwargs, samples_labels=sample_labels)


def _warn_deprecated_kwargs(
    func_name: str,
    kwargs: Dict[str, Any],
    ignored: Dict[str, Any],
    samples: PreparedSamples,
    diag: Optional[Union[str, Sequence[Optional[str]]]],
    sample_names: Optional[List[Optional[str]]],
    upper: Optional[Union[str, Sequence[Optional[str]]]] = None,
) -> None:
    """Warn that `kwargs` make `func_name` use its old implementation.

    Args:
        func_name: Public name of the plotting function.
        kwargs: The deprecated keyword arguments that were passed.
        ignored: Newer arguments that the old implementation does not use. Those
            that are not None are named in the warning.
        samples: The sample set(s) passed to the old implementation.
        diag: The diagonal style(s). Named in the warning if the old
            implementation does not draw them as asked.
        sample_names: Names of the `LabeledSamples`, which the old implementation
            drops. Named in the warning if any is set.
        upper: The upper-triangle style(s) of `pairplot`. They decide whether the
            old implementation draws scatter lines on the diagonal.
    """
    message = (
        f"`{func_name}` got the deprecated keyword arguments {sorted(kwargs)}. "
        "They are deprecated since sbi v0.23.0 and will be removed in v0.29.0. "
        "Pass `FigOptions` fields in `fig_kwargs` and plot styles in the "
        "`*_kwargs` arguments (see `sbi.analysis.plotting_classes`)."
    )
    dropped = [name for name, value in ignored.items() if value is not None]
    # Per sample set, the old diagonal draws "hist" or "kde" if asked. Otherwise it
    # draws scatter lines if that set's upper style is "scatter", and nothing if not.
    # Like the old implementation, use one style per set and ignore extra entries.
    n = len(samples) if isinstance(samples, list) else 1
    diags = diag if isinstance(diag, list) else [diag] * n
    uppers = upper if isinstance(upper, list) else [upper] * n
    if any(
        d not in ("hist", "kde", "scatter" if u == "scatter" else None)
        for d, u in zip(diags[:n], uppers[:n], strict=False)
    ):
        dropped.append("diag")
    if any(sample_names or []):
        dropped.append("LabeledSamples names")
    if dropped:
        message += f" This call uses the old implementation, which ignores {dropped}."
    # stacklevel=3 points at the line that called `pairplot` or `marginal_plot`.
    warn(message, FutureWarning, stacklevel=3)


def _prepare_upper(
    offdiag: Optional[Union[List[Optional[str]], str]],
    upper: Optional[Union[List[Optional[str]], str]],
) -> Optional[Union[List[Optional[str]], str]]:
    """
    Handles deprecated 'offdiag' argument by falling back to 'upper'.

    If 'offdiag' is provided, a deprecation warning is issued and its value is used.
    Otherwise, 'upper' is returned.

    Args:
        offdiag: Deprecated off-diagonal plot specifier.
        upper: New argument to specify upper triangle plot behavior.

    Returns:
        Resolved plot specification.
    """

    if offdiag is not None:
        if upper != "hist" and offdiag != upper:
            raise ValueError(
                "You have passed mismatching values to both upper and offdiag"
                " arguments. offdiag is deprecated, use upper instead."
            )
        # stacklevel=3 points at the line that called `pairplot`.
        warn(
            "`offdiag` is deprecated since sbi v0.23.0 and will be removed in "
            "v0.29.0. Use `upper` instead.",
            FutureWarning,
            stacklevel=3,
        )
    return offdiag or upper


def conditional_marginal_plot(
    density: Any,
    condition: torch.Tensor,
    limits: Union[List, torch.Tensor],
    points: Optional[
        Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor]
    ] = None,
    subset: Optional[List[int]] = None,
    resolution: int = 50,
    figsize: Tuple = (10, 10),
    labels: Optional[List[str]] = None,
    ticks: Optional[Union[List, torch.Tensor]] = None,
    fig=None,
    axes=None,
    **kwargs,
):
    r"""
    Plot conditional distribution given all other parameters.

    The conditionals can be interpreted as slices through the `density` at a location
    given by `condition`.

    For example:
    Say we have a 3D density with parameters $\theta_0$, $\theta_1$, $\theta_2$ and
    a condition $c$ passed by the user in the `condition` argument.
    For the plot of $\theta_0$ on the diagonal, this will plot the conditional
    $p(\theta_0 | \theta_1=c[1], \theta_2=c[2])$. All other diagonals and are built in
    the corresponding way.

    Args:
        density: Probability density with a `log_prob()` method.
        condition: Condition that all but the one/two regarded parameters are fixed to.
            The condition should be of shape (1, dim_theta), i.e. it could e.g. be
            a sample from the posterior distribution.
        limits: Limits in between which each parameter will be evaluated.
        points: Additional points to scatter.
        subset: List containing the dimensions to plot. E.g. subset=[1,3] will plot
            plot only the 1st and 3rd dimension but will discard the 0th and 2nd (and,
            if they exist, the 4th, 5th and so on)
        resolution: Resolution of the grid at which we evaluate the `pdf`.
        figsize: Size of the entire figure.
        labels: List of strings specifying the names of the parameters.
        ticks: Position of the ticks.
        points_colors: Colors of the `points`.

        fig: matplotlib figure to plot on.
        axes: matplotlib axes corresponding to fig.
        **kwargs: Additional arguments to adjust the plot, e.g., `samples_colors`,
            `points_colors` and many more, see the source code in `_get_default_opts()`
            in `sbi.analysis.plot` for details.

    Returns: figure and axis of posterior distribution plot
    """

    # Setting these is required because _marginal will check if opts['diag'] is
    # `None`. This would break if opts has no key 'diag'.
    diag = "cond"

    opts = _get_default_opts()
    # update the defaults dictionary by the current values of the variables (passed by
    # the user)
    opts = update(opts, locals())
    opts = update(opts, kwargs)

    dim, limits, eps_margins = prepare_for_conditional_plot(condition, opts)

    diag_func = get_conditional_diag_func(opts, limits, eps_margins, resolution)

    return _arrange_plots(
        diag_func, None, dim, limits, points, opts, fig=fig, axes=axes
    )


def conditional_pairplot(
    density: Any,
    condition: torch.Tensor,
    limits: Union[List, torch.Tensor],
    points: Optional[
        Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor]
    ] = None,
    subset: Optional[List[int]] = None,
    resolution: int = 50,
    figsize: Tuple = (10, 10),
    labels: Optional[List[str]] = None,
    ticks: Optional[Union[List, torch.Tensor]] = None,
    fig=None,
    axes=None,
    **kwargs,
):
    r"""
    Plot conditional distribution given all other parameters.

    The conditionals can be interpreted as slices through the `density` at a location
    given by `condition`.

    For example:
    Say we have a 3D density with parameters $\theta_0$, $\theta_1$, $\theta_2$ and
    a condition $c$ passed by the user in the `condition` argument.
    For the plot of $\theta_0$ on the diagonal, this will plot the conditional
    $p(\theta_0 | \theta_1=c[1], \theta_2=c[2])$. For the upper
    diagonal of $\theta_1$ and $\theta_2$, it will plot
    $p(\theta_1, \theta_2 | \theta_0=c[0])$. All other diagonals and upper-diagonals
    are built in the corresponding way.

    Args:
        density: Probability density with a `log_prob()` method.
        condition: Condition that all but the one/two regarded parameters are fixed to.
            The condition should be of shape (1, dim_theta), i.e. it could e.g. be
            a sample from the posterior distribution.
        limits: Limits in between which each parameter will be evaluated.
        points: Additional points to scatter.
        subset: List containing the dimensions to plot. E.g. subset=[1,3] will plot
            plot only the 1st and 3rd dimension but will discard the 0th and 2nd (and,
            if they exist, the 4th, 5th and so on)
        resolution: Resolution of the grid at which we evaluate the `pdf`.
        figsize: Size of the entire figure.
        labels: List of strings specifying the names of the parameters.
        ticks: Position of the ticks.
        points_colors: Colors of the `points`.

        fig: matplotlib figure to plot on.
        axes: matplotlib axes corresponding to fig.
        **kwargs: Additional arguments to adjust the plot, e.g., `samples_colors`,
            `points_colors` and many more, see the source code in `_get_default_opts()`
            in `sbi.analysis.plot` for details.

    Returns: figure and axis of posterior distribution plot
    """
    # Setting these is required because _pairplot_scaffold will check if opts['diag'] is
    # `None`. This would break if opts has no key 'diag'. Same for 'upper'.
    diag = "cond"
    offdiag = "cond"

    # Keep backwards compatibility with any legacy opts passed via kwargs
    opts = {
        "density": density,
        "condition": condition,
        "limits": limits,
        "points": points,
        "subset": subset,
        "resolution": resolution,
        "figsize": figsize,
        "labels": labels,
        "ticks": ticks,
        "diag": diag,
        "upper": offdiag,
        "lower": None,
        "samples_colors": plt.rcParams["axes.prop_cycle"].by_key()["color"],
        **kwargs,
    }

    dim, limits, eps_margins = prepare_for_conditional_plot(condition, opts)
    samples = [np.empty((0, dim))]

    raw_fig_kwargs = opts.get("fig_kwargs")
    # Normalize fig_kwargs via shared helper (handles None and legend defaults)
    fig_kwargs = _prepare_fig_kwargs(raw_fig_kwargs, samples)

    # Preserve legacy top-level sample color override if fig_kwargs didn't specify one
    if isinstance(raw_fig_kwargs, dict) and "samples_colors" in raw_fig_kwargs:
        opts["samples_colors"] = fig_kwargs.samples_colors
    elif isinstance(raw_fig_kwargs, FigOptions):
        if fig_kwargs.samples_colors is not None:
            opts["samples_colors"] = fig_kwargs.samples_colors

    # Preserve legacy top-level title / points_colors overrides on frozen FigOptions
    fig_overrides = {}
    if "title" in kwargs and fig_kwargs.title is None:
        fig_overrides["title"] = kwargs["title"]
    if "points_colors" in kwargs:
        fig_overrides["points_colors"] = kwargs["points_colors"]
    if fig_overrides:
        fig_kwargs = replace(fig_kwargs, **fig_overrides)

    # Normalize subset (handles int, list, or None)
    if subset is None:
        plot_subset = list(range(dim))
    elif isinstance(subset, int):
        plot_subset = [subset]
    else:
        plot_subset = list(subset)

    raw_diag_func = get_conditional_diag_func(opts, limits, eps_margins, resolution)

    def diag_func(ax, sample_col, lim_col, kw):
        if opts.get("diag") is None:
            ax.axis("off")
            return
        plt.sca(ax)
        spec = ax.get_subplotspec()
        col_idx = plot_subset[spec.colspan.start] if spec is not None else 0
        return raw_diag_func(col_idx)

    def offdiag_func(ax, sample_row, sample_col, lim_row, lim_col, kw):
        if "offdiag" in opts and opts["offdiag"] is None:
            ax.axis("off")
            return
        plt.sca(ax)
        spec = ax.get_subplotspec()
        row = plot_subset[spec.rowspan.start] if spec is not None else 0
        col = plot_subset[spec.colspan.start] if spec is not None else 0
        p_image = ensure_numpy(
            eval_conditional_density(
                opts["density"],
                opts["condition"],
                limits,
                row,
                col,
                resolution=resolution,
                eps_margins1=eps_margins[row],
                eps_margins2=eps_margins[col],
            )
        )
        ax.imshow(
            p_image.T,
            origin="lower",
            extent=(
                limits[col, 0].item(),
                limits[col, 1].item(),
                limits[row, 0].item(),
                limits[row, 1].item(),
            ),
            aspect="auto",
        )

    fig, out_axes = _arrange_grid(
        diag_funcs=[diag_func],
        upper_funcs=[offdiag_func],
        lower_funcs=[None],
        diag_kwargs=[opts],
        upper_kwargs=[opts],
        lower_kwargs=[None],
        samples=samples,
        points=points,
        limits=limits,
        subset=plot_subset,
        figsize=figsize,
        labels=labels,
        ticks=ticks,
        fig=fig,
        axes=axes,
        fig_kwargs=fig_kwargs,
    )

    # Preserve 2D axes array shape for 1-panel plots
    if len(plot_subset) == 1 and not isinstance(out_axes, np.ndarray):
        out_axes = np.array([[out_axes]], dtype=object)

    return fig, out_axes 


_OFFDIAG_NEEDS_DISCRETE_FALLBACK = {plt_kde_2d, plt_contour_2d, plt_hist_2d}


def _min_spacing(samples: np.ndarray, default: float = 1.0) -> float:
    """Return the minimum spacing between unique values in *samples*.

    Falls back to *default* when fewer than two unique values exist.
    """
    unique = np.unique(samples)
    if len(unique) < 2:
        return default
    return float(np.min(np.diff(unique)))


def _discrete_offdiag_override(
    func: Optional[Callable],
    kwargs: Optional[Dict],
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    a_discrete: bool,
    b_discrete: bool,
    sample_ind: int,
) -> Tuple[Optional[Callable], Optional[Dict], np.ndarray, np.ndarray]:
    """Override off-diagonal function and add jitter for discrete dimensions.

    When either dimension is discrete, KDE/contour/hist2d would fail or produce
    misleading smooth densities. This falls back to scatter and adds small
    uniform jitter to discrete axes so that overlapping points become visible.
    """
    if func in _OFFDIAG_NEEDS_DISCRETE_FALLBACK:
        func = plt_scatter_2d
        kwargs = get_default_offdiag_kwargs("scatter", sample_ind)

    # Add jitter to discrete dimension(s) for scatter-like plots.
    # Jitter magnitude is 15% of the minimum spacing between unique values,
    # so points spread out but never overlap with neighbours.
    # Seed varies by sample_ind so different sample sets get distinct jitter.
    rng = np.random.default_rng(sample_ind)
    if a_discrete:
        jitter_a = 0.15 * _min_spacing(samples_a)
        samples_a = samples_a + rng.uniform(-jitter_a, jitter_a, size=len(samples_a))
    if b_discrete:
        jitter_b = 0.15 * _min_spacing(samples_b)
        samples_b = samples_b + rng.uniform(-jitter_b, jitter_b, size=len(samples_b))

    return func, kwargs, samples_a, samples_b


def _arrange_grid(
    diag_funcs: List[Optional[Callable]],
    upper_funcs: List[Optional[Callable]],
    lower_funcs: List[Optional[Callable]],
    diag_kwargs: List[Optional[Dict]],
    upper_kwargs: List[Optional[Dict]],
    lower_kwargs: List[Optional[Dict]],
    samples: List[np.ndarray],
    points: Optional[
        Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor]
    ],
    limits: torch.Tensor,
    subset: Optional[List[int]],
    figsize: Optional[Tuple],
    labels: Optional[List[str]],
    ticks: Optional[Union[List, torch.Tensor]],
    fig: Optional[FigureBase],
    axes: Optional[Axes],
    fig_kwargs: FigOptions,
    discrete_indices: Optional[List[int]] = None,
) -> Tuple[FigureBase, Axes]:
    """
    Arranges the plots for any function that plots parameters either in a row of 1D
    marginals or a pairplot setting.

    Args:
        diag_funcs: List of plotting function that will be executed for the diagonal
            elements of the plot (or the columns of a row of 1D marginals).
        upper_funcs: List of plotting function that will be executed for the
            upper-diagonal elements of the plot. None if we are in a 1D setting.
        lower_funcs: List of plotting function that will be executed for the
            lower-diagonal elements of the plot. None if we are in a 1D setting.
        diag_kwargs: Additional arguments to adjust the diagonal plot,
            see the source code in `get_default_diag_kwargs`
        upper_kwargs: Additional arguments to adjust the upper diagonal plot,
            see the source code in `get_default_offdiag_kwargs`
        lower_kwargs: Additional arguments to adjust the lower diagonal plot,
            see the source code in `get_default_offdiag_kwargs`
        samples: List of samples given to the plotting functions
        points: List of additional points to scatter.
        limits: Limits for each dimension / axis.
        subset: List containing the dimensions to plot. E.g. subset=[1,3] will plot
            plot only the 1st and 3rd dimension
        figsize: Size of the entire figure.
        labels: List of strings specifying the names of the parameters.
        ticks: Position of the ticks.
        fig: matplotlib figure to plot on.
        axes: matplotlib axes corresponding to fig.
        fig_kwargs: Additional arguments to adjust the overall figure,
            see the source code in `FigOptions`
        discrete_indices: Optional list of dimension indices treated as discrete.
            When provided, diagonal plots for these dimensions use bar charts,
            and off-diagonal plots involving these dimensions fall back to
            jittered scatter plots.

    Returns:
        Fig: matplotlib figure
        Axes: matplotlib axes
    """
    dim = samples[0].shape[1]
    discrete_set = set(discrete_indices) if discrete_indices is not None else set()

    # Prepare points
    if points is None:
        points = []
    points = [np.atleast_2d(p) for p in convert_to_list_of_numpy(points)]
    # TODO: add asserts checking compatibility of dimensions

    # Prepare labels
    if labels == [] or labels is None:
        labels = ["dim {}".format(i + 1) for i in range(dim)]

    # Prepare ticks
    if ticks is not None:
        ticks = [ensure_numpy(t) for t in ticks]
        if len(ticks) == 1:
            ticks = [ticks[0] for _ in range(dim)]
        elif ticks == []:
            ticks = None

    # Figure out if we subset the plot
    if subset is None:
        rows = cols = dim
        subset = [i for i in range(dim)]
    else:
        if isinstance(subset, int):
            subset = [subset]
        elif isinstance(subset, list):
            pass
        else:
            raise NotImplementedError
        rows = cols = len(subset)

    # check which subplots are empty
    excl_lower = all(v is None for v in lower_funcs)
    excl_upper = all(v is None for v in upper_funcs)
    excl_diag = all(v is None for v in diag_funcs)
    flat = excl_lower and excl_upper
    _legend_handles: Optional[tuple] = None  # type: ignore
    # select the subset of rows and cols to be plotted
    if flat:
        rows = 1
        subset_rows = [None]
    else:
        subset_rows = subset
    subset_cols = subset

    # Create fig and axes if they were not passed.
    if fig is None or axes is None:
        fig, axes = plt.subplots(rows, cols, figsize=figsize, **fig_kwargs.subplots)  # pyright: ignore reportAssignmenttype
    # `axes` is one Axes, a row of Axes or a grid, depending on the layout and on
    # the caller. Index the panels through one (rows, cols) grid.
    grid = np.asarray(axes, dtype=object)
    if grid.size != rows * cols:
        raise ValueError(
            f"Passed axes must hold {rows * cols} panels for a {rows} x {cols} "
            f"layout, got {grid.size}."
        )
    grid = grid.reshape(rows, cols)
    # numpy warns about torch tensors, so the plot functions get numpy limits.
    limits_np = np.asarray(limits)

    # Style figure
    fig.subplots_adjust(**fig_kwargs.fig_subplots_adjust)
    fig.suptitle(fig_kwargs.title or "", **fig_kwargs.title_format)

    # Main Loop through all subplots, style and create the figures
    for row_idx, row in enumerate(subset_rows):
        for col_idx, col in enumerate(subset_cols):
            if flat or row == col:
                current = "diag"
            elif row < col:
                current = "upper"
            else:
                current = "lower"

            ax = grid[row_idx, col_idx]
            # Diagonals
            _format_subplot(
                ax,  # pyright: ignore reportArgumentType
                current,
                limits,
                ticks,
                labels,
                fig_kwargs,
                row,
                col,
                dim,
                flat,
                excl_lower,
            )
            if current == "diag":
                if excl_diag:
                    ax.axis("off")  # pyright: ignore reportOptionalMemberAccess
                else:
                    for sample_ind, sample in enumerate(samples):
                        diag_f = diag_funcs[sample_ind]
                        diag_kw = diag_kwargs[sample_ind]
                        # Override diagonal for discrete dimensions: use bar.
                        if col in discrete_set and diag_f not in (None, plt_bar_1d):
                            diag_f = plt_bar_1d
                            bar_defaults = get_default_diag_kwargs("bar", sample_ind)
                            user_mpl = (diag_kw or {}).get("mpl_kwargs", {})
                            if "color" in user_mpl:
                                bar_defaults.setdefault("mpl_kwargs", {})["color"] = (
                                    user_mpl["color"]
                                )
                            diag_kw = bar_defaults
                        # Reverse: bar on a continuous dimension → fall back to hist.
                        elif col not in discrete_set and diag_f is plt_bar_1d:
                            diag_f = plt_hist_1d
                            diag_kw = get_default_diag_kwargs("hist", sample_ind)
                        # Add sample label on the first diagonal cell for legend.
                        if (
                            fig_kwargs.legend
                            and col == subset[0]
                            and diag_kw is not None
                        ):
                            diag_kw = copy.deepcopy(diag_kw)
                            diag_kw.setdefault("mpl_kwargs", {})["label"] = (
                                fig_kwargs.samples_labels[sample_ind]  # pyright: ignore reportOptionalSubscript
                            )
                        if callable(diag_f):
                            diag_f(ax, sample[:, col], limits_np[col], diag_kw)

                if len(points) > 0:
                    extent = ax.get_ylim()  # pyright: ignore reportOptionalMemberAccess
                    for n, v in enumerate(points):
                        ax.plot(  # pyright: ignore reportOptionalMemberAccess
                            [v[:, col], v[:, col]],
                            extent,
                            color=fig_kwargs.points_colors[n],
                            **fig_kwargs.points_diag,
                            label=fig_kwargs.points_labels[n],
                        )
                if fig_kwargs.legend and col == subset[0]:
                    _legend_handles = ax.get_legend_handles_labels()  # pyright: ignore reportOptionalMemberAccess

            # Off-diagonals: both triangles plot x = column, y = row.
            else:
                if current == "upper":
                    funcs, kwargs, excluded = upper_funcs, upper_kwargs, excl_upper
                else:
                    funcs, kwargs, excluded = lower_funcs, lower_kwargs, excl_lower
                if excluded:
                    ax.axis("off")  # pyright: ignore reportOptionalMemberAccess
                else:
                    col_discrete = col in discrete_set
                    row_discrete = row in discrete_set
                    for sample_ind, sample in enumerate(samples):
                        offdiag_f = funcs[sample_ind]
                        offdiag_kw = kwargs[sample_ind]
                        samples_col = sample[:, col]
                        samples_row = sample[:, row]
                        if col_discrete or row_discrete:
                            offdiag_f, offdiag_kw, samples_col, samples_row = (
                                _discrete_offdiag_override(
                                    offdiag_f,
                                    offdiag_kw,
                                    samples_col,
                                    samples_row,
                                    col_discrete,
                                    row_discrete,
                                    sample_ind,
                                )
                            )
                        if callable(offdiag_f):
                            offdiag_f(
                                ax,
                                samples_col,
                                samples_row,
                                limits_np[col],
                                limits_np[row],
                                offdiag_kw,
                            )
                    if len(points) > 0:
                        for n, v in enumerate(points):
                            ax.plot(  # pyright: ignore reportOptionalMemberAccess
                                v[:, col],
                                v[:, row],
                                color=fig_kwargs.points_colors[n],
                                **fig_kwargs.points_offdiag,
                            )
    # Place legend in an empty off-diagonal cell if available, otherwise on the
    # first diagonal cell.
    if fig_kwargs.legend and _legend_handles is not None:
        handles, legend_labels = _legend_handles
        if not flat:
            legend_kw = fig_kwargs.legend_kwargs.copy()
            legend_kw.setdefault("loc", "center")
            legend_kw.setdefault("frameon", False)
            if excl_lower and rows > 1:
                # Lower triangle is empty: use bottom-left cell.
                legend_ax = grid[-1, 0]
                _place_legend_in_empty_cell(
                    legend_ax, handles, legend_labels, legend_kw
                )
            elif excl_upper and rows > 1:
                # Upper triangle is empty: use top-right cell.
                legend_ax = grid[0, -1]
                _place_legend_in_empty_cell(
                    legend_ax, handles, legend_labels, legend_kw
                )
            else:
                # Both triangles plotted: fall back to first diagonal cell.
                grid[0, 0].legend(handles, legend_labels, **fig_kwargs.legend_kwargs)
        else:
            grid[0, 0].legend(handles, legend_labels, **fig_kwargs.legend_kwargs)

    # Add dots if we subset
    if len(subset) < dim:
        if flat:
            ax = grid[0, -1]
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            text_kwargs = {"fontsize": plt.rcParams["font.size"] * 2.0}  # pyright: ignore[reportOptionalOperand]
            ax.text(x1 + (x1 - x0) / 8.0, (y0 + y1) / 2.0, "...", **text_kwargs)
        else:
            for row in range(len(subset)):
                ax = grid[row, -1]
                x0, x1 = ax.get_xlim()
                y0, y1 = ax.get_ylim()
                text_kwargs = {"fontsize": plt.rcParams["font.size"] * 2.0}  # pyright: ignore[reportOptionalOperand]
                ax.text(x1 + (x1 - x0) / 8.0, (y0 + y1) / 2.0, "...", **text_kwargs)
                if row == len(subset) - 1:
                    ax.text(
                        x1 + (x1 - x0) / 12.0,
                        y0 - (y1 - y0) / 1.5,
                        "...",
                        rotation=-45,
                        **text_kwargs,
                    )

    return fig, axes  # pyright: ignore[reportReturnType]


def sbc_rank_plot(
    ranks: Union[Tensor, np.ndarray, List[Tensor], List[np.ndarray]],
    num_posterior_samples: int,
    num_bins: Optional[int] = None,
    plot_type: str = "cdf",
    parameter_labels: Optional[List[str]] = None,
    ranks_labels: Optional[List[str]] = None,
    colors: Optional[List[str]] = None,
    fig: Optional[Figure] = None,
    ax: Optional[Axes] = None,
    figsize: Optional[tuple] = None,
    **kwargs,
) -> Tuple[Figure, Axes]:
    """Plot simulation-based calibration ranks as empirical CDFs or histograms.

    Additional options can be passed via the kwargs argument, see _sbc_rank_plot.

    Args:
        ranks: Tensor of ranks to be plotted shape (num_sbc_runs, num_parameters),
            or (num_sbc_runs,) for a single parameter, or list of Tensors when
            comparing several sets of ranks, e.g., set of ranks obtained from
            different methods.
        num_posterior_samples: number of posterior samples used to compute the
            ranks. Ranks must lie in [0, num_posterior_samples].
        num_bins: number of bins used for binning the ranks, default is
            num_sbc_runs / 10 for CDF and cdf-diff plots, num_sbc_runs / 20 for
            histograms.
        plot_type: type of SBC plot: "hist" for histograms, "cdf" for empirical CDFs,
            or "cdf-diff" for empirical CDF differences from uniformity.
        parameter_labels: list of labels for each parameter dimension.
        ranks_labels: list of labels for each set of ranks.
        colors: list of colors, one for each set of ranks, or one for each parameter
            dimension when there is a single set of ranks. Defaults to the
            matplotlib color cycle; histograms of a single set of ranks are
            firebrick, as in Talts et al.
        fig: figure object to plot in, defaults to the figure of `ax`. Without
            `ax`, the subplots are created on it.
        ax: Axes to plot in: a single Axes, or an array with at least as many
            subplots as parameters when they are plotted in separate subplots.
        figsize: dimensions of figure object, default (8, 5) or (len(ranks) * 4, 5).
            Ignored when `fig` or `ax` is passed.

    Returns:
        fig, ax: figure and axis objects.

    Raises:
        ValueError: If a rank lies outside [0, num_posterior_samples], or if
            plot_type is not "hist", "cdf" or "cdf-diff".

    """

    return _sbc_rank_plot(
        ranks,
        num_posterior_samples,
        num_bins,
        plot_type,
        parameter_labels,
        ranks_labels,
        colors,
        fig=fig,
        ax=ax,
        figsize=figsize,
        **kwargs,
    )


def _sbc_rank_plot(
    ranks: Union[Tensor, np.ndarray, List[Tensor], List[np.ndarray]],
    num_posterior_samples: int,
    num_bins: Optional[int] = None,
    plot_type: str = "cdf",
    parameter_labels: Optional[List[str]] = None,
    ranks_labels: Optional[List[str]] = None,
    colors: Optional[List[str]] = None,
    num_repeats: Optional[int] = None,
    line_alpha: float = 0.8,
    show_uniform_region: bool = True,
    uniform_region_alpha: float = 0.3,
    xlim_offset_factor: float = 0.1,
    num_cols: int = 4,
    params_in_subplots: bool = False,
    show_ylabel: Optional[bool] = None,
    sharey: bool = False,
    fig: Optional[FigureBase] = None,
    legend_kwargs: Optional[Dict] = None,
    ax=None,  # no type hint to avoid hassle with pyright. Should be `array(Axes).`
    figsize: Optional[tuple] = None,
) -> Tuple[Figure, Axes]:
    """Plot simulation-based calibration ranks as empirical CDFs or histograms.

    Args:
        ranks: Tensor of ranks to be plotted shape (num_sbc_runs, num_parameters),
            or (num_sbc_runs,) for a single parameter, or list of Tensors when
            comparing several sets of ranks, e.g., set of ranks obtained from
            different methods.
        num_posterior_samples: number of posterior samples used to compute the
            ranks. Ranks must lie in [0, num_posterior_samples].
        num_bins: number of bins used for binning the ranks, default is
            num_sbc_runs / 10 for CDF and cdf-diff plots, num_sbc_runs / 20 for
            histograms.
        plot_type: type of SBC plot: "hist" for histograms, "cdf" for empirical CDFs,
            or "cdf-diff" for empirical CDF differences from uniformity.
        parameter_labels: list of labels for each parameter dimension.
        ranks_labels: list of labels for each set of ranks.
        colors: list of colors, one for each set of ranks, or one for each parameter
            dimension when there is a single set of ranks. Defaults to the
            matplotlib color cycle; histograms of a single set of ranks are
            firebrick, as in Talts et al.
        num_repeats: Deprecated and without effect, will be removed in sbi 0.29.
            The empirical CDF is drawn at the bin edges.
        line_alpha: alpha for cdf lines, histogram bars of a single set of ranks,
            and histogram outlines of several.
        show_uniform_region: whether to plot the region expected under uniformity.
        uniform_region_alpha: alpha for the region expected under uniformity.
        xlim_offset_factor: factor for empty space left and right of the histogram.
        num_cols: number of subplot columns, e.g., when plotting ranks of many
            parameters.
        params_in_subplots: whether to show each parameter in a separate subplot, or
            all in one.
        show_ylabel: whether to show y labels and tick labels in every subplot.
            Defaults to showing them once for cdf and cdf-diff plots, and not
            for histograms.
        sharey: whether to share the y-labels, ticks, and limits across subplots.
        fig: figure object to plot in, defaults to the figure of `ax`. Without
            `ax`, the subplots are created on it.
        legend_kwargs: keyword arguments for the legend. They replace the defaults:
            one row above the first subplot when it fits in the figure, else the
            best place inside the axes.
        ax: Axes to plot in: a single Axes, or an array with at least as many
            subplots as parameters when they are plotted in separate subplots.
        figsize: dimensions of figure object, default (8, 5) or (len(ranks) * 4, 5).
            Ignored when `fig` or `ax` is passed.

    Returns:
        fig, ax: figure and axis objects.

    """

    if num_repeats is not None:
        warn(
            "`num_repeats` has no effect since the empirical CDF is drawn at the bin "
            "edges, and will be removed in sbi 0.29.",
            FutureWarning,
            stacklevel=3,
        )

    if isinstance(ranks, (Tensor, np.ndarray)):
        ranks_list = [ranks]
    else:
        assert isinstance(ranks, List)
        ranks_list = list(ranks)
    for idx, rank in enumerate(ranks_list):
        assert isinstance(rank, (Tensor, np.ndarray))
        # Bin in float64, like the bands: float32 edges can shift a rank by one bin.
        rank_np = ensure_numpy(rank).astype(np.float64)
        if rank_np.ndim == 1:
            rank_np = rank_np[:, None]
        ranks_list[idx] = rank_np
    if not all(((r >= 0) & (r <= num_posterior_samples)).all() for r in ranks_list):
        raise ValueError(
            f"Ranks must lie in [0, num_posterior_samples={num_posterior_samples}]. "
            "Pass the number of posterior samples used to compute the ranks."
        )

    plot_types = ["hist", "cdf", "cdf-diff"]
    if plot_type not in plot_types:
        raise ValueError(
            f"plot type {plot_type} not implemented, use one in {plot_types}."
        )

    num_sbc_runs, num_parameters = ranks_list[0].shape
    num_ranks = len(ranks_list)

    if num_ranks > 1 or plot_type == "hist":
        params_in_subplots = True

    for ranki in ranks_list:
        assert ranki.shape == ranks_list[0].shape, (
            "all ranks in list must have the same shape."
        )

    num_rows = int(np.ceil(num_parameters / num_cols))
    if figsize is None:
        figsize = (num_parameters * 4, num_rows * 5) if params_in_subplots else (8, 5)

    if parameter_labels is None:
        parameter_labels = [f"dim {i + 1}" for i in range(num_parameters)]
    if ranks_labels is None:
        ranks_labels = [f"rank set {i + 1}" for i in range(num_ranks)]
    if num_bins is None:
        num_bins = (
            num_sbc_runs // 10
            if plot_type in ("cdf", "cdf-diff")
            else num_sbc_runs // 20
        )
    num_bins = max(num_bins, 1)
    assert isinstance(num_bins, int)
    diff = plot_type == "cdf-diff"
    cdf_ylim = (
        _cdf_diff_ylim(ranks_list, num_bins, num_posterior_samples, show_uniform_region)
        if diff
        else (0.0, 1.0)
    )

    # Plot one row subplot for each parameter, different "methods" on top of each other.
    if params_in_subplots:
        if ax is None:
            if fig is None:
                fig = plt.figure(figsize=figsize)
            ax = fig.subplots(num_rows, min(num_parameters, num_cols), sharey=sharey)
            ax = np.atleast_1d(ax)  # type: ignore
            for unused_ax in ax.flat[num_parameters:]:
                unused_ax.axis("off")
        else:
            ax = np.atleast_1d(ax)
            assert ax.size >= num_parameters, (
                "There must be at least as many subplots as parameters."
            )
            if fig is None:
                fig = ax.flat[0].figure
        assert ax is not None

        for ii, ranki in enumerate(ranks_list):
            for jj in range(num_parameters):
                if colors is not None:
                    color = colors[jj] if num_ranks == 1 else colors[ii]
                elif plot_type == "hist" and num_ranks == 1:
                    color = "firebrick"
                else:
                    color = f"C{ii}"

                if plot_type in ("cdf", "cdf-diff"):
                    _plot_ranks_as_cdf(
                        ranki[:, jj],  # type: ignore
                        num_bins,
                        num_posterior_samples,
                        ranks_label=ranks_labels[ii],
                        color=color,
                        xlabel=f"posterior ranks {parameter_labels[jj]}",
                        show_ylabel=jj == 0 if show_ylabel is None else show_ylabel,
                        alpha=line_alpha,
                        diff=diff,
                        ylim=cdf_ylim,
                        ax=ax.flat[jj],
                    )
                    if ii == 0 and diff:
                        ax.flat[jj].axhline(
                            y=0, color="gray", linestyle="--", alpha=0.5
                        )
                    if ii == 0 and show_uniform_region:
                        _plot_cdf_region_expected_under_uniformity(
                            num_sbc_runs,
                            num_bins,
                            num_posterior_samples,
                            alpha=uniform_region_alpha,
                            diff=diff,
                            ax=ax.flat[jj],
                        )
                else:
                    _plot_ranks_as_hist(
                        ranki[:, jj],  # type: ignore
                        num_bins,
                        num_posterior_samples,
                        ranks_label=ranks_labels[ii],
                        color=color,
                        xlabel=f"posterior rank {parameter_labels[jj]}",
                        show_ylabel=bool(show_ylabel),
                        alpha=line_alpha,
                        xlim_offset_factor=xlim_offset_factor,
                        outlined=num_ranks > 1,
                        ax=ax.flat[jj],
                    )
                    if ii == 0 and show_uniform_region:
                        _plot_hist_region_expected_under_uniformity(
                            num_sbc_runs,
                            num_bins,
                            num_posterior_samples,
                            alpha=uniform_region_alpha,
                            ax=ax.flat[jj],
                        )
        if plot_type == "hist" or num_ranks > 1:
            _sbc_legend(legend_kwargs, ax=ax.flat[0], above=True)

    # When there is only one set of ranks show all params in a single subplot.
    # Only "cdf" and "cdf-diff" get here: "hist" always uses subplots.
    else:
        if ax is None:
            if fig is None:
                fig = plt.figure(figsize=figsize)
            ax = fig.subplots()
        elif fig is None:
            fig = ax.figure

        ranki = ranks_list[0]
        for jj in range(num_parameters):
            _plot_ranks_as_cdf(
                ranki[:, jj],  # type: ignore
                num_bins,
                num_posterior_samples,
                ranks_label=parameter_labels[jj],
                color=f"C{jj}" if colors is None else colors[jj],
                xlabel="posterior rank",
                show_ylabel=show_ylabel is None or bool(show_ylabel),
                alpha=line_alpha,
                diff=diff,
                ylim=cdf_ylim,
                ax=ax,
            )
        if diff:
            ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        if show_uniform_region:
            _plot_cdf_region_expected_under_uniformity(
                num_sbc_runs,
                num_bins,
                num_posterior_samples,
                alpha=uniform_region_alpha,
                diff=diff,
                ax=ax,
            )
        _sbc_legend(legend_kwargs, ax=ax, above=False)

    return fig, ax  # pyright: ignore[reportReturnType]


def _plot_ranks_as_hist(
    ranks: np.ndarray,
    num_bins: int,
    num_posterior_samples: int,
    ranks_label: Optional[str] = None,
    xlabel: Optional[str] = None,
    color: str = "firebrick",
    alpha: float = 0.8,
    show_ylabel: bool = False,
    num_ticks: int = 3,
    xlim_offset_factor: float = 0.1,
    outlined: bool = False,
    *,
    ax: Axes,
) -> None:
    """Plot ranks as histograms on `ax`.

    Args:
        ranks: SBC ranks in shape (num_sbc_runs, ).
        num_bins: number of bins for the histogram, recommendation is
            num_sbc_runs / 20.
        num_posterior_samples: number of posterior samples used for ranking.
        ranks_label: label for the ranks, e.g., when comparing ranks of different
            methods.
        xlabel: label for the current parameter.
        color: histogram color, default from Talts et al.
        alpha: transparency of the bars, or of the outline when `outlined`.
        show_ylabel: whether to show y-label "counts".
        num_ticks: number of ticks on the x-axis.
        xlim_offset_factor: factor for empty space left and right of the histogram.
        outlined: draw a light fill with a solid outline instead of bars, so that
            histograms of several rank sets stay readable on top of each other.
        ax: Axes to plot in.
    """
    xlim_offset = int(num_posterior_samples * xlim_offset_factor)
    style = (
        dict(
            histtype="stepfilled",
            facecolor=to_rgba(color, 0.4 * alpha),
            edgecolor=to_rgba(color, alpha),
            linewidth=1.5,
        )
        if outlined
        else dict(color=color, alpha=alpha)
    )
    ax.hist(
        ranks,
        bins=num_bins,
        range=(0, num_posterior_samples),
        label=ranks_label,
        **style,
    )

    if show_ylabel:
        ax.set_ylabel("counts")
    else:
        # tick_params keeps the ticks of axes sharing this y-axis.
        ax.tick_params(
            axis="y",
            which="both",
            left=False,
            right=False,
            labelleft=False,
            labelright=False,
        )
        ax.grid(False, axis="y", which="both")

    ax.set_xlim(-xlim_offset, num_posterior_samples + xlim_offset)
    ax.set_xticks(np.linspace(0, num_posterior_samples, num_ticks))
    ax.set_xlabel("posterior rank" if xlabel is None else xlabel)


def _plot_ranks_as_cdf(
    ranks: np.ndarray,
    num_bins: int,
    num_posterior_samples: int,
    ranks_label: Optional[str] = None,
    xlabel: Optional[str] = None,
    color: Optional[str] = None,
    alpha: float = 0.8,
    show_ylabel: bool = True,
    num_ticks: int = 3,
    diff: bool = False,
    ylim: Tuple[float, float] = (0.0, 1.0),
    *,
    ax: Axes,
) -> None:
    """Plot ranks as empirical CDFs on `ax`, joined between the bin edges.

    With `diff=True`, plot the difference between the empirical CDF and the
    uniform CDF instead. Positive values mean more ranks accumulated than
    expected, negative fewer.

    Args:
        ranks: SBC ranks in shape (num_sbc_runs, ).
        num_bins: number of bins for the histogram, recommendation is
            num_sbc_runs / 10.
        num_posterior_samples: number of posterior samples used for ranking.
        ranks_label: label for the ranks, e.g., when comparing ranks of different
            methods.
        xlabel: label for the current parameter.
        color: line color for the cdf.
        alpha: line transparency.
        show_ylabel: whether to show the y-label.
        num_ticks: number of ticks on the x-axis.
        diff: whether to plot the difference to the uniform CDF.
        ylim: y range.
        ax: Axes to plot in.

    """
    if diff:
        offset = _uniform_cdf(num_bins, num_posterior_samples)
        ylabel = "empirical CDF - uniform CDF"
    else:
        offset = 0.0
        ylabel = "empirical CDF"
    yticks = np.linspace(*ylim, 3)

    ax.plot(
        _bin_edges(num_bins, num_posterior_samples),
        _ecdf(ranks, num_bins, num_posterior_samples) - offset,
        label=ranks_label,
        color=color,
        alpha=alpha,
    )

    if show_ylabel:
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel)
    else:
        # Plot ticks only; tick_params keeps the labels of axes sharing this y-axis.
        ax.set_yticks(yticks)
        ax.tick_params(axis="y", labelleft=False, labelright=False)

    ax.set_ylim(*ylim)
    ax.set_xlim(0, num_posterior_samples)
    ax.set_xticks(np.linspace(0, num_posterior_samples, num_ticks))
    ax.set_xlabel("posterior rank" if xlabel is None else xlabel)


_UNIFORM_REGION_LABEL = "expected under uniformity"
_UNIFORM_REGION_GID = "sbc-uniform-region"


def _ecdf(ranks: np.ndarray, num_bins: int, num_posterior_samples: int) -> np.ndarray:
    """Empirical CDF of the ranks at the num_bins + 1 bin edges over [0, N]."""
    hist, _ = np.histogram(ranks, bins=num_bins, range=(0, num_posterior_samples))
    histcs = hist.cumsum()
    return np.concatenate([[0.0], histcs / histcs.max()])


def _cdf_diff_ylim(
    ranks_list: List[np.ndarray],
    num_bins: int,
    num_posterior_samples: int,
    include_band: bool,
) -> Tuple[float, float]:
    """Symmetric y range for cdf-diff plots that fits every curve and the band.

    The range leaves 10% headroom above the largest deviation, is rounded up to a
    multiple of 0.05, and lies between (-0.05, 0.05) and (-1, 1).
    """
    uniform_cdf = _uniform_cdf(num_bins, num_posterior_samples)
    deviations = [
        _ecdf(param_ranks, num_bins, num_posterior_samples) - uniform_cdf
        for ranks in ranks_list
        for param_ranks in ranks.T
    ]
    if include_band:
        num_sbc_runs = ranks_list[0].shape[0]
        _, lower, upper = _uniform_cdf_band(
            num_sbc_runs, num_bins, num_posterior_samples
        )
        deviations += [lower - uniform_cdf, upper - uniform_cdf]
    largest = max(np.abs(deviation).max() for deviation in deviations)
    # Round before ceil, so that 0.45 does not become 0.5 from float error.
    half_range = float(np.ceil(round(1.1 * largest * 20, 6))) / 20
    half_range = min(max(half_range, 0.05), 1.0)
    return -half_range, half_range


def _uniform_rank_bin_probs(num_bins: int, num_posterior_samples: int) -> np.ndarray:
    """Probability of each bin when the ranks are uniform on 0, ..., N.

    Bins over [0, N] can hold different numbers of the N + 1 integer ranks: for
    N = 10 and 10 bins, the last bin holds ranks 9 and 10.
    """
    counts, _ = np.histogram(
        np.arange(num_posterior_samples + 1),
        bins=num_bins,
        range=(0, num_posterior_samples),
    )
    return counts / (num_posterior_samples + 1)


def _uniform_cdf(num_bins: int, num_posterior_samples: int) -> np.ndarray:
    """CDF of uniform integer ranks on 0, ..., N at the num_bins + 1 bin edges."""
    bin_probs = _uniform_rank_bin_probs(num_bins, num_posterior_samples)
    return np.concatenate([[0.0], bin_probs.cumsum()])


def _bin_edges(num_bins: int, num_posterior_samples: int) -> np.ndarray:
    """The num_bins + 1 bin edges over [0, N] in rank units."""
    return np.linspace(0, num_posterior_samples, num_bins + 1)


def _uniform_cdf_band(
    num_sbc_runs: int, num_bins: int, num_posterior_samples: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform CDF at each bin edge, and the 99% band of the empirical CDF around it."""
    uniform_cdf = _uniform_cdf(num_bins, num_posterior_samples)
    # Decrease the last entry by epsilon to find valid confidence intervals.
    p = uniform_cdf.copy()
    p[-1] -= 1e-9
    lower = binom(num_sbc_runs, p).ppf(0.005)
    upper = binom(num_sbc_runs, p).ppf(0.995)
    return uniform_cdf, lower / lower.max(), upper / upper.max()


def _plot_cdf_region_expected_under_uniformity(
    num_sbc_runs: int,
    num_bins: int,
    num_posterior_samples: int,
    alpha: float = 0.2,
    color: str = "gray",
    diff: bool = False,
    *,
    ax: Axes,
) -> None:
    """Plot region of empirical cdfs expected under uniformity on `ax`.

    With `diff=True`, plot the region of their differences to the uniform CDF.
    """

    uniform_cdf, lower, upper = _uniform_cdf_band(
        num_sbc_runs, num_bins, num_posterior_samples
    )
    offset = uniform_cdf if diff else 0.0

    # Plot grey area with expected ECDF.
    ax.fill_between(
        x=_bin_edges(num_bins, num_posterior_samples),
        y1=lower - offset,
        y2=upper - offset,
        color=color,
        alpha=alpha,
        label=_UNIFORM_REGION_LABEL,
        gid=_UNIFORM_REGION_GID,
    )


def _plot_hist_region_expected_under_uniformity(
    num_sbc_runs: int,
    num_bins: int,
    num_posterior_samples: int,
    alpha: float = 0.2,
    color: str = "gray",
    *,
    ax: Axes,
) -> None:
    """Plot one flat band that holds the 99% interval of every bin under uniformity."""

    # Binomial quantiles grow with p, so this band holds every bin's interval.
    p = _uniform_rank_bin_probs(num_bins, num_posterior_samples)
    lower = binom(num_sbc_runs, p=p.min()).ppf(0.005)
    upper = binom(num_sbc_runs, p=p.max()).ppf(0.995)

    # Behind the histograms, which are drawn before and after it.
    ax.fill_between(
        x=np.linspace(0, num_posterior_samples, num_bins),
        y1=np.repeat(lower, num_bins),
        y2=np.repeat(upper, num_bins),  # pyright: ignore[reportArgumentType]
        color=color,
        alpha=alpha,
        label=_UNIFORM_REGION_LABEL,
        gid=_UNIFORM_REGION_GID,
        zorder=0.5,
    )


def _sbc_legend(legend_kwargs: Optional[Dict], *, ax: Axes, above: bool) -> None:
    """Add a legend to `ax` that lists the uniformity band once, after the curves.

    By default, the legend is one row above `ax` when `above` and the row fits in
    the figure, so that it covers no data, and at the best place inside `ax`
    otherwise. `legend_kwargs` replace these defaults; `handles` and `labels` in it
    take precedence; custom `handles` keep their own labels.
    """
    if legend_kwargs is not None and "handles" in legend_kwargs:
        ax.legend(**legend_kwargs)
        return
    entries = list(zip(*ax.get_legend_handles_labels(), strict=True))
    is_band = [
        isinstance(handle, Artist) and handle.get_gid() == _UNIFORM_REGION_GID
        for handle, _ in entries
    ]
    curves = [entry for entry, band in zip(entries, is_band, strict=True) if not band]
    bands = [entry for entry, band in zip(entries, is_band, strict=True) if band]
    handles = [handle for handle, _ in curves + bands[:1]]
    labels = [label for _, label in curves + bands[:1]]
    if not handles:
        return
    if legend_kwargs is not None:
        ax.legend(**{"handles": handles, "labels": labels, **legend_kwargs})
        return
    if above:
        legend = ax.legend(
            handles=handles,
            labels=labels,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=len(handles),
            frameon=False,
            borderaxespad=0.0,
            handlelength=1.0,
            columnspacing=1.0,
        )
        if ax.figure.bbox.contains(*legend.get_window_extent().p1):
            return
        legend.remove()
    ax.legend(handles=handles, labels=labels, loc="best", handlelength=0.8)


# Diagnostics for hypothesis tests


def pp_plot(
    scores: Union[np.ndarray, Sequence[np.ndarray]],
    scores_null: Union[np.ndarray, Sequence[np.ndarray]],
    true_scores_null: np.ndarray,
    conf_alpha: float,
    n_alphas: int = 100,
    labels: Optional[List[str]] = None,
    colors: Optional[List[str]] = None,
    ax: Optional[Axes] = None,
    **kwargs: Any,
) -> Axes:
    """Probability - Probability (P-P) plot for hypothesis tests
    to assess the validity of one (or several) estimator(s).

    See `here <https://en.wikipedia.org/wiki/P%E2%80%93P_plot>`_ for more details.

    Args:
        scores: test scores in [0, 1] estimated on observed data and evaluated on
            the test set. An array is one estimator, whose values are pooled (for
            example of shape (n_eval,)); a list holds one array per estimator.
        scores_null: test scores in [0, 1] estimated under the null hypothesis and
            evaluated on the test set, one entry per null trial: a list, or an array
            whose first axis is the trials. The values of each trial are pooled.
        true_scores_null: theoretical true scores under the null hypothesis,
            of shape (n_eval,).
        labels: labels for the estimators, one per estimator, defaults to None.
        colors: colors for the estimators, one per estimator, defaults to None.
        conf_alpha: significance level of the hypothesis test.
        n_alphas: number of cdf-values to compute the P-P plot, defaults to 100.
        ax: axis to plot on, defaults to None.
        kwargs: additional arguments for matplotlib plotting.

    Returns:
        ax: axes with the P-P plot.

    Raises:
        ValueError: If `labels` or `colors` does not have one entry per estimator.
    """
    if isinstance(scores, np.ndarray):
        scores = [scores]
    for name, values in (("labels", labels), ("colors", colors)):
        if values is not None and len(values) != len(scores):
            raise ValueError(
                f"Got {len(values)} {name} for {len(scores)} estimators; "
                f"pass one per estimator."
            )

    if ax is None:
        ax = plt.gca()
    ax_: Axes = cast(Axes, ax)  # cast to fix pyright error

    alphas = np.linspace(0, 1, n_alphas)

    # pp_vals for the true null hypothesis
    pp_vals_true = pp_vals(true_scores_null, alphas)
    ax_.plot(alphas, pp_vals_true, "--", color="black", label="True Null (H0)")

    # pp_vals for the estimated null hypothesis over the multiple trials
    pp_vals_null = []
    for t in range(len(scores_null)):
        pp_vals_null.append(pp_vals(scores_null[t], alphas))
    pp_vals_null = np.array(pp_vals_null)

    # confidence region
    quantiles = np.quantile(pp_vals_null, [conf_alpha / 2, 1 - conf_alpha / 2], axis=0)
    ax_.fill_between(
        alphas,
        quantiles[0],
        quantiles[1],
        color="grey",
        alpha=0.2,
        label=f"{(1 - conf_alpha) * 100}% confidence region",
    )

    # pp_vals for the observed data
    for i, p_ in enumerate(scores):
        pp_vals_o = pp_vals(p_, alphas)
        if labels is not None:
            kwargs["label"] = labels[i]
        if colors is not None:
            kwargs["color"] = colors[i]
        ax_.plot(alphas, pp_vals_o, **kwargs)
    return ax_


def marginal_plot_with_probs_intensity(
    probs_per_marginal: dict,
    marginal_dim: int,
    n_bins: int = 20,
    vmin: float = 0.0,
    vmax: float = 1.0,
    cmap_name: str = "Spectral_r",
    show_colorbar: bool = True,
    label: Optional[str] = None,
    ax: Optional[Axes] = None,
) -> Axes:
    """Plot 1d or 2d marginal histogram of samples of the density estimator
    with probabilities as color intensity.

    Args:
        probs_per_marginal: dataframe with predicted class probabilities
            as obtained from `sbi.utils.analysis_utils.get_probs_per_marginal`.
        marginal_dim: dimension of the marginal histogram to plot.
        n_bins: number of bins for the histogram, defaults to 20.
        vmin: minimum value for the color intensity, defaults to 0.
        vmax: maximum value for the color intensity, defaults to 1.
        cmap_name: colormap for the color intensity, defaults to "Spectral_r".
        show_colorbar: whether to show the colorbar, defaults to True.
        label: label for the colorbar, defaults to None.
        ax (matplotlib.axes.Axes): axes to plot on, defaults to None.

    Returns:
        ax (matplotlib.axes.Axes): axes with the plot.
    """
    assert marginal_dim in [1, 2], "Only 1d or 2d marginals are supported."

    if ax is None:
        ax = plt.gca()
    ax_: Axes = cast(Axes, ax)  # cast to fix pyright error

    if label is None:
        label = "probability"

    # get colormap
    cmap = plt.get_cmap(cmap_name)

    # case of 1d marginal
    if marginal_dim == 1:
        # extract bins and patches
        _, bins, patches = ax_.hist(
            probs_per_marginal["s"], n_bins, density=True, color="green"
        )
        # create bins: all samples between bin edges are assigned to the same bin
        probs_per_marginal["bins"] = np.searchsorted(bins, probs_per_marginal["s"]) - 1
        probs_per_marginal["bins"][probs_per_marginal["bins"] < 0] = 0
        # get mean prob for each bin (same as pandas groupby method)
        array_probs = np.concatenate(
            [probs_per_marginal["bins"][:, None], probs_per_marginal["probs"][:, None]],
            axis=1,
        )
        array_probs = array_probs[array_probs[:, 0].argsort()]
        weights = np.split(
            array_probs[:, 1], np.unique(array_probs[:, 0], return_index=True)[1][1:]
        )
        weights = np.array([np.mean(w) for w in weights])
        # remove empty bins
        id = list(set(range(n_bins)) - set(probs_per_marginal["bins"]))
        patches = np.delete(np.array(patches), id)
        bins = np.delete(bins, id)

        # normalize color intensity
        norm = Normalize(vmin=vmin, vmax=vmax)
        # set color intensity
        for w, p in zip(weights, patches, strict=False):
            p.set_facecolor(cmap(w))
        if show_colorbar:
            plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax_, label=label)

    if marginal_dim == 2:
        # extract bin edges
        _, x, y = np.histogram2d(
            probs_per_marginal["s_1"], probs_per_marginal["s_2"], bins=n_bins
        )
        # create bins: all samples between bin edges are assigned to the same bin
        probs_per_marginal["bins_x"] = np.searchsorted(x, probs_per_marginal["s_1"]) - 1
        probs_per_marginal["bins_y"] = np.searchsorted(y, probs_per_marginal["s_2"]) - 1
        probs_per_marginal["bins_x"][probs_per_marginal["bins_x"] < 0] = 0
        probs_per_marginal["bins_y"][probs_per_marginal["bins_y"] < 0] = 0

        # extract unique bin pairs
        group_idx = np.concatenate(
            [
                probs_per_marginal["bins_x"][:, None],
                probs_per_marginal["bins_y"][:, None],
            ],
            axis=1,
        )
        unique_bins = np.unique(group_idx, return_counts=True, axis=0)[0]

        # get mean prob for each bin (same as pandas groupby method)
        mean_probs = np.zeros((len(unique_bins),))
        for i in range(len(unique_bins)):
            idx = np.where((group_idx == unique_bins[i]).all(axis=1))
            mean_probs[i] = np.mean(probs_per_marginal["probs"][idx])

        # create weight matrix with nan values for non-existing bins
        weights = np.zeros((n_bins, n_bins))
        weights[:] = np.nan
        weights[unique_bins[:, 0], unique_bins[:, 1]] = mean_probs

        # set color intensity
        norm = Normalize(vmin=vmin, vmax=vmax)
        for i in range(len(x) - 1):
            for j in range(len(y) - 1):
                facecolor = cmap(norm(weights.T[j, i]))
                # if no sample in bin, set color to white
                if weights.T[j, i] == np.nan:
                    facecolor = "white"
                rect = Rectangle(
                    (x[i], y[j]),
                    x[i + 1] - x[i],
                    y[j + 1] - y[j],
                    facecolor=facecolor,
                    edgecolor="none",
                )
                ax_.add_patch(rect)
        if show_colorbar:
            plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax_, label=label)

    return ax_


# Customized plotting functions for LC2ST


def pp_plot_lc2st(
    probs: Union[np.ndarray, Sequence[np.ndarray]],
    probs_null: Union[np.ndarray, Sequence[np.ndarray]],
    conf_alpha: float,
    **kwargs: Any,
) -> Axes:
    """Probability - Probability (P-P) plot for LC2ST.

    Args:
        probs: predicted probability on observed data and evaluated on the test set.
            An array is one estimator, as `LC2ST.get_scores(...).probabilities`
            returns it, of shape (n_folds, n_eval); a list holds one array per
            estimator.
        probs_null: predicted probability under the null hypothesis and evaluated on
            the test set, one entry per null trial, as
            `LC2ST.get_statistics_under_null_hypothesis(...).probabilities` returns
            it, of shape (n_trials, n_folds, n_eval).
        conf_alpha: significance level of the hypothesis test.
        kwargs: additional arguments for `pp_plot`.

    Returns:
        ax: axes with the P-P plot.
    """
    # probability at chance level (under the null) is 0.5
    true_probs_null = np.array([0.5])
    return pp_plot(
        scores=probs,
        scores_null=probs_null,
        true_scores_null=true_probs_null,
        conf_alpha=conf_alpha,
        **kwargs,
    )


def plot_tarp(
    ecp: Tensor, alpha: Tensor, title: Optional[str] = None
) -> Tuple[Figure, Axes]:
    """
    Plots the expected coverage probability (ECP) against the credibility
    level,alpha, for a given alpha grid.

    Args:
        ecp : numpy.ndarray
            Array of expected coverage probabilities.
        alpha : numpy.ndarray
            Array of credibility levels.
        title : str, optional
            Title for the plot. The default is "".

     Returns
        fig : matplotlib.figure.Figure
            The figure object.
        ax : matplotlib.axes.Axes
            The axes object.

    """

    fig = plt.figure(figsize=(6, 6))
    ax: Axes = plt.gca()

    ecp_np, alpha_np = ensure_numpy(ecp), ensure_numpy(alpha)
    ax.plot(alpha_np, ecp_np, color="blue", label="TARP")
    ax.plot(alpha_np, alpha_np, color="black", linestyle="--", label="ideal")
    ax.set_xlabel(r"Credibility Level $\alpha$")
    ax.set_ylabel(r"Expected Coverage Probability")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title or "")
    ax.legend()
    return fig, ax  # type: ignore


# TO BE DEPRECATED
# ----------------
def pairplot_dep(*args, **kwargs) -> Tuple[FigureBase, Axes]:
    """Deprecated, will be removed in sbi v0.29.0. Use `pairplot` instead.

    Takes the arguments of `_pairplot_dep`.
    """
    warn(
        "`pairplot_dep` is deprecated since sbi v0.28.0 and will be removed in "
        "v0.29.0. Use `pairplot` with `fig_kwargs` and the `*_kwargs` arguments.",
        FutureWarning,
        stacklevel=2,
    )
    return _pairplot_dep(*args, **kwargs)


def _pairplot_dep(
    samples: Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor],
    points: Optional[
        Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor]
    ] = None,
    limits: Optional[Union[List, torch.Tensor]] = None,
    subset: Optional[List[int]] = None,
    offdiag: Optional[Union[List[Optional[str]], str]] = "hist",
    diag: Optional[Union[List[Optional[str]], str]] = "hist",
    figsize: Optional[Tuple] = (10, 10),
    labels: Optional[List[str]] = None,
    ticks: Optional[Union[List, torch.Tensor]] = None,
    upper: Optional[Union[List[Optional[str]], str]] = None,
    fig: Optional[FigureBase] = None,
    axes: Optional[Axes] = None,
    **kwargs: Optional[Any],
) -> Tuple[FigureBase, Axes]:
    """
    Plot samples in a 2D grid showing marginals and pairwise marginals.

    Each of the diagonal plots can be interpreted as a 1D-marginal of the distribution
    that the samples were drawn from. Each upper-diagonal plot can be interpreted as a
    2D-marginal of the distribution.

    Args:
        samples: Samples used to build the histogram.
        points: List of additional points to scatter.
        limits: Array containing the plot xlim for each parameter dimension. If None,
            just use the min and max of the passed samples
        subset: List containing the dimensions to plot. E.g. subset=[1,3] will plot
            plot only the 1st and 3rd dimension but will discard the 0th and 2nd (and,
            if they exist, the 4th, 5th and so on).
        offdiag: Plotting style for upper diagonal, {hist, scatter, contour, cond,
            None}.
        upper: deprecated, use offdiag instead.
        diag: Plotting style for diagonal, {hist, cond, None}.
        figsize: Size of the entire figure.
        labels: List of strings specifying the names of the parameters.
        ticks: Position of the ticks.
        fig: matplotlib figure to plot on.
        axes: matplotlib axes corresponding to fig.
        **kwargs: Additional arguments to adjust the plot, e.g., `samples_colors`,
            `points_colors` and many more, see the source code in `_get_default_opts()`
            in `sbi.analysis.plot` for details.

    Returns: figure and axis of posterior distribution plot
    """

    opts = _get_default_opts()
    # update the defaults dictionary by the current values of the variables (passed by
    # the user)

    opts = update(opts, locals())
    opts = update(opts, kwargs)

    samples, dim, limits = prepare_for_plot(samples, limits)

    # checks.
    if opts["legend"]:
        assert len(opts["samples_labels"]) >= len(samples), (
            "Provide at least as many labels as samples."
        )
    if opts["upper"] is not None:
        opts["offdiag"] = opts["upper"]

    # Prepare diag/upper/lower
    if not isinstance(opts["diag"], list):
        opts["diag"] = [opts["diag"] for _ in range(len(samples))]
    if not isinstance(opts["offdiag"], list):
        opts["offdiag"] = [opts["offdiag"] for _ in range(len(samples))]
    # if type(opts['lower']) is not list:
    #    opts['lower'] = [opts['lower'] for _ in range(len(samples))]
    opts["lower"] = None

    diag_func = get_diag_func(samples, limits, opts, **kwargs)

    def offdiag_func(row, col, limits, **kwargs):
        if len(samples) > 0:
            for n, v in enumerate(samples):
                if opts["offdiag"][n] == "hist" or opts["offdiag"][n] == "hist2d":
                    hist, xedges, yedges = np.histogram2d(
                        v[:, col],
                        v[:, row],
                        range=[
                            [limits[col][0], limits[col][1]],
                            [limits[row][0], limits[row][1]],
                        ],
                        **opts["hist_offdiag"],
                    )
                    plt.imshow(
                        hist.T,
                        origin="lower",
                        extent=(
                            xedges[0],
                            xedges[-1],
                            yedges[0],
                            yedges[-1],
                        ),
                        aspect="auto",
                    )

                elif opts["offdiag"][n] in [
                    "kde",
                    "kde2d",
                    "contour",
                    "contourf",
                ]:
                    density = gaussian_kde(
                        v[:, [col, row]].T,
                        bw_method=opts["kde_offdiag"]["bw_method"],
                    )
                    X, Y = np.meshgrid(
                        np.linspace(
                            limits[col][0],
                            limits[col][1],
                            opts["kde_offdiag"]["bins"],
                        ),
                        np.linspace(
                            limits[row][0],
                            limits[row][1],
                            opts["kde_offdiag"]["bins"],
                        ),
                    )
                    positions = np.vstack([X.ravel(), Y.ravel()])
                    Z = np.reshape(density(positions).T, X.shape)

                    if opts["offdiag"][n] == "kde" or opts["offdiag"][n] == "kde2d":
                        plt.imshow(
                            Z,
                            extent=(
                                limits[col][0],
                                limits[col][1],
                                limits[row][0],
                                limits[row][1],
                            ),
                            origin="lower",
                            aspect="auto",
                        )
                    elif opts["offdiag"][n] == "contour":
                        if opts["contour_offdiag"]["percentile"]:
                            Z = probs2contours(Z, opts["contour_offdiag"]["levels"])
                        else:
                            Z = (Z - Z.min()) / (Z.max() - Z.min())
                        plt.contour(
                            X,
                            Y,
                            Z,
                            origin="lower",
                            extent=[
                                limits[col][0],
                                limits[col][1],
                                limits[row][0],
                                limits[row][1],
                            ],
                            colors=opts["samples_colors"][n],
                            levels=opts["contour_offdiag"]["levels"],
                        )
                    else:
                        pass
                elif opts["offdiag"][n] == "scatter":
                    plt.scatter(
                        v[:, col],
                        v[:, row],
                        color=opts["samples_colors"][n],
                        **opts["scatter_offdiag"],
                    )
                elif opts["offdiag"][n] == "plot":
                    plt.plot(
                        v[:, col],
                        v[:, row],
                        color=opts["samples_colors"][n],
                        **opts["plot_offdiag"],
                    )
                else:
                    pass

    return _arrange_plots(
        diag_func, offdiag_func, dim, limits, points, opts, fig=fig, axes=axes
    )


def marginal_plot_dep(*args, **kwargs) -> Tuple[FigureBase, Axes]:
    """Deprecated, will be removed in sbi v0.29.0. Use `marginal_plot` instead.

    Takes the arguments of `_marginal_plot_dep`.
    """
    warn(
        "`marginal_plot_dep` is deprecated since sbi v0.28.0 and will be removed "
        "in v0.29.0. Use `marginal_plot` with `fig_kwargs` and `diag_kwargs`.",
        FutureWarning,
        stacklevel=2,
    )
    return _marginal_plot_dep(*args, **kwargs)


def _marginal_plot_dep(
    samples: Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor],
    points: Optional[
        Union[List[np.ndarray], List[torch.Tensor], np.ndarray, torch.Tensor]
    ] = None,
    limits: Optional[Union[List, torch.Tensor]] = None,
    subset: Optional[List[int]] = None,
    diag: Optional[Union[List[Optional[str]], str]] = "hist",
    figsize: Optional[Tuple] = (10, 10),
    labels: Optional[List[str]] = None,
    ticks: Optional[Union[List, torch.Tensor]] = None,
    fig: Optional[FigureBase] = None,
    axes: Optional[Axes] = None,
    **kwargs: Optional[Any],
) -> Tuple[FigureBase, Axes]:
    """
    Plot samples in a row showing 1D marginals of selected dimensions.

    Each of the plots can be interpreted as a 1D-marginal of the distribution
    that the samples were drawn from.

    Args:
        samples: Samples used to build the histogram.
        points: List of additional points to scatter.
        limits: Array containing the plot xlim for each parameter dimension. If None,
            just use the min and max of the passed samples
        subset: List containing the dimensions to plot. E.g. subset=[1,3] will plot
            plot only the 1st and 3rd dimension but will discard the 0th and 2nd (and,
            if they exist, the 4th, 5th and so on).
        diag: Plotting style for 1D marginals, {hist, kde cond, None}.
        figsize: Size of the entire figure.
        labels: List of strings specifying the names of the parameters.
        ticks: Position of the ticks.
        points_colors: Colors of the `points`.
        fig: matplotlib figure to plot on.
        axes: matplotlib axes corresponding to fig.
        **kwargs: Additional arguments to adjust the plot, e.g., `samples_colors`,
            `points_colors` and many more, see the source code in `_get_default_opts()`
            in `sbi.analysis.plot` for details.

    Returns: figure and axis of posterior distribution plot
    """

    opts = _get_default_opts()
    # update the defaults dictionary by the current values of the variables (passed by
    # the user)

    opts = update(opts, locals())
    opts = update(opts, kwargs)

    samples, dim, limits = prepare_for_plot(samples, limits)

    # Prepare diag/upper/lower
    if not isinstance(opts["diag"], list):
        opts["diag"] = [opts["diag"] for _ in range(len(samples))]

    diag_func = get_diag_func(samples, limits, opts, **kwargs)

    return _arrange_plots(
        diag_func, None, dim, limits, points, opts, fig=fig, axes=axes
    )


def get_diag_func(samples, limits, opts, **kwargs):
    """
    Returns the diag_func which returns the 1D marginal plot for the parameter
    indexed by row.
    """
    warn(
        "get_diag_func will be deprecated, use get_diag_funcs instead",
        PendingDeprecationWarning,
        stacklevel=2,
    )

    def diag_func(row, **kwargs):
        if len(samples) > 0:
            for n, v in enumerate(samples):
                if opts["diag"][n] == "hist":
                    plt.hist(
                        v[:, row],
                        color=opts["samples_colors"][n],
                        label=opts["samples_labels"][n],
                        **opts["hist_diag"],
                    )
                elif opts["diag"][n] == "kde":
                    density = gaussian_kde(
                        v[:, row], bw_method=opts["kde_diag"]["bw_method"]
                    )
                    xs = np.linspace(
                        limits[row, 0], limits[row, 1], opts["kde_diag"]["bins"]
                    )
                    ys = density(xs)
                    plt.plot(
                        xs,
                        ys,
                        color=opts["samples_colors"][n],
                        label=opts["samples_labels"][n],
                    )
                elif "offdiag" in opts and opts["offdiag"][n] == "scatter":
                    for single_sample in v:
                        plt.axvline(
                            single_sample[row],
                            color=opts["samples_colors"][n],
                            **opts["scatter_diag"],
                        )
                else:
                    pass

    return diag_func


def _arrange_plots(
    diag_func, offdiag_func, dim, limits, points, opts, fig=None, axes=None
):
    """
    Arranges the plots for any function that plots parameters either in a row of 1D
    marginals or a pairplot setting.

    Args:
        diag_func: Plotting function that will be executed for the diagonal elements of
            the plot (or the columns of a row of 1D marginals). It will be passed the
            current `row` (i.e. which parameter that is to be plotted) and the `limits`
            for all dimensions.
        offdiag_func: Plotting function that will be executed for the upper-diagonal
            elements of the plot. It will be passed the current `row` and `col` (i.e.
            which parameters are to be plotted and the `limits` for all dimensions. None
            if we are in a 1D setting.
        dim: The dimensionality of the density.
        limits: Limits for each parameter.
        points: Additional points to be scatter-plotted.
        opts: Dictionary built by the functions that call `_arrange_plots`. Must
            contain at least `labels`, `subset`, `figsize`, `subplots`,
            `fig_subplots_adjust`, `title`, `title_format`, ..
        fig: matplotlib figure to plot on.
        axes: matplotlib axes corresponding to fig.

    Returns: figure and axis
    """
    warn(
        "_arrange_plots will be deprecated, use _arrange_grid instead",
        PendingDeprecationWarning,
        stacklevel=2,
    )

    # Prepare points
    if points is None:
        points = []
    points = [np.atleast_2d(p) for p in convert_to_list_of_numpy(points)]

    # TODO: add asserts checking compatibility of dimensions

    # Prepare labels
    if opts["labels"] == [] or opts["labels"] is None:
        labels_dim = ["dim {}".format(i + 1) for i in range(dim)]
    else:
        labels_dim = opts["labels"]

    # Prepare ticks
    if opts["ticks"] == [] or opts["ticks"] is None:
        ticks = None
    else:
        ticks = [ensure_numpy(t) for t in opts["ticks"]]
        if len(ticks) == 1:
            ticks = [ticks[0] for _ in range(dim)]

    # Figure out if we subset the plot
    subset = opts["subset"]
    if subset is None:
        rows = cols = dim
        subset = [i for i in range(dim)]
    else:
        if isinstance(subset, int):
            subset = [subset]
        elif isinstance(subset, list):
            pass
        else:
            raise NotImplementedError
        rows = cols = len(subset)
    flat = offdiag_func is None
    if flat:
        rows = 1
        opts["lower"] = None

    # Create fig and axes if they were not passed.
    if fig is None or axes is None:
        fig, axes = plt.subplots(
            rows, cols, figsize=opts["figsize"], **opts["subplots"]
        )
    else:
        assert axes.shape == (
            rows,
            cols,
        ), f"Passed axes must match subplot shape: {rows, cols}."
    # Cast to ndarray in case of 1D subplots.
    axes = np.array(axes).reshape(rows, cols)

    # Style figure
    fig.subplots_adjust(**opts["fig_subplots_adjust"])
    fig.suptitle(opts["title"], **opts["title_format"])

    # Style axes
    _dep_legend_handles: Optional[tuple] = None  # type: ignore
    first_subset_col = subset[0]
    row_idx = -1
    for row in range(dim):
        if row not in subset:
            continue

        if not flat:
            row_idx += 1

        col_idx = -1
        for col in range(dim):
            if col not in subset:
                continue
            else:
                col_idx += 1

            if flat or row == col:
                current = "diag"
            elif row < col:
                current = "offdiag"
            else:
                current = "lower"

            ax = axes[row_idx, col_idx]
            plt.sca(ax)

            # Background color
            if (
                current in opts["fig_bg_colors"]
                and opts["fig_bg_colors"][current] is not None
            ):
                ax.set_facecolor(opts["fig_bg_colors"][current])

            # Axes
            if opts[current] is None:
                ax.axis("off")
                continue

            # Limits
            ax.set_xlim((limits[col][0], limits[col][1]))
            if current != "diag":
                ax.set_ylim((limits[row][0], limits[row][1]))

            # Ticks
            if ticks is not None:
                ax.set_xticks((ticks[col][0], ticks[col][1]))
                if current != "diag":
                    ax.set_yticks((ticks[row][0], ticks[row][1]))

            # Despine
            ax.spines["right"].set_visible(False)
            ax.spines["top"].set_visible(False)
            ax.spines["bottom"].set_position(("outward", opts["despine"]["offset"]))

            # Formatting axes
            if current == "diag":  # off-diagnoals
                if opts["lower"] is None or col == dim - 1 or flat:
                    _format_axis(
                        ax,
                        xhide=False,
                        xlabel=labels_dim[col],
                        yhide=True,
                        tickformatter=opts["tickformatter"],
                    )
                else:
                    _format_axis(ax, xhide=True, yhide=True)
            else:  # off-diagnoals
                if row == dim - 1:
                    _format_axis(
                        ax,
                        xhide=False,
                        xlabel=labels_dim[col],
                        yhide=True,
                        tickformatter=opts["tickformatter"],
                    )
                else:
                    _format_axis(ax, xhide=True, yhide=True)
            if opts["tick_labels"] is not None:
                ax.set_xticklabels((
                    str(opts["tick_labels"][col][0]),
                    str(opts["tick_labels"][col][1]),
                ))

            # Diagonals
            if current == "diag":
                diag_func(row=col, limits=limits)

                if len(points) > 0:
                    extent = ax.get_ylim()
                    for n, v in enumerate(points):
                        plt.plot(
                            [v[:, col], v[:, col]],
                            extent,
                            color=opts["points_colors"][n],
                            **opts["points_diag"],
                            label=opts["points_labels"][n],
                        )
                if opts["legend"] and col == first_subset_col:
                    _dep_legend_handles = ax.get_legend_handles_labels()

            # Off-diagonals
            else:
                offdiag_func(
                    row=row,
                    col=col,
                    limits=limits,
                )

                if len(points) > 0:
                    for n, v in enumerate(points):
                        plt.plot(
                            v[:, col],
                            v[:, row],
                            color=opts["points_colors"][n],
                            **opts["points_offdiag"],
                        )

    # Place legend in empty off-diagonal cell if available.
    if opts["legend"] and _dep_legend_handles is not None:
        handles, legend_labels = _dep_legend_handles
        if not flat and dim > 1:
            legend_kw = opts["legend_kwargs"].copy()
            legend_kw.setdefault("loc", "center")
            legend_kw.setdefault("frameon", False)
            if opts["lower"] is None:
                # Lower triangle is empty: use bottom-left cell.
                _place_legend_in_empty_cell(
                    axes[-1, 0], handles, legend_labels, legend_kw
                )
            else:
                # Both triangles plotted: fall back to first diagonal.
                axes[0, 0].legend(handles, legend_labels, **opts["legend_kwargs"])
        else:
            plt.legend(**opts["legend_kwargs"])

    if len(subset) < dim:
        if flat:
            ax = axes[0, len(subset) - 1]
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            text_kwargs = {"fontsize": plt.rcParams["font.size"] * 2.0}  # pyright: ignore[reportOptionalOperand]
            ax.text(x1 + (x1 - x0) / 8.0, (y0 + y1) / 2.0, "...", **text_kwargs)
        else:
            for row in range(len(subset)):
                ax = axes[row, len(subset) - 1]
                x0, x1 = ax.get_xlim()
                y0, y1 = ax.get_ylim()
                text_kwargs = {"fontsize": plt.rcParams["font.size"] * 2.0}  # pyright: ignore[reportOptionalOperand]
                ax.text(x1 + (x1 - x0) / 8.0, (y0 + y1) / 2.0, "...", **text_kwargs)
                if row == len(subset) - 1:
                    ax.text(
                        x1 + (x1 - x0) / 12.0,
                        y0 - (y1 - y0) / 1.5,
                        "...",
                        rotation=-45,
                        **text_kwargs,
                    )

    return fig, axes


def _get_default_opts():
    warn(
        "_get_default_opts will be deprecated, use FigOptions through the "
        "fig_kwargs argument, and get_default_diag_kwargs, "
        "get_default_offdiag_kwargs instead",
        PendingDeprecationWarning,
        stacklevel=2,
    )
    return {
        # title and legend
        "title": None,
        "legend": False,
        "legend_kwargs": {},
        # labels
        "points_labels": [f"points_{idx}" for idx in range(10)],  # for points
        "samples_labels": [f"samples_{idx}" for idx in range(10)],  # for samples
        # colors: take even colors for samples, odd colors for points
        "samples_colors": plt.rcParams["axes.prop_cycle"].by_key()["color"][0::2],  # pyright: ignore[reportOptionalMemberAccess]
        "points_colors": plt.rcParams["axes.prop_cycle"].by_key()["color"][1::2],  # pyright: ignore[reportOptionalMemberAccess]
        # ticks
        "ticks": [],
        "tickformatter": mpl.ticker.FormatStrFormatter("%g"),  # type: ignore
        "tick_labels": None,
        # options for hist
        "hist_diag": {
            "alpha": 1.0,
            "bins": 50,
            "density": False,
            "histtype": "step",
        },
        "hist_offdiag": {
            # 'edgecolor': 'none',
            # 'linewidth': 0.0,
            "bins": 50,
        },
        # options for kde
        "kde_diag": {"bw_method": "scott", "bins": 50, "color": "black"},
        "kde_offdiag": {"bw_method": "scott", "bins": 50},
        # options for contour
        "contour_offdiag": {"levels": [0.68], "percentile": True},
        # options for scatter
        "scatter_offdiag": {
            "alpha": 0.5,
            "edgecolor": "none",
            "rasterized": False,
        },
        "scatter_diag": {},
        # options for plot
        "plot_offdiag": {},
        # formatting points (scale, markers)
        "points_diag": {},
        "points_offdiag": {
            "marker": ".",
            "markersize": 10,
        },
        # other options
        "fig_bg_colors": {"offdiag": None, "diag": None, "lower": None},
        "fig_subplots_adjust": {
            "top": 0.9,
        },
        "subplots": {},
        "despine": {
            "offset": 5,
        },
        "title_format": {"fontsize": 16},
    }
