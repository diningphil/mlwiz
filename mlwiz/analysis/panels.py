"""Draw a figure: each panel's plot on its own subfigure of one canvas.

The figure owns layout and the venue style; each panel owns its data and
drawing. The renderer hands a Matplotlib SubFigure to the plot through
``Context.canvas``, so plots keep their own axes, legends and uncertainty.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from mlwiz.analysis import render, documents as spec
from mlwiz.analysis.evaluations import NothingEvaluated
from mlwiz.analysis.progress import DRAWING, READING, Report, silent


def _refreshes(refresh: bool | Sequence[int], index: int) -> bool:
    return refresh is True or (not isinstance(refresh, bool) and index in set(refresh or ()))


def render_figure(
    document: dict,
    root: Path | None = None,
    workspace=None,
    cache=None,
    context_for=None,
    refresh: bool | Sequence[int] = False,
    report: Report = silent,
) -> "render.PlotResult":
    """Render every visible panel; ``refresh`` rereads all panels (``True``) or the listed ones.

    All data is read first, so that only drawing keeps other renders waiting.
    """
    document = spec.parse(document, root)
    if not isinstance(document, spec.Figure):
        raise ValueError("render_figure needs a figure document.")
    parsed = document.panels
    columns = min(document.columns, len(parsed))
    rows = (len(parsed) + columns - 1) // columns
    style = document.style
    matplotlib, Figure = render._matplotlib()
    datasets, warnings = [], []
    panel_info: list[dict] = [{} for _ in parsed]
    visible = [index for index, item in enumerate(parsed) if item.visible]
    contents = {}
    for step, index in enumerate(visible):
        item = parsed[index]
        experiments = ", ".join(source.label for source in item.data.experiments)
        detail = f"plot {step + 1} of {len(visible)}" + (f" ({experiments})" if experiments else "")
        refreshed = _refreshes(refresh, index)
        render.evaluate(item, root, workspace, refreshed, report)
        report(READING, detail, step, len(visible))
        contents[index] = _read(
            item, root, workspace, (cache or render.DataCache()).refreshed() if refreshed else cache, context_for
        )
    with (
        render._RENDER_LOCK,
        matplotlib.rc_context(render.rc_params(style, rows, columns)),
    ):
        figure = Figure(layout="constrained")
        if document.size is not None:
            figure.set_size_inches(*document.size)
        else:
            figure.set_size_inches(
                *render.rc_params(style, rows, columns)["figure.figsize"]
            )
        canvases = figure.subfigures(rows, columns, squeeze=False).ravel()
        drawn = []
        prefix = len(parsed) > 1
        for step, index in enumerate(visible):
            report(DRAWING, f"plot {step + 1} of {len(visible)}", step, len(visible) + 1)
            item, canvas = parsed[index], canvases[index]
            label = f"Plot {index + 1}: " if prefix else ""
            content = contents[index]
            if isinstance(content, str):
                title = getattr(item.options, "title", "")
                canvas.text(0.5, 0.5, f"{title}\n{content}".strip(), ha="center", va="center", wrap=True)
                warnings.append(label + content)
                continue
            ctx, frame = content
            ctx.canvas = canvas
            with render._explained(item, ctx, context_for) as stage:
                stage[0] = "drawing"
                result = item.definition.render(frame, item.options, ctx)
                if result is not canvas:
                    raise ValueError(
                        f"{item.definition.name} must draw with new_figure(ctx) to be placed in a figure."
                    )
            drawn.append((index, item, canvas))
            datasets.append(frame.assign(panel=index + 1))
            panel_info[index] = ctx.data_info
            warnings.extend(label + message for message in ctx.warnings)
        for index, canvas in enumerate(canvases):
            canvas.set_visible(index in contents)
        report(DRAWING, "whole figure", len(visible), len(visible) + 1)
        arrange(figure, drawn, document, columns)
        figure._mlwiz_rc = render.rc_params(style, rows, columns)
    from mlwiz.analysis import interaction

    interaction.finish(figure, document, [(index, canvas, view) for index, view, canvas in drawn])
    return render.PlotResult(
        figure,
        pd.concat(datasets, ignore_index=True) if datasets else pd.DataFrame(),
        warnings,
        summary(panel_info),
        panel_info,
    )


def _read(item, root, workspace, cache, context_for):
    """The context and data of a panel, or the reason why there is nothing to draw."""
    if not item.data.experiments and item.data.reference.get("kind") != "artifact":
        return "Choose data for this plot"
    try:
        ctx = render._context(item, root, workspace)
    except NothingEvaluated as error:
        return str(error)
    with render._explained(item, ctx, context_for):
        return ctx, render._data(item, ctx, cache, context_for)


def summary(panels: Sequence[dict]) -> dict:
    """Figure-wide data status: oldest read time, and whether any panel was recomputed or is out of date."""
    stored = [info["stored"] for info in panels if info.get("stored")]
    if not stored:
        return {}
    info = {
        "stored": min(stored),
        "computed": any(info.get("computed") for info in panels),
        "outdated": any(info.get("outdated") for info in panels),
    }
    return {name: value for name, value in info.items() if value}


def plot_axes(canvas):
    """Visible axes of a figure, without its color bars."""
    return [
        ax for ax in canvas.axes if ax.get_visible() and ax.get_label() != "<colorbar>"
    ]


def present(canvas, view, defaults=None):
    """Apply explicit display choices without changing data or axis ranges."""
    show = {**(defaults or {}), **view.show}
    for ax in plot_axes(canvas):
        if not show.get("xlabel", True):
            ax.set_xlabel("")
        if not show.get("ylabel", True):
            ax.set_ylabel("")
        if not show.get("xticklabels", True):
            ax.tick_params(axis="x", labelbottom=False, labeltop=False)
        if not show.get("yticklabels", True):
            ax.tick_params(axis="y", labelleft=False, labelright=False)
        if not show.get("title", True):
            ax.set_title("")
        if not show.get("legend", True) and ax.get_legend():
            ax.get_legend().remove()
    if not show.get("legend", True):
        for legend in list(canvas.legends):
            legend.remove()


def _share(drawn, dimension):
    axes = [plot_axes(panel) for _, _, panel in drawn]
    if any(len(group) != 1 for group in axes):
        raise ValueError(
            f"Shared {dimension} axes require one axis per plot. Use each plot's own panel controls for nested grids."
        )
    axes = [group[0] for group in axes]
    scales = {getattr(ax, f"get_{dimension}scale")() for ax in axes}
    if len(scales) != 1:
        raise ValueError(
            f"Shared {dimension} axes require the same scale in each plot."
        )
    ranges = [getattr(ax, f"get_{dimension}lim")() for ax in axes]
    inverted = [low > high for low, high in ranges]
    if len(set(inverted)) > 1:
        raise ValueError(
            f"Shared {dimension} axes require the same direction in each plot."
        )
    limits = min(min(pair) for pair in ranges), max(max(pair) for pair in ranges)
    if inverted[0]:
        limits = limits[::-1]
    leader = axes[0]
    for ax in axes[1:]:
        getattr(ax, f"share{dimension}")(leader)
    getattr(leader, f"set_{dimension}lim")(*limits)


def arrange(figure, drawn, document, columns):
    """Grid presentation belongs to the figure; each plot retains its own options."""
    if document.sharex:
        _share(drawn, "x")
    if document.sharey:
        _share(drawn, "y")
    handles, labels = [], []
    positions = [position for position, _, _ in drawn]
    for position, view, panel in drawn:
        for ax in plot_axes(panel):
            if view.show.get("legend", True):
                h, names = ax.get_legend_handles_labels()
                for handle, name in zip(h, names):
                    if name and not name.startswith("_") and name not in labels:
                        handles.append(handle)
                        labels.append(name)
        bottom = not any(
            other > position and other % columns == position % columns
            for other in positions
        )
        left = not any(
            other < position and other // columns == position // columns
            for other in positions
        )
        defaults = {
            "xlabel": not bool(document.xlabel),
            "ylabel": not bool(document.ylabel),
        }
        if document.outer_labels:
            defaults.update(
                xlabel=defaults["xlabel"] and bottom,
                ylabel=defaults["ylabel"] and left,
                xticklabels=bottom,
                yticklabels=left,
            )
        if document.legend != "each":
            # Remove local legends without overriding explicit label choices.
            for ax in plot_axes(panel):
                if ax.get_legend():
                    ax.get_legend().remove()
            for legend in list(panel.legends):
                legend.remove()
        present(panel, view, defaults)
    if document.xlabel:
        figure.supxlabel(document.xlabel)
    if document.ylabel:
        figure.supylabel(document.ylabel)
    if document.legend == "shared" and handles:
        figure.legend(
            handles, labels, loc="outside upper center", ncols=min(4, len(labels))
        )
