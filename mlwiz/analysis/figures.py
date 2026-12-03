"""Compose ordinary plot views on a shared vector canvas.

A figure owns layout; each view owns data preparation and drawing. The renderer
supplies a Matplotlib SubFigure through Context.canvas, so existing routines
keep their axes, legends, uncertainty calculations and export behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from mlwiz.analysis import render, documents as spec


@dataclass
class FigureResult:
    figure: Any
    data: pd.DataFrame
    warnings: list[str]
    data_info: dict = field(default_factory=dict)


def render_figure(
    document: dict,
    root: Path | None = None,
    workspace=None,
    cache=None,
    context_for=None,
) -> FigureResult:
    """Render native views into panels without creating intermediate specs."""
    document = spec.parse(document, root)
    if not isinstance(document, spec.Figure):
        raise ValueError("render_figure needs a figure document.")
    parsed = document.views
    columns = min(document.columns, len(parsed))
    rows = (len(parsed) + columns - 1) // columns
    style = document.style
    matplotlib, Figure = render._matplotlib()
    datasets, warnings, infos = [], [], []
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
        panels = figure.subfigures(rows, columns, squeeze=False).ravel()
        drawn = []
        for index, (item, panel) in enumerate(zip(parsed, panels), 1):
            if not item.visible:
                panel.set_visible(False)
                continue
            if not item.data.experiments and not item.data.reference:
                panel.text(.5,.5,"Choose data for this plot",ha="center",va="center")
                warnings.append(f"View {index} has no data yet; choose its dataset in Edit data.")
                continue
            ctx = render._context(item, root, workspace)
            ctx.canvas = panel
            with render._explained(item, ctx, context_for) as stage:
                frame = render._data(item, ctx, cache)
                stage[0] = "drawing"
                with matplotlib.rc_context(render.rc_params(item.style)):
                    result = item.definition.render(frame, item.options, ctx)
                if result is not panel:
                    raise ValueError(
                        f"{item.definition.name} must use new_figure(ctx) to support composition."
                    )
            render._explain(item, ctx, frame, context_for)
            drawn.append((index - 1, item, panel))
            datasets.append(frame.assign(figure_view=index))
            infos.append(ctx.data_info)
            warnings.extend(f"View {index}: {message}" for message in ctx.warnings)
        for panel in panels[len(parsed) :]:
            panel.set_visible(False)
        arrange(figure, drawn, document, columns)
        if document.name:
            figure.suptitle(document.name)
        figure._mlwiz_rc = render.rc_params(style, rows, columns)
    from mlwiz.analysis import interaction
    interaction.finish(figure, document, [(index, panel, view) for index, view, panel in drawn])
    stored = [info["stored"] for info in infos if info.get("stored")]
    info = {
        "stored": min(stored) if stored else None,
        "computed": any(info.get("computed") for info in infos),
        "outdated": any(info.get("outdated") for info in infos),
    }
    return FigureResult(
        figure,
        pd.concat(datasets, ignore_index=True) if datasets else pd.DataFrame(),
        warnings,
        {name: value for name, value in info.items() if value} if stored else {},
    )


def plot_axes(canvas):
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
