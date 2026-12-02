"""Compose ordinary plot views on a shared vector canvas.

A figure owns layout; each view owns data preparation and drawing. The renderer
supplies a Matplotlib SubFigure through Context.canvas, so existing routines
keep their axes, legends, uncertainty calculations and export behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from mlwiz.analysis import render, documents as spec


@dataclass
class FigureResult:
    figure: Any
    data: pd.DataFrame
    warnings: list[str]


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
    datasets, warnings = [], []
    with (
        render._RENDER_LOCK,
        matplotlib.rc_context(render.rc_params(style, rows, columns)),
    ):
        figure = Figure(layout="constrained")
        size = document.size
        if size is not None:
            if (
                not isinstance(size, list)
                or len(size) != 2
                or any(
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not 0 < v <= 100
                    for v in size
                )
            ):
                raise ValueError(
                    "Figure size must be [width, height] in inches, each in (0, 100]."
                )
            figure.set_size_inches(*size)
        else:
            figure.set_size_inches(
                *render.rc_params(style, rows, columns)["figure.figsize"]
            )
        panels = figure.subfigures(rows, columns, squeeze=False).ravel()
        for index, (item, panel) in enumerate(zip(parsed, panels), 1):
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
            datasets.append(frame.assign(figure_view=index))
            warnings.extend(f"View {index}: {message}" for message in ctx.warnings)
        for panel in panels[len(parsed) :]:
            panel.set_visible(False)
        if document.name:
            figure.suptitle(document.name)
        figure._mlwiz_rc = render.rc_params(style, rows, columns)
    return FigureResult(figure, pd.concat(datasets, ignore_index=True), warnings)
