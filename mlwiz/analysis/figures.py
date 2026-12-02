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

from mlwiz.analysis import render, spec


@dataclass
class FigureResult:
    figure: Any
    data: pd.DataFrame
    warnings: list[str]


def render_figure(document: dict, root: Path | None = None, workspace=None, cache=None) -> FigureResult:
    """Render a grid of plot specs, inheriting shared data and style defaults.

    Example:
        {"name": "Accuracy and capacity", "sources": ["experiment"],
         "columns": 2, "views": [
             {"routine": "trajectory", "params": {"quantities": ["scores:validation_main_score"]}},
             {"routine": "scatter"}]}
    """
    allowed = {"name", "description", "sources", "input", "style", "columns", "size", "views"}
    unknown = set(document) - allowed
    if unknown:
        raise ValueError(f"Unknown figure fields: {sorted(unknown)}")
    views = document.get("views")
    if not isinstance(views, list) or not views:
        raise ValueError("A figure needs a nonempty list of views.")
    columns = document.get("columns", 2)
    if type(columns) is not int or columns < 1:
        raise ValueError("Figure columns must be a positive integer.")
    columns = min(columns, len(views))
    rows = (len(views) + columns - 1) // columns
    shared = {key: document[key] for key in ("sources", "input", "style") if key in document}
    parsed = []
    for index, view in enumerate(views, 1):
        if not isinstance(view, dict):
            raise ValueError(f"View {index} must be an object.")
        payload = {**shared, **view, "style": {**shared.get("style", {}), **view.get("style", {})}}
        item = spec.parse(payload, root)
        if item.kind != "plot":
            raise ValueError(f"View {index} is a table; figure panels currently require plots.")
        parsed.append(item)
    style = spec._validate_style(document.get("style"))
    matplotlib, Figure = render._matplotlib()
    datasets, warnings = [], []
    with render._RENDER_LOCK, matplotlib.rc_context(render.rc_params(style, rows, columns)):
        figure = Figure(layout="constrained")
        size = document.get("size")
        if size is not None:
            if not isinstance(size, list) or len(size) != 2 or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 100 for v in size
            ):
                raise ValueError("Figure size must be [width, height] in inches, each in (0, 100].")
            figure.set_size_inches(*size)
        else:
            figure.set_size_inches(*render.rc_params(style, rows, columns)["figure.figsize"])
        panels = figure.subfigures(rows, columns, squeeze=False).ravel()
        for index, (item, panel) in enumerate(zip(parsed, panels), 1):
            ctx = render._context(item, root, workspace)
            ctx.canvas = panel
            with render._explained(item, ctx, None) as stage:
                frame = render._data(item, ctx, cache)
                stage[0] = "drawing"
                with matplotlib.rc_context(render.rc_params(item.style)):
                    result = item.definition.render(frame, item.params, ctx)
                if result is not panel:
                    raise ValueError(f"{item.routine} must use new_figure(ctx) to support composition.")
            render._explain(item, ctx, frame, None)
            datasets.append(frame.assign(figure_view=index))
            warnings.extend(f"View {index}: {message}" for message in ctx.warnings)
        for panel in panels[len(parsed):]:
            panel.set_visible(False)
        if document.get("name"):
            figure.suptitle(document["name"])
        figure._mlwiz_rc = render.rc_params(style, rows, columns)
    return FigureResult(figure, pd.concat(datasets, ignore_index=True), warnings)
