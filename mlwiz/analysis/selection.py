"""Which runs and hyperparameters a routine reads.

Shared by the plots and tables of :mod:`mlwiz.analysis.routines` and by the cells
of :mod:`mlwiz.analysis.comparison`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

from mlwiz.analysis import extract
from mlwiz.analysis.registry import param

if TYPE_CHECKING:
    from mlwiz.analysis.render import Context

SCOPE_CHOICES = list(extract.SCOPES)


@dataclass
class SelectionParams:
    """Which runs to read."""

    scope: str = param(
        "final_runs",
        "Final runs of risk assessment or model-selection runs.",
        choices=SCOPE_CHOICES,
        label="runs",
    )
    outer_folds: list[int] = param(
        [],
        "Outer folds to include (empty: all).",
        label="outer folds",
        section="runs",
        derive="outer_folds",
    )
    winner_only: bool = param(
        False,
        "Model-selection scope: keep only each fold's selected configuration.",
        label="selected config only",
        section="runs",
    )
    configs: list[int] = param(
        [],
        "Model-selection scope: configuration ids to include (empty: all).",
        label="configurations",
        section="runs",
        derive="configs",
    )
    where: dict = param(
        {},
        'Keep runs whose hyperparameters equal these values, e.g. {"theta_prior_scale": 10}; null keeps runs without a value.',
        label="hyperparameter filter",
        widget="where",
        section="runs",
    )


def run_filter(params) -> dict[str, Any]:
    """Keyword arguments restricting extractors to the selected runs."""
    configs = params.configs if params.scope == extract.MODEL_SELECTION else []
    return {"outer_folds": params.outer_folds or None, "configs": configs or None}


def hyperparameter_columns(*groupings: Any) -> list[str]:
    """``hp.*`` columns that the grouping names ``hp:<name>`` need."""
    columns = []
    for grouping in groupings:
        names = grouping if isinstance(grouping, (list, tuple)) else [grouping]
        for name in names:
            if isinstance(name, str) and (
                name.startswith("hp:") or name.startswith("hp.")
            ):
                columns.append("hp." + name[3:])
    return columns


def attach_hyperparameters(
    frame: pd.DataFrame, ctx: Context, scope: str, columns: list[str]
) -> pd.DataFrame:
    """Join only the requested ``hp.*`` columns (and ``is_winner``) onto run-keyed rows."""
    if frame.empty:
        return frame
    if ctx.input_schema:
        for column in columns:
            if column.startswith("hp.") and column not in frame and column[3:] in frame:
                frame[column] = frame[column[3:]]
        return frame
    runs = ctx.read(extract.runs_table, scope=scope)
    wanted = list(dict.fromkeys(columns + ["is_winner"]))
    return extract.merge_runs(frame, runs, [c for c in wanted if c in runs])


def _same_value(left: Any, right: Any) -> bool:
    if right is None:
        return left is None or isinstance(left, float) and math.isnan(left)
    if (
        isinstance(left, (int, float))
        and isinstance(right, (int, float))
        and not isinstance(left, bool)
    ):
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12)
    return str(left) == str(right)


def _where_columns(params) -> list[str]:
    return hyperparameter_columns(
        ["hp." + name.removeprefix("hp:").removeprefix("hp.") for name in params.where]
    )


def restrict(
    frame: pd.DataFrame, ctx: Context, params, columns: list[str]
) -> pd.DataFrame:
    """Attach ``columns`` (``hp.*``) and apply the winner and hyperparameter filters."""
    where = _where_columns(params)
    winner = params.scope == extract.MODEL_SELECTION and params.winner_only
    if winner and ctx.input_schema and "is_winner" not in frame:
        raise ValueError(
            "Stored inputs do not infer winning configurations; select config IDs or input filters explicitly."
        )
    if not (columns or where or winner):
        return frame
    frame = attach_hyperparameters(
        frame, ctx, params.scope, list(dict.fromkeys(columns + where))
    )
    if winner and "is_winner" in frame:
        frame = frame[frame["is_winner"].fillna(False).astype(bool)]
    for column, wanted in zip(where, params.where.values()):
        if column not in frame:
            return frame.iloc[0:0]
        frame = frame[
            frame[column].map(
                lambda value: (
                    any(_same_value(value, candidate) for candidate in wanted)
                    if isinstance(wanted, list)
                    else _same_value(value, wanted)
                )
            )
        ]
    return frame


def assessment_points(ctx: Context, quantity: str) -> pd.DataFrame:
    """Stored mean, std and CI of an ``assessment:<split>_<metric>`` quantity, per experiment."""
    name = quantity.split(":", 1)[1]
    split, _, metric = name.partition("_")
    frame = ctx.read(extract.assessment_results)
    frame = frame[(frame["split"] == split) & (frame["metric"] == metric)]
    return frame.rename(columns={"avg": "value"})[["source", "value", "std", "ci"]]
