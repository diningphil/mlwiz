"""Plots and tables shipped with MLWiz.

Plots: ``curves`` (histories over training), ``distribution`` (one value
across runs), ``sweep`` (a value against a hyperparameter, including data
scaling), ``scatter`` (two values, with an optional Pareto frontier) and
``heatmap`` (two hyperparameters). Tables: ``summary``, ``comparison``,
``configuration_ranking``, ``pareto_front``, ``significance`` and ``records``.

Each one is a ``data`` function built only from
:mod:`mlwiz.analysis.extract` and :mod:`mlwiz.analysis.aggregate`, plus a
``draw`` (plots) or ``format`` (tables) function. Every plot draws a single
panel with :func:`~mlwiz.analysis.render.new_figure`; figures combine panels.
To add one, copy the closest, keep its data function if possible, and register
it with ``templates`` (examples on the synthetic experiments), a ``category``,
``help`` and, for parameters the experiments determine, ``derive`` /
``default_from`` so the form fills itself.

Grouping names used by ``group_by`` style parameters: ``source``,
``config``, ``run``, ``outer_fold``, ``quantity`` and ``hp:<dotted.name>``.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Optional

import numpy as np
import pandas as pd

from mlwiz.analysis import aggregate, extract
from mlwiz.analysis.marks import MarkParams, draw_series
from mlwiz.analysis.examples import example_sources, scaling_sources
from mlwiz.analysis.registry import (
    AxesParams,
    param,
    register_plot,
    register_table,
    routine_help,
)
from mlwiz.analysis.render import (
    Context,
    apply_axes,
    finish_legend,
    mark_bold,
    new_figure,
    readable,
    series_styles,
)

SCOPE_CHOICES = list(extract.SCOPES)
SPREAD_CHOICES = list(aggregate.SPREADS)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _orientation(horizontal: bool) -> dict[str, Any]:
    """Box and violin orientation keyword (``vert`` is deprecated from matplotlib 3.10)."""
    import matplotlib

    major, minor = (int(part) for part in matplotlib.__version__.split(".")[:2])
    if (major, minor) >= (3, 10):
        return {"orientation": "horizontal" if horizontal else "vertical"}
    return {"vert": not horizontal}


def _at_param():
    return param(
        "best",
        "Epoch for histories: best (checkpoint), last, an epoch number, or max:<quantity> / min:<quantity> (last epoch where that history peaks; a validation history, or training when there is no validation data).",
        label="read histories at",
    )


_RUNS_HELP = "Under Runs, restrict the outer folds or configurations, or keep only the selected configuration."


def _needed_hp_columns(*groupings: Any) -> list[str]:
    columns = []
    for grouping in groupings:
        names = grouping if isinstance(grouping, (list, tuple)) else [grouping]
        for name in names:
            if isinstance(name, str) and (
                name.startswith("hp:") or name.startswith("hp.")
            ):
                columns.append("hp." + name[3:])
    return columns


def _attach_hyperparameters(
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


def _group_text(name: str, value: Any) -> str:
    if name == "source" or name == "quantity":
        return readable(value) if name == "quantity" else str(value)
    if name.startswith("hp."):
        if isinstance(value, str) and not value.replace(".", "", 1).isdigit():
            return value.rsplit(".", 1)[-1]
        return f"{name.rsplit('.', 1)[-1]}={value}"
    if pd.isna(value):
        return ""
    return f"{name.replace('_', ' ')} {value}"


def _label(row: pd.Series | dict, columns: list[str]) -> str:
    parts = [_group_text(c, row[c]) for c in columns]
    return ", ".join(p for p in parts if p) or "all runs"


def _sorted_groups(
    frame: pd.DataFrame, columns: list[str], order: list[str]
) -> list[tuple]:
    if not columns:
        return [()]
    keys = frame[columns].drop_duplicates()
    if "source" in columns and order:
        rank = {label: i for i, label in enumerate(order)}
        keys = keys.assign(_order=keys["source"].map(rank)).sort_values(
            ["_order"] + [c for c in columns if c != "source"]
        )
        keys = keys.drop(columns="_order")
    else:
        keys = keys.sort_values(columns)
    return [tuple(row) for row in keys.itertuples(index=False)]


def _select(frame: pd.DataFrame, columns: list[str], key: tuple) -> pd.DataFrame:
    mask = pd.Series(True, index=frame.index)
    for column, value in zip(columns, key):
        mask &= frame[column].isna() if pd.isna(value) else frame[column] == value
    return frame[mask]


def _source_order(ctx: Context) -> list[str]:
    return ctx.source_labels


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


def _run_filter(params) -> dict[str, Any]:
    """Keyword arguments restricting extractors to the selected runs."""
    configs = params.configs if params.scope == extract.MODEL_SELECTION else []
    return {"outer_folds": params.outer_folds or None, "configs": configs or None}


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
    return _needed_hp_columns(
        ["hp." + name.removeprefix("hp:").removeprefix("hp.") for name in params.where]
    )


def _restrict(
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
    frame = _attach_hyperparameters(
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


# --------------------------------------------------------------------------- #
# Plot: curves over training
# --------------------------------------------------------------------------- #


def _varying(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    """``columns`` that take more than one value (all of them when none varies)."""
    varying = [c for c in columns if c in frame and frame[c].nunique(dropna=False) > 1]
    return varying or columns


@dataclass
class CurvesParams(MarkParams, AxesParams, SelectionParams):
    quantities: list[str] = param(
        ["scores:validation_main_score"],
        "Logged histories to draw; wildcards such as width:width_* pick several.",
        widget="quantities",
        derive="histories",
        default_from="history_quantities",
    )
    group_by: list[str] = param(
        ["source"],
        "One curve per combination of these; several quantities are always separate curves.",
        widget="group_by",
        label="curves by",
        derive="groupings",
    )
    unit: str = param("epoch", "x-axis unit.", choices=["epoch", "step"])
    smoothing: int = param(1, "Moving-average window in epochs (1: none).")
    spread: str = param(
        "std",
        "Band around the mean across runs; stored keeps the spread of imported summaries.",
        choices=SPREAD_CHOICES + ["stored"],
        stage="draw",
        section="appearance",
    )
    show_runs: bool = param(
        False,
        "Also draw every run thinly.",
        stage="draw",
        section="appearance",
        label="show runs",
    )
    run_labels: bool = param(
        False,
        "Name every run in the legend.",
        stage="draw",
        section="appearance",
        label="run labels",
    )
    run_mark: str = param(
        "line",
        "How single runs are drawn when show runs is on.",
        choices=["line", "points", "bar"],
        stage="draw",
        section="appearance",
        label="run mark",
    )
    max_points: int = param(
        500,
        "Draw at most this many points per curve.",
        stage="draw",
        section="appearance",
        label="max points",
    )


def _curve_columns(p: CurvesParams) -> list[str]:
    columns = aggregate.group_label_columns(p.group_by)
    if len(p.quantities) > 1 or any(set(q) & set("*?[") for q in p.quantities):
        columns = list(dict.fromkeys(columns + ["quantity"]))
    return columns


def curves_data(ctx: Context, p: CurvesParams) -> pd.DataFrame:
    if ctx.input_schema.get("kind") == "summary":
        if p.smoothing != 1:
            raise ValueError(
                "Stored summaries cannot be smoothed without the original observations."
            )
        from mlwiz.analysis.inputs import summary_series

        frame = summary_series(
            ctx.measurements, p.quantities, scope=p.scope, **_run_filter(p)
        )
        return _restrict(frame, ctx, p, _needed_hp_columns(p.group_by))
    frame = ctx.read(
        extract.load_series,
        quantities=p.quantities,
        scope=p.scope,
        **_run_filter(p),
        unit=p.unit,
    )
    hp = _needed_hp_columns(p.group_by)
    frame = _restrict(frame, ctx, p, hp)
    by = list(
        dict.fromkeys(
            extract.RUN_KEYS
            + ["quantity"]
            + hp
            + list(ctx.input_schema.get("groups", {}))
            + [c for c in ctx.input_schema.get("coordinates", {}) if c != ctx.input_x]
        )
    )
    return aggregate.smooth(frame, p.smoothing, by=by)


@register_plot(
    "curves",
    params=CurvesParams,
    data=curves_data,
    title="Curves over training",
    description="Logged histories over epochs: the mean across runs with a band for the spread.",
    category="Training curves",
    requires={"histories": True},
    help=routine_help(
        "How logged quantities change during training: the mean across runs, with a band for the spread.",
        requires=["Histories in metrics_data.torch (or imported curves with a numeric coordinate)."],
        how_to=[
            "Choose experiments; the quantity list offers only the histories they logged.",
            "Several quantities become separate curves; to give each its own panel, use Split into panels.",
            "Choose what makes a curve under curves by, for example a hyperparameter.",
        ],
        pitfalls=[
            "Runs that stop early make later epochs average fewer runs; turn on show runs to check.",
            "Model-selection runs mix every configuration unless you group or filter by hyperparameter.",
        ],
    ),
    templates=lambda: [
        {
            "name": "Validation accuracy over training",
            "data": {"experiments": example_sources(3)},
            "options": {"quantities": ["scores:validation_main_score"]},
        },
        {
            "name": "Layer widths of the adaptive MLP",
            "data": {"experiments": example_sources(2)[1:]},
            "options": {"quantities": ["width:width_1", "width:width_2"], "group_by": []},
        },
        {
            "name": "Learning curves per learning rate",
            "data": {"experiments": example_sources(2)[1:]},
            "options": {
                "scope": "model_selection",
                "quantities": ["scores:validation_main_score"],
                "group_by": ["hp:optimizer.args.lr"],
            },
        },
    ],
)
def curves(frame: pd.DataFrame, p: CurvesParams, ctx: Context):
    figure, ax = new_figure(ctx)
    columns = _curve_columns(p)
    data = aggregate.downsample(frame, p.max_points, by=columns)
    groups = _sorted_groups(data, columns, _source_order(ctx)) if not data.empty else []
    shown = _varying(data, columns)
    palette = series_styles(len(groups), ctx.style)
    supplied = ctx.input_schema.get("kind") == "summary"
    rendered = []
    for key, style in zip(groups, palette):
        subset = _select(data, columns, key) if columns else data
        values = dict(zip(columns, key))
        label = _label(values, shown)
        if p.series_styles.get(label, {}).get("visible") is False:
            continue
        if p.show_runs:
            if supplied:
                raise ValueError("Single runs are not available in an imported summary.")
            runs = list(subset.groupby(extract.RUN_KEYS, dropna=False, sort=False))
            run_styles = series_styles(len(runs), ctx.style)
            individual = []
            for index, (_, run) in enumerate(runs):
                raw = run.assign(mean=run["value"], lower=run["value"], upper=run["value"])
                name = f"Run {run['run'].iloc[0]}" if p.run_labels else f"_run {index + 1}"
                if p.run_labels and pd.notna(run["config"].iloc[0]):
                    name = f"Configuration {run['config'].iloc[0]} · " + name
                individual.append({"data": raw, "label": name, "style": run_styles[index]})
            draw_series(
                ax,
                individual,
                replace(p, mark=p.run_mark, uncertainty="none", opacity=0.35, line_width=0.4),
            )
        if supplied:
            from mlwiz.analysis.inputs import stored_series_summary

            summary = stored_series_summary(
                subset, p.spread, coordinates=list(ctx.input_schema.get("coordinates", {}))
            )
        else:
            summary = aggregate.summarize_series(subset, by=[], spread=p.spread)
        if not summary.empty:
            rendered.append({"data": summary, "label": label, "style": style})
    draw_series(ax, rendered, p)
    quantities = list(dict.fromkeys(data["quantity"])) if "quantity" in data else []
    ylabel = ctx.quantity_label(quantities[0]) if len(quantities) == 1 else ""
    coordinate = ctx.input_schema.get("coordinates", {}).get(ctx.input_x, {})
    xlabel = coordinate.get("label", ctx.input_x) if ctx.input_x else p.unit
    if coordinate.get("unit"):
        xlabel += f" ({coordinate['unit']})"
    if p.horizontal:
        xlabel, ylabel = ylabel, xlabel
    apply_axes(ax, p, xlabel=xlabel, ylabel=ylabel)
    ticks = coordinate.get("ticks", {})
    if ticks and not (p.yticks if p.horizontal else p.xticks):
        positions = [float(value) for value in ticks]
        limits = ax.get_ylim() if p.horizontal else ax.get_xlim()
        if p.horizontal:
            ax.set_yticks(positions, list(ticks.values()))
            ax.set_ylim(*limits)
        else:
            ax.set_xticks(positions, list(ticks.values()))
            ax.set_xlim(*limits)
    finish_legend(figure, [ax], p)
    return figure


# --------------------------------------------------------------------------- #
# Plot: distribution of an endpoint value
# --------------------------------------------------------------------------- #


@dataclass
class DistributionParams(AxesParams, SelectionParams):
    quantity: str = param(
        "scores:test_main_score",
        "Value of each run: a history read at one epoch, a result, a derived value or a hyperparameter.",
        widget="quantity",
        derive="quantities",
        default_from="endpoint_quantity",
    )
    at: str = _at_param()
    group_by: list[str] = param(
        ["source"],
        "One distribution per combination of these.",
        widget="group_by",
        label="groups by",
        derive="groupings",
    )
    kind: str = param(
        "box",
        "How each distribution is drawn.",
        choices=["box", "violin", "strip", "histogram", "bar"],
        stage="draw",
        section="appearance",
    )
    bins: int = param(20, "Histogram bins.", stage="draw", section="appearance")
    spread: str = param(
        "std",
        "Error bar of kind bar.",
        choices=SPREAD_CHOICES,
        stage="draw",
        section="appearance",
    )
    horizontal: bool = param(
        False, "Draw groups along the y axis.", stage="draw", section="appearance"
    )


def distribution_data(ctx: Context, p: DistributionParams) -> pd.DataFrame:
    frame = ctx.read(
        extract.endpoint_values,
        quantities=[p.quantity],
        scope=p.scope,
        at=p.at,
        **_run_filter(p),
    )
    frame = _restrict(frame, ctx, p, _needed_hp_columns(p.group_by))
    return frame.dropna(subset=["value"])


@register_plot(
    "distribution",
    params=DistributionParams,
    data=distribution_data,
    title="Distribution across runs",
    description="One value of every run as a box, violin, strip, histogram or bar with error bars, one per group.",
    category="Final performance",
    help=routine_help(
        "How one value is distributed across runs, side by side per experiment or hyperparameter value.",
        requires=["Any quantity of the runs: a history read at one epoch, a result, a derived value or a hyperparameter."],
        how_to=[
            "Choose experiments and the quantity; histories are read at the epoch under read histories at (the best epoch by default).",
            "Group by experiment or hyperparameter to compare groups; kind bar shows the mean with error bars.",
        ],
        pitfalls=[
            "Final runs of one outer fold differ only in their seed: they measure training noise, not generalization across splits."
        ],
    ),
    templates=lambda: [
        {
            "name": "Test accuracy at the best epoch",
            "data": {"experiments": example_sources(3)},
            "options": {"quantity": "scores:test_main_score", "kind": "box"},
        },
        {
            "name": "Final total width of every run",
            "data": {"experiments": example_sources(3)},
            "options": {"quantity": "width:total_width", "at": "last", "kind": "strip", "horizontal": True},
        },
    ],
)
def distribution(frame: pd.DataFrame, p: DistributionParams, ctx: Context):
    figure, ax = new_figure(ctx)
    groups_by = aggregate.group_label_columns(p.group_by)
    groups = (
        _sorted_groups(frame, groups_by, _source_order(ctx)) if not frame.empty else []
    )
    styles = series_styles(len(groups), ctx.style, lines=False)
    labels = [_label(dict(zip(groups_by, key)), groups_by) for key in groups]
    samples = [
        (_select(frame, groups_by, key) if groups_by else frame)["value"].to_numpy(
            float
        )
        for key in groups
    ]
    positions = np.arange(1, len(groups) + 1)
    if p.kind == "histogram":
        for values, label, style in zip(samples, labels, styles):
            ax.hist(
                values,
                bins=p.bins,
                alpha=0.55,
                color=style["color"],
                label=label,
                histtype="stepfilled",
                edgecolor=style["color"],
            )
        apply_axes(ax, p, xlabel=ctx.quantity_label(p.quantity), ylabel="runs")
        finish_legend(figure, [ax], p)
        return figure
    if p.kind == "box" and samples:
        parts = ax.boxplot(
            samples,
            positions=positions,
            patch_artist=True,
            widths=0.6,
            **_orientation(p.horizontal),
        )
        for patch, style in zip(parts["boxes"], styles):
            patch.set_facecolor(style["color"])
            patch.set_alpha(0.6)
    elif p.kind == "violin" and samples:
        parts = ax.violinplot(
            samples, positions=positions, showmeans=True, **_orientation(p.horizontal)
        )
        for body, style in zip(parts["bodies"], styles):
            body.set_facecolor(style["color"])
            body.set_alpha(0.6)
    elif p.kind == "bar" and samples:
        summary = [
            aggregate.summarize(pd.DataFrame({"value": s}), [], spread=p.spread).iloc[0]
            for s in samples
        ]
        means = [s["mean"] for s in summary]
        errors = [s["spread"] for s in summary]
        bar = ax.barh if p.horizontal else ax.bar
        bar(
            positions,
            means,
            color=[s["color"] for s in styles],
            alpha=0.8,
            **({"xerr": errors} if p.horizontal else {"yerr": errors}),
            capsize=3,
        )
    rng = np.random.default_rng(0)
    if p.kind in ("strip", "box", "violin"):
        for position, values, style in zip(positions, samples, styles):
            jitter = (
                rng.uniform(-0.12, 0.12, len(values))
                if p.kind == "strip"
                else np.zeros(len(values))
            )
            x, y = (
                (values, position + jitter)
                if p.horizontal
                else (position + jitter, values)
            )
            ax.scatter(
                x,
                y,
                s=10,
                color=style["color"],
                marker=style["marker"],
                edgecolor="black" if p.kind != "strip" else "none",
                linewidth=0.3,
                zorder=3,
            )
    tick = ax.set_yticks if p.horizontal else ax.set_xticks
    tick(positions, labels)
    if p.horizontal:
        apply_axes(ax, p, xlabel=ctx.quantity_label(p.quantity))
    else:
        apply_axes(ax, p, ylabel=ctx.quantity_label(p.quantity))
    return figure


# --------------------------------------------------------------------------- #
# Plot: a value against a hyperparameter (sweeps and data scaling)
# --------------------------------------------------------------------------- #


@dataclass
class SweepParams(AxesParams, SelectionParams):
    hyperparameter: str = param(
        "",
        "Hyperparameter on the x axis, e.g. optimizer.args.lr or data_fraction.",
        widget="hyperparameter",
        derive="varying_hyperparameters",
        default_from="first_hyperparameter",
    )
    quantity: str = param(
        "scores:validation_main_score",
        "Value of each run on the y axis.",
        widget="quantity",
        derive="quantities",
        default_from="endpoint_quantity",
    )
    at: str = _at_param()
    group_by: list[str] = param(
        ["source"],
        "One line per combination of these.",
        widget="group_by",
        label="lines by",
        derive="groupings",
    )
    spread: str = param(
        "std",
        "Error bars across runs.",
        choices=SPREAD_CHOICES,
        stage="draw",
        section="appearance",
    )
    categorical: bool = param(
        False,
        "Space hyperparameter values evenly, as categories.",
        stage="draw",
        section="appearance",
    )
    show_runs: bool = param(
        True,
        "Show each run as a faint point.",
        stage="draw",
        section="appearance",
        label="show runs",
    )
    multiplier: float = param(
        1.0,
        "Multiply x values, e.g. by the training-set size to turn data fractions into examples.",
        stage="draw",
        section="axes",
        label="x multiplier",
    )
    fit: str = param(
        "none",
        "Fit and draw y = c · x^b per line (scaling exponents).",
        choices=["none", "power_law"],
        stage="draw",
        section="appearance",
    )


def sweep_data(ctx: Context, p: SweepParams) -> pd.DataFrame:
    if not p.hyperparameter:
        raise ValueError("Choose a hyperparameter for the x axis.")
    frame = ctx.read(
        extract.endpoint_values,
        quantities=[p.quantity],
        scope=p.scope,
        at=p.at,
        **_run_filter(p),
    )
    column = "hp." + p.hyperparameter.removeprefix("hp:").removeprefix("hp.")
    frame = _restrict(frame, ctx, p, [column] + _needed_hp_columns(p.group_by))
    if column not in frame:
        return frame.iloc[0:0]
    return frame.rename(columns={column: "x"}).dropna(subset=["value"])


@register_plot(
    "sweep",
    params=SweepParams,
    data=sweep_data,
    title="Value against a hyperparameter",
    description="The mean across runs at each value of one hyperparameter, one line per group; covers search grids and data scaling.",
    category="Hyperparameters",
    requires={"varying_hyperparameters": 1},
    help=routine_help(
        "How a value changes with one hyperparameter: the mean across runs at each value, with error bars.",
        requires=[
            "A hyperparameter that varies across the selected runs: model-selection runs of one experiment, "
            "or final runs of several experiments that differ in it (for example data_fraction)."
        ],
        how_to=[
            "The x-axis list offers only hyperparameters that vary in the selected runs.",
            "Put a second hyperparameter under lines by to see interactions.",
            "For data scaling, use a log x scale, set x multiplier to the training-set size and fit a power law.",
        ],
        pitfalls=[
            "Hyperparameters you neither group nor filter by are averaged over.",
            "Final runs contain only the selected configurations; use model-selection runs to see the whole grid.",
        ],
    ),
    templates=lambda: [
        {
            "name": "Validation accuracy against learning rate",
            "data": {"experiments": example_sources(2)},
            "options": {
                "scope": "model_selection",
                "hyperparameter": "optimizer.args.lr",
                "quantity": "scores:validation_main_score",
                "group_by": ["source", "hp:hidden_units"],
                "xscale": "log",
            },
        },
        {
            "name": "Test accuracy against the amount of training data",
            "data": {"experiments": scaling_sources()},
            "options": {
                "hyperparameter": "data_fraction",
                "quantity": "scores:test_main_score",
                "group_by": ["hp:model"],
                "fit": "power_law",
                "xscale": "log",
                "xlabel": "fraction of training data",
            },
        },
    ],
)
def sweep(frame: pd.DataFrame, p: SweepParams, ctx: Context):
    figure, ax = new_figure(ctx)
    numeric = _hyperparameter_lines(ax, frame, p, ctx)
    apply_axes(
        ax,
        p,
        xlabel=readable("hp:" + p.hyperparameter),
        ylabel=ctx.quantity_label(p.quantity),
    )
    amounts = sorted(
        pd.to_numeric(frame.get("x", pd.Series(dtype=float)), errors="coerce").dropna().unique()
        * p.multiplier
    )
    if numeric and p.xscale == "log" and 1 < len(amounts) <= 10 and not p.xticks:
        from matplotlib.ticker import NullFormatter

        ax.set_xticks(amounts, [f"{value:g}" for value in amounts])
        ax.xaxis.set_minor_formatter(NullFormatter())
    finish_legend(figure, [ax], p)
    return figure


def _hyperparameter_lines(ax, frame: pd.DataFrame, p: SweepParams, ctx: Context) -> bool:
    """Mean ± spread of ``value`` against ``x``, one line per ``group_by`` combination; returns whether x is numeric."""
    lines = aggregate.group_label_columns(p.group_by)
    groups = _sorted_groups(frame, lines, _source_order(ctx)) if not frame.empty else []
    styles = series_styles(len(groups), ctx.style)
    numeric = (
        not p.categorical
        and pd.to_numeric(frame.get("x", pd.Series(dtype=float)), errors="coerce")
        .notna()
        .all()
    )
    categories = (
        list(dict.fromkeys(frame["x"].map(str)))
        if not frame.empty and not numeric
        else []
    )
    shown = _varying(frame, lines)
    for key, style in zip(groups, styles):
        subset = _select(frame, lines, key) if lines else frame
        x = (
            subset["x"].astype(float) * p.multiplier
            if numeric
            else subset["x"].map(str).map(categories.index)
        )
        subset = subset.assign(_x=x.to_numpy())
        summary = aggregate.summarize(subset, ["_x"], spread=p.spread).sort_values("_x")
        label = _label(dict(zip(lines, key)), shown)
        if p.show_runs:
            ax.scatter(
                subset["_x"],
                subset["value"],
                s=6,
                color=style["color"],
                alpha=0.35,
                linewidth=0,
            )
        ax.errorbar(
            summary["_x"],
            summary["mean"],
            yerr=summary["spread"],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            capsize=2,
            markersize=4,
            label=label,
        )
        if p.fit == "power_law" and numeric:
            _draw_power_law(
                ax,
                summary["_x"].to_numpy(float),
                summary["mean"].to_numpy(float),
                style["color"],
            )
    if categories:
        ax.set_xticks(range(len(categories)), categories)
    return bool(numeric)


def _draw_power_law(ax, x: np.ndarray, y: np.ndarray, color: str) -> None:
    """Least-squares fit of ``y = c * x**b`` in log-log space, drawn dotted."""
    keep = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 2:
        return
    slope, intercept = np.polyfit(np.log(x[keep]), np.log(y[keep]), 1)
    grid = np.geomspace(x[keep].min(), x[keep].max(), 50)
    ax.plot(
        grid,
        np.exp(intercept) * grid**slope,
        color=color,
        linestyle=":",
        linewidth=1.0,
        label="_fit",
    )
    ax.annotate(
        rf"$\propto x^{{{slope:.2f}}}$",
        (grid[-1], np.exp(intercept) * grid[-1] ** slope),
        textcoords="offset points",
        xytext=(3, 0),
        fontsize="x-small",
        color=color,
        va="center",
    )


# --------------------------------------------------------------------------- #
# Plot: two values against each other, with an optional Pareto frontier
# --------------------------------------------------------------------------- #


def parse_objectives(objectives: list[str]) -> dict[str, str]:
    """``["max:q1", "min:q2"]`` → ``{"q1": "max", "q2": "min"}``."""
    parsed: dict[str, str] = {}
    for item in objectives:
        direction, _, quantity = item.partition(":")
        if direction not in ("max", "min") or not quantity:
            raise ValueError(
                f"Objective '{item}' must look like max:<quantity> or min:<quantity>."
            )
        parsed[quantity] = direction
    if len(parsed) < 2:
        raise ValueError("A Pareto frontier needs at least two objectives.")
    return parsed


def _wide_values(frame: pd.DataFrame, quantities: list[str], keys=None) -> pd.DataFrame:
    """One row per run and one column per quantity."""
    keys = list(keys or extract.RUN_KEYS)
    if frame.empty:
        wide = pd.DataFrame(columns=keys)
    else:
        wide = (
            frame.drop_duplicates(keys + ["quantity"])
            .set_index(keys + ["quantity"])["value"]
            .unstack("quantity")
            .reset_index()
        )
        wide.columns.name = None
    for quantity in quantities:
        if quantity not in wide:
            wide[quantity] = np.nan
    return extract.normalize_keys(wide)


@dataclass
class PointSelection(SelectionParams):
    """Which points to show: runs or configuration means, and the frontier objectives."""

    at: str = _at_param()
    level: str = param(
        "run",
        "One point per run, or per configuration (the mean of its runs).",
        choices=["run", "config"],
        default_from="point_level",
    )
    objectives: list[str] = param(
        [],
        "Pareto objectives as max:<quantity> or min:<quantity> (empty: no frontier). "
        "A point is on the frontier when no other point is at least as good in every objective and better in one.",
        widget="objectives",
        derive="quantities",
    )
    front_by: list[str] = param(
        [],
        "One frontier per combination of these (empty: one frontier over all points).",
        widget="group_by",
        label="one frontier per",
        derive="groupings",
    )


def _points(
    ctx: Context, p: PointSelection, quantities: list[str], hp_columns: list[str]
) -> pd.DataFrame:
    """One row per run (or configuration) with a column per quantity and, given objectives, ``pareto_rank``."""
    objectives = parse_objectives(p.objectives) if p.objectives else {}
    if objectives:
        available = (
            {extract.quantity_split(q) for q in ctx.input_schema["quantities"]}
            if ctx.input_schema
            else {
                extract.quantity_split(q)
                for source in ctx.require_sources()
                for q in extract.list_quantities(source, p.scope)
            }
        )
        for quantity in objectives:
            extract.check_selection(
                extract.quantity_split(quantity), available, quantity, "A Pareto objective"
            )
    quantities = list(dict.fromkeys(list(objectives) + [q for q in quantities if q]))
    supplied = ctx.input_schema.get("kind") == "summary"
    if supplied:
        if p.level != "config":
            raise ValueError(
                "Imported configuration summaries have no single runs; choose one point per configuration."
            )
        from mlwiz.analysis.inputs import configuration_summaries

        wide = configuration_summaries(
            ctx.measurements, quantities, scope=p.scope, **_run_filter(p)
        )
    else:
        frame = ctx.read(
            extract.endpoint_values,
            quantities=quantities,
            scope=p.scope,
            at=p.at,
            **_run_filter(p),
        )
        wide = _wide_values(frame, quantities, ctx.observation_keys)
    columns = list(dict.fromkeys(hp_columns + _needed_hp_columns(p.front_by)))
    wide = _attach_hyperparameters(wide, ctx, p.scope, columns)
    wide = _restrict(wide, ctx, p, [])
    wide = wide.dropna(subset=quantities)
    if p.level == "config" and not wide.empty and not supplied:
        keys = list(
            dict.fromkeys(
                ["source", "outer_fold", "config"]
                + list(ctx.input_schema.get("coordinates", {}))
                + list(ctx.input_schema.get("groups", {}))
                + [c for c in wide.columns if c.startswith(extract.HP_PREFIX) or c == "is_winner"]
            )
        )
        grouped = wide.groupby(keys, dropna=False)
        means = grouped[quantities].mean()
        stds = grouped[quantities].std(ddof=0).add_suffix(" std")
        wide = means.join(stds).join(grouped.size().rename("n")).reset_index()
    if objectives:
        front_columns = aggregate.group_label_columns(p.front_by)
        wide["pareto_rank"] = np.nan
        if not wide.empty:
            groups = (
                [((), wide)]
                if not front_columns
                else wide.groupby(front_columns, dropna=False)
            )
            for _, subset in groups:
                wide.loc[subset.index, "pareto_rank"] = aggregate.pareto_rank(
                    subset, objectives
                )
    return wide


@dataclass
class ScatterParams(MarkParams, AxesParams, PointSelection):
    mark: str = param(
        "points",
        "Draw points, a connected curve or bars.",
        choices=["points", "line", "bar"],
        stage="draw",
        section="appearance",
    )
    uncertainty: str = param(
        "bars",
        "How the spread of configuration means is drawn.",
        choices=["bars", "band", "none"],
        stage="draw",
        section="appearance",
    )
    x_quantity: str = param(
        "derived:parameter_count",
        "Value on the x axis (empty: the first objective).",
        widget="quantity",
        label="x quantity",
        derive="quantities",
        default_from="size_quantity",
    )
    y_quantity: str = param(
        "scores:validation_main_score",
        "Value on the y axis (empty: the second objective).",
        widget="quantity",
        label="y quantity",
        derive="quantities",
        default_from="endpoint_quantity",
    )
    color_by: list[str] = param(
        ["source"],
        "One colour per combination of these.",
        widget="group_by",
        label="colour by",
        derive="groupings",
    )
    error_bars: bool = param(
        True,
        "With one point per configuration, draw the spread of its runs.",
        stage="draw",
        section="appearance",
        label="error bars",
    )
    mean_overlay: bool = param(
        False,
        "Overlay the mean and sample SD of each colour.",
        stage="draw",
        section="appearance",
        label="mean and SD",
    )
    relative: bool = param(
        False,
        "Show both axes as % of the configuration MLWiz selected (model-selection runs).",
        stage="draw",
        section="axes",
        label="% of selected",
    )
    mark_selected: bool = param(
        True,
        "Mark the configuration MLWiz selected with a star (model-selection runs).",
        stage="draw",
        section="appearance",
        label="mark selected",
    )
    show_dominated: bool = param(
        True,
        "With objectives, also draw the points off the frontier, faded.",
        stage="draw",
        section="appearance",
        label="show dominated",
    )
    connector: str = param(
        "step",
        "How frontier points are joined when the axes are the two objectives.",
        choices=["step", "line", "none"],
        stage="draw",
        section="appearance",
        label="frontier line",
    )
    frontier_color: str = param(
        "auto",
        "Colour of the frontier line and points (auto: black line, series colours).",
        stage="draw",
        section="appearance",
        label="frontier colour",
    )
    dominated_color: str = param(
        "auto",
        "Colour of points off the frontier (auto: their series colour).",
        stage="draw",
        section="appearance",
        label="dominated colour",
    )
    annotate: bool = param(
        False,
        "Label frontier points with their configuration number.",
        stage="draw",
        section="appearance",
    )


def _scatter_axes(p: ScatterParams) -> tuple[str, str]:
    names = list(parse_objectives(p.objectives)) if p.objectives else []
    x = p.x_quantity or (names[0] if names else "")
    y = p.y_quantity or (names[1] if len(names) > 1 else "")
    if not x or not y:
        raise ValueError("Choose the x and y quantities.")
    return x, y


def scatter_data(ctx: Context, p: ScatterParams) -> pd.DataFrame:
    x, y = _scatter_axes(p)
    wide = _points(ctx, p, [x, y], _needed_hp_columns(p.color_by))
    if wide.empty:
        return wide
    wide = wide.assign(x=wide[x], y=wide[y])
    if f"{x} std" in wide:
        wide = wide.assign(x_std=wide[f"{x} std"], y_std=wide[f"{y} std"])
    return wide


def _relative_to_selected(
    frame: pd.DataFrame, columns: list[str], ctx: Context
) -> pd.DataFrame:
    """Express ``columns`` as % of the selected configuration, per experiment and outer fold."""
    if "is_winner" not in frame:
        ctx.warn("'% of selected' needs model-selection runs.")
        return frame
    frame = frame.copy()
    frame[columns] = frame[columns].astype(float)
    for _, group in frame.groupby(["source", "outer_fold"], dropna=False):
        winner = group[group["is_winner"].fillna(False).astype(bool)]
        if winner.empty:
            ctx.warn(
                f"No selected configuration in {_group_text('source', group['source'].iloc[0])}; values left absolute."
            )
            continue
        if "config" in winner and winner["config"].nunique(dropna=False) != 1:
            raise ValueError(
                "Relative axes need exactly one selected configuration per experiment and outer fold."
            )
        for column in columns:
            reference = winner[column].mean()
            if reference:
                frame.loc[group.index, column] = 100.0 * group[column] / reference
    return frame


@register_plot(
    "scatter",
    params=ScatterParams,
    data=scatter_data,
    title="Scatter and Pareto frontier",
    description="Two values of each run or configuration against each other, for example accuracy against parameters, with an optional Pareto frontier.",
    category="Trade-offs",
    layout=[("data", "Points"), "runs", "axes", "appearance"],
    help=routine_help(
        "Two values of each run (or each configuration's mean) against each other, optionally with the points no other point beats.",
        requires=["Two quantities of the same runs, for example a score and a logged parameter count."],
        how_to=[
            "Choose the x and y quantities; histories are read at the epoch under read histories at.",
            "Add objectives (max: or min: a quantity) to draw the Pareto frontier; empty x or y use the first two objectives.",
            "Model-selection runs with one point per configuration show the whole search; the star marks the selected configuration.",
            "Use one frontier per outer_fold to reproduce the selection MLWiz performs in each fold.",
        ],
        pitfalls=[
            "With more than two objectives, frontier points can look dominated in two dimensions.",
            "Test scores of model-selection runs do not exist in MLWiz; use validation objectives there.",
        ],
    ),
    templates=lambda: [
        {
            "name": "Test accuracy against parameters",
            "data": {"experiments": example_sources(3)},
            "options": {
                "x_quantity": "scores:test_Parameters",
                "y_quantity": "scores:test_main_score",
                "xscale": "log",
            },
        },
        {
            "name": "Accuracy and size: frontier of the search",
            "data": {"experiments": example_sources(2)},
            "options": {
                "scope": "model_selection",
                "level": "config",
                "x_quantity": "",
                "y_quantity": "",
                "objectives": [
                    "min:scores:validation_Parameters",
                    "max:scores:validation_main_score",
                ],
                "front_by": ["source"],
                "xscale": "log",
            },
        },
    ],
)
def scatter(frame: pd.DataFrame, p: ScatterParams, ctx: Context):
    from mlwiz.analysis.marks import draw_points

    figure, ax = new_figure(ctx)
    x, y = _scatter_axes(p)
    objectives = parse_objectives(p.objectives) if p.objectives else {}
    data = frame
    if p.relative and not data.empty:
        data = _relative_to_selected(data, ["x", "y"], ctx)
    colors = aggregate.group_label_columns(p.color_by)
    groups = _sorted_groups(data, colors, _source_order(ctx)) if not data.empty else []
    styles = series_styles(len(groups), ctx.style, lines=False)
    shown = _varying(data, colors)
    error_bars = p.level == "config" and p.error_bars and not p.relative
    for key, style in zip(groups, styles):
        subset = _select(data, colors, key) if colors else data
        label = _label(dict(zip(colors, key)), shown)
        points = subset
        if objectives:
            points = subset[subset["pareto_rank"] == 1]
            others = subset[subset["pareto_rank"] != 1]
            if p.show_dominated and not others.empty:
                ax.scatter(
                    others["y"] if p.horizontal else others["x"],
                    others["x"] if p.horizontal else others["y"],
                    s=10,
                    color=style["color"] if p.dominated_color == "auto" else p.dominated_color,
                    marker=style["marker"],
                    alpha=0.3,
                    linewidth=0,
                    label="_dominated",
                )
            if p.frontier_color != "auto":
                style = {**style, "color": p.frontier_color}
        if not draw_points(ax, points, p, style, label, error_bars=error_bars):
            continue
        if p.annotate and objectives and "config" in points:
            for _, row in points.iterrows():
                if pd.notna(row["config"]):
                    ax.annotate(
                        f"c{int(row['config'])}",
                        (row["x"], row["y"]),
                        textcoords="offset points",
                        xytext=(3, 3),
                        fontsize="x-small",
                    )
        if p.mean_overlay and not subset.empty:
            if ctx.input_schema.get("kind") == "summary":
                raise ValueError("A mean overlay needs single observations, not imported summaries.")
            sx = aggregate.summarize(subset.rename(columns={"x": "value"}), [], spread="sample_std").iloc[0]
            sy = aggregate.summarize(subset.rename(columns={"y": "value"}), [], spread="sample_std").iloc[0]
            xmean, ymean = sx["mean"], sy["mean"]
            if p.value_floor is not None:
                ymean = max(ymean, p.value_floor)
            ax.errorbar(
                [ymean if p.horizontal else xmean],
                [xmean if p.horizontal else ymean],
                xerr=[sy["spread"] if p.horizontal else sx["spread"]],
                yerr=[sx["spread"] if p.horizontal else sy["spread"]],
                color=style["color"],
                fmt="o",
                markersize=5,
                capsize=2,
                label="_mean",
            )
    if objectives and p.connector != "none" and set(objectives) == {x, y} and not data.empty:
        front_columns = aggregate.group_label_columns(p.front_by)
        fronts = [((), data)] if not front_columns else data.groupby(front_columns, dropna=False)
        for index, (_, subset) in enumerate(fronts):
            front = subset[subset["pareto_rank"] == 1].sort_values("x")
            if len(front) < 2:
                continue
            kwargs = {}
            if p.connector == "step":
                kwargs["where"] = "post" if (objectives[x] == "min") == (objectives[y] == "max") else "pre"
            (ax.step if p.connector == "step" else ax.plot)(
                front["y"] if p.horizontal else front["x"],
                front["x"] if p.horizontal else front["y"],
                color="black" if p.frontier_color == "auto" else p.frontier_color,
                linewidth=0.8,
                linestyle="--" if p.connector == "step" else "-",
                zorder=2,
                label="Pareto frontier" if index == 0 else "_frontier",
                **kwargs,
            )
    if p.mark_selected and p.scope == extract.MODEL_SELECTION and "is_winner" in data:
        selected = data[data["is_winner"].fillna(False).astype(bool)]
        if not selected.empty:
            ax.scatter(
                selected["y"] if p.horizontal else selected["x"],
                selected["x"] if p.horizontal else selected["y"],
                marker="*",
                s=80,
                color="#E69F00",
                edgecolor="white",
                linewidth=0.4,
                zorder=5,
                label="Selected configuration",
            )
    if p.relative:
        ax.axvline(100, color="0.5", linewidth=0.7, linestyle=":", zorder=1)
        ax.axhline(100, color="0.5", linewidth=0.7, linestyle=":", zorder=1)
    suffix = " (% of selected)" if p.relative else ""
    xlabel, ylabel = ctx.quantity_label(x) + suffix, ctx.quantity_label(y) + suffix
    if p.horizontal:
        xlabel, ylabel = ylabel, xlabel
    apply_axes(ax, p, xlabel=xlabel, ylabel=ylabel)
    finish_legend(figure, [ax], p)
    return figure


# --------------------------------------------------------------------------- #
# Table: Pareto front
# --------------------------------------------------------------------------- #


@dataclass
class ParetoSelection(PointSelection):
    scope: str = param(
        "model_selection",
        "Final runs of risk assessment or model-selection runs.",
        choices=SCOPE_CHOICES,
        label="runs",
    )
    level: str = param(
        "config",
        "One point per configuration (the mean of its runs) or per run.",
        choices=["config", "run"],
    )
    objectives: list[str] = param(
        [],
        "Objectives as max:<quantity> or min:<quantity>; a point is on the frontier when no other point is at least as good in every objective and better in one.",
        widget="objectives",
        derive="quantities",
        default_from="objectives",
    )


@dataclass
class ParetoTableParams(ParetoSelection):
    only_front: bool = param(
        True,
        "Only list frontier points (otherwise every point, sorted by front).",
        stage="draw",
        label="frontier only",
    )
    varying_only: bool = param(
        True, "Only show hyperparameters that vary.", stage="draw", label="varying only"
    )
    decimals: int = param(3, "Decimals.", stage="draw")


def pareto_table_data(ctx: Context, p: ParetoTableParams) -> pd.DataFrame:
    runs = ctx.read(extract.runs_table, scope=p.scope)
    hp_columns = [c for c in runs.columns if c.startswith(extract.HP_PREFIX)]
    parse_objectives(p.objectives)
    return _points(ctx, p, [], hp_columns)


@register_table(
    "pareto_front",
    params=ParetoTableParams,
    data=pareto_table_data,
    title="Pareto front table",
    description="The configurations on the Pareto frontier of the chosen objectives, with their hyperparameters and objective values.",
    category="Model selection",
    requires={"model_selection": True},
    layout=[("data", "Objectives"), "runs"],
    help=routine_help(
        "Lists the frontier of the Pareto frontier plot, so the selected trade-offs can be reported or rerun.",
        requires=["The objective quantities for every run."],
        how_to=[
            "Use the same objectives as the Pareto frontier plot; switching between the two keeps them."
        ],
    ),
    templates=lambda: [
        {
            "name": "Frontier configurations",
            "data": {"experiments": example_sources(2)[1:]},
            "options": {
                "objectives": [
                    "max:scores:validation_main_score",
                    "min:scores:validation_Parameters",
                ],
                "front_by": ["outer_fold"],
            },
        }
    ],
)
def pareto_front(frame: pd.DataFrame, p: ParetoTableParams, ctx: Context):
    if frame.empty:
        return pd.DataFrame()
    objectives = parse_objectives(p.objectives)
    rows = frame if not p.only_front else frame[frame["pareto_rank"] == 1]
    first = next(iter(objectives))
    rows = rows.sort_values(
        ["source", "pareto_rank", first],
        ascending=[True, True, objectives[first] == "min"],
    )
    hp_columns = (
        extract.varying_hyperparameters(frame)
        if p.varying_only
        else [c for c in frame if c.startswith(extract.HP_PREFIX)]
    )
    table = pd.DataFrame({"source": rows["source"].astype(str)})
    for column in ("outer_fold", "config", "run"):
        if column in rows and rows[column].notna().any():
            table["fold" if column == "outer_fold" else column] = rows[column].map(
                lambda v: "–" if pd.isna(v) else str(int(v))
            )
    for column in hp_columns:
        table[column[len(extract.HP_PREFIX) :]] = rows[column].map(str)
    for quantity, direction in objectives.items():
        spread = rows.get(f"{quantity} std")
        table[f"{readable(quantity)} ({direction})"] = [
            _format(
                mean,
                None if spread is None else spread.loc[index],
                p.decimals,
                spread is not None,
            )
            for index, mean in rows[quantity].items()
        ]
    if not p.only_front:
        table["front"] = rows["pareto_rank"].map(
            lambda v: "–" if pd.isna(v) else str(int(v))
        )
    table = table.reset_index(drop=True)
    flags = (rows["pareto_rank"] == 1).to_numpy()
    return mark_bold(
        table,
        [(i, "source") for i, flag in enumerate(flags) if flag and not p.only_front],
    )


# --------------------------------------------------------------------------- #
# Plot: heatmap over two hyperparameters
# --------------------------------------------------------------------------- #


@dataclass
class HeatmapParams(AxesParams, SelectionParams):
    x_hyperparameter: str = param(
        "",
        "Hyperparameter on the x axis.",
        widget="hyperparameter",
        label="x hyperparameter",
        derive="varying_hyperparameters",
        default_from="first_numeric_hyperparameter",
    )
    y_hyperparameter: str = param(
        "",
        "Hyperparameter on the y axis.",
        widget="hyperparameter",
        label="y hyperparameter",
        derive="varying_hyperparameters",
        default_from="second_numeric_hyperparameter",
    )
    quantity: str = param(
        "scores:validation_main_score",
        "Value averaged in each cell.",
        widget="quantity",
        derive="quantities",
        default_from="selection_score",
    )
    at: str = _at_param()
    colormap: str = param(
        "cividis",
        "Colour map (cividis and viridis are colour-blind safe).",
        choices=["cividis", "viridis", "magma", "Greys"],
        stage="draw",
        section="appearance",
    )
    annotate: bool = param(
        True, "Write the mean in each cell.", stage="draw", section="appearance"
    )
    decimals: int = param(
        2, "Decimals in annotations.", stage="draw", section="appearance"
    )


def heatmap_data(ctx: Context, p: HeatmapParams) -> pd.DataFrame:
    if not p.x_hyperparameter or not p.y_hyperparameter:
        raise ValueError("Choose two hyperparameters.")
    frame = ctx.read(
        extract.endpoint_values,
        quantities=[p.quantity],
        scope=p.scope,
        at=p.at,
        **_run_filter(p),
    )
    x_column = "hp." + p.x_hyperparameter.removeprefix("hp:").removeprefix("hp.")
    y_column = "hp." + p.y_hyperparameter.removeprefix("hp:").removeprefix("hp.")
    frame = _restrict(frame, ctx, p, [x_column, y_column])
    if x_column not in frame or y_column not in frame:
        return frame.iloc[0:0]
    return frame.rename(columns={x_column: "x", y_column: "y"}).dropna(subset=["value"])


@register_plot(
    "heatmap",
    params=HeatmapParams,
    data=heatmap_data,
    title="Hyperparameter heatmap",
    description="Mean value for every combination of two hyperparameters.",
    category="Hyperparameters",
    requires={"varying_hyperparameters": 2},
    help=routine_help(
        "The search grid at a glance: one cell per combination of two hyperparameters, coloured by the mean value.",
        requires=[
            "Two hyperparameters that vary across the selected runs, typically model-selection runs."
        ],
        how_to=[
            "Select model-selection runs; both axis lists only offer varying hyperparameters.",
            "Filter other hyperparameters under Runs, otherwise each cell averages over them.",
        ],
    ),
    templates=lambda: [
        {
            "name": "Validation accuracy over the search grid",
            "data": {"experiments": example_sources(2)[1:]},
            "options": {
                "scope": "model_selection",
                "x_hyperparameter": "optimizer.args.lr",
                "y_hyperparameter": "hidden_units",
                "quantity": "scores:validation_main_score",
                "legend": "none",
            },
        }
    ],
)
def heatmap(frame: pd.DataFrame, p: HeatmapParams, ctx: Context):
    figure, ax = new_figure(ctx)
    if frame.empty:
        apply_axes(ax, p)
        return figure
    table = frame.assign(x=frame["x"].map(str), y=frame["y"].map(str)).pivot_table(
        index="y", columns="x", values="value", aggfunc="mean"
    )
    for axis in (0, 1):
        labels = table.axes[axis]
        numeric = pd.to_numeric(pd.Series(labels), errors="coerce")
        if numeric.notna().all():
            order = list(labels[np.argsort(numeric.to_numpy())])
            table = table.reindex(order, axis=axis)
    image = ax.imshow(table.to_numpy(), cmap=p.colormap, aspect="auto", origin="lower")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.grid(False)
    if p.annotate:
        low, high = np.nanmin(table.to_numpy()), np.nanmax(table.to_numpy())
        for (row, column), value in np.ndenumerate(table.to_numpy()):
            if np.isfinite(value):
                light = (value - low) / (high - low or 1) < 0.5
                ax.text(
                    column,
                    row,
                    f"{value:.{p.decimals}f}",
                    ha="center",
                    va="center",
                    fontsize="small",
                    color="white" if light else "black",
                )
    figure.colorbar(image, ax=ax, label=ctx.quantity_label(p.quantity))
    apply_axes(
        ax,
        p,
        xlabel=p.x_hyperparameter.rsplit(".", 1)[-1],
        ylabel=p.y_hyperparameter.rsplit(".", 1)[-1],
    )
    return figure


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #


NUMBER_FORMATS = ["plain", "auto", "thousands", "millions"]
_SCALES = {"thousands": (1e3, "k"), "millions": (1e6, "M")}


def _number_scale(mean: float, number: str) -> tuple[float, str]:
    if number == "auto":
        magnitude = abs(mean)
        number = (
            "millions"
            if magnitude >= 1e6
            else "thousands"
            if magnitude >= 1e4
            else "plain"
        )
    return _SCALES.get(number, (1.0, ""))


def _format(
    mean: float,
    spread: Optional[float],
    decimals: int,
    show_spread: bool,
    style: str = "±",
    number: str = "plain",
) -> str:
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "–"
    scale, suffix = _number_scale(float(mean), number)
    text = f"{mean / scale:.{decimals}f}{suffix}"
    if (
        show_spread
        and spread is not None
        and not (isinstance(spread, float) and math.isnan(spread))
    ):
        value = f"{spread / scale:.{decimals}f}{suffix}"
        text += f" ({value})" if style == "()" else f" ± {value}"
    return text


@dataclass
class SummaryParams:
    quantities: list[str] = param(
        ["scores:test_main_score"],
        "One column per quantity: any value of the runs, or assessment:<split>_<metric> for the stored risk-assessment mean.",
        widget="quantities",
        derive="quantities",
        default_from="summary_quantities",
    )
    rows_by: list[str] = param(
        ["source"],
        "One row per combination of these.",
        widget="group_by",
        label="rows by",
        derive="groupings",
    )
    scope: str = param(
        "final_runs",
        "Runs to summarize for non-assessment columns.",
        choices=SCOPE_CHOICES,
        label="runs",
    )
    at: str = _at_param()
    spread: str = param(
        "std", "Spread across runs.", choices=SPREAD_CHOICES, stage="draw"
    )
    decimals: int = param(2, "Decimals.", stage="draw")
    column_labels: dict = param(
        {}, "Display name per quantity id.", stage="draw", label="column labels"
    )
    highlight: dict = param(
        {}, "Bold the best row per column: quantity id → 'max' or 'min'.", stage="draw"
    )
    transpose: bool = param(
        False, "Quantities as rows, groups as columns.", stage="draw"
    )
    label_split: str = param(
        "",
        "Split source labels at this text into a row and a column, e.g. ' / ' makes 'Dilbert / SOAP' row Dilbert, column SOAP.",
        stage="draw",
        label="split labels at",
    )
    spread_format: str = param(
        "±",
        "Show the spread as 'mean ± spread' or 'mean (spread)'.",
        choices=["±", "()"],
        stage="draw",
        label="spread format",
    )
    number_format: str = param(
        "plain",
        "Write large numbers as they are, or scaled with a k / M suffix (auto picks per cell).",
        choices=NUMBER_FORMATS,
        stage="draw",
        label="number format",
    )


def _assessment_points(ctx: Context, quantity: str) -> pd.DataFrame:
    name = quantity.split(":", 1)[1]
    split, _, metric = name.partition("_")
    frame = ctx.read(extract.assessment_results)
    frame = frame[(frame["split"] == split) & (frame["metric"] == metric)]
    return frame.rename(columns={"avg": "value"})[["source", "value", "std", "ci"]]


def summary_data(ctx: Context, p: SummaryParams) -> pd.DataFrame:
    if ctx.input_schema.get("kind") == "summary":
        frame = pd.concat(
            [table.frame for table in ctx.measurements], ignore_index=True
        )
        frame = frame[
            frame.scope.eq(p.scope) & frame.quantity.isin(p.quantities)
        ].copy()
        rows = aggregate.group_label_columns(p.rows_by)
        if frame.duplicated(rows + ["quantity"]).any():
            raise ValueError(
                "Choose rows_by that identify each stored summary; summaries cannot be averaged again."
            )
        frame["value"] = frame["mean"]
        frame["stored_spread"] = frame["spread_value"]
        return frame

    rows_by = aggregate.group_label_columns(p.rows_by)
    frames = []
    run_quantities = [q for q in p.quantities if not q.startswith("assessment:")]
    if run_quantities:
        values = ctx.read(
            extract.endpoint_values, quantities=run_quantities, scope=p.scope, at=p.at
        )
        hp = _needed_hp_columns(p.rows_by)
        if hp:
            values = _attach_hyperparameters(values, ctx, p.scope, hp)
        values = values.dropna(subset=["value"])
        if not values.empty:
            frames.append(
                values[rows_by + ["quantity", "value"]].assign(stored_spread=np.nan)
            )
    for quantity in (q for q in p.quantities if q.startswith("assessment:")):
        if rows_by != ["source"]:
            ctx.warn("assessment:* columns can only be grouped by source.")
            continue
        points = _assessment_points(ctx, quantity)
        frames.append(
            points.assign(quantity=quantity).rename(columns={"std": "stored_spread"})[
                ["source", "quantity", "value", "stored_spread"]
            ]
        )
    if not frames:
        return pd.DataFrame(columns=rows_by + ["quantity", "value", "stored_spread"])
    return pd.concat(frames, ignore_index=True)


def _distinct_labels(quantities: list[str], labels: dict) -> dict:
    """Column label per quantity, adding what differs when several quantities share one.

    Cells are stored by label, so without this one column would replace another.
    """
    chosen = {q: labels.get(q, readable(q)) for q in dict.fromkeys(quantities)}

    def shared() -> set:
        counts = Counter(chosen.values())
        return {q for q, label in chosen.items() if counts[label] > 1}

    for q in shared():
        chosen[q] = f"{chosen[q]} ({q.partition(':')[0]})"
    for q in shared():
        chosen[q] = f"{labels.get(q, readable(q))} ({q})"
    return chosen


def _pivot_summary(records: list[dict], means: dict, p: SummaryParams) -> pd.DataFrame:
    """Lay out ``row<split>column`` source labels as a row × column table."""
    rows: dict[str, dict] = {}
    row_means: dict[tuple[str, str], tuple[str, float]] = {}
    labels = {q: p.column_labels.get(q, readable(q)) for q in p.quantities}
    for index, record in enumerate(records):
        row, _, column = record[""].partition(p.label_split)
        entry = rows.setdefault(row.strip(), {"": row.strip()})
        for quantity in p.quantities:
            header = (
                column.strip()
                if len(p.quantities) == 1
                else f"{column.strip()} {labels[quantity]}".strip()
            )
            entry[header] = record[labels[quantity]]
            if (index, quantity) in means:
                row_means[(row.strip(), header)] = (quantity, means[(index, quantity)])
    table = pd.DataFrame(list(rows.values())).fillna("–")
    bold = []
    for row_index, row in enumerate(rows):
        for quantity, direction in p.highlight.items():
            candidates = {
                header: value
                for (r, header), (q, value) in row_means.items()
                if r == row and q == quantity
            }
            if candidates and direction in ("max", "min"):
                best = (max if direction == "max" else min)(candidates.values())
                bold += [
                    (row_index, header)
                    for header, value in candidates.items()
                    if value == best
                ]
    return mark_bold(table, bold)


@register_table(
    "summary",
    params=SummaryParams,
    data=summary_data,
    title="Summary table",
    description="Mean ± spread of several values per experiment (or hyperparameter), with the best entry of each column in bold.",
    category="Tables",
    help=routine_help(
        "The results table of a paper: one row per experiment (or hyperparameter value), one column per quantity.",
        requires=[
            "Final runs, or a finished risk assessment for assessment:* columns."
        ],
        how_to=[
            "Add the columns; assessment:* columns reuse the mean and std MLWiz stored over outer folds.",
            'Bold the best row per column with \'highlight\', e.g. {"scores:test_main_score": "max"}.',
            "Name sources 'Row / Column' and set 'split labels at' to ' / ' for a model × dataset grid.",
        ],
        pitfalls=[
            "Choose the spread on purpose: std (population), sample_std (ddof=1), sem or ci95 give different numbers."
        ],
    ),
    templates=lambda: [
        {
            "name": "Test accuracy and size at the best epoch",
            "data": {"experiments": example_sources(3)},
            "options": {
                "quantities": [
                    "scores:test_main_score",
                    "scores:test_Parameters",
                    "width:total_width",
                ],
                "column_labels": {
                    "scores:test_main_score": "Test acc. (%)",
                    "scores:test_Parameters": "Parameters",
                    "width:total_width": "Total width",
                },
                "highlight": {
                    "scores:test_main_score": "max",
                    "scores:test_Parameters": "min",
                },
                "number_format": "auto",
                "decimals": 1,
            },
        }
    ],
)
def summary(frame: pd.DataFrame, p: SummaryParams, ctx: Context):
    if (
        ctx.input_schema.get("kind") == "summary"
        and p.spread not in ("none","stored")
        and not frame.spread_type.eq(p.spread).all()
    ):
        raise ValueError(
            "Requested spread differs from the stored summary's spread_type."
        )
    if ctx.input_schema:
        labels = {q: ctx.quantity_label(q) for q in p.quantities}
        p = replace(p, column_labels={**labels, **p.column_labels})
    p = replace(
        p,
        column_labels={**p.column_labels, **_distinct_labels(p.quantities, p.column_labels)},
    )
    rows_by = aggregate.group_label_columns(p.rows_by)
    groups = (
        _sorted_groups(frame, rows_by, _source_order(ctx)) if not frame.empty else []
    )
    records, means = [], {}
    for key in groups:
        subset = _select(frame, rows_by, key)
        record = {"": _label(dict(zip(rows_by, key)), rows_by)}
        for quantity in p.quantities:
            values = subset[subset["quantity"] == quantity]
            column = p.column_labels.get(quantity, readable(quantity))
            if values.empty:
                record[column] = "–"
                continue
            if values["stored_spread"].notna().any():
                mean, spread = (
                    float(values["value"].iloc[0]),
                    float(values["stored_spread"].iloc[0]),
                )
            else:
                stats_row = aggregate.summarize(values, [], spread=p.spread).iloc[0]
                mean, spread = stats_row["mean"], stats_row["spread"]
            means[(len(records), quantity)] = mean
            record[column] = _format(
                mean,
                spread,
                p.decimals,
                p.spread != "none"
                and (len(values) > 1 or values["stored_spread"].notna().any()),
                p.spread_format,
                p.number_format,
            )
        records.append(record)
    if p.label_split:
        if rows_by != ["source"]:
            ctx.warn("Splitting labels needs rows by source only.")
        else:
            return _pivot_summary(records, means, p)
    table = pd.DataFrame(records)
    bold = []
    for quantity, direction in p.highlight.items():
        candidates = {row: value for (row, q), value in means.items() if q == quantity}
        if candidates and direction in ("max", "min"):
            best = (max if direction == "max" else min)(candidates.values())
            column = p.column_labels.get(quantity, readable(quantity))
            bold += [
                (row, column) for row, value in candidates.items() if value == best
            ]
    if p.transpose and not table.empty:
        transposed = table.set_index("").T.reset_index().rename(columns={"index": ""})
        positions = {name: i for i, name in enumerate(transposed[""])}
        columns = list(table[""])
        bold = [(positions[column], columns[row]) for row, column in bold]
        table = transposed
    return mark_bold(table, bold)


@dataclass
class RankingParams:
    metric: str = param(
        "avg_validation_score",
        "config_results.json key to rank by (e.g. avg_validation_main_score).",
        derive="config_metrics",
        default_from="config_metric",
    )
    direction: str = param("max", "Higher or lower is better.", choices=["max", "min"])
    extra_metrics: list[str] = param(
        ["std_validation_score"],
        "Additional config_results.json keys to show.",
        label="extra columns",
        widget="quantities",
        derive="config_metrics",
    )
    outer_folds: list[int] = param(
        [], "Outer folds (empty: all).", label="outer folds", derive="outer_folds"
    )
    top: int = param(10, "Rows to keep per experiment and fold (0: all).", stage="draw")
    varying_only: bool = param(
        True, "Only show hyperparameters that vary.", stage="draw", label="varying only"
    )
    decimals: int = param(3, "Decimals.", stage="draw")


def ranking_data(ctx: Context, p: RankingParams) -> pd.DataFrame:
    frame = ctx.read(extract.configuration_results, outer_folds=p.outer_folds or None)
    available = {
        extract.name_split(column.partition("_")[2]) for column in frame.columns
    }
    extract.check_selection(
        extract.name_split(p.metric.partition("_")[2]),
        available,
        p.metric,
        "Ranking configurations",
    )
    return frame


@register_table(
    "configuration_ranking",
    params=RankingParams,
    data=ranking_data,
    title="Configuration ranking",
    description="Model-selection configurations ranked by a validation statistic, with their varying hyperparameters; the selected configuration is in bold.",
    category="Model selection",
    requires={"model_selection": True},
    help=routine_help(
        "The model-selection leaderboard of each outer fold, read from config_results.json.",
        requires=["Finished model-selection configurations (config_results.json)."],
        how_to=[
            "The metric list holds the statistics MLWiz stored (avg_/std_/ci_ per split and metric).",
            "Bold marks the configuration MLWiz selected.",
        ],
    ),
    templates=lambda: [
        {
            "name": "Model-selection ranking",
            "data": {"experiments": example_sources(2)[1:]},
            "options": {"metric": "avg_validation_score", "outer_folds": [1]},
        }
    ],
)
def configuration_ranking(frame: pd.DataFrame, p: RankingParams, ctx: Context):
    if frame.empty or p.metric not in frame:
        return pd.DataFrame()
    ranked = frame.sort_values(
        ["source", "outer_fold", p.metric], ascending=[True, True, p.direction == "min"]
    )
    if p.top > 0:
        ranked = ranked.groupby(["source", "outer_fold"], sort=False).head(p.top)
    hp_columns = (
        extract.varying_hyperparameters(frame)
        if p.varying_only
        else [c for c in frame if c.startswith(extract.HP_PREFIX)]
    )
    columns = (
        ["source", "outer_fold", "config"]
        + hp_columns
        + [p.metric]
        + [m for m in p.extra_metrics if m in frame and m != p.metric]
    )
    table = ranked[columns].copy()
    for column in [p.metric] + p.extra_metrics:
        if column in table:
            table[column] = table[column].map(
                lambda v: "–" if pd.isna(v) else f"{v:.{p.decimals}f}"
            )
    table = table.rename(
        columns={c: c[len(extract.HP_PREFIX) :] for c in hp_columns}
        | {"outer_fold": "fold"}
    )
    table = table.reset_index(drop=True).astype(str)
    winners = ranked["is_winner"].fillna(False).astype(bool).to_numpy()
    return mark_bold(table, [(i, "config") for i, flag in enumerate(winners) if flag])


@dataclass
class SignificanceParams:
    metric: str = param(
        "main_score",
        "Result metric, e.g. main_score or MulticlassAccuracy_score.",
        derive="result_metrics",
        default_from="main_metric",
    )
    split: str = param(
        "test",
        "Data split.",
        choices=["training", "validation", "test"],
        derive="splits",
        default_from="test_split",
    )
    confidence: float = param(0.95, "Confidence level.")
    decimals: int = param(2, "Decimals.", stage="draw")


def significance_samples(
    ctx: Context, source: extract.Source, split: str, metric: str
) -> tuple[np.ndarray, str]:
    """Samples used for testing, following ``mlwiz.evaluation.util.statistical_significance``.

    With several outer folds, one sample per fold (its mean); with a single
    outer fold, one sample per final run.
    """
    folds = extract.list_outer_folds(source.path)
    if len(folds) > 1:
        frame = extract.outer_fold_results(source)
        values = frame[(frame["split"] == split) & (frame["metric"] == metric)]["avg"]
        return values.to_numpy(float), "outer_fold_means"
    frame = extract.endpoint_values(source, [f"result:{split}_{metric}"])
    return frame["value"].dropna().to_numpy(float), "final_runs"


def significance_data(ctx: Context, p: SignificanceParams) -> pd.DataFrame:
    from scipy import stats

    sources = ctx.require_sources(2)
    reference = sources[0]
    ref_samples, ref_origin = significance_samples(ctx, reference, p.split, p.metric)
    z = float(stats.norm.ppf(0.5 + p.confidence / 2))
    rows = []
    for source in sources:
        samples, origin = significance_samples(ctx, source, p.split, p.metric)
        if len(samples) == 0:
            ctx.warn(f"No {p.split} {p.metric} samples for {source.label}.")
            continue
        p_value = None
        if source is not reference and len(ref_samples) and len(samples):
            result = stats.ttest_ind(ref_samples, samples, equal_var=False)
            p_value = 1.0 if math.isnan(result.pvalue) else float(result.pvalue)
        std = float(samples.std())
        rows.append(
            {
                "source": source.label,
                "samples": len(samples),
                "sample_origin": origin,
                "mean": float(samples.mean()),
                "std": std,
                "ci": z * std / math.sqrt(len(samples)),
                "p_value": p_value,
                "significant": None if p_value is None else p_value < 1 - p.confidence,
            }
        )
    return pd.DataFrame(rows)


@register_table(
    "significance",
    params=SignificanceParams,
    data=significance_data,
    title="Statistical significance",
    description="Welch t-test of the first experiment against each other one, on outer-fold means (or final runs when there is a single outer fold).",
    category="Final performance",
    requires={"sources": 2},
    help=routine_help(
        "Whether the differences between experiments are statistically significant, following mlwiz.evaluation.util.statistical_significance.",
        requires=["Two or more experiments with final runs."],
        how_to=[
            "Put the reference experiment first.",
            "With several outer folds, the samples are the fold means; with one, the final runs.",
        ],
        pitfalls=[
            "Few outer folds give low power; a non-significant result is not evidence of equal performance."
        ],
    ),
    templates=lambda: [
        {
            "name": "Adaptive vs fixed MLP",
            "data": {"experiments": [example_sources(2)[1], example_sources(1)[0]]},
            "options": {"metric": "main_score", "split": "test"},
        }
    ],
)
def significance(frame: pd.DataFrame, p: SignificanceParams, ctx: Context):
    if frame.empty:
        return frame
    records = []
    for row in frame.itertuples(index=False):
        records.append(
            {
                "": row.source,
                "mean ± std": _format(row.mean, row.std, p.decimals, True),
                f"{int(p.confidence * 100)}% CI": f"± {row.ci:.{p.decimals}f}",
                "samples": f"{row.samples} ({row.sample_origin.replace('_', ' ')})",
                "p-value": "reference"
                if row.p_value is None or pd.isna(row.p_value)
                else f"{row.p_value:.3g}",
            }
        )
    table = pd.DataFrame(records)
    flags = frame["significant"].tolist()
    return mark_bold(
        table, [(i, "p-value") for i, flag in enumerate(flags) if flag is True]
    )


@dataclass
class RecordsParams:
    """A record table delegates all layout and formatting to shared presentation."""


def records_data(ctx, params):
    if ctx.records is None:
        raise ValueError("Choose an imported records-table source.")
    return ctx.records.copy()


@register_table(
    "records", params=RecordsParams, data=records_data, title="Recorded table",
    description="Arrange recorded rows with shared columns, filters, sorting, pivots and formatting.",
    category="Tables",
    help=routine_help("Present an imported table without recomputing its published values.",
        how_to=["Choose a records-table source, then configure its columns and layout."],
        pitfalls=["Pivot cells must be unique; no implicit averaging is performed."]),
)
def records(frame, params, ctx):
    return frame.copy()


from mlwiz.analysis import comparison  # noqa: E402

register_table(
    "comparison", params=comparison.ComparisonParams, data=comparison.data,
    title="Comparison table builder",
    description="Rows are experiments; columns pick what MLWiz recorded about them, or text typed by hand.",
    category="Tables",
    templates=lambda:[{"name":"Experiment comparison table","data":{},
        "options":{"rows":[{"id":"a","name":"Experiment A","data":{},"cells":{"note":"Choose an experiment or type text."}}],
                   "columns":[{"id":"name","name":"Experiment","value":{"kind":"row_label"}},{"id":"note","name":"Notes","value":{"kind":"text"}}]}}],
    help=routine_help("Rows are experiments; columns pick what MLWiz recorded about them.",
        how_to=["Add a row per experiment.",
                "Add columns for dataset, data splits, data loader, model and protocol properties, results, time, or hyperparameters selected or tried.",
                "Type text by hand where MLWiz has no record, or override single cells."],
        pitfalls=["Test metrics belong to final runs, not model selection.",
                  "Stored summaries are never averaged again."]),
)(comparison.table)
