"""Plot and table routines shipped with MLWiz.

Each routine is a ``data`` function built only from
:mod:`mlwiz.analysis.extract` and :mod:`mlwiz.analysis.aggregate`, plus a
``draw`` (plots) or ``format`` (tables) function. To add a routine, copy the
closest one, keep its data function if possible, and register it with
``templates`` (so it appears in the dashboard's template picker), a
``category``, a ``help`` text and, for parameters the experiments determine,
``derive`` / ``default_from`` so the form fills itself.

Grouping names used by ``group_by`` style parameters: ``source``,
``config``, ``run``, ``outer_fold``, ``quantity`` and ``hp:<dotted.name>``.
"""

from __future__ import annotations

import math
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
    outer_labels,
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
# Plot: training trajectories
# --------------------------------------------------------------------------- #


@dataclass
class TrajectoryParams(MarkParams, AxesParams, SelectionParams):
    quantities: list[str] = param(
        ["scores:validation_main_score"],
        "Histories to plot (wildcards allowed, e.g. width:width_*).",
        widget="quantities",
        derive="histories",
        default_from="history_quantities",
    )
    group_by: list[str] = param(
        ["source"],
        "One curve per combination of these.",
        widget="group_by",
        label="curves by",
        derive="groupings",
    )
    panel_by: str = param(
        "quantity",
        "One panel per value of this (none: single panel).",
        widget="group_by_single",
        label="panels by",
        derive="groupings",
    )
    unit: str = param("epoch", "x-axis unit.", choices=["epoch", "step"])
    smoothing: int = param(1, "Centered moving-average window in epochs (1: none).")
    spread: str = param(
        "std",
        "Spread across independent observations; stored preserves a supplied summary exactly.",
        choices=SPREAD_CHOICES + ["stored"],
        stage="draw",
        section="appearance",
    )
    show_runs: bool = param(
        False,
        "Also draw every run as a thin line.",
        stage="draw",
        section="appearance",
        label="show runs",
    )
    run_labels: bool = param(
        False,
        "Include individual observation identities in the legend.",
        stage="draw",
        section="appearance",
        label="individual observation labels",
    )
    run_mark: str = param(
        "line",
        "How individual observations are drawn when Show runs is enabled.",
        choices=["line", "points", "bar"],
        stage="draw",
        section="appearance",
        label="individual observation marks",
    )
    max_points: int = param(
        500,
        "Downsample each curve to at most this many points.",
        stage="draw",
        section="appearance",
        label="max points",
    )
    columns: int = param(
        3, "Maximum panels per row.", stage="draw", section="appearance"
    )
    sharey: bool = param(
        False,
        "Share the y axis across panels.",
        stage="draw",
        section="appearance",
        label="share y",
    )


def trajectory_data(ctx: Context, p: TrajectoryParams) -> pd.DataFrame:
    if ctx.input_schema.get("kind") == "summary":
        if p.smoothing != 1:
            raise ValueError(
                "Stored summaries cannot be smoothed without the original observations."
            )
        from mlwiz.analysis.inputs import summary_series

        frame = summary_series(
            ctx.measurements, p.quantities, scope=p.scope, **_run_filter(p)
        )
        return _restrict(frame, ctx, p, _needed_hp_columns(p.group_by, p.panel_by))
    frame = ctx.read(
        extract.load_series,
        quantities=p.quantities,
        scope=p.scope,
        **_run_filter(p),
        unit=p.unit,
    )
    hp = _needed_hp_columns(p.group_by, p.panel_by)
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


def _panel_column(p) -> Optional[str]:
    if p.panel_by in ("", "none"):
        return None
    return aggregate.group_label_columns([p.panel_by])[0]


def _panels(frame: pd.DataFrame, column: Optional[str], ctx: Context) -> list:
    if column is None or frame.empty:
        return [None]
    values = list(dict.fromkeys(frame[column].tolist()))
    if column == "source":
        order = _source_order(ctx)
        values.sort(key=lambda v: order.index(v) if v in order else len(order))
    return values


def _grid(
    ctx: Context, count: int, columns: int, sharey: bool = False, sharex: bool = False
):
    ncols = max(1, min(count, columns))
    nrows = math.ceil(count / ncols)
    figure, axes = new_figure(
        ctx, nrows, ncols, sharey=sharey, sharex=sharex, squeeze=False
    )
    flat = list(axes.ravel())
    for ax in flat[count:]:
        ax.set_visible(False)
    return figure, flat[:count]


@register_plot(
    "trajectory",
    params=TrajectoryParams,
    data=trajectory_data,
    title="Curves and profiles",
    description="Logged histories or stored curves and profiles, with shared line, point and bar controls, explicit uncertainty and per-series appearance.",
    category="Training curves",
    requires={"histories": True},
    layout=[("data", "Curves"), "runs", "axes", "appearance"],
    help=routine_help(
        "How logged quantities evolve during training: the mean over runs with a band for the spread.",
        requires=[
            "Per-epoch histories, or typed stored observations/summaries with a numeric coordinate."
        ],
        how_to=[
            "Pick the experiments; the quantity list only offers histories they contain.",
            "Add one or more quantities; wildcards such as width:width_* select several at once.",
            "Choose what makes a curve (curves by) and what makes a panel (panels by).",
            _RUNS_HELP,
        ],
        pitfalls=[
            "Runs that stop early make the mean of later epochs rely on fewer runs; enable 'show runs' to check.",
            "Model-selection scope mixes every configuration unless you group by a hyperparameter or keep the selected one.",
        ],
    ),
    templates=lambda: [
        {
            "name": "Validation accuracy and total width over training",
            "data": {"experiments": example_sources(2)},
            "options": {
                "quantities": ["scores:validation_main_score", "width:total_width"],
                "group_by": ["source"],
                "panel_by": "quantity",
                "spread": "std",
            },
            "style": {"width": "full"},
        },
        {
            "name": "Learning curves per learning rate",
            "data": {"experiments": example_sources(2)[1:]},
            "options": {
                "scope": "model_selection",
                "quantities": ["scores:validation_main_score"],
                "group_by": ["hp:optimizer.args.lr"],
                "panel_by": "none",
            },
        },
    ],
)
def trajectory(frame: pd.DataFrame, p: TrajectoryParams, ctx: Context):
    panel_column = _panel_column(p)
    panels = _panels(frame, panel_column, ctx)
    figure, axes = _grid(ctx, len(panels), p.columns, sharey=p.sharey)
    curves = aggregate.group_label_columns(p.group_by)
    styles = {}
    for ax, panel in zip(axes, panels):
        data = frame if panel is None else frame[frame[panel_column] == panel]
        data = aggregate.downsample(data, p.max_points, by=curves)
        groups = _sorted_groups(data, curves, _source_order(ctx))
        for key in groups:
            styles.setdefault(key, None)
        palette = series_styles(len(styles), ctx.style)
        rendered = []
        for key in groups:
            style = palette[list(styles).index(key)]
            subset = _select(data, curves, key) if curves else data
            label = _label(dict(zip(curves, key)), curves)
            if p.series_styles.get(label, {}).get("visible") is False:
                continue
            supplied = ctx.input_schema.get("kind") == "summary"
            if p.show_runs:
                if supplied:
                    raise ValueError(
                        "Individual runs are unavailable in a supplied summary."
                    )
                individual = []
                runs = list(subset.groupby(extract.RUN_KEYS, dropna=False, sort=False))
                run_styles = series_styles(len(runs), ctx.style)
                for index, (_, run) in enumerate(runs):
                    raw = run.assign(
                        mean=run["value"], lower=run["value"], upper=run["value"]
                    )
                    run_id = run["run"].iloc[0]
                    label_run = f"Run {run_id}" if p.run_labels else f"_run {index + 1}"
                    if p.run_labels and pd.notna(run["config"].iloc[0]):
                        label_run = (
                            f"Configuration {run['config'].iloc[0]} · " + label_run
                        )
                    individual.append(
                        {"data": raw, "label": label_run, "style": run_styles[index]}
                    )
                draw_series(
                    ax,
                    individual,
                    replace(
                        p,
                        mark=p.run_mark,
                        uncertainty="none",
                        opacity=0.35,
                        line_width=0.4,
                    ),
                )
            if supplied:
                from mlwiz.analysis.inputs import stored_series_summary

                summary = stored_series_summary(
                    subset,
                    p.spread,
                    coordinates=list(ctx.input_schema.get("coordinates", {})),
                )
            else:
                summary = aggregate.summarize_series(subset, by=[], spread=p.spread)
            if not summary.empty:
                rendered.append({"data": summary, "label": label, "style": style})
        draw_series(ax, rendered, p)
        auto_title = (
            ""
            if panel is None
            else (
                readable(panel)
                if panel_column == "quantity"
                else _group_text(panel_column, panel)
            )
        )
        ylabel = (
            readable(p.quantities[0])
            if panel_column != "quantity" and len(p.quantities) == 1
            else ""
        )
        coordinate = ctx.input_schema.get("coordinates", {}).get(ctx.input_x, {})
        xlabel = coordinate.get("label", ctx.input_x) if ctx.input_x else p.unit
        if coordinate.get("unit"):
            xlabel += f" ({coordinate['unit']})"
        if ctx.input_schema and len(p.quantities) == 1:
            ylabel = ctx.quantity_label(p.quantities[0])
        if p.horizontal:
            xlabel, ylabel = ylabel, xlabel
        apply_axes(ax, p, xlabel=xlabel, ylabel=ylabel, title=auto_title)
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
    outer_labels(axes, min(p.columns, len(axes)) or 1)
    finish_legend(figure, axes, p)
    return figure


# --------------------------------------------------------------------------- #
# Plot: distribution of an endpoint value
# --------------------------------------------------------------------------- #


@dataclass
class EndpointParams(AxesParams, SelectionParams):
    quantity: str = param(
        "result:test_main_score",
        "Value per run (history at the chosen epoch, result:*, derived:*).",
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
        "Distribution display.",
        choices=["box", "violin", "strip", "histogram", "bar"],
        stage="draw",
        section="appearance",
    )
    bins: int = param(20, "Histogram bins.", stage="draw", section="appearance")
    spread: str = param(
        "std",
        "Error bar for kind=bar.",
        choices=SPREAD_CHOICES,
        stage="draw",
        section="appearance",
    )
    horizontal: bool = param(
        False, "Draw groups along the y axis.", stage="draw", section="appearance"
    )


def endpoint_data(ctx: Context, p: EndpointParams) -> pd.DataFrame:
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
    "endpoint_distribution",
    params=EndpointParams,
    data=endpoint_data,
    title="Endpoint distribution",
    description="Distribution across runs of one value at the best (or last) epoch, a final result or a derived property such as the parameter count.",
    category="Final performance",
    help=routine_help(
        "How one value is distributed across runs: box, violin, strip, histogram or bar with error bars.",
        requires=[
            "Any quantity: a history read at one epoch, a stored result (result:*), a derived value (derived:*) or a hyperparameter (hp:*)."
        ],
        how_to=[
            "Pick the experiments and the quantity; test results are proposed first.",
            "For histories, choose the epoch under 'read histories at' (best checkpoint by default).",
            "Group by experiment or by a hyperparameter to compare distributions side by side.",
        ],
        pitfalls=[
            "Final runs differ only in their seed; with one outer fold they measure training noise, not generalization across splits."
        ],
    ),
    templates=lambda: [
        {
            "name": "Test accuracy of the final runs",
            "data": {"experiments": example_sources(3)},
            "options": {"quantity": "result:test_main_score", "kind": "box"},
        },
        {
            "name": "Parameters of the selected models",
            "data": {"experiments": example_sources(3)},
            "options": {
                "quantity": "result:test_Parameters_score",
                "kind": "strip",
                "horizontal": True,
            },
        },
    ],
)
def endpoint_distribution(frame: pd.DataFrame, p: EndpointParams, ctx: Context):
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
# Plot: metric against a hyperparameter
# --------------------------------------------------------------------------- #


@dataclass
class HyperparameterParams(AxesParams, SelectionParams):
    hyperparameter: str = param(
        "",
        "Hyperparameter on the x axis (dotted path).",
        widget="hyperparameter",
        derive="varying_hyperparameters",
        default_from="first_hyperparameter",
    )
    quantity: str = param(
        "scores:validation_main_score",
        "Value per run on the y axis.",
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
        "Treat hyperparameter values as categories.",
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


def hyperparameter_data(ctx: Context, p: HyperparameterParams) -> pd.DataFrame:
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
    "metric_vs_hyperparameter",
    params=HyperparameterParams,
    data=hyperparameter_data,
    title="Metric against a hyperparameter",
    description="Mean value across runs against one hyperparameter, one line per experiment or second hyperparameter.",
    category="Model selection",
    requires={"varying_hyperparameters": 1},
    help=routine_help(
        "How a value changes with one hyperparameter: the mean over runs at each hyperparameter value, with error bars.",
        requires=[
            "A hyperparameter that varies across the selected runs (usually model-selection runs)."
        ],
        how_to=[
            "Use model-selection runs to see the search grid; final runs only contain the selected configurations.",
            "The x-axis list only offers hyperparameters that vary in the selected runs.",
            "Group lines by a second hyperparameter to see interactions.",
        ],
        pitfalls=[
            "Averaging over hyperparameters you do not group by hides interactions; add them to 'lines by' or filter them under Runs."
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
        }
    ],
)
def metric_vs_hyperparameter(
    frame: pd.DataFrame, p: HyperparameterParams, ctx: Context
):
    figure, ax = new_figure(ctx)
    _hyperparameter_lines(ax, frame, p, ctx)
    apply_axes(
        ax,
        p,
        xlabel=readable("hp:" + p.hyperparameter),
        ylabel=ctx.quantity_label(p.quantity),
    )
    finish_legend(figure, [ax], p)
    return figure


def _hyperparameter_lines(
    ax, frame: pd.DataFrame, p, ctx: Context, multiplier: float = 1.0, fit: str = "none"
) -> None:
    """Mean ± spread of ``value`` against ``x``, one line per ``group_by`` combination."""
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
    for key, style in zip(groups, styles):
        subset = _select(frame, lines, key) if lines else frame
        x = (
            subset["x"].astype(float) * multiplier
            if numeric
            else subset["x"].map(str).map(categories.index)
        )
        subset = subset.assign(_x=x.to_numpy())
        summary = aggregate.summarize(subset, ["_x"], spread=p.spread).sort_values("_x")
        label = _label(dict(zip(lines, key)), lines)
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
        if fit == "power_law" and numeric:
            _draw_power_law(
                ax,
                summary["_x"].to_numpy(float),
                summary["mean"].to_numpy(float),
                style["color"],
            )
    if categories:
        ax.set_xticks(range(len(categories)), categories)


def _draw_power_law(ax, x: np.ndarray, y: np.ndarray, color: str) -> None:
    """Least-squares fit of ``y = c * x**b`` in log-log space, drawn dashed."""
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
    text = rf"$\propto x^{{{slope:.2f}}}$"
    ax.annotate(
        text,
        (grid[-1], np.exp(intercept) * grid[-1] ** slope),
        textcoords="offset points",
        xytext=(3, 0),
        fontsize="x-small",
        color=color,
        va="center",
    )


# --------------------------------------------------------------------------- #
# Plot: data scaling
# --------------------------------------------------------------------------- #


@dataclass
class ScalingParams(HyperparameterParams):
    hyperparameter: str = param(
        "",
        "Numeric hyperparameter holding the amount of training data of each run (a fraction or a count).",
        widget="hyperparameter",
        label="data amount",
        derive="numeric_hyperparameters",
        default_from="data_hyperparameter",
    )
    quantity: str = param(
        "result:test_main_score",
        "Value per run on the y axis.",
        widget="quantity",
        derive="quantities",
        default_from="test_result",
    )
    group_by: list[str] = param(
        [],
        "One line per combination of these (for example the model).",
        widget="group_by",
        label="lines by",
        derive="groupings",
        default_from="series_grouping",
    )
    multiplier: float = param(
        1.0,
        "Multiply the data amount by this, e.g. the training-set size to turn fractions into examples.",
        stage="draw",
        section="axes",
        label="x multiplier",
    )
    fit: str = param(
        "none",
        "Fit and draw y = c · x^b per line.",
        choices=["none", "power_law"],
        stage="draw",
        section="appearance",
    )
    xscale: str = param(
        "log",
        "x-axis scale.",
        choices=["linear", "log", "symlog", "logit"],
        stage="draw",
        section="axes",
        label="x scale",
    )


@register_plot(
    "data_scaling",
    params=ScalingParams,
    data=hyperparameter_data,
    title="Data scaling",
    description="A value against the amount of training data, read from a hyperparameter of each run, with one line per model.",
    category="Scaling",
    requires={"numeric_hyperparameters": 1},
    layout=[("data", "Data amount and value"), "runs", "axes", "appearance"],
    help=routine_help(
        "How performance (or any value) scales with the amount of training data each run used.",
        requires=[
            "A numeric hyperparameter that sets the amount of training data per run, e.g. data_fraction: [0.1, 0.25, 0.5, 1.0] "
            "read by your dataset or data provider. Record it in the configuration so every run carries its value.",
            "Either one experiment per amount (final runs) or one experiment whose search grid varies the amount (model-selection runs).",
        ],
        how_to=[
            "Select every experiment of the scaling study, for every model.",
            "The data-amount field proposes numeric hyperparameters whose name suggests data (data, fraction, size, samples, ...).",
            "Lines are grouped by a varying categorical hyperparameter such as the model when there is one; change 'lines by' otherwise.",
            "Set 'x multiplier' to the training-set size to show examples instead of fractions; enable the power-law fit for scaling exponents.",
        ],
        pitfalls=[
            "If the amount is selected during model selection, final runs only contain the winning amount; use separate experiments per amount instead.",
            "The test set must stay the same across amounts, otherwise the points are not comparable.",
        ],
    ),
    templates=lambda: [
        {
            "name": "Test accuracy against the fraction of training data",
            "data": {"experiments": scaling_sources()},
            "options": {
                "hyperparameter": "data_fraction",
                "quantity": "result:test_main_score",
                "group_by": ["hp:model"],
                "fit": "power_law",
                "xlabel": "fraction of training data",
            },
        }
    ],
)
def data_scaling(frame: pd.DataFrame, p: ScalingParams, ctx: Context):
    figure, ax = new_figure(ctx)
    _hyperparameter_lines(ax, frame, p, ctx, multiplier=p.multiplier, fit=p.fit)
    apply_axes(
        ax,
        p,
        xlabel=readable("hp:" + p.hyperparameter),
        ylabel=ctx.quantity_label(p.quantity),
    )
    amounts = sorted(
        pd.to_numeric(frame.get("x", pd.Series(dtype=float)), errors="coerce")
        .dropna()
        .unique()
        * p.multiplier
    )
    if p.xscale == "log" and 1 < len(amounts) <= 10:
        from matplotlib.ticker import NullFormatter

        ax.set_xticks(amounts, [f"{value:g}" for value in amounts])
        ax.xaxis.set_minor_formatter(NullFormatter())
    finish_legend(figure, [ax], p)
    return figure


# --------------------------------------------------------------------------- #
# Plot: scatter of two values (with Pareto front)
# --------------------------------------------------------------------------- #


@dataclass
class ScatterParams(MarkParams, AxesParams, SelectionParams):
    mark: str = param(
        "points",
        "Draw points, a connected curve or bars.",
        choices=["points", "line", "bar"],
        stage="draw",
        section="appearance",
    )
    uncertainty: str = param(
        "bars",
        "Display stored or configuration spread.",
        choices=["bars", "band", "none"],
        stage="draw",
        section="appearance",
    )
    mean_overlay: bool = param(
        False,
        "Overlay the mean and sample SD of each colour group on individual observations.",
        stage="draw",
        section="appearance",
        label="mean and sample SD",
    )
    x_quantity: str = param(
        "derived:parameter_count",
        "Value on the x axis.",
        widget="quantity",
        label="x quantity",
        derive="quantities",
        default_from="size_quantity",
    )
    y_quantity: str = param(
        "result:test_main_score",
        "Value on the y axis.",
        widget="quantity",
        label="y quantity",
        derive="quantities",
        default_from="endpoint_quantity",
    )
    at: str = _at_param()
    color_by: list[str] = param(
        ["source"],
        "One colour per combination of these.",
        widget="group_by",
        label="colour by",
        derive="groupings",
    )
    level: str = param(
        "run",
        "Plot every run or the mean of each configuration.",
        choices=["run", "config"],
        default_from="point_level",
    )
    pareto: str = param(
        "none",
        "Highlight the Pareto front (x direction, y direction).",
        choices=["none", "min-max", "max-max", "min-min", "max-min"],
        stage="draw",
        section="appearance",
    )
    pareto_per_group: bool = param(
        False,
        "Compute one Pareto front per colour group.",
        stage="draw",
        section="appearance",
        label="front per group",
    )
    error_bars: bool = param(
        True,
        "level=config: draw std error bars.",
        stage="draw",
        section="appearance",
        label="error bars",
    )


def scatter_data(ctx: Context, p: ScatterParams) -> pd.DataFrame:
    supplied = ctx.input_schema.get("kind") == "summary"
    if supplied:
        if p.level != "config":
            raise ValueError(
                "Configuration summaries cannot show individual training runs; choose one point per configuration."
            )
        from mlwiz.analysis.inputs import configuration_summaries

        wide = configuration_summaries(
            ctx.measurements,
            [p.x_quantity, p.y_quantity],
            scope=p.scope,
            **_run_filter(p),
        )
    else:
        frame = ctx.read(
            extract.endpoint_values,
            quantities=[p.x_quantity, p.y_quantity],
            scope=p.scope,
            at=p.at,
            **_run_filter(p),
        )
        if frame.empty:
            return frame
        wide = _wide_values(frame, [p.x_quantity, p.y_quantity], ctx.observation_keys)
    rename = {p.x_quantity: "x", p.y_quantity: "y"}
    if p.x_quantity == p.y_quantity:
        wide["y"] = wide[p.x_quantity]
    wide = wide.rename(columns=rename)
    for column in ("x", "y"):
        if column not in wide:
            wide[column] = np.nan
    wide = _restrict(wide, ctx, p, _needed_hp_columns(p.color_by))
    wide = wide.dropna(subset=["x", "y"])
    if p.level == "config" and not supplied:
        keys = (
            ["source", "outer_fold", "config"]
            + list(ctx.input_schema.get("coordinates", {}))
            + list(ctx.input_schema.get("groups", {}))
            + [
                c
                for c in aggregate.group_label_columns(p.color_by)
                if c not in ("source", "outer_fold", "config", "run")
            ]
        )
        keys = list(dict.fromkeys(keys))
        grouped = wide.groupby(keys, dropna=False)
        wide = grouped.agg(
            x=("x", "mean"),
            y=("y", "mean"),
            x_std=("x", lambda s: s.std(ddof=0)),
            y_std=("y", lambda s: s.std(ddof=0)),
            n=("y", "size"),
        ).reset_index()
    return wide


@register_plot(
    "scatter",
    params=ScatterParams,
    data=scatter_data,
    title="Scatter and Pareto front",
    description="Two per-run (or per-configuration) values against each other, for example accuracy against parameters, with an optional Pareto front.",
    category="Comparisons",
    help=routine_help(
        "Two values of each run (or each configuration's mean) against each other.",
        requires=[
            "Two quantities of the same runs, for example a score and a parameter-count metric."
        ],
        how_to=[
            "Choose the x and y quantities; any history (read at one epoch), result, derived value or hp:* works.",
            "Use level=config to show one point per configuration with error bars.",
            "For trade-offs between more than two objectives, use the Pareto frontier plot instead.",
        ],
    ),
    templates=lambda: [
        {
            "name": "Accuracy against model size",
            "data": {"experiments": example_sources(3)},
            "options": {
                "x_quantity": "result:test_Parameters_score",
                "y_quantity": "result:test_main_score",
                "xscale": "log",
            },
        },
        {
            "name": "Accuracy against parameters across configurations",
            "data": {"experiments": example_sources(2)},
            "options": {
                "scope": "model_selection",
                "level": "config",
                "x_quantity": "derived:parameter_count",
                "y_quantity": "scores:validation_main_score",
                "pareto": "min-max",
            },
        },
    ],
)
def scatter(frame: pd.DataFrame, p: ScatterParams, ctx: Context):
    figure, ax = new_figure(ctx)
    colors = aggregate.group_label_columns(p.color_by)
    groups = (
        _sorted_groups(frame, colors, _source_order(ctx)) if not frame.empty else []
    )
    styles = series_styles(len(groups), ctx.style, lines=False)
    for key, style in zip(groups, styles):
        subset = _select(frame, colors, key) if colors else frame
        label = _label(dict(zip(colors, key)), colors)
        from mlwiz.analysis.marks import draw_points

        if not draw_points(
            ax, subset, p, style, label, error_bars=p.level == "config" and p.error_bars
        ):
            continue
        if p.mean_overlay and not subset.empty:
            if ctx.input_schema.get("kind") == "summary":
                raise ValueError(
                    "A mean overlay needs individual observations, not means of summaries."
                )
            sx = aggregate.summarize(
                subset.rename(columns={"x": "value"}), [], spread="sample_std"
            ).iloc[0]
            sy = aggregate.summarize(
                subset.rename(columns={"y": "value"}), [], spread="sample_std"
            ).iloc[0]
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
        if p.pareto != "none" and p.pareto_per_group:
            _draw_front(ax, subset, p.pareto, style["color"])
    if p.pareto != "none" and not p.pareto_per_group and not frame.empty:
        _draw_front(ax, frame, p.pareto, "black", label="Pareto front")
    xlabel, ylabel = ctx.quantity_label(p.x_quantity), ctx.quantity_label(p.y_quantity)
    if p.horizontal:
        xlabel, ylabel = ylabel, xlabel
    apply_axes(ax, p, xlabel=xlabel, ylabel=ylabel)
    finish_legend(figure, [ax], p)
    return figure


def _draw_front(
    ax, frame: pd.DataFrame, directions: str, color: str, label: str = "_front"
) -> None:
    x_direction, y_direction = directions.split("-")
    ranks = aggregate.pareto_rank(frame, {"x": x_direction, "y": y_direction})
    front = frame[ranks == 1].sort_values("x")
    if not front.empty:
        ax.step(
            front["x"],
            front["y"],
            where="post" if (x_direction == "min") == (y_direction == "max") else "pre",
            color=color,
            linewidth=1.0,
            linestyle="--",
            label=label,
            zorder=2,
        )


# --------------------------------------------------------------------------- #
# Plot and table: Pareto frontier over user-chosen objectives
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
        raise ValueError("Choose at least two objectives for a Pareto frontier.")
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
class ParetoSelection(SelectionParams):
    scope: str = param(
        "model_selection",
        "Final runs of risk assessment or model-selection runs.",
        choices=SCOPE_CHOICES,
        label="runs",
    )
    objectives: list[str] = param(
        [],
        "Objectives as max:<quantity> or min:<quantity>; a point is on the frontier when no other point is at least as good in every objective and better in one.",
        widget="objectives",
        derive="quantities",
        default_from="objectives",
    )
    at: str = _at_param()
    level: str = param(
        "config",
        "One point per configuration (mean over its runs) or per run.",
        choices=["config", "run"],
    )
    front_by: list[str] = param(
        [],
        "Compute one frontier per combination of these (empty: one frontier over all points).",
        widget="group_by",
        label="one frontier per",
        derive="groupings",
    )


def _pareto_frame(
    ctx: Context, p: ParetoSelection, extra: list[str], hp_columns: list[str]
) -> pd.DataFrame:
    objectives = parse_objectives(p.objectives)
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
    quantities = list(dict.fromkeys(list(objectives) + [q for q in extra if q]))
    supplied = ctx.input_schema.get("kind") == "summary"
    if supplied:
        if p.level != "config":
            raise ValueError(
                "Configuration summaries cannot show individual training runs."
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
    wide = wide.dropna(subset=list(objectives))
    if p.level == "config" and not wide.empty and not supplied:
        keys = ["source", "outer_fold", "config"] + [
            c
            for c in wide.columns
            if c.startswith(extract.HP_PREFIX) or c == "is_winner"
        ]
        grouped = wide.groupby(keys, dropna=False)
        means = grouped[quantities].mean()
        stds = grouped[quantities].std(ddof=0).add_suffix(" std")
        wide = means.join(stds).join(grouped.size().rename("n")).reset_index()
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
class ParetoParams(AxesParams, ParetoSelection):
    x_quantity: str = param(
        "",
        "Value on the x axis (empty: the first objective).",
        widget="quantity",
        label="x quantity",
        derive="quantities",
        section="axes",
    )
    y_quantity: str = param(
        "",
        "Value on the y axis (empty: the second objective).",
        widget="quantity",
        label="y quantity",
        derive="quantities",
        section="axes",
    )
    color_by: list[str] = param(
        ["source"],
        "One colour per combination of these.",
        widget="group_by",
        label="colour by",
        derive="groupings",
    )
    panel_by: str = param(
        "none",
        "One panel per value of this (none: single panel).",
        widget="group_by_single",
        label="panels by",
        derive="groupings",
    )
    relative: bool = param(
        False,
        "Show both axes as % of the selected configuration of each panel (needs model-selection runs).",
        stage="draw",
        section="axes",
        label="% of selected",
    )
    mark_selected: bool = param(
        True,
        "Mark the configuration MLWiz selected with a star.",
        stage="draw",
        section="appearance",
        label="mark selected",
    )
    show_dominated: bool = param(
        True,
        "Also draw the points that are not on the frontier, faded.",
        stage="draw",
        section="appearance",
        label="show dominated",
    )
    connect: bool = param(
        True,
        "Join frontier points using the chosen connector (only when the axes are the two objectives).",
        stage="draw",
        section="appearance",
    )
    connector: str = param(
        "step",
        "How frontier points are connected; lines are visual guides between measured points.",
        choices=["step", "line"],
        stage="draw",
        section="appearance",
        label="frontier connector",
    )
    frontier_color: str = param(
        "auto",
        "Frontier colour (auto follows the plot palette).",
        stage="draw",
        section="appearance",
        label="frontier colour",
    )
    dominated_color: str = param(
        "auto",
        "Dominated point colour (auto follows each series).",
        stage="draw",
        section="appearance",
        label="dominated colour",
    )
    annotate: bool = param(
        False,
        "Label frontier points with their configuration id.",
        stage="draw",
        section="appearance",
    )
    error_bars: bool = param(
        False,
        "level=config: draw std error bars on frontier points.",
        stage="draw",
        section="appearance",
        label="error bars",
    )
    columns: int = param(
        3, "Maximum panels per row.", stage="draw", section="appearance"
    )


def _pareto_axes(p: ParetoParams) -> tuple[str, str]:
    names = list(parse_objectives(p.objectives))
    return p.x_quantity or names[0], p.y_quantity or names[1]


def pareto_data(ctx: Context, p: ParetoParams) -> pd.DataFrame:
    x, y = _pareto_axes(p)
    return _pareto_frame(ctx, p, [x, y], _needed_hp_columns(p.color_by, p.panel_by))


def _relative_to_selected(
    frame: pd.DataFrame, columns: list[str], ctx: Context
) -> pd.DataFrame:
    """Express ``columns`` as % of the selected configuration, per source and outer fold."""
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
                "Relative axes need exactly one selected configuration per experiment and outer fold; filter the input cohorts."
            )
        for column in columns:
            reference = winner[column].mean()
            if reference:
                frame.loc[group.index, column] = 100.0 * group[column] / reference
    return frame


@register_plot(
    "pareto_frontier",
    params=ParetoParams,
    data=pareto_data,
    title="Pareto frontier",
    description="Configurations (or runs) that no other one beats in every chosen objective, for example accuracy against parameters or training time.",
    category="Model selection",
    requires={"model_selection": True},
    layout=[("data", "Objectives"), "runs", ("axes", "Axes"), "appearance"],
    help=routine_help(
        "Trade-offs between two or more objectives: the frontier holds the points that no other point beats in every objective.",
        requires=[
            "The objective quantities for every run, e.g. a validation score and a metric that logs the model's parameter count."
        ],
        how_to=[
            "Add objectives and choose for each whether higher (max) or lower (min) is better; any quantity works, including hp:* hyperparameters.",
            "Model-selection runs show the whole search; level=config averages the runs of each configuration first.",
            "The axes default to the first two objectives; pick other quantities to project a frontier of more objectives.",
            "Use 'one frontier per' outer_fold to reproduce the per-fold selection MLWiz performs.",
            "'panels by' source draws one panel per experiment; '% of selected' rescales both axes by the configuration MLWiz selected (star), so panels with different scales become comparable.",
            "The Pareto front table lists the frontier configurations with their hyperparameters.",
        ],
        pitfalls=[
            "Validation objectives describe the selection; test objectives on model-selection runs are not available in MLWiz.",
            "With more than two objectives, frontier points can look dominated in a two-dimensional projection.",
        ],
    ),
    templates=lambda: [
        {
            "name": "Validation accuracy against parameters",
            "data": {"experiments": example_sources(2)},
            "options": {
                "objectives": [
                    "min:result:validation_Parameters_score",
                    "max:result:validation_main_score",
                ],
                "color_by": ["source"],
                "front_by": ["source"],
                "xscale": "log",
            },
        },
        {
            "name": "Frontier per experiment, relative to the selected configuration",
            "data": {"experiments": example_sources(2)},
            "options": {
                "objectives": [
                    "min:result:validation_Parameters_score",
                    "max:result:validation_main_score",
                ],
                "color_by": ["source"],
                "front_by": ["source"],
                "panel_by": "source",
                "relative": True,
                "columns": 2,
                "legend": "below",
                "xlabel": "Parameters (% of selected)",
                "ylabel": "Score (% of selected)",
            },
            "style": {"width": "full"},
        },
    ],
)
def pareto_frontier(frame: pd.DataFrame, p: ParetoParams, ctx: Context):
    objectives = parse_objectives(p.objectives)
    x, y = _pareto_axes(p)
    panel_column = (
        None
        if p.panel_by in ("", "none")
        else aggregate.group_label_columns([p.panel_by])[0]
    )
    panels = _panels(frame, panel_column, ctx)
    figure, axes = _grid(ctx, len(panels), p.columns)
    colors = aggregate.group_label_columns(p.color_by)
    groups = (
        _sorted_groups(frame, colors, _source_order(ctx)) if not frame.empty else []
    )
    styles = dict(zip(groups, series_styles(len(groups), ctx.style, lines=False)))
    front_columns = aggregate.group_label_columns(p.front_by)
    for ax, panel in zip(axes, panels):
        data = frame if panel is None else frame[frame[panel_column] == panel]
        if p.relative and not data.empty:
            data = _relative_to_selected(data, [x, y], ctx)
        for key in groups:
            subset = _select(data, colors, key) if colors else data
            if subset.empty:
                continue
            style = styles[key]
            front = subset[subset["pareto_rank"] == 1]
            others = subset[subset["pareto_rank"] != 1]
            if p.show_dominated and not others.empty:
                ax.scatter(
                    others[x],
                    others[y],
                    s=10,
                    color=style["color"]
                    if p.dominated_color == "auto"
                    else p.dominated_color,
                    marker=style["marker"],
                    alpha=0.3,
                    linewidth=0,
                    label="_dominated",
                )
            if p.error_bars and f"{x} std" in front and not p.relative:
                ax.errorbar(
                    front[x],
                    front[y],
                    xerr=front[f"{x} std"],
                    yerr=front[f"{y} std"],
                    fmt="none",
                    ecolor=style["color"],
                    alpha=0.6,
                    linewidth=0.6,
                )
            ax.scatter(
                front[x],
                front[y],
                s=20,
                color=style["color"]
                if p.frontier_color == "auto"
                else p.frontier_color,
                marker=style["marker"],
                edgecolor="black",
                linewidth=0.4,
                zorder=3,
                label=_label(dict(zip(colors, key)), colors),
            )
            if p.annotate and "config" in front:
                for _, row in front.iterrows():
                    if pd.notna(row["config"]):
                        ax.annotate(
                            f"c{int(row['config'])}",
                            (row[x], row[y]),
                            textcoords="offset points",
                            xytext=(3, 3),
                            fontsize="x-small",
                        )
        if p.connect and set(objectives) == {x, y} and not data.empty:
            fronts = (
                [((), data)]
                if not front_columns
                else data.groupby(front_columns, dropna=False)
            )
            for _, subset in fronts:
                front = subset[subset["pareto_rank"] == 1].sort_values(x)
                if len(front) > 1:
                    where = (
                        "post"
                        if (objectives[x] == "min") == (objectives[y] == "max")
                        else "pre"
                    )
                    line = ax.step if p.connector == "step" else ax.plot
                    kwargs = {"where": where} if p.connector == "step" else {}
                    line(
                        front[x],
                        front[y],
                        color="black"
                        if p.frontier_color == "auto"
                        else p.frontier_color,
                        linewidth=0.8,
                        linestyle="--" if p.connector == "step" else "-",
                        zorder=2,
                        label="Pareto frontier",
                        **kwargs,
                    )
        if p.mark_selected and "is_winner" in data:
            selected = data[data["is_winner"].fillna(False).astype(bool)]
            ax.scatter(
                selected[x],
                selected[y],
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
        title = "" if panel is None else _group_text(panel_column, panel)
        apply_axes(
            ax, p, xlabel=readable(x) + suffix, ylabel=readable(y) + suffix, title=title
        )
    outer_labels(axes, min(p.columns, len(axes)) or 1)
    finish_legend(figure, axes, p)
    return figure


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
    return _pareto_frame(ctx, p, [], hp_columns)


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
                    "max:result:validation_main_score",
                    "min:result:validation_Parameters_score",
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
# Plot: compare experiments (bars or lines over a numeric property)
# --------------------------------------------------------------------------- #


@dataclass
class CompareParams(AxesParams):
    quantity: str = param(
        "result:test_main_score",
        "Value to compare (final runs) or assessment:<split>_<metric>.",
        widget="quantity",
        derive="quantities",
        default_from="endpoint_quantity",
    )
    at: str = _at_param()
    x_values: dict = param(
        {},
        "Optional numeric x per source label (e.g. dataset size); empty draws bars.",
        widget="sources_map",
        label="x per source",
    )
    series: dict = param(
        {},
        "Optional series name per source label (one line per series).",
        widget="sources_map",
        label="series per source",
    )
    spread: str = param(
        "std",
        "Error bars across final runs.",
        choices=SPREAD_CHOICES,
        stage="draw",
        section="appearance",
    )
    show_runs: bool = param(
        True,
        "Show each final run as a point.",
        stage="draw",
        section="appearance",
        label="show runs",
    )


def _assessment_points(ctx: Context, quantity: str) -> pd.DataFrame:
    name = quantity.split(":", 1)[1]
    split, _, metric = name.partition("_")
    frame = ctx.read(extract.assessment_results)
    frame = frame[(frame["split"] == split) & (frame["metric"] == metric)]
    return frame.rename(columns={"avg": "value"})[["source", "value", "std", "ci"]]


def compare_data(ctx: Context, p: CompareParams) -> pd.DataFrame:
    if p.quantity.startswith("assessment:"):
        frame = _assessment_points(ctx, p.quantity)
    else:
        frame = ctx.read(
            extract.endpoint_values,
            quantities=[p.quantity],
            scope=extract.FINAL_RUNS,
            at=p.at,
        )
        frame = frame.dropna(subset=["value"])
    frame = frame.copy()
    frame["x"] = frame["source"].map(lambda s: p.x_values.get(s))
    frame["series"] = frame["source"].map(
        lambda s: p.series.get(s, "" if p.x_values else s)
    )
    return frame


@register_plot(
    "compare_experiments",
    params=CompareParams,
    data=compare_data,
    title="Compare experiments",
    description="One value across experiments: bars per experiment, or lines over a numeric property typed per experiment.",
    category="Comparisons",
    help=routine_help(
        "One value per experiment side by side, from the final runs or from assessment_results.json.",
        requires=[
            "Final runs, or a finished risk assessment for assessment:* quantities."
        ],
        how_to=[
            "Select the experiments to compare and set their legend labels.",
            "assessment:* quantities use the mean and std MLWiz stored over outer folds.",
            "Typing an x value per experiment draws lines instead of bars; when the property is a hyperparameter of the runs, use Data scaling or Metric against a hyperparameter instead.",
        ],
    ),
    templates=lambda: [
        {
            "name": "Test accuracy per experiment",
            "data": {"experiments": example_sources(3)},
            "options": {"quantity": "assessment:test_main_score"},
        }
    ],
)
def compare_experiments(frame: pd.DataFrame, p: CompareParams, ctx: Context):
    figure, ax = new_figure(ctx)
    stored = "std" in frame and frame["std"].notna().any() and "run" not in frame
    order = _source_order(ctx)
    if not p.x_values:
        labels = [label for label in order if label in set(frame["source"])]
        styles = series_styles(len(labels), ctx.style, lines=False)
        for position, (label, style) in enumerate(zip(labels, styles), start=1):
            subset = frame[frame["source"] == label]
            if stored:
                mean, error = (
                    float(subset["value"].iloc[0]),
                    float(subset["std"].iloc[0]),
                )
            else:
                summary = aggregate.summarize(subset, [], spread=p.spread).iloc[0]
                mean, error = summary["mean"], summary["spread"]
            ax.bar(
                position,
                mean,
                yerr=error,
                color=style["color"],
                alpha=0.85,
                capsize=3,
                label=label,
            )
            if p.show_runs and not stored:
                ax.scatter(
                    np.full(len(subset), position)
                    + np.linspace(-0.15, 0.15, len(subset)),
                    subset["value"],
                    s=8,
                    color="black",
                    zorder=3,
                )
        ax.set_xticks(range(1, len(labels) + 1), labels)
        apply_axes(ax, p, ylabel=ctx.quantity_label(p.quantity))
        return figure
    data = frame.dropna(subset=["x"])
    series_names = list(dict.fromkeys(data["series"]))
    styles = series_styles(len(series_names), ctx.style)
    for name, style in zip(series_names, styles):
        subset = data[data["series"] == name]
        if stored:
            summary = subset.rename(
                columns={"value": "mean", "std": "spread"}
            ).sort_values("x")
        else:
            summary = aggregate.summarize(subset, ["x"], spread=p.spread).sort_values(
                "x"
            )
        ax.errorbar(
            summary["x"],
            summary["mean"],
            yerr=summary["spread"],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            capsize=2,
            label=name or None,
        )
        if p.show_runs and not stored:
            ax.scatter(
                subset["x"],
                subset["value"],
                s=6,
                color=style["color"],
                alpha=0.35,
                linewidth=0,
            )
    apply_axes(ax, p, ylabel=ctx.quantity_label(p.quantity))
    finish_legend(figure, [ax], p)
    return figure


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
    category="Model selection",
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
        ["result:test_main_score", "derived:parameter_count"],
        "Columns: final-run values (any quantity id) or assessment:<split>_<metric>.",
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
            'Bold the best row per column with \'highlight\', e.g. {"result:test_main_score": "max"}.',
            "Name sources 'Row / Column' and set 'split labels at' to ' / ' for a model × dataset grid.",
        ],
        pitfalls=[
            "Choose the spread on purpose: std (population), sample_std (ddof=1), sem or ci95 give different numbers."
        ],
    ),
    templates=lambda: [
        {
            "name": "Test accuracy, size and time",
            "data": {"experiments": example_sources(3)},
            "options": {
                "quantities": [
                    "result:test_main_score",
                    "derived:parameter_count",
                    "derived:elapsed_seconds",
                ],
                "column_labels": {
                    "result:test_main_score": "Test acc. (%)",
                    "derived:parameter_count": "Parameters",
                    "derived:elapsed_seconds": "Time (s)",
                },
                "highlight": {
                    "result:test_main_score": "max",
                    "derived:parameter_count": "min",
                },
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
class ModelSizeParams(SummaryParams):
    quantities: list[str] = param(
        ["derived:parameter_count"],
        "Size columns: a metric that logs the parameter count (e.g. result:test_Parameters_score), derived:parameter_count, or any other quantity.",
        widget="quantities",
        derive="quantities",
        default_from="size_quantities",
    )
    number_format: str = param(
        "auto",
        "Write large numbers as they are, or scaled with a k / M suffix (auto picks per cell).",
        choices=NUMBER_FORMATS,
        stage="draw",
        label="number format",
    )
    decimals: int = param(1, "Decimals.", stage="draw")


@register_table(
    "model_size",
    params=ModelSizeParams,
    data=summary_data,
    title="Model size",
    description="Parameter counts (or any size metric) per experiment or hyperparameter, with k / M formatting.",
    category="Model size",
    requires={
        "quantity_like": [
            "*params*",
            "*parameters*",
            "*param_count*",
            "*parameter_count*",
        ]
    },
    help=routine_help(
        "How large the trained models are: the mean and spread of a size metric per experiment or hyperparameter value.",
        requires=[
            "A metric that reports the parameter count, logged like any other score so it lands in the results and histories "
            "(e.g. result:test_Parameters_score); models whose size changes during training should log the size they end with.",
            "Without such a metric, derived:parameter_count counts the tensors stored in best_checkpoint.pth, including buffers you may not want to count.",
        ],
        how_to=[
            "The size column defaults to the first quantity whose name contains 'param'.",
            "Group rows by a hyperparameter (e.g. hp:hidden_units) to compare sizes inside one experiment.",
            "Add accuracy columns next to the size to build a cost table.",
        ],
    ),
    templates=lambda: [
        {
            "name": "Parameters of the selected models",
            "data": {"experiments": example_sources(3)},
            "options": {
                "quantities": [
                    "result:test_Parameters_score",
                    "result:test_main_score",
                ],
                "column_labels": {
                    "result:test_Parameters_score": "Parameters",
                    "result:test_main_score": "Test acc. (%)",
                },
                "highlight": {"result:test_Parameters_score": "min"},
            },
        }
    ],
)
def model_size(frame: pd.DataFrame, p: ModelSizeParams, ctx: Context):
    return summary(frame, p, ctx)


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
    templates=lambda:[{"name":"Recorded benchmark comparison","data":{"artifact":"demo.records"},
        "presentation":{"caption":"Synthetic recorded measurements","formats":{"Accuracy":{"decimals":1,"highlight":"max"}}}}],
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
