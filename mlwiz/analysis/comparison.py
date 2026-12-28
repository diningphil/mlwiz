"""Build comparison tables from independently bound rows and column values."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass

import pandas as pd

from mlwiz.analysis import aggregate, documents, extract, profile, registry
from mlwiz.analysis.aggregate import format_value
from mlwiz.analysis.profile import NULL_TEXT
from mlwiz.analysis.selection import (
    SelectionParams,
    assessment_points,
    restrict,
    run_filter,
)

KINDS = {"row_label", "text", "property", "metric", "hyperparameter", "field"}
HYPERPARAMETER_VALUES = {"selected", "tried"}
STATISTICS = {"mean", "median", "min", "max", "std", "sum", "count", "unique", "first"}
SCOPES = {"final_runs", "model_selection"}
STYLES = {"±", "()"}
VALUE_KEYS = {
    "kind",
    "text",
    "quantity",
    "per",
    "path",
    "field",
    "data",
    "experiment",
    "scope",
    "where",
    "configs",
    "outer_folds",
    "runs",
    "winner_only",
    "at",
    "statistic",
    "spread",
    "unit",
    "decimals",
    "divide_by",
    "style",
    "relative_to",
    "values",
}
ROW_KEYS = {
    "id",
    "name",
    "data",
    "scope",
    "where",
    "configs",
    "outer_folds",
    "runs",
    "winner_only",
    "cells",
}


@dataclass
class ComparisonParams:
    rows: list[dict] = registry.param(
        [], "Rows with their own experiments, run selections and cell overrides."
    )
    columns: list[dict] = registry.param(
        [],
        "Named columns with property, metric, hyperparameter, record-field or manual values.",
    )
    strict: bool = registry.param(
        False, "Fail instead of displaying unavailable cells."
    )


def validate(params, root=None):
    if len(params.rows) > 1000 or len(params.columns) > 100:
        raise ValueError("A comparison table supports up to 1000 rows and 100 columns.")
    for name, items in (("rows", params.rows), ("columns", params.columns)):
        ids = []
        for item in items:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("id"), str)
                or not item["id"]
            ):
                raise ValueError(f"Every table {name} item needs a nonempty id.")
            if not isinstance(item.get("name", ""), str):
                raise ValueError("Table row and column names must be text.")
            ids.append(item["id"])
        if len(set(ids)) != len(ids):
            raise ValueError(f"Table {name} IDs must be unique.")
    names = [column.get("name") or column["id"] for column in params.columns]
    if len(set(names)) != len(names):
        raise ValueError("Table column labels must be distinct.")
    for row in params.rows:
        if set(row) - ROW_KEYS:
            raise ValueError("Unknown table row settings.")
        _selection(row, root, row=True)
        if not isinstance(row.get("cells", {}), dict) or set(row.get("cells", {})) - {
            column["id"] for column in params.columns
        }:
            raise ValueError("Cell overrides must refer to existing columns.")
        columns = {column["id"]: column for column in params.columns}
        for name, value in row.get("cells", {}).items():
            if isinstance(value, dict):
                if "kind" not in value:
                    value = {**columns[name].get("value", {"kind": "text"}), **value}
                _value(value, root)
            elif not _scalar(value):
                raise ValueError(
                    "Manual cell values must be text, finite numbers or empty."
                )
    ids = {column["id"] for column in params.columns}
    for column in params.columns:
        if set(column) - {"id", "name", "value"}:
            raise ValueError("Unknown table column settings.")
        value = column.get("value", {"kind": "text"})
        _value(value, root)
        if "relative_to" in value and (
            value["relative_to"] not in ids or value["relative_to"] == column["id"]
        ):
            raise ValueError("relative_to must name another column that groups rows.")


def _scalar(value):
    return (
        value is None
        or isinstance(value, (str, bool))
        or isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _selection(value, root, row=False):
    if "data" in value:
        documents.Data.parse(value["data"], root)
    if value.get("scope", "final_runs") not in SCOPES | (set() if row else {"row"}):
        raise ValueError("Use model_selection, final_runs or the row's scope.")
    if not isinstance(value.get("where", {}), dict):
        raise ValueError("Hyperparameter filters must be an object.")
    for key in ("configs", "outer_folds", "runs"):
        if not isinstance(value.get(key, []), list) or any(
            type(item) is not int or item < 1 for item in value.get(key, [])
        ):
            raise ValueError(f"{key} must contain positive integer IDs.")
    if not isinstance(value.get("winner_only", False), bool):
        raise ValueError("winner_only must be true or false.")


def _value(value, root):
    if (
        not isinstance(value, dict)
        or set(value) - VALUE_KEYS
        or value.get("kind") not in KINDS
    ):
        raise ValueError(
            "Column values must be row_label, text, property, metric, hyperparameter or field."
        )
    _selection(value, root)
    if value.get("statistic", "mean") not in STATISTICS:
        raise ValueError("Unknown cell statistic.")
    if value.get("spread", "none") not in {
        "none",
        "std",
        "sample_std",
        "sem",
        "ci95",
        "stored",
    }:
        raise ValueError("Unknown cell uncertainty.")
    if value.get("unit", "auto") not in {"auto", "run", "outer_fold"}:
        raise ValueError("Cell sampling unit must be auto, run or outer_fold.")
    if (
        type(value.get("decimals", 2)) is not int
        or not 0 <= value.get("decimals", 2) <= 12
    ):
        raise ValueError("Cell decimals must be between 0 and 12.")
    for name in ("text", "quantity", "per", "path", "field", "experiment", "relative_to"):
        if name in value and not isinstance(value[name], str):
            raise ValueError(f"{name} must be text.")
    divisor = value.get("divide_by", 1)
    if (
        not isinstance(divisor, (int, float))
        or isinstance(divisor, bool)
        or not math.isfinite(divisor)
        or divisor <= 0
    ):
        raise ValueError("divide_by must be a positive number.")
    if value.get("style", "±") not in STYLES:
        raise ValueError("Uncertainty style must be ± or ().")
    if value.get("values", "selected") not in HYPERPARAMETER_VALUES:
        raise ValueError("Hyperparameter values must be selected or tried.")
    if value.get("kind") == "metric" and any(
        char in value.get("quantity", "") + value.get("per", "") for char in "*?["
    ):
        raise ValueError("A metric column must select one quantity, not a wildcard.")


def effective(row, column, fallback):
    override = row.get("cells", {}).get(column["id"], ...)
    if override is not ...:
        if not isinstance(override, dict):
            return {"kind": "text", "text": "" if override is None else str(override)}
        value = copy.deepcopy(override)
        if "kind" not in value:
            value = {**copy.deepcopy(column.get("value", {"kind": "text"})), **value}
    else:
        value = copy.deepcopy(column.get("value", {"kind": "text"}))
    value["data"] = copy.deepcopy(value.get("data", row.get("data", fallback)))
    label = value.pop("experiment", "")
    if label and isinstance(value["data"], dict):
        value["data"]["experiments"] = [
            item
            for item in value["data"].get("experiments", [])
            if isinstance(item, dict) and item.get("label") == label
        ]
        if not value["data"]["experiments"]:
            value["missing_experiment"] = label
    value["scope"] = (
        row.get("scope", "final_runs")
        if value.get("scope", "row") == "row"
        else value["scope"]
    )
    value["where"] = {**row.get("where", {}), **value.get("where", {})}
    for key in ("configs", "outer_folds", "runs", "winner_only"):
        value.setdefault(
            key, copy.deepcopy(row.get(key, False if key == "winner_only" else []))
        )
    if value["kind"] == "hyperparameter":
        value["scope"] = (
            "model_selection" if value.get("values") == "tried" else "final_runs"
        )
    elif value["kind"] in {"property", "text", "row_label"}:
        value["scope"] = ""
    if value["scope"] != "model_selection":
        value["configs"] = []
        value["winner_only"] = False
    return value


def source_paths(params, fallback, root):
    """Experiment folders read by any cell of the table."""
    paths = set()
    for row in params.rows:
        for column in params.columns:
            value = effective(row, column, fallback)
            if value["kind"] in {"text", "row_label"} or not value.get("data"):
                continue
            try:
                selection = documents.Data.parse(value["data"], root)
            except ValueError:
                continue
            paths.update(str(source.path) for source in selection.experiments)
    return sorted(paths)


def input_revision(params, fallback, root, workspace):
    from mlwiz.analysis import inputs, tables

    revisions = []
    seen = set()
    for row in params.rows:
        for column in params.columns:
            value = effective(row, column, fallback)
            if value["kind"] in {"text", "row_label"}:
                continue
            data = value["data"]
            key = json.dumps(data, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            selection = documents.Data.parse(data, root)
            if not selection.reference:
                continue
            try:
                if tables.is_records(workspace, selection.reference):
                    _, _, revision = tables.load_records(workspace, selection.reference)
                else:
                    _, _, _, revision = inputs.resolve(
                        selection.reference, selection.experiments, workspace
                    )
            except (OSError, ValueError, LookupError):
                revision = "unavailable:" + key
            revisions.append(revision)
    return hashlib.sha256("|".join(revisions).encode()).hexdigest() if revisions else ""


def _context_key(value):
    kind = "records" if value["kind"] == "field" else "summary"
    return json.dumps([kind, value["data"]], sort_keys=True, default=str)


def _context(value, ctx, memo=None):
    from mlwiz.analysis import render

    kind = "records" if value["kind"] == "field" else "summary"
    key = _context_key(value)
    if memo is not None and key in memo:
        return memo[key]
    local = render._context(
        documents.parse({"table": kind, "data": value["data"]}, ctx.root),
        ctx.root,
        ctx.workspace,
    )
    if memo is not None:
        reads = {}
        original = local.read

        batch = memo.get(("quantities", key), set())

        def read(extractor, **selection):
            wanted = None
            if extractor is extract.endpoint_values and batch:
                wanted = list(selection["quantities"])
                selection = {**selection, "quantities": sorted(batch | set(wanted))}
            name = json.dumps(
                [extractor.__module__, extractor.__qualname__, selection],
                sort_keys=True,
                default=str,
            )
            if name not in reads:
                reads[name] = original(extractor, **selection)
            frame = reads[name]
            return (frame if wanted is None else frame[frame.quantity.isin(wanted)]).copy()

        local.read = read
        memo[key] = local
    return local


def _read(value, ctx, memo=None):
    """Read a cell: its text, number, spread, count and sampling unit."""
    kind = value["kind"]
    if kind == "text":
        return value.get("text", ""), None, None, 0, "manual"
    if value.get("missing_experiment"):
        raise ValueError(
            f"This row has no experiment labelled {value['missing_experiment']!r}."
        )
    if value.get("runs") and kind not in {"metric", "hyperparameter"}:
        raise ValueError("Run IDs select metric or hyperparameter cells.")
    if (value.get("per") or value.get("divide_by", 1) != 1) and kind != "metric":
        raise ValueError("Ratios and unit divisions apply to metric cells.")
    local = _context(value, ctx, memo)
    if kind == "property":
        return _property(value, local)
    if kind == "field":
        return _field(value, local)
    selection = SelectionParams(
        scope=value["scope"],
        where=value.get("where", {}),
        configs=value.get("configs", []),
        outer_folds=value.get("outer_folds", []),
        winner_only=value.get("winner_only", False),
    )
    if kind == "hyperparameter":
        return _hyperparameter(value, local, selection)
    return _metric(value, local, selection)


def _field(value, local):
    """Read a cell from a column of an imported records table."""
    field = value.get("field", "")
    if field not in local.records:
        raise ValueError("Choose a recorded field.")
    frame = local.records
    for column, wanted in value.get("where", {}).items():
        if column not in frame:
            raise ValueError(f"Recorded field filter {column!r} is unavailable.")
        frame = frame[
            frame[column].isin(wanted if isinstance(wanted, list) else [wanted])
        ]
    if value.get("spread", "none") != "none":
        raise ValueError(
            "Record fields have no declared sampling units; use metric observations for uncertainty."
        )
    statistic = value.get("statistic", "unique")
    return (*_statistic(frame[field].dropna(), statistic, value), "records")


def _metric(value, local, selection):
    """Read a metric from the stored aggregates or from the selected runs."""
    quantity = value.get("quantity", "")
    if not quantity:
        raise ValueError("Choose a metric.")
    split = local.input_schema.get("quantities", {}).get(quantity, {}).get("split")
    if selection.scope == "model_selection" and (
        split == "test" or quantity.split(":")[-1].casefold().startswith("test_")
    ):
        raise ValueError("Test metrics are unavailable for model-selection cells.")
    if quantity.startswith("assessment:"):
        read = _stored_assessment
    elif local.input_schema.get("kind") == "summary":
        read = _stored_summary
    else:
        return _run_values(value, local, selection)
    if value.get("per") or value.get("runs"):
        raise ValueError("Stored aggregates have no per-run values to select or divide.")
    return read(value, local, selection)


def _stored_assessment(value, local, selection):
    """Read a mean that MLWiz stored in ``assessment_results.json``."""
    if selection.scope != "final_runs":
        raise ValueError("Assessment aggregates belong to final runs.")
    if (
        selection.where
        or selection.configs
        or selection.outer_folds
        or selection.winner_only
    ):
        raise ValueError(
            "Assessment aggregates cannot be filtered by runs; select a run metric instead."
        )
    frame = assessment_points(local, value["quantity"])
    if len(frame) != 1:
        raise ValueError("Select exactly one experiment with a recorded assessment.")
    if value.get("spread", "none") not in {"none", "stored", "std"}:
        raise ValueError("Assessment cells retain their recorded standard deviation.")
    row = frame.iloc[0]
    return _reported(value, row["value"], row["std"], None)


def _stored_summary(value, local, selection):
    """Read the only row of an imported summary that matches the filters."""
    frame = pd.concat(
        [source.frame for source in local.measurements], ignore_index=True
    )
    frame = frame[
        frame.scope.eq(selection.scope) & frame.quantity.eq(value["quantity"])
    ]
    frame = restrict(frame, local, selection, [])
    if selection.outer_folds:
        frame = frame[frame.outer_fold.isin(selection.outer_folds)]
    if selection.scope == "model_selection" and selection.configs:
        frame = frame[frame.config.isin(selection.configs)]
    if len(frame) != 1:
        raise ValueError(
            "Choose filters identifying one stored summary; summaries are never averaged again."
        )
    row = frame.iloc[0]
    if value.get("statistic", "mean") != "mean":
        raise ValueError(
            "A stored summary exposes its supplied mean, spread and count."
        )
    if value.get("spread", "none") not in {"none", "stored", row.spread_type}:
        raise ValueError("Requested uncertainty differs from the stored summary.")
    return _reported(value, row["mean"], row["spread_value"], int(row["n"]))


def _reported(value, mean, spread, count):
    """Cell of a mean and spread that were stored, so they are not computed again."""
    divisor = value.get("divide_by", 1)
    mean, spread = float(mean) / divisor, float(spread) / divisor
    show_spread = value.get("spread", "none") != "none"
    text = format_value(
        mean, spread, value.get("decimals", 2), show_spread, value.get("style", "±")
    )
    return text, mean, spread if show_spread else None, count, "reported"


def _run_values(value, local, selection):
    """Compute a statistic over the selected runs, or over the means of the outer folds."""
    configs = selection
    if selection.scope == "model_selection" and selection.where:
        configs = _matching_configs(local, selection)
    frame = _endpoints(value["quantity"], value, local, selection, configs)
    if value.get("per"):
        keys = [key for key in extract.RUN_KEYS if key in frame]
        denominator = _endpoints(value["per"], value, local, selection, configs)
        frame = frame.merge(
            denominator[keys + ["value"]], on=keys, suffixes=("", "_per")
        )
        frame = frame[frame.value_per.ne(0)]
        frame["value"] = frame.value / frame.value_per
    frame = frame.assign(value=frame.value / value.get("divide_by", 1))
    unit = value.get("unit", "auto")
    if unit == "auto":
        unit = "outer_fold" if frame.outer_fold.nunique() > 1 else "run"
    if unit == "outer_fold":
        frame = aggregate.summarize(
            frame, ["source", "outer_fold"], spread="none"
        ).rename(columns={"mean": "value"})
    return (*_statistic(frame["value"], value.get("statistic", "mean"), value), unit)


def _matching_configs(local, selection):
    """Replace the hyperparameter filters with the configurations they match, to read only those."""
    runs = local.read(
        extract.runs_table, scope=selection.scope, **run_filter(selection)
    )
    configs = restrict(runs, local, selection, []).config.dropna()
    if configs.empty:
        raise ValueError("No model-selection runs match the hyperparameter filters.")
    return dataclasses.replace(
        selection, configs=sorted({int(config) for config in configs})
    )


def _endpoints(quantity, value, local, selection, configs):
    """Values of a quantity for the selected runs; only the runs of ``configs`` are read."""
    frame = local.read(
        extract.endpoint_values,
        quantities=[quantity],
        scope=selection.scope,
        at=value.get("at", "best"),
        **run_filter(configs),
    )
    frame = restrict(frame, local, selection, []).dropna(subset=["value"])
    if value.get("runs"):
        frame = frame[frame.run.isin(value["runs"])]
    return frame


def _number(item):
    return isinstance(item, (int, float)) and not isinstance(item, bool)


def _property(value, local):
    name = value.get("path", "")
    if not name:
        raise ValueError("Choose an experiment property.")
    found = []
    for source in local.require_sources():
        item = profile.experiment_profile(source.path).get(name)
        if item is not None and item.value not in found:
            found.append(item.value)
    if not found:
        raise ValueError(f"Experiment property {name!r} is not recorded.")
    number = found[0] if len(found) == 1 and _number(found[0]) else None
    return ", ".join(profile.text(item) for item in found), number, None, len(found), "experiment"


def _hyperparameter(value, local, selection):
    path = value.get("path", "").removeprefix("hp:").removeprefix("hp.")
    if not path:
        raise ValueError("Choose a hyperparameter.")
    column = "hp." + path
    frame = local.read(
        extract.runs_table, scope=selection.scope, **run_filter(selection)
    )
    frame = restrict(frame, local, selection, [column])
    if value.get("runs"):
        frame = frame[frame.run.isin(value["runs"])]
    if column not in frame:
        raise ValueError(f"Hyperparameter {path!r} is unavailable.")
    nulls = extract.explicit_nulls(frame, column)
    recorded = frame[column].notna() | nulls
    if not recorded.any():
        raise ValueError(
            f"Hyperparameter {path!r} is not recorded for the selected runs."
        )
    values = list(dict.fromkeys(frame.loc[frame[column].notna(), column].tolist()))
    if value.get("values") == "tried" and all(_number(item) for item in values):
        values = sorted(values)
    texts = [profile.text(item) for item in values] + ([NULL_TEXT] if nulls.any() else [])
    number = values[0] if len(values) == 1 and not nulls.any() and _number(values[0]) else None
    return ", ".join(texts), number, None, int(recorded.sum()), "run"


def _statistic(values, statistic, value):
    if values.empty:
        raise ValueError("No matching values.")
    if statistic == "unique":
        unique = list(dict.fromkeys(str(item) for item in values))
        return ", ".join(unique), None, None, len(values)
    if statistic == "first":
        return str(values.iloc[0]), None, None, len(values)
    if statistic == "count":
        return str(len(values)), len(values), None, len(values)
    numeric = pd.to_numeric(values, errors="raise").dropna()
    if numeric.empty:
        raise ValueError("No numeric values.")
    spread = value.get("spread", "none")
    if statistic == "mean":
        if spread == "stored":
            raise ValueError("Choose an uncertainty convention for run observations.")
        result = aggregate.summarize(
            pd.DataFrame({"value": numeric}), [], spread=spread
        ).iloc[0]
        mean, width = float(result["mean"]), float(result.spread)
        return (
            format_value(
                mean,
                width,
                value.get("decimals", 2),
                spread != "none" and len(numeric) > 1,
                value.get("style", "±"),
            ),
            mean,
            width if spread != "none" else None,
            int(result.n),
        )
    if spread != "none":
        raise ValueError(
            "Uncertainty is displayed with a mean; choose no spread for other statistics."
        )
    if statistic == "std" and len(numeric) < 2:
        raise ValueError("Sample standard deviation needs at least two units.")
    answer = {
        "median": numeric.median,
        "min": numeric.min,
        "max": numeric.max,
        "sum": numeric.sum,
        "std": lambda: numeric.std(ddof=1),
    }[statistic]()
    return (
        format_value(answer, None, value.get("decimals", 2), False),
        float(answer),
        None,
        len(numeric),
    )


def data(ctx, params):
    validate(params, ctx.root)
    records = []
    cache, memo = {}, {}
    columns = {column["id"]: column for column in params.columns}
    for row in params.rows:
        for column in params.columns:
            value = effective(row, column, ctx.data_selection)
            if value["kind"] == "metric" and value.get("quantity", "")[:11] != "assessment:":
                wanted = memo.setdefault(("quantities", _context_key(value)), set())
                wanted.update(item for item in (value.get("quantity"), value.get("per")) if item)

    def read(row, value):
        if value["kind"] == "row_label":
            return (row.get("name", row["id"]), None, None, 0, "manual")
        key = json.dumps(value, sort_keys=True, default=str)
        if key not in cache:
            cache[key] = _read(value, ctx, memo)
        return cache[key]

    def group(row, column_id):
        value = effective(row, columns[column_id], ctx.data_selection)
        value.pop("relative_to", None)
        try:
            return read(row, value)[0]
        except (ValueError, LookupError, OSError, KeyError):
            return None

    def relative(row, column, value):
        reference = value.pop("relative_to")
        text, number, _, count, unit = read(row, value)
        label = group(row, reference)
        base = next(item for item in params.rows if group(item, reference) == label)
        baseline = effective(base, column, ctx.data_selection)
        baseline.pop("relative_to", None)
        denominator = read(base, baseline)[1]
        if number is None or not denominator:
            raise ValueError(
                "A relative value needs numbers here and in the first row of its group."
            )
        ratio = number / denominator
        return (
            format_value(ratio, None, value.get("decimals", 2), False),
            ratio,
            None,
            count,
            unit,
        )

    for row in params.rows:
        for column in params.columns:
            value = effective(row, column, ctx.data_selection)
            try:
                if "relative_to" in value:
                    result = relative(row, column, value)
                else:
                    result = read(row, value)
                text, number, spread, count, unit = result
                error = ""
            except (ValueError, LookupError, OSError, KeyError) as failure:
                if params.strict:
                    raise
                text, number, spread, count, unit, error = (
                    "Unavailable",
                    None,
                    None,
                    0,
                    "",
                    str(failure),
                )
            records.append(
                {
                    "row": row["id"],
                    "column": column["id"],
                    "text": text,
                    "value": number,
                    "spread": spread,
                    "n": count,
                    "unit": unit,
                    "kind": value["kind"],
                    "scope": value.get("scope", ""),
                    "quantity": value.get(
                        "quantity", value.get("path", value.get("field", ""))
                    ),
                    "selection": json.dumps(
                        {
                            key: value[key]
                            for key in [
                                "data",
                                "where",
                                "configs",
                                "outer_folds",
                                "runs",
                                "winner_only",
                                "at",
                                "statistic",
                                "spread",
                                "unit",
                                "per",
                                "divide_by",
                            ]
                            if key in value
                        },
                        sort_keys=True,
                    ),
                    "error": error,
                }
            )
    return pd.DataFrame(
        records,
        columns=[
            "row",
            "column",
            "text",
            "value",
            "spread",
            "n",
            "unit",
            "kind",
            "scope",
            "quantity",
            "selection",
            "error",
        ],
    )


def table(frame, params, ctx):
    row_names = {row["id"]: row.get("name", row["id"]) for row in params.rows}
    column_names = {
        column["id"]: column.get("name", column["id"]) for column in params.columns
    }
    for _, record in frame.iterrows():
        if record["error"]:
            ctx.warn(
                f"{row_names.get(record['row'], record['row'])} / {column_names.get(record['column'], record['column'])}: {record['error']}"
            )
    records = []
    lookup = {(row["row"], row["column"]): row["text"] for _, row in frame.iterrows()}
    for row in params.rows:
        records.append(
            {
                column.get("name") or column["id"]: lookup.get(
                    (row["id"], column["id"]), ""
                )
                for column in params.columns
            }
        )
    return pd.DataFrame(
        records,
        columns=[column.get("name") or column["id"] for column in params.columns],
    )


def from_records(frame):
    columns = [
        {
            "id": f"column_{index + 1}",
            "name": str(name),
            "value": {"kind": "row_label" if index == 0 else "text"},
        }
        for index, name in enumerate(frame.columns)
    ]
    rows = [
        {
            "id": f"row_{index + 1}",
            "name": str(record.iloc[0]) if len(record) else f"Row {index + 1}",
            "data": {},
            "cells": {
                column["id"]: str(record.iloc[pos])
                if pd.notna(record.iloc[pos])
                else ""
                for pos, column in enumerate(columns)
                if pos > 0
            },
        }
        for index, (_, record) in enumerate(frame.iterrows())
    ]
    return {
        "table": "comparison",
        "data": {},
        "options": {"rows": rows, "columns": columns},
    }
