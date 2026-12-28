"""Shared table inputs, presentation and image rendering.

Presentation never changes the source measurements or silently aggregates
precomputed values. A pivot requires unique cells.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re

import pandas as pd

DEFAULTS = {
    "columns": [],
    "labels": {},
    "formats": {},
    "where": {},
    "search": "",
    "sort": [],
    "group_by": [],
    "pivot": {},
    "transpose": False,
    "limit": 0,
    "caption": "",
    "font_size": 9,
    "row_height": 1.4,
    "striped": True,
}
_FORMATS = {"decimals", "style", "prefix", "suffix", "align", "highlight"}
_STYLES = {"plain", "thousands", "millions", "percent", "scientific"}
_NUMBER = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
_VALUE = re.compile(
    r"^" + _NUMBER + r"(?:\s*(?:±\s*" + _NUMBER + r"|\(\s*" + _NUMBER + r"\s*\)))?$"
)


def schema():
    """Common presentation schema, exposed for every registered table."""
    types = {
        list: "array",
        dict: "object",
        str: "string",
        bool: "boolean",
        int: "integer",
        float: "number",
    }
    properties = {
        name: {"type": types[type(default)], "default": copy.deepcopy(default)}
        for name, default in DEFAULTS.items()
    }
    for name in ("columns", "group_by"):
        properties[name]["items"] = {"type": "string"}
    properties["formats"]["description"] = (
        "Column name to decimals, style, prefix, suffix, align and highlight."
    )
    properties["pivot"]["description"] = (
        "Distinct rows, columns and value names; cells must be unique."
    )
    return {"type": "object", "properties": properties, "additionalProperties": False}


def validate(payload=None):
    if payload is None:
        return {}
    if not isinstance(payload, dict) or set(payload) - set(DEFAULTS):
        raise ValueError("Unknown table presentation fields or invalid object.")
    value = copy.deepcopy(payload)
    for name in ("columns", "group_by"):
        items = value.get(name, [])
        if (
            not isinstance(items, list)
            or any(not isinstance(item, str) for item in items)
            or len(set(items)) != len(items)
        ):
            raise ValueError(f"presentation.{name} must contain distinct column names.")
    for name in ("labels", "formats", "where", "pivot"):
        if not isinstance(value.get(name, {}), dict):
            raise ValueError(f"presentation.{name} must be an object.")
    if any(not isinstance(label, str) for label in value.get("labels", {}).values()):
        raise ValueError("Column labels must be text.")
    for name in ("search", "caption"):
        if not isinstance(value.get(name, ""), str):
            raise ValueError(f"presentation.{name} must be text.")
    for name in ("transpose", "striped"):
        if not isinstance(value.get(name, DEFAULTS[name]), bool):
            raise ValueError(f"presentation.{name} must be true or false.")
    limit = value.get("limit", 0)
    if type(limit) is not int or not 0 <= limit <= 100000:
        raise ValueError("Table row limit must be an integer between 0 and 100000.")
    for name, low, high in (("font_size", 4, 30), ("row_height", 0.5, 4)):
        number = value.get(name, DEFAULTS[name])
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not low <= number <= high
        ):
            raise ValueError(f"{name} must be between {low} and {high}.")
    if not isinstance(value.get("sort", []), list):
        raise ValueError("Table sort must be a list.")
    for item in value.get("sort", []):
        if (
            not isinstance(item, dict)
            or set(item) - {"column", "direction"}
            or not isinstance(item.get("column"), str)
            or item.get("direction", "ascending") not in {"ascending", "descending"}
        ):
            raise ValueError(
                "Sort entries need a column and ascending/descending direction."
            )
    pivot = value.get("pivot", {})
    if set(pivot) - {"rows", "columns", "value"} or any(
        not isinstance(pivot.get(key, ""), str) for key in ("rows", "columns", "value")
    ):
        raise ValueError("Pivot needs rows, columns and value column names.")
    if pivot and not all(key in pivot for key in ("rows", "columns", "value")):
        raise ValueError("Choose all three pivot columns.")
    for column, options in value.get("formats", {}).items():
        if (
            not isinstance(column, str)
            or not isinstance(options, dict)
            or set(options) - _FORMATS
        ):
            raise ValueError("Unknown per-column formatting option.")
        if "decimals" in options and (
            type(options["decimals"]) is not int or not 0 <= options["decimals"] <= 12
        ):
            raise ValueError("Column decimals must be between 0 and 12.")
        if (
            options.get("style", "plain") not in _STYLES
            or options.get("align", "left") not in {"left", "center", "right"}
            or options.get("highlight", "") not in {"", "min", "max"}
        ):
            raise ValueError("Invalid column style, alignment or highlight.")
        if any(
            not isinstance(options.get(key, ""), str) for key in ("prefix", "suffix")
        ):
            raise ValueError("Column prefix and suffix must be text.")
    return value


def number(value):
    match = _VALUE.fullmatch(str(value).strip())
    if not match:
        return None
    return float(match.group(1)), next(
        (float(item) for item in match.groups()[1:] if item is not None), None
    )


def columns_info(frame):
    result = []
    for column in frame.columns:
        values = frame[column].dropna().drop_duplicates().tolist()
        values = [item.item() if hasattr(item, "item") else item for item in values]
        result.append(
            {
                "name": str(column),
                "numeric": any(number(item) is not None for item in values),
                "values": values[:200],
                "truncated": len(values) > 200,
            }
        )
    return result


def _check_columns(frame, names):
    missing = set(names) - set(frame.columns)
    if missing:
        raise ValueError(f"Table columns are unavailable: {sorted(missing)}")


def _format(value, options):
    parsed = number(value)
    if parsed is None:
        return str(value) if value is not None and not pd.isna(value) else "–"
    mean, spread = parsed
    style = options.get("style", "plain")
    scale = {"thousands": 1e3, "millions": 1e6, "percent": 0.01}.get(style, 1)
    suffix = {"thousands": "k", "millions": "M", "percent": "%"}.get(style, "")

    def write(item):
        decimals = options.get("decimals", 2)
        return (
            f"{item / scale:.{decimals}e}"
            if style == "scientific"
            else f"{item / scale:.{decimals}f}{suffix}"
        )

    text = write(mean)
    if spread is not None:
        text += (
            (" (" + write(spread) + ")") if "(" in str(value) else " ± " + write(spread)
        )
    return options.get("prefix", "") + text + options.get("suffix", "")


def configure(source, payload=None):
    """Lay out a table as its presentation asks, without changing the ``source`` table.

    The attributes of the result tell which cells are bold, by row position and
    column label, and how to align the columns.
    """
    p = {**copy.deepcopy(DEFAULTS), **validate(payload)}
    frame = source.copy().reset_index(drop=True)
    bold = pd.DataFrame(False, index=frame.index, columns=frame.columns)
    for row, column in source.attrs.get("bold", []):
        if row in bold.index and column in bold:
            bold.loc[row, column] = True
    if p["pivot"]:
        frame, bold = _pivot(frame, bold, p["pivot"])
    config_columns = columns_info(frame)
    _check_columns(
        frame, list(p["where"]) + p["group_by"] + [item["column"] for item in p["sort"]]
    )
    frame = _filter(frame, p["where"], p["search"])
    frame = _sort(frame, p["group_by"], p["sort"])
    if p["columns"]:
        _check_columns(frame, p["columns"])
        frame = frame[p["columns"]]
    if p["limit"]:
        frame = frame.head(p["limit"])
    bold = bold.loc[frame.index, frame.columns]
    _apply_formats(frame, bold, p["formats"])
    if p["transpose"]:
        frame, bold = _transpose(frame, bold, p["labels"])
    labels = {
        column: p["labels"].get(str(column), str(column)) for column in frame.columns
    }
    if len(set(labels.values())) != len(labels):
        raise ValueError("Displayed table column labels must be distinct.")
    cells = [
        (position, labels[column])
        for position, (_, row) in enumerate(bold.iterrows())
        for column in frame.columns
        if row[column]
    ]
    frame = frame.rename(columns=labels).reset_index(drop=True)
    frame.attrs = {
        "bold": cells,
        "presentation": p,
        "config_columns": config_columns,
        "alignments": {
            labels.get(name, name): opts.get("align", "left")
            for name, opts in p["formats"].items()
        },
    }
    return frame


def _pivot(frame, bold, pivot):
    """Show the values of a column in a grid; bold cells keep their emphasis."""
    rows, columns, value = [pivot[key] for key in ("rows", "columns", "value")]
    _check_columns(frame, [rows, columns, value])
    if len({rows, columns, value}) != 3 or frame.duplicated([rows, columns]).any():
        raise ValueError(
            "Pivot cells must be unique; choose distinct row, column and value fields. No implicit averaging is performed."
        )
    grid = frame.pivot(index=rows, columns=columns, values=value).reset_index()
    grid.columns = [str(column) for column in grid.columns]
    grid_bold = pd.DataFrame(False, index=grid.index, columns=grid.columns)
    for _, record in frame[bold[value]].iterrows():
        grid_bold.loc[grid[rows].eq(record[rows]), str(record[columns])] = True
    return grid, grid_bold


def _filter(frame, where, search):
    """Keep the rows with the wanted values that contain the searched text."""
    for column, wanted in where.items():
        values = wanted if isinstance(wanted, list) else [wanted]
        frame = frame[frame[column].isin(values)]
    if search:
        matches = frame.astype(str).apply(
            lambda column: column.str.contains(search, case=False, regex=False)
        )
        frame = frame[matches.any(axis=1)]
    return frame


def _sort(frame, group_by, sort):
    """Sort by groups, then by the other columns; numbers with a spread sort by their mean."""
    ascending = {
        item["column"]: item.get("direction", "ascending") != "descending"
        for item in sort
    }
    order = list(dict.fromkeys([*group_by, *ascending]))
    if not order:
        return frame
    keys = pd.DataFrame(index=frame.index)
    for column in order:
        if all(number(item) is not None for item in frame[column].dropna()):
            keys[column] = _means(frame[column])
        else:
            keys[column] = frame[column].map(
                lambda item: str(item).casefold() if pd.notna(item) else None
            )
    keys = keys.sort_values(
        order,
        ascending=[ascending.get(column, True) for column in order],
        kind="stable",
        na_position="last",
    )
    return frame.loc[keys.index]


def _means(values):
    """Numbers of a column, without their spread; NaN where there is none."""
    return values.map(number).map(
        lambda item: item[0] if item is not None else float("nan")
    )


def _apply_formats(frame, bold, formats):
    """Format the columns of ``frame``, and mark their best values in ``bold``."""
    for column, options in formats.items():
        if column not in frame:
            continue
        direction = options.get("highlight", "")
        means = _means(frame[column])
        if direction and means.notna().any():
            best = means.min() if direction == "min" else means.max()
            bold.loc[means.eq(best), column] = True
        if any(key in options for key in ("decimals", "style", "prefix", "suffix")):
            frame[column] = frame[column].map(
                lambda value, options=options: _format(value, options)
            )


def _transpose(frame, bold, labels):
    """Swap rows and columns; the first column contains the labels of the old columns."""
    names = [labels.get(str(name), str(name)) for name in frame.columns]
    frame, bold = frame.T, bold.T
    frame.insert(0, "Column", names)
    bold.insert(0, "Column", False)
    frame = frame.reset_index(drop=True)
    bold = bold.reset_index(drop=True)
    frame.columns = bold.columns = [str(column) for column in frame.columns]
    return frame, bold


def import_records(workspace, name, frame, provenance=None, schema=None):
    from mlwiz.analysis import extract, render

    if (
        not len(frame.columns)
        or frame.columns.duplicated().any()
        or any(not isinstance(col, str) for col in frame.columns)
    ):
        raise ValueError("Record tables need unique text column names.")
    inferred = {
        "version": 1,
        "kind": "records",
        "columns": {
            col: {
                "type": "boolean"
                if pd.api.types.is_bool_dtype(frame[col])
                else "number"
                if pd.api.types.is_numeric_dtype(frame[col])
                else "string",
                "label": col,
            }
            for col in frame.columns
        },
    }
    if schema is not None:
        if (
            schema.get("version") != 1
            or schema.get("kind") != "records"
            or set(schema) - {"version", "kind", "columns"}
        ):
            raise ValueError(
                "A records schema needs version 1, kind records and declared columns."
            )
        if set(schema.get("columns", {})) != set(frame.columns):
            raise ValueError("Records schema columns must match the imported table.")
        frame = frame.copy()
        for column, description in schema["columns"].items():
            kind = description.get("type")
            if kind not in {"string", "number", "boolean"}:
                raise ValueError("Records columns must be string, number or boolean.")
            if kind == "number":
                frame[column] = pd.to_numeric(frame[column].replace("", None))
            elif kind == "string":
                frame[column] = frame[column].map(
                    lambda value: str(value) if pd.notna(value) else None
                )
            elif not frame[column].dropna().isin([True, False]).all():
                raise ValueError("Boolean columns must contain true/false values.")
        schema = {
            **schema,
            "columns": {
                column: copy.deepcopy(schema["columns"][column])
                for column in frame.columns
            },
        }
    else:
        schema = inferred
    key = render.evaluation_key(
        "artifact." + name, {}, extract.Source(name, workspace.root)
    )
    return workspace.write_evaluation(
        "artifact." + name,
        key,
        frame,
        {
            "kind": "artifact",
            "name": name,
            "schema": schema,
            "provenance": provenance or {},
            "nulls": {
                column: [
                    int(index)
                    for index, value in enumerate(frame[column])
                    if pd.isna(value)
                ]
                for column in frame.columns
                if frame[column].isna().any()
            },
        },
    )


def load_records(workspace, reference):
    from mlwiz.analysis import extract, render

    if not workspace or reference.get("kind") != "artifact":
        raise ValueError("A records table needs an imported artifact.")
    name = reference["name"]
    storage = "artifact." + name
    key = render.evaluation_key(storage, {}, extract.Source(name, workspace.root))
    csv, meta = workspace.evaluation_paths(storage, key)
    metadata = json.loads(meta.read_text())
    schema = metadata["schema"]
    if schema.get("kind") != "records":
        raise ValueError("Choose a records-table source for this table type.")
    frame = pd.read_csv(
        csv,
        header=None,
        skiprows=1,
        names=list(schema["columns"]),
        keep_default_na=False,
        dtype={
            name: str
            for name, desc in schema["columns"].items()
            if desc["type"] == "string"
        },
    )
    for column, description in schema["columns"].items():
        if description["type"] == "number":
            frame[column] = pd.to_numeric(frame[column].replace("", None))
    for column, positions in metadata.get("nulls", {}).items():
        frame.loc[positions, column] = None
    _check_columns(frame, reference.get("where", {}))
    for column, wanted in reference.get("where", {}).items():
        frame = frame[
            frame[column].isin(wanted if isinstance(wanted, list) else [wanted])
        ]
    return (
        frame,
        schema,
        hashlib.sha256(csv.read_bytes() + meta.read_bytes()).hexdigest(),
    )


def is_records(workspace, reference):
    from mlwiz.analysis import extract, render

    if not workspace or reference.get("kind") != "artifact":
        return False
    name = reference["name"]
    storage = "artifact." + name
    key = render.evaluation_key(storage, {}, extract.Source(name, workspace.root))
    _, meta = workspace.evaluation_paths(storage, key)
    try:
        return json.loads(meta.read_text()).get("schema", {}).get("kind") == "records"
    except (OSError, ValueError):
        return False


def record_context(frame, schema):
    result = {}
    result.update(
        scope="final_runs",
        sources=["Recorded table"],
        outer_folds=[],
        configs=[],
        runs=len(frame),
        has_model_selection=False,
        quantities=[],
        histories=[],
        results=[],
        quantity_info=[],
        hyperparameters=[],
        numeric_hyperparameters=[],
        varying_hyperparameters=[],
        groupings=list(frame.columns),
        data_splits={},
        defaults={"table_columns": list(frame.columns)},
        requirements={},
        data_filters=[
            {
                "name": column["name"],
                "label": column["name"],
                "values": column["values"],
            }
            for column in columns_info(frame)
        ],
    )
    from mlwiz.analysis import registry

    result["requirements"] = {
        routine.name: (
            []
            if routine.name == "records"
            else ["Choose an experiment or measurement source for this routine."]
        )
        for routine in registry.routines()
    }
    return result


def figure(table, max_rows=80):
    from mlwiz.analysis import render

    matplotlib, Figure = render._matplotlib()
    p = table.attrs.get("presentation", DEFAULTS)
    import textwrap

    shown = table.head(max_rows).fillna("–")
    widths = [
        max([len(str(col))] + [len(str(value)) for value in shown[col]])
        for col in shown.columns
    ]
    width = min(
        30, max(4, sum(min(value, 45) for value in widths) * p["font_size"] * 0.009)
    )
    wrap_widths = [min(45, max(8, value)) for value in widths]
    headers = [
        textwrap.fill(str(name), width=wrap_widths[index])
        for index, name in enumerate(shown.columns)
    ]
    cells = [
        [
            textwrap.fill(str(value), width=wrap_widths[index])
            for index, value in enumerate(row)
        ]
        for row in shown.itertuples(index=False, name=None)
    ]
    weights = [max([text.count("\n") + 1 for text in headers] or [1])]
    weights += [max([text.count("\n") + 1 for text in row] or [1]) for row in cells]
    height = max(1, (sum(weights) + 2) * p["font_size"] * 0.025 * p["row_height"])
    with (
        render._RENDER_LOCK,
        matplotlib.rc_context({"text.usetex": False, "text.parse_math": False}),
    ):
        result = Figure(figsize=(width, height), layout="constrained")
        result._mlwiz_rc = {"text.usetex": False, "text.parse_math": False}
        ax = result.add_subplot()
        ax.set_axis_off()
        if len(shown.columns) and not shown.empty:
            artist = ax.table(
                cellText=cells,
                colLabels=headers,
                colWidths=[value / sum(wrap_widths) for value in wrap_widths],
                loc="center",
                cellLoc="left",
            )
            artist.auto_set_font_size(False)
            artist.set_fontsize(p["font_size"])
            artist.scale(1, p["row_height"])
            bold = set(tuple(item) for item in table.attrs.get("bold", []))
            for (row, column), cell in artist.get_celld().items():
                cell.set_height(0.85 * weights[row] / sum(weights))
                cell.set_edgecolor("#d6dde3")
                cell.set_linewidth(0.4)
                if row == 0:
                    cell.set_facecolor("#e8eef3")
                    cell.get_text().set_weight("bold")
                elif p["striped"] and row % 2 == 0:
                    cell.set_facecolor("#f4f7f9")
                if row and (row - 1, str(shown.columns[column])) in bold:
                    cell.get_text().set_weight("bold")
                cell.get_text().set_horizontalalignment(
                    table.attrs.get("alignments", {}).get(
                        str(shown.columns[column]), "left"
                    )
                )
        if shown.empty:
            ax.text(
                0.5,
                0.5,
                "No matching rows",
                ha="center",
                va="center",
                fontsize=p["font_size"],
            )
        if p["caption"]:
            ax.set_title(p["caption"], fontsize=p["font_size"] + 1, wrap=True)
        if len(table) > max_rows:
            result.text(
                0.01,
                0.01,
                f"Showing {max_rows} of {len(table)} rows; text and CSV exports contain all rows.",
                fontsize=8,
            )
        return result
