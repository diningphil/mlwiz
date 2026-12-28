"""Versioned, typed DataFrame inputs shared by evaluators and existing routines.

The workspace's evaluation CSV + JSON format is reused for imported artifacts.
No Python is accepted in specs and importing an input never evaluates a model.
"""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlwiz.analysis import extract

SCHEMA_VERSION = 1
SUPPORTED = {"curves", "distribution", "sweep", "scatter", "heatmap", "summary", "pareto_front"}
SPREAD_TYPES = {"std", "sample_std", "sem", "ci95", "none", "reported"}
# Besides those that identify a run
_RESERVED_COLUMNS = {
    "quantity", "value", "mean", "n", "spread_type", "spread_value", "x", "epoch", "origin"
}


def descriptor(value: Any) -> dict:
    """Validate the code-free input reference of a plot/table spec."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("input must be an object.")
    unknown = set(value) - {"kind", "name", "params", "x", "where"}
    if unknown:
        raise ValueError(f"Unknown input fields: {sorted(unknown)}")
    if value.get("kind") not in {"artifact", "evaluation"}:
        raise ValueError("input.kind must be artifact or evaluation.")
    if not isinstance(value.get("name"), str) or not value["name"]:
        raise ValueError("input.name must be a nonempty string.")
    for key in ("params", "where"):
        if not isinstance(value.get(key, {}), dict):
            raise ValueError(f"input.{key} must be an object.")
    if not isinstance(value.get("x", ""), str):
        raise ValueError("input.x must name a coordinate.")
    return copy.deepcopy(value)


def validate(frame: pd.DataFrame, schema: dict) -> tuple[pd.DataFrame, dict]:
    """Validate observations or summaries without guessing their statistical meaning.

    Returns a normalized copy of both; the arguments do not change.
    """
    schema = _checked_schema(schema)
    frame = frame.copy()
    _check_identities(frame, schema)
    _convert_numbers(frame, schema)
    _check_spreads(frame, schema)
    _check_sampling(frame, schema)
    _check_duplicates(frame, schema)
    _check_splits(frame, schema)
    return extract.normalize_keys(frame), schema


def _dimensions(schema: dict) -> dict:
    """Coordinates and groups of a schema, with their metadata."""
    return {**schema["coordinates"], **schema["groups"]}


def _checked_schema(schema: dict) -> dict:
    """Return a copy of a schema with all its sections, or raise an error if it is not valid."""
    if not isinstance(schema, dict) or schema.get("version") != SCHEMA_VERSION:
        raise ValueError("Input schema requires version: 1.")
    schema = copy.deepcopy(schema)
    if schema.get("kind") not in {"observations", "summary"}:
        raise ValueError("Input schema kind must be observations or summary.")
    for name in ("coordinates", "groups", "quantities"):
        if not isinstance(schema.get(name, {}), dict):
            raise ValueError(f"Schema {name} must be a mapping of names to metadata.")
        schema.setdefault(name, {})
    if not schema["quantities"]:
        raise ValueError("Declare at least one quantity.")
    dimensions = _dimensions(schema)
    for name, metadata in {**dimensions, **schema["quantities"]}.items():
        if not isinstance(metadata, dict):
            raise ValueError(f"Metadata for {name} must be an object.")
    if set(schema["coordinates"]) & set(schema["groups"]) or set(
        dimensions
    ) & _RESERVED_COLUMNS.union(extract.RUN_KEYS):
        raise ValueError(
            "Coordinate/group names must be distinct and cannot use reserved columns."
        )
    for name, metadata in dimensions.items():
        if not isinstance(name, str) or not name or name.startswith("hp."):
            raise ValueError(
                "Coordinate/group names must be nonempty strings without the hp. prefix."
            )
        if "ticks" in metadata:
            _check_ticks(metadata["ticks"])
        if metadata.get("type") not in {"number", "string"}:
            raise ValueError(f"Declare type number or string for {name}.")
    return schema


def _check_ticks(ticks: Any) -> None:
    """Coordinate ticks are text labels at finite positions."""
    if not isinstance(ticks, dict) or not all(
        isinstance(label, str) for label in ticks.values()
    ):
        raise ValueError("Coordinate ticks must map numeric positions to text labels.")
    try:
        finite = all(np.isfinite(float(position)) for position in ticks)
    except (TypeError, ValueError):
        finite = False
    if not finite:
        raise ValueError("Coordinate tick positions must be finite numbers.")


def _check_identities(frame: pd.DataFrame, schema: dict) -> None:
    """Each row must tell its source, scope, fold, quantity, coordinates and groups.

    Sources are converted to text in ``frame``.
    """
    identities = ["source", "scope", "outer_fold", "quantity"]
    dimensions = list(_dimensions(schema))
    values = (
        ["run", "value"]
        if schema["kind"] == "observations"
        else ["mean", "n", "spread_type", "spread_value"]
    )
    missing = {*identities, *dimensions, *values} - set(frame)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")
    if frame[dimensions].isna().any().any():
        raise ValueError("Declared coordinates and groups cannot be missing.")
    frame["source"] = frame["source"].astype(str)
    if frame.source.str.strip().eq("").any():
        raise ValueError("Input source cannot be empty.")
    if frame.empty:
        raise ValueError("Input must contain at least one row.")
    if frame[identities].isna().any().any():
        raise ValueError(
            "Input source, scope, outer_fold and quantity cannot be missing."
        )
    if not set(frame.scope) <= set(extract.SCOPES):
        raise ValueError("Input scope must be final_runs or model_selection.")
    if not set(frame.quantity) <= set(schema["quantities"]):
        raise ValueError("Input contains undeclared quantities.")


def _convert_numbers(frame: pd.DataFrame, schema: dict) -> None:
    """Convert the numeric columns of ``frame``, which must be finite; IDs and counts start from 1."""
    observations = schema["kind"] == "observations"
    numeric = ["outer_fold", "run"] if observations else ["outer_fold", "mean", "n", "spread_value"]
    numeric += [
        name
        for name, metadata in _dimensions(schema).items()
        if metadata["type"] == "number"
    ]
    numeric += ["value"] if observations else []
    for column in numeric:
        values = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(values).all():
            raise ValueError(f"Input {column} must contain finite numbers.")
        frame[column] = values
    for column in ("outer_fold", "run", "n"):
        if column in frame:
            values = frame[column].dropna()
            if (values < 1).any() or (values % 1 != 0).any():
                raise ValueError(f"Input {column} must contain positive integers.")


def _check_spreads(frame: pd.DataFrame, schema: dict) -> None:
    """The uncertainty of a summary must have a known type."""
    if schema["kind"] != "summary":
        return
    if not set(frame.spread_type) <= SPREAD_TYPES or (frame.spread_value < 0).any():
        raise ValueError(
            "Summary needs a declared spread_type and nonnegative spread_value."
        )
    if ((frame.spread_type == "sample_std") & (frame.n < 2)).any():
        raise ValueError("sample_std requires n >= 2.")


def _check_sampling(frame: pd.DataFrame, schema: dict) -> None:
    """Runs, sampling units and replicates must be identified by columns of ``frame``.

    Adds the missing run columns to ``frame`` and the default sampling unit to ``schema``.
    """
    for column in extract.RUN_KEYS:
        if column not in frame:
            frame[column] = pd.NA
    selection = frame.scope.eq("model_selection")
    if frame.loc[selection, ["config", "inner_fold"]].isna().any().any():
        raise ValueError(
            "Model-selection input needs config and inner_fold identifiers."
        )
    replicates = schema.get("replicates", [])
    if not isinstance(replicates, list) or not all(
        isinstance(c, str) and c in frame for c in replicates
    ):
        raise ValueError("replicates must list columns in the input.")
    unit = schema.setdefault("sampling_unit", ["source", "outer_fold", "run"])
    if not isinstance(unit, list) or not unit or not all(c in frame for c in unit):
        raise ValueError("sampling_unit must list columns in the input.")
    if not {"source", "outer_fold"} <= set(unit):
        raise ValueError("sampling_unit must retain source and outer_fold.")
    if set(replicates) & {
        *unit, *_dimensions(schema), *extract.RUN_KEYS, "quantity", "value"
    }:
        raise ValueError(
            "Nuisance replicate columns must be distinct from identities and dimensions."
        )
    if frame[replicates].isna().any().any():
        raise ValueError("Replicate identifiers cannot be missing.")
    if schema["kind"] == "summary":
        if frame.spread_type.eq("reported").any() and not schema.get(
            "uncertainty_description"
        ):
            raise ValueError(
                "Reported uncertainty needs an uncertainty_description in the input schema."
            )
        if selection.any() and "config" not in unit:
            raise ValueError(
                "Configuration summaries must retain config in sampling_unit."
            )


def _check_duplicates(frame: pd.DataFrame, schema: dict) -> None:
    """The declared columns must identify each row."""
    if schema["kind"] == "observations":
        keys = [*extract.RUN_KEYS, *_dimensions(schema), *schema.get("replicates", [])]
    else:
        keys = [
            "source", "scope", "outer_fold", *schema["sampling_unit"], *_dimensions(schema)
        ]
    if frame.duplicated(list(dict.fromkeys([*keys, "quantity"]))).any():
        raise ValueError(
            "Duplicate observations: declare sweep coordinates or replicate columns."
        )


def _check_splits(frame: pd.DataFrame, schema: dict) -> None:
    """Model selection cannot contain test measurements."""
    for quantity, metadata in schema["quantities"].items():
        split = metadata.get("split")
        if extract.quantity_split(quantity) == "test":
            split = "test"
        if split not in (None, "training", "validation", "test"):
            raise ValueError(f"Invalid split for {quantity}.")
        scopes = frame.loc[frame.quantity.eq(quantity), "scope"]
        if split == "test" and scopes.eq("model_selection").any():
            raise ValueError(
                "Test measurements cannot be declared as model-selection observations."
            )


def read_csv(path, schema: dict) -> pd.DataFrame:
    """Preserve source and categorical identifiers when reading a CSV."""
    if schema.get("kind")=="records":
        return pd.read_csv(path,keep_default_na=False,dtype={name:str for name,info in schema.get("columns",{}).items() if info.get("type")=="string"})
    metadata = {**schema.get("coordinates", {}), **schema.get("groups", {})}
    dtype = {
        name: str for name, info in metadata.items() if info.get("type") == "string"
    }
    return pd.read_csv(path, dtype={"source": str, **dtype})


def import_frame(
    workspace,
    name: str,
    frame: pd.DataFrame,
    schema: dict,
    provenance: dict | None = None,
) -> Path:
    """Store an imported frame using exactly the evaluator output format."""
    from mlwiz.analysis.render import evaluation_key

    if schema.get("kind")=="records":
        from mlwiz.analysis import tables
        return tables.import_records(workspace,name,frame,provenance,schema=schema)
    frame, schema = validate(frame, schema)
    storage = "artifact." + name
    source = extract.Source(name, workspace.root)
    key = evaluation_key(storage, {}, source)
    return workspace.write_evaluation(
        storage,
        key,
        frame,
        {
            "kind": "artifact",
            "name": name,
            "schema": schema,
            "params": {},
            "source": str(source.path),
            "provenance": provenance or {},
            "sha256": hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
        },
    )


@dataclass(frozen=True)
class MeasurementTable:
    """A stored input: its validated table and schema, and the coordinate used as ``x``."""

    label: str
    frame: pd.DataFrame = field(compare=False, repr=False)
    schema: dict = field(compare=False, repr=False)
    x: str = ""


def is_stored(source) -> bool:
    """Whether ``source`` is a stored input rather than an experiment."""
    return isinstance(source, MeasurementTable)


def _read(workspace, storage: str, key: str) -> tuple[pd.DataFrame, dict]:
    data, meta = workspace.evaluation_paths(storage, key)
    if not data.is_file() or not meta.is_file():
        raise LookupError(
            f"Stored input {storage!r} is missing; import it or run its evaluator first."
        )
    metadata = json.loads(meta.read_text())
    if "schema" not in metadata:
        raise ValueError(
            f"{storage} needs an output schema; provide --schema when evaluating or importing."
        )
    return validate(read_csv(data, metadata["schema"]), metadata["schema"])


def resolve(
    reference: dict, sources: list, workspace
) -> tuple[list[MeasurementTable], dict, str, str]:
    """Resolve an input reference to ordinary run-aware extraction sources."""
    from mlwiz.analysis import aggregate
    from mlwiz.analysis.render import evaluation_key

    if workspace is None:
        raise ValueError("Stored inputs require a workspace.")
    frames = []
    schemas = []
    if reference["kind"] == "artifact":
        storage = "artifact." + reference["name"]
        source = extract.Source(reference["name"], workspace.root)
        frame, schema = _read(workspace, storage, evaluation_key(storage, {}, source))
        if sources:
            labels = {s.label for s in sources} | {s.path.name for s in sources}
            frame = frame[frame.source.isin(labels)]
        frames.append(frame)
        schemas.append(schema)
    else:
        if not sources:
            raise ValueError(
                "Select the source experiments of the stored evaluator output."
            )
        for source in sources:
            name = reference["name"]
            frame, schema = _read(
                workspace,
                name,
                evaluation_key(name, reference.get("params", {}), source),
            )
            if frame.source.nunique() != 1:
                raise ValueError(
                    "Each evaluator output must describe its selected source only."
                )
            frame["source"] = source.label
            frames.append(frame)
            schemas.append(schema)
    if any(s != schemas[0] for s in schemas[1:]):
        raise ValueError("Selected evaluator outputs have different schemas.")
    schema = schemas[0]
    frame = pd.concat(frames, ignore_index=True)
    for column, wanted in reference.get("where", {}).items():
        allowed = (
            set(extract.RUN_KEYS)
            | set(schema["coordinates"])
            | set(schema["groups"])
            | {"quantity"}
        )
        if column not in allowed:
            raise ValueError(f"Input filter {column!r} is not a declared column.")
        frame = frame[
            frame[column].isin(wanted if isinstance(wanted, list) else [wanted])
        ]
    dimensions = list(schema["coordinates"]) + list(schema["groups"])
    if schema["kind"] == "observations":
        unit = list(
            dict.fromkeys(
                schema["sampling_unit"]
                + ["scope", "config", "inner_fold"]
                + dimensions
                + ["quantity"]
            )
        )
        if schema.get("replicates") or "run" not in unit:
            stats = aggregate.summarize(frame, unit, spread="none").rename(
                columns={"mean": "value"}
            )
            frame = stats[unit + ["value"]]
            for key in extract.RUN_KEYS:
                if key not in frame:
                    frame[key] = pd.NA
    for column in dimensions:
        frame["hp." + column] = frame[column]
    x = reference.get("x") or next(iter(schema["coordinates"]), "")
    if x and x not in schema["coordinates"]:
        raise ValueError(f"Input x coordinate {x!r} is not declared.")
    revision = hashlib.sha256(
        (frame.to_csv(index=False) + json.dumps(schema, sort_keys=True)).encode()
    ).hexdigest()
    stored = [
        MeasurementTable(str(label), group.copy(), schema, x)
        for label, group in frame.groupby("source", sort=False)
    ]
    if not stored:
        raise ValueError("No stored input rows match the selected sources or filters.")
    return stored, schema, x, revision


def rows(
    source: MeasurementTable,
    quantities=None,
    scope="final_runs",
    outer_folds=None,
    configs=None,
    inner_folds=None,
    unit="epoch",
    series=False,
    at="best",
) -> pd.DataFrame:
    """Adapt observations to the existing long-series and endpoint tables."""
    if source.schema["kind"] == "summary":
        raise ValueError(
            "Imported summaries can only be shown in summary tables; other plots need single observations."
        )
    frame = source.frame.copy()
    frame = frame[frame.scope.eq(scope)]
    for column, allowed in [
        ("outer_fold", outer_folds),
        ("config", configs),
        ("inner_fold", inner_folds),
    ]:
        if allowed is not None:
            frame = frame[frame[column].isin(allowed)]
    patterns = (
        [quantities] if isinstance(quantities, str) else list(quantities or ["*"])
    )
    extras = []
    dimensions = list(source.schema["coordinates"]) + list(source.schema["groups"])
    for column in dimensions:
        q = "hp:" + column
        if pd.api.types.is_numeric_dtype(frame[column]) and any(
            fnmatch.fnmatch(q, p) for p in patterns
        ):
            f = frame.drop_duplicates(extract.RUN_KEYS + dimensions).copy()
            f["quantity"], f["value"] = q, f[column]
            extras.append(f)
    if extras:
        frame = pd.concat([frame] + extras, ignore_index=True)
    frame = frame[
        frame.quantity.map(lambda q: any(fnmatch.fnmatch(q, p) for p in patterns))
    ]
    frame["origin"] = "stored input"
    frame["epoch"] = pd.NA
    return frame


def catalog(workspace) -> list[dict]:
    """List stored inputs without executing evaluators or reading result trees."""
    output = []
    folder = workspace.folder / "evaluations"
    for path in sorted(folder.glob("*/*.json")):
        try:
            meta = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if "schema" not in meta:
            continue
        kind = meta.get("kind", "evaluation")
        ref = {
            kind: meta.get("name")
            if kind == "artifact"
            else meta.get("evaluator", path.parent.name)
        }
        if kind == "evaluation":
            ref["parameters"] = meta.get("params", {})
        output.append(
            {
                "id": path.parent.name + ":" + path.stem,
                "data": ref,
                "schema": meta["schema"],
                "source": meta.get("source"),
                "provenance": meta.get("provenance", {}),
                "superseded_by": meta.get("superseded_by"),
            }
        )
    return output


def filter_choices(sources: list[MeasurementTable], scope: str) -> list[dict]:
    """Describe selectable rows without applying a plot's current filters."""
    frame = pd.concat([source.frame for source in sources], ignore_index=True)
    frame = frame[frame.scope.eq(scope)]
    schema = sources[0].schema
    columns = {"source": {"label": "Experiment / dataset"},
               **schema["groups"], **schema["coordinates"]}
    choices = []
    for name, metadata in columns.items():
        values = frame[name].dropna().drop_duplicates().tolist()
        values = [value.item() if hasattr(value, "item") else value for value in values]
        if values:
            choices.append({"name": name, "label": metadata.get("label", name.replace("_", " ").capitalize()),
                            "values": values})
    return choices


def context(sources: list[MeasurementTable], scope: str = "final_runs") -> dict:
    """Derive the same editor choices as experiment-backed routines."""
    from mlwiz.analysis import context as contexts

    frame = pd.concat([s.frame for s in sources], ignore_index=True)
    schema = sources[0].schema
    selected = frame[frame.scope.eq(scope)]
    quantities = list(dict.fromkeys(selected.quantity))
    dimensions = list(schema["coordinates"]) + list(schema["groups"])
    hps = contexts._hyperparameters(selected)
    numeric = [h["name"] for h in hps if h["numeric"] and h["varying"]]
    all_quantities = quantities + ["hp:" + c for c in numeric]
    info = []
    for q in all_quantities:
        meta = {
            **contexts.describe_quantity(q),
            **schema["quantities"].get(q, {}),
            "id": q,
        }
        info.append(meta)
    result = {
        "scope": scope,
        "sources": [s.label for s in sources],
        "outer_folds": sorted(
            selected.outer_fold.dropna().astype(int).unique().tolist()
        ),
        "configs": sorted(selected.config.dropna().astype(int).unique().tolist()),
        "has_model_selection": frame.scope.eq("model_selection").any().item(),
        "quantities": all_quantities,
        "quantity_info": info,
        "histories": quantities if schema["coordinates"] else [],
        "results": quantities,
        "assessment": [],
        "hyperparameters": hps,
        "numeric_hyperparameters": numeric,
        "varying_hyperparameters": [h["name"] for h in hps if h["varying"]],
        "groupings": list(
            dict.fromkeys(
                contexts.GROUP_BASE + dimensions + ["hp:" + c for c in dimensions]
            )
        ),
        "splits": list(
            dict.fromkeys(
                m.get("split") for m in schema["quantities"].values() if m.get("split")
            )
        ),
        "result_metrics": quantities,
        "config_metrics": [],
        "artifacts": [],
        "data_splits": {},
        "runs": len(selected[extract.RUN_KEYS].drop_duplicates()),
        "input_schema": schema,
    }
    result["defaults"] = contexts._defaults(result)
    if schema["kind"] == "summary":
        result["defaults"]["point_level"] = "config"
    if quantities:
        defaults = result["defaults"]
        defaults["endpoint_quantity"] = (
            defaults.get("endpoint_quantity") or quantities[0]
        )
        defaults["summary_quantities"] = (
            defaults.get("summary_quantities") or quantities[:2]
        )
        defaults["history_quantities"] = (
            defaults.get("history_quantities") or quantities[:1]
        )
        defaults["size_quantity"] = defaults.get("size_quantity") or quantities[-1]
        defaults["series_grouping"] = ["source"] + list(schema["groups"])
    result["requirements"] = contexts.requirements(result)
    for name in result["requirements"]:
        if name not in SUPPORTED:
            result["requirements"][name] = [
                "This plot needs experiment results, not imported data."
            ]
    return result


def read_tables(tables: list[MeasurementTable], extractor, **selection) -> pd.DataFrame:
    """Adapt measurement tables at the data boundary, never inside file extractors."""
    frames = []
    for table in tables:
        if extractor is extract.runs_table:
            frame = table.frame
            scope = selection.get("scope", "final_runs")
            frame = frame[frame.scope.eq(scope)]
            for column, argument in (
                ("outer_fold", "outer_folds"),
                ("config", "configs"),
                ("inner_fold", "inner_folds"),
            ):
                if selection.get(argument) is not None:
                    frame = frame[frame[column].isin(selection[argument])]
            frame = frame.drop(
                columns=[
                    "quantity",
                    "value",
                    "mean",
                    "n",
                    "spread_type",
                    "spread_value",
                ],
                errors="ignore",
            ).drop_duplicates()
        elif extractor is extract.load_series:
            frame = rows(table, **selection)
            if (
                not table.x
                or table.schema["coordinates"][table.x].get("type") != "number"
            ):
                raise ValueError("Curves need a numeric coordinate; choose one in the data.")
            frame["x"] = frame[table.x]
        elif extractor is extract.endpoint_values:
            if selection.get("at", "best") not in ("best", "last"):
                raise ValueError(
                    "Stored measurements have fixed endpoints; select checkpoints in the evaluator."
                )
            frame = rows(table, **selection)
        else:
            raise ValueError(
                f"{extractor.__name__} requires experiment results, not a stored measurement table."
            )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def configuration_summaries(
    tables, quantities, scope="model_selection", outer_folds=None, configs=None, **_
):
    """Expose supplied configuration means without averaging summaries again.

    All declared dimensions remain in the point identity. Selection flags are
    explicit input metadata; no winner is inferred from validation or test scores.
    """
    frames = []
    for table in tables:
        frame = table.frame[table.frame.scope.eq(scope)].copy()
        for column, allowed in (("outer_fold", outer_folds), ("config", configs)):
            if allowed is not None:
                frame = frame[frame[column].isin(allowed)]
        frame = frame[frame.quantity.isin(quantities)]
        keys = list(
            dict.fromkeys(
                extract.RUN_KEYS
                + list(table.schema["coordinates"])
                + list(table.schema["groups"])
            )
        )
        if frame.empty:
            continue
        if frame.groupby(keys, dropna=False).n.nunique().gt(1).any():
            raise ValueError(
                "Configuration quantities have inconsistent sampling counts."
            )
        wide = (
            frame.set_index(keys + ["quantity"])["mean"]
            .unstack("quantity")
            .reset_index()
        )
        wide.columns.name = None
        counts = frame[keys + ["n"]].drop_duplicates()
        wide = wide.merge(counts, on=keys, validate="one_to_one")
        for column in table.schema["groups"]:
            wide["hp." + column] = wide[column]
        for column in table.schema["coordinates"]:
            wide["hp." + column] = wide[column]
        frames.append(wide)
    output = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=extract.RUN_KEYS)
    )
    for quantity in quantities:
        if quantity not in output:
            output[quantity] = float("nan")
    return output


def summary_series(
    tables, quantities, scope="final_runs", outer_folds=None, configs=None
):
    """Read supplied curve summaries without inventing replicate observations."""
    frames = []
    for table in tables:
        if not table.x:
            raise ValueError("Choose a coordinate for stored curve summaries.")
        frame = table.frame[table.frame.scope.eq(scope)].copy()
        for column, wanted in (("outer_fold", outer_folds), ("config", configs)):
            if wanted is not None:
                frame = frame[frame[column].isin(wanted)]
        frame = frame[
            frame.quantity.map(
                lambda value: any(
                    fnmatch.fnmatch(value, pattern) for pattern in quantities
                )
            )
        ]
        frame["x"] = frame[table.x]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def stored_series_summary(frame, spread, coordinates=()):
    """Preserve each supplied mean/count and its explicit uncertainty convention."""
    keys = list(dict.fromkeys(["x"] + [name for name in coordinates if name in frame]))
    if frame.duplicated(keys).any():
        raise ValueError(
            "Choose curves by / filters that identify each stored summary; summaries cannot be averaged again."
        )
    if spread not in ("none", "stored") and not frame.spread_type.eq(spread).all():
        raise ValueError(
            "Requested spread differs from the stored summary's spread_type."
        )
    width = frame.spread_value if spread != "none" else frame["mean"] * 0
    return frame.assign(
        lower=frame["mean"] - width, upper=frame["mean"] + width, spread=width
    ).sort_values("x")
