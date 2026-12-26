"""What the selected experiments contain, so forms can be filled for the user.

:func:`experiment_context` summarizes one or more experiments: outer folds,
configurations, hyperparameters (with their values and whether they vary),
the quantities that can be plotted, data splits, stored metrics, extra run
artifacts and the data splits file. It also proposes defaults
(:data:`DEFAULT_KEYS`) that routine parameters reference with
``param(default_from=...)``, and checks each routine's ``requires``.

Everything here is read-only and only touches files inside the experiments.
"""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from mlwiz.analysis import artifacts, extract, registry
from mlwiz.static import (
    EXPERIMENT_MANIFEST_FILENAME,
    METRICS_FILENAME,
    MODEL_ASSESSMENT,
)

SPLITS = extract.SPLITS
GROUP_BASE = ["source", "config", "run", "outer_fold", "quantity"]
DEFAULT_KEYS = (
    "selection_score",
    "selection_loss",
    "test_result",
    "validation_result",
    "endpoint_quantity",
    "history_quantities",
    "size_quantity",
    "size_quantities",
    "summary_quantities",
    "data_hyperparameter",
    "first_hyperparameter",
    "first_numeric_hyperparameter",
    "second_numeric_hyperparameter",
    "series_grouping",
    "objectives",
    "config_metric",
    "main_metric",
    "test_split",
)
_DATA_AMOUNT = re.compile(r"(data|fraction|subset|samples|examples|size|percent|ratio|amount|budget)", re.IGNORECASE)
_SIZE = re.compile(r"(?<![a-z])(n_?|num_?)?param(eter)?s(?![a-z])|param(eter)?_count", re.IGNORECASE)
_STANDARD_RUN_FILES = {
    METRICS_FILENAME,
    "best_checkpoint.pth",
    "last_checkpoint.pth",
    "best_optimizer_checkpoint.pth",
    "last_optimizer_checkpoint.pth",
    "experiment.log",
    "model_manifest.json",
    "model_graph_input_spec.json",
}
_MAX_VALUES = 50
_MAX_SPLITS_FILES = 500


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _split_of(name: str) -> tuple[Optional[str], str]:
    for split in SPLITS:
        if name.startswith(f"{split}_"):
            return split, name[len(split) + 1:]
    return None, name


def describe_quantity(quantity: str) -> dict[str, Any]:
    """Namespace, split and metric of a quantity id."""
    namespace, _, name = quantity.partition(":")
    if namespace in ("result", "derived", "assessment", "hp"):
        split, metric = _split_of(name) if namespace in ("result", "assessment") else (None, name)
        return {"id": quantity, "namespace": namespace, "split": split, "metric": metric}
    split, metric = _split_of(name)
    return {"id": quantity, "namespace": "history", "group": namespace, "split": split, "metric": metric}


def better_direction(quantity: str) -> str:
    """``"min"`` for losses, errors, sizes and times, ``"max"`` otherwise."""
    lowered = quantity.lower()
    if any(word in lowered for word in ("loss", "error", "param", "elapsed", "time", "epochs", "width", "depth", "flops")):
        return "min"
    return "max"


# --------------------------------------------------------------------------- #
# Data splits file
# --------------------------------------------------------------------------- #


def experiment_manifest(experiment: Path) -> dict[str, Any]:
    """Read ``MODEL_ASSESSMENT/experiment_manifest.json`` written when the experiment was launched."""
    payload = artifacts.read_json(Path(experiment) / MODEL_ASSESSMENT / EXPERIMENT_MANIFEST_FILENAME)
    return payload if isinstance(payload, dict) else {}


def _splits_candidates(search_roots: Iterable[Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        for path in root.glob("**/*.splits"):
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
            if len(found) >= _MAX_SPLITS_FILES:
                return found
    return found


_SPLITS_NAME = re.compile(r"^(?P<dataset>.+)_outer(?P<outer>\d+)_inner(?P<inner>\d+)\.splits$")


def data_splits_file(experiment: Path, search_roots: Iterable[Path] = ()) -> dict[str, Any]:
    """Locate the data splits file of an experiment.

    The launch manifest records it for experiments run with this MLWiz
    version. For older experiments, ``.splits`` files under ``search_roots``
    (by default every ``DATA_SPLITS`` folder next to the experiment or its
    parents) are matched by outer-fold count and by the dataset name being
    part of the experiment folder name. Returns ``{"file", "origin",
    "candidates"}`` where ``origin`` is ``manifest``, ``resolved``,
    ``ambiguous`` or ``missing``.
    """
    experiment = Path(experiment)
    recorded = experiment_manifest(experiment).get("data_splits_file")
    if isinstance(recorded, str) and recorded:
        return {"file": recorded, "origin": "manifest", "candidates": [recorded]}
    roots = list(search_roots)
    if not roots:
        roots = [parent / "DATA_SPLITS" for parent in list(experiment.parents)[:4]]
    folds = len(extract.list_outer_folds(experiment))
    name = experiment.name.lower()
    matches: list[tuple[int, Path]] = []
    for path in _splits_candidates(roots):
        parsed = _SPLITS_NAME.match(path.name)
        if parsed is None or int(parsed["outer"]) != folds:
            continue
        dataset = parsed["dataset"].lower()
        if dataset in name:
            matches.append((len(dataset), path))
    if not matches:
        return {"file": None, "origin": "missing", "candidates": []}
    longest = max(length for length, _ in matches)
    best = sorted(str(path) for length, path in matches if length == longest)
    if len(best) == 1:
        return {"file": best[0], "origin": "resolved", "candidates": best}
    return {"file": None, "origin": "ambiguous", "candidates": best}


# --------------------------------------------------------------------------- #
# Context
# --------------------------------------------------------------------------- #


def _hyperparameters(runs: pd.DataFrame) -> list[dict[str, Any]]:
    output = []
    for column in sorted(c for c in runs.columns if c.startswith(extract.HP_PREFIX)):
        series = runs[column].dropna()
        values: list[Any] = []
        for value in series.tolist():
            if value not in values:
                values.append(value)
            if len(values) >= _MAX_VALUES:
                break
        numeric = bool(values) and all(_is_number(v) for v in values)
        if numeric:
            values = sorted(values)
        output.append(
            {
                "name": column[len(extract.HP_PREFIX):],
                "values": values,
                "numeric": numeric,
                "varying": runs[column].map(repr).nunique(dropna=False) > 1,
            }
        )
    return output


def _extra_artifacts(run: Path) -> list[str]:
    names = []
    for path in sorted(run.iterdir()) if run.is_dir() else []:
        if path.name in _STANDARD_RUN_FILES or path.name.endswith("_results.dill") or path.name.startswith("."):
            continue
        if path.is_dir():
            names += sorted(f"{path.name}/{child.name}" for child in path.iterdir() if child.is_file())[:20]
        else:
            names.append(path.name)
    return names


def _first(items: Iterable[str], predicate=lambda item: True) -> Optional[str]:
    return next((item for item in items if predicate(item)), None)


def _defaults(context: dict[str, Any]) -> dict[str, Any]:
    histories, results = context["histories"], context["results"]
    hps = [h for h in context["hyperparameters"] if h["varying"]]
    numeric = [h["name"] for h in hps if h["numeric"]]
    categorical = [h["name"] for h in hps if not h["numeric"]]

    def history(split: str, kind: str) -> Optional[str]:
        exact = _first(histories, lambda q: q.endswith(f":{split}_main_{kind}"))
        return exact or _first(histories, lambda q: f":{split}_" in q and kind in q.lower())

    selection_score = history("validation", "score") or history("training", "score") or _first(histories)
    test_result = _first(results, lambda q: q == "result:test_main_score") or _first(results, lambda q: q.startswith("result:test_"))
    validation_result = _first(results, lambda q: q == "result:validation_main_score") or _first(results, lambda q: q.startswith("result:validation_"))
    choose_on = extract.selection_split(extract.quantity_split(q) for q in histories + results)
    selection_result = _first(results, lambda q: q == f"result:{choose_on}_main_score") or _first(results, lambda q: q.startswith(f"result:{choose_on}_"))
    # Logged histories come first: they are what every MLWiz run records.
    test_history = history("test", "score")
    selection_size = (
        _first(histories, lambda q: extract.quantity_split(q) in (None, choose_on) and _SIZE.search(q))
        or _first(results, lambda q: q.startswith(f"result:{choose_on}_") and _SIZE.search(q))
        or "derived:parameter_count"
    )
    size = (
        _first(histories, lambda q: extract.quantity_split(q) == "test" and _SIZE.search(q))
        or _first(histories, lambda q: _SIZE.search(q))
        or _first(results, lambda q: q.startswith("result:test_") and _SIZE.search(q))
        or _first(results, lambda q: _SIZE.search(q))
        or "derived:parameter_count"
    )
    data_hp = _first(numeric, lambda name: _DATA_AMOUNT.search(name.rsplit(".", 1)[-1])) or _first(numeric)
    series = [f"hp:{name}" for name in categorical if name != data_hp][:1]
    if not series and len(context["sources"]) > 1:
        series = ["source"]
    endpoint = test_history or test_result or selection_score
    objectives = [q for q in (selection_size, selection_score or selection_result) if q]
    config_metric = None
    for split in extract.SELECTION_SPLITS:
        metrics = context["config_metrics"]
        config_metric = _first(metrics, lambda k: k == f"avg_{split}_score") or _first(metrics, lambda k: k.startswith(f"avg_{split}_"))
        if config_metric:
            break
    splits = context["splits"]
    return {
        "selection_score": selection_score,
        "selection_loss": history("validation", "loss") or history("training", "loss"),
        "test_result": test_result,
        "validation_result": validation_result,
        "endpoint_quantity": endpoint,
        "history_quantities": [q for q in (selection_score,) if q],
        "size_quantity": size,
        "size_quantities": [size],
        "summary_quantities": [q for q in (endpoint, size) if q],
        "data_hyperparameter": data_hp,
        "first_hyperparameter": _first([h["name"] for h in hps]),
        "first_numeric_hyperparameter": _first(numeric),
        "second_numeric_hyperparameter": _first(numeric[1:]) or _first(categorical),
        "series_grouping": series,
        "objectives": [f"{better_direction(q)}:{q}" for q in dict.fromkeys(objectives)],
        "config_metric": config_metric,
        "main_metric": "main_score" if "main_score" in context["result_metrics"] else _first(context["result_metrics"]),
        "test_split": "test" if "test" in splits else (splits[-1] if splits else None),
    }


def experiment_context(
    sources: list[extract.Source],
    scope: str = extract.FINAL_RUNS,
    splits_roots: Iterable[Path] = (),
) -> dict[str, Any]:
    """Summarize ``sources`` for ``scope`` (see the module docstring)."""
    if scope not in extract.SCOPES:
        raise ValueError(f"Unknown scope '{scope}'.")
    quantities: dict[str, None] = {}
    assessment: dict[str, None] = {}
    outer_folds: set[int] = set()
    configs: set[int] = set()
    config_metrics: dict[str, None] = {}
    artifact_names: dict[str, None] = {}
    tables = []
    has_selection = False
    splits_files = {}
    roots = [Path(root) for root in splits_roots]
    for source in sources:
        outer_folds.update(extract.list_outer_folds(source.path))
        quantities.update(dict.fromkeys(extract.list_quantities(source, scope)))
        for row in extract.assessment_results(source).itertuples():
            assessment[f"assessment:{row.split}_{row.metric}"] = None
        selection = extract.runs_table(source, extract.MODEL_SELECTION)
        if len(selection):
            has_selection = True
            configs.update(int(c) for c in selection["config"].dropna().unique())
        runs = selection if scope == extract.MODEL_SELECTION else extract.runs_table(source, scope)
        if len(runs):
            tables.append(runs)
        if has_selection and not config_metrics:
            frame = extract.configuration_results(source)
            config_metrics.update(dict.fromkeys(sorted(c for c in frame.columns if c.startswith("avg_"))))
        first_run = next(iter(extract.iter_runs(source, scope)), None)
        if first_run is not None:
            artifact_names.update(dict.fromkeys(_extra_artifacts(first_run.path)))
        splits_files[source.label] = data_splits_file(source.path, roots)
    runs = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    hyperparameters = _hyperparameters(runs)
    numeric_hps = [h["name"] for h in hyperparameters if h["numeric"] and h["varying"]]
    histories = [q for q in quantities if describe_quantity(q)["namespace"] == "history"]
    results = [q for q in quantities if q.startswith("result:")]
    all_quantities = list(quantities) + list(assessment) + [f"hp:{name}" for name in numeric_hps]
    split_names = {describe_quantity(q)["split"] for q in all_quantities}
    metrics = {describe_quantity(q)["metric"] for q in results}
    context = {
        "scope": scope,
        "sources": [source.label for source in sources],
        "outer_folds": sorted(outer_folds),
        "configs": sorted(configs),
        "has_model_selection": has_selection,
        "quantities": all_quantities,
        "quantity_info": [describe_quantity(q) for q in all_quantities],
        "histories": histories,
        "results": results,
        "assessment": list(assessment),
        "hyperparameters": hyperparameters,
        "numeric_hyperparameters": numeric_hps,
        "varying_hyperparameters": [h["name"] for h in hyperparameters if h["varying"]],
        "groupings": GROUP_BASE + [f"hp:{h['name']}" for h in hyperparameters if h["varying"]],
        "splits": [s for s in SPLITS if s in split_names],
        "result_metrics": sorted(metrics),
        "config_metrics": list(config_metrics),
        "artifacts": list(artifact_names),
        "data_splits": splits_files,
        "runs": len(runs),
    }
    context["defaults"] = _defaults(context)
    return context


# --------------------------------------------------------------------------- #
# Requirements
# --------------------------------------------------------------------------- #


def unmet(routine: registry.Routine, context: dict[str, Any]) -> list[str]:
    """Human-readable reasons why ``context`` does not satisfy ``routine.requires``."""
    reasons = []
    requires = routine.requires
    if len(context.get("sources", [])) < int(requires.get("sources", 1)):
        count = int(requires.get("sources", 1))
        reasons.append("Select an experiment." if count == 1 else f"Select at least {count} experiments.")
    if requires.get("model_selection") and not context.get("has_model_selection"):
        reasons.append("Needs model-selection runs (MODEL_SELECTION/config_*).")
    if len(context.get("varying_hyperparameters", [])) < int(requires.get("varying_hyperparameters", 0)):
        reasons.append(f"Needs {requires['varying_hyperparameters']} hyperparameter(s) that vary across the selected runs.")
    if len(context.get("numeric_hyperparameters", [])) < int(requires.get("numeric_hyperparameters", 0)):
        reasons.append(f"Needs {requires['numeric_hyperparameters']} numeric hyperparameter(s) that vary across the selected runs.")
    patterns = requires.get("quantity_like")
    if patterns:
        patterns = [patterns] if isinstance(patterns, str) else list(patterns)
        quantities = context.get("quantities", [])
        if not any(fnmatch.fnmatch(q.lower(), p.lower()) for q in quantities for p in patterns):
            reasons.append(f"Needs a logged quantity matching {', '.join(patterns)}.")
    if requires.get("histories") and not context.get("histories"):
        reasons.append("Needs per-epoch histories (metrics_data.torch).")
    if requires.get("assessment") and not context.get("assessment"):
        reasons.append("Needs a finished risk assessment (assessment_results.json).")
    artifact = requires.get("artifact")
    if artifact and not any(fnmatch.fnmatch(name, artifact) for name in context.get("artifacts", [])):
        reasons.append(f"Needs run artifacts matching '{artifact}'.")
    return reasons


def requirements(context: dict[str, Any]) -> dict[str, list[str]]:
    """``unmet`` for every registered plot and table."""
    return {
        routine.name: unmet(routine, context)
        for routine in registry.routines()
        if routine.kind != registry.EVALUATOR
    }
