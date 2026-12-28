"""Plain-language reasons why a spec shows nothing, or less than expected.

:func:`explain` checks every parameter that names something in the
experiments (quantities, hyperparameters, folds, metrics, groupings and
hyperparameter filters) against what the selected experiments contain, and
says what is missing, where it exists instead and what is close to it.
"""

from __future__ import annotations

import dataclasses
import difflib
import fnmatch
from typing import Any, Callable, Optional, Sequence

from mlwiz.analysis import extract, registry
from mlwiz.static import MODEL_ASSESSMENT

SCOPE_NAMES = {extract.FINAL_RUNS: "final runs", extract.MODEL_SELECTION: "model-selection runs"}
_QUANTITY_SOURCES = {"quantities", "histories", "results"}
_HYPERPARAMETER_SOURCES = {"hyperparameters", "numeric_hyperparameters", "varying_hyperparameters"}
_NAMES = {
    "quantities": "quantity",
    "histories": "history",
    "results": "result",
    "hyperparameters": "hyperparameter",
    "numeric_hyperparameters": "hyperparameter",
    "varying_hyperparameters": "hyperparameter",
    "groupings": "grouping",
    "splits": "data split",
    "result_metrics": "result metric",
    "config_metrics": "statistic",
    "outer_folds": "outer fold",
    "configs": "configuration",
}
_MAX_LISTED = 6

ContextFor = Callable[[list[extract.Source], str], dict[str, Any]]


def scope_name(scope: str) -> str:
    """Name of a scope in the messages for the user."""
    return SCOPE_NAMES.get(scope, scope)


def _default_context(sources: list[extract.Source], scope: str) -> dict[str, Any]:
    from mlwiz.analysis.context import experiment_context

    return experiment_context(sources, scope)


def _listing(values: Sequence[Any]) -> str:
    shown = ", ".join(f"'{v}'" if isinstance(v, str) else str(v) for v in values[:_MAX_LISTED])
    return shown + (f" and {len(values) - _MAX_LISTED} more" if len(values) > _MAX_LISTED else "")


def _available(context: dict[str, Any], derive: str) -> list[Any]:
    if derive in _HYPERPARAMETER_SOURCES:
        hyperparameters = context["hyperparameters"]
        if derive == "numeric_hyperparameters":
            return [h["name"] for h in hyperparameters if h["numeric"] and h["varying"]]
        if derive == "varying_hyperparameters":
            return [h["name"] for h in hyperparameters if h["varying"]]
        return [h["name"] for h in hyperparameters]
    if derive == "config_metrics":
        rest = [name.partition("_")[2] for name in context["config_metrics"]]
        return [f"{stat}_{name}" for name in rest for stat in ("avg", "std", "ci")]
    if derive == "groupings":
        return list(context["groupings"]) + ["none", ""]
    return list(context.get(derive, []))


def _found(value: Any, available: Sequence[Any]) -> bool:
    if isinstance(value, str) and any(char in value for char in "*?["):
        return any(fnmatch.fnmatchcase(str(item), value) for item in available)
    return value in available


def _values(item: dataclasses.Field, value: Any) -> list[Any]:
    if value is None or value == "" or value == [] or value == {}:
        return []
    values = list(value) if isinstance(value, (list, tuple)) else [value]
    if item.metadata.get("widget") == "objectives":
        values = [v.partition(":")[2] if isinstance(v, str) and v.startswith(("max:", "min:")) else v for v in values]
    return values


def _hyperparameter_note(context: dict[str, Any], name: str, derive: str, scope: Optional[str]) -> Optional[str]:
    match = next((h for h in context["hyperparameters"] if h["name"] == name), None)
    if match is None:
        return None
    if not match["varying"]:
        values = match.get("values") or []
        single = f" ({values[0]!r})" if values else ""
        note = f"it takes a single value{single} in these runs, so there is nothing to compare"
        if scope == extract.FINAL_RUNS:
            note += " (final runs all use the selected configuration; set 'runs' to model_selection)"
        return note
    if derive == "numeric_hyperparameters" and not match["numeric"]:
        return "it is not numeric, so it cannot be an axis"
    return None


def _missing_value(label: str, derive: str, value: Any, context: dict[str, Any], scope: Optional[str], other: Callable[[], Optional[dict]]) -> str:
    what = _NAMES.get(derive, "value")
    shown = f"'{value}'" if isinstance(value, str) else str(value)
    if derive == "config_metrics":
        where = "config_results.json of the selected experiments"
    elif scope is None:
        where = "the selected experiments"
    else:
        where = f"the {scope_name(scope)} of the selected experiments"
    if derive in _HYPERPARAMETER_SOURCES:
        note = _hyperparameter_note(context, str(value), derive, scope)
        if note:
            return f"{label}: hyperparameter {shown} is present, but {note}."
    message = f"{label}: {what} {shown} is not in {where}."
    if scope is not None and derive in _QUANTITY_SOURCES | _HYPERPARAMETER_SOURCES | {"outer_folds", "configs"}:
        other_context = other()
        if other_context is not None and _found(value, _available(other_context, derive)):
            other_scope = other_context["scope"]
            return f"{message} It exists in the {scope_name(other_scope)}: set 'runs' to {other_scope}."
    names = _available(context, "hyperparameters" if derive in _HYPERPARAMETER_SOURCES else derive)
    available = [item for item in names if item not in ("", "none")]
    if isinstance(value, str):
        close = difflib.get_close_matches(value, [str(item) for item in available], n=3, cutoff=0.6)
        if close:
            return f"{message} Did you mean {_listing(close)}?"
    if derive in _HYPERPARAMETER_SOURCES and available and not _available(context, derive):
        kind = "numeric hyperparameter" if derive == "numeric_hyperparameters" else "hyperparameter"
        return f"{message} No {kind} varies in these runs" + (
            " (final runs all use the selected configuration; set 'runs' to model_selection)." if scope == extract.FINAL_RUNS else "."
        )
    if available:
        return f"{message} Available: {_listing(available)}."
    return f"{message} The experiments contain no {what} of this kind."


def _where_problems(where: dict, context: dict[str, Any]) -> list[str]:
    problems = []
    hyperparameters = {h["name"]: h for h in context["hyperparameters"]}
    for key, wanted in where.items():
        name = str(key).removeprefix("hp:").removeprefix("hp.")
        match = hyperparameters.get(name)
        if match is None:
            close = difflib.get_close_matches(name, list(hyperparameters), n=3, cutoff=0.6)
            hint = f" Did you mean {_listing(close)}?" if close else ""
            problems.append(f"hyperparameter filter: '{name}' is not a hyperparameter of these runs, so every run is filtered out.{hint}")
            continue
        values = match.get("values") or []
        if values and not any(str(v) == str(wanted) or v == wanted for v in values):
            problems.append(f"hyperparameter filter: no run has {name} = {wanted!r}; its values are {_listing(values)}.")
    return problems


def _source_problems(sources: list[extract.Source], scope: Optional[str]) -> tuple[list[str], list[extract.Source]]:
    from mlwiz.analysis.inputs import MeasurementTable
    problems, usable = [], []
    for source in sources:
        if isinstance(source, MeasurementTable):
            usable.append(source)
            continue
        if not (source.path / MODEL_ASSESSMENT).is_dir():
            problems.append(f"Experiment '{source.label}' was not found: {source.path} has no {MODEL_ASSESSMENT} folder.")
            continue
        usable.append(source)
        if scope is not None and next(iter(extract.iter_runs(source, scope)), None) is None:
            problems.append(f"Experiment '{source.label}' has no {scope_name(scope)} yet.")
    return problems, usable


def explain(
    routine: registry.Routine,
    params: Any,
    sources: list[extract.Source],
    context_for: Optional[ContextFor] = None,
) -> list[str]:
    """Reasons, one sentence each, why ``params`` find nothing (or less) in ``sources``."""
    context_for = context_for or _default_context
    if not sources:
        return ["No experiment is selected."]
    declared = getattr(params, "scope", None)
    scope = declared or extract.FINAL_RUNS
    problems, usable = _source_problems(sources, scope if declared else None)
    if not usable:
        return problems
    from mlwiz.analysis.context import unmet

    context = context_for(usable, scope)
    other_scope = next((s for s in extract.SCOPES if s != scope), None)
    cache: dict[str, Optional[dict]] = {}

    def other() -> Optional[dict]:
        if "other" not in cache:
            cache["other"] = context_for(usable, other_scope) if other_scope else None
        return cache["other"]

    for item in dataclasses.fields(params):
        if item.metadata.get("stage") == "draw":
            continue
        value = getattr(params, item.name)
        label = item.metadata.get("label") or item.name
        if item.metadata.get("widget") == "where" and isinstance(value, dict):
            problems += _where_problems(value, context)
            continue
        derive = item.metadata.get("derive")
        if not derive:
            continue
        available = _available(context, derive)
        for entry in _values(item, value):
            if not _found(entry, available):
                problems.append(_missing_value(label, derive, entry, context, declared, other))
    problems += unmet(routine, context)
    return list(dict.fromkeys(problems))


def no_data(routine: registry.Routine, params: Any, sources: list[extract.Source]) -> str:
    """Fallback when no parameter is wrong but nothing was extracted."""
    scope = getattr(params, "scope", None)
    labels = ", ".join(source.label for source in sources) or "no experiment"
    where = f"the {scope_name(scope)} of {labels}" if scope else labels
    filters = [name for name in ("outer_folds", "configs", "inner_folds", "where", "winner_only") if getattr(params, name, None)]
    hint = f" Check the Runs filters ({', '.join(filters)})." if filters else ""
    return f"{routine.title}: {where} have no values for these settings.{hint}"
