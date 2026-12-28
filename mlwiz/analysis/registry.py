"""Registry of plot, table and evaluator routines.

A routine is registered once and then reachable from the dashboard, the
``mlwiz-plot`` / ``mlwiz-table`` commands and Python. Each routine has:

* a parameter dataclass whose fields are declared with :func:`param`; the
  dashboard builds its form from :func:`schema`, and :func:`parse_params`
  validates every request against it;
* a ``data`` function ``(ctx, params) -> DataFrame`` that only uses
  :mod:`mlwiz.analysis.extract` and :mod:`mlwiz.analysis.aggregate`;
* a ``draw`` function ``(frame, params, ctx) -> Figure`` (plots) or a
  ``format`` function ``(frame, params, ctx) -> DataFrame`` (tables);
* one or more ``templates`` (example specs), rendered on synthetic data in
  the dashboard's template picker and Examples gallery;
* presentation metadata: a ``category``, a ``tier`` (``"standard"`` for
  general routines, ``"special"`` for project or evaluator-backed ones), a
  structured ``help`` text, a ``layout`` of form sections and declarative
  ``requires`` checks against the selected experiments.

Parameters whose ``stage`` is ``"draw"`` (axis limits, labels, legend) do
not invalidate the cached data, so changing them only redraws the figure.
Parameters may name a ``derive`` source (the dashboard offers only values
found in the selected experiments) and a ``default_from`` key (the value is
filled from the experiments until the user changes it); see
:mod:`mlwiz.analysis.context`.

Project-specific routines live in plugin modules (``--plugins my_project.analysis``)
that call the same decorators. The browser can only choose a registered
routine and send JSON parameters; it can never send code.
"""

from __future__ import annotations

import dataclasses
import difflib
import importlib
import re
import threading
import types
import typing
from dataclasses import MISSING, dataclass, field
from typing import Any, Callable, Optional, Sequence, Union

PLOT = "plot"
TABLE = "table"
EVALUATOR = "evaluator"
KINDS = (PLOT, TABLE, EVALUATOR)

STANDARD = "standard"
SPECIAL = "special"
TIERS = (STANDARD, SPECIAL)
CATEGORIES = (
    "Training curves",
    "Final performance",
    "Hyperparameters",
    "Trade-offs",
    "Model selection",
    "Tables",
    "Project",
)
SECTIONS = {
    "data": "What to plot",
    "runs": "Which runs",
    "axes": "Axes",
    "appearance": "Marks and colours",
}
DEFAULT_LAYOUT = ("data", "runs", "axes", "appearance")
# Context sources a parameter can be derived from (see mlwiz.analysis.context).
DERIVE_SOURCES = (
    "quantities",
    "histories",
    "results",
    "hyperparameters",
    "numeric_hyperparameters",
    "varying_hyperparameters",
    "groupings",
    "splits",
    "result_metrics",
    "config_metrics",
    "outer_folds",
    "configs",
)
# Declarative checks against the selected experiments (see mlwiz.analysis.context.unmet).
REQUIREMENTS = (
    "sources",
    "model_selection",
    "varying_hyperparameters",
    "numeric_hyperparameters",
    "quantity_like",
    "histories",
    "assessment",
    "artifact",
)

# Former names of merged or renamed plots and tables; documents.migrate converts old documents.
RENAMED = {
    "trajectory": "curves",
    "endpoint_distribution": "distribution",
    "metric_vs_hyperparameter": "sweep",
    "data_scaling": "sweep",
    "pareto_frontier": "scatter",
    "compare_experiments": "distribution",
    "model_size": "summary",
}

_ROUTINES: dict[str, "Routine"] = {}
_LOCK = threading.RLock()
_BUILTINS_LOADED = False


def param(
    default: Any = MISSING,
    help: str = "",
    *,
    label: Optional[str] = None,
    choices: Optional[list] = None,
    widget: Optional[str] = None,
    stage: str = "data",
    section: str = "data",
    derive: Optional[str] = None,
    default_from: Optional[str] = None,
    default_factory: Any = MISSING,
) -> Any:
    """Declare one routine parameter.

    ``widget`` hints the dashboard control: ``"quantity"``, ``"quantities"``,
    ``"objectives"``, ``"hyperparameter"``, ``"group_by"``, ``"sources_map"``
    or ``None`` for the type default. ``stage="draw"`` marks parameters that
    only affect drawing. ``section`` places the control in one of
    :data:`SECTIONS`. ``derive`` names the context list whose values the
    dashboard offers (one of :data:`DERIVE_SOURCES`); ``default_from`` names a
    context default (see :data:`mlwiz.analysis.context.DEFAULT_KEYS`) used
    until the user edits the field.
    """
    if stage not in {"data", "draw"}:
        raise ValueError("stage must be 'data' or 'draw'.")
    if section not in SECTIONS:
        raise ValueError(f"section must be one of {sorted(SECTIONS)}.")
    if derive is not None and derive not in DERIVE_SOURCES:
        raise ValueError(f"derive must be one of {DERIVE_SOURCES}.")
    metadata = {
        "help": help,
        "label": label,
        "choices": choices,
        "widget": widget,
        "stage": stage,
        "section": section,
        "derive": derive,
        "default_from": default_from,
    }
    if default_factory is not MISSING:
        return field(default_factory=default_factory, metadata=metadata)
    if isinstance(default, (list, dict)):
        value = default
        return field(default_factory=lambda: type(value)(value), metadata=metadata)
    return field(default=default, metadata=metadata)


@dataclass
class AxesParams:
    """Axis controls shared by every plot routine; all only affect drawing."""

    xmin: Optional[float] = param(
        None,
        "Lower x-axis limit (empty: automatic).",
        stage="draw",
        section="axes",
        label="x min",
    )
    xmax: Optional[float] = param(
        None,
        "Upper x-axis limit (empty: automatic).",
        stage="draw",
        section="axes",
        label="x max",
    )
    ymin: Optional[float] = param(
        None,
        "Lower y-axis limit (empty: automatic).",
        stage="draw",
        section="axes",
        label="y min",
    )
    ymax: Optional[float] = param(
        None,
        "Upper y-axis limit (empty: automatic).",
        stage="draw",
        section="axes",
        label="y max",
    )
    xscale: str = param(
        "linear",
        "x-axis scale.",
        choices=["linear", "log", "symlog", "logit"],
        stage="draw",
        section="axes",
        label="x scale",
    )
    yscale: str = param(
        "linear",
        "y-axis scale.",
        choices=["linear", "log", "symlog", "logit"],
        stage="draw",
        section="axes",
        label="y scale",
    )
    xlabel: str = param(
        "",
        "x-axis label (empty: automatic).",
        stage="draw",
        section="axes",
        label="x label",
    )
    ylabel: str = param(
        "",
        "y-axis label (empty: automatic).",
        stage="draw",
        section="axes",
        label="y label",
    )
    xticks: dict = param(
        {},
        "Tick positions mapped to labels; empty uses automatic ticks.",
        stage="draw",
        section="axes",
        label="x tick labels",
    )
    yticks: dict = param(
        {},
        "Tick positions mapped to labels; empty uses automatic ticks.",
        stage="draw",
        section="axes",
        label="y tick labels",
    )
    reference_lines: dict = param(
        {},
        "Optional horizontal/vertical lists of {value, label} references, and identity: true for y=x.",
        stage="draw",
        section="axes",
        label="reference lines",
    )
    title: str = param("", "Panel title (empty: none).", stage="draw", section="axes")
    legend: str = param(
        "best",
        "Legend placement.",
        choices=[
            "best",
            "upper right",
            "upper left",
            "lower right",
            "lower left",
            "center right",
            "outside right",
            "below",
            "none",
        ],
        stage="draw",
        section="axes",
    )


def routine_help(
    summary: str,
    *,
    requires: Sequence[str] = (),
    how_to: Sequence[str] = (),
    pitfalls: Sequence[str] = (),
) -> dict[str, Any]:
    """Structured help shown next to a routine in the dashboard and the docs.

    ``summary`` says what the figure shows; ``requires`` lists what the
    experiments must contain; ``how_to`` gives the steps to plot it correctly;
    ``pitfalls`` lists common mistakes.
    """
    return {
        "summary": summary,
        "requires": list(requires),
        "how_to": list(how_to),
        "pitfalls": list(pitfalls),
    }


@dataclass
class Routine:
    """A registered plot, table or evaluator."""

    name: str
    kind: str
    title: str
    description: str
    params: type
    data: Optional[Callable] = None
    render: Optional[Callable] = None
    templates: Optional[Callable[[], list[dict]]] = None
    origin: str = ""
    category: str = ""
    tier: str = STANDARD
    help: dict[str, Any] = field(default_factory=dict)
    layout: list[dict[str, Any]] = field(default_factory=list)
    requires: dict[str, Any] = field(default_factory=dict)
    output_schema: Optional[dict] = None

    @property
    def example(self) -> Optional[Callable[[], dict]]:
        """The first template, kept for callers that expect a single example."""
        if self.templates is None:
            return None
        return lambda: self.template_documents()[0]

    def template_documents(self) -> list[dict[str, Any]]:
        """Templates as documents: a one-panel figure for plots, a table document for tables.

        A template is ``{name, description?, data, options, style?}`` (plots) or
        ``{name, description?, data, options, presentation?}`` (tables).
        """
        if self.templates is None:
            return []
        output = []
        for spec in self.templates():
            if self.kind != PLOT:
                output.append({self.kind: self.name, **spec})
                continue
            panel = {"plot": self.name}
            panel.update({key: spec[key] for key in ("data", "options", "show") if key in spec})
            document = {key: spec[key] for key in ("name", "description", "style") if key in spec}
            output.append({**document, "columns": 1, "panels": [panel]})
        return output

    def describe(self) -> dict[str, Any]:
        """JSON description of the routine and its parameters for the dashboard."""
        from mlwiz.analysis import tables
        return {
            **({"presentation_schema":tables.schema()} if self.kind==TABLE else {}),
            "name": self.name,
            "kind": self.kind,
            "title": self.title,
            "description": self.description,
            "origin": self.origin,
            "category": self.category,
            "tier": self.tier,
            "help": self.help or routine_help(self.description),
            "layout": self.layout,
            "requires": self.requires,
            "params": schema(self.params),
            "has_example": self.templates is not None,
            **(
                {"output_schema": self.output_schema}
                if self.output_schema is not None
                else {}
            ),
        }


def _rst_text(text: str) -> str:
    return re.sub(r"([\\*`_|])", r"\\\1", str(text))


def reference_rst(items: Sequence[Routine]) -> str:
    """reStructuredText reference of ``items`` grouped by category (``mlwiz-plot docs``)."""
    lines = [
        "Plot and table reference",
        "========================",
        "",
        ".. This file is generated by ``mlwiz-plot docs --builtins``; do not edit it by hand.",
        "",
    ]
    by_category: dict[str, list[Routine]] = {}
    for routine in items:
        by_category.setdefault(routine.category or "Other", []).append(routine)
    order = list(CATEGORIES) + sorted(set(by_category) - set(CATEGORIES))
    for category in [c for c in order if c in by_category]:
        lines += [category, "-" * len(category), ""]
        for routine in sorted(by_category[category], key=lambda r: r.name):
            heading = f"``{routine.name}`` ({routine.kind}): {routine.title}"
            lines += [heading, "~" * len(heading), ""]
            info = routine.help or routine_help(routine.description)
            lines += [_rst_text(info["summary"]), ""]
            for title, entries in (
                ("Requires", info["requires"]),
                ("How to", info["how_to"]),
                ("Pitfalls", info["pitfalls"]),
            ):
                if entries:
                    lines += (
                        [f"**{title}**", ""]
                        + [f"- {_rst_text(entry)}" for entry in entries]
                        + [""]
                    )
            fields = schema(routine.params)
            if fields:
                lines += ["**Parameters**", ""]
                for item in fields:
                    choices = (
                        f" One of {', '.join(f'``{c}``' for c in item['choices'])}."
                        if item["choices"]
                        else ""
                    )
                    lines.append(
                        f"- ``{item['name']}`` (default ``{item['default']!r}``): {_rst_text(item['help'])}{choices}"
                    )
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _register(routine: Routine) -> None:
    with _LOCK:
        existing = _ROUTINES.get(routine.name)
        if existing is not None and existing.origin != routine.origin:
            raise ValueError(
                f"Routine '{routine.name}' is already registered by {existing.origin}."
            )
        _ROUTINES[routine.name] = routine


def _check_params(params: type) -> None:
    if not dataclasses.is_dataclass(params):
        raise TypeError("Routine params must be a dataclass declared with param().")


def _layout(layout: Optional[Sequence], params: type) -> list[dict[str, Any]]:
    """Normalize ``layout`` to ``[{"section", "title", "collapsed"}]`` covering every used section."""
    used = {item.metadata.get("section", "data") for item in dataclasses.fields(params)}
    entries: list[dict[str, Any]] = []
    for item in layout or DEFAULT_LAYOUT:
        if isinstance(item, str):
            item = {"section": item}
        elif isinstance(item, (tuple, list)):
            item = {"section": item[0], "title": item[1]}
        section = item["section"]
        if section not in SECTIONS:
            raise ValueError(f"Unknown layout section '{section}'.")
        entries.append(
            {
                "section": section,
                "title": item.get("title") or SECTIONS[section],
                "collapsed": bool(item.get("collapsed", section == "runs")),
            }
        )
    listed = {entry["section"] for entry in entries}
    for section in DEFAULT_LAYOUT:
        if section in used and section not in listed:
            entries.append(
                {
                    "section": section,
                    "title": SECTIONS[section],
                    "collapsed": section == "runs",
                }
            )
    return [entry for entry in entries if entry["section"] in used]


def _templates(templates, example) -> Optional[Callable[[], list[dict]]]:
    if templates is not None and example is not None:
        raise ValueError("Pass either templates or example, not both.")
    if example is not None:
        return lambda: [example()]
    return templates


def _make(
    name: str,
    kind: str,
    params: type,
    data: Optional[Callable],
    function: Callable,
    title: str,
    description: str,
    templates,
    example,
    category: str,
    tier: Optional[str],
    help: Optional[dict],
    layout,
    requires: Optional[dict],
) -> Routine:
    _check_params(params)
    origin = function.__module__
    if tier is None:
        tier = (
            STANDARD if origin.startswith("mlwiz.") and kind != EVALUATOR else SPECIAL
        )
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}.")
    unknown = sorted(set(requires or {}) - set(REQUIREMENTS))
    if unknown:
        raise ValueError(f"Unknown requirement(s) {unknown}; use {REQUIREMENTS}.")
    return Routine(
        name=name,
        kind=kind,
        title=title,
        description=description,
        params=params,
        data=data,
        render=function,
        templates=_templates(templates, example),
        origin=origin,
        category=category
        or (
            "Project"
            if tier == SPECIAL
            else "Tables"
            if kind == TABLE
            else "Final performance"
        ),
        tier=tier,
        help=help or routine_help(description),
        layout=_layout(layout, params),
        requires=dict(requires or {}),
    )


def register_plot(
    name: str,
    *,
    params: type,
    data: Callable,
    title: str,
    description: str,
    templates: Optional[Callable[[], list[dict]]] = None,
    example: Optional[Callable[[], dict]] = None,
    category: str = "",
    tier: Optional[str] = None,
    help: Optional[dict] = None,
    layout: Optional[Sequence] = None,
    requires: Optional[dict] = None,
):
    """Register ``draw(frame, params, ctx) -> matplotlib.figure.Figure``.

    ``data(ctx, params) -> DataFrame`` is cached on the data-stage parameters;
    ``params`` should inherit :class:`AxesParams`. ``templates`` returns a list
    of example specs (``example`` is the single-spec shorthand). ``tier``
    defaults to ``"standard"`` for MLWiz routines and ``"special"`` for plugins.
    """

    def decorator(draw: Callable) -> Callable:
        _register(
            _make(
                name,
                PLOT,
                params,
                data,
                draw,
                title,
                description,
                templates,
                example,
                category,
                tier,
                help,
                layout,
                requires,
            )
        )
        return draw

    return decorator


def register_table(
    name: str,
    *,
    params: type,
    data: Callable,
    title: str,
    description: str,
    templates: Optional[Callable[[], list[dict]]] = None,
    example: Optional[Callable[[], dict]] = None,
    category: str = "",
    tier: Optional[str] = None,
    help: Optional[dict] = None,
    layout: Optional[Sequence] = None,
    requires: Optional[dict] = None,
):
    """Register ``format(frame, params, ctx) -> DataFrame`` that lays out a table."""

    def decorator(format_: Callable) -> Callable:
        _register(
            _make(
                name,
                TABLE,
                params,
                data,
                format_,
                title,
                description,
                templates,
                example,
                category,
                tier,
                help,
                layout,
                requires,
            )
        )
        return format_

    return decorator


def register_evaluator(
    name: str,
    *,
    params: type,
    title: str,
    description: str,
    category: str = "",
    help: Optional[dict] = None,
    output_schema: Optional[dict] = None,
):
    """Register ``evaluate(ctx, params) -> DataFrame`` for checkpoint re-evaluation.

    Evaluators may load models and data, so they only run from the command
    line (``mlwiz-plot evaluate``). Their output is stored in the workspace and
    read by plots through :meth:`mlwiz.analysis.render.Context.evaluation`.
    Evaluators are always special routines.
    """

    def decorator(evaluate: Callable) -> Callable:
        routine = _make(
            name,
            EVALUATOR,
            params,
            None,
            evaluate,
            title,
            description,
            None,
            None,
            category,
            SPECIAL,
            help,
            None,
            None,
        )
        routine.output_schema = output_schema
        _register(routine)
        return evaluate

    return decorator


def ensure_builtins() -> None:
    """Import the routines shipped with MLWiz exactly once."""
    global _BUILTINS_LOADED
    with _LOCK:
        if not _BUILTINS_LOADED:
            importlib.import_module("mlwiz.analysis.routines")
            _BUILTINS_LOADED = True


def load_plugins(modules: list[str] | tuple[str, ...]) -> list[str]:
    """Import plugin modules that register project routines; returns their names."""
    ensure_builtins()
    loaded = []
    for module in modules:
        module = module.strip()
        if module:
            importlib.import_module(module)
            loaded.append(module)
    return loaded


def get(name: str, kind: Optional[str] = None) -> Routine:
    """Return a registered routine, optionally checking its kind."""
    ensure_builtins()
    with _LOCK:
        routine = _ROUTINES.get(name)
    if routine is None:
        with _LOCK:
            names = list(_ROUTINES)
        close = difflib.get_close_matches(name, names, n=1, cutoff=0.6)
        hint = (
            f" It is now '{RENAMED[name]}'."
            if name in RENAMED
            else f" Did you mean '{close[0]}'?"
            if close
            else " Is the plugin that registers it loaded (--plugins)?"
        )
        raise KeyError(f"No plot or table named '{name}'.{hint}")
    if kind is not None and routine.kind != kind:
        raise KeyError(f"Routine '{name}' is a {routine.kind}, not a {kind}.")
    return routine


def routines(kind: Optional[str] = None) -> list[Routine]:
    """Return registered routines sorted by kind and name."""
    ensure_builtins()
    with _LOCK:
        items = list(_ROUTINES.values())
    return sorted(
        (r for r in items if kind is None or r.kind == kind),
        key=lambda r: (KINDS.index(r.kind), r.name),
    )


def _unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    origin = typing.get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1 and len(typing.get_args(annotation)) == 2:
            return args[0], True
    return annotation, False


def _type_name(annotation: Any) -> tuple[str, Optional[str]]:
    base, _ = _unwrap_optional(annotation)
    origin = typing.get_origin(base)
    if origin in (list, tuple):
        args = typing.get_args(base)
        item = args[0] if args else str
        return "list", _type_name(item)[0]
    if origin is dict or base is dict:
        return "dict", None
    if base is bool:
        return "bool", None
    if base is int:
        return "int", None
    if base is float:
        return "float", None
    return "str", None


def schema(params: type) -> list[dict[str, Any]]:
    """Describe a parameter dataclass as JSON-serializable field records."""
    hints = typing.get_type_hints(params)
    output = []
    for item in dataclasses.fields(params):
        annotation = hints[item.name]
        type_name, item_type = _type_name(annotation)
        _, optional = _unwrap_optional(annotation)
        if item.default is not MISSING:
            default = item.default
        elif item.default_factory is not MISSING:
            default = item.default_factory()
        else:
            default = None
        metadata = item.metadata
        output.append(
            {
                "name": item.name,
                "label": metadata.get("label") or item.name.replace("_", " "),
                "type": type_name,
                "item_type": item_type,
                "optional": optional,
                "default": default,
                "help": metadata.get("help", ""),
                "choices": metadata.get("choices"),
                "widget": metadata.get("widget"),
                "stage": metadata.get("stage", "data"),
                "section": metadata.get("section", "data"),
                "derive": metadata.get("derive"),
                "default_from": metadata.get("default_from"),
            }
        )
    return output


def _coerce(name: str, value: Any, annotation: Any) -> Any:
    base, optional = _unwrap_optional(annotation)
    if value is None or (optional and value == ""):
        if optional:
            return None
        raise ValueError(f"Parameter '{name}' is required.")
    origin = typing.get_origin(base)
    if origin in (list, tuple):
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"Parameter '{name}' must be a list.")
        args = typing.get_args(base)
        item = args[0] if args else Any
        return [_coerce(f"{name}[]", v, item) for v in value]
    if origin is dict or base is dict:
        if not isinstance(value, dict):
            raise ValueError(f"Parameter '{name}' must be an object.")
        return {str(k): v for k, v in value.items()}
    if base is bool:
        if not isinstance(value, bool):
            raise ValueError(f"Parameter '{name}' must be true or false.")
        return value
    if base is int:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"Parameter '{name}' must be an integer.")
        try:
            number = float(value)
        except ValueError as error:
            raise ValueError(f"Parameter '{name}' must be an integer.") from error
        if not number.is_integer():
            raise ValueError(f"Parameter '{name}' must be an integer.")
        return int(number)
    if base is float:
        if isinstance(value, bool):
            raise ValueError(f"Parameter '{name}' must be a number.")
        try:
            return float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Parameter '{name}' must be a number.") from error
    if base is Any:
        return value
    if not isinstance(value, (str, int, float)):
        raise ValueError(f"Parameter '{name}' must be text.")
    return str(value)


def parse_params(params: type, values: Optional[dict[str, Any]]) -> Any:
    """Validate JSON parameters against a dataclass and return an instance."""
    values = dict(values or {})
    hints = typing.get_type_hints(params)
    known = {item.name: item for item in dataclasses.fields(params)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        hints_text = []
        for name in unknown:
            close = difflib.get_close_matches(name, list(known), n=1, cutoff=0.6)
            hints_text.append(
                f"'{name}'" + (f" (did you mean '{close[0]}'?)" if close else "")
            )
        raise ValueError(
            f"Unknown parameter(s): {', '.join(hints_text)}. Valid parameters: {', '.join(known)}."
        )
    kwargs = {}
    for name, item in known.items():
        if name not in values:
            continue
        try:
            value = _coerce(name, values[name], hints[name])
        except ValueError as error:
            raise ValueError(f"{error} Got {values[name]!r}.") from error
        choices = item.metadata.get("choices")
        if choices is not None and value is not None:
            candidates = value if isinstance(value, list) else [value]
            invalid = [v for v in candidates if v not in choices]
            if invalid:
                raise ValueError(
                    f"Parameter '{name}' must be one of {choices}; got {', '.join(map(repr, invalid))}."
                )
        kwargs[name] = value
    return params(**kwargs)


def params_to_dict(instance: Any) -> dict[str, Any]:
    """Return the JSON form of a parameter instance."""
    return dataclasses.asdict(instance)


def split_stages(params: type, values: dict[str, Any]) -> tuple[dict, dict]:
    """Split parameter values into data-stage and draw-stage dictionaries."""
    stages = {
        item.name: item.metadata.get("stage", "data")
        for item in dataclasses.fields(params)
    }
    data = {k: v for k, v in values.items() if stages.get(k, "data") == "data"}
    draw = {k: v for k, v in values.items() if stages.get(k) == "draw"}
    return data, draw
