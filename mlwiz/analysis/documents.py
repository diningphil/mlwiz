"""Analysis documents: figures made of plot panels, and tables.

A figure is a list of panels. Each panel names a plot and owns its data,
options, visibility switches (``show``) and clicked-object styles
(``objects``), so any panel can show any data::

    name: Width and accuracy
    style: {bundle: neurips2024, palette: okabe_ito}
    columns: 2
    panels:
      - plot: curves
        data: {experiments: [adaptive_mlp]}
        options: {quantities: [width:total_width]}
      - plot: scatter
        data: {experiments: [fixed_mlp, adaptive_mlp]}
        options: {x_quantity: scores:validation_Parameters, y_quantity: scores:validation_main_score}

Figure-level keys arrange the panels and set the venue style; they never
supply data. A single plot is a figure with one panel. A table document names
one table with its own ``data``, ``options`` and ``presentation``.

The same structure is validated, saved, edited in the dashboard and rendered
by ``mlwiz-plot``; :func:`migrate` upgrades documents saved by older versions.
"""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from mlwiz.analysis import plugins, registry
from mlwiz.analysis.extract import Source

DEFAULT_PALETTE = "okabe_ito"
STYLE_DEFAULTS = {
    "bundle": "neurips2024",
    "palette": DEFAULT_PALETTE,
    "width": "half",
    "height": 1.0,
    "latex": False,
    "grid": True,
}
BUNDLES = (
    "neurips2024",
    "icml2024",
    "iclr2024",
    "aistats2025",
    "cvpr2024",
    "eccv2024",
    "aaai2024",
    "uai2023",
    "tmlr2023",
    "jmlr2001",
    "probnum2025",
    "colm2026",
    "tue_ai_thesis",
    "plain",
)
PALETTES = (
    "okabe_ito",
    "paultol_muted",
    "paultol_bright",
    "paultol_high_contrast",
    "paultol_vibrant",
    "paultol_medium_contrast",
    "tue_plot",
    "pn",
)
FIGURE_KEYS = (
    "name",
    "description",
    "style",
    "columns",
    "size",
    "xlabel",
    "ylabel",
    "legend",
    "sharex",
    "sharey",
    "outer_labels",
    "objects",
    "panels",
)
PANEL_KEYS = ("plot", "description", "data", "options", "show", "visible", "objects")
TABLE_KEYS = ("table", "name", "description", "data", "options", "presentation")
DATA_KEYS = ("experiments", "artifact", "evaluation", "coordinate", "where")
SHOW_KEYS = ("title", "xlabel", "ylabel", "xticklabels", "yticklabels", "legend")
LEGENDS = ("each", "shared", "none")
# Raise it when stored data must be read again, because what is stored with it changed.
DATA_VERSION = 2


def _validate_style(style: Any) -> dict[str, Any]:
    if style is None:
        style = {}
    if not isinstance(style, dict):
        raise ValueError("style must be a mapping.")
    unknown = sorted(set(style) - set(STYLE_DEFAULTS))
    if unknown:
        raise ValueError(
            f"Unknown style option(s) {unknown}; valid: {list(STYLE_DEFAULTS)}."
        )
    merged = {**STYLE_DEFAULTS, **style}
    if merged["bundle"] not in BUNDLES:
        raise ValueError(f"style.bundle must be one of {list(BUNDLES)}.")
    if merged["palette"] not in PALETTES:
        raise ValueError(f"style.palette must be one of {list(PALETTES)}.")
    if merged["width"] not in ("half", "full"):
        raise ValueError("style.width must be 'half' or 'full'.")
    try:
        merged["height"] = float(merged["height"])
    except (TypeError, ValueError) as error:
        raise ValueError("style.height must be a number.") from error
    if not 0.2 <= merged["height"] <= 5:
        raise ValueError("style.height must be between 0.2 and 5.")
    for key in ("latex", "grid"):
        if not isinstance(merged[key], bool):
            raise ValueError(f"style.{key} must be true or false.")
    return merged


def resolve_source_path(path: str, root: Optional[Path]) -> Path:
    """Resolve a source path, refusing anything outside ``root`` when given."""
    candidate = Path(path).expanduser()
    if root is None:
        return candidate.resolve()
    root = Path(root).resolve()
    resolved = (
        (root / candidate).resolve()
        if not candidate.is_absolute()
        else candidate.resolve()
    )
    if not resolved.is_relative_to(root):
        raise ValueError(f"Experiment '{path}' is outside the results folder.")
    return resolved


def loads(text: str) -> dict:
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML: {error}") from error
    if not isinstance(value, dict):
        raise ValueError("A document must be a mapping.")
    return value


def _at(path: str, function: Callable, *args, **kwargs):
    """Call ``function``, prefixing a validation error with the field ``path``."""
    try:
        return function(*args, **kwargs)
    except ValueError as error:
        message = str(error)
        raise ValueError(message if message.startswith(path) else f"{path}: {message}") from error


@dataclass
class Data:
    """Experiments, imported data or evaluator rows that one panel or table reads."""

    experiments: list[Source] = field(default_factory=list)
    reference: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @classmethod
    def parse(cls, value, root=None):
        value = {} if value is None else value
        if not isinstance(value, dict):
            raise ValueError("data must be a mapping.")
        unknown = sorted(set(value) - set(DATA_KEYS))
        if unknown:
            raise ValueError(f"Unknown data field(s) {unknown}; valid: {list(DATA_KEYS)}.")
        if "artifact" in value and "evaluation" in value:
            raise ValueError("Choose either data.artifact or data.evaluation.")
        sources = value.get("experiments", [])
        if not isinstance(sources, list):
            raise ValueError("data.experiments must be a list.")
        experiments = []
        for index, item in enumerate(sources):
            item = {"path": item} if isinstance(item, str) else item
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise ValueError(f"data.experiments[{index}] needs a path.")
            path = resolve_source_path(item["path"], root)
            label = item.get("label") or path.name
            if not isinstance(label, str):
                raise ValueError(f"data.experiments[{index}].label must be text.")
            experiments.append(Source(label, path))
        storage = next((key for key in ("artifact", "evaluation") if key in value), None)
        reference = {}
        if storage:
            from mlwiz.analysis.inputs import descriptor

            reference = descriptor(
                {
                    "kind": storage,
                    "name": value[storage],
                    **{
                        target: value[source]
                        for source, target in (
                            ("coordinate", "x"),
                            ("where", "where"),
                        )
                        if source in value
                    },
                }
            )
        elif set(value) & {"coordinate", "where"}:
            raise ValueError("data.coordinate and data.where need data.artifact or data.evaluation.")
        return cls(experiments, reference, copy.deepcopy(value))


@dataclass
class View:
    """A registered plot or table applied to its own data."""

    definition: registry.Routine
    data: Data
    options: Any
    style: dict
    name: str = ""
    description: str = ""
    raw: dict = field(default_factory=dict)
    visible: bool = True
    show: dict[str, bool] = field(default_factory=dict)
    objects: dict = field(default_factory=dict)
    presentation: dict = field(default_factory=dict)

    @property
    def kind(self):
        return self.definition.kind


@dataclass
class Figure:
    """Plot panels arranged on one canvas with a shared venue style."""

    panels: list[View]
    style: dict
    columns: int
    size: list | None
    name: str = ""
    description: str = ""
    raw: dict = field(default_factory=dict)
    xlabel: str = ""
    ylabel: str = ""
    legend: str = "each"
    sharex: bool = False
    sharey: bool = False
    outer_labels: bool = False
    objects: dict = field(default_factory=dict)

    @property
    def kind(self):
        return registry.PLOT


def _text(payload, key):
    value = payload.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{key} must be text.")
    return value


def _unknown(payload, allowed, what):
    unknown = sorted(set(payload) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown {what} field(s) {unknown}; valid: {list(allowed)}.")


def _definition(name, kind):
    try:
        return registry.get(name, kind)
    except KeyError as error:
        raise ValueError(error.args[0]) from error


def _objects(payload):
    from mlwiz.analysis import interaction

    interaction.validate(payload.get("objects", {}))
    return copy.deepcopy(payload.get("objects", {}))


def _panel_data(value, definition, root) -> Data:
    """Data of a panel; a plot made for one evaluator always shows its rows."""
    if definition.evaluation and isinstance(value, dict):
        if value.get("evaluation", definition.evaluation) != definition.evaluation:
            raise ValueError(f"{definition.name} shows {definition.evaluation}, not {value['evaluation']}.")
        value = {**value, "evaluation": definition.evaluation}
    return Data.parse(value, root)


def _panel(payload, root, style) -> View:
    if not isinstance(payload, dict):
        raise ValueError("A panel must be a mapping.")
    _unknown(payload, PANEL_KEYS, "panel")
    if not isinstance(payload.get("plot"), str):
        raise ValueError("A panel needs 'plot' naming a registered plot.")
    definition = _definition(payload["plot"], registry.PLOT)
    data = _at("data", _panel_data, payload.get("data"), definition, root)
    options = _at("options", registry.parse_params, definition.params, payload.get("options"))
    visible = payload.get("visible", True)
    if not isinstance(visible, bool):
        raise ValueError("visible must be true or false.")
    show = payload.get("show", {})
    if (
        not isinstance(show, dict)
        or set(show) - set(SHOW_KEYS)
        or any(not isinstance(value, bool) for value in show.values())
    ):
        raise ValueError(f"show maps {list(SHOW_KEYS)} to true or false.")
    return View(
        definition,
        data,
        options,
        style,
        description=_text(payload, "description"),
        raw=copy.deepcopy(payload),
        visible=visible,
        show=dict(show),
        objects=_at("objects", _objects, payload),
    )


def _table(payload, root) -> View:
    _unknown(payload, TABLE_KEYS, "table")
    if not isinstance(payload.get("table"), str):
        raise ValueError("A table document needs 'table' naming a registered table.")
    definition = _definition(payload["table"], registry.TABLE)
    from mlwiz.analysis import tables

    presentation = _at("presentation", tables.validate, payload.get("presentation"))
    data = _at("data", Data.parse, payload.get("data"), root)
    options = _at("options", registry.parse_params, definition.params, payload.get("options"))
    if definition.name == "comparison":
        from mlwiz.analysis import comparison

        _at("options", comparison.validate, options, root)
    return View(
        definition,
        data,
        options,
        dict(STYLE_DEFAULTS),
        _text(payload, "name"),
        _text(payload, "description"),
        copy.deepcopy(payload),
        presentation=presentation,
    )


def _figure(payload, root) -> Figure:
    _unknown(payload, FIGURE_KEYS, "figure")
    style = _at("style", _validate_style, payload.get("style"))
    panels = payload.get("panels")
    if not isinstance(panels, list) or not panels:
        raise ValueError("panels must be a nonempty list of plots.")
    parsed = [_at(f"panels[{index}]", _panel, item, root, style) for index, item in enumerate(panels)]
    if not any(panel.visible for panel in parsed):
        raise ValueError("At least one panel must be visible.")
    columns = payload.get("columns", 2)
    if type(columns) is not int or columns < 1:
        raise ValueError("columns must be a positive integer.")
    size = payload.get("size")
    if size is not None and (
        not isinstance(size, list)
        or len(size) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 100 for v in size)
    ):
        raise ValueError("size must be [width, height] in inches, each in (0, 100].")
    legend = payload.get("legend", "each")
    if legend not in LEGENDS:
        raise ValueError(f"legend must be one of {list(LEGENDS)}.")
    for key in ("sharex", "sharey", "outer_labels"):
        if not isinstance(payload.get(key, False), bool):
            raise ValueError(f"{key} must be true or false.")
    return Figure(
        parsed,
        style,
        columns,
        size,
        _text(payload, "name"),
        _text(payload, "description"),
        copy.deepcopy(payload),
        xlabel=_text(payload, "xlabel"),
        ylabel=_text(payload, "ylabel"),
        legend=legend,
        sharex=payload.get("sharex", False),
        sharey=payload.get("sharey", False),
        outer_labels=payload.get("outer_labels", False),
        objects=_at("objects", _objects, payload),
    )


def parse(payload, root=None) -> View | Figure:
    """Validate a figure or table document and return its native objects.

    Errors name the field that is wrong, for example
    ``panels[1].options: Parameter 'quantity' ...``.
    """
    if isinstance(payload, (View, Figure)):
        return payload
    if not isinstance(payload, dict):
        raise ValueError("A document must be a mapping.")
    if "panels" in payload:
        return _figure(payload, root)
    if "table" in payload:
        return _table(payload, root)
    if "plot" in payload or "views" in payload:
        raise ValueError(
            "This document uses the old format; wrap plots in 'panels' "
            "(mlwiz.analysis.documents.migrate converts it)."
        )
    raise ValueError("A document needs 'panels' (a figure) or 'table'.")


def validate(payload, root=None):
    parse(payload, root)


def schema() -> dict[str, Any]:
    """The document structure as JSON: keys, allowed values and the registered plots and tables.

    ``mlwiz-plot schema <name>`` gives the options of one plot or table.
    """
    return {
        "figure": {
            "keys": list(FIGURE_KEYS),
            "panels": "list of panels (required)",
            "columns": "panels per row (default 2)",
            "size": "[width, height] in inches (default: from style)",
            "legend": list(LEGENDS),
            "sharex, sharey, outer_labels": "true or false",
            "xlabel, ylabel": "one label for the whole figure",
            "objects": "clicked-object styles of figure-level text and legends",
        },
        "panel": {
            "keys": list(PANEL_KEYS),
            "plot": [routine.name for routine in registry.routines(registry.PLOT)],
            "data": "what this panel reads (see 'data')",
            "options": "options of the plot (mlwiz-plot schema <plot>)",
            "show": {key: "true or false" for key in SHOW_KEYS},
            "visible": "true or false",
            "objects": "clicked-object styles inside this panel",
        },
        "table": {
            "keys": list(TABLE_KEYS),
            "table": [routine.name for routine in registry.routines(registry.TABLE)],
        },
        "data": {
            "keys": list(DATA_KEYS),
            "experiments": "list of paths relative to the results folder, or {path, label}",
            "artifact": "name of imported data to show instead of the experiment results",
            "evaluation": [item.name for item in plugins.evaluators()],
        },
        "style": {
            "defaults": STYLE_DEFAULTS,
            "bundle": list(BUNDLES),
            "palette": list(PALETTES),
            "width": ["half", "full"],
        },
        "split": {"by": list(SPLIT_GROUPS) + ["hp:<dotted.name>"]},
    }


def views(document, root=None) -> list[View]:
    """The panels of a figure, or the table itself."""
    document = parse(document, root)
    return document.panels if isinstance(document, Figure) else [document]


def kind(document):
    if isinstance(document, (View, Figure)):
        return document.kind
    return registry.TABLE if "table" in document else registry.PLOT


def data_key(view: View):
    values, _ = registry.split_stages(view.definition.params, registry.params_to_dict(view.options))
    identity = {
        "version": DATA_VERSION,
        "definition": view.definition.name,
        "data": _data_identity(view.data),
        "options": values,
    }
    return hashlib.sha256(_canonical(identity).encode()).hexdigest()


def _data_identity(data):
    return {
        "experiments": [[source.label, str(source.path)] for source in data.experiments],
        "measurements": data.reference,
    }


def _view_identity(view: View):
    return {
        "definition": view.definition.name,
        "kind": view.kind,
        **({"presentation": view.presentation} if view.presentation else {}),
        "visible": view.visible,
        "show": view.show,
        **({"objects": view.objects} if view.objects else {}),
        "data": _data_identity(view.data),
        "options": registry.params_to_dict(view.options),
    }


def identity(document, root=None):
    """Everything that changes the rendered output (names and descriptions do not)."""
    document = parse(document, root)
    if isinstance(document, View):
        return _view_identity(document)
    return {
        "panels": [_view_identity(panel) for panel in document.panels],
        "style": document.style,
        "columns": document.columns,
        "size": document.size,
        **({"objects": document.objects} if document.objects else {}),
        **{key: getattr(document, key) for key in ("xlabel", "ylabel", "legend", "sharex", "sharey", "outer_labels")},
    }


def fingerprint(document, root=None):
    return hashlib.sha256(_canonical(identity(document, root)).encode()).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _selections(document: dict) -> list[dict]:
    """Every data mapping of a document, including comparison rows, columns and cells."""
    output = []
    for item in document.get("panels", [document]):
        output.append(item.get("data", {}))
        if item.get("table") == "comparison":
            options = item.get("options", {})
            rows = options.get("rows", [])
            output += [row.get("data", {}) for row in rows]
            output += [column.get("value", {}).get("data", {}) for column in options.get("columns", [])]
            output += [
                value.get("data", {})
                for row in rows
                for value in row.get("cells", {}).values()
                if isinstance(value, dict)
            ]
    return output


def relative_paths(document, root):
    """Copy of ``document`` with experiment paths relative to ``root``."""
    output = copy.deepcopy(document)
    root = Path(root).resolve()
    for data in _selections(output):
        if not data:
            continue
        for index, item in enumerate(data.get("experiments", [])):
            if isinstance(item, str):
                item = data["experiments"][index] = {"path": item, "label": Path(item).name or item}
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                path = Path(item["path"])
                if path.is_absolute() and path.resolve().is_relative_to(root):
                    item["path"] = path.resolve().relative_to(root).as_posix() or "."
    return output


def input_revision(document, root, workspace):
    """Changes when imported data or evaluator rows that the document shows change."""
    from mlwiz.analysis import render
    from mlwiz.analysis.evaluations import NothingEvaluated

    revisions = []
    for view in views(document, root):
        if view.data.reference or view.definition.name == "comparison":
            try:
                revisions.append(render._context(view, root, workspace).input_revision)
            except NothingEvaluated:
                revisions.append("")
    return hashlib.sha256("|".join(revisions).encode()).hexdigest() if revisions else ""


# --------------------------------------------------------------------------- #
# Splitting a panel into several
# --------------------------------------------------------------------------- #

SPLIT_GROUPS = ("quantity", "source", "outer_fold", "config")


def split_options(definition: registry.Routine) -> list[str]:
    """Groupings a panel of ``definition`` can be split by (``hp:<name>`` is always allowed)."""
    names = {item["name"] for item in registry.schema(definition.params)}
    output = []
    if names & {"quantities", "quantity"}:
        output.append("quantity")
    output.append("source")
    if "outer_folds" in names:
        output.append("outer_fold")
    if "configs" in names:
        output.append("config")
    return output


def _split_title(by: str, value: Any, panel: dict) -> str:
    from mlwiz.analysis.render import readable

    if by == "quantity":
        return readable(str(value))
    if by == "source":
        return str(value.get("label") or Path(value["path"]).name) if isinstance(value, dict) else str(value)
    if by == "outer_fold":
        return f"Outer fold {value}"
    if by == "config":
        return f"Configuration {value}"
    return f"{by.removeprefix('hp:').rsplit('.', 1)[-1]} = {value}"


def split_panel(document: dict, index: int, by: str, values: list) -> dict:
    """Replace panel ``index`` with one panel per value of ``by``.

    ``by`` is ``quantity``, ``source``, ``outer_fold``, ``config`` or
    ``hp:<dotted.name>``. Each new panel is an independent copy that reads
    only its value (its quantity, experiment, fold, configuration or
    hyperparameter value) and is titled with it; the grouping is removed from
    its curves and colours. The figure gets a shared legend, outer labels only
    and, unless the panels show different quantities, a shared y axis.
    """
    output = copy.deepcopy(document)
    panels = output.get("panels")
    if not isinstance(panels, list) or not 0 <= index < len(panels):
        raise ValueError(f"panels[{index}] does not exist.")
    if by not in SPLIT_GROUPS and not by.startswith("hp:"):
        raise ValueError(f"Split by one of {list(SPLIT_GROUPS)} or hp:<name>; got {by!r}.")
    if not values:
        raise ValueError(f"No values of {by} to split panels[{index}] by.")
    original = panels[index]
    definition = _definition(original.get("plot", ""), registry.PLOT)
    names = {item["name"] for item in registry.schema(definition.params)}
    created = []
    for value in values:
        panel = copy.deepcopy(original)
        options = panel.setdefault("options", {})
        data = panel.setdefault("data", {})
        if by == "quantity":
            key = "quantities" if "quantities" in names else "quantity"
            if key not in names:
                raise ValueError(f"{definition.name} panels cannot be split by quantity.")
            options[key] = [value] if key == "quantities" else value
        elif by == "source":
            data["experiments"] = [copy.deepcopy(value)]
        elif by == "outer_fold":
            options["outer_folds"] = [int(value)]
        elif by == "config":
            options["configs"] = [int(value)]
            options["scope"] = "model_selection"
        else:
            if "where" not in names:
                raise ValueError(f"{definition.name} panels cannot be split by a hyperparameter.")
            options["where"] = {**options.get("where", {}), by.removeprefix("hp:"): value}
        for grouping in ("group_by", "color_by", "front_by"):
            if grouping in options:
                options[grouping] = [item for item in options[grouping] if item != by]
        if "title" in names:
            options["title"] = _split_title(by, value, panel)
        created.append(panel)
    panels[index : index + 1] = created
    output["columns"] = max(output.get("columns", 1), min(len(panels), 3)) if len(panels) > 1 else 1
    output["legend"] = "shared"
    output["outer_labels"] = True
    if by != "quantity":
        output["sharey"] = True
    return output


def split_values(document: dict, index: int, by: str, root: Path) -> list:
    """The values of ``by`` that panel ``index`` currently shows, read from its experiments."""
    from mlwiz.analysis import context

    view = views(document, root)[index]
    panel = document["panels"][index]
    options = registry.params_to_dict(view.options)
    if by == "source":
        return copy.deepcopy(panel.get("data", {}).get("experiments", []))
    if view.data.reference:
        raise ValueError("Panels reading stored measurements are split with their data filters.")
    scope = options.get("scope", "final_runs")
    found = context.experiment_context(view.data.experiments, scope)
    if by == "quantity":
        patterns = options.get("quantities") or [options.get("quantity")]
        return [q for q in found["quantities"] if any(p and fnmatch.fnmatchcase(q, p) for p in patterns)]
    if by == "outer_fold":
        wanted = options.get("outer_folds") or found["outer_folds"]
        return [fold for fold in found["outer_folds"] if fold in wanted]
    if by == "config":
        wanted = options.get("configs") or found["configs"]
        return [config for config in found["configs"] if config in wanted]
    name = by.removeprefix("hp:")
    item = next((h for h in found["hyperparameters"] if h["name"] == name), None)
    if item is None:
        raise ValueError(f"No hyperparameter {name!r} in the selected runs.")
    wanted = options.get("where", {}).get(name)
    if wanted is None:
        return list(item["values"])
    wanted = wanted if isinstance(wanted, list) else [wanted]
    return [value for value in item["values"] if value in wanted]


# --------------------------------------------------------------------------- #
# Documents saved by older versions
# --------------------------------------------------------------------------- #

RENAMED = {name: new for name, new in registry.RENAMED.items() if name != "model_size"}


def _migrate_options(name: str, options: dict, notes: list[str]) -> tuple[str, dict, Optional[str]]:
    """New plot name, options and the old ``panel_by`` grouping (if it must become panels)."""
    options = copy.deepcopy(options or {})
    panel_by = None
    if name == "trajectory":
        panel_by = options.pop("panel_by", "quantity")
        options.pop("columns", None)
        options.pop("sharey", None)
    elif name == "data_scaling":
        options.setdefault("quantity", "result:test_main_score")
        options.setdefault("group_by", [])
        options.setdefault("xscale", "log")
    elif name == "pareto_frontier":
        panel_by = options.pop("panel_by", "none")
        options.pop("columns", None)
        options.setdefault("scope", "model_selection")
        options.setdefault("level", "config")
        options.setdefault("error_bars", False)
    elif name == "scatter":
        directions = options.pop("pareto", "none")
        per_group = options.pop("pareto_per_group", False)
        if directions != "none":
            x_direction, y_direction = directions.split("-")
            options["objectives"] = [
                f"{x_direction}:{options.get('x_quantity', 'derived:parameter_count')}",
                f"{y_direction}:{options.get('y_quantity', 'result:test_main_score')}",
            ]
            if per_group:
                options["front_by"] = list(options.get("color_by", ["source"]))
    elif name == "compare_experiments":
        quantity = options.get("quantity", "result:test_main_score")
        if quantity.startswith("assessment:"):
            options["quantity"] = "result:" + quantity.split(":", 1)[1]
            notes.append(f"{quantity} now reads the final runs ({options['quantity']}).")
        if options.pop("x_values", None) or options.pop("series", None):
            notes.append("Values typed per experiment were dropped; use a sweep over a hyperparameter instead.")
        options.pop("series", None)
        options["kind"] = "bar"
        options.setdefault("group_by", ["source"])
    return RENAMED.get(name, name), options, None if panel_by in (None, "", "none") else panel_by


def _migrate_panel(panel: dict, shared_data, notes, resolve) -> list[dict]:
    if panel.get("name") and not panel.get("options", {}).get("title"):
        notes.append(f"Plot name '{panel['name']}' was dropped; set options.title to show it on the plot.")
    name, options, panel_by = _migrate_options(panel.get("plot", ""), panel.get("options", {}), notes)
    output = {"plot": name}
    data = panel.get("data", shared_data)
    if data is not None:
        output["data"] = copy.deepcopy(data)
    if options:
        output["options"] = options
    if panel.get("description"):
        output["description"] = panel["description"]
    for key in ("show", "visible", "objects"):
        if key in panel:
            output[key] = copy.deepcopy(panel[key])
    if panel_by is None:
        return [output]
    by = panel_by.replace("hp.", "hp:", 1)
    values = None
    if by == "quantity":
        quantities = options.get("quantities", ["scores:validation_main_score"])
        if len(quantities) == 1:
            return [output]
        if not any(set(q) & set("*?[") for q in quantities):
            values = quantities
    elif by == "source":
        values = output.get("data", {}).get("experiments") or None
    if values is None and resolve is not None:
        values = resolve({"panels": [output]}, 0, by)
    if not values:
        notes.append(f"Panels by {panel_by} became one panel; use Split into panels to restore them.")
        return [output]
    notes.append(f"Panels by {panel_by} are now {len(values)} separate panels.")
    return split_panel({"panels": [output]}, 0, by, values)["panels"]


# Defaults of MLWiz 1.8.0-1.8.1 that differ from those of the plot or table that replaced them.
_SPEC_DEFAULTS = {
    "compare_experiments": {"quantity": "result:test_main_score"},
    "endpoint_distribution": {"quantity": "result:test_main_score"},
    "pareto_frontier": {"x_quantity": "", "y_quantity": ""},
    "scatter": {"y_quantity": "result:test_main_score"},
    "summary": {"quantities": ["result:test_main_score", "derived:parameter_count"]},
}


def _migrate_spec(spec: dict, resolve: Optional[Callable]) -> tuple[dict, list[str]]:
    """Convert a spec of MLWiz 1.8.0-1.8.1 (``routine``, ``sources`` and ``params``)."""
    name = spec["routine"]
    options = {**_SPEC_DEFAULTS.get(name, {}), **copy.deepcopy(spec.get("params") or {})}
    item = {"data": {"experiments": copy.deepcopy(spec.get("sources") or [])}, "options": options}
    output = {}
    if spec.get("name"):
        output["name"] = spec["name"]
    if spec.get("notes"):
        output["description"] = spec["notes"]
    is_table = spec.get("kind") == registry.TABLE or name == "model_size"
    if "kind" not in spec and not is_table:
        try:
            is_table = registry.get(name).kind == registry.TABLE
        except KeyError:
            pass  # a renamed plot, or a plugin that is not loaded
    if is_table:
        return migrate({**output, "table": name, **item}, resolve)[0], []

    if spec.get("style"):
        output["style"] = copy.deepcopy(spec["style"])
    columns = sharey = None
    if name in ("trajectory", "pareto_frontier"):
        columns, sharey = options.pop("columns", None), options.pop("sharey", None)
    if name == "pareto_frontier" and "connect" in options:
        options["connector"] = "step" if options.pop("connect") else "none"
    dropped = []
    if name == "compare_experiments" and options.pop("show_runs", False):
        dropped.append("Single runs are no longer drawn over the bars of an experiment comparison.")
    figure, notes = migrate({**output, "columns": 1, "views": [{"plot": name, **item}]}, resolve)
    if len(figure["panels"]) > 1:
        if columns:
            figure["columns"] = min(len(figure["panels"]), columns)
        if sharey:
            figure["sharey"] = True
    return figure, dropped + notes


def migrate(payload: dict, resolve: Optional[Callable] = None) -> tuple[dict, list[str]]:
    """Convert a document saved by an older MLWiz version; returns ``(document, notes)``.

    Single plots become one-panel figures, ``views`` become ``panels``,
    figure-level data moves into each panel, merged plot types get their new
    names, and ``panel_by`` grids become separate panels. Specs of MLWiz
    1.8.0-1.8.1 (``routine``, ``sources``, ``params``) are converted too.
    ``resolve(document, index, by)`` may supply the split values that need the
    experiments (see :func:`split_values`). Current documents, and anything
    that is not a known format, are returned unchanged.
    """
    notes: list[str] = []
    if not isinstance(payload, dict):
        return payload, notes
    if isinstance(payload.get("routine"), str) and not {"plot", "table", "panels", "views"} & set(payload):
        return _migrate_spec(payload, resolve)
    if not {"plot", "table", "panels", "views"} & set(payload):
        return payload, notes
    if "table" in payload:
        if payload["table"] != "model_size":
            return payload, notes
        output = copy.deepcopy(payload)
        output["table"] = "summary"
        options = output.setdefault("options", {})
        options.setdefault("quantities", ["derived:parameter_count"])
        options.setdefault("number_format", "auto")
        options.setdefault("decimals", 1)
        output.pop("style", None)
        return output, ["Model size tables are now summary tables."]
    if "panels" in payload and "views" not in payload and "plot" not in payload:
        if not any(panel.get("plot") in RENAMED or "name" in panel or "style" in panel for panel in payload["panels"]):
            return payload, notes
    if "plot" in payload:
        old = {key: payload[key] for key in ("plot", "data", "options", "visible", "show", "objects") if key in payload}
        figure = {key: payload[key] for key in ("name", "description", "style") if key in payload}
        figure["panels"] = [old]
        figure["columns"] = 1
        payload = figure
    figure = {key: copy.deepcopy(value) for key, value in payload.items() if key not in ("views", "panels", "data")}
    source_panels = payload.get("panels", payload.get("views", []))
    styles = [panel.get("style") for panel in source_panels if panel.get("style")]
    if styles:
        figure["style"] = {**styles[0], **figure.get("style", {})}
        if any(style != styles[0] for style in styles):
            notes.append("Panels had different venue styles; the figure now uses one style.")
    panels = []
    for panel in source_panels:
        panels += _migrate_panel(panel, payload.get("data"), notes, resolve)
    figure["panels"] = panels
    if len(panels) > len(source_panels):
        figure.setdefault("legend", "shared")
        figure.setdefault("outer_labels", True)
        if figure.get("columns", 2) == 1 and len(source_panels) == 1:
            figure["columns"] = min(len(panels), 3)
    return figure, notes


def python_script(
    document: dict,
    root: Path | None = None,
    workspace: Path | None = None,
    plugins=(),
    fmt="pdf",
) -> str:
    """A Python script that renders ``document`` with the same call as the dashboard."""
    from mlwiz.analysis import render

    root = Path(root or ".")
    workspace = Path(workspace) if workspace is not None else root.parent / ".mlwiz-workspace"
    name = render.workspace_slug(document.get("name") or document.get("table") or "figure")
    serialized = repr(json.dumps(document, ensure_ascii=False))
    output = (
        f"Path({name + '.tex'!r}).write_text(render.table_text(result.table, 'latex'))"
        if kind(document) == registry.TABLE
        else f"Path({name + '.' + fmt!r}).write_bytes(render.figure_bytes(result.figure, {fmt!r}))"
    )
    return f"""from pathlib import Path
import json
from mlwiz.analysis import registry, render
from mlwiz.analysis.workspace import Workspace

registry.load_plugins({list(plugins)!r})
document = json.loads({serialized})
root = Path({str(root)!r})
workspace = Workspace(root, Path({str(workspace)!r}))
result = render.render(document, root=root, workspace=workspace)
{output}
result.data.to_csv({name + "_data.csv"!r}, index=False)
"""
