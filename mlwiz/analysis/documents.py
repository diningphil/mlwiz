"""Native analysis documents: data selections, plot/table views and composed figures.

The same model is validated, saved, edited and rendered. There is no execution
spec format and no conversion between authoring and rendering dictionaries.
"""

from __future__ import annotations
import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import yaml
from mlwiz.analysis import registry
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


def _validate_style(style: Any) -> dict[str, Any]:
    if style is None:
        style = {}
    if not isinstance(style, dict):
        raise ValueError("'style' must be an object.")
    unknown = sorted(set(style) - set(STYLE_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown style option(s): {', '.join(unknown)}.")
    merged = {**STYLE_DEFAULTS, **style}
    if merged["bundle"] not in BUNDLES:
        raise ValueError(f"Unknown style bundle '{merged['bundle']}'.")
    if merged["palette"] not in PALETTES:
        raise ValueError(f"Unknown palette '{merged['palette']}'.")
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
        raise ValueError(f"Source '{path}' is outside the results root.")
    return resolved


def loads(text: str) -> dict:
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid analysis YAML: {error}") from error
    if not isinstance(value, dict):
        raise ValueError("An analysis document must be a mapping.")
    return value


@dataclass
class Data:
    """A selection of experiment results or stored measurements."""

    experiments: list[Source] = field(default_factory=list)
    reference: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @classmethod
    def parse(cls, value, root=None):
        value = {} if value is None else value
        if not isinstance(value, dict):
            raise ValueError("View data must be a mapping.")
        unknown = set(value) - {
            "experiments",
            "artifact",
            "evaluation",
            "parameters",
            "coordinate",
            "where",
        }
        if unknown:
            raise ValueError(f"Unknown data fields: {sorted(unknown)}")
        if "artifact" in value and "evaluation" in value:
            raise ValueError("Choose either an artifact or evaluator output.")
        sources = value.get("experiments", [])
        if not isinstance(sources, list):
            raise ValueError("data.experiments must be a list.")
        experiments = []
        for item in sources:
            item = {"path": item} if isinstance(item, str) else item
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise ValueError("Each experiment needs a path string.")
            path = resolve_source_path(item["path"], root)
            label = item.get("label") or path.name
            if not isinstance(label, str):
                raise ValueError("Experiment labels must be text.")
            experiments.append(Source(label, path))
        storage = next(
            (key for key in ("artifact", "evaluation") if key in value), None
        )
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
                            ("parameters", "params"),
                            ("coordinate", "x"),
                            ("where", "where"),
                        )
                        if source in value
                    },
                }
            )
        elif set(value) & {"parameters", "coordinate", "where"}:
            raise ValueError(
                "parameters, coordinate and where in data require stored measurements."
            )
        return cls(experiments, reference, copy.deepcopy(value))


@dataclass
class View:
    """A registered plot or table applied to a data selection."""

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
    """A layout of independently bound views; data at figure level is an import default."""

    views: list[View]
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
        return "plot"


def _text(payload, key):
    value = payload.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{key} must be text.")
    return value


def parse(payload, root=None, *, defaults=None) -> View | Figure:
    if isinstance(payload, (View, Figure)):
        return payload
    if not isinstance(payload, dict):
        raise ValueError("An analysis document must be a mapping.")
    shared = defaults or {}
    common = {"name", "description", "data", "style", "objects", "presentation"}
    from mlwiz.analysis import interaction

    interaction.validate(payload.get("objects", {}))
    is_figure = "views" in payload
    allowed = common | (
        {
            "views",
            "columns",
            "size",
            "xlabel",
            "ylabel",
            "legend",
            "sharex",
            "sharey",
            "outer_labels",
        }
        if is_figure
        else {"plot", "table", "options", "visible", "show"}
    )
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"Unknown document fields: {sorted(unknown)}")
    name, description = _text(payload, "name"), _text(payload, "description")
    own_style = payload.get("style") or {}
    if not isinstance(own_style, dict):
        raise ValueError("style must be a mapping.")
    inherited_style = {**shared.get("style", {}), **own_style}
    style = _validate_style(inherited_style)
    if is_figure and "presentation" in payload:
        raise ValueError("presentation controls apply to individual tables only.")
    if is_figure:
        children = payload["views"]
        if not isinstance(children, list) or not children:
            raise ValueError("A figure needs a nonempty list of views.")
        columns = payload.get("columns", 2)
        if type(columns) is not int or columns < 1:
            raise ValueError("Figure columns must be a positive integer.")
        size = payload.get("size")
        if size is not None and (
            not isinstance(size, list)
            or len(size) != 2
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not 0 < v <= 100
                for v in size
            )
        ):
            raise ValueError(
                "Figure size must be [width, height] in inches, each in (0, 100]."
            )
        views = [parse(child, root, defaults=payload) for child in children]
        if any(not isinstance(view, View) or view.kind != "plot" for view in views):
            raise ValueError("Figure panels currently require plots.")
        if not any(view.visible for view in views):
            raise ValueError("A grid needs at least one visible plot.")
        legend = payload.get("legend", "each")
        if legend not in ("each", "shared", "none"):
            raise ValueError("Figure legend must be each, shared or none.")
        for key in ("sharex", "sharey", "outer_labels"):
            if not isinstance(payload.get(key, False), bool):
                raise ValueError(f"{key} must be true or false.")
        return Figure(
            views,
            style,
            columns,
            size,
            name,
            description,
            copy.deepcopy(payload),
            xlabel=_text(payload, "xlabel"),
            ylabel=_text(payload, "ylabel"),
            legend=legend,
            sharex=payload.get("sharex", False),
            sharey=payload.get("sharey", False),
            outer_labels=payload.get("outer_labels", False),
            objects=copy.deepcopy(payload.get("objects", {})),
        )
    selectors = [key for key in ("plot", "table") if key in payload]
    if len(selectors) != 1 or not isinstance(payload[selectors[0]], str):
        raise ValueError("A view must name exactly one plot or table.")
    try:
        definition = registry.get(payload[selectors[0]], selectors[0])
    except KeyError as error:
        raise ValueError(error.args[0]) from error
    from mlwiz.analysis import tables
    presentation=tables.validate(payload.get("presentation"))
    if presentation and definition.kind!="table":
        raise ValueError("presentation controls apply to tables only.")
    data = Data.parse(payload.get("data", shared.get("data", {})), root)
    options = registry.parse_params(definition.params, payload.get("options"))
    if definition.name=="comparison":
        from mlwiz.analysis import comparison
        comparison.validate(options,root)
    visible = payload.get("visible", True)
    show = payload.get("show", {})
    if not isinstance(visible, bool):
        raise ValueError("visible must be true or false.")
    if (
        not isinstance(show, dict)
        or set(show)
        - {"xlabel", "ylabel", "xticklabels", "yticklabels", "legend", "title"}
        or any(not isinstance(value, bool) for value in show.values())
    ):
        raise ValueError(
            "show accepts boolean xlabel, ylabel, xticklabels, yticklabels, legend and title settings."
        )
    return View(
        definition,
        data,
        options,
        style,
        name,
        description,
        copy.deepcopy(payload),
        visible=visible,
        show=dict(show),
        objects=copy.deepcopy(payload.get("objects", {})),
        presentation=presentation,
    )


def validate(payload, root=None):
    parse(payload, root)


def views(document, root=None):
    document = parse(document, root)
    return document.views if isinstance(document, Figure) else [document]


def kind(document):
    if isinstance(document, (View, Figure)):
        return document.kind
    return "table" if "table" in document else "plot"


def data_key(view: View):
    values, _ = registry.split_stages(
        view.definition.params, registry.params_to_dict(view.options)
    )
    return hashlib.sha256(
        _canonical(
            {
                "definition": view.definition.name,
                "data": _data_identity(view.data),
                "options": values,
            }
        ).encode()
    ).hexdigest()


def _data_identity(data):
    return {
        "experiments": [
            [source.label, str(source.path)] for source in data.experiments
        ],
        "measurements": data.reference,
    }


def identity(document, root=None):
    document = parse(document, root)
    if isinstance(document, Figure):
        return {
            "views": [identity(view) for view in document.views],
            "style": document.style,
            "columns": document.columns,
            **({"objects": document.objects} if document.objects else {}),
            "size": document.size,
            **{
                key: getattr(document, key)
                for key in (
                    "xlabel",
                    "ylabel",
                    "legend",
                    "sharex",
                    "sharey",
                    "outer_labels",
                )
            },
        }
    return {
        "definition": document.definition.name,
        "kind": document.kind,
        **({"presentation": document.presentation} if document.presentation else {}),
        "visible": document.visible,
        "show": document.show,
        **({"objects": document.objects} if document.objects else {}),
        "data": _data_identity(document.data),
        "options": registry.params_to_dict(document.options),
        "style": document.style,
    }


def fingerprint(document, root=None):
    return hashlib.sha256(_canonical(identity(document, root)).encode()).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def relative_paths(document, root):
    output = copy.deepcopy(document)
    root = Path(root).resolve()
    for view in [output, *output.get("views", [])]:
        selections=[view.get("data",{})]
        if view.get("table")=="comparison":
            options=view.get("options",{})
            selections += [row.get("data",{}) for row in options.get("rows",[])]
            selections += [column.get("value",{}).get("data",{}) for column in options.get("columns",[])]
            selections += [value.get("data",{}) for row in options.get("rows",[]) for value in row.get("cells",{}).values() if isinstance(value,dict)]
        for data in selections:
            _relative_selection(data,root)
    return output


def _relative_selection(data,root):
    if not data:return
    for index, item in enumerate(data.get("experiments", [])):
        if isinstance(item, str):
            item = data["experiments"][index] = {
                "path": item,
                "label": Path(item).name or item,
            }
        if isinstance(item, dict) and isinstance(item.get("path"), str):
            path = Path(item["path"])
            if path.is_absolute() and path.resolve().is_relative_to(root):
                item["path"] = path.resolve().relative_to(root).as_posix() or "."


def input_revision(document, root, workspace):
    from mlwiz.analysis import render

    revisions = [
        render._context(view, root, workspace).input_revision
        for view in views(document, root)
        if view.data.reference or view.definition.name=="comparison"
    ]
    return hashlib.sha256("|".join(revisions).encode()).hexdigest() if revisions else ""


def python_script(
    document: dict,
    root: Path | None = None,
    workspace: Path | None = None,
    plugins=(),
    fmt="pdf",
) -> str:
    """Export a document and the same rendering call used by the dashboard."""
    from mlwiz.analysis import render
    import json

    root = Path(root or ".")
    workspace = (
        Path(workspace) if workspace is not None else root.parent / ".mlwiz-workspace"
    )
    name = render.workspace_slug(
        document.get("name")
        or document.get("plot")
        or document.get("table")
        or "figure"
    )
    serialized = repr(json.dumps(document, ensure_ascii=False))
    output = (
        f"Path({name + '.tex'!r}).write_text(render.table_text(result.table, 'latex'))"
        if kind(document) == "table"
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
