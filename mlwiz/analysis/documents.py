"""Human-readable analysis documents, accepted as YAML or JSON.

A view names a plot or table and its data. A figure arranges views. Parameters
remain those of the registered definition, avoiding a second plotting language.
"""
from __future__ import annotations

from pathlib import Path
import copy
import yaml

from mlwiz.analysis import render, spec
from mlwiz.analysis.figures import render_figure


def loads(text: str) -> dict:
    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid analysis YAML: {error}") from error
    if not isinstance(document, dict):
        raise ValueError("An analysis document must be a mapping.")
    return document


def view_spec(view: dict, defaults: dict | None = None) -> dict:
    """Compile a view to the existing execution spec; never change input data."""
    if not isinstance(view, dict):
        raise ValueError("A view must be a mapping.")
    shared = defaults or {}
    allowed = {"name", "description", "data", "plot", "table", "options", "style"}
    unknown = set(view) - allowed
    if unknown:
        raise ValueError(f"Unknown view fields: {sorted(unknown)}")
    choices = [key for key in ("plot", "table") if key in view]
    if len(choices) != 1 or not isinstance(view[choices[0]], str):
        raise ValueError("A view must name exactly one plot or table.")
    kind = choices[0]
    data = copy.deepcopy(view.get("data", shared.get("data", {})))
    if not isinstance(data, dict):
        raise ValueError("View data must be a mapping.")
    unknown = set(data) - {"experiments", "artifact", "evaluation", "parameters", "coordinate", "where"}
    if unknown:
        raise ValueError(f"Unknown data fields: {sorted(unknown)}")
    if "artifact" in data and "evaluation" in data:
        raise ValueError("Choose either an artifact or evaluator output.")
    payload = {"kind": kind, "routine": view[kind], "name": view.get("name", ""),
               "notes": view.get("description", ""), "sources": data.get("experiments", []),
               "params": copy.deepcopy(view.get("options", {})),
               "style": {**shared.get("style", {}), **view.get("style", {})}}
    stored = next((key for key in ("artifact", "evaluation") if key in data), None)
    if stored:
        reference = {"kind": stored, "name": data[stored]}
        for external, internal in (("parameters", "params"), ("coordinate", "x"), ("where", "where")):
            if external in data:
                reference[internal] = data[external]
        payload["input"] = reference
    elif set(data) & {"parameters", "coordinate", "where"}:
        raise ValueError("parameters, coordinate and where in data require a stored input; use view options for experiment selection.")
    return payload


def render_document(document: dict, root: Path | None = None, workspace=None, cache=None):
    """Render one view or a figure of views through registered MLWiz routines."""
    validate(document, root)
    if "views" not in document:
        return render.render(view_spec(document), root, workspace, cache)
    allowed = {"name", "description", "data", "style", "columns", "size", "views"}
    unknown = set(document) - allowed
    if unknown:
        raise ValueError(f"Unknown figure fields: {sorted(unknown)}")
    if not isinstance(document["views"], list) or not document["views"]:
        raise ValueError("A figure needs a nonempty list of views.")
    figure = {key: copy.deepcopy(document[key]) for key in ("name", "description", "style", "columns", "size") if key in document}
    figure["views"] = [view_spec(view, document) for view in document["views"]]
    return render_figure(figure, root, workspace, cache)


def is_document(payload: dict) -> bool:
    return any(key in payload for key in ("plot", "table", "views"))


def kind(document: dict) -> str:
    return "table" if "table" in document else "plot"


def validate(document: dict, root: Path | None = None) -> None:
    """Validate all views without reading experiment data or drawing."""
    if "views" not in document:
        spec.parse(view_spec(document), root)
        return
    allowed = {"name", "description", "data", "style", "columns", "size", "views"}
    unknown = set(document) - allowed
    if unknown:
        raise ValueError(f"Unknown figure fields: {sorted(unknown)}")
    views = document["views"]
    if not isinstance(views, list) or not views:
        raise ValueError("A figure needs a nonempty list of views.")
    for view in views:
        parsed = spec.parse(view_spec(view, document), root)
        if parsed.kind != "plot":
            raise ValueError("Figure panels currently require plots.")
    columns = document.get("columns", 2)
    if type(columns) is not int or columns < 1:
        raise ValueError("Figure columns must be a positive integer.")


def from_spec(payload: dict) -> dict:
    """Expose one execution spec as a compact, editable view."""
    data = {}
    if payload.get("sources"):
        data["experiments"] = copy.deepcopy(payload["sources"])
    reference = payload.get("input")
    if reference:
        data[reference["kind"]] = reference["name"]
        for internal, external in (("params", "parameters"), ("x", "coordinate"), ("where", "where")):
            if reference.get(internal):
                data[external] = copy.deepcopy(reference[internal])
    output = {payload.get("kind", "plot"): payload["routine"]}
    for old, new in (("name", "name"), ("notes", "description"), ("params", "options"), ("style", "style")):
        if payload.get(old):
            output[new] = copy.deepcopy(payload[old])
    if data:
        output["data"] = data
    return output


def python_script(document: dict, root: Path, workspace: Path, plugins=(), fmt="pdf") -> str:
    """Export a document and the same rendering call used by the dashboard."""
    import json
    name = render.workspace_slug(document.get("name") or document.get("plot") or document.get("table") or "figure")
    serialized = repr(json.dumps(document, ensure_ascii=False))
    output = (f"Path({name + '.tex'!r}).write_text(render.table_text(result.table, 'latex'))"
              if kind(document) == "table" else
              f"Path({name + '.' + fmt!r}).write_bytes(render.figure_bytes(result.figure, {fmt!r}))")
    return f"""from pathlib import Path
import json
from mlwiz.analysis import registry, render
from mlwiz.analysis.documents import render_document
from mlwiz.analysis.workspace import Workspace

registry.load_plugins({list(plugins)!r})
document = json.loads({serialized})
root = Path({str(root)!r})
workspace = Workspace(root, Path({str(workspace)!r}))
result = render_document(document, root=root, workspace=workspace)
{output}
result.data.to_csv({name + '_data.csv'!r}, index=False)
"""


def execution_specs(document: dict) -> list[dict]:
    """The executable views of either an authoring document or an internal spec."""
    if not is_document(document):
        return [document]
    if "views" in document:
        return [view_spec(view, document) for view in document["views"]]
    return [view_spec(document)]


def validate_payload(payload: dict, root=None) -> None:
    if is_document(payload):
        validate(payload, root)
    else:
        spec.parse(payload, root)


def render_payload(payload: dict, root=None, workspace=None, cache=None, context_for=None):
    if is_document(payload):
        return render_document(payload, root, workspace, cache)
    return render.render(payload, root, workspace, cache, context_for)


def payload_kind(payload: dict) -> str:
    return kind(payload) if is_document(payload) else payload.get("kind", "plot")


def relative_payload(payload: dict, root: Path) -> dict:
    if not is_document(payload):
        return spec.relative_sources(payload, root)
    output = copy.deepcopy(payload)
    for view in [output, *output.get("views", [])]:
        data = view.get("data", {})
        if "experiments" in data:
            data["experiments"] = spec.relative_sources({"sources": data["experiments"]}, root)["sources"]
    return output


def input_revision(payload: dict, root, workspace) -> str:
    """Track every stored input in a figure when reconnecting a render job."""
    import hashlib
    revisions = []
    for view in execution_specs(payload):
        parsed = spec.parse(view, root)
        if parsed.input:
            revisions.append(render._context(parsed, root, workspace).input_revision)
    return hashlib.sha256("|".join(revisions).encode()).hexdigest() if revisions else ""
