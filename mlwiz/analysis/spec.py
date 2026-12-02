"""Versioned JSON specs that fully describe one figure or table.

A spec is plain JSON, so it can be saved in a workspace, sent from the
dashboard, passed to ``mlwiz-plot``, or written by an agent::

    {
      "version": 1,
      "kind": "plot",
      "routine": "trajectory",
      "name": "Validation accuracy",
      "sources": [{"label": "SOAP", "path": "MLP/mlp_soap_Spiral"}],
      "params": {"quantity": "scores:validation_main_score", "ymin": 90},
      "style": {"bundle": "iclr2024", "palette": "paultol_muted", "width": "half"}
    }

Source paths are resolved against a root folder (the dashboard's
``--logdir`` or the command's ``--root``) and may not leave it.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from mlwiz.analysis import registry
from mlwiz.analysis.extract import Source

SPEC_VERSION = 1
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


@dataclass
class Spec:
    """A validated spec; ``params`` is an instance of the routine's dataclass."""

    kind: str
    routine: str
    sources: list[Source]
    params: Any
    style: dict[str, Any] = field(default_factory=dict)
    name: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    input: dict[str, Any] = field(default_factory=dict)

    @property
    def definition(self) -> registry.Routine:
        return registry.get(self.routine, self.kind)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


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
    resolved = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Source '{path}' is outside the results root.")
    return resolved


def parse(payload: dict[str, Any], root: Optional[Path] = None) -> Spec:
    """Validate a JSON spec and resolve its sources."""
    if not isinstance(payload, dict):
        raise ValueError("A spec must be a JSON object.")
    allowed = {"version", "kind", "routine", "name", "sources", "params", "style", "notes", "input"}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"Unknown spec field(s): {', '.join(unknown)}.")
    version = payload.get("version", SPEC_VERSION)
    if version != SPEC_VERSION:
        raise ValueError(f"Unsupported spec version {version}; expected {SPEC_VERSION}.")
    kind = payload.get("kind", registry.PLOT)
    if kind not in (registry.PLOT, registry.TABLE):
        raise ValueError("'kind' must be 'plot' or 'table'.")
    name = payload.get("routine")
    if not isinstance(name, str):
        raise ValueError("'routine' must name a registered routine.")
    try:
        routine = registry.get(name, kind)
    except KeyError as error:
        raise ValueError(error.args[0] if error.args else str(error)) from error
    sources_payload = payload.get("sources", [])
    if not isinstance(sources_payload, list):
        raise ValueError("'sources' must be a list.")
    sources = []
    for index, item in enumerate(sources_payload):
        if isinstance(item, str):
            item = {"path": item}
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ValueError(f"Source {index + 1} needs a 'path' string.")
        path = resolve_source_path(item["path"], root)
        label = item.get("label") or path.name
        if not isinstance(label, str):
            raise ValueError(f"Source {index + 1} has a non-text label.")
        sources.append(Source(label, path))
    params = registry.parse_params(routine.params, payload.get("params"))
    style = _validate_style(payload.get("style"))
    title = payload.get("name", "")
    if not isinstance(title, str):
        raise ValueError("'name' must be text.")
    from mlwiz.analysis.inputs import descriptor
    input_ref = descriptor(payload.get("input"))
    raw = copy.deepcopy(payload)
    raw.update({"version": SPEC_VERSION, "kind": kind, "style": style, "params": registry.params_to_dict(params)})
    return Spec(kind, name, sources, params, style, title, raw, input=input_ref)


def data_key(spec: Spec) -> str:
    """Hash of everything that affects the extracted data (not axis limits or style)."""
    values = registry.params_to_dict(spec.params)
    data_values, _ = registry.split_stages(spec.definition.params, values)
    material = {
        "routine": spec.routine,
        "kind": spec.kind,
        "input": spec.input,
        "sources": [[s.label, str(s.path)] for s in spec.sources],
        "params": data_values,
    }
    return hashlib.sha1(_canonical(material).encode()).hexdigest()


def spec_hash(payload: dict[str, Any]) -> str:
    """Stable hash of a whole spec (ignoring its free-text name and notes)."""
    material = {k: v for k, v in payload.items() if k not in {"name", "notes"}}
    return hashlib.sha1(_canonical(material).encode()).hexdigest()


def relative_sources(payload: dict[str, Any], root: Path) -> dict[str, Any]:
    """Return a copy of ``payload`` whose source paths are relative to ``root`` when possible."""
    output = copy.deepcopy(payload)
    root = Path(root).resolve()
    sources = output.get("sources", [])
    for index, item in enumerate(sources):
        if isinstance(item, str):
            item = sources[index] = {"path": item, "label": Path(item).name or item}
        if isinstance(item, dict) and isinstance(item.get("path"), str):
            path = Path(item["path"])
            if path.is_absolute() and path.resolve().is_relative_to(root):
                item["path"] = path.resolve().relative_to(root).as_posix() or "."
    return output
