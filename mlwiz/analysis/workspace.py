"""Per-experiment workspace that stores specs and evaluator outputs.

Result folders are never written to. A workspace lives in
``~/.cache/mlwiz/workspaces/<hash of the results root>/`` unless a folder is
given explicitly, so reopening the dashboard on the same results lists the
plots and tables saved before.

Layout::

    workspace.json          the results root this workspace belongs to
    specs/<id>.json         saved specs, with created/updated timestamps
    evaluations/<name>/<key>.csv + .json   evaluator outputs and their inputs
    previews/<hash>.json    last rendered PNG and timestamp per exact spec
    renders/                files written by "save render"
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import pandas as pd

_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def default_workspace(root: Path) -> Path:
    """Return the default workspace folder for a results root."""
    base = Path(os.environ.get("MLWIZ_WORKSPACE_HOME", Path.home() / ".cache" / "mlwiz" / "workspaces"))
    digest = hashlib.sha1(str(Path(root).resolve()).encode()).hexdigest()[:16]
    return base / digest


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def slug(text: str) -> str:
    """Turn a free-text name into a spec id."""
    value = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48]
    return value or "untitled"


class Workspace:
    """Read and write saved specs and evaluator outputs for one results root."""

    def __init__(self, root: Path, folder: Optional[Path] = None):
        self.root = Path(root).resolve()
        self.folder = Path(folder).expanduser().resolve() if folder else default_workspace(self.root)
        if self.folder.is_relative_to(self.root):
            raise ValueError("The workspace must not be inside the results folder.")
        self.folder.mkdir(parents=True, exist_ok=True)
        manifest = self.folder / "workspace.json"
        if not manifest.exists():
            _atomic_write(manifest, json.dumps({"root": str(self.root), "created": time.time()}, indent=2))

    @property
    def specs_folder(self) -> Path:
        return self.folder / "specs"

    def _spec_path(self, spec_id: str) -> Path:
        if not _ID_PATTERN.fullmatch(spec_id):
            raise ValueError("Spec ids use lowercase letters, digits, '-' and '_'.")
        return self.specs_folder / f"{spec_id}.json"

    def list_specs(self) -> list[dict[str, Any]]:
        """Return saved specs, most recently updated first."""
        items = []
        if self.specs_folder.is_dir():
            for path in self.specs_folder.glob("*.json"):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                items.append(record)
        return sorted(items, key=lambda r: r.get("updated", 0), reverse=True)

    def get_spec(self, spec_id: str) -> dict[str, Any]:
        path = self._spec_path(spec_id)
        if not path.is_file():
            raise FileNotFoundError(spec_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def save_spec(self, spec: dict[str, Any], spec_id: Optional[str] = None) -> dict[str, Any]:
        """Create or overwrite a saved spec and return its record."""
        now = time.time()
        if spec_id is None:
            base = slug(spec.get("name") or spec.get("routine", "spec"))
            spec_id, counter = base, 2
            while self._spec_path(spec_id).exists():
                spec_id, counter = f"{base}-{counter}", counter + 1
        path = self._spec_path(spec_id)
        created = now
        if path.is_file():
            try:
                created = json.loads(path.read_text(encoding="utf-8")).get("created", now)
            except (OSError, json.JSONDecodeError):
                pass
        record = {"id": spec_id, "created": created, "updated": now, "spec": spec}
        _atomic_write(path, json.dumps(record, indent=2, sort_keys=True))
        return record

    def _preview_path(self, spec: dict[str, Any], *, canonical: bool = True) -> Path:
        from mlwiz.analysis import spec as spec_module

        material = spec
        if canonical:
            try:
                parsed = spec_module.parse(spec, self.root)
                material = {
                    "kind": parsed.kind, "routine": parsed.routine,
                    **({"input": parsed.input} if parsed.input else {}),
                    "params": parsed.raw["params"], "style": parsed.style,
                    "sources": [{"label": source.label, "path": str(source.path)} for source in parsed.sources],
                }
            except (ValueError, TypeError):
                # Specs whose plugin is unavailable must still be listable.
                pass
        key = hashlib.sha256(json.dumps(material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return self.folder / "previews" / f"{key}.json"

    def save_preview(self, spec: dict[str, Any], image: str) -> None:
        """Keep the last rendered PNG for this exact spec, outside results."""
        _atomic_write(self._preview_path(spec), json.dumps({"image": image, "rendered": time.time()}))

    def get_preview(self, spec: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Look up equivalent specs and migrate previews from older cache keys."""
        from mlwiz.analysis import spec as spec_module

        canonical = self._preview_path(spec)
        paths = [canonical, self._preview_path(spec, canonical=False)]
        try:
            expanded = spec_module.relative_sources(spec_module.parse(spec, self.root).raw, self.root)
            paths.append(self._preview_path(expanded, canonical=False))
            expanded.pop("notes", None)
            expanded.setdefault("name", "")
            paths.append(self._preview_path(expanded, canonical=False))
            # The editor adds an empty label when the imported recipe omits it.
            for source, original in zip(expanded.get("sources", []), spec.get("sources", [])):
                source["label"] = (original.get("label") or "") if isinstance(original, dict) else ""
            paths.append(self._preview_path(expanded, canonical=False))
        except (ValueError, TypeError):
            pass
        for path in dict.fromkeys(paths):
            try:
                preview = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if path != canonical:
                _atomic_write(canonical, json.dumps(preview))
            return preview
        return None

    def delete_spec(self, spec_id: str) -> None:
        self._spec_path(spec_id).unlink(missing_ok=True)

    def evaluation_paths(self, name: str, key: str) -> tuple[Path, Path]:
        if not _ID_PATTERN.fullmatch(name.replace(".", "_").lower()):
            raise ValueError(f"Invalid evaluator name '{name}'.")
        folder = self.folder / "evaluations" / name
        return folder / f"{key}.csv", folder / f"{key}.json"

    def write_evaluation(self, name: str, key: str, frame: pd.DataFrame, metadata: dict[str, Any]) -> Path:
        data_path, meta_path = self.evaluation_paths(name, key)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(data_path, frame.to_csv(index=False))
        _atomic_write(meta_path, json.dumps({**metadata, "written": time.time()}, indent=2, default=str))
        return data_path

    def read_evaluation(self, name: str, key: str) -> Optional[pd.DataFrame]:
        data_path, _ = self.evaluation_paths(name, key)
        if not data_path.is_file():
            return None
        return pd.read_csv(data_path)

    def list_evaluations(self) -> list[dict[str, Any]]:
        output = []
        folder = self.folder / "evaluations"
        if folder.is_dir():
            for meta in sorted(folder.glob("*/*.json")):
                try:
                    output.append({"name": meta.parent.name, "key": meta.stem, **json.loads(meta.read_text())})
                except (OSError, json.JSONDecodeError):
                    continue
        return output
