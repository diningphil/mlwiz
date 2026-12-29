"""Per-experiment workspace that stores items, their data and imported data.

Result folders are never written to. A workspace lives in
``~/.cache/mlwiz/workspaces/<hash of the results root>/`` unless a folder is
given explicitly, so reopening the dashboard on the same results lists the
plots and tables saved before.

Layout::

    workspace.json          the results root this workspace belongs to
    items/<id>.json         saved items, with created/updated timestamps
    evaluations/<name>/<key>.csv + .json   imported data and where it comes from
    previews/<hash>.json    last rendered PNG and timestamp per exact document
    data/<hash>.pkl + .json data of each plot or table, and rows of each evaluated run,
                            with the files they were read from
    renders/                files written by "save render"
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import pandas as pd

_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def default_workspace(root: Path) -> Path:
    """Return the default workspace folder for a results root."""
    base = Path(
        os.environ.get(
            "MLWIZ_WORKSPACE_HOME", Path.home() / ".cache" / "mlwiz" / "workspaces"
        )
    )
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
    """Turn a free-text name into a document id."""
    value = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48]
    return value or "untitled"


class Workspace:
    """Read and write what the dashboard keeps for one results root."""

    def __init__(self, root: Path, folder: Optional[Path] = None):
        self.root = Path(root).resolve()
        self.folder = (
            Path(folder).expanduser().resolve()
            if folder
            else default_workspace(self.root)
        )
        if self.folder.is_relative_to(self.root):
            raise ValueError("The workspace must not be inside the results folder.")
        self.folder.mkdir(parents=True, exist_ok=True)
        manifest = self.folder / "workspace.json"
        if not manifest.exists():
            _atomic_write(
                manifest,
                json.dumps({"root": str(self.root), "created": time.time()}, indent=2),
            )

    @property
    def items_folder(self) -> Path:
        return self.folder / "items"

    def _item_path(self, item_id: str) -> Path:
        if not _ID_PATTERN.fullmatch(item_id):
            raise ValueError("Saved item ids use lowercase letters, digits, '-' and '_'.")
        return self.items_folder / f"{item_id}.json"

    def _read_item(self, path: Path) -> dict[str, Any]:
        """Read a saved item, upgrading (and rewriting) documents saved by older versions.

        The original document is kept under ``previous_document`` and the
        upgrade notes under ``migration_notes``.
        """
        from mlwiz.analysis import documents

        record = json.loads(path.read_text(encoding="utf-8"))
        original = record.get("document")
        migrated, notes = documents.migrate(original, self._split_values)
        if migrated is not original:
            record.update(document=migrated, previous_document=original, migration_notes=notes)
            _atomic_write(path, json.dumps(record, indent=2, sort_keys=True))
        return record

    def _split_values(self, document, index, by):
        from mlwiz.analysis import documents

        try:
            return documents.split_values(document, index, by, self.root)
        except (ValueError, LookupError, OSError):
            return None

    def list_items(self) -> list[dict[str, Any]]:
        """Return saved items, most recently updated first."""
        items = []
        if self.items_folder.is_dir():
            for path in self.items_folder.glob("*.json"):
                try:
                    record = self._read_item(path)
                except (OSError, json.JSONDecodeError):
                    continue
                items.append(record)
        return sorted(items, key=lambda r: r.get("updated", 0), reverse=True)

    def get_item(self, item_id: str) -> dict[str, Any]:
        path = self._item_path(item_id)
        if not path.is_file():
            raise FileNotFoundError(item_id)
        return self._read_item(path)

    def save_item(
        self, document: dict[str, Any], item_id: Optional[str] = None
    ) -> dict[str, Any]:
        """Create or overwrite a saved document and return its record."""
        now = time.time()
        if item_id is None:
            base = slug(document.get("name") or document.get("table") or "figure")
            item_id, counter = base, 2
            while self._item_path(item_id).exists():
                item_id, counter = f"{base}-{counter}", counter + 1
        previous = self._stored_item(item_id)
        record = {
            "id": item_id,
            "created": previous.get("created", now),
            "updated": now,
            "document": document,
        }
        if "installed" in previous:
            record["installed"] = previous["installed"]
        self._write_item(record)
        return record

    def install(self, document: dict[str, Any]) -> None:
        """Save a document that a plugin ships, unless its saved copy was edited in the dashboard.

        The record keeps the shipped document under ``installed``, to tell
        whether the saved one was edited.
        """
        document = json.loads(json.dumps(document))
        item_id = slug(document.get("name") or document.get("table") or "figure")
        previous = self._stored_item(item_id)
        edited = previous and previous["document"] != previous.get("installed")
        if not edited and previous.get("document") != document:
            self._write_item({**self.save_item(document, item_id), "installed": document})

    def _stored_item(self, item_id: str) -> dict[str, Any]:
        """The record of a saved item, empty when it does not exist."""
        try:
            return json.loads(self._item_path(item_id).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_item(self, record: dict[str, Any]) -> None:
        _atomic_write(self._item_path(record["id"]), json.dumps(record, indent=2, sort_keys=True))

    def _preview_path(self, document: dict[str, Any]) -> Path:
        from mlwiz.analysis import documents

        try:
            key = documents.fingerprint(document, self.root)
        except (ValueError, TypeError):
            key = hashlib.sha256(
                json.dumps(document, sort_keys=True).encode()
            ).hexdigest()
        return self.folder / "previews" / f"{key}.json"

    def save_preview(self, document: dict[str, Any], image: str) -> None:
        """Keep the last rendered image for the document's visual identity."""
        _atomic_write(
            self._preview_path(document),
            json.dumps({"image": image, "rendered": time.time()}),
        )

    def get_preview(self, document: dict[str, Any]) -> Optional[dict[str, Any]]:
        try:
            return json.loads(self._preview_path(document).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def delete_item(self, item_id: str) -> None:
        self._item_path(item_id).unlink(missing_ok=True)

    def import_paths(self, name: str) -> tuple[Path, Path]:
        """Files of the imported data ``name``: its rows and its description."""
        storage = f"artifact.{name}"
        if not _ID_PATTERN.fullmatch(storage.replace(".", "_").lower()):
            raise ValueError(f"Invalid name of imported data '{name}'.")
        identity = json.dumps({"name": storage, "params": {}, "source": str(self.root)}, sort_keys=True)
        key = hashlib.sha1(identity.encode()).hexdigest()[:20]
        folder = self.folder / "evaluations" / storage
        return folder / f"{key}.csv", folder / f"{key}.json"

    def write_import(self, name: str, frame: pd.DataFrame, metadata: dict[str, Any]) -> Path:
        """Store imported data and its description."""
        data_path, meta_path = self.import_paths(name)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(data_path, frame.to_csv(index=False))
        _atomic_write(
            meta_path,
            json.dumps({**metadata, "written": time.time()}, indent=2, default=str),
        )
        return data_path

    def _data_paths(self, key: str) -> tuple[Path, Path]:
        name = hashlib.sha256(key.encode()).hexdigest()
        return self.folder / "data" / f"{name}.pkl", self.folder / "data" / f"{name}.json"

    def write_data(self, key: str, frame: pd.DataFrame, metadata: dict[str, Any]) -> None:
        """Store the extracted data of a view, reused until explicitly refreshed."""
        data_path, meta_path = self._data_paths(key)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=data_path.parent, prefix=f".{data_path.name}.")
        os.close(handle)
        try:
            frame.to_pickle(temporary)
            os.replace(temporary, data_path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        _atomic_write(meta_path, json.dumps({"stored": time.time(), **metadata}, default=str))

    def read_data_info(self, key: str) -> Optional[dict[str, Any]]:
        """Metadata of stored data, or ``None`` when there is none."""
        data_path, meta_path = self._data_paths(key)
        try:
            return json.loads(meta_path.read_text(encoding="utf-8")) if data_path.is_file() else None
        except (OSError, json.JSONDecodeError):
            return None

    def read_data(self, key: str) -> Optional[tuple[pd.DataFrame, dict[str, Any]]]:
        data_path, meta_path = self._data_paths(key)
        try:
            return pd.read_pickle(data_path), json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, EOFError, ImportError, AttributeError, pickle.UnpicklingError):
            return None
