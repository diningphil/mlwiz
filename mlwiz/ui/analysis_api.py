"""Dashboard service behind the "Custom plots" tab and its Examples gallery.

The browser only sends JSON specs naming registered routines; everything
is validated by :mod:`mlwiz.analysis.spec` and rendered server-side with
matplotlib, so the dashboard shows exactly the figure that
``mlwiz-plot render`` writes.
"""

from __future__ import annotations

import os
import copy
import uuid
import threading
import time
from pathlib import Path
from typing import Any, Optional

from mlwiz.analysis import context as context_module
from mlwiz.analysis import extract, registry, render, documents
from mlwiz.analysis import spec as spec_module
from mlwiz.analysis.workspace import Workspace

_DOWNLOAD_TYPES = {
    "pdf": "application/pdf",
    "png": "image/png",
    "svg": "image/svg+xml",
    "pgf": "text/plain; charset=utf-8",
    "csv": "text/csv; charset=utf-8",
    "latex": "text/x-tex; charset=utf-8",
    "markdown": "text/markdown; charset=utf-8",
    "html": "text/html; charset=utf-8",
    "script": "text/x-python; charset=utf-8",
    "json": "application/json; charset=utf-8",
}
_EXTENSIONS = {"latex": "tex", "markdown": "md", "script": "py"}


def default_examples_folder() -> Path:
    from mlwiz.analysis.examples import EXAMPLE_VERSION

    base = Path(os.environ.get("MLWIZ_WORKSPACE_HOME", Path.home() / ".cache" / "mlwiz" / "workspaces"))
    return base.parent / "examples" / f"v{EXAMPLE_VERSION}"


class AnalysisService:
    """Registry, rendering, saved specs and examples for one dashboard root."""

    def __init__(
        self,
        root: Path,
        workspace: Optional[Path] = None,
        plugins: tuple[str, ...] = (),
        examples_folder: Optional[Path] = None,
        splits_roots: tuple[Path, ...] = (),
    ):
        self.root = Path(root).resolve()
        self.plugins = tuple(registry.load_plugins(list(plugins)))
        self._workspace_folder = workspace
        self._workspace: Optional[Workspace] = None
        self.examples_folder = Path(examples_folder) if examples_folder else default_examples_folder()
        self.splits_roots = tuple(Path(p).expanduser().resolve() for p in splits_roots)
        self.cache = render.DataCache()
        self._examples_lock = threading.Lock()
        self._examples_ready = False
        self._context_lock = threading.Lock()
        self._contexts: dict[tuple, dict[str, Any]] = {}
        self._thumbnails: dict[str, dict[str, Any]] = {}
        self._jobs: dict[str, dict[str, Any]] = {}
        self._jobs_lock = threading.Lock()

    @property
    def workspace(self) -> Workspace:
        if self._workspace is None:
            self._workspace = Workspace(self.root, self._workspace_folder)
        return self._workspace

    def _examples_root(self) -> Path:
        with self._examples_lock:
            if not self._examples_ready:
                from mlwiz.analysis.examples import build_example_results

                build_example_results(self.examples_folder)
                self._examples_ready = True
        return self.examples_folder.resolve()

    def _root_for(self, payload: dict[str, Any]) -> Path:
        return self._examples_root() if payload.get("examples") else self.root

    def input_workspace(self, examples: bool = False) -> Workspace:
        """Synthetic stored inputs live outside both real results and their workspace."""
        if not examples:
            return self.workspace
        from mlwiz.analysis.input_examples import build
        root = self._examples_root()
        workspace = Workspace(root, root.with_name(root.name + "-inputs"))
        with self._examples_lock:
            build(root, workspace)
        return workspace

    def stored_inputs(self, examples: bool = False) -> dict[str, Any]:
        from mlwiz.analysis.inputs import catalog
        return {"inputs": catalog(self.input_workspace(examples))}

    def input_context(self, payload: dict[str, Any]) -> dict[str, Any]:
        from mlwiz.analysis import inputs
        root = self._root_for(payload)
        reference = inputs.descriptor(payload.get("input"))
        sources = [extract.Source(item.get("label") or Path(item["path"]).name,
                                  spec_module.resolve_source_path(item["path"], root))
                   for item in payload.get("sources", [])]
        stored, _, _, _ = inputs.resolve(reference, sources, self.input_workspace(bool(payload.get("examples"))))
        return inputs.context(stored, payload.get("scope", "final_runs"))

    # ------------------------------------------------------------------ #
    # Read-only metadata
    # ------------------------------------------------------------------ #

    def registry_info(self) -> dict[str, Any]:
        try:
            render._matplotlib()
            plotting = True
        except render.MissingDependency:
            plotting = False
        return {
            "routines": [r.describe() for r in registry.routines()],
            "categories": list(registry.CATEGORIES),
            "bundles": list(spec_module.BUNDLES),
            "palettes": list(spec_module.PALETTES),
            "style_defaults": dict(spec_module.STYLE_DEFAULTS),
            "plugins": list(self.plugins),
            "workspace": str(self.workspace.folder),
            "plotting_available": plotting,
            "scopes": list(extract.SCOPES),
            "evaluators": [
                {
                    **r.describe(),
                    "command": f"mlwiz-plot evaluate {r.name} --root {self.root} --source <experiment> --params '{{}}'"
                    + (f" --plugins {','.join(self.plugins)}" if self.plugins else "")
                    + f" --workspace {self.workspace.folder}",
                }
                for r in registry.routines(registry.EVALUATOR)
            ],
        }

    def experiments(self, examples: bool = False) -> list[dict[str, str]]:
        root = self._examples_root() if examples else self.root
        output = []
        for path in extract.find_experiments(root):
            relative = path.resolve().relative_to(root).as_posix()
            output.append({"path": relative or ".", "label": path.name})
        return output

    def source_context(self, paths: list[str], scope: str, examples: bool = False) -> dict[str, Any]:
        """What the chosen experiments contain, the derived defaults and unmet routine requirements.

        See :func:`mlwiz.analysis.context.experiment_context`.
        """
        root = self._examples_root() if examples else self.root
        sources = [
            extract.Source(Path(path).name, spec_module.resolve_source_path(path, root))
            for path in paths[:32]
        ]
        return self._context_for(sources, scope)

    def _context_for(self, sources: list[extract.Source], scope: str) -> dict[str, Any]:
        """Cached :func:`~mlwiz.analysis.context.experiment_context` (refreshed when runs change or after a minute)."""
        key = (scope, tuple((source.label, str(source.path)) for source in sources), self._tree_stamp(sources), int(time.time() // 60))
        with self._context_lock:
            cached = self._contexts.get(key)
        if cached is not None:
            return cached
        payload = context_module.experiment_context(sources, scope, self.splits_roots)
        payload["requirements"] = context_module.requirements(payload)
        payload["data_splits"] = {
            label: {**info, "file": self._display_path(info["file"]), "candidates": [self._display_path(c) for c in info["candidates"]]}
            for label, info in payload["data_splits"].items()
        }
        with self._context_lock:
            if len(self._contexts) > 64:
                self._contexts.clear()
            self._contexts[key] = payload
        return payload

    @staticmethod
    def _tree_stamp(sources: list[extract.Source]) -> tuple:
        stamps = []
        for source in sources:
            folder = source.path / "MODEL_ASSESSMENT"
            try:
                outer = [path.stat().st_mtime_ns for path in folder.iterdir()]
                stamps.append((folder.stat().st_mtime_ns, max(outer, default=0)))
            except OSError:
                stamps.append(None)
        return tuple(stamps)

    def _display_path(self, path: Optional[str]) -> Optional[str]:
        """Show splits files relative to the results root's parent when possible."""
        if not path:
            return path
        try:
            return Path(path).resolve().relative_to(self.root.parent).as_posix()
        except ValueError:
            return path

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #

    def render_job(self, job_id: str = "", mode: str = "bulk") -> dict[str, Any]:
        """Read a render job without tying its lifetime to an HTTP request."""
        with self._jobs_lock:
            job = self._jobs.get(job_id) if job_id else next(
                (j for j in reversed(list(self._jobs.values())) if j["mode"] == mode), None
            )
            if job_id and job is None:
                raise ValueError("Render job is no longer available.")
            return {"job": copy.deepcopy(job)}

    def start_render_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Start or reconnect to a server-owned editor render or saved queue."""
        mode = payload.get("mode", "editor")
        if mode not in ("editor", "bulk"):
            raise ValueError("Unknown render job mode.")
        specs = [payload.get("spec")] if mode == "editor" else [r["spec"] for r in self.workspace.list_specs()]
        if mode == "bulk" and payload.get("missing_only"):
            specs = [spec for spec in specs if documents.payload_kind(spec) == "plot" and self.workspace.get_preview(spec) is None]
        revision = ""
        if mode == "editor":
            documents.validate_payload(specs[0], self._root_for(payload))
            revision = documents.input_revision(specs[0], self._root_for(payload),
                                                 self.input_workspace(bool(payload.get("examples"))))
        examples = bool(payload.get("examples"))
        with self._jobs_lock:
            for job in reversed(list(self._jobs.values())):
                if job["mode"] != mode:
                    continue
                if mode == "bulk" and job["status"] in ("running", "cancelling"):
                    return {"job": copy.deepcopy(job)}
                if mode == "editor" and payload.get("reuse", True) and job["specs"] == specs and job["examples"] == examples and job.get("input_revision", "") == revision and job["status"] != "failed":
                    result = job.get("result")
                    if not examples and result and result["kind"] == "plot":
                        self.workspace.save_preview(specs[0], result["image"])
                    return {"job": copy.deepcopy(job)}
            # Bound retained results; active jobs are never evicted.
            for key in list(self._jobs):
                if len(self._jobs) < 32:
                    break
                if self._jobs[key]["status"] not in ("running", "cancelling"):
                    del self._jobs[key]
            job = dict(id=uuid.uuid4().hex, mode=mode, specs=specs, examples=examples, input_revision=revision,
                       status="running", completed=0, succeeded=0, total=len(specs),
                       current="", errors=[], result=None)
            self._jobs[job["id"]] = job
        threading.Thread(target=self._run_render_job, args=(job,), daemon=True).start()
        return self.render_job(job["id"])

    def _run_render_job(self, job: dict[str, Any]) -> None:
        for spec in job["specs"]:
            with self._jobs_lock:
                if job["status"] == "cancelling":
                    break
                job["current"] = spec.get("name") or spec.get("routine", "Plot")
            try:
                result = self.render({"spec": spec, "examples": job["examples"], "format": "png"})
                if not result["rows"]:
                    raise ValueError("\n".join(result["warnings"]) or "No data to render.")
                with self._jobs_lock:
                    job["succeeded"] += 1
                    if job["mode"] == "editor":
                        job["result"] = result
                    elif result["kind"] == "plot":
                        job["last_preview"] = {"spec": spec, "image": result["image"], "rendered": time.time()}
            except Exception as error:  # noqa: BLE001 - record failure and continue the saved queue
                with self._jobs_lock:
                    job["errors"].append({"name": job["current"], "message": str(error)})
            finally:
                with self._jobs_lock:
                    job["completed"] += 1
        with self._jobs_lock:
            job["status"] = "cancelled" if job["status"] == "cancelling" else (
                "failed" if job["mode"] == "editor" and job["errors"] else "finished"
            )
            job["current"] = ""

    def cancel_render_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._jobs_lock:
            job = self._jobs.get(payload.get("id"))
            if job is None:
                raise ValueError("Unknown render job.")
            if job["status"] == "running":
                job["status"] = "cancelling"
        return self.render_job(job["id"])

    def render(self, payload: dict[str, Any]) -> dict[str, Any]:
        spec_payload = payload.get("spec")
        if not isinstance(spec_payload, dict):
            raise ValueError("Send {'spec': {...}}.")
        root = self._root_for(payload)
        documents.validate_payload(spec_payload, root)
        workspace = self.input_workspace(bool(payload.get("examples")))
        kind = documents.payload_kind(spec_payload)
        result = documents.render_payload(spec_payload, root, workspace, self.cache, self._context_for)
        if kind == registry.TABLE:
            return {
                "kind": "table",
                "html": render.table_text(result.table, "html"),
                "markdown": render.table_text(result.table, "markdown"),
                "latex": render.table_text(result.table, "latex"),
                "rows": len(result.data),
                "warnings": result.warnings,
                "spec": documents.relative_payload(spec_payload, root),
            }
        fmt = payload.get("format", "svg")
        if fmt not in ("svg", "png"):
            raise ValueError("Preview format must be svg or png.")
        image = render.figure_bytes(result.figure, fmt)
        if fmt == "png":
            import base64

            image_payload = "data:image/png;base64," + base64.b64encode(image).decode()
        else:
            image_payload = image.decode("utf-8")
        if workspace is not None and not result.data.empty:
            import base64

            png = image if fmt == "png" else render.figure_bytes(result.figure, "png")
            workspace.save_preview(
                documents.relative_payload(spec_payload, root),
                "data:image/png;base64," + base64.b64encode(png).decode(),
            )
        return {
            "kind": "plot",
            "format": fmt,
            "image": image_payload,
            "rows": len(result.data),
            "warnings": result.warnings,
            "spec": documents.relative_payload(spec_payload, root),
        }

    def download(self, payload: dict[str, Any]) -> tuple[bytes, str, str]:
        """Return ``(body, content type, file name)`` for a download format."""
        spec_payload = payload.get("spec")
        if not isinstance(spec_payload, dict):
            raise ValueError("Send {'spec': {...}, 'format': ...}.")
        fmt = payload.get("format", "pdf")
        if fmt not in _DOWNLOAD_TYPES:
            raise ValueError(f"Unknown download format '{fmt}'.")
        root = self._root_for(payload)
        documents.validate_payload(spec_payload, root)
        kind = documents.payload_kind(spec_payload)
        stem = render.workspace_slug(spec_payload.get("name") or spec_payload.get("routine") or spec_payload.get("plot") or spec_payload.get("table") or "figure")
        name = f"{stem}.{_EXTENSIONS.get(fmt, fmt)}"
        if fmt == "json":
            import json

            return json.dumps(documents.relative_payload(spec_payload, root), indent=2).encode(), _DOWNLOAD_TYPES[fmt], name
        if fmt == "script":
            workspace = self.input_workspace(bool(payload.get("examples")))
            exporter = documents.python_script if documents.is_document(spec_payload) else render.python_script
            text = exporter(documents.relative_payload(spec_payload, root), root=root, plugins=self.plugins, workspace=workspace.folder)
            return text.encode(), _DOWNLOAD_TYPES[fmt], name
        workspace = self.input_workspace(bool(payload.get("examples")))
        result = documents.render_payload(spec_payload, root, workspace, self.cache, self._context_for)
        if kind == registry.TABLE:
            if fmt == "csv" and payload.get("data", True):
                return result.data.to_csv(index=False).encode(), _DOWNLOAD_TYPES[fmt], f"{stem}_data.csv"
            if fmt not in ("csv", "latex", "markdown", "html"):
                raise ValueError("Tables download as csv, latex, markdown or html.")
            return render.table_text(result.table, fmt).encode(), _DOWNLOAD_TYPES[fmt], name
        if fmt == "csv":
            return result.data.to_csv(index=False).encode(), _DOWNLOAD_TYPES[fmt], f"{stem}_data.csv"
        if fmt not in ("pdf", "png", "svg", "pgf"):
            raise ValueError("Plots download as pdf, png, svg, pgf, csv, json or script.")
        return render.figure_bytes(result.figure, fmt), _DOWNLOAD_TYPES[fmt], name

    # ------------------------------------------------------------------ #
    # Examples and saved specs
    # ------------------------------------------------------------------ #

    def examples(self) -> list[dict[str, Any]]:
        """Every routine template, rendered on the synthetic example experiments."""
        self._examples_root()
        output = []
        for routine in registry.routines():
            for index, spec in enumerate(routine.template_specs()):
                output.append(
                    {
                        "id": f"{routine.name}:{index}",
                        "routine": routine.name,
                        "kind": routine.kind,
                        "title": routine.title,
                        "description": routine.description,
                        "category": routine.category,
                        "tier": routine.tier,
                        "origin": routine.origin,
                        "name": spec.get("name", routine.title),
                        "spec": spec,
                    }
                )
        from mlwiz.analysis.input_examples import templates
        for item in templates():
            routine = registry.get(item["routine"])
            output.append({**item, "kind": routine.kind, "title": routine.title,
                           "category": routine.category, "tier": routine.tier, "origin": routine.origin})
        output.append({
            "id": "figures:accuracy-capacity", "routine": "trajectory", "kind": "plot",
            "title": "Combined figure", "name": "Accuracy and capacity",
            "description": "Two ordinary plot views in one figure. Edit each panel with the same controls used for a standalone plot.",
            "category": "Comparisons", "tier": "standard", "origin": "mlwiz.analysis",
            "spec": {
                "name": "Accuracy and capacity",
                "description": "Synthetic example combining learning curves and an accuracy–size comparison.",
                "data": {"experiments": ["fixed_mlp", "adaptive_mlp"]},
                "columns": 2, "size": [9, 4],
                "views": [
                    {"plot": "trajectory", "options": {"quantities": ["scores:validation_main_score"]}},
                    {"plot": "scatter", "options": {"x_quantity": "derived:parameter_count", "y_quantity": "result:test_main_score"}},
                ],
            },
        })
        return output

    def thumbnail(self, template_id: str) -> dict[str, Any]:
        """Render (once per process) a template as a PNG preview."""
        cached = self._thumbnails.get(template_id)
        if cached is not None:
            return cached
        match = next((item for item in self.examples() if item["id"] == template_id), None)
        if match is None:
            raise ValueError(f"Unknown template '{template_id}'.")
        result = self.render({"spec": match["spec"], "examples": True, "format": "png"})
        self._thumbnails[template_id] = result
        return result

    def list_specs(self) -> list[dict[str, Any]]:
        records = self.workspace.list_specs()
        for record in records:
            record["preview"] = self.workspace.get_preview(record["spec"])
        return records

    def save_spec(self, payload: dict[str, Any]) -> dict[str, Any]:
        spec_payload = payload.get("spec")
        if not isinstance(spec_payload, dict):
            raise ValueError("Send {'spec': {...}}.")
        documents.validate_payload(spec_payload, self.root)
        spec_id = payload.get("id") or None
        return self.workspace.save_spec(documents.relative_payload(spec_payload, self.root), spec_id)

    def delete_spec(self, payload: dict[str, Any]) -> dict[str, Any]:
        spec_id = payload.get("id")
        if not isinstance(spec_id, str):
            raise ValueError("Send {'id': ...}.")
        self.workspace.delete_spec(spec_id)
        return {"deleted": spec_id}

    def clear_cache(self) -> dict[str, Any]:
        from mlwiz.analysis import artifacts

        self.cache.clear()
        artifacts.clear_caches()
        return {"cleared": True}
