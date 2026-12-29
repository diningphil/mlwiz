"""Dashboard service behind the "Custom plots" tab and its Examples.

The browser only sends JSON documents naming registered plots and tables;
everything is validated by :mod:`mlwiz.analysis.documents` and rendered
server-side with matplotlib, so the dashboard shows exactly the figure that
``mlwiz-plot render`` writes.
"""

from __future__ import annotations

import base64
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from mlwiz.analysis import context as context_module
from mlwiz.analysis import evaluations, extract, plugins as project, registry, render, documents
from mlwiz.analysis.progress import Report, silent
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
    """Folder of the synthetic example results, shared by all dashboards."""
    from mlwiz.analysis.examples import EXAMPLE_VERSION

    base = Path(
        os.environ.get(
            "MLWIZ_WORKSPACE_HOME", Path.home() / ".cache" / "mlwiz" / "workspaces"
        )
    )
    return base.parent / "examples" / f"v{EXAMPLE_VERSION}"


def _preview(figure) -> str:
    """A figure as the source of an ``<img>``."""
    png = render.figure_bytes(figure, "png", render.preview_dpi(figure))
    return "data:image/png;base64," + base64.b64encode(png).decode()


class AnalysisService:
    """Registry, rendering, saved items and examples for one dashboard root."""

    def __init__(
        self,
        root: Path,
        workspace: Optional[Path] = None,
        plugins: tuple[str, ...] = (),
        examples_folder: Optional[Path] = None,
        splits_roots: tuple[Path, ...] = (),
    ):
        """Load the plugins and prepare the caches; the examples are created when needed."""
        self.root = Path(root).resolve()
        self.plugins = tuple(registry.load_plugins(list(plugins)))
        self._workspace_folder = workspace
        self._workspace: Optional[Workspace] = None
        self.examples_folder = (
            Path(examples_folder) if examples_folder else default_examples_folder()
        )
        self.splits_roots = tuple(Path(p).expanduser().resolve() for p in splits_roots)
        self.cache = render.DataCache()
        self._examples_lock = threading.Lock()
        self._examples_ready = False
        self._context_lock = threading.Lock()
        self._contexts: dict[tuple, dict[str, Any]] = {}
        self._thumbnails: dict[str, dict[str, Any]] = {}
        from mlwiz.analysis.jobs import RenderJobs

        self.jobs = RenderJobs(self.workspace, self._execute, self._root_for, self.input_workspace)

    @property
    def workspace(self) -> Workspace:
        """Workspace that stores the saved items and inputs of this dashboard."""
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
        """List the imported data and the evaluators that plots and tables can show."""
        from mlwiz.analysis.inputs import catalog

        entries = catalog(self.input_workspace(examples))
        if not examples:  # the synthetic experiments have no models to evaluate
            entries += [
                {
                    "data": {"evaluation": item.name},
                    "schema": {"kind": "observations"},
                    "provenance": {"title": item.title, "description": item.description},
                }
                for item in project.evaluators()
            ]
        return {"inputs": entries}

    def install_figures(self) -> None:
        """Install the figures that the plugins ship, then update every preview that needs it."""
        experiments = [item["path"] for item in self.experiments()]
        for document in project.shipped_figures(experiments):
            try:
                documents.validate(document, self.root)
                self.workspace.install(document)
            except ValueError as error:
                print(f"Skipped the figure '{document.get('name', '')}' of a plugin: {error}", file=sys.stderr)
        self.start_render_job({"mode": "bulk", "update_only": True})

    def input_context(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Describe the data chosen for a plot: its quantities, scopes and available filters."""
        from mlwiz.analysis import inputs

        root = self._root_for(payload)
        selection = documents.Data.parse(payload.get("data"), root)
        reference = selection.reference
        scope = payload.get("scope", "final_runs")
        workspace = self.input_workspace(bool(payload.get("examples")))
        from mlwiz.analysis import tables
        if not reference:
            return self._context_for(selection.experiments,scope)
        if tables.is_records(workspace,reference):
            unfiltered={key:value for key,value in reference.items() if key!="where"}
            frame,schema,_=tables.load_records(workspace,unfiltered)
            return tables.record_context(frame,schema)
        available, _, _, _ = inputs.resolve(
            {key: value for key, value in reference.items() if key != "where"},
            selection.experiments, workspace,
        )
        stored = available
        if reference.get("where"):
            stored, _, _, _ = inputs.resolve(reference, selection.experiments, workspace)
        result = inputs.context(stored, scope)
        result["available_scopes"] = list(dict.fromkeys(
            value for table in available for value in table.frame.scope.unique().tolist()
        ))
        result["data_filters"] = inputs.filter_choices(available, scope)
        return result

    # ------------------------------------------------------------------ #
    # Read-only metadata
    # ------------------------------------------------------------------ #

    def registry_info(self) -> dict[str, Any]:
        """Describe the registered routines and the choices of the plot editor."""
        try:
            render._matplotlib()
            plotting = True
        except render.MissingDependency:
            plotting = False
        return {
            "routines": [
                r.describe() | ({"split_by": documents.split_options(r)} if r.kind == registry.PLOT else {})
                for r in registry.routines()
            ],
            "categories": list(registry.CATEGORIES),
            "bundles": list(documents.BUNDLES),
            "palettes": list(documents.PALETTES),
            "style_defaults": dict(documents.STYLE_DEFAULTS),
            "plugins": list(self.plugins),
            "workspace": str(self.workspace.folder),
            "plotting_available": plotting,
            "scopes": list(extract.SCOPES),
        }

    def experiments(self, examples: bool = False) -> list[dict[str, str]]:
        """List the experiments below the results folder, or the synthetic ones."""
        root = self._examples_root() if examples else self.root
        output = []
        for path in extract.find_experiments(root):
            relative = path.resolve().relative_to(root).as_posix()
            output.append({"path": relative or ".", "label": path.name})
        return output

    def source_context(
        self, paths: list[str], scope: str, examples: bool = False
    ) -> dict[str, Any]:
        """What the chosen experiments contain, the derived defaults and unmet routine requirements.

        See :func:`mlwiz.analysis.context.experiment_context`.
        """
        root = self._examples_root() if examples else self.root
        sources = [
            extract.Source(Path(path).name, documents.resolve_source_path(path, root))
            for path in paths[:32]
        ]
        return self._context_for(sources, scope)

    def _context_for(self, sources: list[extract.Source], scope: str) -> dict[str, Any]:
        """Cached :func:`~mlwiz.analysis.context.experiment_context` (refreshed when runs change or after a minute)."""
        key = (
            scope,
            tuple((source.label, str(source.path)) for source in sources),
            self._tree_stamp(sources),
            int(time.time() // 60),
        )
        with self._context_lock:
            cached = self._contexts.get(key)
        if cached is not None:
            return cached
        payload = context_module.experiment_context(sources, scope, self.splits_roots)
        payload["requirements"] = context_module.requirements(payload)
        from mlwiz.analysis import profile

        payload["properties"] = profile.catalog(
            [source.path for source in sources], self.splits_roots
        )
        payload["data_splits"] = {
            label: {
                **info,
                "file": self._display_path(info["file"]),
                "candidates": [self._display_path(c) for c in info["candidates"]],
            }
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

    def render_job(self, job_id="", mode="bulk"):
        """Return the state of a render job."""
        return self.jobs.read(job_id, mode)

    def start_render_job(self, payload):
        """Start rendering in the background, and return the job."""
        return self.jobs.start(payload)

    def cancel_render_job(self, payload):
        """Ask a render job to stop, and return its state."""
        return self.jobs.cancel(payload)

    def _execute(self, request: dict[str, Any], report: Report, deliver) -> Optional[dict[str, Any]]:
        """Do the work of a background job (see :class:`~mlwiz.analysis.jobs.RenderJobs`)."""
        if request.get("mode") == "measure":
            return self.evaluate(request, report)
        return self.render(request, report, deliver)

    def evaluate(self, payload: dict[str, Any], report: Report = silent) -> None:
        """Run the evaluator that ``data`` names on the runs that have no rows yet."""
        selection = documents.Data.parse(payload.get("data"), self._root_for(payload))
        if selection.reference.get("kind") == "evaluation":
            workspace = self.input_workspace(bool(payload.get("examples")))
            evaluations.evaluate(selection.reference["name"], selection.experiments, workspace, report=report)

    def render(self, payload: dict[str, Any], report: Report = silent, deliver=lambda result: None) -> dict[str, Any]:
        """Render a document; return its image or HTML, its data information and its warnings.

        ``deliver`` receives the result as soon as it can be shown. The preview
        for the list of saved items is made afterwards.
        """
        document = payload.get("document")
        if not isinstance(document, dict):
            raise ValueError("Send {'document': {...}}.")
        root = self._root_for(payload)
        documents.validate(document, root)
        workspace = self.input_workspace(bool(payload.get("examples")))
        kind = documents.kind(document)
        refresh = payload.get("refresh", False)
        if not isinstance(refresh, (bool, list)):
            raise ValueError("refresh is true, false or a list of panel indices.")
        fmt = payload.get("format", "svg")
        if fmt not in ("svg", "png"):
            raise ValueError("Preview format must be svg or png.")
        rendered = render.render(document, root, workspace, self.cache, self._context_for, refresh, report)
        result = {
            "kind": kind,
            "rows": len(rendered.data),
            "warnings": rendered.warnings,
            "data_info": rendered.data_info,
            "document": documents.relative_paths(document, root),
        }
        if kind == registry.TABLE:
            from mlwiz.analysis import comparison, tables

            figure = tables.figure(rendered.table)
            result.update(
                columns=rendered.columns,
                configured_columns=rendered.table.attrs.get("config_columns", rendered.columns),
                display_rows=len(rendered.table),
                editable=comparison.from_records(rendered.table) if len(rendered.table) <= 1000 else None,
                html=render.table_text(rendered.table, "html"),
                markdown=render.table_text(rendered.table, "markdown"),
                latex=render.table_text(rendered.table, "latex"),
            )
        else:
            from mlwiz.analysis import interaction

            figure = rendered.figure
            image = render.figure_bytes(figure, "svg").decode("utf-8") if fmt == "svg" else _preview(figure)
            result.update(objects=interaction.describe(figure), panels=rendered.panels, format=fmt, image=image)
        deliver(result)
        result = {**result, "preview": result["image"] if result.get("format") == "png" else _preview(figure)}
        if result["rows"]:
            workspace.save_preview(result["document"], result["preview"])
        return result

    def split(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Split one panel of a figure into one panel per value of ``by`` (see :func:`documents.split_panel`)."""
        document = payload.get("document")
        if not isinstance(document, dict):
            raise ValueError("Send {'document': {...}, 'panel': index, 'by': grouping}.")
        root = self._root_for(payload)
        index, by = payload.get("panel", 0), payload.get("by", "")
        if type(index) is not int:
            raise ValueError("panel must be an integer.")
        values = payload.get("values") or documents.split_values(document, index, by, root)
        return {"document": documents.split_panel(document, index, by, values), "values": values}

    def download(self, payload: dict[str, Any]) -> tuple[bytes, str, str]:
        """Return ``(body, content type, file name)`` for a download format."""
        document = payload.get("document")
        if not isinstance(document, dict):
            raise ValueError("Send {'document': {...}, 'format': ...}.")
        fmt = payload.get("format", "pdf")
        if fmt not in _DOWNLOAD_TYPES:
            raise ValueError(f"Unknown download format '{fmt}'.")
        root = self._root_for(payload)
        documents.validate(document, root)
        kind = documents.kind(document)
        stem = render.workspace_slug(document.get("name") or document.get("table") or "figure")
        name = f"{stem}.{_EXTENSIONS.get(fmt, fmt)}"
        if fmt == "json":
            import json

            return (
                json.dumps(documents.relative_paths(document, root), indent=2).encode(),
                _DOWNLOAD_TYPES[fmt],
                name,
            )
        if fmt == "script":
            workspace = self.input_workspace(bool(payload.get("examples")))
            exporter = documents.python_script
            text = exporter(
                documents.relative_paths(document, root),
                root=root,
                plugins=self.plugins,
                workspace=workspace.folder,
            )
            return text.encode(), _DOWNLOAD_TYPES[fmt], name
        workspace = self.input_workspace(bool(payload.get("examples")))
        result = render.render(document, root, workspace, self.cache, self._context_for)
        if kind == registry.TABLE:
            if fmt in ("png","svg","pdf"):
                from mlwiz.analysis import tables
                return render.figure_bytes(tables.figure(result.table,max_rows=500),fmt),_DOWNLOAD_TYPES[fmt],name
            if fmt == "csv" and payload.get("data", True):
                return (
                    result.data.to_csv(index=False).encode(),
                    _DOWNLOAD_TYPES[fmt],
                    f"{stem}_data.csv",
                )
            if fmt not in ("csv", "latex", "markdown", "html"):
                raise ValueError("Tables download as csv, latex, markdown or html.")
            return (
                render.table_text(result.table, fmt).encode(),
                _DOWNLOAD_TYPES[fmt],
                name,
            )
        if fmt == "csv":
            return (
                result.data.to_csv(index=False).encode(),
                _DOWNLOAD_TYPES[fmt],
                f"{stem}_data.csv",
            )
        if fmt not in ("pdf", "png", "svg", "pgf"):
            raise ValueError(
                "Plots download as pdf, png, svg, pgf, csv, json or script."
            )
        return render.figure_bytes(result.figure, fmt), _DOWNLOAD_TYPES[fmt], name

    # ------------------------------------------------------------------ #
    # Examples and saved items
    # ------------------------------------------------------------------ #

    def examples(self) -> list[dict[str, Any]]:
        """Built-in examples on the synthetic experiments: every plot and table template, then figures."""
        self._examples_root()
        output = []
        for routine in registry.routines():
            for index, document in enumerate(routine.template_documents()):
                output.append(
                    {
                        "id": f"{routine.name}:{index}",
                        "kind": routine.kind,
                        "title": routine.title,
                        "category": routine.category,
                        "tier": routine.tier,
                        "name": document.get("name", routine.title),
                        "description": document.get("description", routine.description),
                        "document": document,
                    }
                )
        for index, document in enumerate(example_figures()):
            output.append(
                {
                    "id": f"figure:{index}",
                    "kind": registry.PLOT,
                    "title": "Figure",
                    "category": "Figures",
                    "tier": registry.STANDARD,
                    "name": document["name"],
                    "description": document["description"],
                    "document": document,
                }
            )
        return output

    def thumbnail(self, template_id: str) -> dict[str, Any]:
        """Render (once per process) a template as a PNG preview."""
        cached = self._thumbnails.get(template_id)
        if cached is not None:
            return cached
        match = next(
            (item for item in self.examples() if item["id"] == template_id), None
        )
        if match is None:
            raise ValueError(f"Unknown template '{template_id}'.")
        result = self.render(
            {"document": match["document"], "examples": True, "format": "png"}
        )
        self._thumbnails[template_id] = result
        return result

    def list_items(self, item_id: str = "") -> list[dict[str, Any]]:
        """Return the saved items, or only one, each with the last preview of its document, if any."""
        records = [self.workspace.get_item(item_id)] if item_id else self.workspace.list_items()
        for record in records:
            record["preview"] = self.workspace.get_preview(record["document"])
        return records

    def save_item(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate a document, then create a saved item or update the one with the given ``id``."""
        document = payload.get("document")
        if not isinstance(document, dict):
            raise ValueError("Send {'document': {...}}.")
        documents.validate(document, self.root)
        item_id = payload.get("id") or None
        return self.workspace.save_item(
            documents.relative_paths(document, self.root), item_id
        )

    def delete_item(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Delete a saved item."""
        item_id = payload.get("id")
        if not isinstance(item_id, str):
            raise ValueError("Send {'id': ...}.")
        self.workspace.delete_item(item_id)
        return {"deleted": item_id}

    def clear_cache(self) -> dict[str, Any]:
        """Forget all extracted data, so that files are read again."""
        from mlwiz.analysis import artifacts

        self.cache.clear()
        artifacts.clear_caches()
        return {"cleared": True}


def example_figures() -> list[dict[str, Any]]:
    """Figures of several panels on the synthetic experiments, each panel with its own data."""
    from mlwiz.analysis.examples import example_sources

    accuracy = {
        "name": "Accuracy over training and against size",
        "description": "Two panels with their own data: validation curves of two models, and test accuracy against parameters of three.",
        "style": {"width": "full"},
        "columns": 2,
        "panels": [
            {
                "plot": "curves",
                "data": {"experiments": example_sources(2)},
                "options": {"quantities": ["scores:validation_main_score"], "title": "Validation accuracy"},
            },
            {
                "plot": "scatter",
                "data": {"experiments": example_sources(3)},
                "options": {
                    "x_quantity": "scores:test_Parameters",
                    "y_quantity": "scores:test_main_score",
                    "xscale": "log",
                    "title": "Test accuracy and size",
                },
            },
        ],
    }
    per_rate = documents.split_panel(
        {
            "name": "Validation accuracy per learning rate",
            "description": "One curves panel split into a panel per learning rate, with a shared y axis and legend.",
            "style": {"width": "full"},
            "columns": 1,
            "panels": [
                {
                    "plot": "curves",
                    "data": {"experiments": example_sources(2)[1:]},
                    "options": {
                        "scope": "model_selection",
                        "quantities": ["scores:validation_main_score"],
                        "group_by": ["hp:hidden_units"],
                    },
                }
            ],
        },
        0,
        "hp:optimizer.args.lr",
        [0.001, 0.01],
    )
    return [accuracy, per_rate]
