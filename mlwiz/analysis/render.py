"""Render items to matplotlib figures and formatted tables.

Plot routines draw with the helpers in this module (:func:`new_figure`,
:func:`series_styles`, :func:`apply_axes`, :func:`finish_legend`) so every
figure shares the venue style, the colour-blind palette with distinct
markers and line styles, and the axis controls of :class:`AxesParams`.

Figures are created with :class:`matplotlib.figure.Figure` directly (no
pyplot), and rendering holds a lock because matplotlib's rc settings are
process-global.
"""

from __future__ import annotations

import copy
import io
import logging
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

from mlwiz.analysis import artifacts
from mlwiz.analysis import registry
from mlwiz.analysis import documents
from mlwiz.analysis import extract
from mlwiz.analysis.extract import Source
from mlwiz.analysis.progress import READING, Report, silent
from mlwiz.analysis.workspace import Workspace

_LOG = logging.getLogger(__name__)
_RENDER_LOCK = threading.RLock()
_COLUMN_BUNDLES = {
    "aaai2024",
    "aistats2025",
    "cvpr2024",
    "icml2024",
    "probnum2025",
    "uai2023",
}
_USETEX_BUNDLES = {"colm2026", "cvpr2024", "iclr2024", "icml2024", "neurips2024"}
# Okabe & Ito, Color Universal Design: https://jfly.uni-koeln.de/color/
# Place yellow last for more legible first comparisons on white paper.
_BUILTIN_PALETTES = {
    "okabe_ito": [
        "#0072B2",
        "#E69F00",
        "#009E73",
        "#CC79A7",
        "#D55E00",
        "#56B4E9",
        "#000000",
        "#F0E442",
    ],
}
_FALLBACK_PALETTE = [
    "#CC6677",
    "#332288",
    "#DDCC77",
    "#117733",
    "#88CCEE",
    "#882255",
    "#44AA99",
    "#999933",
    "#AA4499",
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]


class MissingDependency(RuntimeError):
    """Raised when matplotlib is not installed."""


class RenderError(ValueError):
    """A document could not be rendered; ``details`` says what is missing or wrong."""

    def __init__(self, message: str, details: Sequence[str] = ()):
        super().__init__(message)
        self.message = message
        self.details = list(details)

    def __str__(self) -> str:
        return "\n".join([self.message] + [f"- {detail}" for detail in self.details])


def _matplotlib():
    try:
        import matplotlib
        from matplotlib.figure import Figure
    except ImportError as error:  # pragma: no cover - exercised without extras
        raise MissingDependency(
            "Matplotlib is missing from this installation; reinstall MLWiz with its default dependencies."
        ) from error
    return matplotlib, Figure


MARGIN = 0.02  # inches around a saved figure
PREVIEW_WIDTH = 1900  # pixels
OUTDATED = "Results changed since this data was read; reload it to see them."


class DataCache:
    """Memory-bounded LRU of extracted DataFrames keyed by :func:`document.data_key`."""

    refresh = False

    def __init__(self, max_entries: int = 64):
        self.max_entries = max_entries
        self._entries: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self.info: dict[str, dict] = {}
        self._lock = threading.Lock()

    def refreshed(self) -> "DataCache":
        """This cache, recomputing (and replacing) data instead of reusing it."""
        view = copy.copy(self)
        view.refresh = True
        return view

    def get(self, key: str) -> Optional[pd.DataFrame]:
        with self._lock:
            frame = self._entries.get(key)
            if frame is not None:
                self._entries.move_to_end(key)
            return frame

    def put(self, key: str, frame: pd.DataFrame, info: Optional[dict] = None) -> None:
        with self._lock:
            self._entries[key] = frame
            self.info[key] = dict(info or {})
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self.info.pop(self._entries.popitem(last=False)[0], None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.info.clear()


@dataclass
class Context:
    """Everything a routine may use besides its parameters."""

    sources: list[Source]
    style: dict[str, Any] = field(
        default_factory=lambda: dict(documents.STYLE_DEFAULTS)
    )
    root: Optional[Path] = None
    workspace: Optional[Workspace] = None
    warnings: list[str] = field(default_factory=list)
    input_schema: dict[str, Any] = field(default_factory=dict)
    input_x: str = ""
    input_revision: str = ""
    canvas: Any = None
    measurements: list = field(default_factory=list)
    records: Optional[pd.DataFrame] = None
    data_selection: dict = field(default_factory=dict)
    data_info: dict = field(default_factory=dict)

    def read(self, extractor, **selection) -> pd.DataFrame:
        """Read selected data without making stored tables impersonate experiments."""
        if self.measurements:
            from mlwiz.analysis.inputs import read_tables

            return read_tables(self.measurements, extractor, **selection)
        return extract.collect(extractor, self.require_sources(), **selection)

    @property
    def source_labels(self) -> list[str]:
        return [source.label for source in (self.measurements or self.sources)]

    @property
    def observation_keys(self) -> list[str]:
        dimensions = list(self.input_schema.get("coordinates", {})) + list(
            self.input_schema.get("groups", {})
        )
        return list(dict.fromkeys(extract.RUN_KEYS + dimensions))

    def quantity_label(self, quantity: str) -> str:
        meta = self.input_schema.get("quantities", {}).get(quantity, {})
        label = meta.get("label", readable(quantity))
        return f"{label} ({meta['unit']})" if meta.get("unit") else label

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def require_sources(self, minimum: int = 1) -> list[Source]:
        if len(self.sources) < minimum:
            raise ValueError(
                f"This routine needs at least {minimum} source experiment(s)."
            )
        return self.sources

    def splits_file(self, source: Source) -> Path:
        """The data splits file of ``source`` (launch manifest, else a unique match)."""
        from mlwiz.analysis.context import data_splits_file

        info = data_splits_file(source.path)
        if info["file"] is None:
            detail = (
                "several candidates: " + ", ".join(info["candidates"])
                if info["candidates"]
                else "no candidate found"
            )
            raise LookupError(
                f"Cannot determine the data splits file of {source.label} ({detail})."
            )
        return Path(info["file"])


def palette_colors(name: str) -> list[str]:
    """Resolve Okabe–Ito or a tueplots palette without changing its colours."""
    if name in _BUILTIN_PALETTES:
        return list(_BUILTIN_PALETTES[name])
    try:
        from tueplots.constants.color import palettes

        colors = getattr(palettes, name)
        return [_hex(c) for c in colors]
    except (ImportError, AttributeError):
        return list(_FALLBACK_PALETTE)


def _hex(color) -> str:
    if isinstance(color, str):
        text = str(color)
        return (
            text
            if text.startswith("#")
            or not all(ch in "0123456789abcdefABCDEF" for ch in text)
            else f"#{text}"
        )
    from matplotlib.colors import to_hex

    return to_hex(color)


def series_styles(
    count: int, style: dict[str, Any], lines: bool = True
) -> list[dict[str, Any]]:
    """Colour, marker and line style for ``count`` series.

    Colours cycle through the chosen palette while markers and line styles
    change too, so series stay distinguishable without colour.
    """
    colors = palette_colors(style.get("palette", documents.DEFAULT_PALETTE))
    output = []
    for index in range(count):
        item = {
            "color": colors[index % len(colors)],
            "marker": MARKERS[index % len(MARKERS)],
        }
        if lines:
            item["linestyle"] = LINESTYLES[index % len(LINESTYLES)]
        output.append(item)
    return output


def rc_params(style: dict[str, Any], nrows: int = 1, ncols: int = 1) -> dict[str, Any]:
    """Return matplotlib rc settings for a venue bundle and figure grid."""
    bundle = style.get("bundle", "neurips2024")
    rc: dict[str, Any] = {}
    if bundle != "plain":
        try:
            from tueplots import bundles

            factory = getattr(bundles, bundle)
            kwargs: dict[str, Any] = {"nrows": nrows, "ncols": ncols}
            if bundle in _COLUMN_BUNDLES:
                kwargs["column"] = style.get("width", "half")
            else:
                kwargs["rel_width"] = 1.0 if style.get("width") == "full" else 0.5
            if bundle in _USETEX_BUNDLES:
                kwargs["usetex"] = bool(style.get("latex"))
            try:
                rc = dict(factory(**kwargs))
            except TypeError:
                kwargs.pop("nrows"), kwargs.pop("ncols")
                rc = dict(factory(**kwargs))
        except (ImportError, AttributeError):
            rc = {}
    if not rc:
        width = 6.75 if style.get("width") == "full" else 3.25
        rc = {
            "figure.figsize": (width, width / 1.618 * nrows / max(ncols, 1)),
            "font.size": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    width, height = rc.get("figure.figsize", (3.25, 2.0))
    rc["figure.figsize"] = (width, height * float(style.get("height", 1.0)))
    rc["text.usetex"] = bool(style.get("latex"))
    from cycler import cycler

    colors = palette_colors(style.get("palette", documents.DEFAULT_PALETTE))
    rc.update(
        {
            "axes.prop_cycle": cycler(
                color=colors,
                linestyle=[LINESTYLES[i % len(LINESTYLES)] for i in range(len(colors))],
            ),
            "image.cmap": "cividis",
            "axes.grid": bool(style.get("grid", True)),
            "axes.grid.which": "major",
            "grid.alpha": 0.28,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "figure.constrained_layout.use": True,
            "figure.autolayout": False,
        }
    )
    return rc


def new_figure(
    ctx: Context,
    nrows: int = 1,
    ncols: int = 1,
    sharex: bool = False,
    sharey: bool = False,
    squeeze: bool = True,
):
    """Create a figure sized for the document's venue style; returns ``(figure, axes)``."""
    matplotlib, Figure = _matplotlib()
    rc = rc_params(ctx.style, nrows, ncols)
    with matplotlib.rc_context(rc):
        figure = (
            ctx.canvas
            if ctx.canvas is not None
            else Figure(figsize=rc["figure.figsize"], layout="constrained")
        )
        axes = figure.subplots(
            nrows, ncols, sharex=sharex, sharey=sharey, squeeze=squeeze
        )
    figure._mlwiz_rc = rc
    return figure, axes


def apply_axes(
    ax, params: Any, xlabel: str = "", ylabel: str = "", title: str = ""
) -> None:
    """Apply :class:`AxesParams` (limits, scales, labels, title) to one axis.

    The automatic ``xlabel``/``ylabel``/``title`` are used when the
    corresponding parameter is empty.
    """
    # Setting a scale resets tick locators, which would drop categorical labels.
    if getattr(params, "xscale", "linear") != ax.get_xscale():
        ax.set_xscale(params.xscale)
    if getattr(params, "yscale", "linear") != ax.get_yscale():
        ax.set_yscale(params.yscale)
    import math

    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    # Minor log labels collide on short ranges; label 1-2-5 steps there instead.
    for axis, scale, limits in (
        (ax.xaxis, ax.get_xscale(), ax.get_xlim()),
        (ax.yaxis, ax.get_yscale(), ax.get_ylim()),
    ):
        if scale != "log":
            continue
        axis.set_minor_formatter(NullFormatter())
        low, high = sorted(limits)
        if low > 0 and math.log10(high / low) < 2:
            axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    left, right = getattr(params, "xmin", None), getattr(params, "xmax", None)
    if left is not None or right is not None:
        ax.set_xlim(left=left, right=right)
    bottom, top = getattr(params, "ymin", None), getattr(params, "ymax", None)
    if bottom is not None or top is not None:
        ax.set_ylim(bottom=bottom, top=top)
    ax.set_xlabel(getattr(params, "xlabel", "") or xlabel)
    ax.set_ylabel(getattr(params, "ylabel", "") or ylabel)
    panel_title = getattr(params, "title", "") or title
    if panel_title:
        ax.set_title(panel_title)

    for dimension in ("x", "y"):
        ticks = getattr(params, dimension + "ticks", {})
        if ticks:
            getattr(ax, "set_" + dimension + "ticks")(
                [float(key) for key in ticks], list(ticks.values())
            )
    references = getattr(params, "reference_lines", {})
    unknown = set(references) - {"horizontal", "vertical", "identity"}
    if unknown:
        raise ValueError(f"Unknown reference-line options: {sorted(unknown)}")
    for key, draw in (("horizontal", ax.axhline), ("vertical", ax.axvline)):
        for item in references.get(key, []):
            if (
                not isinstance(item, dict)
                or set(item) - {"value", "label"}
                or "value" not in item
            ):
                raise ValueError("Reference lines need {value, label} objects.")
            draw(
                float(item["value"]),
                color="#777777",
                linewidth=0.7,
                linestyle=":",
                label=item.get("label", "_reference"),
            )
    if references.get("identity"):
        # Infinite y=x reference, clipped to current limits on linear or log axes.
        low = max(min(ax.get_xlim()), min(ax.get_ylim()))
        high = min(max(ax.get_xlim()), max(ax.get_ylim()))
        ax.plot(
            [low, high],
            [low, high],
            color="#777777",
            linewidth=0.7,
            linestyle="--",
            label="_identity",
        )


def outer_labels(axes: Sequence, ncols: int) -> None:
    """In a panel grid, keep x labels on the bottom panel of each column and y labels on the first column."""
    count = len(axes)
    for index, ax in enumerate(axes):
        if index + ncols < count:
            ax.set_xlabel("")
        if index % ncols:
            ax.set_ylabel("")


def finish_legend(figure, axes: Sequence, params: Any) -> None:
    """Place one legend according to ``params.legend`` (deduplicating entries across panels)."""
    placement = getattr(params, "legend", "best")
    if placement == "none":
        return
    handles, labels, seen = [], [], set()
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label and not label.startswith("_") and label not in seen:
                seen.add(label)
                handles.append(handle)
                labels.append(label)
    if not handles:
        return
    if placement == "outside right":
        figure.legend(handles, labels, loc="outside right center", frameon=False)
    elif placement == "below":
        figure.legend(
            handles,
            labels,
            loc="outside lower center",
            ncols=min(len(labels), 4),
            frameon=False,
        )
    else:
        axes[0].legend(handles, labels, loc=placement, frameon=False)


def readable(quantity: str) -> str:
    """Human label for a quantity id such as ``scores:validation_main_score``."""
    namespace, _, name = quantity.partition(":")
    if not name:
        name = namespace
    elif namespace == "hp":
        name = name.rsplit(".", 1)[-1]
    return name.replace("/", " · ").replace("_", " ")


@dataclass
class PlotResult:
    """A drawn figure, the data of all panels (column ``panel``) and per-panel data status."""

    figure: Any
    data: pd.DataFrame
    warnings: list[str]
    data_info: dict = field(default_factory=dict)
    panels: list[dict] = field(default_factory=list)


@dataclass
class TableResult:
    table: pd.DataFrame
    data: pd.DataFrame
    view: documents.View
    warnings: list[str]
    columns: list = field(default_factory=list)
    data_info: dict = field(default_factory=dict)


def _selections(view: documents.View, root: Optional[Path]) -> list[documents.Data]:
    """What a panel or table reads; the cells of a comparison have their own data."""
    if view.definition.name != "comparison":
        return [view.data]
    from mlwiz.analysis import comparison

    return comparison.selections(view.options, view.data.raw, root)


def _source_paths(view: documents.View, root: Optional[Path]) -> list[str]:
    return [str(source.path) for data in _selections(view, root) for source in data.experiments]


def _evaluations(view: documents.View, root: Optional[Path]) -> list[tuple[str, list[Source]]]:
    """The evaluators whose rows a panel or table shows, with their experiments."""
    return [
        (data.reference["name"], data.experiments)
        for data in _selections(view, root)
        if data.reference.get("kind") == "evaluation"
    ]


def evaluate(
    view: documents.View,
    root: Optional[Path],
    workspace: Optional[Workspace],
    refresh: bool = False,
    report: Report = silent,
) -> None:
    """Run the evaluators that a panel or table shows on the runs that have no rows yet."""
    from mlwiz.analysis import evaluations

    for name, sources in _evaluations(view, root):
        if workspace is None:
            raise ValueError("Evaluators need a workspace, which keeps their rows.")
        evaluations.evaluate(name, sources, workspace, refresh, report)


def _data(
    parsed: documents.View, ctx: Context, cache: Optional[DataCache], context_for=None
) -> pd.DataFrame:
    """Data of one panel or table: from memory, else the workspace store, else the experiments.

    Reading records every file and folder it touches (histories, checkpoints,
    run results, run folders) with its modification time and size. Stored data
    is reused until a refresh (``cache.refreshed()``) and is out of date as
    soon as one of those paths changes, so each panel knows whether its own
    curves are current. The reasons why something is missing are stored too.
    """
    key = documents.data_key(parsed) + ctx.input_revision
    refresh = getattr(cache, "refresh", False)
    paths = _source_paths(parsed, ctx.root)
    frame, info = None, None
    if cache is not None and not refresh:
        frame = cache.get(key)
        info = dict(cache.info.get(key, {})) if frame is not None else None
    if frame is None and ctx.workspace and paths and not refresh:
        stored = ctx.workspace.read_data(key)
        if stored is not None:
            frame, metadata = stored
            info = {
                "stored": metadata.get("stored"),
                "computed": False,
                "warnings": metadata.get("warnings", []),
                "reads": metadata.get("reads"),
            }
            if cache is not None:
                cache.put(key, frame, info)
    if frame is None:
        before = len(ctx.warnings)
        with artifacts.tracked_reads() as read:
            frame = parsed.definition.data(ctx, parsed.options)
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{parsed.definition.name}: data() must return a DataFrame.")
        _explain(parsed, ctx, frame, context_for)
        info = {
            "stored": time.time(),
            "computed": True,
            "warnings": ctx.warnings[before:],
            "reads": artifacts.signatures(read) if paths else {},
        }
        if ctx.workspace and paths:
            ctx.workspace.write_data(
                key,
                frame,
                {
                    "definition": parsed.definition.name,
                    "stored": info["stored"],
                    "warnings": info["warnings"],
                    "reads": info["reads"],
                },
            )
        if cache is not None:
            cache.put(key, frame, {**info, "computed": False})
    else:
        for message in info.get("warnings", []):
            ctx.warn(message)
    if not paths:
        ctx.data_info = {}
        return frame
    reads = info.get("reads")
    changed = not info["computed"] and (reads is None or bool(artifacts.changed_paths(reads)))
    from mlwiz.analysis import evaluations

    for name, sources in _evaluations(parsed, ctx.root):
        warnings, outdated_rows = evaluations.status(name, sources, ctx.workspace)
        changed = changed or outdated_rows
        for message in warnings:
            ctx.warn(message)
    ctx.data_info = {"stored": info["stored"], "computed": info["computed"]}
    if changed:
        ctx.data_info["outdated"] = True
        ctx.warn(OUTDATED)
    return frame


def outdated(document, root: Optional[Path], workspace: Optional[Workspace]) -> list[int]:
    """Panels (or ``[0]`` for a table) whose stored data was read from files that changed since."""
    from mlwiz.analysis import evaluations

    if workspace is None:
        return []
    output = []
    for index, view in enumerate(documents.views(document, root)):
        try:
            if any(evaluations.status(name, sources, workspace)[1] for name, sources in _evaluations(view, root)):
                output.append(index)
                continue
            ctx = _context(view, root, workspace)
        except (ValueError, LookupError, OSError):
            continue
        if not _source_paths(view, root):
            continue
        stored = workspace.read_data(documents.data_key(view) + ctx.input_revision)
        if stored is None:
            if ctx.input_revision:  # imported data or evaluator rows changed since the last render
                output.append(index)
            continue
        reads = stored[1].get("reads")
        if reads is None or artifacts.changed_paths(reads):
            output.append(index)
    return output


def _context(
    parsed: documents.View, root: Optional[Path], workspace: Optional[Workspace]
) -> Context:
    ctx = Context(
        sources=parsed.data.experiments,
        style=parsed.style,
        root=root,
        workspace=workspace,
        data_selection=parsed.data.raw,
    )
    if parsed.definition.name=="comparison":
        from mlwiz.analysis import comparison
        ctx.input_revision=comparison.input_revision(parsed.options,parsed.data.raw,root,workspace)
        return ctx
    if parsed.data.reference:
        from mlwiz.analysis import inputs

        if parsed.definition.name=="records":
            from mlwiz.analysis import tables
            ctx.records,ctx.input_schema,ctx.input_revision=tables.load_records(workspace,parsed.data.reference)
            return ctx
        if parsed.definition.evaluation:
            ctx.records, ctx.input_revision = inputs.evaluated_rows(
                parsed.data.reference, parsed.data.experiments, workspace
            )
            ctx.input_schema = {"kind": "records"}
            return ctx
        if parsed.definition.name not in inputs.SUPPORTED:
            raise RenderError(
                f"{parsed.definition.name} does not yet support stored inputs."
            )
        ctx.measurements, ctx.input_schema, ctx.input_x, ctx.input_revision = (
            inputs.resolve(parsed.data.reference, parsed.data.experiments, workspace)
        )
    return ctx


def _diagnosis(parsed: documents.View, ctx: Context, context_for) -> list[str]:
    from mlwiz.analysis import diagnose

    if parsed.definition.name=="comparison" or ctx.input_schema.get("kind")=="records":
        return []
    try:
        if ctx.input_schema:
            from mlwiz.analysis.inputs import context

            context_for = lambda sources, scope: context(sources, scope)
        return diagnose.explain(
            parsed.definition,
            parsed.options,
            ctx.measurements or ctx.sources,
            context_for,
        )
    except Exception:  # noqa: BLE001 - a diagnosis must never hide the real error
        _LOG.debug("Diagnosis failed", exc_info=True)
        return []


@contextmanager
def _explained(parsed: documents.View, ctx: Context, context_for):
    """Turn failures into a :class:`RenderError` that says what is missing; yields a mutable stage name."""
    stage = ["reading the experiments"]
    try:
        yield stage
    except (RenderError, MissingDependency):
        raise
    except Exception as error:
        details = list(
            dict.fromkeys(ctx.warnings + _diagnosis(parsed, ctx, context_for))
        )
        intended = isinstance(error, ValueError) or (
            isinstance(error, LookupError)
            and not isinstance(error, (KeyError, IndexError))
        )
        if intended:
            raise RenderError(str(error), details) from error
        _LOG.error(
            "Routine '%s' failed while %s",
            parsed.definition.name,
            stage[0],
            exc_info=error,
        )
        if not details:
            origin = (
                f" ({parsed.definition.origin})" if parsed.definition.origin else ""
            )
            details = [
                f"No setting looks wrong, so this is probably a bug in '{parsed.definition.name}'{origin}; the traceback is in the dashboard log."
            ]
        message = f"{parsed.definition.title} failed while {stage[0]}: {type(error).__name__}: {error}"
        raise RenderError(message, details) from error


def _explain(
    parsed: documents.View, ctx: Context, frame: pd.DataFrame, context_for
) -> None:
    """Warn about settings that find nothing, and why nothing at all was found."""
    from mlwiz.analysis import diagnose

    reasons = _diagnosis(parsed, ctx, context_for)
    if frame.empty and not reasons:
        reasons = [diagnose.no_data(parsed.definition, parsed.options, ctx.sources)]
    for reason in reasons:
        ctx.warn(reason)


def render_plot(
    panel: dict[str, Any],
    root: Optional[Path] = None,
    workspace: Optional[Workspace] = None,
    cache: Optional[DataCache] = None,
    context_for=None,
    style: Optional[dict] = None,
) -> PlotResult:
    """Render one panel (``{"plot": ..., "data": ..., "options": ...}``) as a one-panel figure."""
    document = {"panels": [panel], "columns": 1, **({"style": style} if style else {})}
    return render(document, root, workspace, cache, context_for)


def render_table(
    payload: dict[str, Any] | documents.View,
    root: Optional[Path] = None,
    workspace: Optional[Workspace] = None,
    cache: Optional[DataCache] = None,
    context_for=None,
    report: Report = silent,
) -> TableResult:
    """Validate a table document, extract (or reuse) its data and lay it out.

    Settings that find nothing are reported as warnings
    (:func:`mlwiz.analysis.diagnose.explain`); failures raise
    :class:`RenderError` with the same reasons.
    """
    parsed = (
        payload
        if isinstance(payload, documents.View)
        else documents.parse(payload, root)
    )
    if parsed.kind != registry.TABLE:
        raise ValueError("render_table needs a table document.")
    from mlwiz.analysis import tables

    evaluate(parsed, root, workspace, getattr(cache, "refresh", False), report)
    report(READING, parsed.definition.title, 0, 1)
    ctx = _context(parsed, root, workspace)
    with _explained(parsed, ctx, context_for) as stage:
        frame = _data(parsed, ctx, cache, context_for)
        stage[0] = "laying out the table"
        table = parsed.definition.render(frame, parsed.options, ctx)
        columns=tables.columns_info(table)
        stage[0] = "formatting the table"
        table=tables.configure(table,parsed.presentation)
    return TableResult(table, frame, parsed, ctx.warnings, columns, ctx.data_info)


def render(
    payload: dict[str, Any],
    root: Optional[Path] = None,
    workspace: Optional[Workspace] = None,
    cache: Optional[DataCache] = None,
    context_for=None,
    refresh: bool | Sequence[int] = False,
    report: Report = silent,
):
    """Render a figure (:class:`PlotResult`) or a table (:class:`TableResult`).

    Evaluators run first on the runs that they have not seen yet, and
    ``report`` says what is being done (see :mod:`mlwiz.analysis.progress`).

    ``refresh`` rereads the experiments instead of reusing stored data: ``True``
    for everything, or a list of panel indices of a figure.
    ``context_for(sources, scope)`` may supply a cached
    :func:`~mlwiz.analysis.context.experiment_context` for diagnostics.
    """
    parsed = documents.parse(payload, root)
    if isinstance(parsed, documents.Figure):
        from mlwiz.analysis.panels import render_figure

        return render_figure(parsed, root, workspace, cache, context_for, refresh, report)
    if refresh:
        cache = (cache or DataCache()).refreshed()
    return render_table(parsed, root, workspace, cache, context_for, report)


def preview_dpi(figure) -> float:
    """Resolution of a PNG preview: that of the style, but at most :data:`PREVIEW_WIDTH` pixels wide."""
    usual = getattr(figure, "_mlwiz_rc", {}).get("savefig.dpi", figure.dpi)
    return min(usual, PREVIEW_WIDTH / figure.get_figwidth())


def figure_bytes(figure, fmt: str = "svg", dpi: Optional[float] = None) -> bytes:
    """Serialize a figure (``svg``, ``png``, ``pdf`` or ``pgf``) with its style settings.

    A finished figure keeps the layout and the margins computed by
    :func:`mlwiz.analysis.interaction.finish`. Only pgf computes them again,
    because LaTeX measures text differently.
    """
    if fmt not in {"svg", "png", "pdf", "pgf"}:
        raise ValueError("Format must be svg, png, pdf or pgf.")
    matplotlib, _ = _matplotlib()
    buffer = io.BytesIO()
    rc = getattr(figure, "_mlwiz_rc", {})
    box = getattr(figure, "_mlwiz_box", None) if fmt != "pgf" else None
    with _RENDER_LOCK, matplotlib.rc_context(rc):
        layout = figure.get_layout_engine()
        if box is not None:
            figure.set_layout_engine("none")
        try:
            figure.savefig(buffer, format=fmt, bbox_inches=box or "tight", pad_inches=MARGIN, dpi=dpi)
        finally:
            figure.set_layout_engine(layout)
    return buffer.getvalue()


def mark_bold(table: pd.DataFrame, cells: Sequence[tuple[int, str]]) -> pd.DataFrame:
    """Mark ``(row position, column)`` cells to be emphasized in every output format."""
    table.attrs.setdefault("bold", [])
    table.attrs["bold"] = list(table.attrs["bold"]) + [
        (int(r), str(c)) for r, c in cells
    ]
    return table


_LATEX_ESCAPES = {
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
}


def _latex_cell(text: str) -> str:
    escaped = "".join(_LATEX_ESCAPES.get(ch, ch) for ch in text)
    return escaped.replace("±", r"$\pm$")


def _html_cell(text: str) -> str:
    from html import escape

    return escape(text)


def table_text(
    table: pd.DataFrame, fmt: str = "markdown", caption: str = "", label: str = ""
) -> str:
    """Serialize a formatted table to ``markdown``, ``latex``, ``html`` or ``csv``.

    Cells are plain text (``±`` for spreads); cells registered with
    :func:`mark_bold` become ``**bold**``, ``\\textbf{}`` or ``<strong>``.
    """
    if fmt not in {"markdown", "latex", "html", "csv"}:
        raise ValueError("Format must be markdown, latex, html or csv.")
    if fmt == "csv":
        return table.to_csv(index=False)
    caption=caption or table.attrs.get("presentation",{}).get("caption","")
    bold = {(r, c) for r, c in table.attrs.get("bold", [])}
    columns = [str(c) for c in table.columns]
    rows = []
    for position, row in enumerate(table.itertuples(index=False)):
        cells = []
        for column, value in zip(columns, row):
            text = (
                "–"
                if value is None or (isinstance(value, float) and pd.isna(value))
                else str(value)
            )
            emphasized = (position, column) in bold
            if fmt == "latex":
                text = _latex_cell(text) if text != "–" else "--"
                text = f"\\textbf{{{text}}}" if emphasized else text
            elif fmt == "html":
                text = _html_cell(text)
                text = f"<strong>{text}</strong>" if emphasized else text
            else:
                text = text.replace("|", "\\|")
                text = f"**{text}**" if emphasized else text
            cells.append(text)
        rows.append(cells)
    if fmt == "markdown":
        lines = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
        lines += ["| " + " | ".join(cells) + " |" for cells in rows]
        return "\n".join(lines) + "\n"
    if fmt == "html":
        from html import escape
        presentation=table.attrs.get("presentation",{})
        alignments=table.attrs.get("alignments",{})
        def alignment(column):
            align=alignments.get(column)
            return f' style="text-align:{align}"' if align in ("left","right","center") else ""
        head = "".join(f"<th{alignment(c)}>{_html_cell(c)}</th>" for c in columns)
        body = "".join(
            ("<tr"+(' class="table-stripe"' if presentation.get("striped") and index%2 else "")+">")
            + "".join(f"<td{alignment(column)}>{cell}</td>" for column,cell in zip(columns,cells)) + "</tr>"
            for index,cells in enumerate(rows)
        )
        title=f"<caption>{escape(caption)}</caption>" if caption else ""
        style=f' style="font-size:{presentation["font_size"]}pt;line-height:{presentation["row_height"]}"' if presentation else ""
        return f'<table class="analysis-table"{style}>{title}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
    alignment = "l" + "c" * (len(columns) - 1)
    body = [
        f"\\begin{{tabular}}{{{alignment}}}",
        "\\toprule",
        " & ".join(_latex_cell(c) for c in columns) + r" \\",
        "\\midrule",
    ]
    body += [" & ".join(cells) + r" \\" for cells in rows]
    body += ["\\bottomrule", "\\end{tabular}"]
    if not caption and not label:
        return "\n".join(body) + "\n"
    lines = ["\\begin{table}[t]", "\\centering"]
    if caption:
        lines.append(f"\\caption{{{_latex_cell(caption)}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines += body + ["\\end{table}"]
    return "\n".join(lines) + "\n"


def workspace_slug(text: str) -> str:
    from mlwiz.analysis.workspace import slug

    return slug(text).replace("-", "_")
