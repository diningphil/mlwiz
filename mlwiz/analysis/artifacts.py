"""Read-only parsers for the files that MLWiz writes in a result tree.

These functions are the single source of truth for how stored metrics,
checkpoints, configurations, and run results are interpreted. Both the
dashboard and :mod:`mlwiz.analysis.extract` call them, so a quantity shown in
the browser is computed exactly like the one in an exported figure or table.

No function in this module executes code stored in a result file: tensors are
read with ``torch.load(weights_only=True)`` and pickled run results go through
:class:`RestrictedUnpickler`.
"""

from __future__ import annotations

import io
import json
import math
import pickle
import re
import threading
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import torch

from mlwiz.static import BEST_CHECKPOINT_FILENAME, BEST_EPOCH, MODEL_STATE

OUTER_FOLD_PATTERN = re.compile(r"OUTER_FOLD_(\d+)$")
CONFIG_PATTERN = re.compile(r"config_(\d+)$")
INNER_FOLD_PATTERN = re.compile(r"INNER_FOLD_(\d+)$")
RUN_PATTERN = re.compile(r"run_?(\d+)$")
FINAL_RUN_PATTERN = re.compile(r"final_run_?(\d+)$")
ELAPSED_PATTERN = re.compile(
    r"Total time of the experiment in seconds: (\d+(?:\.\d+)?)"
)
READ_ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    EOFError,
    KeyError,
    pickle.UnpicklingError,
)


_READS: ContextVar[Optional[set[str]]] = ContextVar("mlwiz_reads", default=None)


@contextmanager
def tracked_reads() -> Iterator[set[str]]:
    """Collect the files and folders read inside the block.

    A plot's stored data is out of date exactly when one of these paths
    changes: a history grows, a run finishes or a new run folder appears.
    """
    paths: set[str] = set()
    token = _READS.set(paths)
    try:
        yield paths
    finally:
        _READS.reset(token)


def track(path: Path) -> None:
    """Record ``path`` as read by the active :func:`tracked_reads` block."""
    paths = _READS.get()
    if paths is not None:
        paths.add(str(path))


def signatures(paths: Iterable[str]) -> dict[str, Optional[list[int]]]:
    """Modification time and size of each path (``None`` while it is absent)."""
    output = {}
    for path in sorted(paths):
        signature = file_signature(Path(path))
        output[path] = None if signature is None else list(signature)
    return output


def changed_paths(stored: dict[str, Optional[list[int]]]) -> list[str]:
    """Paths whose signature differs from ``stored`` (see :func:`signatures`)."""
    current = signatures(stored)
    return [path for path, signature in stored.items() if current[path] != signature]


def numbered_directories(
    folder: Path, pattern: re.Pattern[str]
) -> list[tuple[int, Path]]:
    """Return matching direct child directories sorted by numeric suffix."""
    track(folder)
    if not folder.is_dir():
        return []
    matches = []
    for path in folder.iterdir():
        match = pattern.fullmatch(path.name)
        if path.is_dir() and match:
            matches.append((int(match.group(1)), path))
    return sorted(matches, key=lambda item: item[0])


def json_safe(value: Any) -> Any:
    """Convert common metric and metadata values to JSON-compatible objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, torch.Tensor):
        return json_safe(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except (TypeError, ValueError, RuntimeError):
            pass
    return str(value)


def read_json(path: Path) -> Optional[Any]:
    """Read a JSON artifact, returning ``None`` while it is absent or partial."""
    track(path)
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json_safe(json.load(stream))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def file_signature(path: Path) -> Optional[tuple[int, int]]:
    """Return the change signature of an optional artifact."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size


def numeric_series(value: Any) -> Optional[list[Optional[float]]]:
    """Normalize a stored metric history to finite floats and gaps."""
    value = json_safe(value)
    if not isinstance(value, list):
        value = [value]

    output: list[Optional[float]] = []
    for item in value:
        if item is None:
            output.append(None)
            continue
        if isinstance(item, bool):
            output.append(float(item))
            continue
        try:
            number = float(item)
        except (TypeError, ValueError):
            return None
        output.append(number if math.isfinite(number) else None)
    return output


def step_epoch_boundaries(value: Any) -> list[dict[str, int | float]]:
    """Normalize zero-based epoch-to-step metadata for display."""
    if not isinstance(value, dict):
        return []
    boundaries = []
    for epoch, last_step in value.items():
        if isinstance(epoch, bool) or isinstance(last_step, bool):
            continue
        try:
            epoch_id = int(epoch) + 1
            step = float(last_step)
        except (TypeError, ValueError, OverflowError):
            continue
        if epoch_id <= 0 or not math.isfinite(step):
            continue
        boundaries.append(
            {
                "epoch": epoch_id,
                "step": int(step) if step.is_integer() else step,
            }
        )
    return sorted(boundaries, key=lambda item: (item["step"], item["epoch"]))


def inferred_step_epoch_boundaries(
    completed_epochs: int, last_step: Any
) -> list[dict[str, int | bool]]:
    """Estimate uniform legacy epoch boundaries when exact metadata is absent."""
    if completed_epochs <= 0 or isinstance(last_step, bool):
        return []
    try:
        normalized_step = float(last_step)
    except (TypeError, ValueError, OverflowError):
        return []
    if not math.isfinite(normalized_step) or not normalized_step.is_integer():
        return []
    final_step = int(normalized_step)
    if final_step < completed_epochs:
        return []
    return [
        {
            "epoch": epoch,
            "step": round(final_step * epoch / completed_epochs),
            "inferred": True,
        }
        for epoch in range(1, completed_epochs + 1)
    ]


def configuration_leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested configuration mappings while retaining atomic values."""
    value = json_safe(value)
    if not isinstance(value, dict):
        return {prefix: value} if prefix else {}
    leaves = {}
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            leaves.update(configuration_leaves(item, path))
        else:
            leaves[path] = item
    return leaves


def history_series(value: Any, prefix: str = "") -> list[tuple[str, list]]:
    """Discover scalar histories, including epoch-by-layer curve matrices."""
    value = json_safe(value)
    if isinstance(value, dict):
        output = []
        for key, item in value.items():
            path = f"{prefix}/{key}" if prefix else str(key)
            output.extend(history_series(item, path))
        return output

    normalized = numeric_series(value)
    if normalized is not None:
        return [(prefix, normalized)]

    if not isinstance(value, list) or not value:
        return []

    # Histories such as ``[{layer: value}, ...]`` are common in custom
    # plotters. Transpose their stable keys into one epoch curve per leaf.
    if all(isinstance(item, dict) for item in value):
        shared_keys = set(value[0])
        for item in value[1:]:
            shared_keys.intersection_update(item)
        output = []
        for key in sorted(shared_keys, key=str):
            path = f"{prefix}/{key}" if prefix else str(key)
            output.extend(history_series([item[key] for item in value], path))
        return output

    # WidthPlotter-style data is stored as epochs × layers. A rectangular
    # numeric matrix becomes one curve per layer (and higher dimensions are
    # handled recursively as components).
    if all(isinstance(item, list) for item in value):
        width = len(value[0])
        if width and all(len(item) == width for item in value):
            output = []
            for index in range(width):
                label = "layer" if not prefix.endswith("stats") else "component"
                path = (
                    f"{prefix}/{label}_{index + 1}"
                    if prefix
                    else f"{label}_{index + 1}"
                )
                output.extend(
                    history_series([item[index] for item in value], path)
                )
            return output
    return []


def recorded_epoch_count(series: list[dict[str, Any]]) -> int:
    """Prefer loss/score history lengths over auxiliary component-list lengths."""
    histories = [
        item
        for item in series
        if item.get("unit", "epoch") == "epoch"
        and item["group"] in {"losses", "scores"}
        and item["values"]
    ]
    return max(
        (
            len(item["values"])
            for item in (histories or series)
            if item.get("unit", "epoch") == "epoch"
        ),
        default=0,
    )


def load_metrics_file(metrics_file: Path) -> list[dict[str, Any]]:
    """Load and normalize one ``metrics_data.torch`` artifact.

    Each returned item has ``group``, ``name``, ``values`` and ``unit``
    (``"epoch"`` or ``"step"``); step series may also carry ``x_values``,
    ``timestamps`` and ``epoch_boundaries``.
    """
    stored = torch.load(metrics_file, map_location="cpu", weights_only=True)
    if not isinstance(stored, dict):
        raise ValueError("Expected a dictionary at the file root.")
    series = []
    for group, metrics in stored.items():
        if group == "step":
            continue
        group_name = str(group)
        for name, values in history_series(metrics):
            series.append(
                {
                    "group": group_name,
                    "name": name or group_name,
                    "values": values,
                    "unit": "epoch",
                }
            )

    step_metrics = stored.get("step")
    if isinstance(step_metrics, dict):
        steps = numeric_series(step_metrics.get("steps", [])) or []
        timestamps = numeric_series(step_metrics.get("timestamps", [])) or []
        epoch_boundaries = step_epoch_boundaries(
            step_metrics.get("epoch_last_steps")
        )
        if not epoch_boundaries:
            completed_epochs = recorded_epoch_count(series)
            sampled_last_step = max(
                (step for step in steps if step is not None),
                default=None,
            )
            epoch_boundaries = inferred_step_epoch_boundaries(
                completed_epochs,
                step_metrics.get("last_step", sampled_last_step),
            )
        for group, metrics in step_metrics.items():
            if group in {
                "steps",
                "timestamps",
                "last_step",
                "epoch_last_steps",
            }:
                continue
            group_name = str(group)
            for name, values in history_series(metrics):
                item = {
                    "group": group_name,
                    "name": name or group_name,
                    "values": values,
                    "unit": "step",
                }
                has_step_positions = len(steps) == len(values)
                if has_step_positions:
                    item["x_values"] = steps
                if len(timestamps) == len(values):
                    item["timestamps"] = timestamps
                if epoch_boundaries and has_step_positions:
                    item["epoch_boundaries"] = epoch_boundaries
                series.append(item)
    return series


class _SignatureCache:
    """Small thread-safe LRU keyed by path and file signature."""

    def __init__(self, max_entries: int):
        self._max_entries = max_entries
        self._entries: OrderedDict[Path, tuple[Any, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, path: Path, loader):
        track(path)
        signature = file_signature(path)
        with self._lock:
            entry = self._entries.get(path)
            if entry is not None and entry[0] == signature:
                self._entries.move_to_end(path)
                return entry[1]
        value = loader(path)
        if file_signature(path) == signature:
            with self._lock:
                self._entries[path] = (signature, value)
                self._entries.move_to_end(path)
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)
        return value

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_METRICS_CACHE = _SignatureCache(max_entries=2048)
_CHECKPOINT_CACHE = _SignatureCache(max_entries=4096)
_RUN_RESULTS_CACHE = _SignatureCache(max_entries=4096)


def cached_metrics_file(metrics_file: Path) -> list[dict[str, Any]]:
    """Return :func:`load_metrics_file` output, reusing it until the file changes."""
    return _METRICS_CACHE.get(Path(metrics_file), load_metrics_file)


def clear_caches() -> None:
    """Forget every cached artifact."""
    for cache in (_METRICS_CACHE, _CHECKPOINT_CACHE, _RUN_RESULTS_CACHE):
        cache.clear()


def _checkpoint_summary(checkpoint: Path) -> dict[str, Any]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Expected a dictionary at the checkpoint root.")
    best_epoch = payload.get(BEST_EPOCH)
    metrics = {}
    for group in ("losses", "scores"):
        group_metrics = payload.get(group)
        if not isinstance(group_metrics, dict):
            continue
        for name, value in group_metrics.items():
            normalized = numeric_series(value)
            if normalized and normalized[0] is not None:
                metrics[(str(group), str(name))] = normalized[0]
    state = payload.get(MODEL_STATE)
    parameter_count = None
    if isinstance(state, dict):
        parameter_count = int(
            sum(
                tensor.numel()
                for tensor in state.values()
                if isinstance(tensor, torch.Tensor)
                and tensor.is_floating_point()
            )
        )
    return {
        "metrics": metrics,
        "best_epoch": best_epoch if isinstance(best_epoch, int) else None,
        "parameter_count": parameter_count,
    }


def checkpoint_summary(run_folder: Path) -> Optional[dict[str, Any]]:
    """Return best-checkpoint metrics, best epoch and floating-point parameter count.

    The parameter count sums the elements of every floating-point tensor in the
    stored ``model_state``; integer buffers such as counters are excluded.
    Returns ``None`` when the checkpoint is absent or unreadable.
    """
    checkpoint = Path(run_folder) / BEST_CHECKPOINT_FILENAME
    track(checkpoint)
    if not checkpoint.is_file():
        return None
    try:
        return _CHECKPOINT_CACHE.get(checkpoint, _checkpoint_summary)
    except READ_ERRORS:
        return None


def best_checkpoint_metrics(
    run_folder: Path,
) -> tuple[dict[tuple[str, str], float], Optional[int]]:
    """Read checkpoint metric snapshots, falling back safely when absent."""
    summary = checkpoint_summary(run_folder)
    if summary is None:
        return {}, None
    return summary["metrics"], summary["best_epoch"]


def stored_configuration(config_folder: Path) -> Optional[dict[str, Any]]:
    """Read a completed configuration or the first live run manifest."""
    results = read_json(config_folder / "config_results.json")
    if isinstance(results, dict) and isinstance(results.get("config"), dict):
        return results["config"]
    for manifest_path in sorted(
        config_folder.glob("INNER_FOLD_*/run_*/model_manifest.json")
    ):
        manifest = read_json(manifest_path)
        if isinstance(manifest, dict) and isinstance(manifest.get("config"), dict):
            return manifest["config"]
    return None


def analysis_configuration(config_folder: Path, inner_folder: Path) -> dict:
    """Read a completed config or fall back to a live run manifest."""
    results = read_json(config_folder / "config_results.json")
    if isinstance(results, dict) and isinstance(results.get("config"), dict):
        return results["config"]
    for manifest_path in sorted(inner_folder.glob("run_*/model_manifest.json")):
        manifest = read_json(manifest_path)
        if isinstance(manifest, dict) and isinstance(manifest.get("config"), dict):
            return manifest["config"]
    return {}


def _safe_storage_from_bytes(data: bytes):
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that only rebuilds tensors, numbers and plain containers.

    MLWiz stores run results as ``(training, validation, test, elapsed)``
    tuples for final runs and ``(training, validation, elapsed)`` for
    model-selection runs, which never see the test set
    tuples of dictionaries of tensors. Any other global is refused, so a
    tampered result file cannot run code.
    """

    _ALLOWED = {
        ("builtins", "dict"),
        ("builtins", "list"),
        ("builtins", "tuple"),
        ("builtins", "set"),
        ("builtins", "frozenset"),
        ("builtins", "float"),
        ("builtins", "int"),
        ("builtins", "complex"),
        ("builtins", "bool"),
        ("builtins", "str"),
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_tensor"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch", "Size"),
        ("torch", "device"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str):
        """Return an allowed class or function, and refuse any other."""
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return _safe_storage_from_bytes
        if (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        if module == "torch" and name.endswith("Storage"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Refusing to load global {module}.{name} from a result file."
        )


def _load_run_results(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        payload = RestrictedUnpickler(stream).load()
    if not isinstance(payload, (tuple, list)) or len(payload) < 3:
        raise ValueError("Expected (training, validation, elapsed) or (training, validation, test, elapsed).")
    payload = list(payload)
    if len(payload) == 3 and not isinstance(payload[2], dict):
        payload = [payload[0], payload[1], None, payload[2]]
    output: dict[str, Any] = {}
    for split, split_results in zip(("training", "validation", "test"), payload):
        if not isinstance(split_results, dict):
            continue
        for kind, plural in (("loss", "losses"), ("score", "scores")):
            values = split_results.get(kind)
            if not isinstance(values, dict):
                continue
            for name, value in values.items():
                normalized = numeric_series(value)
                if normalized and normalized[0] is not None:
                    key = name if str(name).endswith(f"_{kind}") or name == f"main_{kind}" else f"{name}_{kind}"
                    output[f"{split}_{key}"] = normalized[0]
    if len(payload) > 3:
        elapsed = numeric_series(payload[3])
        if elapsed and elapsed[0] is not None:
            output["elapsed_seconds"] = elapsed[0]
    return output


def run_results(run_folder: Path) -> Optional[dict[str, float]]:
    """Return the final metrics of one run, keyed like MLWiz result JSON files.

    Keys are ``{split}_{name}_{loss|score}`` (``main_loss`` and ``main_score``
    keep their names), for example ``test_main_score`` or
    ``test_MulticlassAccuracy_score``.

    Reads ``run_<i>_results.dill`` with :class:`RestrictedUnpickler`. The
    returned mapping may also contain ``elapsed_seconds``. Returns ``None``
    when no readable result file exists.
    """
    run_folder = Path(run_folder)
    track(run_folder)
    candidates = sorted(run_folder.glob("run_*_results.dill"))
    if not candidates:
        return None
    try:
        return _RUN_RESULTS_CACHE.get(candidates[0], _load_run_results)
    except READ_ERRORS:
        return None


def logged_elapsed_seconds(run_folder: Path) -> Optional[float]:
    """Return the elapsed time printed at the end of a run's experiment log."""
    log_file = Path(run_folder) / "experiment.log"
    track(log_file)
    try:
        text = log_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    matches = ELAPSED_PATTERN.findall(text)
    return float(matches[-1]) if matches else None


def unique_in_order(values: Iterable[Any]) -> list[Any]:
    """Deduplicate JSON-safe values in first-observed order."""
    unique: dict[str, Any] = {}
    for value in values:
        safe_value = json_safe(value)
        identity = json.dumps(
            safe_value, sort_keys=True, ensure_ascii=False, allow_nan=False
        )
        unique.setdefault(identity, safe_value)
    return list(unique.values())
