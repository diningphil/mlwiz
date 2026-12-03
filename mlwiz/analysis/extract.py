"""Read-only extraction of tidy pandas tables from MLWiz result trees.

Every function here returns a :class:`pandas.DataFrame` whose run-identity
columns are :data:`RUN_KEYS`. Routines should build on these tables instead of
reading result files themselves, so that every figure and table computes the
same quantity the same way.

Two scopes exist:

``final_runs``
    ``MODEL_ASSESSMENT/OUTER_FOLD_k/final_run<i>``; ``config`` is the
    winning configuration id and ``inner_fold`` is missing.
``model_selection``
    ``MODEL_ASSESSMENT/OUTER_FOLD_k/MODEL_SELECTION/config_c/INNER_FOLD_j/run_i``.

Quantity identifiers
--------------------
``<group>:<name>``
    A history stored in ``metrics_data.torch``, e.g.
    ``scores:validation_main_score`` or ``width:total_width``.
``result:<split>_<metric>``
    A final value from ``run_<i>_results.dill``, e.g. ``result:test_main_score``.
``derived:parameter_count``
    Floating-point parameters in the best checkpoint's ``model_state``.
``derived:best_epoch``, ``derived:epochs``, ``derived:elapsed_seconds``
    Best epoch (1-based), recorded epochs, and run wall time.

Files that project code writes into run folders are read with
:func:`run_artifacts`, never by opening them directly.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from mlwiz.analysis import artifacts
from mlwiz.static import MODEL_ASSESSMENT

FINAL_RUNS = "final_runs"
MODEL_SELECTION = "model_selection"
SCOPES = (FINAL_RUNS, MODEL_SELECTION)
RUN_KEYS = ["source", "scope", "outer_fold", "config", "inner_fold", "run"]
HP_PREFIX = "hp."
SPLITS = ("training", "validation", "test")
SELECTION_SPLITS = ("validation", "training")
DERIVED_QUANTITIES = (
    "derived:parameter_count",
    "derived:best_epoch",
    "derived:epochs",
    "derived:elapsed_seconds",
)
# Derived quantities read from checkpoints or results, not from logged histories.
STORED_DERIVED = {"derived:parameter_count", "derived:best_epoch", "derived:elapsed_seconds"}


@dataclass(frozen=True)
class Source:
    """An experiment folder and the label it carries in plots and tables."""

    label: str
    path: Path

    @classmethod
    def coerce(cls, value: "Source | str | Path | tuple") -> "Source":
        if isinstance(value, Source):
            return value
        if isinstance(value, tuple):
            label, path = value
            return cls(str(label), Path(path))
        path = Path(value)
        return cls(path.name, path)


@dataclass(frozen=True)
class RunRef:
    """Location of one training run inside an experiment."""

    source: str
    scope: str
    outer_fold: int
    config: Optional[int]
    inner_fold: Optional[int]
    run: int
    path: Path

    def key(self) -> tuple:
        return (
            self.source,
            self.scope,
            self.outer_fold,
            self.config,
            self.inner_fold,
            self.run,
        )


RESULT_FILES = (
    "experiment_manifest.json",
    "assessment_results.json",
    "OUTER_FOLD_*/outer_results.json",
    "OUTER_FOLD_*/MODEL_SELECTION/winner_config.json",
    "OUTER_FOLD_*/MODEL_SELECTION/config_*/config_results.json",
    "OUTER_FOLD_*/MODEL_SELECTION/config_*/INNER_FOLD_*/run_*/run_*_results.dill",
    "OUTER_FOLD_*/final_run*/run_*_results.dill",
)


def results_fingerprint(experiments: Iterable[Path]) -> str:
    """Hash of the files MLWiz writes when runs finish, to detect new or rerun results."""
    digest = hashlib.sha256()
    for experiment in sorted({str(Path(path)) for path in experiments}):
        base = Path(experiment) / MODEL_ASSESSMENT
        digest.update(experiment.encode())
        for pattern in RESULT_FILES:
            for path in sorted(base.glob(pattern)):
                try:
                    stat = path.stat()
                except OSError:
                    continue
                digest.update(f"{path.relative_to(base)}:{stat.st_mtime_ns}:{stat.st_size}".encode())
    return digest.hexdigest()


def find_experiments(root: Path) -> list[Path]:
    """Return every folder below ``root`` (inclusive) that holds ``MODEL_ASSESSMENT``."""
    root = Path(root)
    if (root / MODEL_ASSESSMENT).is_dir():
        return [root]
    return sorted(path.parent for path in root.rglob(MODEL_ASSESSMENT) if path.is_dir())


def _selected(value: Optional[int], allowed: Optional[Iterable[int]]) -> bool:
    return allowed is None or value in set(allowed)


def list_outer_folds(experiment: Path) -> list[int]:
    """Return the outer-fold ids present in an experiment."""
    return [
        number
        for number, _ in artifacts.numbered_directories(
            Path(experiment) / MODEL_ASSESSMENT, artifacts.OUTER_FOLD_PATTERN
        )
    ]


def winner_config_id(experiment: Path, outer_fold: int) -> Optional[int]:
    """Return the selected configuration id of one outer fold, if known."""
    outer = Path(experiment) / MODEL_ASSESSMENT / f"OUTER_FOLD_{outer_fold}"
    for path in (outer / "MODEL_SELECTION" / "winner_config.json", outer / "outer_results.json"):
        payload = artifacts.read_json(path)
        if isinstance(payload, dict):
            payload = payload.get("best_config", payload)
            if isinstance(payload, dict) and isinstance(payload.get("best_config_id"), int):
                return payload["best_config_id"]
    return None


def winner_configuration(experiment: Path, outer_fold: int) -> dict[str, Any]:
    """Return the configuration selected for the final runs of one outer fold."""
    outer = Path(experiment) / MODEL_ASSESSMENT / f"OUTER_FOLD_{outer_fold}"
    payload = artifacts.read_json(outer / "MODEL_SELECTION" / "winner_config.json")
    if isinstance(payload, dict) and isinstance(payload.get("config"), dict):
        return payload["config"]
    for manifest in sorted(outer.glob("final_run*/model_manifest.json")):
        payload = artifacts.read_json(manifest)
        if isinstance(payload, dict) and isinstance(payload.get("config"), dict):
            return payload["config"]
    return {}


def iter_runs(
    source: Source | str | Path,
    scope: str = FINAL_RUNS,
    outer_folds: Optional[Iterable[int]] = None,
    configs: Optional[Iterable[int]] = None,
    inner_folds: Optional[Iterable[int]] = None,
) -> Iterator[RunRef]:
    """Yield every run of ``scope`` in an experiment, in numeric order."""
    source = Source.coerce(source)
    if scope not in SCOPES:
        raise ValueError(f"Unknown scope '{scope}'; use one of {SCOPES}.")
    assessment = source.path / MODEL_ASSESSMENT
    for outer_id, outer in artifacts.numbered_directories(
        assessment, artifacts.OUTER_FOLD_PATTERN
    ):
        if not _selected(outer_id, outer_folds):
            continue
        if scope == FINAL_RUNS:
            winner = winner_config_id(source.path, outer_id)
            for run_id, run in artifacts.numbered_directories(
                outer, artifacts.FINAL_RUN_PATTERN
            ):
                yield RunRef(source.label, scope, outer_id, winner, None, run_id, run)
            continue
        selection = outer / "MODEL_SELECTION"
        for config_id, config_folder in artifacts.numbered_directories(
            selection, artifacts.CONFIG_PATTERN
        ):
            if not _selected(config_id, configs):
                continue
            for inner_id, inner in artifacts.numbered_directories(
                config_folder, artifacts.INNER_FOLD_PATTERN
            ):
                if not _selected(inner_id, inner_folds):
                    continue
                for run_id, run in artifacts.numbered_directories(
                    inner, artifacts.RUN_PATTERN
                ):
                    yield RunRef(
                        source.label, scope, outer_id, config_id, inner_id, run_id, run
                    )


def _hyperparameters(ref: RunRef, experiment: Path, cache: dict) -> dict[str, Any]:
    key = (ref.scope, ref.outer_fold, ref.config, ref.inner_fold)
    if key not in cache:
        if ref.scope == FINAL_RUNS:
            config = winner_configuration(experiment, ref.outer_fold)
        else:
            config = artifacts.analysis_configuration(ref.path.parent.parent, ref.path.parent)
        cache[key] = {
            f"{HP_PREFIX}{name}": value
            for name, value in artifacts.configuration_leaves(config).items()
            if not isinstance(value, list)
        }
    return cache[key]


def runs_table(
    source: Source | str | Path,
    scope: str = FINAL_RUNS,
    outer_folds: Optional[Iterable[int]] = None,
    configs: Optional[Iterable[int]] = None,
    inner_folds: Optional[Iterable[int]] = None,
) -> pd.DataFrame:
    """One row per run: :data:`RUN_KEYS`, ``path``, ``is_winner`` and ``hp.*`` columns.

    ``hp.<dotted.path>`` columns hold the flattened configuration of the run
    (the winning configuration for final runs). List-valued entries are
    omitted because they cannot be grouped on.
    """
    source = Source.coerce(source)
    cache: dict = {}
    winners: dict[int, Optional[int]] = {}
    rows = []
    for ref in iter_runs(source, scope, outer_folds, configs, inner_folds):
        if ref.outer_fold not in winners:
            winners[ref.outer_fold] = winner_config_id(source.path, ref.outer_fold)
        rows.append(
            {
                **dict(zip(RUN_KEYS, ref.key())),
                "path": str(ref.path),
                "is_winner": scope == FINAL_RUNS or ref.config == winners[ref.outer_fold],
                **_hyperparameters(ref, source.path, cache),
            }
        )
    return _frame(rows, RUN_KEYS + ["path", "is_winner"])



def explicit_nulls(runs: pd.DataFrame, column: str) -> pd.Series:
    """Mark the runs of ``runs_table`` whose configuration sets ``column`` to null.

    ``runs_table`` stores a null value and an absent key alike as missing; this
    rereads the configuration of each run with a missing value to tell them apart.
    """
    caches: dict = {}

    def null(row) -> bool:
        if column not in row or not pd.isna(row[column]):
            return False
        run = Path(row["path"])
        experiment = next(
            (parent.parent for parent in run.parents if parent.name == MODEL_ASSESSMENT),
            None,
        )
        if experiment is None:
            return False
        optional = lambda value: None if pd.isna(value) else int(value)
        ref = RunRef(
            row["source"], row["scope"], int(row["outer_fold"]), optional(row["config"]),
            optional(row["inner_fold"]), int(row["run"]), run,
        )
        leaves = _hyperparameters(ref, experiment, caches.setdefault(experiment, {}))
        return column in leaves and leaves[column] is None

    if runs.empty:
        return pd.Series(False, index=runs.index, dtype=bool)
    return runs.apply(null, axis=1).astype(bool)

def varying_hyperparameters(runs: pd.DataFrame) -> list[str]:
    """Return the ``hp.*`` columns that take more than one value in ``runs``."""
    names = []
    for column in runs.columns:
        if column.startswith(HP_PREFIX):
            values = runs[column].map(repr)
            if values.nunique(dropna=False) > 1:
                names.append(column)
    return names


_INTEGER_KEYS = ("outer_fold", "config", "inner_fold", "run")


def normalize_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Cast run-identity columns to nullable integers so joins on :data:`RUN_KEYS` work."""
    for column in _INTEGER_KEYS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    for column in ("source", "scope"):
        if column in frame:
            frame[column] = frame[column].astype(object)
    return frame


def _frame(rows: list[dict], columns: Sequence[str]) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(rows)
    for column in columns:
        if column not in frame:
            frame[column] = pd.Series(dtype=object)
    ordered = list(columns) + [c for c in frame.columns if c not in columns]
    return normalize_keys(frame[ordered])


def _matches(quantity: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(quantity, pattern) for pattern in patterns)


def _as_patterns(quantities: str | Sequence[str] | None) -> list[str]:
    if quantities is None:
        return ["*"]
    if isinstance(quantities, str):
        return [quantities]
    return list(quantities)


def quantity_id(item: Mapping[str, Any]) -> str:
    """Return the ``group:name`` id of one parsed history.

    Top-level histories logged under a slashed key (``width/total_width``)
    get the same id as grouped ones (``width:total_width``).
    """
    group, name = str(item["group"]), str(item["name"])
    if group == name:
        return name.replace("/", ":", 1)
    return f"{group}:{name}"


def name_split(name: str) -> Optional[str]:
    """Data split a metric name starts with (``validation_main_score`` → ``validation``), or None."""
    return next((split for split in SPLITS if name.startswith(f"{split}_")), None)


def quantity_split(quantity: str) -> Optional[str]:
    """Data split of a quantity id; None for ``hp:``, ``derived:`` and unsplit histories."""
    namespace, _, name = quantity.partition(":")
    return None if namespace in ("hp", "derived") else name_split(name)


def selection_split(splits: Iterable[Optional[str]]) -> Optional[str]:
    """Split that chooses best epochs and configurations: validation, else training."""
    available = set(splits)
    return next((split for split in SELECTION_SPLITS if split in available), None)


def check_selection(split: Optional[str], available: Iterable[Optional[str]], what: str, purpose: str) -> None:
    """Raise unless ``split`` is the one :func:`selection_split` picks from ``available``.

    Values without a split (hyperparameters, parameter counts) are allowed.
    """
    if split is None:
        return
    expected = selection_split(available)
    if split == "test":
        raise ValueError(f"{purpose} cannot use test data ('{what}'); use {expected or 'validation'} data.")
    if expected is not None and split != expected:
        raise ValueError(f"{purpose} must use {expected} data when it exists; '{what}' is {split} data.")


def _run_series(ref: RunRef) -> list[dict[str, Any]]:
    metrics_file = ref.path / artifacts.METRICS_FILENAME
    if not metrics_file.is_file():
        return []
    try:
        return artifacts.cached_metrics_file(metrics_file)
    except artifacts.READ_ERRORS:
        return []


def load_series(
    source: Source | str | Path,
    quantities: str | Sequence[str],
    scope: str = FINAL_RUNS,
    outer_folds: Optional[Iterable[int]] = None,
    configs: Optional[Iterable[int]] = None,
    inner_folds: Optional[Iterable[int]] = None,
    unit: str = "epoch",
) -> pd.DataFrame:
    """Long table of histories: :data:`RUN_KEYS` + ``quantity``, ``x``, ``value``.

    ``quantities`` are ``group:name`` ids and may use shell wildcards
    (``width:width_*``). For ``unit="epoch"``, ``x`` is the 1-based epoch; for
    ``unit="step"`` it is the recorded optimizer step.
    """
    source = Source.coerce(source)
    patterns = _as_patterns(quantities)
    frames = []
    for ref in iter_runs(source, scope, outer_folds, configs, inner_folds):
        for item in _run_series(ref):
            if item.get("unit", "epoch") != unit:
                continue
            quantity = quantity_id(item)
            if not _matches(quantity, patterns):
                continue
            values = np.asarray(
                [np.nan if value is None else value for value in item["values"]],
                dtype=float,
            )
            if unit == "step" and "x_values" in item:
                x = np.asarray(
                    [np.nan if value is None else value for value in item["x_values"]],
                    dtype=float,
                )
            else:
                x = np.arange(1, len(values) + 1, dtype=float)
            frame = pd.DataFrame({"x": x, "value": values})
            for column, value in zip(RUN_KEYS, ref.key()):
                frame[column] = value
            frame["quantity"] = quantity
            frames.append(frame)
    columns = RUN_KEYS + ["quantity", "x", "value"]
    if not frames:
        return _frame([], columns)
    return normalize_keys(pd.concat(frames, ignore_index=True)[columns])


def _endpoint_from_series(
    item: dict[str, Any],
    at: str | int,
    best: Optional[dict[str, Any]],
) -> tuple[Optional[float], Optional[int], str]:
    values = item["values"]
    if isinstance(at, int) and not isinstance(at, bool):
        index = at - 1
        if 0 <= index < len(values):
            return values[index], at, "epoch"
        return None, None, "epoch"
    if at == "best" and best is not None:
        stored = best["metrics"].get((item["group"], item["name"]))
        if stored is not None:
            epoch = best["best_epoch"]
            return stored, None if epoch is None else epoch + 1, "best_checkpoint"
        epoch = best["best_epoch"]
        if isinstance(epoch, int) and 0 <= epoch < len(values) and values[epoch] is not None:
            return values[epoch], epoch + 1, "best_epoch"
    for index in range(len(values) - 1, -1, -1):
        if values[index] is not None:
            return values[index], index + 1, "last_epoch"
    return None, None, "missing"


def _check_at(at: str | int) -> None:
    if isinstance(at, int) and not isinstance(at, bool):
        return
    if at in ("best", "last"):
        return
    if isinstance(at, str) and at.startswith(("max:", "min:")) and len(at) > 4:
        check_selection(quantity_split(at[4:]), (), at, "Choosing the reported epoch")
        return
    raise ValueError(f"'at' must be best, last, an epoch number, or max:<quantity>/min:<quantity>; got {at!r}.")


def _extremum_epoch(series: list[dict[str, Any]], at: str | int) -> tuple[Any, Optional[str]]:
    """Resolve ``at="max:<quantity>"``/``"min:..."`` to a 1-based epoch for one run.

    Returns ``(at, None)`` unchanged for other values of ``at``, and
    ``(None, origin)`` when the reference history is missing.
    """
    if not isinstance(at, str) or not at.startswith(("max:", "min:")):
        return at, None
    direction, reference = at.split(":", 1)
    histories = [item for item in series if item.get("unit", "epoch") == "epoch"]
    check_selection(
        quantity_split(reference),
        (quantity_split(quantity_id(item)) for item in histories),
        at,
        "Choosing the reported epoch",
    )
    for item in series:
        if item.get("unit", "epoch") == "epoch" and quantity_id(item) == reference:
            values = np.asarray([np.nan if v is None else v for v in item["values"]], dtype=float)
            if not np.isfinite(values).any():
                break
            target = np.nanmax(values) if direction == "max" else np.nanmin(values)
            return int(np.flatnonzero(values == target)[-1]) + 1, f"{direction}_{reference}"
    return None, f"missing_{reference}"


def _derived_value(ref: RunRef, name: str, series: list[dict]) -> tuple[Optional[float], str]:
    if name == "parameter_count":
        summary = artifacts.checkpoint_summary(ref.path)
        return (None if summary is None else summary["parameter_count"]), "best_checkpoint"
    if name == "best_epoch":
        summary = artifacts.checkpoint_summary(ref.path)
        epoch = None if summary is None else summary["best_epoch"]
        return (None if epoch is None else epoch + 1), "best_checkpoint"
    if name == "epochs":
        return float(artifacts.recorded_epoch_count(series)) or None, "metrics"
    if name == "elapsed_seconds":
        results = artifacts.run_results(ref.path) or {}
        if "elapsed_seconds" in results:
            return results["elapsed_seconds"], "run_results"
        return artifacts.logged_elapsed_seconds(ref.path), "experiment_log"
    raise ValueError(f"Unknown derived quantity 'derived:{name}'.")


def endpoint_values(
    source: Source | str | Path,
    quantities: str | Sequence[str],
    scope: str = FINAL_RUNS,
    at: str | int = "best",
    outer_folds: Optional[Iterable[int]] = None,
    configs: Optional[Iterable[int]] = None,
    inner_folds: Optional[Iterable[int]] = None,
) -> pd.DataFrame:
    """One value per run and quantity: :data:`RUN_KEYS` + ``quantity``, ``value``, ``epoch``, ``origin``.

    ``at`` selects the epoch for histories: ``"best"`` uses the value stored
    in the best checkpoint (falling back to the history at the best epoch,
    then the last recorded value), ``"last"`` the last recorded value, and an
    integer a 1-based epoch. ``"max:<quantity>"`` (or ``"min:..."``) uses the
    last epoch where that history reaches its maximum (minimum), so every
    quantity of a run is read at the same epoch. ``result:*`` and
    ``derived:*`` quantities ignore ``at``. ``hp:<dotted.name>`` reads a
    numeric hyperparameter of the run's configuration, so hyperparameters can
    be plotted or optimized like any other value. ``origin`` records where
    each value came from.
    """
    source = Source.coerce(source)
    if isinstance(at, str) and at.isdigit():
        at = int(at)
    _check_at(at)
    source = Source.coerce(source)
    patterns = _as_patterns(quantities)
    hp_patterns = [pattern for pattern in patterns if pattern.startswith("hp:")]
    hp_cache: dict = {}
    histories = not all(
        pattern.startswith(("result:", "hp:")) or pattern in STORED_DERIVED
        for pattern in patterns
    ) or (isinstance(at, str) and at.startswith(("max:", "min:")))
    rows = []
    for ref in iter_runs(source, scope, outer_folds, configs, inner_folds):
        identity = dict(zip(RUN_KEYS, ref.key()))
        series = _run_series(ref) if histories else []
        best = artifacts.checkpoint_summary(ref.path) if at == "best" and histories else None
        run_at, run_origin = _extremum_epoch(series, at)
        for item in series:
            if item.get("unit", "epoch") != "epoch":
                continue
            quantity = quantity_id(item)
            if not _matches(quantity, patterns):
                continue
            if run_origin is None:
                value, epoch, origin = _endpoint_from_series(item, run_at, best)
            elif run_at is None:
                value, epoch, origin = None, None, run_origin
            else:
                value, epoch, _ = _endpoint_from_series(item, run_at, best)
                origin = run_origin
            rows.append(
                {**identity, "quantity": quantity, "value": value, "epoch": epoch, "origin": origin}
            )
        if any(pattern.startswith("result:") or pattern == "*" for pattern in patterns):
            for key, value in (artifacts.run_results(ref.path) or {}).items():
                quantity = f"result:{key}"
                if key != "elapsed_seconds" and _matches(quantity, patterns):
                    rows.append(
                        {**identity, "quantity": quantity, "value": value, "epoch": None, "origin": "run_results"}
                    )
        for quantity in DERIVED_QUANTITIES:
            if _matches(quantity, patterns) and not (patterns == ["*"]):
                value, origin = _derived_value(ref, quantity.split(":", 1)[1], series)
                rows.append(
                    {**identity, "quantity": quantity, "value": value, "epoch": None, "origin": origin}
                )
        if hp_patterns:
            for column, value in _hyperparameters(ref, source.path, hp_cache).items():
                quantity = "hp:" + column[len(HP_PREFIX):]
                if _matches(quantity, hp_patterns) and isinstance(value, (int, float)) and not isinstance(value, bool):
                    rows.append(
                        {**identity, "quantity": quantity, "value": value, "epoch": None, "origin": "configuration"}
                    )
    frame = _frame(rows, RUN_KEYS + ["quantity", "value", "epoch", "origin"])
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    return frame


def endpoint_wide(
    source: Source | str | Path,
    quantities: Sequence[str],
    scope: str = FINAL_RUNS,
    at: str | int = "best",
    outer_folds: Optional[Iterable[int]] = None,
    with_hyperparameters: bool = True,
) -> pd.DataFrame:
    """One row per run with one column per quantity (and optionally ``hp.*``)."""
    long = endpoint_values(source, quantities, scope, at, outer_folds)
    if long.empty:
        wide = _frame([], RUN_KEYS)
    else:
        wide = (
            long.drop_duplicates(RUN_KEYS + ["quantity"])
            .set_index(RUN_KEYS + ["quantity"])["value"]
            .unstack("quantity")
            .reset_index()
        )
        wide.columns.name = None
        wide = normalize_keys(wide)
    if with_hyperparameters:
        runs = runs_table(source, scope, outer_folds)
        if not runs.empty:
            wide = merge_runs(wide, runs)
    return wide


def merge_runs(frame: pd.DataFrame, runs: pd.DataFrame, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Left-join run metadata (``hp.*``, ``path``, ``is_winner``) onto a run-keyed frame.

    ``columns`` restricts which metadata columns are attached; joining only
    the needed columns keeps long history tables small.
    """
    right = runs if columns is None else runs[RUN_KEYS + [c for c in columns if c in runs and c not in RUN_KEYS]]
    right = right.loc[:, ~right.columns.duplicated()]
    overlap = [c for c in right.columns if c in frame.columns and c not in RUN_KEYS]
    right = right.drop(columns=overlap)
    return normalize_keys(frame.copy()).merge(normalize_keys(right.copy()), on=RUN_KEYS, how="left")


def with_hyperparameters(
    frame: pd.DataFrame,
    source: Source | str | Path,
    scope: str = FINAL_RUNS,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Attach ``hp.*``, ``path`` and ``is_winner`` columns to a run-keyed frame."""
    return merge_runs(frame, runs_table(source, scope), columns)


ARTIFACT_FORMATS = ("auto", "json", "jsonl", "csv")
ARTIFACT_KEYS = ["artifact", "record"]
MAX_ARTIFACT_BYTES = 256 * 1024 * 1024


def _artifact_paths(run: Path, pattern: str) -> list[Path]:
    root = run.resolve()
    paths = []
    for path in sorted(run.glob(pattern)):
        if not path.is_file():
            continue
        try:
            path.resolve().relative_to(root)
        except ValueError:
            continue
        paths.append(path)
    return paths


def _artifact_format(path: Path, fmt: str) -> str:
    if fmt != "auto":
        return fmt
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        return "jsonl"
    if suffix in (".json", ".csv"):
        return suffix[1:]
    raise ValueError(f"Cannot tell the format of '{path.name}'; pass format='json', 'jsonl' or 'csv'.")


def _artifact_records(path: Path, fmt: str) -> list[dict[str, Any]]:
    size = path.stat().st_size
    if size > MAX_ARTIFACT_BYTES:
        raise ValueError(f"{path} is {size / 2**20:.0f} MiB; run_artifacts reads files up to {MAX_ARTIFACT_BYTES // 2**20} MiB.")
    if fmt == "csv":
        return pd.read_csv(path).to_dict("records")
    text = path.read_text(encoding="utf-8")
    if fmt == "json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return []
        items = payload if isinstance(payload, list) else [payload]
    else:
        lines = [line for line in text.splitlines() if line.strip()]
        items = []
        for number, line in enumerate(lines, start=1):
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                if number == len(lines):
                    break
                raise ValueError(f"{path}: line {number} is not valid JSON.")
    return [item if isinstance(item, dict) else {"value": item} for item in items]


def run_artifacts(
    source: Source | str | Path,
    pattern: str,
    scope: str = FINAL_RUNS,
    outer_folds: Optional[Iterable[int]] = None,
    configs: Optional[Iterable[int]] = None,
    inner_folds: Optional[Iterable[int]] = None,
    format: str = "auto",
    flatten: bool = True,
) -> pd.DataFrame:
    """Rows of a file that project code writes into every run folder.

    ``pattern`` is a glob relative to each run folder, for example
    ``"distribution_shift/trajectory.jsonl"`` or ``"probes/*.csv"``. Runs are
    selected exactly as in :func:`iter_runs`; runs without a matching file are
    skipped. JSON files give one row per list item (or one row for an
    object), JSONL one row per line, CSV one row per line. Non-object items
    become a ``value`` column; with ``flatten``, nested objects become dotted
    columns (``{"a": {"b": 1}}`` gives ``a.b``) while lists stay as values.

    Columns are :data:`RUN_KEYS`, ``artifact`` (the file's path inside the run
    folder), ``record`` (0-based position in the file), then the file's
    fields; a field that clashes with one of these names gets an
    ``artifact.`` prefix. A truncated last JSONL line, as left by a run that
    is still writing, is ignored, and so is a JSON file that does not parse
    yet. Files are only read; paths that leave the run folder (``..``,
    absolute patterns, symbolic links pointing elsewhere) are refused.
    """
    if format not in ARTIFACT_FORMATS:
        raise ValueError(f"Unknown artifact format '{format}'; use one of {ARTIFACT_FORMATS}.")
    if not pattern or Path(pattern).is_absolute() or ".." in Path(pattern).parts:
        raise ValueError(f"Artifact pattern '{pattern}' must be relative to the run folder and must not contain '..'.")
    source = Source.coerce(source)
    reserved = set(RUN_KEYS) | set(ARTIFACT_KEYS)
    rows: list[dict[str, Any]] = []
    for ref in iter_runs(source, scope, outer_folds, configs, inner_folds):
        for path in _artifact_paths(ref.path, pattern):
            records = _artifact_records(path, _artifact_format(path, format))
            if flatten and records:
                records = pd.json_normalize(records, max_level=None).to_dict("records")
            keys = dict(zip(RUN_KEYS, ref.key()), artifact=path.relative_to(ref.path).as_posix())
            for index, record in enumerate(records):
                fields = {(f"artifact.{name}" if name in reserved else name): value for name, value in record.items()}
                rows.append({**keys, "record": index, **fields})
    return _frame(rows, RUN_KEYS + ARTIFACT_KEYS)


def _parse_result_key(key: str) -> Optional[tuple[str, str, str]]:
    for statistic in ("avg", "std", "ci"):
        prefix = f"{statistic}_"
        if key.startswith(prefix):
            remainder = key[len(prefix):]
            for split in ("training", "validation", "test"):
                if remainder.startswith(f"{split}_"):
                    return statistic, split, remainder[len(split) + 1:]
    return None


def configuration_results(
    source: Source | str | Path, outer_folds: Optional[Iterable[int]] = None
) -> pd.DataFrame:
    """One row per (outer fold, configuration) from ``config_results.json``.

    Columns: ``source``, ``outer_fold``, ``config``, ``is_winner``, ``hp.*`` and
    each stored statistic as ``<avg|std|ci>_<split>_<metric>`` (e.g.
    ``avg_validation_main_score``).
    """
    source = Source.coerce(source)
    rows = []
    for outer_id in outer_folds_or_all(source.path, outer_folds):
        selection = source.path / MODEL_ASSESSMENT / f"OUTER_FOLD_{outer_id}" / "MODEL_SELECTION"
        winner = winner_config_id(source.path, outer_id)
        for config_id, config_folder in artifacts.numbered_directories(
            selection, artifacts.CONFIG_PATTERN
        ):
            payload = artifacts.read_json(config_folder / "config_results.json")
            if not isinstance(payload, dict):
                continue
            row = {
                "source": source.label,
                "outer_fold": outer_id,
                "config": config_id,
                "is_winner": config_id == winner,
            }
            row.update(
                {
                    f"{HP_PREFIX}{name}": value
                    for name, value in artifacts.configuration_leaves(payload.get("config", {})).items()
                    if not isinstance(value, list)
                }
            )
            for key, value in payload.items():
                if _parse_result_key(key) is not None and isinstance(value, (int, float)):
                    row[key] = float(value)
            rows.append(row)
    return _frame(rows, ["source", "outer_fold", "config", "is_winner"])


def outer_folds_or_all(experiment: Path, selected: Optional[Iterable[int]]) -> list[int]:
    folds = list_outer_folds(experiment)
    return folds if selected is None else [fold for fold in folds if fold in set(selected)]


def assessment_results(source: Source | str | Path) -> pd.DataFrame:
    """Long table from ``assessment_results.json``: ``source``, ``split``, ``metric``, ``avg``, ``std``, ``ci``."""
    source = Source.coerce(source)
    payload = artifacts.read_json(source.path / MODEL_ASSESSMENT / "assessment_results.json")
    records: dict[tuple[str, str], dict[str, Any]] = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            parsed = _parse_result_key(key)
            if parsed is None or not isinstance(value, (int, float)):
                continue
            statistic, split, metric = parsed
            record = records.setdefault(
                (split, metric), {"source": source.label, "split": split, "metric": metric}
            )
            record[statistic] = float(value)
    return _frame(list(records.values()), ["source", "split", "metric", "avg", "std", "ci"])


def outer_fold_results(source: Source | str | Path) -> pd.DataFrame:
    """Long table from each ``outer_results.json``: ``source``, ``outer_fold``, ``split``, ``metric``, ``avg``, ``std``, ``ci``."""
    source = Source.coerce(source)
    rows = []
    for outer_id in list_outer_folds(source.path):
        payload = artifacts.read_json(
            source.path / MODEL_ASSESSMENT / f"OUTER_FOLD_{outer_id}" / "outer_results.json"
        )
        if not isinstance(payload, dict):
            continue
        for split, key in (("training", "outer_train"), ("validation", "outer_validation"), ("test", "outer_test")):
            values = payload.get(key)
            if not isinstance(values, dict):
                continue
            for name, value in values.items():
                if name.endswith("_std") or name.endswith("_ci") or not isinstance(value, (int, float)):
                    continue
                rows.append(
                    {
                        "source": source.label,
                        "outer_fold": outer_id,
                        "split": split,
                        "metric": name,
                        "avg": float(value),
                        "std": values.get(f"{name}_std"),
                        "ci": values.get(f"{name}_ci"),
                    }
                )
    return _frame(rows, ["source", "outer_fold", "split", "metric", "avg", "std", "ci"])


def list_quantities(
    source: Source | str | Path, scope: str = FINAL_RUNS, max_runs: int = 3
) -> list[str]:
    """Return the quantity ids available in the first runs of ``scope``."""
    found: dict[str, None] = {}
    for count, ref in enumerate(iter_runs(source, scope)):
        if count >= max_runs:
            break
        for item in _run_series(ref):
            if item.get("unit", "epoch") == "epoch":
                found[quantity_id(item)] = None
        for key in artifacts.run_results(ref.path) or {}:
            if key != "elapsed_seconds":
                found[f"result:{key}"] = None
    for quantity in DERIVED_QUANTITIES:
        found[quantity] = None
    return list(found)


def collect(function, sources: Iterable[Source | str | Path | tuple], **kwargs) -> pd.DataFrame:
    """Call an extractor on several experiments and concatenate the results.

    Each source is passed as the extractor's first argument, so its label
    ends up in the ``source`` column.
    """
    frames = [function(Source.coerce(source), **kwargs) for source in sources]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return function(Source("", Path("/nonexistent")), **kwargs).iloc[0:0]
    return pd.concat(frames, ignore_index=True)


def coerce_sources(sources: Iterable[Source | Mapping | tuple | str | Path]) -> list[Source]:
    """Normalize ``{"label", "path"}`` mappings, tuples and paths to :class:`Source`."""
    output = []
    for item in sources:
        if isinstance(item, Mapping):
            output.append(Source(str(item.get("label") or Path(item["path"]).name), Path(item["path"])))
        else:
            output.append(Source.coerce(item))
    return output
