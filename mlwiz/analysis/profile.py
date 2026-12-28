"""What MLWiz recorded about an experiment, besides its runs' measurements.

An experiment's dataset, data splits, data loader, model and evaluation
protocol are read from the files MLWiz writes: the launch manifest, the data
splits file, the run manifests and the selected configurations. Each property
keeps the file it comes from.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from mlwiz.analysis import artifacts, extract

CATEGORIES = ("Dataset", "Data splits", "Data loader", "Model", "Protocol")
NULL_TEXT = "none"


@dataclass(frozen=True)
class Property:
    """A fact that MLWiz recorded about an experiment, and the file it comes from."""

    id: str
    category: str
    label: str
    value: Any
    origin: str


_SPLITS_CACHE: dict = {}


def _short(name: Any) -> Any:
    return name.rsplit(".", 1)[-1] if isinstance(name, str) else name


def _configuration(experiment: Path) -> dict[str, Any]:
    """Leaves of the configuration selected for the final runs (first outer fold)."""
    for outer in extract.list_outer_folds(experiment):
        config = extract.winner_configuration(experiment, outer)
        if config:
            return artifacts.configuration_leaves(config)
    for path in sorted(
        (Path(experiment) / extract.MODEL_ASSESSMENT).glob(
            "OUTER_FOLD_*/MODEL_SELECTION/config_*/config_results.json"
        )
    ):
        payload = artifacts.read_json(path)
        if isinstance(payload, dict) and isinstance(payload.get("config"), dict):
            return artifacts.configuration_leaves(payload["config"])
    return {}


def _model_manifest(experiment: Path) -> dict[str, Any]:
    assessment = Path(experiment) / extract.MODEL_ASSESSMENT
    for pattern in (
        "OUTER_FOLD_*/final_run*/model_manifest.json",
        "OUTER_FOLD_*/MODEL_SELECTION/config_*/INNER_FOLD_*/run_*/model_manifest.json",
    ):
        for path in sorted(assessment.glob(pattern)):
            payload = artifacts.read_json(path)
            if isinstance(payload, dict):
                return payload
    return {}


def _splits(path: str) -> Optional[dict]:
    from mlwiz.util import dill_load

    try:
        stamp = os.stat(path).st_mtime_ns
    except OSError:
        return None
    key = (path, stamp)
    if key not in _SPLITS_CACHE:
        if len(_SPLITS_CACHE) > 32:
            _SPLITS_CACHE.clear()
        payload = dill_load(path)
        _SPLITS_CACHE[key] = payload if isinstance(payload, dict) else None
    return _SPLITS_CACHE[key]


def _size(indices: Any) -> int:
    return 0 if indices is None else len(indices)


def _span(values: list[int]) -> Any:
    values = sorted(set(values))
    if not values:
        return None
    return values[0] if len(values) == 1 else f"{values[0]}–{values[-1]}"


def _dimension(value: Any) -> Any:
    if isinstance(value, list):
        return " × ".join(str(item) for item in value)
    return value


def experiment_profile(
    experiment: Path, splits_roots: Iterable[Path] = ()
) -> dict[str, Property]:
    """Properties of one experiment keyed by id, e.g. ``dataset.samples``."""
    from mlwiz.analysis.context import data_splits_file, experiment_manifest

    experiment = Path(experiment)
    output: dict[str, Property] = {}

    def add(id, category, label, value, origin):
        if value is not None:
            output[id] = Property(id, category, label, value, origin)

    config = _configuration(experiment)
    manifest = _model_manifest(experiment)
    launch = experiment_manifest(experiment)
    origin_config = "selected configuration"
    origin_model = "model_manifest.json"
    origin_launch = "experiment_manifest.json"

    add("dataset.name", "Dataset", "Dataset", _short(config.get("dataset_class")), origin_config)
    add("dataset.class", "Dataset", "Dataset class", config.get("dataset_class"), origin_config)
    add("dataset.input_features", "Dataset", "Input features",
        _dimension(manifest.get("dim_input_features")), origin_model)
    add("dataset.target_dim", "Dataset", "Target dimension (classes)",
        _dimension(manifest.get("dim_target")), origin_model)
    add("dataset.storage_folder", "Dataset", "Storage folder", config.get("storage_folder"), origin_config)
    add("dataset.getter", "Dataset", "Dataset getter", _short(config.get("dataset_getter")), origin_config)

    info = data_splits_file(experiment, splits_roots)
    splits = _splits(info["file"]) if info.get("file") else None
    if splits:
        origin = Path(info["file"]).name
        folds = splits.get("outer_folds") or []
        if folds:
            add("dataset.samples", "Dataset", "Samples", int(np.unique(np.concatenate([
                np.asarray(folds[0].get(name), dtype=np.int64).ravel()
                for name in ("train", "val", "test") if _size(folds[0].get(name))
            ])).size), origin)
        add("splits.file", "Data splits", "Splits file", origin, origin)
        add("splits.splitter", "Data splits", "Splitter", _short(splits.get("splitter_class")), origin)
        arguments = splits.get("splitter_args") or {}
        for name, label in (
            ("n_outer_folds", "Outer folds"),
            ("n_inner_folds", "Inner folds"),
            ("seed", "Seed"),
            ("stratify", "Stratified"),
            ("shuffle", "Shuffled"),
            ("test_ratio", "Test ratio (hold-out)"),
            ("outer_val_ratio", "Outer validation ratio"),
            ("inner_val_ratio", "Inner validation ratio"),
        ):
            add("splits." + name, "Data splits", label, arguments.get(name), origin)
        for name, label in (("train", "Training samples"), ("val", "Validation samples"), ("test", "Test samples")):
            sizes = [_size(fold.get(name)) for fold in folds if _size(fold.get(name))]
            add(f"splits.{name}_samples", "Data splits", label + " (outer folds)", _span(sizes), origin)

    add("loader.class", "Data loader", "Data loader", _short(config.get("data_loader")), origin_config)
    add("loader.batch_size", "Data loader", "Batch size", config.get("batch_size"), origin_config)
    add("loader.shuffle", "Data loader", "Shuffle", config.get("shuffle"), origin_config)
    for key in sorted(config):
        if key.startswith("data_loader_args."):
            name = key.removeprefix("data_loader_args.")
            add("loader." + name, "Data loader", name.replace("_", " ").capitalize(), config[key], origin_config)

    add("model.class", "Model", "Model", _short(manifest.get("model") or config.get("model")),
        origin_model if manifest.get("model") else origin_config)
    add("model.engine", "Model", "Training engine", _short(config.get("engine")), origin_config)

    assessment = experiment / extract.MODEL_ASSESSMENT
    counted = "result folders"

    def count(pattern):
        found = {path.name for path in assessment.glob(pattern) if path.is_dir()}
        return len(found) or None

    def protocol(id, label, key, pattern):
        recorded = launch.get(key)
        add(id, "Protocol", label, recorded if recorded is not None else count(pattern),
            origin_launch if recorded is not None else counted)

    add("protocol.configurations", "Protocol", "Configurations tried",
        count("OUTER_FOLD_*/MODEL_SELECTION/config_*"), counted)
    protocol("protocol.outer_folds", "Outer folds", "outer_folds", "OUTER_FOLD_*")
    protocol("protocol.inner_folds", "Inner folds", "inner_folds",
             "OUTER_FOLD_1/MODEL_SELECTION/config_1/INNER_FOLD_*")
    protocol("protocol.selection_runs", "Runs per configuration", "model_selection_training_runs",
             "OUTER_FOLD_1/MODEL_SELECTION/config_1/INNER_FOLD_1/run_*")
    protocol("protocol.final_runs", "Final runs per outer fold", "risk_assessment_training_runs",
             "OUTER_FOLD_1/final_run*")
    return output


def text(value: Any) -> str:
    """Text shown for the value of a property."""
    if value is None:
        return NULL_TEXT
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def catalog(experiments: Iterable[Path], splits_roots: Iterable[Path] = ()) -> list[dict[str, Any]]:
    """Properties available for ``experiments`` in category order, with example values."""
    found: dict[str, dict[str, Any]] = {}
    for experiment in experiments:
        for item in experiment_profile(experiment, splits_roots).values():
            entry = found.setdefault(
                item.id,
                {"id": item.id, "category": item.category, "label": item.label, "values": [], "origin": item.origin},
            )
            if text(item.value) not in entry["values"]:
                entry["values"].append(text(item.value))
    order = {name: index for index, name in enumerate(CATEGORIES)}
    return sorted(found.values(), key=lambda item: order.get(item["category"], len(order)))
