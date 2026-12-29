"""Rebuild trained models and their data for checkpoint re-evaluation.

Evaluators (:func:`mlwiz.analysis.plugins.evaluator`) receive a
:class:`LoadedRun`. It imports the model, dataset and data-provider classes
named in the run's configuration, so it runs project code. The dashboard only
imports this module to run an evaluator of a plugin that you loaded.

A run's configuration holds everything needed to rebuild it: the model class
and hyperparameters, and the dataset, data provider and loader settings that
MLWiz copies into every configuration. :func:`load_run` reads it from the
run's ``model_manifest.json`` (falling back to the selected or completed
configuration), builds the model with the recorded input and target
dimensions, loads ``best_checkpoint.pth`` or ``last_checkpoint.pth`` and
returns a :class:`LoadedRun` whose :meth:`~LoadedRun.loaders` give the data
of that run's fold::

    run = checkpoints.load_run(ref, experiment)
    for batch in run.loaders()["test"]:
        output = run.model(batch[0])
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from mlwiz.analysis import artifacts, extract
from mlwiz.analysis.extract import RunRef, Source
from mlwiz.static import (
    BEST_CHECKPOINT_FILENAME,
    BEST_EPOCH,
    DATA_LOADER,
    DATA_LOADER_ARGS,
    DATASET_CLASS,
    DATASET_GETTER,
    DEVICE,
    EPOCH,
    EXPERIMENT_MANIFEST_FILENAME,
    LAST_CHECKPOINT_FILENAME,
    MODEL_ASSESSMENT,
    MODEL_MANIFEST_FILENAME,
    MODEL_STATE,
    STORAGE_FOLDER,
)

CHECKPOINTS = {"best": BEST_CHECKPOINT_FILENAME, "last": LAST_CHECKPOINT_FILENAME}
_FOLDS_IN_NAME = re.compile(r"_outer(\d+)_inner(\d+)\.splits$")


class UnfinishedRun(FileNotFoundError):
    """The run has not written the file that is needed yet."""


def checkpoint_path(ref: RunRef, checkpoint: str) -> Path:
    """File of the ``best`` or ``last`` checkpoint of a run.

    Without early stopping there is no best checkpoint, and MLWiz scores the
    model of the last epoch: that is the best one of a finished run.
    """
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"checkpoint must be one of {sorted(CHECKPOINTS)}.")
    path = ref.path / CHECKPOINTS[checkpoint]
    if not path.is_file() and artifacts.run_results(ref.path) is not None:
        return ref.path / LAST_CHECKPOINT_FILENAME
    return path


def run_configuration(ref: RunRef, experiment: Path) -> dict[str, Any]:
    """The configuration a run was trained with (model, hyperparameters and data settings)."""
    manifest = artifacts.read_json(ref.path / MODEL_MANIFEST_FILENAME)
    if isinstance(manifest, dict) and isinstance(manifest.get("config"), dict):
        return manifest["config"]
    if ref.scope == extract.FINAL_RUNS:
        config = extract.winner_configuration(experiment, ref.outer_fold)
    else:
        config = artifacts.analysis_configuration(ref.path.parent.parent, ref.path.parent)
    if not config:
        raise UnfinishedRun(f"No configuration recorded for {ref.path} (model_manifest.json, winner_config.json or config_results.json).")
    return config


def fold_counts(experiment: Path, splits_file: Optional[Path] = None) -> tuple[int, int]:
    """Outer and inner fold counts: from the launch manifest, the splits file name, or the folders."""
    manifest = artifacts.read_json(Path(experiment) / MODEL_ASSESSMENT / EXPERIMENT_MANIFEST_FILENAME)
    if isinstance(manifest, dict) and isinstance(manifest.get("outer_folds"), int) and isinstance(manifest.get("inner_folds"), int):
        return manifest["outer_folds"], manifest["inner_folds"]
    match = _FOLDS_IN_NAME.search(str(splits_file or ""))
    if match:
        return int(match[1]), int(match[2])
    outer = extract.list_outer_folds(Path(experiment))
    first = Path(experiment) / MODEL_ASSESSMENT / f"OUTER_FOLD_{outer[0]}" / "MODEL_SELECTION" if outer else None
    configs = artifacts.numbered_directories(first, artifacts.CONFIG_PATTERN) if first else []
    inner = artifacts.numbered_directories(configs[0][1], artifacts.INNER_FOLD_PATTERN) if configs else []
    return len(outer), max(len(inner), 1)


def _resolve(path: str | Path, roots: Iterable[Path], what: str) -> Path:
    path = Path(path)
    if path.is_absolute():
        if path.exists():
            return path
        raise FileNotFoundError(f"The {what} {path} does not exist.")
    candidates = [Path.cwd() / path] + [Path(root) / path for root in roots]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"The {what} '{path}' is relative to where the experiment was launched; not found in: {tried}. Pass data_root= the launch folder.")


def _as_tuple(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


@dataclass
class LoadedRun:
    """A trained run: its model in evaluation mode, its results and the data of its fold.

    Everything is loaded when it is first used.
    """

    ref: RunRef
    experiment: Path
    checkpoint: Path
    device: str = "cpu"
    splits_file: Optional[Path] = None
    data_root: Optional[Path] = None
    prepare: Optional[Callable[[Any, dict], None]] = None
    _providers: dict = field(default_factory=dict, repr=False)

    @cached_property
    def config(self) -> dict[str, Any]:
        """The configuration of the run, on :attr:`device`."""
        return {**copy.deepcopy(run_configuration(self.ref, self.experiment)), DEVICE: self.device}

    @cached_property
    def results(self) -> dict[str, float]:
        """Final metrics of the run, such as ``test_main_score`` (see :func:`~mlwiz.analysis.artifacts.run_results`)."""
        results = artifacts.run_results(self.ref.path)
        if results is None:
            raise UnfinishedRun(f"{self.ref.path} has no results yet.")
        return results

    @cached_property
    def _payload(self) -> dict[str, Any]:
        import torch

        artifacts.track(self.checkpoint)
        if not self.checkpoint.is_file():
            raise UnfinishedRun(f"{self.checkpoint} does not exist; was the run trained with checkpoint: true?")
        return torch.load(self.checkpoint, map_location="cpu", weights_only=True)

    @property
    def epoch(self) -> Optional[int]:
        """Epoch of the checkpoint, from 1."""
        epoch = self._payload.get(EPOCH, self._payload.get(BEST_EPOCH))
        return None if epoch is None else int(epoch) + 1

    @cached_property
    def model(self) -> Any:
        """The model with the weights of the checkpoint."""
        from mlwiz.evaluation.config import Config
        from mlwiz.util import s2c

        state = self._payload[MODEL_STATE]
        dim_input, dim_target = self._dimensions()
        model = s2c(self.config["model"])(dim_input_features=dim_input, dim_target=dim_target, config=Config(self.config))
        model.to(self.device)
        if self.prepare is not None:
            self.prepare(model, self.config)
        model.load_state_dict({name: tensor.to(self.device) for name, tensor in state.items()})
        return model.eval()

    def _dimensions(self) -> tuple[Any, Any]:
        """Input and target dimensions, from the manifest or, for older runs, from the data."""
        manifest = artifacts.read_json(self.ref.path / MODEL_MANIFEST_FILENAME) or {}
        if "dim_input_features" in manifest and "dim_target" in manifest:
            return _as_tuple(manifest["dim_input_features"]), _as_tuple(manifest["dim_target"])
        provider = self.data_provider()
        self.loaders(batch_size=1)
        return provider.get_dim_input_features(), provider.get_dim_target()

    def data_provider(self):
        """The run's :class:`~mlwiz.data.provider.DataProvider`, set to its outer (and inner) fold."""
        settings = tuple(repr(self.config.get(key)) for key in (STORAGE_FOLDER, DATASET_CLASS, DATASET_GETTER, DATA_LOADER, DATA_LOADER_ARGS))
        fold = (self.ref.outer_fold, self.ref.inner_fold, settings)
        if fold not in self._providers:
            self._providers[fold] = build_data_provider(self.config, self.experiment, self.ref, self.splits_file, self.data_root)
        return self._providers[fold]

    def loaders(self, batch_size: Optional[int] = None, shuffle: bool = False) -> dict[str, Any]:
        """Data loaders of the run's fold, in a fixed order unless ``shuffle``.

        Final runs give ``training``, ``validation`` and ``test`` (the outer
        split); model-selection runs give ``training`` and ``validation`` of
        their inner fold.
        """
        provider = self.data_provider()
        options = {"batch_size": int(batch_size or self.config.get("batch_size", 1)), "shuffle": shuffle}
        if self.ref.scope == extract.FINAL_RUNS:
            return {
                "training": provider.get_outer_train(**options),
                "validation": provider.get_outer_val(**options),
                "test": provider.get_outer_test(**options),
            }
        return {"training": provider.get_inner_train(**options), "validation": provider.get_inner_val(**options)}

    def keys(self) -> dict[str, Any]:
        """The columns that identify the run (:data:`mlwiz.analysis.extract.RUN_KEYS`)."""
        return dict(zip(extract.RUN_KEYS, self.ref.key()))


def build_data_provider(
    config: dict[str, Any],
    experiment: Path,
    ref: RunRef,
    splits_file: Optional[Path] = None,
    data_root: Optional[Path] = None,
):
    """Instantiate the configuration's data provider for the fold of ``ref``."""
    from mlwiz.util import s2c

    roots = [Path(data_root)] if data_root else []
    if splits_file is None:
        from mlwiz.analysis.context import data_splits_file

        info = data_splits_file(experiment)
        if info["file"] is None:
            raise LookupError(f"Cannot determine the data splits file of {experiment}; pass splits_file=.")
        splits_file = Path(info["file"])
    splits_file = _resolve(splits_file, roots, "data splits file")
    storage = _resolve(config[STORAGE_FOLDER], roots, "storage folder")
    outer_folds, inner_folds = fold_counts(experiment, splits_file)
    loader = config.get(DATA_LOADER)
    loader_class = loader["class_name"] if isinstance(loader, dict) else loader
    loader_args = (loader.get("args") if isinstance(loader, dict) else None) or config.get(DATA_LOADER_ARGS) or {}
    provider = s2c(config[DATASET_GETTER])(
        str(storage),
        str(splits_file),
        s2c(config[DATASET_CLASS]),
        s2c(loader_class),
        dict(loader_args),
        outer_folds,
        inner_folds,
    )
    provider.set_outer_k(ref.outer_fold - 1)
    provider.set_inner_k(None if ref.inner_fold is None else ref.inner_fold - 1)
    provider.set_exp_seed(0)
    return provider


def configured_optimizer(model: Any, config: dict[str, Any]):
    """The MLWiz optimizer that ``config`` declares, built on ``model``'s parameters.

    For models that need an optimizer attached before their state can be
    restored, for example models that grow or prune parameters; use it in a
    ``prepare`` hook. The optimizer is never stepped.
    """
    from mlwiz.util import return_class_and_args

    optimizer_class, optimizer_args = return_class_and_args(config, "optimizer")
    if optimizer_class is None:
        raise KeyError("The run configuration declares no optimizer.")
    return optimizer_class(model, **optimizer_args)


def load_run(
    ref: RunRef,
    experiment: Path,
    checkpoint: str = "best",
    device: str = "cpu",
    splits_file: Optional[Path] = None,
    data_root: Optional[Path] = None,
    providers: Optional[dict] = None,
    prepare: Optional[Callable[[Any, dict], None]] = None,
) -> LoadedRun:
    """Rebuild the model of one run and load its ``best`` or ``last`` checkpoint.

    The model is built from the class and input/target dimensions recorded in
    the run's ``model_manifest.json``; for runs without them, the data
    provider is built first to read the dimensions. ``data_root`` is the
    folder the experiment was launched from, used to resolve relative
    storage and splits paths. Runs given the same ``providers`` dictionary
    share data providers per fold. ``prepare(model, config)`` runs after the
    model is built and moved to ``device`` and before the checkpoint is
    loaded, for project-specific setup that the training code normally does
    (see :func:`configured_optimizer`).
    """
    run = LoadedRun(
        ref, Path(experiment), checkpoint_path(ref, checkpoint), device, splits_file, data_root, prepare,
        {} if providers is None else providers,
    )
    run.model  # noqa: B018 - load it now, so that a missing file is reported here
    return run


def iter_loaded_runs(
    ctx,
    source: Source,
    scope: str = extract.FINAL_RUNS,
    checkpoint: str = "best",
    device: str = "cpu",
    outer_folds: Optional[Iterable[int]] = None,
    configs: Optional[Iterable[int]] = None,
    data_root: Optional[Path] = None,
    prepare: Optional[Callable[[Any, dict], None]] = None,
) -> Iterator[LoadedRun]:
    """Yield every run of ``source`` with its model loaded, selected as in :func:`~mlwiz.analysis.extract.iter_runs`.

    Runs without the requested checkpoint are skipped with a warning on
    ``ctx``. Runs of the same fold share one data provider, so the dataset is
    loaded once per fold.
    """
    splits_file = None
    try:
        splits_file = ctx.splits_file(source)
    except LookupError as error:
        ctx.warn(str(error))
    providers: dict[tuple, Any] = {}
    for ref in extract.iter_runs(source, scope, outer_folds, configs):
        if not checkpoint_path(ref, checkpoint).is_file():
            ctx.warn(f"No {checkpoint} checkpoint in {ref.path}; skipped.")
            continue
        yield load_run(ref, source.path, checkpoint, device, splits_file, data_root, providers, prepare)
