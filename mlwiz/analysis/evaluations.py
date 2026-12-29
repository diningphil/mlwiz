"""Run evaluators on trained runs, and read the rows they returned.

:func:`evaluate` runs what is missing and stores the rows of every run in the
workspace at once, so an interrupted evaluation resumes and a new run only
costs itself. :func:`read` and :func:`status` never start any work.

The rows of a run are out of date when the plugin file or a file that the
evaluator read (the checkpoint, the results, the configuration) changed.
"""

from __future__ import annotations

import json
import logging
import threading
import traceback
from typing import Any, Iterable

import pandas as pd
from pandas.api.types import is_numeric_dtype

from mlwiz.analysis import artifacts, extract, plugins
from mlwiz.analysis.extract import RunRef, Source
from mlwiz.analysis.plugins import Evaluator
from mlwiz.analysis.progress import EVALUATING, Report, silent

_LOG = logging.getLogger(__name__)
# Models are evaluated one at a time, whoever asks for them.
_LOCK = threading.Lock()


class NothingEvaluated(LookupError):
    """No selected run has rows, for example because none is trained yet."""


def _key(evaluator: Evaluator, ref: RunRef) -> str:
    """Identity of the stored rows; other settings of the evaluator give other rows."""
    return json.dumps(["evaluation", evaluator.name, evaluator.by, evaluator.checkpoint, str(ref.path)])


def _is_current(metadata: dict[str, Any]) -> bool:
    return not artifacts.changed_paths(metadata["reads"])


def evaluate(
    name: str, sources: Iterable[Source], workspace, refresh: bool = False, report: Report = silent
) -> None:
    """Evaluate the runs that have no rows yet and, with ``refresh``, those whose rows are out of date.

    A run that was not finished the last time is tried again when its files changed.
    """
    evaluator = plugins.get_evaluator(name)

    def is_pending(ref: RunRef) -> bool:
        metadata = workspace.read_data_info(_key(evaluator, ref))
        if metadata is None:
            return True
        unfinished = bool(metadata["warnings"])
        return (refresh or unfinished) and not _is_current(metadata)

    pending = [
        (source, ref)
        for source in sources
        for ref in extract.iter_runs(source, evaluator.scope)
        if is_pending(ref)
    ]
    providers: dict[Source, dict] = {}  # runs of one experiment share their data
    for index, (source, ref) in enumerate(pending):
        report(EVALUATING, f"{evaluator.title} · {source.label}, run {index + 1} of {len(pending)}", index, len(pending))
        with _LOCK:
            if is_pending(ref):  # another job may have evaluated it while this one waited
                _store(evaluator, source, ref, workspace, providers.setdefault(source, {}))


def _store(evaluator: Evaluator, source: Source, ref: RunRef, workspace, providers: dict) -> None:
    """Evaluate one run and store its rows; a run that is not trained yet has none, and a warning."""
    import torch

    from mlwiz.analysis.checkpoints import LoadedRun, UnfinishedRun, checkpoint_path

    run = LoadedRun(
        ref,
        source.path,
        checkpoint_path(ref, evaluator.checkpoint),
        evaluator.device,
        prepare=evaluator.prepare,
        _providers=providers,
    )
    warnings = []
    with artifacts.tracked_reads() as reads, torch.no_grad():
        try:
            value = evaluator.function(run)
        except UnfinishedRun as error:
            frame = pd.DataFrame()
            warnings.append(f"Skipped a run that is not finished: {error}")
        except Exception as error:
            _LOG.exception("%s failed on %s", evaluator.name, ref.path)
            line = traceback.extract_tb(error.__traceback__)[-1]
            raise ValueError(
                f"{evaluator.name} failed on {ref.path}: {type(error).__name__}: {error} "
                f"({line.filename}, line {line.lineno}; the full traceback is in the dashboard log)."
            ) from error
        else:
            frame = _table(evaluator, value)
    reads.add(str(evaluator.file))
    workspace.write_data(
        _key(evaluator, ref),
        frame,
        {"definition": evaluator.name, "warnings": warnings, "reads": artifacts.signatures(reads)},
    )


def _table(evaluator: Evaluator, value: Any) -> pd.DataFrame:
    """The returned rows as a table: the ``by`` columns, and every other column as numbers."""
    from mlwiz.analysis.inputs import RESERVED_COLUMNS

    name, by = evaluator.name, list(evaluator.by)
    if not by and not isinstance(value, dict):
        raise ValueError(f"{name} must return a dictionary of numbers; to return several rows, name in by=[...] the columns that tell them apart.")
    frame = pd.DataFrame(value if by else [value])
    if frame.empty:
        return pd.DataFrame()
    missing = [column for column in by if column not in frame]
    if missing:
        raise ValueError(f"{name} did not return the column(s) {missing}, which are named in by=.")
    taken = sorted((set(frame) & {*extract.RUN_KEYS, "quantity", "value"}) | (set(by) & RESERVED_COLUMNS))
    if taken:
        raise ValueError(f"{name}: rename the column(s) {taken}; MLWiz uses these names itself.")
    if frame[by].isna().any(axis=None):
        raise ValueError(f"{name}: the columns {by} say what a row is, so they cannot have missing values.")
    if by and frame.duplicated(by).any():
        raise ValueError(f"{name} returned several rows with the same {by}; average them, or name in by=[...] the column that tells them apart.")
    for column in frame.columns.difference(by, sort=False):
        try:
            frame[column] = frame[column].map(float, na_action="ignore").astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name}: the column '{column}' is not numeric. If it says what a row is, add it to by=[...].") from error
    return frame


def status(name: str, sources: Iterable[Source], workspace) -> tuple[list[str], bool]:
    """Warnings about the stored rows, and whether those of a run are missing or out of date."""
    evaluator = plugins.get_evaluator(name)
    stored = [
        workspace.read_data_info(_key(evaluator, ref))
        for source in sources
        for ref in extract.iter_runs(source, evaluator.scope)
    ]
    warnings = [message for metadata in stored if metadata for message in metadata["warnings"]]
    return warnings, any(metadata is None or not _is_current(metadata) for metadata in stored)


def read(name: str, sources: Iterable[Source], workspace) -> pd.DataFrame:
    """Stored rows of the runs of ``sources``, with the columns that identify each run."""
    evaluator = plugins.get_evaluator(name)
    tables, runs = [], []
    for source in sources:
        for ref in extract.iter_runs(source, evaluator.scope):
            stored = workspace.read_data(_key(evaluator, ref))
            if stored is not None and not stored[0].empty:
                tables.append(stored[0])
                runs += [ref.key()] * len(stored[0])
    if not tables:
        labels = ", ".join(source.label for source in sources) or "the selected data"
        raise NothingEvaluated(f"{evaluator.title}: {labels} has no finished runs to evaluate.")
    keys = extract.normalize_keys(pd.DataFrame(runs, columns=extract.RUN_KEYS))
    return pd.concat([keys, pd.concat(tables, ignore_index=True)], axis=1)


def measurements(name: str, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The rows as one measurement per line, with the schema that the built-in plots read."""
    by = list(plugins.get_evaluator(name).by)
    settings = extract.RUN_KEYS + by
    quantities = [column for column in frame if column not in settings]
    numeric = [column for column in by if is_numeric_dtype(frame[column])]
    schema = {
        "version": 1,
        "kind": "observations",
        "coordinates": {column: {"type": "number"} for column in numeric},
        "groups": {column: {"type": "string"} for column in by if column not in numeric},
        "quantities": {column: {} for column in quantities},
    }
    return frame.melt(settings, quantities, var_name="quantity").dropna(subset=["value"]), schema
