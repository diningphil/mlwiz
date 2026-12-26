"""A run stopped at any moment must resume exactly from its last save."""

import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import mlwiz.training.engine as engine_module
from mlwiz.exceptions import TerminationRequested
from mlwiz.static import (
    ATOMIC_SAVE_EXTENSION,
    BEST_CHECKPOINT_FILENAME,
    BEST_EPOCH,
    EPOCH,
    LAST_CHECKPOINT_FILENAME,
    LOSSES,
    METRICS_FILENAME,
    MODEL_STATE,
)
from mlwiz.training.callback.early_stopping import PatienceEarlyStopper
from mlwiz.training.callback.engine_callback import EngineCallback
from mlwiz.training.callback.metric import MeanSquareError
from mlwiz.training.callback.optimizer import Optimizer
from mlwiz.training.callback.plotter import WidthPlotter
from mlwiz.training.callback.scheduler import EpochScheduler
from mlwiz.training.profiler import Profiler

EPOCHS = 5


class _Model(torch.nn.Module):
    """Linear regression returning predictions and embeddings."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, x):
        """Return the prediction and the input."""
        return self.linear(x), x


def _make_engine(
    folder, mode="min", patience=100, plotter_class=WidthPlotter, **kwargs
):
    """Build an engine that uses every kind of state that must be saved."""
    torch.manual_seed(0)
    model = _Model()
    optimizer = Optimizer(model, "torch.optim.Adam", lr=0.1)
    return engine_module.TrainingEngine(
        EngineCallback,
        model,
        MeanSquareError(use_as_loss=True),
        optimizer,
        MeanSquareError(use_as_loss=False),
        scheduler=EpochScheduler(
            "torch.optim.lr_scheduler.StepLR",
            optimizer.optimizer,
            step_size=2,
        ),
        early_stopper=PatienceEarlyStopper(
            "validation_main_loss", mode, patience=patience
        ),
        plotter=plotter_class(str(folder), store_every_N_steps=3),
        exp_path=str(folder),
        **{"checkpoint": True, **kwargs},
    )


def _train(engine, should_terminate=lambda: False, **kwargs):
    """Train on a small deterministic dataset."""
    x = torch.linspace(-1, 1, 16).unsqueeze(1)
    loader = DataLoader(TensorDataset(x, 3 * x + 1), batch_size=4)
    engine.train(
        loader,
        loader,
        **{"max_epochs": EPOCHS, **kwargs},
        should_terminate=should_terminate,
    )


def _load(folder, filename):
    """Load one file of a run."""
    return torch.load(Path(folder, filename), weights_only=True)


def _result(folder):
    """Return everything a resumed run must reproduce."""
    curves = _load(folder, METRICS_FILENAME)
    del curves["step"]["timestamps"]
    last = _load(folder, LAST_CHECKPOINT_FILENAME)
    best = _load(folder, BEST_CHECKPOINT_FILENAME)
    weights = [
        checkpoint[MODEL_STATE]["linear.weight"].item()
        for checkpoint in (last, best)
    ]
    return curves, weights, last[EPOCH], best[BEST_EPOCH]


def test_state_knows_the_requested_epochs(tmp_path):
    """Callbacks can read how many epochs were requested in this launch."""
    for max_epochs in (2, 4):
        engine = _make_engine(tmp_path)
        _train(engine, max_epochs=max_epochs)
        assert engine.state.total_epochs == max_epochs


@pytest.mark.parametrize("evaluate_every", [1, 2])
@pytest.mark.parametrize("save_every_N_seconds", [0, 60])
def test_resume_after_a_kill_at_any_moment(
    tmp_path, monkeypatch, save_every_N_seconds, evaluate_every
):
    """Resuming from any state of the folder gives the uninterrupted run."""
    options = {
        "save_every_N_seconds": save_every_N_seconds,
        "evaluate_every": evaluate_every,
    }
    run = tmp_path / "run"
    run.mkdir()
    killed_runs = []

    def _kill():
        """Keep a copy of the folder, as if the run was killed now."""
        killed_runs.append(tmp_path / f"killed_{len(killed_runs)}")
        shutil.copytree(run, killed_runs[-1])

    def _save_and_kill(data, path):
        """Kill in the middle of a write, and right after it."""
        incomplete = Path(f"{path}{ATOMIC_SAVE_EXTENSION}")
        incomplete.write_bytes(b"incomplete")
        _kill()
        save(data, path)
        _kill()

    save = engine_module.atomic_torch_save
    monkeypatch.setattr(engine_module, "atomic_torch_save", _save_and_kill)
    # should_terminate is called before every batch.
    _train(_make_engine(run, **options), should_terminate=_kill)
    monkeypatch.undo()

    expected = _result(run)
    assert len(expected[0]["model_widths"]) == EPOCHS
    for killed_run in killed_runs:
        _train(_make_engine(killed_run, **options))
        assert _result(killed_run) == expected, killed_run


def test_saves_only_when_the_interval_has_passed(tmp_path, monkeypatch):
    """Save after the first epoch, after the interval, and at the end."""
    now = [0.0]
    saved_epochs = []
    engine = _make_engine(tmp_path, save_every_N_seconds=60)
    monkeypatch.setattr(engine_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        engine, "_save", lambda: saved_epochs.append(engine.state.epoch)
    )
    monkeypatch.setattr(
        engine.plotter,
        "on_epoch_end",
        lambda state: now.__setitem__(0, now[0] + 25),
    )
    _train(engine, max_epochs=6)
    assert saved_epochs == [0, 3, 5]


def test_early_stopping_is_final(tmp_path):
    """A run that stopped early is saved and does not train when resumed."""
    # The loss decreases, so the first epoch has the highest one.
    _train(_make_engine(tmp_path, mode="max", patience=2), max_epochs=50)
    expected = _result(tmp_path)
    assert expected[2:] == (2, 0)

    _train(_make_engine(tmp_path, mode="max", patience=2), max_epochs=50)
    assert _result(tmp_path) == expected


def test_timeout_saves_the_last_epoch(tmp_path, monkeypatch):
    """A run that reached its time limit can continue with a larger one."""
    engine = _make_engine(tmp_path)
    monkeypatch.setattr(
        Profiler,
        "total_elapsed_time",
        property(lambda _: timedelta(seconds=10 * engine.state.epoch)),
    )
    _train(engine, training_timeout_seconds=20)
    assert _load(tmp_path, LAST_CHECKPOINT_FILENAME)[EPOCH] == 2
    monkeypatch.undo()

    _train(_make_engine(tmp_path))
    assert _result(tmp_path)[2] == EPOCHS - 1


def test_curves_are_kept_after_an_interruption(tmp_path):
    """The curves include the epochs that came after the last save."""
    engine = _make_engine(tmp_path)

    def _stop_at_third_epoch():
        if engine.state.epoch == 2:
            raise TerminationRequested("stop")

    with pytest.raises(TerminationRequested):
        _train(engine, should_terminate=_stop_at_third_epoch)
    curves = _load(tmp_path, METRICS_FILENAME)
    assert len(curves[LOSSES]["validation_main_loss"]) == 2
    assert _load(tmp_path, LAST_CHECKPOINT_FILENAME)[EPOCH] == 0


def test_numpy_curves_can_be_resumed(tmp_path):
    """Custom plotters may store NumPy values."""

    class _NumpyPlotter(WidthPlotter):
        """Record a NumPy scalar and a NumPy array at every epoch."""

        def on_epoch_end(self, state):
            """Append the values of this epoch."""
            super().on_epoch_end(state)
            custom = self.stored_metrics.setdefault(
                "custom", {"scalar": [], "array": []}
            )
            custom["scalar"].append(np.float32(state.epoch))
            custom["array"].append(np.array([state.epoch, 0.5]))

    for epochs in (2, 4):  # The second run resumes the first one.
        _train(
            _make_engine(tmp_path, plotter_class=_NumpyPlotter),
            max_epochs=epochs,
        )
    assert _load(tmp_path, METRICS_FILENAME)["custom"] == {
        "scalar": [0.0, 1.0, 2.0, 3.0],
        "array": [[0.0, 0.5], [1.0, 0.5], [2.0, 0.5], [3.0, 0.5]],
    }


def test_without_checkpoint_a_new_run_starts_clean(tmp_path):
    """Old curves must not be mixed with the ones of a new run."""
    for _ in range(2):
        _train(_make_engine(tmp_path, checkpoint=False))
    curves = _load(tmp_path, METRICS_FILENAME)
    assert len(curves[LOSSES]["validation_main_loss"]) == EPOCHS
    assert not (tmp_path / LAST_CHECKPOINT_FILENAME).exists()
    assert not (tmp_path / BEST_CHECKPOINT_FILENAME).exists()


def test_unfinished_runs_of_mlwiz_1_are_left_untouched(tmp_path):
    """MLWiz 1.x runs cannot be resumed, but nothing may be overwritten."""
    torch.save({EPOCH: 3}, tmp_path / LAST_CHECKPOINT_FILENAME)
    torch.save({LOSSES: {"old": [1.0]}}, tmp_path / METRICS_FILENAME)
    with pytest.raises(RuntimeError, match="MLWiz 1.x"):
        _train(_make_engine(tmp_path))
    assert _load(tmp_path, LAST_CHECKPOINT_FILENAME) == {EPOCH: 3}
    assert _load(tmp_path, METRICS_FILENAME) == {LOSSES: {"old": [1.0]}}
