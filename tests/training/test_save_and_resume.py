"""A run stopped at any moment must resume exactly from its last save."""

import random
import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

import mlwiz.training.engine as engine_module
from mlwiz.exceptions import TerminationRequested
from mlwiz.log.logger import Logger
from mlwiz.static import (
    ATOMIC_SAVE_EXTENSION,
    BEST_CHECKPOINT_FILENAME,
    BEST_EPOCH,
    EPOCH,
    LAST_CHECKPOINT_FILENAME,
    LOSSES,
    METRICS_FILENAME,
    MODEL_STATE,
    RNG_STATES,
    SCORES,
)
from mlwiz.training.callback.early_stopping import PatienceEarlyStopper
from mlwiz.training.callback.engine_callback import EngineCallback
from mlwiz.training.callback.metric import MeanSquareError, MultiScore
from mlwiz.training.callback.optimizer import Optimizer
from mlwiz.training.callback.plotter import Plotter, WidthPlotter
from mlwiz.training.callback.scheduler import EpochScheduler, MetricScheduler
from mlwiz.training.profiler import Profiler
from mlwiz.training.util import to_python

EPOCHS = 5


class _Model(torch.nn.Module):
    """Linear regression with noise from every random generator."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        self.dropout = torch.nn.Dropout(0.2)

    def forward(self, x):
        """Return the prediction and the input."""
        if self.training:
            noise = 0.1 * (random.random() + np.random.rand())
            return self.linear(self.dropout(x)) + noise, x
        return self.linear(x), x


class _Plotter(WidthPlotter):
    """Use everything that a callback may need after a run is resumed."""

    def on_fit_start(self, state):
        """Change the state of the random generators."""
        random.random(), np.random.rand(), torch.rand(1)

    def on_epoch_start(self, state):
        """Record the results of the previous epoch and the learning rate."""
        group = state.optimizer.optimizer.param_groups[0]
        self.stored_metrics.setdefault("epoch_start", []).append(
            [to_python(state.epoch_results), group["lr"]]
        )


class _ConstantScore(MeanSquareError):
    """A score that does not return a tensor with one number."""

    value = None

    def compute_metric(self, targets, predictions):
        """Return the value chosen by the test."""
        return self.value


def _make_engine(
    folder,
    mode="min",
    patience=100,
    plotter_class=_Plotter,
    scheduler="StepLR",
    scorer=None,
    **kwargs,
):
    """Build an engine that uses every kind of state that must be saved."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    model = _Model()
    if torch.distributed.is_initialized():
        model = torch.nn.parallel.DistributedDataParallel(model)
    optimizer = Optimizer(model, "torch.optim.Adam", lr=0.1)
    return engine_module.TrainingEngine(
        EngineCallback,
        model,
        MeanSquareError(use_as_loss=True),
        optimizer,
        scorer or MeanSquareError(use_as_loss=False),
        scheduler=(
            EpochScheduler(
                "torch.optim.lr_scheduler.StepLR",
                optimizer.optimizer,
                step_size=2,
            )
            if scheduler == "StepLR"
            else MetricScheduler(
                "torch.optim.lr_scheduler.ReduceLROnPlateau",
                use_loss=True,
                monitor="validation_main_loss",
                optimizer=optimizer.optimizer,
                patience=0,
                threshold=10,  # Reduce it at every epoch but the first one.
                threshold_mode="abs",
            )
        ),
        early_stopper=PatienceEarlyStopper(
            "validation_main_loss", mode, patience=patience
        ),
        plotter=plotter_class(str(folder), store_every_N_steps=3),
        exp_path=str(folder),
        **{"checkpoint": True, **kwargs},
    )


def _train(engine, should_terminate=lambda: False, **kwargs):
    """Train on a small dataset, in a different order at every epoch."""
    x = torch.linspace(-1, 1, 15).unsqueeze(1)
    dataset = TensorDataset(x, 3 * x + 1)
    if torch.distributed.is_initialized():
        options = {"sampler": DistributedSampler(dataset)}
    else:
        options = {"shuffle": True}
    loader = DataLoader(dataset, batch_size=4, **options)
    return engine.train(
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


@pytest.mark.parametrize(
    "options",
    [
        {"save_every_N_seconds": 0},
        {"save_every_N_seconds": 60},
        {"save_every_N_seconds": 0, "evaluate_every": 2},
        {"save_every_N_seconds": 60, "evaluate_every": 2},
        {"save_every_N_seconds": 0, "scheduler": "ReduceLROnPlateau"},
    ],
)
def test_resume_after_a_kill_at_any_moment(tmp_path, monkeypatch, options):
    """Resuming from any state of the folder gives the uninterrupted run."""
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


def _train_on_two_ranks(rank, folder):
    """Compare a resumed run with an uninterrupted one on each DDP rank."""
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{folder}/ddp", rank=rank, world_size=2
    )
    outcomes = []
    # The last launch has no epochs left, and only evaluates the final model.
    for name, launches in (("whole", [4]), ("resumed", [2, 4, 4])):
        for max_epochs in launches:
            engine = _make_engine(Path(folder, name))
            if rank == 1:  # From now on, the ranks have different states.
                random.random(), np.random.rand(), torch.rand(1)
            results = _train(engine, max_epochs=max_epochs)
        draws = (random.random(), np.random.rand(), torch.rand(1))
        outcomes.append((results, draws))
    assert outcomes[0] == outcomes[1]

    # Both ranks return the average of their metrics, and decide together.
    vector = torch.tensor([rank, rank])
    metrics = {"tensor": torch.tensor([rank]), "number": rank, "vector": vector}
    metrics = engine._average_epoch_metrics_across_ranks(metrics)
    expected = {"tensor": [0.5], "number": 0.5, "vector": [rank, rank]}
    assert {name: value.tolist() for name, value in metrics.items()} == expected
    assert engine._on_any_rank(rank == 0, rank == 1, False) == [1, 1, 0]

    # If one rank wants to stop, the other must not wait for it forever.
    engine = _make_engine(Path(folder, "stopped"))
    if rank == 1:
        engine.plotter.on_epoch_end = lambda state: state.update(
            stop_training=True
        )
    _train(engine)
    assert engine.state.epoch == 0
    torch.distributed.destroy_process_group()


def test_ddp_runs_resume_exactly(tmp_path):
    """Each rank continues with its own random numbers and data order."""
    mp.spawn(_train_on_two_ranks, args=(str(tmp_path),), nprocs=2)

    states = _load(tmp_path / "whole", LAST_CHECKPOINT_FILENAME)[RNG_STATES]
    assert len(states) == 2
    assert states[0]["python"] != states[1]["python"]
    assert _result(tmp_path / "resumed") == _result(tmp_path / "whole")


@pytest.mark.parametrize("processes", [0, 2])
def test_resume_with_another_number_of_processes(tmp_path, processes):
    """The random states do not fit, but the run must continue."""
    _train(_make_engine(tmp_path), max_epochs=2)
    path = tmp_path / LAST_CHECKPOINT_FILENAME
    last = _load(tmp_path, LAST_CHECKPOINT_FILENAME)
    last[RNG_STATES] *= processes
    torch.save(last, path)

    logger = Logger(tmp_path / "experiment.log", "a", debug=False)
    _train(_make_engine(tmp_path), logger=logger)

    assert _load(tmp_path, LAST_CHECKPOINT_FILENAME)[EPOCH] == EPOCHS - 1
    log = (tmp_path / "experiment.log").read_text()
    assert f"{processes} random states were saved" in log


def test_ddp_ranks_shuffle_the_data_differently_at_each_epoch(tmp_path):
    """The sampler must know the epoch, or it repeats the same order."""
    engine = _make_engine(tmp_path)
    sampler = DistributedSampler(range(8), num_replicas=2, rank=0)
    epochs = []
    engine.plotter.on_training_epoch_start = lambda _state: epochs.append(
        sampler.epoch
    )
    x = torch.ones(8, 1)
    engine.train(
        DataLoader(TensorDataset(x, x), batch_size=4, sampler=sampler),
        DataLoader(TensorDataset(x, x), batch_size=4),
        max_epochs=3,
    )
    assert epochs == [0, 1, 2]


def test_curves_can_be_read_during_training(tmp_path):
    """The dashboard shows the epochs that were saved so far."""
    engine = _make_engine(tmp_path, save_every_N_seconds=0)
    curves = []
    engine.plotter.on_training_epoch_start = lambda state: curves.append(
        len(_load(tmp_path, METRICS_FILENAME)[LOSSES]["training_main_loss"])
        if state.epoch > 0
        else 0
    )
    _train(engine, max_epochs=3)
    assert curves == [0, 1, 2]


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


@pytest.mark.parametrize(
    "value",
    [
        0.5,
        np.float64(0.5),
        np.array([0.5, 1.0]),
        torch.tensor([0.5]),
        torch.tensor([0.5, 1.0]),
    ],
)
def test_scores_of_any_type_are_saved_and_resumed(tmp_path, value):
    """Extra scores can be numbers, NumPy values or vectors."""
    scorer = MultiScore(
        use_as_loss=False,
        main_scorer="mlwiz.training.callback.metric.MeanSquareError",
    )
    scorer.scores.append(_ConstantScore())
    scorer.scores[-1].value = value
    for epochs in (2, 4):  # The second run resumes the first one.
        engine = _make_engine(
            tmp_path,
            scorer=scorer,
            plotter_class=lambda folder, **_: Plotter(folder),
        )
        _train(engine, max_epochs=epochs)
    curves = _load(tmp_path, METRICS_FILENAME)
    expected = to_python(value)
    assert curves[SCORES]["validation__ConstantScore"] == [expected] * 4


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
