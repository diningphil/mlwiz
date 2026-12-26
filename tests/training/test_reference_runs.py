"""Complete runs must do exactly what they did in mlwiz 1.8.4.

``reference_runs.json`` was recorded with mlwiz 1.8.4. For each run, it holds
every event and progress message in order, with the state of the training at
that moment, and the results. If a change of behavior is intended, call
``record_all_runs()`` and review the differences in the file.
"""

import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from mlwiz.experiment.experiment import Experiment
from mlwiz.log.logger import Logger
from mlwiz.model.interface import ModelInterface
from mlwiz.training import engine, profiler
from mlwiz.training.event.handler import EventHandler

REFERENCE = Path(__file__).with_name("reference_runs.json")
CALLBACK = "mlwiz.training.callback"

BASE = {
    "model": "tests.training.test_reference_runs._Model",
    "device": "cpu",
    "batch_size": 4,
    "shuffle": False,
    "epochs": 4,
    "evaluate_every": 1,
    "loss": f"{CALLBACK}.metric.MeanSquareError",
    "scorer": f"{CALLBACK}.metric.MeanAbsoluteError",
    "optimizer": {
        "class_name": f"{CALLBACK}.optimizer.Optimizer",
        "args": {"optimizer_class_name": "torch.optim.SGD", "lr": 0.2},
    },
    "scheduler": None,
    "gradient_clipper": None,
    "early_stopper": None,
    "plotter": None,
    "engine": "mlwiz.training.engine.TrainingEngine",
}
EARLY_STOPPER = {
    "class_name": f"{CALLBACK}.early_stopping.PatienceEarlyStopper",
    "args": {"monitor": "validation_main_loss", "mode": "min", "patience": 1},
}

# name: (method of the experiment, timeout in seconds, changes to BASE)
RUNS = {
    "stopped early": ("run_test", -1, {"early_stopper": EARLY_STOPPER}),
    "all options": (
        "run_test",
        -1,
        {
            "epochs": 3,
            "loss": {
                "class_name": f"{CALLBACK}.metric.AdditiveLoss",
                "args": {
                    "accumulate_over_epoch": False,
                    "losses_weights": {
                        "MeanSquareError": 0.5,
                        "MeanAbsoluteError": 2.0,
                    },
                    "loss_1": f"{CALLBACK}.metric.MeanSquareError",
                    "loss_2": f"{CALLBACK}.metric.MeanAbsoluteError",
                },
            },
            "scorer": {
                "class_name": f"{CALLBACK}.metric.MultiScore",
                "args": {
                    "main_scorer": f"{CALLBACK}.metric.MeanAbsoluteError",
                    "extra": f"{CALLBACK}.metric.MeanSquareError",
                },
            },
            "scheduler": {
                "class_name": f"{CALLBACK}.scheduler.EpochScheduler",
                "args": {
                    "scheduler_class_name": "torch.optim.lr_scheduler.StepLR",
                    "step_size": 1,
                    "gamma": 0.5,
                },
            },
            "gradient_clipper": {
                "class_name": f"{CALLBACK}.gradient_clipping.GradientClipper",
                "args": {"clip_value": 0.5},
            },
            "engine": {
                "class_name": "mlwiz.training.engine.TrainingEngine",
                "args": {"eval_training": True, "eval_test_every_epoch": True},
            },
        },
    ),
    "reused results": (
        "run_test",
        -1,
        {
            "evaluate_every": 2,
            "early_stopper": EARLY_STOPPER,
            "engine": {
                "class_name": "mlwiz.training.engine.TrainingEngine",
                "args": {"skip_final_training_validation_inference": True},
            },
        },
    ),
    "timeout": ("run_valid", 5, {"early_stopper": EARLY_STOPPER}),
}


class _Clock:
    """Replacement of ``time`` that only advances when the model is used."""

    now = 0.0

    @classmethod
    def time(cls):
        """Return the current time."""
        return cls.now

    monotonic = time


class _Model(ModelInterface):
    """Linear model that behaves differently in training and evaluation."""

    def __init__(self, dim_input_features, dim_target, config):
        super().__init__(dim_input_features, dim_target, config)
        self.norm = torch.nn.BatchNorm1d(dim_input_features)
        self.linear = torch.nn.Linear(dim_input_features, dim_target)
        torch.nn.init.constant_(self.linear.weight, 0.1)
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        """Return predictions and embeddings, after some time."""
        _Clock.now += 0.4
        return self.linear(self.norm(x)), x


def _loader_getter(size, slope):
    """Return a method that loads ``size`` samples of a noisy line."""

    def _get_loader(self, batch_size, shuffle, **_ddp_options):
        """Return the data loader."""
        x = torch.linspace(-1, 1, size).unsqueeze(1)
        dataset = TensorDataset(x, slope * x + 1 + torch.sin(9 * x) / 3)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    return _get_loader


class _Provider:
    """Data provider with a different small dataset for each split."""

    get_inner_train = _loader_getter(6, 2)
    get_inner_val = _loader_getter(3, 1)
    get_outer_train = _loader_getter(7, 2)
    get_outer_val = _loader_getter(4, 0.5)
    get_outer_test = _loader_getter(5, 3)

    def get_dim_input_features(self):
        """Return the number of features."""
        return 1

    def get_dim_target(self):
        """Return the number of targets."""
        return 1


def _numbers(value, name=""):
    """Return all numbers of a nested object, by name."""
    if torch.is_tensor(value):
        value = value.tolist()
    if isinstance(value, (dict, list, tuple)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        return {
            key: number
            for child, item in items
            for key, number in _numbers(item, f"{name}/{child}").items()
        }
    return {name: round(value, 5)} if isinstance(value, (int, float)) else {}


class _Recorder(EventHandler):
    """Record all events, and what the callbacks can read in the state."""

    def __init__(self, trace):
        for event in dir(EventHandler):
            if event.startswith("on_"):
                setattr(self, event, partial(self._record, trace, event))

    @staticmethod
    def _record(trace, event, state):
        """Add an event to the trace."""
        numbers = {"time": round(state.current_elapsed_time, 5)}
        if "batch_end" in event:
            numbers.update(_numbers([state.batch_loss, state.batch_score]))
        elif event in ("on_training_epoch_end", "on_eval_epoch_end"):
            numbers.update(_numbers([state.epoch_loss, state.epoch_score]))
        elif event == "on_epoch_end":
            numbers["lr"] = state.optimizer.optimizer.param_groups[0]["lr"]
            numbers.update(_numbers(state.epoch_results))
        elif event == "on_fit_end":
            best = state.best_epoch_results
            numbers["best_epoch"] = best["best_epoch"]
            numbers.update(
                _numbers({k: best[k] for k in best if k.endswith("main_loss")})
            )
        mode = "training" if state.model.training else "evaluation"
        batch = state["id_batch"]
        trace.append(
            [
                f"{event}: {state.set}, epoch {state.epoch}, batch {batch}, "
                f"{mode} mode, stop: {state.stop_training}",
                numbers,
            ]
        )


class _Experiment(Experiment):
    """Experiment that records what the engine does."""

    trace = None

    def create_engine(self, config, model):
        """Record the events of the engine."""
        created = super().create_engine(config, model)
        created.register(_Recorder(self.trace))
        return created


def _record_run(name, folder, monkeypatch):
    """Execute a run and return everything it did."""
    method, timeout, changes = RUNS[name]
    trace = []

    def _record_progress(message):
        """Add a progress message to the trace."""
        # 1.8.4 always sent -1 as the number of epochs of some messages.
        del message["total_epochs"]
        trace.append([str(sorted(message.items())), {}])

    monkeypatch.setattr(_Clock, "now", 0.0)
    monkeypatch.setattr(engine, "time", _Clock)
    monkeypatch.setattr(profiler, "time", _Clock)
    monkeypatch.setattr(_Experiment, "trace", trace)
    experiment = _Experiment({**BASE, **changes}, str(folder), 0)
    results = getattr(experiment, method)(
        _Provider(),
        timeout,
        Logger(folder / "experiment.log", "a", debug=False),
        progress_callback=_record_progress,
    )
    trace.append(["results", _numbers(results)])
    return trace


def record_all_runs():
    """Write the reference, one event per line."""
    runs = []
    for name in RUNS:
        with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as m:
            trace = _record_run(name, Path(folder), m)
        lines = ",\n".join(json.dumps(entry) for entry in trace)
        runs.append(f"{json.dumps(name)}: [\n{lines}\n]")
    REFERENCE.write_text("{" + ",\n".join(runs) + "}\n")


@pytest.mark.parametrize("name", RUNS)
def test_run_is_the_same_as_in_1_8_4(name, tmp_path, monkeypatch):
    """Compare the order of all events, and all numbers."""
    trace = _record_run(name, tmp_path, monkeypatch)
    expected = json.loads(REFERENCE.read_text())[name]

    assert [event for event, _ in trace] == [event for event, _ in expected]
    for (event, numbers), (_, expected_numbers) in zip(trace, expected):
        assert numbers == pytest.approx(expected_numbers, abs=2e-4), event
