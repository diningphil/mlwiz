"""
Additional unit tests for :mod:`mlwiz.training.engine`.

This module covers small helpers and additional branches in
inference/termination handling.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from mlwiz.exceptions import TerminationRequested
from mlwiz.log.logger import Logger
from mlwiz.model.interface import ModelInterface
from mlwiz.static import (
    BEST_EPOCH,
    LOSSES,
    MAIN_LOSS,
    MAIN_SCORE,
    MODEL_STATE,
    RUN_PROGRESS,
    SCORES,
    TEST,
    TOTAL_BATCHES,
    TRAINING,
    VALIDATION,
)
from mlwiz.training.callback.early_stopping import PatienceEarlyStopper
from mlwiz.training.callback.engine_callback import (
    EngineCallback,
    IterableEngineCallback,
)
from mlwiz.training.callback.metric import MeanSquareError, ToyMetric
from mlwiz.training.callback.optimizer import Optimizer
from mlwiz.training.callback.plotter import Plotter
from mlwiz.training.engine import (
    DataStreamTrainingEngine,
    TrainingEngine,
    fmt,
)
from mlwiz.training.profiler import Profiler


class _EmbeddingModel(ModelInterface):
    """Minimal model that returns the input tensor as its embedding."""

    def __init__(self):
        """Initialize a minimal linear model returning embeddings."""
        super().__init__(dim_input_features=1, dim_target=1, config={})
        self.linear = torch.nn.Linear(1, 1, bias=False)

    def forward(self, x):
        """
        Forward pass returning both prediction and embedding.

        Args:
            x: Input tensor.

        Returns:
            Tuple ``(out, embeddings)`` where embeddings are the inputs.
        """
        out = self.linear(x)
        return out, x


class _TerminationRecorder(Plotter):
    """Callback used to count fit-end and termination hook invocations."""

    def __init__(self):
        """Initialize invocation counters."""
        super().__init__(exp_path=None)
        self.fit_end_calls = 0
        self.termination_calls = 0

    def on_fit_end(self, state):
        """Count ``on_fit_end`` invocations."""
        self.fit_end_calls += 1

    def on_termination(self, state):
        """Count ``on_termination`` invocations."""
        self.termination_calls += 1


def _make_engine(tmp_path=None, plotter=None, **engine_kwargs) -> TrainingEngine:
    """
    Construct a TrainingEngine instance for unit tests.

    Args:
        tmp_path: Optional path used as experiment folder for checkpointing/logging.

    Returns:
        Configured :class:`~mlwiz.training.engine.TrainingEngine` instance.
    """
    model = _EmbeddingModel()
    loss = ToyMetric(use_as_loss=True)
    scorer = ToyMetric(use_as_loss=False)
    optimizer = Optimizer(model, "torch.optim.SGD", lr=0.1)
    return TrainingEngine(
        EngineCallback,
        model,
        loss,
        optimizer,
        scorer,
        plotter=plotter,
        device="cpu",
        exp_path=str(tmp_path) if tmp_path is not None else None,
        **engine_kwargs,
    )


def _noop_progress(*_args, **_kwargs):
    """No-op progress callback used by TrainingEngine methods in unit tests."""
    return None


def test_fmt_formats_zero_small_and_regular_numbers():
    """fmt() should format 0, small values (scientific), and regular values."""
    assert fmt(0.0, decimals=2) == "0.00"
    assert fmt(0.0005, decimals=2, sci_decimals=2) == "5.00e-04"
    assert fmt(1.2345, decimals=2) == "1.23"


def test_check_termination_behaviors(tmp_path):
    """_check_termination should handle None/False/True and exception paths."""
    engine = _make_engine(tmp_path)

    engine._should_terminate = None
    engine._check_termination()

    engine._should_terminate = lambda: False
    engine._check_termination()

    engine._should_terminate = lambda: True
    with pytest.raises(TerminationRequested, match="Termination requested"):
        engine._check_termination()

    def _raise_other():
        """Raise an arbitrary exception (non-termination) to test swallowing behavior."""
        raise RuntimeError("boom")

    engine._should_terminate = _raise_other
    engine._check_termination()

    def _raise_termination():
        """Raise :class:`~mlwiz.exceptions.TerminationRequested` to test propagation."""
        raise TerminationRequested("stop")

    engine._should_terminate = _raise_termination
    with pytest.raises(TerminationRequested, match="stop"):
        engine._check_termination()


def test_infer_sets_main_keys(
    tmp_path,
):
    """infer() should set MAIN_* keys for downstream consumers."""
    x = torch.arange(5, dtype=torch.float32).unsqueeze(1)
    y = torch.arange(5, dtype=torch.float32).unsqueeze(1)
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)

    engine = _make_engine(tmp_path)
    loss, score = engine.infer(loader, TRAINING, _noop_progress)

    assert MAIN_LOSS in loss
    assert MAIN_SCORE in score


def test_final_validation_results_use_validation_prefix(tmp_path):
    """Final validation metrics should not be stored as training metrics."""
    x = torch.arange(4, dtype=torch.float32).unsqueeze(1)
    y = torch.arange(4, dtype=torch.float32).unsqueeze(1)
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)

    engine = _make_engine(tmp_path)
    engine.train(
        train_loader=loader,
        validation_loader=loader,
        max_epochs=0,
        progress_callback=_noop_progress,
        should_terminate=lambda: False,
    )

    best_results = engine.state.best_epoch_results
    assert f"{TRAINING}_{MAIN_LOSS}" in best_results
    assert f"{TRAINING}_{MAIN_SCORE}" in best_results
    assert f"{VALIDATION}_{MAIN_LOSS}" in best_results
    assert f"{VALIDATION}_{MAIN_SCORE}" in best_results


def test_final_inference_logs_each_available_split(tmp_path):
    """Final inference should identify each evaluated split in the run log."""
    x = torch.arange(4, dtype=torch.float32).unsqueeze(1)
    y = torch.arange(4, dtype=torch.float32).unsqueeze(1)
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
    log_path = tmp_path / "experiment.log"
    logger = Logger(log_path, mode="a", debug=False)

    engine = _make_engine(
        tmp_path,
        skip_final_training_validation_inference=True,
    )
    engine.train(
        train_loader=loader,
        validation_loader=loader,
        test_loader=loader,
        max_epochs=0,
        logger=logger,
        progress_callback=_noop_progress,
        should_terminate=lambda: False,
    )

    log_text = log_path.read_text()
    messages = [
        "Performing final inference on the training set.",
        "Performing final inference on the validation set.",
        "Performing final inference on the test set.",
    ]
    positions = [log_text.index(message) for message in messages]
    assert positions == sorted(positions)


def test_final_inference_reuses_early_stopper_metrics_when_enabled(tmp_path):
    """The opt-in should skip final training/validation inference."""
    x = torch.arange(4, dtype=torch.float32).unsqueeze(1)
    y = torch.arange(4, dtype=torch.float32).unsqueeze(1)
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
    log_path = tmp_path / "experiment.log"
    logger = Logger(log_path, mode="a", debug=False)
    early_stopper = PatienceEarlyStopper(
        monitor=f"{VALIDATION}_{MAIN_SCORE}",
        mode="max",
        patience=1,
    )
    engine = _make_engine(
        tmp_path,
        early_stopper=early_stopper,
        skip_final_training_validation_inference=True,
    )
    engine.state.update(
        best_epoch_results={
            BEST_EPOCH: 0,
            MODEL_STATE: engine.model.state_dict(),
            LOSSES: {
                f"{TRAINING}_{MAIN_LOSS}": torch.tensor(1.0),
                f"{VALIDATION}_{MAIN_LOSS}": torch.tensor(2.0),
            },
            SCORES: {
                f"{TRAINING}_{MAIN_SCORE}": torch.tensor(3.0),
                f"{VALIDATION}_{MAIN_SCORE}": torch.tensor(4.0),
            },
        }
    )
    inferred_splits = []
    original_infer = engine.infer

    def _recording_infer(loader, split, notify_progress):
        inferred_splits.append(split)
        return original_infer(loader, split, notify_progress)

    engine.infer = _recording_infer
    results = engine.train(
        train_loader=loader,
        validation_loader=loader,
        max_epochs=0,
        logger=logger,
        progress_callback=_noop_progress,
        should_terminate=lambda: False,
    )

    train_loss, train_score, val_loss, val_score, _, _ = results
    assert inferred_splits == []
    assert MAIN_LOSS in train_loss
    assert MAIN_SCORE in train_score
    assert MAIN_LOSS in val_loss
    assert MAIN_SCORE in val_score
    assert train_loss[MAIN_LOSS].item() == 1.0
    assert train_score[MAIN_SCORE].item() == 3.0
    assert val_loss[MAIN_LOSS].item() == 2.0
    assert val_score[MAIN_SCORE].item() == 4.0
    log_text = log_path.read_text()
    assert "Skipping final inference on the training set" in log_text
    assert "Skipping final inference on the validation set" in log_text


def test_on_termination_called_on_normal_end_and_interrupt(tmp_path):
    """``on_termination`` should run on both normal completion and interrupt."""
    x = torch.arange(4, dtype=torch.float32).unsqueeze(1)
    y = torch.arange(4, dtype=torch.float32).unsqueeze(1)
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)

    normal_recorder = _TerminationRecorder()
    normal_engine = _make_engine(
        tmp_path / "normal",
        plotter=normal_recorder,
    )
    normal_engine.train(
        train_loader=loader,
        validation_loader=None,
        test_loader=None,
        max_epochs=0,
        progress_callback=_noop_progress,
        should_terminate=lambda: False,
    )
    assert normal_recorder.fit_end_calls == 1
    assert normal_recorder.termination_calls == 1

    interrupt_recorder = _TerminationRecorder()
    interrupt_engine = _make_engine(
        tmp_path / "interrupt",
        plotter=interrupt_recorder,
    )

    def _raise_keyboard_interrupt():
        """Simulate a user interrupt request callback."""
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        interrupt_engine.train(
            train_loader=loader,
            validation_loader=None,
            test_loader=None,
            max_epochs=0,
            progress_callback=_noop_progress,
            should_terminate=_raise_keyboard_interrupt,
        )

    assert interrupt_recorder.fit_end_calls == 0
    assert interrupt_recorder.termination_calls == 1


@pytest.mark.parametrize("step", ["set_device", "_restore"])
def test_errors_before_the_first_epoch_are_logged(tmp_path, monkeypatch, step):
    """For example, the model may not fit in the memory of the GPU."""
    recorder = _TerminationRecorder()
    engine = _make_engine(tmp_path, plotter=recorder)

    def _fail():
        """Raise the error of PyTorch."""
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(engine, step, _fail)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        engine.train(
            train_loader=None,
            logger=Logger(tmp_path / "experiment.log", "a", debug=False),
        )
    assert recorder.termination_calls == 1
    assert "CUDA out of memory" in (tmp_path / "experiment.log").read_text()


@pytest.mark.parametrize("elapsed_days,previous_days", [(8, 0), (2, 6)])
def test_week_timeout_counts_whole_days_and_previous_attempts(
    tmp_path, monkeypatch, elapsed_days, previous_days
):
    """An expired week budget skips training and still permits test plotting."""

    class FinalEvaluationPlotter(Plotter):
        """Match SOAP's callback that records metrics after test inference."""

        def on_eval_epoch_end(self, state):
            """Record epoch metrics during final test evaluation."""
            if state.set == TEST:
                self.on_epoch_end(state)

    plotter = FinalEvaluationPlotter(str(tmp_path))
    engine = _make_engine(tmp_path, plotter=plotter)
    engine.state.update(current_elapsed_time=previous_days * 86400)
    monkeypatch.setattr(
        Profiler, "total_elapsed_time",
        property(lambda self: timedelta(days=elapsed_days)),
    )
    monkeypatch.setattr(
        engine, "_train",
        lambda *a, **k: pytest.fail("Expired run trained another epoch"),
    )
    loader = DataLoader(
        TensorDataset(torch.ones(2, 1), torch.ones(2, 1)), batch_size=2
    )
    results = engine.train(
        train_loader=loader,
        validation_loader=loader,
        test_loader=loader,
        max_epochs=1,
        training_timeout_seconds=7 * 86400,
        progress_callback=_noop_progress,
        should_terminate=lambda: False,
    )
    assert engine.state.current_elapsed_time >= 7 * 86400
    assert MAIN_SCORE in results[-1]
    assert (tmp_path / "metrics_data.torch").exists()


def test_unlimited_training_tracks_time_for_future_resume(tmp_path, monkeypatch):
    """Enabling a timeout later must retain time spent without a limit."""
    engine = _make_engine(tmp_path)
    monkeypatch.setattr(
        engine, "_train",
        lambda *args: (
            {engine.loss_fun.get_main_metric_name(): torch.tensor(1.0)},
            {engine.score_fun.get_main_metric_name(): torch.tensor(1.0)},
        ),
    )
    monkeypatch.setattr(
        Profiler, "total_elapsed_time",
        property(lambda self: timedelta(days=2)),
    )
    loader = DataLoader(
        TensorDataset(torch.ones(2, 1), torch.ones(2, 1)), batch_size=2
    )
    engine.train(
        train_loader=loader,
        max_epochs=1,
        progress_callback=_noop_progress,
        should_terminate=lambda: False,
    )
    assert engine.state.current_elapsed_time == 2 * 86400


def test_stream_engine_reports_slow_epochs(monkeypatch):
    """The number of batches of a stream is known at the end of an epoch."""
    monkeypatch.setattr("mlwiz.training.engine.TIME_DELTA", 0.0)
    model = _EmbeddingModel()
    engine = DataStreamTrainingEngine(
        IterableEngineCallback,
        model,
        MeanSquareError(use_as_loss=True),
        Optimizer(model, "torch.optim.SGD", lr=0.1),
        ToyMetric(use_as_loss=False),
    )
    loader = DataLoader(
        TensorDataset(torch.ones(6, 1), torch.ones(6, 1)), batch_size=2
    )
    messages = []

    engine.train(loader, max_epochs=1, progress_callback=messages.append)

    (message,) = [m for m in messages if m["type"] == RUN_PROGRESS]
    assert message[TOTAL_BATCHES] == 3 + 1
