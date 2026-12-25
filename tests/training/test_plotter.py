"""Tests for the curves recorded by :mod:`mlwiz` plotters."""

from types import SimpleNamespace

import pytest
import torch

from mlwiz.static import LOSSES, SCORES
from mlwiz.training.callback.plotter import Plotter, WidthPlotter
from mlwiz.training.event.state import State


def _state(epoch: int = 0, model=None):
    """Build a minimal epoch state consumed by :class:`Plotter`."""
    return SimpleNamespace(
        epoch=epoch,
        model=model,
        epoch_results={
            LOSSES: {"training_main_loss": torch.tensor(0.8 - epoch * 0.1)},
            SCORES: {"validation_main_score": torch.tensor(0.5 + epoch * 0.1)},
        },
    )


def test_plotter_records_epoch_curves():
    """Plotter should append one value per epoch and nothing else."""
    plotter = Plotter(None)
    plotter.on_epoch_end(_state(0))
    plotter.on_epoch_end(_state(1))

    metrics = plotter.stored_metrics
    assert metrics[LOSSES]["training_main_loss"] == pytest.approx([0.8, 0.7])
    assert metrics[SCORES]["validation_main_score"] == pytest.approx([0.5, 0.6])
    assert "step" not in metrics


def test_plotter_records_sampled_training_steps(monkeypatch):
    """Step histories should keep global steps, timestamps, and boundaries."""
    recorded_times = iter((100.25, 200.5))
    monkeypatch.setattr(
        "mlwiz.training.callback.plotter.time.time",
        lambda: next(recorded_times),
    )
    plotter = Plotter(None, store_every_N_steps=2)
    state = _state()
    for value in (0.8, 0.7, 0.6, 0.5, 0.4):
        state.batch_loss = {"main_loss": torch.tensor(value)}
        state.batch_score = {"main_score": torch.tensor(1 - value)}
        plotter.on_training_batch_end(state)
    plotter.on_epoch_end(state)

    step = plotter.stored_metrics["step"]
    assert step["steps"] == [2, 4]
    assert step["timestamps"] == [100.25, 200.5]
    assert step["last_step"] == 5
    assert step["epoch_last_steps"] == {0: 5}
    assert step[LOSSES]["training_main_loss"] == pytest.approx([0.7, 0.5])
    assert step[SCORES]["training_main_score"] == pytest.approx([0.3, 0.5])


def test_plotter_requests_batch_scores_only_on_sampled_steps():
    """Accumulated scorers should run only when the Plotter will record them."""
    plotter = Plotter(None, store_every_N_steps=2)
    state = State(model=None, optimizer=None, device="cpu")
    state.update(
        batch_loss={"main_loss": torch.tensor(0.8)},
        batch_score={"main_score": torch.tensor(0.6)},
    )

    requests = []
    for _ in range(4):
        plotter.on_training_batch_start(state)
        requests.append(state.log_step_metrics)
        plotter.on_training_batch_end(state)
    assert requests == [False, True, False, True]

    plotter.on_eval_batch_start(state)
    assert state.log_step_metrics is False


def test_width_plotter_records_one_curve_per_learnable_layer():
    """WidthPlotter should record an epochs-by-layers history matrix."""
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 3),
    )
    plotter = WidthPlotter(None)
    plotter.on_epoch_end(_state(0, model))
    plotter.on_epoch_end(_state(1, model))
    assert plotter.stored_metrics["model_widths"] == [[8, 3], [8, 3]]


@pytest.mark.parametrize("value", [0, -1, 1.5, "2", True])
def test_plotter_rejects_invalid_step_interval(value):
    """Step intervals must be positive integers when enabled."""
    with pytest.raises(ValueError, match="store_every_N_steps"):
        Plotter(None, store_every_N_steps=value)
