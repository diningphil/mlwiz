"""Metric-history callback for MLWiz Dashboard.

The :class:`~mlwiz.training.callback.plotter.Plotter` records epoch losses and
scores, plus optional training-step histories. The training engine stores them
together with the checkpoint.
"""

import time
from typing import Optional

import torch

from mlwiz.static import LOSSES, SCORES, TRAINING
from mlwiz.training.event.handler import EventHandler
from mlwiz.training.event.state import State
from mlwiz.training.util import to_python


class Plotter(EventHandler):
    r"""
    Records the curves of a run in ``stored_metrics``.

    Subclasses can add their own curves to ``stored_metrics``, for example one
    list with a value per epoch. The training engine takes care of saving and
    restoring them.

    Args:
        exp_path (str): path of the experiment folder
        store_every_N_steps (int, optional): also record the training-batch
            metrics every ``N`` optimizer steps. Defaults to ``None``
            (disabled).
    """

    def __init__(
        self, exp_path: str, store_every_N_steps: Optional[int] = None
    ):
        r"""
        Initialize empty metric histories.

        Args:
            exp_path (str): Experiment folder.
            store_every_N_steps (int, optional): Record training-batch metrics
                every ``N`` optimizer steps.
        """
        super().__init__()
        if store_every_N_steps is not None and (
            type(store_every_N_steps) is not int or store_every_N_steps <= 0
        ):
            raise ValueError(
                "`store_every_N_steps` must be a positive integer or None."
            )
        self.exp_path = exp_path
        self.store_every_N_steps = store_every_N_steps
        self.stored_metrics = {LOSSES: {}, SCORES: {}}

    def on_training_batch_start(self, state: State):
        """Request a batch score only when the next step will be recorded."""
        last_step = self.stored_metrics.get("step", {}).get("last_step", 0)
        state.update(
            log_step_metrics=self.store_every_N_steps is not None
            and (last_step + 1) % self.store_every_N_steps == 0
        )

    def on_eval_batch_start(self, state: State):
        """Keep validation/test batches out of training-step histories."""
        state.update(log_step_metrics=False)

    def on_training_batch_end(self, state: State):
        """Record the batch metrics at the configured step interval."""
        if self.store_every_N_steps is None:
            return

        history = self.stored_metrics.setdefault(
            "step",
            {
                "last_step": 0,
                "epoch_last_steps": {},
                "steps": [],
                "timestamps": [],
                LOSSES: {},
                SCORES: {},
            },
        )
        history["last_step"] += 1
        if history["last_step"] % self.store_every_N_steps != 0:
            return

        history["steps"].append(history["last_step"])
        history["timestamps"].append(time.time())
        for group, values in (
            (LOSSES, state.batch_loss),
            (SCORES, state.batch_score),
        ):
            for name, value in (values or {}).items():
                history[group].setdefault(f"{TRAINING}_{name}", []).append(
                    value.item()
                )

    def on_epoch_end(self, state: State):
        """Record the losses and scores available for this epoch."""
        for group in (LOSSES, SCORES):
            for name, value in state.epoch_results[group].items():
                self.stored_metrics[group].setdefault(name, []).append(
                    to_python(value)
                )
        if "step" in self.stored_metrics:
            history = self.stored_metrics["step"]
            history["epoch_last_steps"][state.epoch] = history["last_step"]


class WidthPlotter(Plotter):
    """Example plotter that records the output width of every model layer.

    The resulting ``model_widths`` entry is an ``epochs × layers`` matrix.
    It is intentionally simple: fixed-width models such as :class:`MLP`
    produce flat trends, while models that replace or resize layers during
    training produce changing curves.
    """

    @staticmethod
    def _model_widths(model: torch.nn.Module) -> list[int]:
        """Return output dimensions for common learnable layer types."""
        model = getattr(model, "module", model)
        widths = []
        for layer in model.modules():
            width = getattr(layer, "out_features", None)
            if width is None:
                width = getattr(layer, "out_channels", None)
            if isinstance(width, int):
                widths.append(width)
        return widths

    def on_epoch_end(self, state: State):
        """Record regular metrics followed by one width vector per epoch."""
        super().on_epoch_end(state)
        widths = self._model_widths(state.model)
        if widths:
            self.stored_metrics.setdefault("model_widths", []).append(widths)
