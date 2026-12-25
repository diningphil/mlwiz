"""Early stopping callbacks for the training engine.

Provides :class:`~mlwiz.training.callback.early_stopping.EarlyStopper` and :class:`~mlwiz.training.callback.early_stopping.PatienceEarlyStopper`.
"""

import operator
from copy import deepcopy

from mlwiz.static import (
    BEST_EPOCH,
    BEST_EPOCH_RESULTS,
    LOSSES,
    MAX,
    MIN,
    MODEL_STATE,
    SCORES,
    TEST,
)
from mlwiz.training.distributed import unwrap_model as _unwrap_model
from mlwiz.training.event.handler import EventHandler
from mlwiz.training.event.state import State
from mlwiz.training.util import clone_to_cpu


class EarlyStopper(EventHandler):
    """
    EarlyStopper is the main event handler for early stopping. Just create a
    subclass that implements an early stopping method.

    Args:
        monitor (str): the metric to monitor. The format is
            ``[TRAINING|VALIDATION]_[METRIC NAME]``, where
            ``TRAINING`` and ``VALIDATION`` are defined in ``mlwiz.static``
        mode (str): can be ``MIN``
            or ``MAX`` (as defined in ``mlwiz.static``)
    """

    def __init__(self, monitor: str, mode: str):
        """
        Initialize the early stopper.

        Args:
            monitor (str): Metric key to monitor. The format is
                ``[TRAINING|VALIDATION]_[METRIC NAME]`` as defined by MLWiz.
            mode (str): Comparison direction. Use ``MIN`` to stop based on
                non-increasing metrics (e.g., loss) or ``MAX`` to stop based on
                non-decreasing metrics (e.g., accuracy).

        Raises:
            NotImplementedError: If ``mode`` is not understood.
            ValueError: If attempting to monitor a test metric.

        Side effects:
            Stores the monitoring configuration and selects the comparison
            operator used to detect improvements.
        """
        super().__init__()
        self.monitor = monitor

        if MIN in mode:
            self.operator = operator.le
        elif MAX in mode:
            self.operator = operator.ge
        else:
            raise NotImplementedError("Mode not understood by early stopper.")

        if TEST in monitor:
            raise ValueError("Do not apply early stopping to the test set!")

    def on_epoch_end(self, state: State):
        """
        At the end of an epoch, keep its results and model weights in
        ``state.best_epoch_results`` if the monitored metric improved. If it
        is time to stop, updates the `stop_training` field of the state.

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information
        """
        results = state.epoch_results
        # it is possible that we evaluate every `n` epochs
        if self.monitor in results[SCORES]:
            score_or_loss = SCORES
        elif self.monitor in results[LOSSES]:
            score_or_loss = LOSSES
        else:
            return

        metric = results[score_or_loss][self.monitor]
        best = state[BEST_EPOCH_RESULTS]
        if best is None or self.operator(
            metric, best[score_or_loss][self.monitor]
        ):
            state.update(
                best_epoch_results={
                    **deepcopy(results),
                    BEST_EPOCH: state.epoch,
                    # On CPU, to avoid GPU memory spikes.
                    MODEL_STATE: clone_to_cpu(
                        _unwrap_model(state.model).state_dict()
                    ),
                }
            )

        state.update(stop_training=self.stop(state, score_or_loss, metric))

    def stop(self, state: State, score_or_loss: str, metric: str) -> bool:
        """
        Returns true when the early stopping technique decides
        it is time to stop.

        Args:
            state (:class:`~training.event.state.State`): object holding
                training information
            score_or_loss (str): whether to monitor scores or losses
            metric (str): the metric to consider. The format is
                ``[TRAINING|VALIDATION]_[METRIC NAME]``, where
                ``TRAINING`` and ``VALIDATION`` are defined in ``mlwiz.static``

        Returns:
            a boolean specifying whether training should be stopped or not
        """
        raise NotImplementedError(
            "Sublass EarlyStopper and implement this method!"
        )


class PatienceEarlyStopper(EarlyStopper):
    """
    Early Stopper that implements patience

    Args:
        monitor (str): the metric to monitor. The format is
            ``[TRAINING|VALIDATION]_[METRIC NAME]``, where
            ``TRAINING`` and ``VALIDATION`` are defined in ``mlwiz.static``
        mode (str): can be ``MIN`` or ``MAX``
            (as defined in ``mlwiz.static``)
        patience (int): the number of epochs of patience
    """

    def __init__(self, monitor, mode, patience=30):
        """
        Initialize a patience-based early stopper.

        Args:
            monitor (str): Metric key to monitor.
            mode (str): Comparison direction (``MIN`` or ``MAX``).
            patience (int): Number of epochs without improvement before
                stopping.

        Side effects:
            Stores the patience value and delegates monitoring setup to
            :class:`EarlyStopper`.
        """
        super().__init__(monitor, mode)
        self.patience = patience

    def stop(self, state, score_or_loss, metric):
        """
        Returns true when the number of epochs without improvement
        is greater than our patience parameter.

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information
            score_or_loss (str): whether to monitor scores or losses
            metric (str): the metric to consider. The format is
                ``[TRAINING|VALIDATION]_[METRIC NAME]``, where
                ``TRAINING`` and ``VALIDATION`` are defined in ``mlwiz.static``

        Returns:
            a boolean specifying whether training should be stopped or not
        """
        # do not start with patience until you have evaluated at least once
        if not hasattr(state, BEST_EPOCH_RESULTS):
            return False

        best_epoch = state.best_epoch_results[BEST_EPOCH]
        stop_training = (state.epoch - best_epoch) >= self.patience
        return stop_training
