"""Metric and loss callbacks for the training engine.

Defines :class:`~mlwiz.training.callback.metric.Metric` and composite helpers such as ``AdditiveLoss`` and ``MultiScore``.
"""

from typing import Callable, List, Tuple, Union

import torch
from torch.nn import Module, CrossEntropyLoss, MSELoss, L1Loss

from mlwiz.util import s2c
from mlwiz.static import ARGS, CLASS_NAME, MAIN_LOSS, MAIN_SCORE
from mlwiz.training.event.handler import EventHandler
from mlwiz.training.event.state import State


class Metric(Module, EventHandler):
    r"""
    Metric is the main event handler for all metrics. Other metrics can easily
    subclass by implementing the :func:`forward` method, though sometimes
    more complex implementations are required.

    Args:
        use_as_loss (bool): whether this metric should act as a loss
            (i.e., it should act when :func:`on_backward` is called).
            **Used by MLWiz, no need to care about this.**
        reduction (str): the type of reduction to apply across samples of
            the mini-batch. Supports ``mean`` and ``sum``. Default is ``mean``.
        accumulate_over_epoch (bool): Whether or not to display the epoch-wise
            metric rather than an average of per-batch metrics.
            If true, it keep a list of predictions and target values across
            the entire epoch. Use it especially with batch-sensitive metrics,
            such as micro AP/F1 scores. Default is ``True``.
        force_cpu (bool): Whether or not to move all predictions to cpu
            before computing the epoch-wise loss/score. Default is ``True``.
        device (bool): The device used. Default is 'cpu'.
        kwargs (dict): additional arguments that may depend on the metric
    """

    def __init__(
        self,
        use_as_loss: bool = False,
        reduction: str = "mean",
        accumulate_over_epoch: bool = True,
        force_cpu: bool = True,
        device: str = "cpu",
        **kwargs: dict,
    ):
        r"""
        Initialize the metric callback.

        Args:
            use_as_loss (bool): If ``True``, this metric is treated as a loss and
                will participate in backpropagation (see :meth:`on_backward`).
            reduction (str): Reduction applied to per-sample values. Expected
                values are ``'mean'`` or ``'sum'`` (passed to underlying torch
                loss implementations where applicable).
            accumulate_over_epoch (bool): If ``True``, accumulate predictions
                and targets across the entire epoch and compute the metric on
                the concatenated tensors. If ``False``, compute a per-batch
                metric and average across batches.
            force_cpu (bool): If ``True`` and ``accumulate_over_epoch`` is
                enabled, detach and move accumulated tensors to CPU to reduce
                GPU memory pressure.
            device (str): Device identifier used by some metrics/losses.
            **kwargs: Additional metric-specific parameters (unused by the base
                class).

        Side effects:
            Initializes internal buffers used to accumulate per-batch and
            per-epoch statistics.
        """
        super().__init__()
        self.batch_metrics = None
        self.use_as_loss = use_as_loss
        self.reduction = reduction
        self.accumulate_over_epoch = accumulate_over_epoch
        self.force_cpu = force_cpu
        self.device = device
        self.y_pred, self.y_true = None, None

        # Keeps track of how many times on_compute_metrics has been called
        # in the same batch.
        # Useful for temporal graph learning, for static graph learning it will
        # be always 1
        self.timesteps_in_batch = None

    @property
    def name(self) -> str:
        """
        The name of the loss to be used in configuration files and displayed
        in metric histories. It is the same as the class name.
        """
        return self.__class__.__name__

    def get_main_metric_name(self) -> str:
        """
        Return the metric's main name.
        Useful when a metric is the combination of many.

        Returns:
            the metric's main name
        """
        return self.name

    def get_predictions_and_targets(
        self, targets: torch.Tensor, *outputs: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""
        Returns predictions and target tensors to be
        accumulated for a given metric

        Args:
            targets (:class:`torch.Tensor`): ground truth
            outputs (List[:class:`torch.Tensor`]): outputs of the model

        Returns:
            A tuple of tensors (predicted_values, target_values)
        """
        raise NotImplementedError(
            "You should subclass Metric and implement this method!"
        )

    def compute_metric(
        self, targets: torch.Tensor, predictions: torch.Tensor
    ) -> torch.tensor:
        r"""
        Computes the metric for a given set of targets and predictions

        Args:
            targets (:class:`torch.Tensor`): tensor of ground truth values
            predictions (:class:`torch.Tensor`):
                tensor of predictions of the model

        Returns:
            A tensor with the metric value
        """
        raise NotImplementedError(
            "You should subclass Metric and implement this method!"
        )

    def _tracked_metrics(self) -> List["Metric"]:
        """
        Return the metrics to compute: only this one, unless a subclass
        combines several of them.
        """
        return [self]

    def _compute(self, get_predictions_and_targets: Callable) -> dict:
        """
        Compute the value of each tracked metric.

        Args:
            get_predictions_and_targets (Callable): function that returns the
                (predictions, targets) of a metric

        Returns:
            A dictionary containing associations metric_name - value
        """
        res = {}
        for metric in self._tracked_metrics():
            y_pred, y_true = get_predictions_and_targets(metric)
            res[metric.name] = metric.compute_metric(y_true, y_pred)
        return res

    def _detach(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Detach a tensor, and move it to the cpu if ``force_cpu`` is set.
        """
        tensor = tensor.detach()
        return tensor.cpu() if self.force_cpu else tensor

    def _start_epoch(self):
        """
        Initialize the batch values, predictions and targets of each metric.

        Raises:
            ValueError: If a metric has a name that MLWiz reserves for the
                main loss and score.
        """
        names = [metric.name for metric in self._tracked_metrics()]
        for name in (self.name, *names):
            if name in (MAIN_LOSS, MAIN_SCORE):
                raise ValueError(
                    f"A metric cannot be called '{name}': MLWiz uses this "
                    "name for the main loss or score. Please rename it."
                )
        self.batch_metrics = {name: [] for name in names}
        self.y_pred = {name: [] for name in names}
        self.y_true = {name: [] for name in names}

    def _end_batch(self, state: State):
        """
        Unless metrics are computed over the entire epoch, store their value
        in this batch, divided by the number of timesteps in the batch
        (1 for static datasets).
        """
        if not self.accumulate_over_epoch:
            values = state.batch_loss if self.use_as_loss else state.batch_score
            for name, batch_values in self.batch_metrics.items():
                batch_values.append(
                    values[name].item() / self.timesteps_in_batch
                )

        self.timesteps_in_batch = None

    def _end_epoch(self, state: State):
        """
        Set `epoch_loss` or `epoch_score` in the state to the metrics computed
        over the entire epoch, or to the mean of their batch values, depending
        on the `accumulate_over_epoch` parameter.
        """
        if self.accumulate_over_epoch:
            epoch_res = self._compute(
                lambda metric: (
                    torch.cat(self.y_pred[metric.name], dim=0),
                    torch.cat(self.y_true[metric.name], dim=0),
                )
            )
        else:
            epoch_res = {
                name: torch.tensor(values).sum() / len(values)
                for name, values in self.batch_metrics.items()
            }

        if self.use_as_loss:
            state.update(epoch_loss=epoch_res)
        else:
            state.update(epoch_score=epoch_res)

        self.batch_metrics = None
        self.y_pred, self.y_true = None, None

    def on_training_epoch_start(self, state: State):
        """
        Prepare to collect the values of a training epoch.

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information
        """
        self._start_epoch()

    def on_training_batch_start(self, state: State):
        """
        Reset the number of time steps in the batch (for temporal learning).

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information
        """
        self.timesteps_in_batch = 0.0

    def on_training_batch_end(self, state: State):
        """
        Collect the values of a training batch.

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information
        """
        self._end_batch(state)

    def on_training_epoch_end(self, state: State):
        """
        Store the values of a training epoch in the state.

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information
        """
        self._end_epoch(state)

    def on_eval_epoch_start(self, state: State):
        """
        Prepare to collect the values of an evaluation epoch.

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information
        """
        self._start_epoch()

    def on_eval_batch_start(self, state: State):
        """
        Reset the number of time steps in the batch (for temporal learning).

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information
        """
        self.timesteps_in_batch = 0.0

    def on_eval_batch_end(self, state: State):
        """
        Collect the values of an evaluation batch.

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information
        """
        self._end_batch(state)

    def on_eval_epoch_end(self, state: State):
        """
        Store the values of an evaluation epoch in the state.

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information
        """
        self._end_epoch(state)

    def accumulate_predictions_and_targets(
        self, targets: torch.Tensor, *outputs: List[torch.Tensor]
    ) -> None:
        """
        Used to specify how to accumulate the predictions and targets of a
        batch, from which metrics are computed at the end of the epoch.
        This can be customized by subclasses.

        Args:
            targets: target tensor
            *outputs: outputs of the model
        """
        for metric in self._tracked_metrics():
            y_pred_batch, y_true_batch = metric.get_predictions_and_targets(
                targets, *outputs
            )
            self.y_pred[metric.name].append(self._detach(y_pred_batch))
            self.y_true[metric.name].append(self._detach(y_true_batch))

    def on_compute_metrics(self, state: State):
        """
        Computes the loss/score depending on the metric, updating the
        `batch_loss` or `batch_score` field in the state.
        In temporal graph learning, this method is computed more than once
        before the batch ends, so we accumulate the loss or scores across
        timesteps of a single batch.

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information

        """
        self.timesteps_in_batch += 1.0

        outputs, targets = state.batch_outputs, state.batch_targets

        # Loss case
        if self.use_as_loss:
            loss = self.forward(targets, *outputs)

            # [temporal graph learning] accumulate, rather than substitute,
            # the losses across multiple snapshots
            # these are reset accordingly by the Training Engine!
            if state.batch_loss is not None:
                old_loss = state.batch_loss
                loss = {k: old_loss[k] + loss[k] for k in loss.keys()}

            # this has to be updated per-batch no matter what
            state.update(batch_loss=loss)

        # Score case. Epoch-accumulated scores normally do not need a batch
        # value, but Plotter requests one when step histories are enabled.
        else:
            if not self.accumulate_over_epoch or getattr(
                state, "log_step_metrics", False
            ):
                score = self.forward(targets, *outputs)
                score = {k: self._detach(v) for k, v in score.items()}

                # [temporal graph learning] accumulate, rather than substitute,
                # the scores across multiple snapshots
                # these are reset accordingly by the Training Engine!
                if state.batch_score is not None:
                    old_score = state.batch_score
                    score = {k: old_score[k] + score[k] for k in score.keys()}

                # mean of batches
                state.update(batch_score=score)

        if self.accumulate_over_epoch:
            self.accumulate_predictions_and_targets(targets, *outputs)

    def on_backward(self, state: State):
        """
        Calls backward on the loss if the metric is a loss.

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information

        """
        if self.use_as_loss:
            loss = state.batch_loss[self.name]
            grad_scaler = getattr(state, "grad_scaler", None)
            if grad_scaler is not None:
                loss = grad_scaler.scale(loss)
            loss.backward()

    def forward(
        self, targets: torch.Tensor, *outputs: List[torch.Tensor]
    ) -> dict:
        r"""
        Computes the metric value. Optionally, and only for scores used
        as losses, some extra information can be also returned.

        Args:
            targets (:class:`torch.Tensor`): ground truth
            outputs (List[:class:`torch.Tensor`]): outputs of the model
            batch_loss_extra (dict): dictionary of information
                computed by metrics used as losses

        Returns:
            A dictionary containing associations metric_name - value
        """
        return self._compute(
            lambda metric: metric.get_predictions_and_targets(
                targets, *outputs
            )
        )


def _instantiate(metric: Union[str, dict], use_as_loss: bool) -> Metric:
    """
    Instantiate a metric with its own arguments (if any are given).
    """
    if isinstance(metric, dict):
        return s2c(metric[CLASS_NAME])(use_as_loss=use_as_loss, **metric[ARGS])
    return s2c(metric)(use_as_loss=use_as_loss)


class MultiScore(Metric):
    r"""
    This class is used to keep track of multiple additional metrics
    used as scores, rather than losses.

    Args:
        use_as_loss (bool): whether this metric should act as a loss
            (i.e., it should act when :func:`on_backward` is called).
            **Used by MLWiz, no need to care about this.**
        reduction (str): the type of reduction to apply across samples of the
            mini-batch. Supports ``mean`` and ``sum``. Default is ``mean``.
        accumulate_over_epoch (bool): Whether or not to display the epoch-wise
            metric rather than an average of per-batch metrics.  If true, it
            keeps a list of predictions and target values across the entire
            epoch. Use it especially with batch-sensitive metrics,
            such as micro AP/F1 scores. Default is ``True``.
        force_cpu (bool): Whether or not to move all predictions to cpu
            before computing the epoch-wise loss/score. Default is ``True``.
        device (bool): The device used. Default is 'cpu'.
        main_scorer (:class:`~mlwiz.training.callback.metric.Metric`): the
            score on which final results are computed.
        extra_scorers (dict): dictionary of other metrics to consider.
    """

    def __init__(
        self,
        use_as_loss,
        reduction="mean",
        accumulate_over_epoch: bool = True,
        force_cpu: bool = True,
        device: str = "cpu",
        main_scorer=None,
        **extra_scorers,
    ):
        r"""
        Initialize a multi-score metric wrapper.

        Args:
            use_as_loss (bool): Must be ``False`` for this class.
            reduction (str): Reduction to pass to underlying metrics when
                applicable.
            accumulate_over_epoch (bool): Whether to accumulate predictions and
                targets across the epoch for epoch-level metric computation.
            force_cpu (bool): Whether to move accumulated tensors to CPU.
            device (str): Device identifier.
            main_scorer (str | dict): Main scorer specification. Can be a
                dotted class path string or a dict with ``CLASS_NAME`` and
                ``ARGS``.
            **extra_scorers: Additional scorer specifications (same format as
                ``main_scorer``). Their results are tracked alongside the main
                scorer.

        Raises:
            ValueError: If ``use_as_loss`` is ``True`` or if no
                ``main_scorer`` is provided.

        Side effects:
            Instantiates scorer objects and stores them in ``self.scores``.
        """
        if use_as_loss:
            raise ValueError("MultiScore cannot be used as loss")
        if main_scorer is None:
            raise ValueError("You have to provide a main scorer")
        super().__init__(
            use_as_loss, reduction, accumulate_over_epoch, force_cpu, device
        )
        self.scores = [
            _instantiate(scorer, use_as_loss=False)
            for scorer in (main_scorer, *extra_scorers.values())
        ]

    def _tracked_metrics(self) -> List[Metric]:
        """
        Return the main scorer and the additional ones.
        """
        return self.scores

    def get_main_metric_name(self):
        """
        Returns the name of the first scorer that is passed to this class via
        the `__init__` method.
        """
        return self.scores[0].get_main_metric_name()


class AdditiveLoss(Metric):
    r"""
    AdditiveLoss sums an arbitrary number of losses together.

    Args:
        use_as_loss (bool): whether this metric should act as a loss
            (i.e., it should act when :func:`on_backward` is called).
            **Used by MLWiz, no need to care about this.**
        reduction (str): the type of reduction to apply across samples of the
            mini-batch. Supports ``mean`` and ``sum``. Default is ``mean``.
        accumulate_over_epoch (bool): Whether or not to display the epoch-wise
            metric rather than an average of per-batch metrics. If true,
            it keeps a list of predictions and target values across the
            entire epoch. Use it especially with batch-sensitive metrics,
            such as micro AP/F1 scores. Default is ``True``.
        force_cpu (bool): Whether or not to move all predictions to cpu
            before computing the epoch-wise loss/score. Default is ``True``.
        device (bool): The device used. Default is 'cpu'.
        losses_weights: (dict): dictionary of (loss_name, loss_weight) that
            specifies the weight to apply to each loss to be summed.
        losses (dict): dictionary of metrics to add together
    """

    def __init__(
        self,
        use_as_loss,
        reduction="mean",
        accumulate_over_epoch: bool = True,
        force_cpu: bool = True,
        device: str = "cpu",
        losses_weights: dict = None,
        **losses: dict,
    ):
        r"""
        Initialize an additive loss composed of multiple loss terms.

        Args:
            use_as_loss (bool): Must be ``True`` for this class.
            reduction (str): Reduction to pass to underlying losses when
                applicable.
            accumulate_over_epoch (bool): Whether to compute epoch-level losses
                from accumulated predictions/targets.
            force_cpu (bool): Whether to move accumulated tensors to CPU.
            device (str): Device identifier.
            losses_weights (dict, optional): Optional mapping from loss name to
                scalar weight. If omitted, all weights default to ``1.0``.
            **losses: Loss specifications. Each value can be a dotted class
                path string or a dict with ``CLASS_NAME`` and ``ARGS``.

        Raises:
            ValueError: If ``use_as_loss`` is ``False`` or weights are
                missing for any instantiated loss when ``losses_weights`` is
                provided.

        Side effects:
            Instantiates loss objects and stores them in ``self.losses`` and
            stores/normalizes loss weights in ``self.losses_weights``.
        """
        if not use_as_loss:
            raise ValueError("Additive loss can only be used as a loss")
        super().__init__(
            use_as_loss, reduction, accumulate_over_epoch, force_cpu, device
        )

        self.losses_weights = losses_weights
        self.losses = [
            _instantiate(loss, use_as_loss=True) for loss in losses.values()
        ]

        if self.losses_weights is not None:
            for loss in self.losses:
                # check that a weight exists for each loss
                if loss.name not in self.losses_weights:
                    raise ValueError(
                        "You have to specify a weight for each loss! "
                        f"We could not find the weight for {loss.name} "
                        f"in the dict."
                    )
        else:
            # all losses are simply added together
            self.losses_weights = {loss.name: 1.0 for loss in self.losses}

    def _tracked_metrics(self) -> List[Metric]:
        """
        Return the losses to add together.
        """
        return self.losses

    def _start_epoch(self):
        """
        Compared to the superclass version, also track the sum of all losses.
        """
        super()._start_epoch()
        self.batch_metrics = {self.name: [], **self.batch_metrics}

    def _compute(self, get_predictions_and_targets: Callable) -> dict:
        """
        Compute the weighted value of each loss and the sum of all of them.
        """
        res = {}
        loss_sum = 0.0
        for loss in self.losses:
            y_pred, y_true = get_predictions_and_targets(loss)
            res[loss.name] = (
                loss.compute_metric(y_true, y_pred)
                * self.losses_weights[loss.name]
            )
            loss_sum += res[loss.name]
        res[self.name] = loss_sum
        return res

    def compute_metric(
        self, targets: torch.Tensor, predictions: torch.Tensor
    ) -> torch.tensor:
        """
        Sums the value of all different losses into one

        Args:
            targets (:class:`torch.Tensor`): tensor of ground truth values
            predictions (:class:`torch.Tensor`):
                tensor of predictions of the model

        Returns:
            A tensor with the metric value
        """
        return self._compute(lambda _loss: (predictions, targets))[self.name]


class _TorchMetric(Metric):
    r"""
    Metric that applies a PyTorch loss to the first output of the model.
    Subclasses set ``torch_loss``, or assign ``self.metric`` themselves.
    It takes the same arguments as :class:`Metric`.
    """

    torch_loss = None

    def __init__(self, *args, **kwargs):
        """
        Initialize the metric and its PyTorch loss.
        """
        super().__init__(*args, **kwargs)
        self.metric = (
            self.torch_loss(reduction=self.reduction)
            if self.torch_loss is not None
            else None
        )

    def get_predictions_and_targets(
        self, targets: torch.Tensor, *outputs: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns output[0] as predictions and dataset targets. Squeezes the
        first dimension of output and targets to get single vector.

        Args:
            targets (:class:`torch.Tensor`): ground truth
            outputs (List[:class:`torch.Tensor`]): outputs of the model

        Returns:
            A tuple of tensors (predicted_values, target_values)
        """
        outputs = outputs[0].squeeze(dim=1)

        if len(targets.shape) == 2:
            targets = targets.squeeze(dim=1)

        return outputs, targets

    def compute_metric(
        self, targets: torch.Tensor, predictions: torch.Tensor
    ) -> torch.tensor:
        """
        Applies the PyTorch loss.

        Args:
            targets (:class:`torch.Tensor`): tensor of ground truth values
            predictions (:class:`torch.Tensor`):
                tensor of predictions of the model

        Returns:
            A tensor with the metric value
        """
        return self.metric(predictions, targets)


class Classification(_TorchMetric):
    r"""
    Generic metric for classification tasks. Used to maximize code reuse
    for classical metrics.
    """


class Regression(_TorchMetric):
    r"""
    Generic metric for regression tasks. Used to maximize code reuse
    for classical metrics.
    """


class MulticlassClassification(Classification):
    r"""
    Wrapper around :class:`torch.nn.CrossEntropyLoss`
    """

    torch_loss = CrossEntropyLoss


class MeanSquareError(Regression):
    r"""
    Wrapper around :class:`torch.nn.MSELoss`
    """

    torch_loss = MSELoss


class MeanAbsoluteError(Regression):
    r"""
    Wrapper around :class:`torch.nn.L1Loss`
    """

    torch_loss = L1Loss


class MulticlassAccuracy(Metric):
    """
    Implements multiclass classification accuracy.
    """

    @staticmethod
    def _get_correct(output):
        """
        Returns the argmax of the output alongside dimension 1.
        """
        return torch.argmax(output, dim=1)

    def get_predictions_and_targets(
        self, targets: torch.Tensor, *outputs: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Takes output[0] as predictions and computes a discrete class
        using argmax. Returns standard dataset targets as well. Squeezes
        the first dimension of output and targets to get single vector.

        Args:
            targets (:class:`torch.Tensor`): ground truth
            outputs (List[:class:`torch.Tensor`]): outputs of the model

        Returns:
            A tuple of tensors (predicted_values, target_values)
        """
        pred = outputs[0]
        correct = self._get_correct(pred)

        if len(targets.shape) == 2:
            targets = targets.squeeze(dim=1)

        return correct, targets

    def compute_metric(
        self, targets: torch.Tensor, predictions: torch.Tensor
    ) -> torch.tensor:
        """
        Takes output[0] as predictions and computes a discrete class using
        argmax. Returns standard dataset targets as well. Squeezes the first
        dimension of output and targets to get single vector.

        Args:
            targets (:class:`torch.Tensor`): tensor of ground truth values
            predictions (:class:`torch.Tensor`):
                tensor of predictions of the model

        Returns:
            A tensor with the metric value
        """
        metric = (
            100.0 * (predictions == targets).sum().float() / targets.size(0)
        )
        return metric


class AllocatedGPUMemory(Metric):
    """Metric that reports current allocated CUDA memory (in MB)."""

    def get_predictions_and_targets(
        self, targets: torch.Tensor, *outputs: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Query the current allocated GPU memory.

        Args:
            targets (torch.Tensor): Unused.
            *outputs (List[torch.Tensor]): Unused.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A pair of identical 1D tensors
            containing the allocated GPU memory in megabytes (MB).

        Raises:
            RuntimeError: If CUDA is not available or not initialized.

        Side effects:
            Queries the CUDA runtime via :func:`torch.cuda.memory_allocated`.
        """
        gpu_mem = torch.tensor([torch.cuda.memory_allocated()]).float() / (
            1024 * 1024
        )
        return gpu_mem, gpu_mem

    def compute_metric(
        self, targets: torch.Tensor, predictions: torch.Tensor
    ) -> torch.tensor:
        """
        Compute the metric from predicted values.

        Args:
            targets (torch.Tensor): Unused (kept for API compatibility).
            predictions (torch.Tensor): Tensor containing memory values (MB).

        Returns:
            torch.Tensor: Mean of ``predictions``.
        """
        return predictions.mean()


class ToyMetric(Metric):
    r"""
    Implements a toy metric.
    """

    @staticmethod
    def _get_correct(output):
        """
        Returns the argmax of the output alongside dimension 1.
        """
        return torch.argmax(output, dim=1)

    def get_predictions_and_targets(
        self, targets: torch.Tensor, *outputs: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns output[0] and dataset targets

        Args:
            targets (:class:`torch.Tensor`): ground truth
            outputs (List[:class:`torch.Tensor`]): outputs of the model

        Returns:
            A tuple of tensors (predicted_values, target_values)
        """
        return outputs[0], targets

    def compute_metric(
        self, targets: torch.Tensor, predictions: torch.Tensor
    ) -> torch.tensor:
        """
        Computes a dummy score

        Args:
            targets (:class:`torch.Tensor`): tensor of ground truth values
            predictions (:class:`torch.Tensor`):
                tensor of predictions of the model

        Returns:
            A tensor with the metric value
        """
        metric = 100.0 * torch.ones(1)
        return metric


class SingleGraphMulticlassClassification(MulticlassClassification):
    r"""
    Wrapper around :class:`torch.nn.CrossEntropyLoss`
    """

    def get_predictions_and_targets(
        self, targets: torch.Tensor, *outputs: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract predictions/targets for single-graph node classification.

        Args:
            targets (torch.Tensor): Full target tensor for all nodes.
            *outputs (List[torch.Tensor]): Model outputs expected to be a tuple
                ``(o, embeddings, idxs)`` where ``idxs`` selects the nodes to
                evaluate (train or eval indices).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: ``(o, t)`` where ``o`` are the
            selected node logits and ``t`` are the corresponding targets.
        """
        # o and h have alredy been filtered by the model according to
        # required data split indexes
        o, _, idxs = outputs
        t = targets[idxs]
        return o, t


class SingleGraphMulticlassAccuracy(MulticlassAccuracy):
    r"""
    Wrapper around :class:`torch.nn.CrossEntropyLoss`
    """

    def get_predictions_and_targets(
        self, targets: torch.Tensor, *outputs: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract predicted classes/targets for single-graph node accuracy.

        Args:
            targets (torch.Tensor): Full target tensor for all nodes.
            *outputs (List[torch.Tensor]): Model outputs expected to be a tuple
                ``(o, embeddings, idxs)`` where ``idxs`` selects the nodes to
                evaluate (train or eval indices).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: ``(pred, t)`` where ``pred`` are
            the predicted classes and ``t`` are the corresponding targets.
        """
        # o and h have alredy been filtered by the model according to
        # required data split indexes
        o, _, idxs = outputs
        pred = self._get_correct(o)
        if len(targets.shape) == 2:
            targets = targets.squeeze(dim=1)
        t = targets[idxs]

        return pred, t
