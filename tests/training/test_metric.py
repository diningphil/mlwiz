"""Unit tests for metric callbacks.

Covers :class:`~mlwiz.training.callback.metric.Metric` and composite metrics such as ``AdditiveLoss`` and ``MultiScore``.
"""

from math import log
from typing import Tuple, List

import pytest
import torch

from mlwiz.training.callback.metric import (
    AdditiveLoss,
    MeanAbsoluteError,
    MeanSquareError,
    Metric,
    MulticlassAccuracy,
    MulticlassClassification,
    MultiScore,
    SingleGraphMulticlassAccuracy,
    SingleGraphMulticlassClassification,
    ToyMetric,
)
from mlwiz.training.event.state import State


class FakeMetric(Metric):
    r"""
    This is a fake metric class for testing purposes. It is designed to be used in machine learning workflows as a placeholder or a reference for implementing new metrics.

    Parameters:
        use_as_loss (bool, optional): Whether this metric should be used as a loss function. Defaults to False.
        reduction (str, optional): How the metric should be reduced. Supported values are 'mean' and 'sum'. Defaults to 'mean'.
        accumulate_over_epoch (bool, optional): Whether the metric should be computed over the whole dataset rather than averaged across minibatches. Defaults to True.
        force_cpu (bool, optional): Whether the metric should force execution on the CPU. Defaults to True.`
        device (str, optional): The device on which the metric should be executed. Defaults to 'cpu'.
        **kwargs: Additional keyword arguments to pass to the parent class.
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
        """
        Initialize the fake metric used by unit tests.

        Args:
            use_as_loss (bool): Whether to treat the metric as a loss.
            reduction (str): Reduction mode (passed through to :class:`Metric`).
            accumulate_over_epoch (bool): Whether to accumulate values across
                an epoch before computing the final metric.
            force_cpu (bool): Whether to move accumulated tensors to CPU.
            device (str): Device identifier.
            **kwargs: Unused extra keyword arguments.

        Side effects:
            Initializes a counter used to vary predictions across calls and a
            fixed ``num_nodes`` used by the synthetic prediction tensor.
        """
        super().__init__(
            use_as_loss=use_as_loss,
            reduction=reduction,
            accumulate_over_epoch=accumulate_over_epoch,
            force_cpu=force_cpu,
            device=device,
            **kwargs,
        )
        self.called = 0
        self.num_nodes = 20

    @property
    def name(self) -> str:
        """
        Return the display name of the metric.

        Returns:
            str: ``"Fake Metric"``.
        """
        return "Fake Metric"

    def get_predictions_and_targets(
        self, targets: torch.Tensor, *outputs: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get predictions and targets that will be passed to compute_metric.

        Parameters:
            targets (torch.Tensor): The target values.
            *outputs: Output of the model.

        Returns:
            tuple: A tuple containing the predictions and targets.
        """
        pred = torch.arange(self.num_nodes).float() + float(self.called)
        return pred, torch.zeros(1)

    def compute_metric(
        self, targets: torch.Tensor, predictions: torch.Tensor
    ) -> torch.tensor:
        """
        Compute the metric value based on the targets and predictions.

        Parameters:
            targets (torch.Tensor): The target values.
            predictions (torch.Tensor): The predicted values.

        Returns:
            torch.tensor: The computed metric value.
        """
        return predictions.mean()


def test_epoch_accumulated_score_is_exposed_when_step_logging_is_enabled():
    """Step logging should not require disabling exact epoch aggregation."""
    metric = FakeMetric(use_as_loss=False, accumulate_over_epoch=True)
    state = State(model=None, optimizer=None, device="cpu")
    state.update(
        batch_outputs=(torch.zeros(2, 1),),
        batch_targets=torch.zeros(2),
        batch_score=None,
        log_step_metrics=True,
    )
    metric.on_training_epoch_start(state)
    metric.on_training_batch_start(state)

    metric.on_compute_metrics(state)

    assert state.batch_score[metric.name].item() == pytest.approx(9.5)
    assert len(metric.y_pred[metric.name]) == 1


@pytest.fixture
def fake_metric():
    """
    Provide a factory function that constructs :class:`FakeMetric` instances.

    Returns:
        Callable[[bool, str, bool, bool], FakeMetric]: Initializer accepting
        ``(use_as_loss, reduction, accumulate_over_epoch, force_cpu)``.
    """

    def metric_init_fun(
        use_as_loss, reduction, accumulate_over_epoch, force_cpu
    ):
        """
        Construct a :class:`FakeMetric` with the provided flags.

        Args:
            use_as_loss (bool): Whether to treat the metric as a loss.
            reduction (str): Reduction mode.
            accumulate_over_epoch (bool): Whether to accumulate over the epoch.
            force_cpu (bool): Whether to force accumulation on CPU.

        Returns:
            FakeMetric: Configured fake metric instance.
        """
        return FakeMetric(
            use_as_loss, reduction, accumulate_over_epoch, force_cpu
        )

    # Return how many times the fake metric will be summed over
    return metric_init_fun


def test_metric(fake_metric):
    """
    Check that batch/epoch loss/scores are correctly computed in terms of
    averaging over batches or over the entire loss
    """
    # repetition serves to deal with additive loss, where the same mocked
    # loss will be summed over many times

    reduction = "mean"  # not necessary in this test
    for use_as_loss in [False, True]:
        for accumulate_over_epoch in [False, True]:
            for force_cpu in [False, True]:
                metric = fake_metric(
                    use_as_loss, reduction, accumulate_over_epoch, force_cpu
                )
                for num_batch_calls in [1, 10]:
                    for ep_start, ba_start, forw, comp_met, ba_end, ep_end in [
                        (
                            metric.on_training_epoch_start,
                            metric.on_training_batch_start,
                            metric.on_forward,
                            metric.on_compute_metrics,
                            metric.on_training_batch_end,
                            metric.on_training_epoch_end,
                        ),
                        (
                            metric.on_eval_epoch_start,
                            metric.on_eval_batch_start,
                            metric.on_forward,
                            metric.on_compute_metrics,
                            metric.on_eval_batch_end,
                            metric.on_eval_epoch_end,
                        ),
                    ]:
                        # counter used to make the score change a bit
                        metric.called = 0.0

                        num_nodes = metric.num_nodes
                        state = State(model=None, optimizer=None, device="cpu")
                        state.batch_outputs = (torch.ones(1), torch.ones(1))
                        state.batch_targets = (torch.ones(1), torch.ones(1))

                        # Simulate training epoch
                        ep_start(state)

                        for batch in range(num_batch_calls):
                            state.update(batch_loss=None)
                            state.update(batch_score=None)

                            ba_start(state)

                            forw(state)

                            comp_met(state)

                            ba_end(state)

                            # change a bit the next score
                            metric.called += 1

                        ep_end(state)

                        expected_results = [
                            torch.arange(num_nodes) + float(i)
                            for i in range(num_batch_calls)
                        ]
                        if accumulate_over_epoch:
                            expected_results = torch.cat(expected_results)
                        else:
                            # for each batch compute the average score and then
                            # average again
                            expected_results = torch.stack(
                                expected_results,
                                dim=0,
                            )
                            # average resuls for each individual batch
                            expected_results = expected_results.mean(dim=1)

                        epoch = (
                            state.epoch_loss
                            if use_as_loss
                            else state.epoch_score
                        )
                        assert epoch[metric.name] == expected_results.mean()


class FakeAdditiveLoss(AdditiveLoss):
    """
    A fake Additive Loss class for testing purposes.

    Args:
        use_as_loss (bool, optional): Whether to use this loss as a loss function. Defaults to False.
        reduction (str, optional): How to reduce the loss. Options are "mean", "sum", or "none". Defaults to "mean".
        accumulate_over_epoch (bool, optional): Whether to accumulate the loss over an epoch. Defaults to True.
        force_cpu (bool, optional): Whether to force the loss to be calculated on the CPU. Defaults to True.
        device (str, optional): The device to use for the loss calculation. Defaults to "cpu".
        **losses: Additional keyword arguments to pass to the parent class.
    """

    def __init__(
        self,
        use_as_loss: bool = False,
        reduction: str = "mean",
        accumulate_over_epoch: bool = True,
        force_cpu: bool = True,
        device: str = "cpu",
        **losses,
    ):
        """
        Initialize the fake additive loss used by unit tests.

        Args:
            use_as_loss (bool): Whether to use this metric as a loss.
            reduction (str): Reduction mode (passed through to :class:`Metric`).
            accumulate_over_epoch (bool): Whether to accumulate values across
                an epoch before computing the final loss.
            force_cpu (bool): Whether to move accumulated tensors to CPU.
            device (str): Device identifier.
            **losses: Loss specifications forwarded to :class:`AdditiveLoss`.

        Side effects:
            Initializes a counter used to vary predictions across calls and a
            fixed ``num_nodes`` used by the synthetic prediction tensor.
        """
        super().__init__(
            use_as_loss=use_as_loss,
            reduction=reduction,
            accumulate_over_epoch=accumulate_over_epoch,
            force_cpu=force_cpu,
            device=device,
            **losses,
        )
        self.called = 0
        self.num_nodes = 20

    @property
    def name(self) -> str:
        """
        The name of the loss.

        Returns:
            str: The name of the loss.
        """
        return "Fake Additive Loss"


@pytest.fixture
def fake_additive_loss():
    """
    Provide a factory function that constructs :class:`FakeAdditiveLoss` instances.

    Returns:
        Callable[[bool, str, bool, bool], FakeAdditiveLoss]: Initializer accepting
        ``(use_as_loss, reduction, accumulate_over_epoch, force_cpu)``.
    """

    def metric_init_fun(
        use_as_loss, reduction, accumulate_over_epoch, force_cpu
    ):
        """
        Construct a :class:`FakeAdditiveLoss` with three fake component losses.

        Args:
            use_as_loss (bool): Whether to treat the metric as a loss.
            reduction (str): Reduction mode.
            accumulate_over_epoch (bool): Whether to accumulate over the epoch.
            force_cpu (bool): Whether to force accumulation on CPU.

        Returns:
            FakeAdditiveLoss: Configured fake additive loss instance.
        """
        return FakeAdditiveLoss(
            use_as_loss,
            reduction,
            accumulate_over_epoch,
            force_cpu,
            loss1="tests.training.test_metric.FakeMetric",
            loss2="tests.training.test_metric.FakeMetric",
            loss3="tests.training.test_metric.FakeMetric",
        )

    # Return how many times the fake metric will be summed over
    return metric_init_fun


def test_additive_loss(fake_additive_loss):
    """
    Check that batch/epoch loss/scores are correctly computed in terms of
    averaging over batches or over the entire loss
    """
    # repetition serves to deal with additive loss, where the same mocked
    # loss will be summed over many times

    reduction = "mean"  # not necessary in this test
    for use_as_loss in [True]:
        for accumulate_over_epoch in [False, True]:
            for force_cpu in [False, True]:
                metric = fake_additive_loss(
                    use_as_loss, reduction, accumulate_over_epoch, force_cpu
                )
                for num_batch_calls in [1, 10]:
                    for ep_start, ba_start, forw, comp_met, ba_end, ep_end in [
                        (
                            metric.on_training_epoch_start,
                            metric.on_training_batch_start,
                            metric.on_forward,
                            metric.on_compute_metrics,
                            metric.on_training_batch_end,
                            metric.on_training_epoch_end,
                        ),
                        (
                            metric.on_eval_epoch_start,
                            metric.on_eval_batch_start,
                            metric.on_forward,
                            metric.on_compute_metrics,
                            metric.on_eval_batch_end,
                            metric.on_eval_epoch_end,
                        ),
                    ]:
                        # counter used to make the score change a bit
                        for m in metric.losses:
                            m.called = 0.0

                        num_nodes = metric.num_nodes
                        state = State(model=None, optimizer=None, device="cpu")
                        state.batch_outputs = (torch.ones(1), torch.ones(1))
                        state.batch_targets = (torch.ones(1), torch.ones(1))

                        # Simulate training epoch
                        ep_start(state)

                        for batch in range(num_batch_calls):
                            state.update(batch_loss=None)
                            state.update(batch_score=None)

                            ba_start(state)

                            forw(state)

                            comp_met(state)

                            ba_end(state)

                            # change a bit the next score
                            for m in metric.losses:
                                m.called += 1.0

                        ep_end(state)

                        expected_results = [
                            (torch.arange(num_nodes) + float(i)) * 3.0
                            for i in range(num_batch_calls)
                        ]
                        if accumulate_over_epoch:
                            expected_results = torch.cat(expected_results)
                        else:
                            # for each batch compute the average score and then
                            # average again
                            expected_results = torch.stack(
                                expected_results,
                                dim=0,
                            )
                            # average resuls for each individual batch
                            expected_results = expected_results.mean(dim=1)

                        epoch = (
                            state.epoch_loss
                            if use_as_loss
                            else state.epoch_score
                        )
                        assert epoch[metric.name] == expected_results.mean()


class FakeMultiScore(MultiScore):
    """
    A Fake Multi Score class that simulates the MultiScore class with additional properties and methods.

    Parameters:
        use_as_loss (bool): If True, the score is used as a loss.
        reduction (str): The reduction method for the scores.
        accumulate_over_epoch (bool): If True, the scores are accumulated over an epoch.
        force_cpu (bool): If True, the scores are forced to be on the CPU.
        device (str): The device to use for the scores.
        main_scorer (Metric): The main scorer for the scores.
        **extra_scorers (dict): Additional scorers to be used.
    """

    def __init__(
        self,
        use_as_loss: bool = False,
        reduction: str = "mean",
        accumulate_over_epoch: bool = True,
        force_cpu: bool = True,
        device: str = "cpu",
        main_scorer: Metric = None,
        **extra_scorers,
    ):
        """
        Initialize the fake multi-score metric used by unit tests.

        Args:
            use_as_loss (bool): Whether to treat the metric as a loss.
                Must be ``False`` for :class:`MultiScore`.
            reduction (str): Reduction mode (passed through to :class:`Metric`).
            accumulate_over_epoch (bool): Whether to accumulate values across
                an epoch before computing the final score.
            force_cpu (bool): Whether to move accumulated tensors to CPU.
            device (str): Device identifier.
            main_scorer (Metric | str | dict): Main scorer specification passed
                through to :class:`MultiScore`.
            **extra_scorers: Additional scorer specifications.

        Side effects:
            Initializes a counter used to vary predictions across calls and a
            fixed ``num_nodes`` used by the synthetic prediction tensor.
        """
        super().__init__(
            use_as_loss=use_as_loss,
            reduction=reduction,
            accumulate_over_epoch=accumulate_over_epoch,
            force_cpu=force_cpu,
            device=device,
            main_scorer=main_scorer,
            **extra_scorers,
        )
        self.called = 0
        self.num_nodes = 20

    @property
    def name(self) -> str:
        """
        Returns the name of the score.

        Returns:
            str: The name of the score.
        """
        return "Fake Multi Score"


@pytest.fixture
def fake_multi_score():
    """
    Provide a factory function that constructs :class:`FakeMultiScore` instances.

    Returns:
        Callable[[bool, str, bool, bool], FakeMultiScore]: Initializer accepting
        ``(use_as_loss, reduction, accumulate_over_epoch, force_cpu)``.
    """

    def metric_init_fun(
        use_as_loss, reduction, accumulate_over_epoch, force_cpu
    ):
        """
        Construct a :class:`FakeMultiScore` with three fake scorers.

        Args:
            use_as_loss (bool): Whether to treat the metric as a loss.
            reduction (str): Reduction mode.
            accumulate_over_epoch (bool): Whether to accumulate over the epoch.
            force_cpu (bool): Whether to force accumulation on CPU.

        Returns:
            FakeMultiScore: Configured fake multi-score instance.
        """
        return FakeMultiScore(
            use_as_loss,
            reduction,
            accumulate_over_epoch,
            force_cpu,
            main_scorer="tests.training.test_metric.FakeMetric",
            score2="tests.training.test_metric.FakeMetric",
            score3="tests.training.test_metric.FakeMetric",
        )

    # Return how many times the fake metric will be summed over
    return metric_init_fun


def test_multi_score(fake_multi_score):
    """
    Check that batch/epoch loss/scores are correctly computed in terms of
    averaging over batches or over the entire loss
    """
    # repetition serves to deal with additive loss, where the same mocked
    # loss will be summed over many times

    reduction = "mean"  # not necessary in this test
    for use_as_loss in [False]:
        for accumulate_over_epoch in [False, True]:
            for force_cpu in [False, True]:
                metric = fake_multi_score(
                    use_as_loss, reduction, accumulate_over_epoch, force_cpu
                )
                for num_batch_calls in [1, 10]:
                    for ep_start, ba_start, forw, comp_met, ba_end, ep_end in [
                        (
                            metric.on_training_epoch_start,
                            metric.on_training_batch_start,
                            metric.on_forward,
                            metric.on_compute_metrics,
                            metric.on_training_batch_end,
                            metric.on_training_epoch_end,
                        ),
                        (
                            metric.on_eval_epoch_start,
                            metric.on_eval_batch_start,
                            metric.on_forward,
                            metric.on_compute_metrics,
                            metric.on_eval_batch_end,
                            metric.on_eval_epoch_end,
                        ),
                    ]:
                        # counter used to make the score change a bit
                        for s in metric.scores:
                            s.called = 0.0

                        num_nodes = metric.num_nodes
                        state = State(model=None, optimizer=None, device="cpu")
                        state.batch_outputs = (torch.ones(1), torch.ones(1))
                        state.batch_targets = (torch.ones(1), torch.ones(1))

                        # Simulate training epoch
                        ep_start(state)

                        for batch in range(num_batch_calls):
                            state.update(batch_loss=None)
                            state.update(batch_score=None)

                            ba_start(state)

                            forw(state)

                            comp_met(state)

                            ba_end(state)

                            # change a bit the next score
                            for s in metric.scores:
                                s.called += 1.0

                        ep_end(state)

                        expected_results = [
                            torch.arange(num_nodes) + float(i)
                            for i in range(num_batch_calls)
                        ]
                        if accumulate_over_epoch:
                            expected_results = torch.cat(expected_results)
                        else:
                            # for each batch compute the average score and then
                            # average again
                            expected_results = torch.stack(
                                expected_results,
                                dim=0,
                            )
                            # average resuls for each individual batch
                            expected_results = expected_results.mean(dim=1)

                        epoch = (
                            state.epoch_loss
                            if use_as_loss
                            else state.epoch_score
                        )
                        result = epoch[metric.get_main_metric_name()]
                        assert result == expected_results.mean()


LOGITS = torch.tensor([[log(3), 0.0], [0.0, -1000.0], [0.0, 0.0]])


@pytest.mark.parametrize(
    "metric_class,targets,outputs,expected",
    [
        (MeanSquareError, [[0.0], [1.0]], ([[1.0], [4.0]],), 5.0),
        (MeanAbsoluteError, [0.0, 1.0], ([[1.0], [4.0]],), 2.0),
        (MulticlassClassification, [1, 0, 0], (LOGITS,), log(8) / 3),
        (MulticlassAccuracy, [1, 0, 0], (LOGITS,), 200 / 3),
        (MulticlassAccuracy, [[1], [0], [0]], (LOGITS,), 200 / 3),
        # Only the last three nodes are evaluated.
        (
            SingleGraphMulticlassClassification,
            [1, 1, 0, 0],
            (LOGITS, None, [1, 2, 3]),
            log(8) / 3,
        ),
        (
            SingleGraphMulticlassAccuracy,
            [[1], [1], [0], [0]],
            (LOGITS, None, [1, 2, 3]),
            200 / 3,
        ),
        (ToyMetric, [0], ([[1.0]],), 100.0),
    ],
)
def test_value_of_each_metric(metric_class, targets, outputs, expected):
    """Compare each metric with a value computed by hand."""
    metric = metric_class()
    outputs = [torch.as_tensor(o) if o is not None else o for o in outputs]
    predictions, targets = metric.get_predictions_and_targets(
        torch.tensor(targets), *outputs
    )
    value = metric.compute_metric(targets, predictions).item()
    assert value == pytest.approx(expected)


def test_additive_loss_adds_weighted_losses():
    """Each loss can have its own arguments and its own weight."""
    path = "mlwiz.training.callback.metric"
    loss = AdditiveLoss(
        use_as_loss=True,
        losses_weights={"MeanSquareError": 0.5, "MeanAbsoluteError": 2.0},
        first={
            "class_name": f"{path}.MeanSquareError",
            "args": {"reduction": "sum"},
        },
        second=f"{path}.MeanAbsoluteError",
    )
    targets, predictions = torch.tensor([0.0, 1.0]), torch.tensor([1.0, 4.0])
    # Squares: 1 + 9 (sum); absolute values: (1 + 3) / 2 (mean)
    expected = 0.5 * 10 + 2 * 2
    assert loss.compute_metric(targets, predictions) == expected
    batch = loss.forward(targets, predictions.unsqueeze(1))
    assert batch == {
        "AdditiveLoss": expected,
        "MeanSquareError": 0.5 * 10,
        "MeanAbsoluteError": 2 * 2,
    }


@pytest.mark.parametrize("use_as_loss", [True, False])
def test_snapshots_of_a_batch_are_added(use_as_loss):
    """Temporal models compute their metrics several times in a batch."""
    metric = MeanSquareError(
        use_as_loss=use_as_loss, accumulate_over_epoch=False
    )
    state = State(model=None, optimizer=None, device="cpu")
    state.update(batch_loss=None, batch_score=None)
    metric.on_eval_epoch_start(state)
    metric.on_eval_batch_start(state)
    for prediction in (1.0, 3.0):
        state.update(
            batch_outputs=(torch.tensor([[prediction]]),),
            batch_targets=torch.tensor([0.0]),
        )
        metric.on_compute_metrics(state)
    batch = state.batch_loss if use_as_loss else state.batch_score
    assert batch == {"MeanSquareError": 10.0}

    metric.on_eval_batch_end(state)
    metric.on_eval_epoch_end(state)
    epoch = state.epoch_loss if use_as_loss else state.epoch_score
    assert epoch == {"MeanSquareError": 5.0}


def test_additive_loss_of_the_same_class_with_different_arguments():
    """The epoch loss is the sum of both losses, as in each batch."""
    name = "mlwiz.training.callback.metric.MulticlassClassification"
    loss = AdditiveLoss(use_as_loss=True, first=name, second=name)
    loss.losses[1].metric = torch.nn.CrossEntropyLoss(label_smoothing=0.5)
    state = State(model=None, optimizer=None, device="cpu")
    state.batch_outputs = (torch.tensor([[2.0, 0.0], [0.0, 1.0]]),)
    state.batch_targets = torch.tensor([0, 0])
    state.update(batch_loss=None)

    loss.on_training_epoch_start(state)
    loss.on_training_batch_start(state)
    loss.on_compute_metrics(state)
    batch_loss = state.batch_loss[loss.name]
    loss.on_training_batch_end(state)
    loss.on_training_epoch_end(state)

    assert torch.isclose(state.epoch_loss[loss.name], batch_loss)


@pytest.mark.parametrize("name", ["main_loss", "main_score"])
def test_names_of_the_main_metrics_are_reserved(name, monkeypatch):
    """No metric can take them, also inside a combination of metrics."""
    path = "mlwiz.training.callback.metric.ToyMetric"
    metrics = [
        ToyMetric(use_as_loss=True),
        ToyMetric(use_as_loss=False),
        MultiScore(use_as_loss=False, main_scorer=path),
        AdditiveLoss(use_as_loss=True, first=path),
    ]
    for metric in metrics:
        metric.on_training_epoch_start(None)

    monkeypatch.setattr(ToyMetric, "name", name)
    for metric in metrics:
        with pytest.raises(ValueError, match=f"cannot be called '{name}'"):
            metric.on_training_epoch_start(None)
        with pytest.raises(ValueError, match=f"cannot be called '{name}'"):
            metric.on_eval_epoch_start(None)
