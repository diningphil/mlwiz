"""Training and evaluation loop implementation.

Defines :class:`~mlwiz.training.engine.TrainingEngine` and helpers for checkpointing, metric reporting, and batching.
"""

import os
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Tuple, Optional

import time
import torch
from torch.utils.data.distributed import DistributedSampler
from torch_geometric.loader import DataLoader

from mlwiz.exceptions import TerminationRequested
from mlwiz.log.logger import Logger
from mlwiz.model.interface import ModelInterface
from mlwiz.static import (
    BATCH,
    BATCH_PROGRESS,
    BEST_CHECKPOINT_FILENAME,
    BEST_EPOCH,
    BEST_OPTIMIZER_CHECKPOINT_FILENAME,
    CUMULATIVE_UNSENT_DELTA,
    EPOCH,
    LAST_CHECKPOINT_FILENAME,
    LAST_OPTIMIZER_CHECKPOINT_FILENAME,
    LAST_RUN_ELAPSED_TIME,
    LOSSES,
    MAIN_LOSS,
    MAIN_SCORE,
    MODE,
    MODEL_STATE,
    OPTIMIZER_STATE,
    RUN_COMPLETED,
    RUN_PROGRESS,
    SCALER_STATE,
    SCHEDULER_STATE,
    SCORES,
    START_CONFIG,
    STOP_TRAINING,
    TEST,
    TIME_DELTA,
    TOTAL_BATCHES,
    TOTAL_EPOCHS,
    TRAINING,
    VALIDATION,
)
from mlwiz.training.callback.early_stopping import EarlyStopper
from mlwiz.training.callback.engine_callback import EngineCallback
from mlwiz.training.callback.gradient_clipping import GradientClipper
from mlwiz.training.callback.metric import Metric
from mlwiz.training.callback.optimizer import Optimizer
from mlwiz.training.callback.plotter import Plotter
from mlwiz.training.callback.scheduler import Scheduler
from mlwiz.training.event.dispatcher import EventDispatcher
from mlwiz.training.event.handler import EventHandler
from mlwiz.training.event.state import State
from mlwiz.training.profiler import Profiler
from mlwiz.training.util import record_model_graph_input_spec
from mlwiz.training.distributed import (
    dist_is_initialized as _dist_is_initialized,
    is_main_process as _is_main_process,
    unwrap_model as _unwrap_model,
)
from mlwiz.util import s2c
from copy import deepcopy


def fmt(x, decimals=2, sci_decimals=2):
    """Format number with fixed-point unless it's small, then scientific."""
    thresh = 10 ** (-decimals - 1)
    x = float(x)
    if x == 0.0:
        return f"{0:.{decimals}f}"
    if abs(x) < thresh:
        return f"{x:.{sci_decimals}e}"
    return f"{x:.{decimals}f}"


class TrainingEngine(EventDispatcher):
    """
    This is the most important class when it comes to training a model.
    It implements the :class:`~mlwiz.training.event.dispatcher.EventDispatcher`
    interface, which means that after registering some callbacks in a
    given order, it will proceed to trigger specific events that
    will result in the shared :class:`~mlwiz.training.event.state.State`
    object being updated by the callbacks. Callbacks implement the EventHandler
    interface, and they receive the shared State object when any event is
    triggered. Knowing the order in which
    callbacks are called is important.
    The order is:

    * loss function
    * score function
    * gradient clipper
    * optimizer
    * early stopper
    * scheduler
    * plotter

    Args:
        engine_callback
            (Callable[...,
            :class:`~mlwiz.training.callback.engine_callback.EngineCallback`]):
            the engine callback object to be used for data fetching and
            checkpoints (or even other purposes if necessary)
        model (:class:`~mlwiz.model.interface.ModelInterface`):
            the model to be trained
        loss (:class:`~mlwiz.training.callback.metric.Metric`):
            the loss to be used
        optimizer (:class:`~mlwiz.training.callback.optimizer.Optimizer`):
            the optimizer to be used
        scorer (:class:`~mlwiz.training.callback.metric.Metric`):
            the score to be used
        scheduler (:class:`~mlwiz.training.callback.scheduler.Scheduler`):
            the scheduler to be used Default is ``None``.
        early_stopper
            (:class:`~mlwiz.training.callback.early_stopping.EarlyStopper`):
                the early stopper to be used. Default is ``None``.
        gradient_clipper
            (:class:`~mlwiz.training.callback.gradient_clipper.GradientClipper`
            ): the gradient clipper to be used. Default is ``None``.
        device (str): the device on which to train. Default is ``cpu``.
        plotter (:class:`~mlwiz.training.callback.plotter.Plotter`):
            the plotter to be used. Default is ``None``.
        exp_path (str): the path of the experiment folder.
            Default is ``None`` but it is always instantiated.
        evaluate_every (int): the frequency of logging epoch results.
            Default is ``1``.
        eval_training (bool): whether to re-evaluate loss and scores on the
            training set after a training epoch. Defaults to False.
        skip_final_training_validation_inference (bool): whether to reuse
            best-epoch training and validation metrics instead of running
            final inference when an early stopper is configured. Defaults to
            ``False``.
        eval_test_every_epoch (bool): whether to evaluate loss and scores on
            the test set (if available) after each training epoch. Defaults to
            False because one should not care about test performance until the
            very end of risk assessment. However, set this to True if you want
            to log test metrics during training.
        store_last_checkpoint (bool): whether to store a checkpoint at
            the end of each epoch. Allows to resume training from last epoch.
            Default is ``False``.
        store_log_every_N_epochs (int): flush buffered experiment logs to disk
            every ``N`` epochs. Remaining buffered logs are always flushed on
            termination and at the end of training. Default is ``1``.
    """

    cumulative_batch_unsent_time: float = 0.0
    cumulative_epoch_unsent_time: float = 0.0

    def __init__(
        self,
        engine_callback: Callable[..., EngineCallback],
        model: ModelInterface,
        loss: Metric,
        optimizer: Optimizer,
        scorer: Metric,
        scheduler: Scheduler = None,
        early_stopper: EarlyStopper = None,
        gradient_clipper: GradientClipper = None,
        device: str = "cpu",
        plotter: Plotter = None,
        exp_path: str = None,
        evaluate_every: int = 1,
        eval_training: bool = False,
        skip_final_training_validation_inference: bool = False,
        eval_test_every_epoch: bool = False,
        store_last_checkpoint: bool = False,
        store_log_every_N_epochs: int = 1,
        mixed_precision: bool = False,
        mixed_precision_dtype: str = "torch.float16",
    ):
        """
        Initialize the training engine and register event callbacks.

        Args:
            engine_callback (Callable[..., EngineCallback]): Callback class used
                for data fetching, forward pass, and checkpointing.
            model (ModelInterface): Model to train.
            loss (Metric): Metric used as loss (``use_as_loss=True``).
            optimizer (Optimizer): Optimizer callback.
            scorer (Metric): Metric used as score (``use_as_loss=False``).
            scheduler (Scheduler, optional): Learning-rate scheduler callback.
            early_stopper (EarlyStopper, optional): Early stopping callback.
            gradient_clipper (GradientClipper, optional): Gradient clipping
                callback.
            device (str): Device identifier (e.g., ``'cpu'`` or ``'cuda:0'``).
            plotter (Plotter, optional): Plotting callback.
            exp_path (str, optional): Experiment output folder used by some
                callbacks for logging and checkpoints.
            evaluate_every (int): Frequency (in epochs) at which epoch-level
                results are reported/logged.
            eval_training (bool): Whether to re-evaluate loss/score on the
                training set after each epoch.
            skip_final_training_validation_inference (bool): Whether to reuse
                the early stopper's best-epoch training and validation metrics
                instead of performing final inference on those splits.
            eval_test_every_epoch (bool): Whether to evaluate on the test set
                after each epoch (if available).
            store_last_checkpoint (bool): Whether to store a checkpoint at the
                end of each epoch.
            store_log_every_N_epochs (int): Flush buffered log lines to disk
                every ``N`` epochs.
            mixed_precision (bool): Whether to enable torch AMP autocast for
                training/evaluation on CUDA/CPU.
            mixed_precision_dtype (str): Dotted path to a ``torch.dtype``
                (for example ``torch.float16`` or ``torch.bfloat16``). When
                AMP runs on CPU and ``torch.float16`` is requested, it is
                automatically promoted to ``torch.bfloat16``.

        Side effects:
            Registers all non-``None`` callbacks (loss, scorer, optimizer, etc.)
            plus an engine callback, and initializes the shared
            :class:`~mlwiz.training.event.state.State`.
        """
        super().__init__()

        self.engine_callback = engine_callback
        self.model = model
        self.loss_fun = loss
        self.optimizer = optimizer
        self.score_fun = scorer
        self.scheduler = scheduler
        self.early_stopper = early_stopper
        self.gradient_clipper = gradient_clipper
        self.device = device
        self.plotter = plotter
        self.exp_path = exp_path
        self.evaluate_every = evaluate_every
        self.eval_training = eval_training
        self.skip_final_training_validation_inference = (
            skip_final_training_validation_inference
        )
        self.eval_test_every_epoch = eval_test_every_epoch
        self.store_last_checkpoint = store_last_checkpoint
        self.store_log_every_N_epochs = store_log_every_N_epochs
        self.mixed_precision = mixed_precision
        self.mixed_precision_dtype = mixed_precision_dtype
        self.amp_dtype = s2c(self.mixed_precision_dtype)
        if not isinstance(self.amp_dtype, torch.dtype):
            raise TypeError(
                "`mixed_precision_dtype` must resolve to a torch.dtype, "
                f"got {type(self.amp_dtype)} from '{self.mixed_precision_dtype}'."
            )
        self.amp_device_type = self.device.split(":")[0]
        if self.amp_device_type == "cpu" and self.amp_dtype == torch.float16:
            self.amp_dtype = torch.bfloat16
        self.use_mixed_precision = (
            self.mixed_precision and self.amp_device_type in ("cuda", "cpu")
        )
        self.grad_scaler = (
            torch.amp.GradScaler("cuda")
            if self.use_mixed_precision
            and self.amp_device_type == "cuda"
            and self.amp_dtype == torch.float16
            else None
        )
        self.training = False
        self.logger = None

        self._total_batches = None
        self._should_terminate = None
        self._model_graph_input_spec_recorded = False

        self.profiler = Profiler(threshold=1e-5)
        self._pending_log_lines = []

        if (
            not isinstance(self.store_log_every_N_epochs, int)
            or self.store_log_every_N_epochs <= 0
        ):
            raise ValueError(
                "`store_log_every_N_epochs` must be a positive integer."
            )

        # Now register the callbacks (IN THIS ORDER, KNOWN TO THE USER)
        # Decorate with a profiler
        self.callbacks = [
            self.profiler(c)
            for c in [
                self.loss_fun,
                self.score_fun,
                self.gradient_clipper,
                self.optimizer,
                self.early_stopper,
                self.scheduler,
                self.plotter,
            ]
            if c is not None
        ]  # filter None callbacks

        # Add an Engine specific callback to profile different passages of
        # _loop
        self.callbacks.append(
            self.profiler(
                self.engine_callback(
                    store_last_checkpoint=self.store_last_checkpoint
                )
            )
        )

        for c in self.callbacks:
            self.register(c)

        self.state = State(
            self.model, self.optimizer, self.device
        )  # Initialize the state
        self.state.update(
            exp_path=self.exp_path,
            grad_scaler=self.grad_scaler,
            scaler_state=None,
        )

    def _buffer_log(self, msg, logger: Logger):
        """
        Buffer one log line in memory for periodic disk flushes.
        """
        if logger is None or not _is_main_process():
            return
        self._pending_log_lines.append(msg)

    def _flush_buffered_logs(self, logger: Logger):
        """
        Flush buffered log lines to disk.
        """
        if logger is None or not _is_main_process():
            self._pending_log_lines.clear()
            return
        for line in self._pending_log_lines:
            logger.log(line)
        self._pending_log_lines.clear()

    def _check_termination(self):
        """
        Raises if an external termination has been requested.
        """
        if self._should_terminate is None:
            return
        try:
            should_stop = self._should_terminate()
        except TerminationRequested:
            raise
        except Exception:
            return
        if should_stop:
            raise TerminationRequested("Termination requested.")

    def set_device(self):
        """
        Moves the model and the loss metric to the proper device.
        """
        if not isinstance(
            self.model, torch.nn.parallel.DistributedDataParallel
        ):
            self.model.to(self.device)
        self.loss_fun.to(self.device)

    def set_training_mode(self):
        """
        Sets the model and the internal state in ``TRAINING`` mode
        """
        self.model.train()
        self.training = True

    def set_eval_mode(self):
        """
        Sets the model and the internal state in ``EVALUATION`` mode
        """
        self.model.eval()
        self.training = False

    def _loop_helper(self):
        """
        Helper function that loops over the data.
        """
        # Move data to device
        data = self.state.batch_input
        x = data[0].to(self.device)
        targets = data[1].to(self.device)

        # Helpful when you need to access again the input batch, e.g for some
        # continual learning strategy
        self.state.update(batch_input=x)
        self.state.update(batch_targets=targets)

        # Reset batch_loss and batch_score states
        self.state.update(batch_loss=None)
        self.state.update(batch_score=None)

        if self.training:
            self._dispatch(EventHandler.ON_TRAINING_BATCH_START, self.state)
        else:
            self._dispatch(EventHandler.ON_EVAL_BATCH_START, self.state)

        autocast_cm = (
            torch.amp.autocast(
                device_type=self.amp_device_type,
                dtype=self.amp_dtype,
            )
            if self.use_mixed_precision
            else nullcontext()
        )
        with autocast_cm:
            # Save only data-free tensor metadata for the optional dashboard
            # operator graph.  Capture before custom forward callbacks can
            # mutate the input, and let only rank zero write the run folder.
            if _is_main_process() and not getattr(
                self, "_model_graph_input_spec_recorded", False
            ):
                record_model_graph_input_spec(
                    self.state.exp_path,
                    self.state.batch_input,
                    model=_unwrap_model(self.state.model),
                )
                self._model_graph_input_spec_recorded = True
            self._dispatch(EventHandler.ON_FORWARD, self.state)

            self._dispatch(EventHandler.ON_COMPUTE_METRICS, self.state)

        if self.training:
            self._dispatch(EventHandler.ON_BACKWARD, self.state)
            self._dispatch(EventHandler.ON_TRAINING_BATCH_END, self.state)
        else:
            self._dispatch(EventHandler.ON_EVAL_BATCH_END, self.state)

    # loop over all data (i.e. computes an epoch)
    def _loop(
        self, loader: DataLoader, _notify_progress: Callable[[str, dict], None]
    ):
        """
        Main method that computes a pass over the dataset using the data
        loader provided.

        Args:
            loader (:class:`torch_geometric.loader.DataLoader`):
                the loader to be used
        """
        # Reset epoch state (DO NOT REMOVE)
        self.state.update(epoch_loss=None)
        self.state.update(epoch_score=None)
        self.state.update(loader_iterable=iter(loader))

        # Loop over data
        total_batches = len(loader)
        self._total_batches = total_batches
        batch_progress_time = time.time()
        for id_batch in range(total_batches):
            self._check_termination()
            self.state.update(id_batch=id_batch)
            # EngineCallback will store fetched data in state.batch_input
            self._dispatch(EventHandler.ON_FETCH_DATA, self.state)

            self._loop_helper()

            batch_progress_time_delta = time.time() - batch_progress_time

            if (
                batch_progress_time_delta >= TIME_DELTA
                or self.cumulative_batch_unsent_time > CUMULATIVE_UNSENT_DELTA
            ):
                # Batch has completed
                _notify_progress(
                    BATCH_PROGRESS,
                    {
                        EPOCH: self.state.epoch + 1,
                        TOTAL_EPOCHS: self.state.total_epochs,
                        BATCH: id_batch + 1,
                        TOTAL_BATCHES: total_batches,
                        "message": f"{deepcopy(self.state.set.capitalize())} Progress",
                    },
                )
                # reset
                self.cumulative_batch_unsent_time = 0.0
            else:
                self.cumulative_batch_unsent_time += batch_progress_time_delta

            batch_progress_time = time.time()

    def _train(self, loader, _notify_progress: Callable[[str, dict], None]):
        """
        Implements a loop over the data in training mode
        """
        self.set_training_mode()

        self._dispatch(EventHandler.ON_TRAINING_EPOCH_START, self.state)

        self._loop(loader, _notify_progress)

        self._dispatch(EventHandler.ON_TRAINING_EPOCH_END, self.state)

        if self.state.epoch_loss is None:
            raise RuntimeError(
                "TrainingEngine epoch_loss was not computed. "
                "Ensure the loss Metric callback is registered and the loader yields at least one batch."
            )
        loss, score = self.state.epoch_loss, self.state.epoch_score
        return loss, score

    def infer(
        self,
        loader: DataLoader,
        set: str,
        _notify_progress: Callable[[str, dict], None],
    ) -> Tuple[dict, dict]:
        """
        Performs an evaluation step on the data.

        Args:
            loader (:class:`torch_geometric.loader.DataLoader`):
                the loader to be used
            set (str): the type of dataset being used, can be ``TRAINING``,
                ``VALIDATION`` or ``TEST`` (as defined in ``mlwiz.static``)

        Returns:
             a tuple (loss dict, score dict)
        """
        self.set_eval_mode()  # inference runs with dropout/bn disabled, no gradients
        self.state.update(
            set=set
        )  # track which split (TRAINING/VALIDATION/TEST) is being evaluated

        self._dispatch(
            EventHandler.ON_EVAL_EPOCH_START, self.state
        )  # let callbacks reset epoch accumulators

        with torch.no_grad():
            self._loop(loader, _notify_progress)  # state has been updated

        self._dispatch(
            EventHandler.ON_EVAL_EPOCH_END, self.state
        )  # let callbacks finalize epoch metrics

        if self.state.epoch_loss is None:
            raise RuntimeError(
                "TrainingEngine epoch_loss was not computed during inference. "
                "Ensure the loss Metric callback is registered and the loader yields at least one batch."
            )
        loss, score = self.state.epoch_loss, self.state.epoch_score
        # In DDP each rank may evaluate a different shard; average scalar
        # epoch metrics across ranks so returned values are cross-rank
        # consistent.
        loss = self._average_epoch_metrics_across_ranks(loss)
        score = self._average_epoch_metrics_across_ranks(score)

        # Add the main loss we want to return as a special key
        main_loss_name = self.loss_fun.get_main_metric_name()
        loss[MAIN_LOSS] = loss[
            main_loss_name
        ]  # normalized key for downstream evaluation

        # Add the main score we want to return as a special key
        # Needed by the experimental evaluation framework
        main_score_name = self.score_fun.get_main_metric_name()
        score[MAIN_SCORE] = score[
            main_score_name
        ]  # normalized key for downstream evaluation

        return loss, score

    def _average_epoch_metrics_across_ranks(self, metrics: dict) -> dict:
        """
        Average scalar metric tensors across ranks when DDP is active.
        """
        if not _dist_is_initialized():
            return metrics

        world_size = torch.distributed.get_world_size()
        target_device = torch.device(self.device)
        reduced_metrics = {}
        for metric_name, metric_value in metrics.items():
            if torch.is_tensor(metric_value):
                if metric_value.numel() != 1:
                    reduced_metrics[metric_name] = metric_value
                    continue
                reduced_tensor = metric_value.detach()
            elif isinstance(metric_value, (int, float)):
                reduced_tensor = torch.tensor(
                    float(metric_value), device=target_device
                )
            else:
                reduced_metrics[metric_name] = metric_value
                continue

            reduced_tensor = reduced_tensor.to(device=target_device)
            torch.distributed.all_reduce(
                reduced_tensor,
                op=torch.distributed.ReduceOp.SUM,
            )
            reduced_tensor = reduced_tensor / float(world_size)
            reduced_metrics[metric_name] = reduced_tensor.cpu()
        return reduced_metrics

    @staticmethod
    def _split_metrics(epoch_results: dict, split: str) -> Tuple[dict, dict]:
        """Return loss and score dictionaries for one prefixed split."""
        prefix = f"{split}_"
        return tuple(
            {
                key[len(prefix) :]: value
                for key, value in epoch_results[result_type].items()
                if key.startswith(prefix)
            }
            for result_type in (LOSSES, SCORES)
        )

    def train(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader = None,
        test_loader: DataLoader = None,
        max_epochs: int = 100,
        zero_epoch: bool = False,
        logger: Logger = None,
        training_timeout_seconds: int = -1,
        progress_callback: Callable[[dict], None] = None,
        should_terminate: Optional[Callable[[], bool]] = None,
    ) -> Tuple[
        dict,
        dict,
        dict,
        dict,
        dict,
        dict,
    ]:
        """
        Trains the model and regularly evaluates on validation and test data
        (if given). May perform early stopping and checkpointing.

        Args:
            train_loader (:class:`torch_geometric.loader.DataLoader`):
                the DataLoader associated with training data
            validation_loader (:class:`torch_geometric.loader.DataLoader`):
                the DataLoader associated with validation data, if any
            test_loader (:class:`torch_geometric.loader.DataLoader`):
                the DataLoader associated with test data, if any
            max_epochs (int): maximum number of training epochs.
                Default is ``100``
            zero_epoch: if ``True``, starts again from epoch 0 and resets
                optimizer and scheduler states. Default is ``False``
            logger: the logger
            progress_callback: optional callable that receives dictionaries
                with progress information for external consumers
            should_terminate: optional callable returning ``True`` when a
                graceful termination has been requested

        Returns:
             a tuple (train_loss, train_score, validation_loss,
             validation_score, test_loss, test_score)
        """
        self.logger = logger
        self._should_terminate = should_terminate

        def _notify_progress(event_type: str, payload: dict):
            """
            Sends progress updates to an external callback, if provided.
            """
            if progress_callback is None:
                return
            if not _is_main_process():
                return

            data = {"type": event_type}
            data.update(payload)

            try:
                progress_callback(data)
            except Exception:
                # Do not break training if the progress callback fails
                pass

        final_epoch = None

        try:
            self._check_termination()
            # Initialize variables
            val_loss, val_score = None, None
            test_loss, test_score = None, None

            self.set_device()

            # Final-evaluation callbacks also need this when no epoch runs.
            self.state.update(epoch_results={LOSSES: {}, SCORES: {}})

            # Restore training from last checkpoint if possible!
            ckpt_filename = Path(self.exp_path, LAST_CHECKPOINT_FILENAME)
            best_ckpt_filename = Path(self.exp_path, BEST_CHECKPOINT_FILENAME)
            is_early_stopper_ckpt = (
                self.early_stopper.checkpoint
                if self.early_stopper is not None
                else False
            )
            # If one changes the options in the config file, the existence of
            # a checkpoint is not enough to
            # decide whether to resume training or not!
            if os.path.exists(ckpt_filename) and (
                self.store_last_checkpoint or is_early_stopper_ckpt
            ):
                self._restore_checkpoint_and_best_results(
                    ckpt_filename, best_ckpt_filename, zero_epoch
                )
                self._buffer_log(
                    f"START AGAIN FROM EPOCH {self.state.initial_epoch}",
                    logger,
                )

            self._dispatch(EventHandler.ON_FIT_START, self.state)
            if (
                self.grad_scaler is not None
                and self.state.scaler_state is not None
                and not zero_epoch
            ):
                self.grad_scaler.load_state_dict(self.state.scaler_state)

            # In case we already have a trained model
            epoch = self.state.initial_epoch

            self.state.update(TOTAL_EPOCHS=max_epochs)
            _notify_progress(START_CONFIG, {TOTAL_EPOCHS: max_epochs})

            last_run_elapsed_time = self.state.current_elapsed_time

            epoch_progress_time = time.time()
            # Loop over the entire dataset dataset
            for epoch in range(self.state.initial_epoch, max_epochs):
                self._check_termination()
                # Preserve cumulative time even when no timeout is configured.
                # timedelta.seconds drops whole days; total_seconds does not.
                self.state.update(
                    current_elapsed_time=self.profiler.total_elapsed_time.total_seconds()
                    + last_run_elapsed_time
                )

                if training_timeout_seconds > 0:
                    stop_due_to_timeout = (
                        self.state.current_elapsed_time
                        >= training_timeout_seconds
                    )
                    if _dist_is_initialized():
                        timeout_flag = torch.tensor(
                            int(stop_due_to_timeout),
                            device=self.device,
                        )
                        torch.distributed.all_reduce(
                            timeout_flag,
                            op=torch.distributed.ReduceOp.MAX,
                        )
                        stop_due_to_timeout = bool(timeout_flag.item())

                    if stop_due_to_timeout:
                        msg = f"Skipping training of new epoch {epoch + 1} because time limit of {training_timeout_seconds} has been reached. Current time elapsed: {self.state.current_elapsed_time}"
                        self._buffer_log(msg, logger)
                        self.state.update(stop_training=True)
                        break

                self.state.update(epoch=epoch)
                self._dispatch(EventHandler.ON_EPOCH_START, self.state)

                self.state.update(set=TRAINING)
                if isinstance(getattr(train_loader, "sampler", None), DistributedSampler):
                    train_loader.sampler.set_epoch(epoch)
                train_loss, train_score = self._train(train_loader, _notify_progress)

                # Update state with epoch results
                epoch_results = {LOSSES: {}, SCORES: {}}

                if (
                    (epoch + 1) >= self.evaluate_every
                    and (epoch + 1) % self.evaluate_every == 0
                ) or epoch == 0:
                    if self.eval_training:
                        # Compute training output (necessary because on_backward
                        # has been called)
                        train_loss, train_score = self.infer(
                            train_loader, TRAINING, _notify_progress
                        )
                    else:
                        # Add the main loss we want to return as a special key
                        main_loss_name = self.loss_fun.get_main_metric_name()
                        train_loss[MAIN_LOSS] = train_loss[main_loss_name]

                        # Add the main score we want to return as a special key
                        # Needed by the experimental evaluation framework
                        main_score_name = self.score_fun.get_main_metric_name()
                        train_score[MAIN_SCORE] = train_score[main_score_name]

                    # Compute validation output
                    if validation_loader is not None:
                        val_loss, val_score = self.infer(
                            validation_loader, VALIDATION, _notify_progress
                        )

                    # Compute test output for visualization purposes only (e.g.
                    # to debug an incorrect data split for link prediction)
                    if test_loader is not None and self.eval_test_every_epoch:
                        test_loss, test_score = self.infer(
                            test_loader, TEST, _notify_progress
                        )

                    epoch_results[LOSSES].update(
                        {f"{TRAINING}_{k}": v for k, v in train_loss.items()}
                    )
                    epoch_results[SCORES].update(
                        {f"{TRAINING}_{k}": v for k, v in train_score.items()}
                    )

                    if validation_loader is not None:
                        epoch_results[LOSSES].update(
                            {
                                f"{VALIDATION}_{k}": v
                                for k, v in val_loss.items()
                            }
                        )
                        epoch_results[SCORES].update(
                            {
                                f"{VALIDATION}_{k}": v
                                for k, v in val_score.items()
                            }
                        )
                        val_msg_str = (
                            f", VL loss: {val_loss} VL score: {val_score}"
                        )
                    else:
                        val_msg_str = ""

                    if test_loader is not None and self.eval_test_every_epoch:
                        epoch_results[LOSSES].update(
                            {f"{TEST}_{k}": v for k, v in test_loss.items()}
                        )
                        epoch_results[SCORES].update(
                            {f"{TEST}_{k}": v for k, v in test_score.items()}
                        )
                        test_msg_str = (
                            f", TE loss: {test_loss} TE score: {test_score}"
                        )
                    else:
                        test_msg_str = ""

                    # Message for Progress Manager
                    tr_loss = fmt(train_loss[MAIN_LOSS].item())
                    tr_score = fmt(train_score[MAIN_SCORE].item())
                    if validation_loader is not None:
                        val_loss = fmt(val_loss[MAIN_LOSS].item())
                        val_score = fmt(val_score[MAIN_SCORE].item())
                    else:
                        val_loss = "N/A"
                        val_score = "N/A"
                    if test_loader is not None and self.eval_test_every_epoch:
                        test_loss = fmt(test_loss[MAIN_LOSS].item())
                        test_score = fmt(test_score[MAIN_SCORE].item())
                    else:
                        test_loss = "N/A"
                        test_score = "N/A"
                    progress_manager_msg = (
                        f"Epoch: {epoch + 1} "
                        + f"TR/VL/TE loss: {tr_loss}/{val_loss}/{test_loss} "
                        + f"TR/VL/TE score: {tr_score}/{val_score}/{test_score}"
                    )

                    epoch_progress_time_delta = (
                        time.time() - epoch_progress_time
                    )
                    if (
                        epoch == 0
                        and epoch_progress_time_delta >= TIME_DELTA
                        or self.cumulative_epoch_unsent_time
                        > CUMULATIVE_UNSENT_DELTA
                    ):
                        _notify_progress(
                            RUN_PROGRESS,
                            {
                                EPOCH: epoch + 1,
                                TOTAL_EPOCHS: max_epochs,
                                BATCH: self._total_batches + 1,
                                TOTAL_BATCHES: self._total_batches + 1,
                                MODE: f"{deepcopy(self.state.set.capitalize())} Progress",
                                "message": deepcopy(progress_manager_msg),
                            },
                        )
                        # reset
                        self.cumulative_epoch_unsent_time = 0.0
                    else:
                        self.cumulative_epoch_unsent_time += (
                            epoch_progress_time_delta
                        )

                    epoch_progress_time = time.time()

                    # Log performances
                    logger_msg = (
                        f"Epoch: {epoch + 1}, TR loss: {train_loss} "
                        f"TR score: {train_score}" + val_msg_str + test_msg_str
                    )
                    self._buffer_log(logger_msg, logger)

                # Update state with the result of this epoch
                self.state.update(epoch_results=epoch_results)

                # We can apply early stopping here
                self._dispatch(EventHandler.ON_EPOCH_END, self.state)
                if _dist_is_initialized():
                    # Share stop flag across ranks so they all exit together.
                    stop_flag = torch.tensor(
                        int(bool(self.state.stop_training)),
                        device=self.device,
                    )
                    # MAX means: if any rank asks to stop, everybody stops.
                    torch.distributed.all_reduce(
                        stop_flag, op=torch.distributed.ReduceOp.MAX
                    )
                    self.state.update(stop_training=bool(stop_flag.item()))

                if (epoch + 1) % self.store_log_every_N_epochs == 0:
                    self._flush_buffered_logs(logger)

                if self.state.stop_training:
                    self._buffer_log(
                        f"Stopping at epoch {self.state.epoch}.", logger
                    )
                    break

            # Needed to indicate that training has ended
            self.state.update(stop_training=True)

            # We reached the max # of epochs, get best scores from the early
            # stopper (if any) and restore best model
            if self.early_stopper is not None:
                ber = self.state.best_epoch_results
                # Restore the model according to the best validation score!
                _unwrap_model(self.model).load_state_dict(ber[MODEL_STATE])
            else:
                self.state.update(best_epoch_results={BEST_EPOCH: epoch})
                ber = self.state.best_epoch_results

            final_epoch = self.state.epoch

            # Compute training output
            reuse_best_metrics = (
                self.skip_final_training_validation_inference
                and self.early_stopper is not None
            )
            if reuse_best_metrics:
                self._buffer_log(
                    "Skipping final inference on the training set; reusing "
                    "best-epoch metrics captured by the early stopper.",
                    logger,
                )
                train_loss, train_score = self._split_metrics(ber, TRAINING)
            else:
                self._buffer_log(
                    "Performing final inference on the training set.", logger
                )
                train_loss, train_score = self.infer(
                    train_loader, TRAINING, _notify_progress
                )
            ber.update({f"{TRAINING}_{k}": v for k, v in train_loss.items()})
            ber.update({f"{TRAINING}_{k}": v for k, v in train_score.items()})

            # Compute validation output
            if validation_loader is not None:
                if reuse_best_metrics:
                    self._buffer_log(
                        "Skipping final inference on the validation set; "
                        "reusing best-epoch metrics captured by the early "
                        "stopper.",
                        logger,
                    )
                    val_loss, val_score = self._split_metrics(ber, VALIDATION)
                else:
                    self._buffer_log(
                        "Performing final inference on the validation set.",
                        logger,
                    )
                    val_loss, val_score = self.infer(
                        validation_loader, VALIDATION, _notify_progress
                    )
                ber.update(
                    {f"{VALIDATION}_{k}": v for k, v in val_loss.items()}
                )
                ber.update(
                    {f"{VALIDATION}_{k}": v for k, v in val_score.items()}
                )

            # Compute test output
            if test_loader is not None:
                self._buffer_log(
                    "Performing final inference on the test set.", logger
                )
                test_loss, test_score = self.infer(
                    test_loader, TEST, _notify_progress
                )
                ber.update({f"{TEST}_{k}": v for k, v in test_loss.items()})
                ber.update({f"{TEST}_{k}": v for k, v in test_score.items()})

            self._dispatch(EventHandler.ON_FIT_END, self.state)

            self._buffer_log(
                f"Chosen is Epoch {ber[BEST_EPOCH] + 1} "
                f"TR loss: {train_loss} TR score: {train_score}, "
                f"VL loss: {val_loss} VL score: {val_score} "
                f"TE loss: {test_loss} TE score: {test_score}",
                logger,
            )
            self._flush_buffered_logs(logger)

            self.state.update(set=None)

        except TerminationRequested:
            raise
        except (KeyboardInterrupt, RuntimeError, FileNotFoundError) as e:
            report = self.profiler.report()
            self._buffer_log(str(e), logger)
            self._buffer_log(report, logger)
            raise e
        finally:
            self._flush_buffered_logs(logger)
            self._dispatch(EventHandler.ON_TERMINATION, self.state)

        # Log profile results
        report = self.profiler.report()
        self._buffer_log(report, logger)
        self._flush_buffered_logs(logger)

        _notify_progress(
            RUN_COMPLETED,
            {
                EPOCH: (
                    (final_epoch + 1)
                    if final_epoch is not None
                    else max_epochs
                ),
                TOTAL_EPOCHS: max_epochs,
            },
        )

        return (
            train_loss,
            train_score,
            val_loss,
            val_score,
            test_loss,
            test_score,
        )

    def _restore_checkpoint_and_best_results(
        self, ckpt_filename, best_ckpt_filename, zero_epoch
    ):
        """
        Restores the (best or last) checkpoint from a given file, and loads
        the best results so far into the state if any.
        """
        # Always load checkpoints on CPU first to avoid loading full checkpoint
        # tensors directly into GPU memory.
        ckpt_dict = torch.load(
            ckpt_filename,
            map_location="cpu",
            weights_only=True,
        )

        self.state.update(
            current_elapsed_time=ckpt_dict[LAST_RUN_ELAPSED_TIME]
        )
        self.state.update(
            epoch_results={
                LOSSES: ckpt_dict.get(LOSSES, {}),
                SCORES: ckpt_dict.get(SCORES, {}),
            }
        )

        self.state.update(
            initial_epoch=int(ckpt_dict[EPOCH]) + 1 if not zero_epoch else 0
        )
        self.state.update(stop_training=ckpt_dict[STOP_TRAINING])

        model_state = ckpt_dict[MODEL_STATE]

        # Needed only when moving from cpu to cuda (due to changes in config
        # file). Move all parameters to cuda.
        for param in model_state.keys():
            model_state[param] = model_state[param].to(self.device)

        _unwrap_model(self.model).load_state_dict(model_state)

        if not zero_epoch:
            optimizer_ckpt_filename = Path(ckpt_filename).with_name(
                LAST_OPTIMIZER_CHECKPOINT_FILENAME
            )
            if optimizer_ckpt_filename.is_file():
                optimizer_ckpt_dict = torch.load(
                    optimizer_ckpt_filename,
                    map_location="cpu",
                    weights_only=True,
                )
                if (
                    EPOCH in optimizer_ckpt_dict
                    and int(optimizer_ckpt_dict[EPOCH])
                    != int(ckpt_dict[EPOCH])
                ):
                    raise RuntimeError(
                        "Model and optimizer checkpoints refer to different epochs."
                    )
            else:
                # Release <=1.6 stored optimizer-related state in the model
                # checkpoint.  Keep those runs resumable without migration.
                optimizer_ckpt_dict = ckpt_dict
            if OPTIMIZER_STATE not in optimizer_ckpt_dict:
                raise RuntimeError(
                    "Optimizer state is missing from both the optimizer-state "
                    "checkpoint and the legacy model checkpoint."
                )
            optimizer_state = optimizer_ckpt_dict[OPTIMIZER_STATE]
            self.state.update(optimizer_state=optimizer_state)
            self.state.update(
                scaler_state=optimizer_ckpt_dict.get(SCALER_STATE, None)
            )

        if os.path.exists(best_ckpt_filename):
            best_ckpt_dict = torch.load(
                best_ckpt_filename,
                map_location="cpu",
                weights_only=True,
            )
            best_optimizer_ckpt_filename = Path(best_ckpt_filename).with_name(
                BEST_OPTIMIZER_CHECKPOINT_FILENAME
            )
            if best_optimizer_ckpt_filename.is_file():
                best_optimizer_ckpt = torch.load(
                    best_optimizer_ckpt_filename,
                    map_location="cpu",
                    weights_only=True,
                )
                if (
                    BEST_EPOCH in best_optimizer_ckpt
                    and BEST_EPOCH in best_ckpt_dict
                    and int(best_optimizer_ckpt[BEST_EPOCH])
                    != int(best_ckpt_dict[BEST_EPOCH])
                ):
                    raise RuntimeError(
                        "Best model and optimizer checkpoints refer to different epochs."
                    )
                best_ckpt_dict.update(best_optimizer_ckpt)
            # If no optimizer file exists, ``best_ckpt_dict`` is deliberately
            # left untouched: legacy checkpoints already contain those keys.
            self.state.update(best_epoch_results=best_ckpt_dict)

        if self.scheduler is not None and not zero_epoch:
            scheduler_state = optimizer_ckpt_dict.get(SCHEDULER_STATE)
            if scheduler_state is None:
                raise RuntimeError(
                    "Checkpoint is missing scheduler state, but a scheduler is configured."
                )
            self.state.update(scheduler_state=scheduler_state)


class DataStreamTrainingEngine(TrainingEngine):
    """
    Class that handles a stream of samples that could end at any moment.
    """

    # loop over all data (i.e. computes an epoch)
    def _loop(
        self, loader: DataLoader, _notify_progress: Callable[[str, dict], None]
    ):
        """
        Compared to superclass version, handles the issue of a stream of data
        that could end at any moment. This is done using an additional
        boolean state variable.
        """
        # Reset epoch state (DO NOT REMOVE)
        self.state.update(epoch_loss=None)
        self.state.update(epoch_score=None)
        self.state.update(loader_iterable=iter(loader))

        # Loop over data
        id_batch = 0
        self.state.update(stop_fetching=False)
        batch_progress_time = time.time()

        while not self.state.stop_fetching:
            self.state.update(id_batch=id_batch)
            id_batch += 1

            # EngineCallback will store fetched data in state.batch_input
            self._dispatch(EventHandler.ON_FETCH_DATA, self.state)

            if self.state.stop_fetching:
                return

            self._loop_helper()

            batch_progress_time_delta = time.time() - batch_progress_time

            if (
                batch_progress_time_delta >= TIME_DELTA
                or self.cumulative_batch_unsent_time > CUMULATIVE_UNSENT_DELTA
            ):
                # Batch has completed
                _notify_progress(
                    BATCH_PROGRESS,
                    {
                        EPOCH: self.state.epoch + 1,
                        TOTAL_EPOCHS: self.state.total_epochs,
                        BATCH: id_batch + 1,
                        TOTAL_BATCHES: id_batch + 1,  # patch
                        "message": f"{deepcopy(self.state.set.capitalize())} Progress",
                    },
                )
                # reset
                self.cumulative_batch_unsent_time = 0.0
            else:
                self.cumulative_batch_unsent_time += batch_progress_time_delta

            batch_progress_time = time.time()
