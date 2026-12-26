"""Experiment wrapper for building and running training jobs.

Defines :class:`~mlwiz.experiment.experiment.Experiment`, which instantiates models/engines from configs and runs validation/test loops.
"""

import random
import json
import os
import socket
import threading
import traceback
import faulthandler
from queue import Empty
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from mlwiz.exceptions import (
    ExperimentTerminated,
    TerminationRequested,
)
from mlwiz.data.provider import DataProvider
from mlwiz.evaluation.config import Config
from mlwiz.util import return_class_and_args, s2c
from mlwiz.model.interface import ModelInterface
from mlwiz.static import DEFAULT_ENGINE_CALLBACK
from mlwiz.static import EXPERIMENT_ERRFILE
from mlwiz.static import LOSS, SCORE
from mlwiz.static import MLWIZ_RAY_NUM_GPUS_PER_TASK
from mlwiz.static import MODEL_MANIFEST_FILENAME
from mlwiz.static import SYNC_BATCHNORM
from mlwiz.log.logger import Logger
from mlwiz.training.distributed import dist_is_initialized
from mlwiz.training.engine import TrainingEngine


def _find_free_port() -> int:
    """
    Return a free localhost TCP port.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _to_queue_safe(obj):
    """
    Convert tensors/numpy values to plain Python before queue transfer.
    """
    if torch.is_tensor(obj):
        obj = obj.detach().cpu()
        return obj.item() if obj.numel() == 1 else obj.tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _to_queue_safe(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_to_queue_safe(v) for v in obj)
    if isinstance(obj, list):
        return [_to_queue_safe(v) for v in obj]
    return obj


def _ddp_worker(
    rank: int,
    world_size: int,
    master_port: int,
    run_method: str,
    experiment_class: Callable[..., "Experiment"],
    experiment_args: tuple,
    provider_class: Callable[..., DataProvider],
    provider_args: tuple,
    folds_and_seed: tuple,
    training_timeout_seconds: int,
    logger: Logger,
    result_queue,
    progress_queue,
    stop_flag,
):
    """
    Execute one rank of a DDP run. Rank 0 sends back the results, or ``None``
    if the run was stopped. Errors are not caught: ``mp.spawn`` stops the other
    ranks and raises them again in the parent process.
    """
    dataset_getter = provider_class(*provider_args)
    outer_k, inner_k, exp_seed = folds_and_seed
    dataset_getter.set_outer_k(outer_k)
    dataset_getter.set_inner_k(inner_k)
    dataset_getter.set_exp_seed(exp_seed)

    # This also sets the random seeds of this process
    experiment = experiment_class(*experiment_args)
    # Where to look if a rank crashes without a Python error
    rank_log = os.path.join(experiment.exp_path, f"ddp_rank_{rank}.log")
    os.makedirs(experiment.exp_path, exist_ok=True)
    faulthandler.enable(open(rank_log, "a"))

    experiment._setup_ddp(rank, world_size, master_port)
    try:
        results = getattr(experiment, run_method)(
            dataset_getter,
            training_timeout_seconds,
            logger,
            progress_callback=(
                progress_queue.put
                if rank == 0 and progress_queue is not None
                else None
            ),
            should_terminate=lambda: bool(stop_flag.value),
            ddp_rank=rank,
            ddp_world_size=world_size,
        )
    except ExperimentTerminated:
        results = None
    if rank == 0:
        # Keep queue payload plain Python to avoid shared-memory FD issues.
        result_queue.put(_to_queue_safe(results))
    experiment._cleanup_ddp()


class Experiment:
    r"""
    Class that handles a single standard experiment.

    Args:
        model_configuration (dict): the dictionary holding the
            experiment-specific configuration
        exp_path (str): path to the experiment folder
        exp_seed (int): the experiment's seed to use
    """

    def __init__(
        self, model_configuration: dict, exp_path: str, exp_seed: int
    ):
        r"""
        Initialize an experiment and set deterministic seeds/flags.

        Args:
            model_configuration (dict): Experiment configuration dictionary
                (model, training engine, optimizer, metrics, etc.).
            exp_path (str): Folder where this experiment run will write its
                artifacts (logs, checkpoints, results).
            exp_seed (int): Seed used to initialize RNGs for reproducibility.

        Side effects:
            - Wraps the configuration with :class:`~mlwiz.evaluation.config.Config`.
            - Sets NumPy, Python, and PyTorch RNG seeds.
            - Enables deterministic CuDNN behavior and disables benchmarking.
        """
        self.model_config = Config(model_configuration)
        self.exp_path = exp_path
        self.exp_seed = exp_seed
        # Set seed here to aid reproducibility
        np.random.seed(self.exp_seed)
        torch.manual_seed(self.exp_seed)
        torch.cuda.manual_seed(self.exp_seed)
        random.seed(self.exp_seed)

        # torch.use_deterministic_algorithms(True) for future versions of
        # Pytorch
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _should_use_ddp(self) -> bool:
        """
        Enable DDP when multiple CUDA devices are visible in this process.
        """
        raw_gpus_per_task = os.environ.get(MLWIZ_RAY_NUM_GPUS_PER_TASK, "1")
        try:
            gpus_per_task = float(raw_gpus_per_task)
        except ValueError:
            gpus_per_task = 1.0

        device = str(self.model_config.get("device", "cpu"))
        return (
            "cuda" in device
            and torch.cuda.is_available()
            and gpus_per_task > 1
            and float(gpus_per_task).is_integer()
            and torch.cuda.device_count() >= gpus_per_task
        )

    def _set_worker_device(self, ddp_rank: Optional[int]):
        """
        Set per-rank device in config.
        """
        if ddp_rank is not None:
            self.model_config.config_dict["device"] = f"cuda:{ddp_rank}"

    def _write_experiment_error(self, details: str):
        """
        Best-effort append of exception details to ``experiment.err``.
        """
        try:
            os.makedirs(self.exp_path, exist_ok=True)
            err_path = os.path.join(self.exp_path, EXPERIMENT_ERRFILE)
            with open(err_path, "a") as f:
                f.write(details.rstrip() + "\n")
        except Exception:
            # Never mask the original exception if writing fails.
            pass

    def _resolve_loader_batch_size(
        self,
        batch_size: int,
        ddp_rank: Optional[int],
        ddp_world_size: int,
    ) -> int:
        """
        Resolve the per-loader batch size for single-process and DDP runs.

        In DDP mode, MLWiz interprets ``batch_size`` as the global batch size
        across ranks, then divides it by world size so each rank receives an
        equal local batch.
        """
        if ddp_rank is None or ddp_world_size <= 1:
            return int(batch_size)

        if int(batch_size) % int(ddp_world_size) != 0:
            raise ValueError(
                "In DDP mode `batch_size` is treated as the global batch size "
                f"and must be divisible by world size. Got batch_size={batch_size} "
                f"and world_size={ddp_world_size}."
            )

        # Keep per-rank workload balanced across DDP workers.
        return int(batch_size) // int(ddp_world_size)

    def _setup_ddp(self, rank: int, world_size: int, master_port: int):
        """
        Initialize the process group for this rank.
        """
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(rank)
        torch.cuda.set_device(rank)
        dist.init_process_group(
            backend="nccl", rank=rank, world_size=world_size
        )
        self._set_worker_device(rank)

    def _cleanup_ddp(self):
        """
        Tear down process group.
        """
        if dist_is_initialized():
            dist.destroy_process_group()

    def _wrap_ddp_model(self, model, ddp_rank: Optional[int]):
        """
        Optionally convert BatchNorm layers and wrap the model in DDP.
        """
        sync_batchnorm = self.model_config.get(SYNC_BATCHNORM, False)
        if not isinstance(sync_batchnorm, bool):
            raise ValueError(
                f"'{SYNC_BATCHNORM}' must be a boolean, "
                f"got {sync_batchnorm!r}."
            )

        if ddp_rank is None:
            if sync_batchnorm:
                raise ValueError(
                    f"'{SYNC_BATCHNORM}: true' requires active DDP with "
                    "one CUDA device per process."
                )
            return model

        # Check whether model params live on a single CUDA device or not.
        param_devices = {p.device for p in model.parameters() if p.is_cuda}
        if sync_batchnorm:
            if len(param_devices) > 1:
                raise ValueError(
                    f"'{SYNC_BATCHNORM}: true' is not supported when one "
                    "DDP process owns parameters on multiple CUDA devices."
                )
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

        if len(param_devices) <= 1:
            # Standard case: one GPU per rank, pin this process to local GPU.
            return DDP(
                model, device_ids=[ddp_rank], output_device=ddp_rank
            )
        # Model-parallel case: params span multiple GPUs, so do not pin.
        return DDP(model)

    def _run(self, run_method: str, *args, **kwargs):
        """
        Execute a run, with DDP if several GPUs were requested, and write its
        errors to ``experiment.err``.
        """
        try:
            if self._should_use_ddp():
                return self._run_ddp(run_method, *args, **kwargs)
            return getattr(self, run_method)(*args, **kwargs)
        except ExperimentTerminated:
            raise
        except Exception:
            self._write_experiment_error(traceback.format_exc())
            raise

    def _run_ddp(
        self,
        run_method: str,
        dataset_getter: DataProvider,
        training_timeout_seconds: int,
        logger: Logger,
        progress_callback: Callable[[dict], None] = None,
        should_terminate: Optional[Callable[[], bool]] = None,
    ):
        """
        Spawn one local process per visible GPU and return rank-0 result.
        """
        requested = int(float(os.environ[MLWIZ_RAY_NUM_GPUS_PER_TASK]))
        world_size = min(requested, torch.cuda.device_count())
        # Use spawn context for all IPC objects to match mp.spawn().
        ctx = mp.get_context("spawn")
        result_queue = ctx.Queue()
        progress_queue = (
            ctx.Queue() if progress_callback is not None else None
        )
        stop_flag = ctx.Value("b", False)
        finished = threading.Event()

        def _progress_loop():
            """Forward the progress of rank 0."""
            while not finished.is_set():
                try:
                    progress_callback(progress_queue.get(timeout=0.1))
                except Empty:
                    continue

        def _termination_loop():
            """Forward a termination request to all ranks."""
            while not finished.wait(0.2):
                try:
                    stop_flag.value = should_terminate()
                except Exception:
                    stop_flag.value = True
                if stop_flag.value:
                    break

        threads = []
        if progress_callback is not None:
            threads.append(threading.Thread(target=_progress_loop, daemon=True))
        if should_terminate is not None:
            threads.append(
                threading.Thread(target=_termination_loop, daemon=True)
            )
        for thread in threads:
            thread.start()

        try:
            mp.spawn(
                _ddp_worker,
                nprocs=world_size,
                args=(
                    world_size,
                    _find_free_port(),
                    run_method,
                    self.__class__,
                    (self.model_config.config_dict, self.exp_path, self.exp_seed),
                    dataset_getter.__class__,
                    (
                        dataset_getter.storage_folder,
                        dataset_getter.splits_filepath,
                        dataset_getter.dataset_class,
                        dataset_getter.data_loader_class,
                        dataset_getter.data_loader_args,
                        dataset_getter.outer_folds,
                        dataset_getter.inner_folds,
                    ),
                    (
                        dataset_getter.outer_k,
                        dataset_getter.inner_k,
                        dataset_getter.exp_seed,
                    ),
                    training_timeout_seconds,
                    logger,
                    result_queue,
                    progress_queue,
                    stop_flag,
                ),
            )
            results = result_queue.get()
        finally:
            finished.set()
            for thread in threads:
                thread.join()

        if results is None:
            raise ExperimentTerminated("DDP run terminated.")
        return results

    def create_model(
        self,
        dim_input_features: Union[int, Tuple[int]],
        dim_target: int,
        config: Config,
    ) -> ModelInterface:
        r"""
        Instantiates a model that implements the
        :class:`~mlwiz.model.model.ModelInterface` interface

        Args:
            dim_input_features (Union[int, Tuple[int]]): number of node features
            dim_target (int): target dimension
            config (:class:`~mlwiz.evaluation.config.Config`):
                the configuration dictionary

        Returns:
            a model that implements the
            :class:`~mlwiz.model.model.ModelInterface` interface
        """
        model = s2c(config["model"])(
            dim_input_features=dim_input_features,
            dim_target=dim_target,
            config=config,
        )

        # move to device
        # model .to() may not return anything
        model.to(self.model_config.device)
        self._write_model_manifest(dim_input_features, dim_target)
        return model

    def _write_model_manifest(
        self, dim_input_features: Union[int, Tuple[int]], dim_target: int
    ) -> None:
        """Persist the information needed to reconstruct this run's model."""
        if dist_is_initialized() and dist.get_rank() != 0:
            return
        run_folder = Path(self.exp_path)
        run_folder.mkdir(parents=True, exist_ok=True)
        destination = run_folder / MODEL_MANIFEST_FILENAME
        temporary = destination.with_name(destination.name + ".part")
        manifest = {
            "version": 1,
            "model": self.model_config["model"],
            "config": self.model_config.config_dict,
            "dim_input_features": dim_input_features,
            "dim_target": dim_target,
        }
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(manifest, stream, ensure_ascii=False, default=str)
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    def create_engine(
        self,
        config: Config,
        model: ModelInterface,
    ) -> TrainingEngine:
        r"""
        Utility that instantiates the training engine. It looks for
        pre-defined fields in the configuration file, i.e. ``loss``,
        ``scorer``, ``optimizer``, ``scheduler``, ``gradient_clipper``,
        ``early_stopper`` and ``plotter``, all of which should be classes
        implementing the :class:`~mlwiz.training.event.handler.EventHandler`
        interface

        Args:
            config (:class:`~mlwiz.evaluation.config.Config`):
                the configuration dictionary
            model: the  model that needs be trained

        Returns:
            a :class:`~mlwiz.training.engine.TrainingEngine` object
        """
        device = config["device"]
        evaluate_every = config["evaluate_every"]

        loss_class, loss_args = return_class_and_args(config, "loss")
        loss_args.update(device=device)
        loss = (
            loss_class(use_as_loss=True, **loss_args)
            if loss_class is not None
            else None
        )

        scorer_class, scorer_args = return_class_and_args(config, "scorer")
        scorer_args.update(device=device)
        scorer = (
            scorer_class(use_as_loss=False, **scorer_args)
            if scorer_class is not None
            else None
        )

        def _create(key: str, **kwargs):
            """Instantiate a component, or return ``None`` if it is not set."""
            component_class, args = return_class_and_args(config, key)
            if component_class is None:
                return None
            return component_class(**{**args, **kwargs})

        optimizer = _create("optimizer", model=model)
        scheduler = _create(
            "scheduler", optimizer=getattr(optimizer, "optimizer", None)
        )

        engine_class, engine_args = return_class_and_args(config, "engine")
        engine_args = dict(engine_args)
        engine_callback = s2c(
            engine_args.pop("engine_callback", DEFAULT_ENGINE_CALLBACK)
        )

        engine = engine_class(
            engine_callback=engine_callback,
            model=model,
            loss=loss,
            optimizer=optimizer,
            scorer=scorer,
            scheduler=scheduler,
            early_stopper=_create("early_stopper"),
            gradient_clipper=_create("gradient_clipper"),
            device=device,
            plotter=_create("plotter", exp_path=self.exp_path),
            exp_path=self.exp_path,
            evaluate_every=evaluate_every,
            checkpoint=config.get("checkpoint", False),
            **engine_args,
        )
        return engine

    def run_valid(
        self,
        dataset_getter,
        training_timeout_seconds,
        logger,
        progress_callback: Callable[[dict], None] = None,
        should_terminate: Optional[Callable[[], bool]] = None,
    ):
        r"""
        This function returns the training and validation results
        for a `model selection run`.
        **Do not attempt to load the test set inside this method!**
        **If possible, rely on already available subclasses of this class**.

        It implements a simple training scheme.

        Args:
            dataset_getter (:class:`~mlwiz.data.provider.DataProvider`):
                a data provider
            training_timeout_seconds (int): timeout for the experiment in seconds
            logger (:class:`~mlwiz.log.logger.Logger`): the logger

        Returns:
            a tuple of training and test dictionaries.
            Each dictionary has two keys:

            * ``LOSS`` (as defined in ``mlwiz.static``)
            * ``SCORE`` (as defined in ``mlwiz.static``)

            For instance, training_results[SCORE] is a dictionary itself
            with other fields to be used by the evaluator.
        """
        return self._run(
            "_run_valid_impl",
            dataset_getter,
            training_timeout_seconds,
            logger,
            progress_callback=progress_callback,
            should_terminate=should_terminate,
        )

    def _run_valid_impl(
        self,
        dataset_getter,
        training_timeout_seconds,
        logger,
        progress_callback: Callable[[dict], None] = None,
        should_terminate: Optional[Callable[[], bool]] = None,
        ddp_rank: Optional[int] = None,
        ddp_world_size: int = 1,
    ):
        """
        Internal validation run used by both single-process and DDP paths.
        It must not load the test set.
        """
        options = self._get_loader_options(ddp_rank, ddp_world_size)
        train_loader = dataset_getter.get_inner_train(**options)
        val_loader = dataset_getter.get_inner_val(**options)

        train_res, val_res, _ = self._fit(
            dataset_getter,
            (train_loader, val_loader, None),
            training_timeout_seconds,
            logger,
            progress_callback,
            should_terminate,
            ddp_rank,
        )
        return train_res, val_res

    def run_test(
        self,
        dataset_getter,
        training_timeout_seconds,
        logger,
        progress_callback: Callable[[dict], None] = None,
        should_terminate: Optional[Callable[[], bool]] = None,
    ):
        """
        This function returns the training, validation and test results
        for a `final run`.
        **Do not use the test to train the model
        nor for early stopping reasons!**
        **If possible, rely on already available subclasses of this class**.

        It implements a simple training scheme.

        Args:
            dataset_getter (:class:`~mlwiz.data.provider.DataProvider`):
                a data provider
            training_timeout_seconds (int): timeout for the experiment in seconds
            logger (:class:`~mlwiz.log.logger.Logger`): the logger

        Returns:
            a tuple of training,validation,test dictionaries.
            Each dictionary has two keys:

            * ``LOSS`` (as defined in ``mlwiz.static``)
            * ``SCORE`` (as defined in ``mlwiz.static``)

            For instance, training_results[SCORE] is a dictionary itself with
            other fields to be used by the evaluator.
        """
        return self._run(
            "_run_test_impl",
            dataset_getter,
            training_timeout_seconds,
            logger,
            progress_callback=progress_callback,
            should_terminate=should_terminate,
        )

    def _run_test_impl(
        self,
        dataset_getter,
        training_timeout_seconds,
        logger,
        progress_callback: Callable[[dict], None] = None,
        should_terminate: Optional[Callable[[], bool]] = None,
        ddp_rank: Optional[int] = None,
        ddp_world_size: int = 1,
    ):
        """
        Internal final run used by both single-process and DDP paths.
        """
        options = self._get_loader_options(ddp_rank, ddp_world_size)
        train_loader = dataset_getter.get_outer_train(**options)
        val_loader = dataset_getter.get_outer_val(**options)
        test_loader = dataset_getter.get_outer_test(**options)

        return self._fit(
            dataset_getter,
            (train_loader, val_loader, test_loader),
            training_timeout_seconds,
            logger,
            progress_callback,
            should_terminate,
            ddp_rank,
        )

    def _get_loader_options(
        self, ddp_rank: Optional[int], ddp_world_size: int
    ) -> dict:
        """
        Return the arguments shared by all data loaders of a run.
        """
        return dict(
            batch_size=self._resolve_loader_batch_size(
                batch_size=self.model_config["batch_size"],
                ddp_rank=ddp_rank,
                ddp_world_size=ddp_world_size,
            ),
            shuffle=self.model_config.get("shuffle", True),
            ddp_rank=ddp_rank,
            ddp_world_size=ddp_world_size,
        )

    def _fit(
        self,
        dataset_getter: DataProvider,
        loaders: tuple,
        training_timeout_seconds: int,
        logger: Logger,
        progress_callback: Optional[Callable[[dict], None]],
        should_terminate: Optional[Callable[[], bool]],
        ddp_rank: Optional[int],
    ) -> Tuple[dict, dict, dict]:
        """
        Train a model on the (training, validation, test) loaders and return
        the results on each of them.
        """
        self._set_worker_device(ddp_rank)
        # Call this after the loaders: the datasets may need to be instantiated
        # with additional parameters
        model = self.create_model(
            dataset_getter.get_dim_input_features(),
            dataset_getter.get_dim_target(),
            self.model_config,
        )
        model = self._wrap_ddp_model(model, ddp_rank)

        # Instantiate the engine (it handles the training loop and the
        # inference phase by abstracting the specifics)
        training_engine = self.create_engine(self.model_config, model)

        train_loader, val_loader, test_loader = loaders
        try:
            (
                train_loss,
                train_score,
                val_loss,
                val_score,
                test_loss,
                test_score,
            ) = training_engine.train(
                train_loader=train_loader,
                validation_loader=val_loader,
                test_loader=test_loader,
                max_epochs=self.model_config["epochs"],
                logger=logger,
                training_timeout_seconds=training_timeout_seconds,
                progress_callback=progress_callback,
                should_terminate=should_terminate,
            )
        except TerminationRequested as exc:
            kind = "Validation" if test_loader is None else "Final"
            raise ExperimentTerminated(f"{kind} run terminated.") from exc

        return (
            {LOSS: train_loss, SCORE: train_score},
            {LOSS: val_loss, SCORE: val_score},
            {LOSS: test_loss, SCORE: test_score},
        )
