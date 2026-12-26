"""Seeds of an experiment, and runs that use several processes."""

import random
import time

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from mlwiz.exceptions import ExperimentTerminated
from mlwiz.experiment.experiment import Experiment
from mlwiz.model.interface import ModelInterface
from mlwiz.static import MLWIZ_RAY_NUM_GPUS_PER_TASK

CALLBACK = "mlwiz.training.callback"
CONFIG = {
    "model": "tests.evaluation.test_experiment_runs._Model",
    "device": "cpu",
    "batch_size": 4,
    "shuffle": False,
    "epochs": 3,
    "evaluate_every": 1,
    "loss": f"{CALLBACK}.metric.MeanSquareError",
    "scorer": f"{CALLBACK}.metric.MeanAbsoluteError",
    "optimizer": {
        "class_name": f"{CALLBACK}.optimizer.Optimizer",
        "args": {"optimizer_class_name": "torch.optim.SGD", "lr": 0.1},
    },
    "scheduler": None,
    "gradient_clipper": None,
    "early_stopper": None,
    "plotter": None,
    "engine": "mlwiz.training.engine.TrainingEngine",
}


class _Model(ModelInterface):
    """Linear model with random initial weights."""

    def __init__(self, dim_input_features, dim_target, config):
        super().__init__(dim_input_features, dim_target, config)
        self.linear = torch.nn.Linear(dim_input_features, dim_target)

    def forward(self, x):
        """Return predictions and embeddings, but not too quickly."""
        time.sleep(0.05)
        return self.linear(x), x


class _Provider:
    """Data provider that can be sent to other processes."""

    storage_folder = splits_filepath = dataset_class = None
    data_loader_class = data_loader_args = outer_folds = inner_folds = None
    outer_k = inner_k = exp_seed = 0

    def __init__(self, *_args):
        pass

    def _set_nothing(self, _value):
        """There is only one fold."""

    set_outer_k = set_inner_k = set_exp_seed = _set_nothing

    def _get_loader(
        self, batch_size, shuffle, ddp_rank=None, ddp_world_size=1
    ):
        """Return the same data for all splits, divided among the ranks."""
        x = torch.linspace(-1, 1, 8).unsqueeze(1)
        dataset = TensorDataset(x, 3 * x + x**2)
        sampler = None
        if ddp_rank is not None:
            sampler = DistributedSampler(
                dataset, ddp_world_size, ddp_rank, shuffle=shuffle
            )
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler)

    get_inner_train = get_inner_val = _get_loader
    get_outer_train = get_outer_val = get_outer_test = _get_loader

    def get_dim_input_features(self):
        """Return the number of features."""
        return 1

    get_dim_target = get_dim_input_features


class _TwoProcesses(Experiment):
    """DDP on CPU: one process per rank, without any GPU."""

    def _should_use_ddp(self):
        return True

    def _setup_ddp(self, rank, world_size, master_port):
        torch.distributed.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{master_port}",
            rank=rank,
            world_size=world_size,
        )

    def _set_worker_device(self, ddp_rank):
        pass

    def _wrap_ddp_model(self, model, ddp_rank):
        return torch.nn.parallel.DistributedDataParallel(model)


@pytest.fixture
def _two_processes(monkeypatch):
    """Ask for two processes."""
    monkeypatch.setenv(MLWIZ_RAY_NUM_GPUS_PER_TASK, "2")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)


@pytest.mark.parametrize("method", ["run_valid", "run_test"])
def test_ddp_gives_the_results_of_one_process(
    tmp_path, _two_processes, method
):
    """The batches are the same, so also the gradients and the results."""
    outcomes = []
    for experiment_class in (Experiment, _TwoProcesses):
        messages = []
        experiment = experiment_class(CONFIG, str(tmp_path), 7)
        results = getattr(experiment, method)(
            _Provider(), -1, None, progress_callback=messages.append
        )
        outcomes.append(results)
        assert messages[0]["type"] == "START_CONFIG"

    expected, results = outcomes
    assert len(results) == len(expected) == (2 if method == "run_valid" else 3)
    for split, expected_split in zip(results, expected):
        for kind, metrics in expected_split.items():
            assert split[kind] == pytest.approx(
                {name: value.item() for name, value in metrics.items()}
            )


def test_ddp_run_can_be_stopped(tmp_path, _two_processes):
    """The request to stop reaches the processes."""
    experiment = _TwoProcesses({**CONFIG, "epochs": 10**6}, str(tmp_path), 7)
    with pytest.raises(ExperimentTerminated):
        experiment.run_valid(
            _Provider(), -1, None, should_terminate=lambda: True
        )


def test_the_seed_determines_all_random_numbers(tmp_path):
    """Two experiments with the same seed draw the same numbers."""
    draws = []
    for seed in (1, 1, 2):
        Experiment(CONFIG, str(tmp_path), seed)
        draws.append((random.random(), np.random.rand(), torch.rand(1).item()))
    assert draws[0] == draws[1]
    assert all(a != b for a, b in zip(draws[0], draws[2]))


@pytest.mark.parametrize(
    "device,available,visible,requested,expected",
    [
        ("cuda", True, 2, "2", True),
        ("cuda", True, 3, "2.0", True),
        ("cuda", True, 1, "2", False),
        ("cuda", True, 2, "1", False),
        ("cuda", True, 2, "1.5", False),
        ("cuda", True, 2, "many", False),
        ("cuda", True, 2, None, False),
        ("cuda", False, 2, "2", False),
        ("cpu", True, 2, "2", False),
    ],
)
def test_when_ddp_is_used(
    tmp_path, monkeypatch, device, available, visible, requested, expected
):
    """DDP needs several whole GPUs for the run, all of them visible."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    if requested is None:
        monkeypatch.delenv(MLWIZ_RAY_NUM_GPUS_PER_TASK, raising=False)
    else:
        monkeypatch.setenv(MLWIZ_RAY_NUM_GPUS_PER_TASK, requested)
    experiment = Experiment({**CONFIG, "device": device}, str(tmp_path), 0)
    assert experiment._should_use_ddp() == expected
