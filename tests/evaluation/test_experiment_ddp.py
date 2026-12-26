"""How a DDP run reports errors and termination requests to its caller.

The only rank is executed in this process, instead of spawning one per GPU.
"""

from pathlib import Path

import pytest

import mlwiz.experiment.experiment as experiment_module
from mlwiz.exceptions import ExperimentTerminated
from mlwiz.experiment.experiment import Experiment
from mlwiz.static import EXPERIMENT_ERRFILE, MLWIZ_RAY_NUM_GPUS_PER_TASK


class _Provider:
    """Data provider with the attributes that are sent to each rank."""

    storage_folder = splits_filepath = "unused"
    dataset_class = data_loader_class = object
    data_loader_args = {}
    outer_folds = inner_folds = 1

    def __init__(self, *_args):
        self.outer_k = self.inner_k = self.exp_seed = None

    def set_outer_k(self, k):
        """Set the outer fold."""
        self.outer_k = k

    def set_inner_k(self, k):
        """Set the inner fold."""
        self.inner_k = k

    def set_exp_seed(self, seed):
        """Set the seed."""
        self.exp_seed = seed


class _Experiment(Experiment):
    """Experiment that always uses DDP, without initializing it."""

    outcome = None

    def _should_use_ddp(self):
        return True

    def _setup_ddp(self, rank, world_size, master_port):
        pass

    def _run_valid_impl(self, provider, *_args, ddp_rank, **_kwargs):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return provider.outer_k, provider.inner_k, provider.exp_seed, ddp_rank


def _run_valid(tmp_path, monkeypatch, outcome=None):
    """Execute a validation run that ends with ``outcome``."""
    monkeypatch.setenv(MLWIZ_RAY_NUM_GPUS_PER_TASK, "2")
    monkeypatch.setattr(experiment_module.torch.cuda, "device_count", int)
    monkeypatch.setattr(
        experiment_module.mp,
        "spawn",
        lambda worker, nprocs, args: worker(0, *args),
    )
    monkeypatch.setattr(_Experiment, "outcome", outcome)
    provider = _Provider()
    provider.set_outer_k(1)
    provider.set_inner_k(2)
    provider.set_exp_seed(3)
    return _Experiment({}, str(tmp_path), 0).run_valid(provider, -1, None)


def test_ddp_returns_the_results_of_the_first_rank(tmp_path, monkeypatch):
    """Each rank receives the same folds and seed as a normal run."""
    assert _run_valid(tmp_path, monkeypatch) == (1, 2, 3, 0)


def test_ddp_error_is_raised_and_logged(tmp_path, monkeypatch):
    """The user sees the original error, not that a worker exited."""
    with pytest.raises(ValueError, match="wrong shape"):
        _run_valid(tmp_path, monkeypatch, ValueError("wrong shape"))
    assert "wrong shape" in Path(tmp_path, EXPERIMENT_ERRFILE).read_text()


def test_stopped_ddp_run_is_not_a_failure(tmp_path, monkeypatch):
    """A stopped run is reported as such, and leaves no error file."""
    with pytest.raises(ExperimentTerminated):
        _run_valid(tmp_path, monkeypatch, ExperimentTerminated("stopped"))
    assert not Path(tmp_path, EXPERIMENT_ERRFILE).exists()
