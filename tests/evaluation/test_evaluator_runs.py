"""Which runs the evaluator executes, and what is left after an interruption.

Ray is replaced by a stand-in that executes a job when its result is requested,
so that every possible interruption can be tried quickly.
"""

import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

import mlwiz.evaluation.evaluator as evaluator
from mlwiz.evaluation.bayesian_search import BayesianSearch
from mlwiz.static import LOSS, MAIN_LOSS, MAIN_SCORE, SCORE

CONFIGS, OUTER, INNER, RUNS, FINAL_RUNS = 3, 2, 2, 2, 2
TOTAL_RUNS = OUTER * (CONFIGS * INNER * RUNS + FINAL_RUNS)

executed = []  # what each executed run received, in order


class _Provider:
    """Data provider that only remembers the folds and the seed."""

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


class _Experiment:
    """Experiment whose results depend on its configuration, folds and seed."""

    fail_at = None

    def __init__(self, config, folder, seed):
        self.config, self.folder, self.seed = config, folder, seed

    def _run(self, splits, provider):
        assert provider.exp_seed == self.seed
        fold = (provider.outer_k, provider.inner_k)
        executed.append((Path(self.folder), fold, self.seed))
        if len(executed) == self.fail_at:
            raise ValueError("out of memory")
        value = (self.config["hp"] + 1) * (1 + self.seed % 100 / 1000)
        return tuple(
            {
                LOSS: {MAIN_LOSS: value + i, "aux": value},
                SCORE: {MAIN_SCORE: value - i, "aux": -value},
            }
            for i in range(splits)
        )

    def run_valid(self, provider, _timeout, _logger, **_callbacks):
        """Return training and validation results."""
        assert provider.inner_k is not None
        return self._run(2, provider)

    def run_test(self, provider, _timeout, _logger, **_callbacks):
        """Return training, validation and test results."""
        assert provider.inner_k is None
        return self._run(3, provider)


class _RemoteFunction:
    """A Ray task that is executed when its result is requested."""

    def __init__(self, function):
        self.function = function

    def options(self, **_options):
        """Ignore the resources of the task."""
        return self

    def remote(self, *args):
        """Return a job. Its arguments are frozen now, as Ray does."""
        provider = _Provider()
        provider.__dict__.update(args[2].__dict__)
        return lambda: self.function(*args[:2], provider, *args[3:])


@pytest.fixture(autouse=True)
def _no_ray(monkeypatch):
    """Replace Ray and the progress UI."""
    task = evaluator.run_experiment
    monkeypatch.setattr(
        evaluator,
        "run_experiment",
        _RemoteFunction(getattr(task, "_function", task)),
    )
    monkeypatch.setattr(
        evaluator,
        "ray",
        SimpleNamespace(
            get=lambda job: job(),
            # The last job finishes first
            wait=lambda jobs: ([jobs[-1]], jobs[:-1]),
        ),
    )
    monkeypatch.setattr(
        evaluator,
        "ProgressManagerActor",
        SimpleNamespace(remote=lambda: None),
    )
    monkeypatch.setattr(
        evaluator,
        "ProgressManager",
        lambda *_args, **_kwargs: SimpleNamespace(
            update_state=lambda: None, set_model_configs=lambda _configs: None
        ),
    )
    executed.clear()


def _evaluate(folder, search, debug, fail_at=None):
    """Launch the evaluator on ``folder`` and return it."""
    module = "tests.evaluation.test_evaluator_runs"
    config = {
        "dataset": {
            "storage_folder": "DATA",
            "dataset_class": "builtins.list",
            "data_splits_file": "unused.splits",
        },
        "resources": {
            "device": "cpu",
            "max_cpus": 1,
            "max_gpus": 0,
            "gpus_per_task": 0,
        },
        "reproducibility": {"seed": 42},
        "data_loading": {
            "dataset_getter": f"{module}._Provider",
            "data_loader": {
                "class_name": "torch.utils.data.DataLoader",
                "args": {},
            },
        },
        "experiment": {
            "exp_name": "test",
            "result_folder": str(folder),
            "experiment": f"{module}._Experiment",
            "model_selection_criteria": [
                {"metric": "main_score", "direction": "max"}
            ],
            "evaluate_every": 1,
            "risk_assessment_training_runs": FINAL_RUNS,
            "model_selection_training_runs": RUNS,
        },
    }
    if search == "grid":
        configs = evaluator.Grid({**config, "grid": {"hp": [0, 1, 2]}})
        assesser_class = evaluator.RiskAssesser
    else:
        space = {
            "budget": CONFIGS,
            "random_starts": 1,
            "candidate_pool_size": 8,
            "ei_xi": 0.01,
            "hp": {
                "sample_method": "mlwiz.evaluation.util.randint",
                "args": [0, 9],
            },
        }
        configs = BayesianSearch({**config, "bayes": space})
        assesser_class = evaluator.BayesOptRiskAssesser
    configs.telegram_config = None

    _Experiment.fail_at = fail_at
    assesser = assesser_class(
        OUTER,
        INNER,
        _Experiment,
        str(folder),
        "unused.splits",
        configs,
        risk_assessment_training_runs=FINAL_RUNS,
        model_selection_training_runs=RUNS,
        higher_is_better=None,
        gpus_per_task=0,
    )
    assesser.risk_assessment(debug=debug)
    return assesser


def _results(folder):
    """Return the content of every result file written by the evaluator."""
    return {
        path.relative_to(folder): json.loads(path.read_text())
        for path in Path(folder).rglob("*")
        if path.suffix in (".json", ".info")
    }


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("search", ["grid", "bayes"])
def test_every_run_is_executed_once_with_its_folds_and_seed(
    tmp_path, search, debug
):
    """Each folder must receive its own folds and seed."""
    assesser = _evaluate(tmp_path, search, debug)

    expected = {}
    for outer_k in range(OUTER):
        folder = tmp_path / "MODEL_ASSESSMENT" / f"OUTER_FOLD_{outer_k + 1}"
        for i in range(FINAL_RUNS):
            expected[folder / f"final_run{i + 1}", (outer_k, None)] = (
                assesser.final_runs_seeds[outer_k][i]
            )
        for config_id, inner_k, i in product(
            range(CONFIGS), range(INNER), range(RUNS)
        ):
            run_folder = Path(
                folder,
                "MODEL_SELECTION",
                f"config_{config_id + 1}",
                f"INNER_FOLD_{inner_k + 1}",
                f"run_{i + 1}",
            )
            expected[run_folder, (outer_k, inner_k)] = (
                assesser.model_selection_seeds[outer_k][config_id][inner_k][i]
            )
    assert len(executed) == TOTAL_RUNS
    assert {run[:2]: run[2] for run in executed} == expected


def test_config_results_contain_each_metric_once(tmp_path):
    """The main loss and score must not appear under other names too."""
    _evaluate(tmp_path, "grid", debug=True)

    for path in tmp_path.rglob("config_results.json"):
        results = json.loads(path.read_text())
        expected = {
            f"{split}_{metric}"
            for split in ("training", "validation")
            for metric in ("loss", "score", "aux_loss", "aux_score")
        }
        averages = {key[4:] for key in results if key.startswith("avg_")}
        assert averages == expected
        assert all(set(fold) == expected for fold in results["folds"])


@pytest.mark.parametrize("search", ["grid", "bayes"])
def test_debug_mode_gives_the_same_results(tmp_path, search):
    """Debug mode changes how runs are executed, not their results."""
    _evaluate(tmp_path / "ray", search, debug=False)
    _evaluate(tmp_path / "debug", search, debug=True)

    assert _results(tmp_path / "ray") == _results(tmp_path / "debug")


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("search", ["grid", "bayes"])
def test_relaunch_after_a_failure_gives_the_same_results(
    tmp_path, search, debug
):
    """Whichever run fails, a relaunch executes only what is missing."""
    _evaluate(tmp_path / "complete", search, debug)
    expected = _results(tmp_path / "complete")

    for fail_at in range(1, TOTAL_RUNS + 1):
        folder = tmp_path / f"failed_{fail_at}"
        executed.clear()
        assesser = _evaluate(folder, search, debug, fail_at)
        assert "failed" in assesser.failure_message
        assert not list(folder.rglob("assessment_results.json"))

        completed = len(executed) - 1
        executed.clear()
        assesser = _evaluate(folder, search, debug)
        assert assesser.failure_message is None
        assert len(executed) == TOTAL_RUNS - completed
        assert _results(folder) == expected


def test_wait_configs_tells_whether_all_runs_succeeded(tmp_path, monkeypatch):
    """``wait_configs`` returns ``False`` if a run failed."""
    outcomes = []
    wait_configs = evaluator.RiskAssesser.wait_configs
    monkeypatch.setattr(
        evaluator.RiskAssesser,
        "wait_configs",
        lambda self, skipped: outcomes.append(wait_configs(self, skipped)),
    )

    _evaluate(tmp_path, "grid", debug=False, fail_at=3)
    executed.clear()
    _evaluate(tmp_path, "grid", debug=False)

    assert outcomes == [False, True]
