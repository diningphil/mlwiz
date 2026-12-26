"""Which runs the evaluator executes, and what is left after an interruption.

Ray is replaced by a stand-in that executes a job when its result is requested,
so that every possible interruption can be tried quickly.

``reference_evaluations.json`` was recorded with mlwiz 1.8.4, after fixing only
the bugs of its evaluator that are listed in the changelog. If a change of
behavior is intended, call ``record_all_evaluations()`` and review the
differences in the file.
"""

import json
from copy import copy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

import mlwiz.evaluation.evaluator as evaluator
from mlwiz.evaluation.bayesian_search import BayesianSearch
from mlwiz.static import LOSS, MAIN_LOSS, MAIN_SCORE, SCORE

CONFIGS, OUTER, INNER, RUNS, FINAL_RUNS = 3, 2, 2, 2, 2
TOTAL_RUNS = OUTER * (CONFIGS * INNER * RUNS + FINAL_RUNS)

REFERENCE = Path(__file__).with_name("reference_evaluations.json")
# name: (search, options of the first launch and of the next one)
EVALUATIONS = {
    "grid": ("grid", {}),
    "grid with a priority": ("grid", {"execute_config_id": 2, "fail_at": 9}),
    "grid without the best one": ("grid", {"skip_config_ids": [3]}),
    "one configuration": ("one configuration", {}),
    "bayes": ("bayes", {"fail_at": 14}),  # a final run
}

launched = []  # the jobs, in order
executed = []  # what each executed run received, in order
stopped = []  # what the evaluator stopped, in order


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
    error = ValueError("out of memory")

    def __init__(self, config, folder, seed):
        self.config, self.folder, self.seed = config, folder, seed

    def _run(self, splits, provider):
        assert provider.exp_seed == self.seed
        fold = (provider.outer_k, provider.inner_k)
        executed.append((Path(self.folder), fold, self.seed))
        if len(executed) == self.fail_at:
            raise self.error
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
        """Return a job. Its provider is frozen now, as Ray does."""
        args = [copy(arg) if isinstance(arg, _Provider) else arg for arg in args]
        launched.append(lambda: self.function(*args))
        return launched[-1]


@pytest.fixture(autouse=True)
def _no_ray(monkeypatch):
    """Replace Ray and the progress UI."""
    _replace_ray(monkeypatch)


def _replace_ray(monkeypatch):
    """Use the stand-ins, and forget the runs of the previous test."""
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
            cancel=lambda job, force: stopped.append((job, force)),
        ),
    )
    monkeypatch.setattr(
        evaluator,
        "ProgressManagerActor",
        SimpleNamespace(
            remote=lambda: SimpleNamespace(
                is_terminated=SimpleNamespace(remote=lambda: lambda: False),
                terminate=SimpleNamespace(
                    remote=lambda: stopped.append("workers")
                ),
                close=SimpleNamespace(
                    remote=lambda: stopped.append("progress")
                ),
            )
        ),
    )
    monkeypatch.setattr(
        evaluator,
        "ProgressManager",
        lambda *_args, **_kwargs: SimpleNamespace(
            update_state=lambda: None, set_model_configs=lambda _configs: None
        ),
    )
    monkeypatch.setattr(evaluator, "clear_screen", lambda: None)
    launched.clear()
    executed.clear()
    stopped.clear()


def _evaluate(folder, search, debug, fail_at=None, telegram=None, **options):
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
    if search != "bayes":
        values = [1] if search == "one configuration" else [0, 1, 2]
        configs = evaluator.Grid({**config, "grid": {"hp": values}})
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
    configs.telegram_config = telegram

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
    assesser.risk_assessment(debug=debug, **options)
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


def _leaves(value, name=""):
    """Return all values of a nested object, by name."""
    if isinstance(value, float):
        return {name: round(value, 9)}
    if isinstance(value, str):  # Errors: without the lines of code
        return {name: value.split("\nTraceback")[0]}
    if not isinstance(value, (dict, list, tuple)):
        return {name: value}
    items = value.items() if isinstance(value, dict) else enumerate(value)
    return {
        key: leaf
        for child, item in items
        if child != "elapsed"
        for key, leaf in _leaves(item, f"{name}/{child}").items()
    }


def _record_evaluation(name, folder, monkeypatch):
    """Return the runs, the messages and the files of an evaluation."""
    search, options = EVALUATIONS[name]
    messages = []
    monkeypatch.setattr(
        evaluator,
        "_push_progress_update",
        lambda _actor, payload: messages.append(_leaves(payload)),
    )
    monkeypatch.setattr(
        evaluator,
        "send_telegram_update",
        lambda _token, _chat, text: messages.append({"telegram": text}),
    )
    telegram = {
        "bot_token": "",
        "bot_chat_ID": "",
        "log_model_selection": True,
        "log_final_runs": True,
    }
    folder = folder / "evaluation"  # This name is in the messages.
    folder.mkdir()
    _evaluate(folder, search, debug=False, telegram=telegram, **options)
    messages.append({"launch": "completes the first one"})
    options = {**options, "fail_at": None}
    _evaluate(folder, search, debug=False, telegram=telegram, **options)
    record = {
        "runs": [
            [str(run.relative_to(folder)), *fold, seed]
            for run, fold, seed in executed
        ],
        "messages": messages,
        "files": {
            str(path): _leaves(content)
            for path, content in sorted(_results(folder).items())
            # The manifest contains the version of mlwiz.
            if path.name.endswith(("_results.json", "winner_config.json"))
        },
    }
    # Use the same path in every recording, and the types of JSON.
    return json.loads(json.dumps(record).replace(str(folder), "FOLDER"))


def record_all_evaluations():
    """Write the reference."""
    reference = {}
    for name in EVALUATIONS:
        with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as m:
            _replace_ray(m)
            reference[name] = _record_evaluation(name, Path(folder), m)
    lines = json.dumps(reference).replace('}, "', '},\n"')
    REFERENCE.write_text(lines.replace("}, {", "},\n{") + "\n")


@pytest.mark.parametrize("name", EVALUATIONS)
def test_evaluation_is_the_same_as_in_1_8_4(name, tmp_path, monkeypatch):
    """Compare the runs, the progress, the Telegram messages and the files."""
    record = _record_evaluation(name, tmp_path, monkeypatch)
    expected = json.loads(REFERENCE.read_text())[name]

    assert record["runs"] == expected["runs"]
    assert record["messages"] == expected["messages"]
    assert list(record["files"]) == list(expected["files"])
    for path, content in record["files"].items():
        assert content == pytest.approx(expected["files"][path]), path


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


@pytest.mark.parametrize("fail_at", [3, TOTAL_RUNS])
@pytest.mark.parametrize("search", ["grid", "bayes"])
def test_ctrl_c_stops_all_jobs(tmp_path, monkeypatch, search, fail_at):
    """An interrupted evaluation can be launched again."""
    _evaluate(tmp_path / "complete", search, debug=False)
    assert stopped == ["progress"]
    launched.clear()
    executed.clear()
    stopped.clear()

    monkeypatch.setattr(_Experiment, "error", KeyboardInterrupt())
    folder = tmp_path / "interrupted"
    assesser = _evaluate(folder, search, debug=False, fail_at=fail_at)
    assert assesser.failure_message == "Execution interrupted by user."
    assert (stopped[0], stopped[-1]) == ("workers", "progress")
    assert set(stopped[1:-1]) == {(job, True) for job in launched}
    assert len(executed) == fail_at

    _evaluate(folder, search, debug=False)
    assert _results(folder) == _results(tmp_path / "complete")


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
