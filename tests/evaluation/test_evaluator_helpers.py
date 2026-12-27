"""
Unit tests for small helpers in :mod:`mlwiz.evaluation.evaluator`.

The evaluator module contains several IO-light helpers and Ray wrappers that
are difficult to cover via the distributed code paths (remote tasks run in
separate processes). These tests exercise those helpers directly in-process.
"""

from __future__ import annotations

import json
import os
import types

import numpy as np
import pytest
from ray.exceptions import ActorDiedError, ActorUnavailableError

import mlwiz.evaluation.evaluator as evaluator
from mlwiz.static import (
    EXPERIMENT_LOGFILE,
    LOSS,
    MAIN_LOSS,
    MAIN_SCORE,
    MLWIZ_RAY_NUM_GPUS_PER_TASK,
    SCORE,
)
from mlwiz.util import atomic_dill_save, dill_load


def _unwrap_ray_remote(remote_obj):
    """
    Return the underlying Python function for a Ray-remote wrapper.

    Ray's API has changed attribute names across versions; this helper keeps
    the tests compatible across the supported Ray range.
    """
    for attr in ("python_func", "_function", "func", "__wrapped__"):
        candidate = getattr(remote_obj, attr, None)
        if callable(candidate):
            return candidate
    raise AssertionError(f"Cannot unwrap Ray remote function: {remote_obj!r}")


def test_send_telegram_update_builds_url_and_returns_json(monkeypatch):
    """Ensure telegram helper calls requests.get and returns decoded JSON."""
    captured = {}

    class _Resp:
        """Response stub returning a fixed JSON payload."""

        def json(self):
            """Return a deterministic JSON-like dict."""
            return {"ok": True}

    def _fake_get(url, timeout):
        """Capture the URL and return a stub response."""
        captured["url"] = url
        return _Resp()

    monkeypatch.setattr(evaluator.requests, "get", _fake_get)

    res = evaluator.send_telegram_update("TOKEN", "CHAT", "Hello")
    assert res == {"ok": True}
    assert "TOKEN" in captured["url"]
    assert "chat_id=CHAT" in captured["url"]
    assert "text=Hello" in captured["url"]


def test_record_run_failure_sends_one_telegram_warning(monkeypatch, tmp_path):
    """Failed runs should notify Telegram once with run context."""
    assessor = object.__new__(evaluator.RiskAssesser)
    assessor.model_configs = types.SimpleNamespace(telegram_config={})
    assessor.exp_path = str(tmp_path / "experiment")
    assessor.telegram_bot_token = "TOKEN"
    assessor.telegram_bot_chat_ID = "CHAT"
    assessor.failure_message = None
    assessor._failure_notification_sent = False

    sent = []
    monkeypatch.setattr(
        evaluator,
        "send_telegram_update",
        lambda token, chat_id, message: sent.append(
            (token, chat_id, message)
        ),
    )

    assessor._record_run_failure(
        "A final run failed.",
        run_kind="final run",
        outer_k=1,
        run_id=2,
    )
    assessor._record_run_failure("Another run failed.", run_kind="final run")

    assert assessor.failure_message == "A final run failed."
    assert len(sent) == 1
    assert sent[0][0:2] == ("TOKEN", "CHAT")
    assert "Run failed" in sent[0][2]
    assert "Type: *final run*" in sent[0][2]
    assert "Outer fold: *2*" in sent[0][2]
    assert "Run: *3*" in sent[0][2]


def test_extract_and_sum_elapsed_seconds_sums_all_matches(tmp_path):
    """Verify elapsed seconds extraction and summation from a log file."""
    log_path = tmp_path / "experiment.log"
    log_path.write_text(
        "\n".join(
            [
                "noise",
                "Total time of the experiment in seconds: 1.5 ",
                "noise",
                "Total time of the experiment in seconds: 2 \n",
            ]
        )
    )

    assert evaluator.extract_and_sum_elapsed_seconds(
        str(log_path)
    ) == pytest.approx(3.5)


def test_mean_std_ci_matches_numpy():
    """Mean/std/CI helper should match the corresponding NumPy computations."""
    values = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
    mean, std, ci = evaluator._mean_std_ci(values)

    assert mean == pytest.approx(values.mean())
    assert std == pytest.approx(values.std())
    assert ci == pytest.approx(1.96 * (values.std() / np.sqrt(len(values))))


def test_metric_names_can_contain_those_of_the_main_metrics():
    """``domain_loss`` contains ``main_loss``, but it is another metric."""
    results = {
        LOSS: {"domain_loss": 1.0, MAIN_LOSS: 2.0},
        SCORE: {"domain_score": 3.0, MAIN_SCORE: 4.0},
    }

    _, statistics = evaluator._average_results([(results, results, None)])

    assert statistics["validation_domain_loss_loss"] == 1.0
    assert statistics["validation_loss"] == 2.0
    assert statistics["validation_domain_score_score"] == 3.0
    assert statistics["validation_score"] == 4.0


def test_push_progress_update_deepcopies_payload():
    """Progress updates should deepcopy payloads before forwarding."""

    class _Recorder:
        """Actor method stub that records received payloads."""

        def __init__(self):
            """Initialize the payload capture list."""
            self.payloads = []

        def remote(self, payload):
            """Record a payload as if called via Ray actor handle."""
            self.payloads.append(payload)

    actor = types.SimpleNamespace(push=_Recorder())

    payload = {"nested": [1, 2]}
    evaluator._push_progress_update(actor, payload)
    payload["nested"].append(3)

    assert actor.push.payloads == [{"nested": [1, 2]}]


def test_get_ray_num_gpus_per_task_parses_env(monkeypatch):
    """GPU env parsing should handle unset/invalid/negative values."""
    monkeypatch.delenv(MLWIZ_RAY_NUM_GPUS_PER_TASK, raising=False)
    assert evaluator._get_ray_num_gpus_per_task(default=0.3) == pytest.approx(
        0.3
    )

    monkeypatch.setenv(MLWIZ_RAY_NUM_GPUS_PER_TASK, "0.5")
    assert evaluator._get_ray_num_gpus_per_task(default=0.0) == pytest.approx(
        0.5
    )

    monkeypatch.setenv(MLWIZ_RAY_NUM_GPUS_PER_TASK, "-1")
    assert evaluator._get_ray_num_gpus_per_task(default=0.7) == pytest.approx(
        0.7
    )

    monkeypatch.setenv(MLWIZ_RAY_NUM_GPUS_PER_TASK, "not-a-float")
    assert evaluator._get_ray_num_gpus_per_task(default=0.9) == pytest.approx(
        0.9
    )


def test_set_cuda_memory_limit_from_env_calls_torch_cuda(monkeypatch):
    """When CUDA is available, the memory fraction should be set per visible GPU."""
    monkeypatch.setenv(MLWIZ_RAY_NUM_GPUS_PER_TASK, "0.25")

    calls = []

    class _Mem:
        """Stub for ``torch.cuda.memory`` module."""

        @staticmethod
        def set_per_process_memory_fraction(value, device=None):
            """Record the requested memory fraction and device."""
            calls.append((value, str(device)))

    class _Cuda:
        """Minimal torch.cuda stand-in implementing only used methods."""

        memory = _Mem

        @staticmethod
        def is_available():
            """Report CUDA availability."""
            return True

        @staticmethod
        def init():
            """No-op CUDA initialization."""
            return None

        @staticmethod
        def device_count():
            """Return a fixed number of visible devices."""
            return 2

    monkeypatch.setattr(evaluator.torch, "cuda", _Cuda)
    evaluator._set_cuda_memory_limit_from_env()

    assert calls == [
        (pytest.approx(0.25), "cuda:0"),
        (pytest.approx(0.25), "cuda:1"),
    ]


@pytest.mark.parametrize(
    "error, expected",
    [
        (RuntimeError("boom"), True),
        (ActorDiedError(), True),
        (ActorUnavailableError("Connection timed out", b"0" * 16), False),
    ],
)
def test_make_termination_checker_errs_on_safe_side(
    monkeypatch, error, expected
):
    """A run stops if the actor cannot be queried, unless it is temporary."""

    class _Terminated:
        """Actor method stub returning an opaque reference."""

        def remote(self):
            """Return a dummy reference."""
            return object()

    actor = types.SimpleNamespace(is_terminated=_Terminated())

    monkeypatch.setattr(evaluator.time, "time", lambda: 1.0)
    monkeypatch.setattr(
        evaluator.ray,
        "get",
        lambda _obj: (_ for _ in ()).throw(error),
    )

    should_terminate = evaluator._make_termination_checker(
        actor, min_interval=0.0
    )
    assert should_terminate() is expected


def test_run_experiment_executes_in_process(tmp_path, monkeypatch):
    """Execute Ray remote wrappers in-process and assert saved artifacts."""
    monkeypatch.setenv(MLWIZ_RAY_NUM_GPUS_PER_TASK, "0.0")
    monkeypatch.setattr(evaluator.ray, "get", lambda obj: obj)

    pushed = []

    class _Push:
        """Actor push method stub that records payloads."""

        def remote(self, payload):
            """Record a pushed payload."""
            pushed.append(payload)

    class _Terminated:
        """Actor termination flag method stub."""

        def remote(self):
            """Return a fixed termination status."""
            return False

    progress_actor = types.SimpleNamespace(
        push=_Push(), is_terminated=_Terminated()
    )

    class _DatasetGetter:
        """Minimal dataset getter stub exposing ``outer_k`` and ``inner_k`` fields."""

        def __init__(self, outer_k, inner_k):
            """
            Initialize dataset getter stand-in.

            Args:
                outer_k: Outer fold id.
                inner_k: Inner fold id or ``None``.
            """
            self.outer_k = outer_k
            self.inner_k = inner_k

    class _Experiment:
        """Experiment stub implementing ``run_valid``/``run_test`` and writing logs."""

        def __init__(self, _config, exp_path, _seed):
            """
            Initialize experiment stub.

            Args:
                _config: Experiment configuration (unused).
                exp_path: Folder where the experiment writes its log file.
                _seed: Experiment seed (unused).
            """
            self.exp_path = exp_path

        def run_valid(
            self,
            dataset_getter,
            training_timeout_seconds,
            logger,
            progress_callback=None,
            should_terminate=None,
        ):
            """Write an experiment log and return deterministic train/val results."""
            os.makedirs(self.exp_path, exist_ok=True)
            with open(
                os.path.join(self.exp_path, EXPERIMENT_LOGFILE), "w"
            ) as f:
                f.write("Total time of the experiment in seconds: 1.5 \n")
                f.write("Total time of the experiment in seconds: 2 \n")
            if progress_callback is not None:
                progress_callback(
                    {"type": "progress", "outer": dataset_getter.outer_k}
                )
            return (
                {LOSS: {MAIN_LOSS: 1.0}, SCORE: {MAIN_SCORE: 2.0}},
                {LOSS: {MAIN_LOSS: 3.0}, SCORE: {MAIN_SCORE: 4.0}},
            )

        def run_test(
            self,
            dataset_getter,
            training_timeout_seconds,
            logger,
            progress_callback=None,
            should_terminate=None,
        ):
            """Write an experiment log and return deterministic train/val/test results."""
            os.makedirs(self.exp_path, exist_ok=True)
            with open(
                os.path.join(self.exp_path, EXPERIMENT_LOGFILE), "w"
            ) as f:
                f.write("Total time of the experiment in seconds: 1 \n")
            if progress_callback is not None:
                progress_callback(
                    {"type": "progress", "outer": dataset_getter.outer_k}
                )
            return (
                {LOSS: {MAIN_LOSS: 1.0}, SCORE: {MAIN_SCORE: 2.0}},
                {LOSS: {MAIN_LOSS: 3.0}, SCORE: {MAIN_SCORE: 4.0}},
                {LOSS: {MAIN_LOSS: 5.0}, SCORE: {MAIN_SCORE: 6.0}},
            )

    run_experiment = _unwrap_ray_remote(evaluator.run_experiment)

    def _run(name, inner_k):
        """Execute one run in process and return it with its elapsed time."""
        run = evaluator.Run(
            outer_k=0,
            inner_k=inner_k,
            config_id=0,
            run_id=0,
            config={},
            seed=0,
            folder=str(tmp_path / name),
        )
        elapsed = run_experiment(
            run,
            _Experiment,
            _DatasetGetter(outer_k=0, inner_k=inner_k),
            training_timeout_seconds=-1,
            logger=None,
            progress_actor=progress_actor,
        )
        return run, elapsed

    run, elapsed = _run("fold", inner_k=1)
    assert not run.is_final
    assert elapsed == pytest.approx(3.5)
    train_res, val_res, elapsed = dill_load(run.results_path)
    assert train_res[LOSS][MAIN_LOSS] == pytest.approx(1.0)
    assert val_res[SCORE][MAIN_SCORE] == pytest.approx(4.0)
    assert elapsed == pytest.approx(3.5)

    run, elapsed = _run("final", inner_k=None)
    assert run.is_final
    assert elapsed == pytest.approx(1.0)
    train_res, val_res, test_res, elapsed = dill_load(run.results_path)
    assert test_res[SCORE][MAIN_SCORE] == pytest.approx(6.0)
    assert elapsed == pytest.approx(1.0)
    assert pushed  # progress updates were forwarded


def _structured_grid_config(tmp_path, exp_name, criteria):
    """Return a minimal experiment config using the MLWiz 1.7 schema."""
    return {
        "dataset": {
            "storage_folder": str(tmp_path / "DATA"),
            "dataset_class": "builtins.list",
            "data_splits_file": str(tmp_path / "dummy.splits"),
        },
        "resources": {
            "device": "cpu",
            "max_cpus": 1,
            "max_gpus": 0,
            "gpus_per_task": 0,
        },
        "reproducibility": {"seed": 42},
        "data_loading": {
            "dataset_getter": "mlwiz.data.provider.DataProvider",
            "data_loader": {
                "class_name": "torch.utils.data.DataLoader",
                "args": {"num_workers": 0, "pin_memory": False},
            },
        },
        "experiment": {
            "exp_name": exp_name,
            "result_folder": str(tmp_path / "RESULTS"),
            "experiment": "mlwiz.experiment.Experiment",
            "model_selection_criteria": criteria,
            "evaluate_every": 1,
            "risk_assessment_training_runs": 1,
            "model_selection_training_runs": 1,
        },
        "grid": {"hp_id": [0, 1]},
    }


def test_compute_best_hyperparameters_uses_ordered_criteria(tmp_path):
    """
    Model selection should follow the configured criteria lexicographically.
    """
    configs_dict = _structured_grid_config(
        tmp_path,
        "criteria_test",
        [
            {"metric": "main_score", "direction": "max"},
            {"metric": "aux", "source": "score", "direction": "max"},
        ],
    )
    search = evaluator.Grid(configs_dict)
    search.telegram_config = None

    assesser = evaluator.RiskAssesser(
        outer_folds=1,
        inner_folds=1,
        experiment_class=object,
        exp_path=str(tmp_path / "RESULTS"),
        splits_filepath=str(tmp_path / "dummy.splits"),
        model_configs=search,
        risk_assessment_training_runs=1,
        model_selection_training_runs=1,
        higher_is_better=None,
        gpus_per_task=0,
        base_seed=42,
    )

    model_selection_folder = tmp_path / "MODEL_SELECTION"
    config_1 = model_selection_folder / "config_1"
    config_2 = model_selection_folder / "config_2"
    config_1.mkdir(parents=True, exist_ok=True)
    config_2.mkdir(parents=True, exist_ok=True)

    payload_1 = {
        "config": {"hp_id": 0},
        "avg_validation_score": 0.8,
        "std_validation_score": 0.1,
        "avg_validation_aux_score": 0.3,
    }
    payload_2 = {
        "config": {"hp_id": 1},
        "avg_validation_score": 0.8,
        "std_validation_score": 0.2,
        "avg_validation_aux_score": 0.7,
    }
    (config_1 / "config_results.json").write_text(json.dumps(payload_1))
    (config_2 / "config_results.json").write_text(json.dumps(payload_2))

    assesser.compute_best_hyperparameters(
        folder=str(model_selection_folder),
        outer_k=0,
        no_configurations=2,
        skip_config_ids=[],
    )

    winner_path = model_selection_folder / "winner_config.json"
    winner = json.loads(winner_path.read_text())
    assert winner["best_config_id"] == 2


@pytest.mark.parametrize(
    "higher_is_better,scores_and_stds,best",
    [
        (True, [(1, 0), (3, 9), (2, 0)], 2),
        (False, [(2, 0), (3, 0), (1, 9)], 3),
        # Configurations with the same score: the lowest deviation, then the
        # first one
        (True, [(3, 2), (3, 1), (3, 5)], 2),
        (True, [(3, 1), (3, 1), (2, 0)], 1),
        (True, [(3, 1), (2, 0), (3, 2)], 1),
    ],
)
def test_best_configuration_without_criteria(
    tmp_path, higher_is_better, scores_and_stds, best
):
    """Without criteria, the evaluator compares the main validation score."""
    assesser = _grid_assesser(tmp_path)
    assesser.model_selection_criteria = None
    assesser.higher_is_better = higher_is_better
    for i, (score, std) in enumerate(scores_and_stds):
        folder = tmp_path / f"config_{i + 1}"
        folder.mkdir()
        results = {
            "config": {},
            "avg_validation_score": score,
            "std_validation_score": std,
        }
        (folder / "config_results.json").write_text(json.dumps(results))

    assesser.compute_best_hyperparameters(
        str(tmp_path), 0, len(scores_and_stds), skip_config_ids=[]
    )

    winner = json.loads((tmp_path / "winner_config.json").read_text())
    assert winner["best_config_id"] == best


def test_compute_best_hyperparameters_requires_source_for_non_main_metric(
    tmp_path,
):
    """
    Non-main criteria must explicitly specify whether they are score or loss.
    """
    configs_dict = _structured_grid_config(
        tmp_path,
        "criteria_source_required_test",
        [
            {"metric": "main_score", "direction": "max"},
            {"metric": "aux", "direction": "max"},
        ],
    )
    with pytest.raises(ValueError, match="must define 'source'"):
        evaluator.Grid(configs_dict)


def _grid_assesser(tmp_path, telegram_config=None):
    """Return an evaluator over two configurations, without training anything."""
    configs = _structured_grid_config(
        tmp_path, "fixes", [{"metric": "main_score", "direction": "max"}]
    )
    search = evaluator.Grid(configs)
    search.telegram_config = telegram_config
    return evaluator.RiskAssesser(
        1, 1, object, str(tmp_path), "dummy.splits", search, 1, 1, None, 0
    )


def test_telegram_outage_does_not_lose_results(tmp_path, monkeypatch):
    """Results are stored even when the notification cannot be sent."""
    attempts = []

    def _offline(url, timeout):
        attempts.append(timeout)
        raise evaluator.requests.ConnectionError("offline")

    monkeypatch.setattr(evaluator.requests, "get", _offline)
    assesser = _grid_assesser(
        tmp_path,
        {
            "bot_token": "TOKEN",
            "bot_chat_ID": "CHAT",
            "log_model_selection": True,
            "log_final_runs": True,
        },
    )
    outer = tmp_path / "MODEL_ASSESSMENT" / "OUTER_FOLD_1"
    selection = outer / "MODEL_SELECTION"
    for config_id in (1, 2):
        folder = selection / f"config_{config_id}"
        folder.mkdir(parents=True)
        (folder / "config_results.json").write_text(
            json.dumps({"config": {}, "avg_validation_score": config_id})
        )
    (outer / "final_run1").mkdir()
    results = {LOSS: {MAIN_LOSS: 1.0}, SCORE: {MAIN_SCORE: 2.0}}
    atomic_dill_save(
        (results, results, results, 0.0),
        outer / "final_run1" / "run_1_results.dill",
    )

    assesser.compute_best_hyperparameters(str(selection), 0, 2, [])
    assesser.compute_final_runs_score_per_fold(0)
    assesser.compute_risk_assessment_result()

    assert len(attempts) == 3 and None not in attempts
    assert (selection / "winner_config.json").exists()
    assert (outer / "outer_results.json").exists()
    assert (tmp_path / "MODEL_ASSESSMENT/assessment_results.json").exists()


def test_final_run_without_main_loss_can_be_recovered(tmp_path, monkeypatch):
    """The progress message must not fail on results without a main loss."""
    assesser = _grid_assesser(tmp_path)
    assesser.final_runs_seeds = [[0]]
    monkeypatch.setattr(
        assesser,
        "_create_dataset_getter",
        lambda outer_k, inner_k: types.SimpleNamespace(
            outer_k=outer_k, inner_k=inner_k, set_exp_seed=lambda seed: None
        ),
    )
    outer = tmp_path / "MODEL_ASSESSMENT" / "OUTER_FOLD_1"
    (outer / "MODEL_SELECTION").mkdir(parents=True)
    (outer / "MODEL_SELECTION" / "winner_config.json").write_text(
        json.dumps({"best_config_id": 1, "config": {}})
    )
    (outer / "final_run1").mkdir()
    results = {LOSS: {}, SCORE: {"custom": 1.0}}
    atomic_dill_save(
        (results, results, results, 0.0),
        outer / "final_run1" / "run_1_results.dill",
    )

    assesser.run_final_model(0, debug=False)

    [(run, _)] = assesser.completed_final_runs
    assert run.is_final and (run.outer_k, run.run_id) == (0, 0)
