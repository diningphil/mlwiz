"""Tests for the local MLWiz metrics dashboard."""

from __future__ import annotations

import json
import shutil
import sys
import threading
import zipfile
from pathlib import Path
from pydoc import locate
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import torch
import yaml

from mlwiz.static import (
    MODEL_GRAPH_INPUT_SPEC_FILENAME,
)
from mlwiz.ui.dashboard import (
    DashboardRequestHandler,
    DashboardServer,
    MetricsCache,
    ResultsRepository,
    _add_project_root,
    create_server,
    get_args,
)
from mlwiz.ui.dashboard_snapshot import (
    SNAPSHOT_MEMBER,
    SnapshotRepository,
    build_snapshot,
    export_get_args,
    import_get_args,
    read_snapshot,
    write_snapshot,
)


class _TinyGraphModel(torch.nn.Module):
    """Small reconstructable model used by checkpoint-graph tests."""

    def __init__(self, dim_input_features, dim_target, config):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(dim_input_features, 3),
            torch.nn.ReLU(),
        )
        self.output = torch.nn.Linear(3, dim_target)

    def forward(self, inputs):
        return self.output(self.encoder(inputs))


class _DictionaryInputModel(torch.nn.Module):
    """Reconstructable model exercising the custom operator adapter protocol."""

    def __init__(self, dim_input_features, dim_target, config):
        super().__init__()
        self.output = torch.nn.Linear(dim_input_features, dim_target)

    @classmethod
    def supports_model_graph_input(cls, config, input_spec):
        return input_spec.get("kind") == "unsupported"

    def forward(self, inputs):
        return self.output(inputs["features"])

    def model_graph_export_adapter(self, input_spec):
        return {
            "model": _DictionaryInputAdapter(self),
            "inputs": (torch.zeros(2, self.output.in_features),),
            "summary": {
                "kind": "synthetic dictionary",
                "tensors": [
                    {
                        "name": "features",
                        "shape": [2, self.output.in_features],
                        "dtype": "torch.float32",
                    }
                ],
            },
            "tracer": "proxy",
        }


class _DictionaryInputAdapter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features):
        return self.model({"features": features})


def _write_fixture_results(tmp_path):
    """Create a compact model-selection and final-run result hierarchy."""
    experiment = tmp_path / "RESULTS" / "mlp_MNIST"
    assessment = experiment / "MODEL_ASSESSMENT"
    outer = assessment / "OUTER_FOLD_1"
    selection = outer / "MODEL_SELECTION"
    config = selection / "config_2"
    selection_run = config / "INNER_FOLD_1" / "run_1"
    final_run = outer / "final_run1"
    selection_run.mkdir(parents=True)
    final_run.mkdir(parents=True)

    metrics = {
        "losses": {
            "training_main_loss": [1.0, 0.6, 0.3],
            "validation_main_loss": [1.1, 0.7, 0.4],
        },
        "scores": {
            "training_main_score": [0.3, 0.6, 0.8],
            "validation_main_score": [0.2, 0.5, 0.75],
        },
    }
    torch.save(metrics, selection_run / "metrics_data.torch")
    torch.save(metrics, final_run / "metrics_data.torch")

    (selection / "winner_config.json").write_text(
        json.dumps({"best_config_id": 2, "config": {"lr": 0.01}})
    )
    (config / "config_results.json").write_text(
        json.dumps(
            {
                "config": {"lr": 0.01},
                "avg_validation_score": 0.75,
            }
        )
    )
    (outer / "outer_results.json").write_text(
        json.dumps({"outer_test": {"main_score": 0.72}})
    )
    (assessment / "assessment_results.json").write_text(
        json.dumps({"avg_test_main_score": 0.72})
    )
    return experiment, config, selection_run, final_run


def test_repository_builds_run_tree_and_marks_winner(tmp_path):
    """The sidebar payload should mirror MLWiz's nested result layout."""
    experiment, _, _, _ = _write_fixture_results(tmp_path)
    repository = ResultsRepository(experiment.parent)

    tree = repository.tree()

    assert tree["experiment_count"] == 1
    exp = tree["experiments"][0]
    assert exp["name"] == "mlp_MNIST"
    assert exp["run_count"] == 2
    fold = exp["outer_folds"][0]
    assert fold["model_selection"][0]["number"] == 2
    assert fold["model_selection"][0]["is_winner"] is True
    assert fold["model_selection"][0]["has_metrics"] is True
    assert fold["final_runs"][0]["has_metrics"] is True


def test_details_loads_run_metrics_and_context(tmp_path):
    """A run selection should expose numeric series plus fold metadata."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    repository = ResultsRepository(experiment.parent)
    relative_run = selection_run.relative_to(experiment.parent).as_posix()

    details = repository.details(relative_run)

    assert details["selection"]["kind"] == "Model-selection run"
    assert details["selection"]["plot_scope"] == "single_run"
    assert details["metrics_file_count"] == 1
    assert len(details["series"]) == 4
    validation_score = next(
        item for item in details["series"] if item["name"] == "validation_main_score"
    )
    assert validation_score["values"] == pytest.approx([0.2, 0.5, 0.75])
    assert [item["label"] for item in details["metadata"]] == [
        "Run configuration",
        "Configuration results",
        "Selected configuration",
        "Outer-fold results",
        "Assessment results",
    ]


def test_details_exposes_associated_run_and_configuration_files(tmp_path):
    """Run and configuration selections should expose their resolved config."""
    experiment, config, selection_run, final_run = _write_fixture_results(tmp_path)
    run_configuration = {"model": "example.Model", "batch_size": 16}
    for run in (selection_run, final_run):
        (run / "model_manifest.json").write_text(
            json.dumps({"version": 1, "config": run_configuration})
        )
    repository = ResultsRepository(experiment.parent)

    run_details = repository.details(
        selection_run.relative_to(experiment.parent).as_posix()
    )
    run_metadata = run_details["metadata"][0]
    assert run_metadata == {
        "label": "Run configuration",
        "path": (
            f"{selection_run.relative_to(experiment.parent).as_posix()}"
            "/model_manifest.json#config"
        ),
        "data": run_configuration,
    }

    final_details = repository.details(
        final_run.relative_to(experiment.parent).as_posix()
    )
    assert final_details["metadata"][0]["data"] == run_configuration

    config_details = repository.details(
        config.relative_to(experiment.parent).as_posix()
    )
    config_metadata = config_details["metadata"][0]
    assert config_metadata["label"] == "Configuration file"
    assert config_metadata["path"].endswith("config_results.json#config")
    assert config_metadata["data"] == {"lr": 0.01}


def test_configuration_file_falls_back_to_live_run_manifest(tmp_path):
    """An unfinished configuration should remain inspectable while it runs."""
    experiment, config, selection_run, _ = _write_fixture_results(tmp_path)
    (config / "config_results.json").unlink()
    (selection_run / "model_manifest.json").write_text(
        json.dumps({"config": {"optimizer": {"lr": 0.02}}})
    )
    repository = ResultsRepository(experiment.parent)

    details = repository.details(config.relative_to(experiment.parent).as_posix())

    metadata = details["metadata"][0]
    assert metadata["label"] == "Configuration file"
    assert metadata["path"].endswith("model_manifest.json#config")
    assert metadata["data"] == {"optimizer": {"lr": 0.02}}


def test_details_exposes_step_histories_with_sampled_x_values(tmp_path):
    """Dashboard details should distinguish compatible epoch and step data."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    metrics_path = selection_run / "metrics_data.torch"
    metrics = torch.load(metrics_path, weights_only=True)
    metrics["step"] = {
        "steps": [2, 4],
        "timestamps": [1_720_000_000.25, 1_720_000_010.5],
        "last_step": 5,
        "epoch_last_steps": {0: 5},
        "losses": {"training_main_loss": [0.9, 0.7]},
        "scores": {"training_main_score": [0.4, 0.6]},
    }
    torch.save(metrics, metrics_path)
    repository = ResultsRepository(experiment.parent)

    details = repository.details(
        selection_run.relative_to(experiment.parent).as_posix()
    )

    epoch_series = [item for item in details["series"] if item["unit"] == "epoch"]
    step_series = [item for item in details["series"] if item["unit"] == "step"]
    assert len(epoch_series) == 4
    assert len(step_series) == 2
    assert step_series[0]["x_values"] == pytest.approx([2, 4])
    assert step_series[0]["timestamps"] == pytest.approx(
        [1_720_000_000.25, 1_720_000_010.5]
    )
    assert step_series[0]["epoch_boundaries"] == [{"epoch": 1, "step": 5}]
    assert {item["name"] for item in step_series} == {
        "training_main_loss",
        "training_main_score",
    }

    analysis = repository.model_selection_analysis(experiment.name, 1, 1)
    assert len(analysis["series"]) == 6
    assert analysis["units"] == ["epoch", "step"]
    analysis_steps = [item for item in analysis["series"] if item["unit"] == "step"]
    assert len(analysis_steps) == 2
    assert analysis_steps[0]["x_values"] == pytest.approx([2, 4])
    assert analysis_steps[0]["timestamps"] == pytest.approx(
        [1_720_000_000.25, 1_720_000_010.5]
    )
    assert analysis_steps[0]["epoch_boundaries"] == [{"epoch": 1, "step": 5}]
    assert all(item["selected_value"] is None for item in analysis_steps)
    training_loss = next(
        item
        for item in analysis["quantities"]
        if item["id"] == "losses:training_main_loss"
    )
    assert training_loss["units"] == ["epoch", "step"]


def test_legacy_step_histories_infer_uniform_epoch_boundaries(tmp_path):
    """Older step artifacts should show clearly identified estimated markers."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    metrics_path = selection_run / "metrics_data.torch"
    metrics = torch.load(metrics_path, weights_only=True)
    metrics["step"] = {
        "steps": [1, 2, 3, 4, 5, 6],
        "last_step": 6,
        "losses": {"training_main_loss": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]},
    }
    torch.save(metrics, metrics_path)
    repository = ResultsRepository(experiment.parent)

    details = repository.details(
        selection_run.relative_to(experiment.parent).as_posix()
    )

    step_series = [item for item in details["series"] if item["unit"] == "step"]
    assert step_series[0]["epoch_boundaries"] == [
        {"epoch": 1, "step": 2, "inferred": True},
        {"epoch": 2, "step": 4, "inferred": True},
        {"epoch": 3, "step": 6, "inferred": True},
    ]


def test_model_selection_analysis_discovers_varying_hyperparameters_and_curves(
    tmp_path,
):
    """Analysis should expose only varied parameters and transpose layer curves."""
    experiment, first_config, first_run, _ = _write_fixture_results(tmp_path)
    selection = first_config.parent
    second_config = selection / "config_3"
    second_run = second_config / "INNER_FOLD_1" / "run_1"
    second_run.mkdir(parents=True)
    (first_config / "config_results.json").write_text(
        json.dumps({"config": {"lr": 0.01, "batch_size": 32}})
    )
    (second_config / "config_results.json").write_text(
        json.dumps({"config": {"lr": 0.1, "batch_size": 32}})
    )
    torch.save(
        {
            "losses": {"validation_main_loss": [1.2, 0.8]},
            "model_widths": [[8, 16], [10, 18]],
        },
        second_run / "metrics_data.torch",
    )
    first_metrics = torch.load(first_run / "metrics_data.torch", weights_only=True)
    first_metrics["model_widths"] = [[4, 12], [6, 14], [8, 16]]
    torch.save(first_metrics, first_run / "metrics_data.torch")
    torch.save(
        {
            "best_epoch": 1,
            "scores": {"validation_main_score": 0.77},
        },
        first_run / "best_checkpoint.pth",
    )
    repository = ResultsRepository(experiment.parent)

    analysis = repository.model_selection_analysis(experiment.name, 1, 1)

    assert [item["id"] for item in analysis["hyperparameters"]] == ["lr"]
    assert analysis["hyperparameters"][0]["values"] == [0.01, 0.1]
    quantity_ids = {item["id"] for item in analysis["quantities"]}
    assert "model_widths:layer_1" in quantity_ids
    assert "model_widths:layer_2" in quantity_ids
    width = next(
        item
        for item in analysis["series"]
        if item["configuration"] == 3
        and item["quantity_id"] == "model_widths:layer_2"
    )
    assert width["values"] == [16.0, 18.0]
    best_score = next(
        item
        for item in analysis["series"]
        if item["configuration"] == 2
        and item["quantity_id"] == "scores:validation_main_score"
    )
    assert best_score["selected_value"] == pytest.approx(0.77)
    assert best_score["selected_value_source"] == "best_checkpoint"
    last_width = next(
        item
        for item in analysis["series"]
        if item["configuration"] == 3
        and item["quantity_id"] == "model_widths:layer_2"
    )
    assert last_width["selected_value"] == pytest.approx(18.0)
    assert last_width["selected_value_source"] == "last_epoch"
    second = next(
        item for item in analysis["configurations"] if item["number"] == 3
    )
    assert second["hyperparameters"]["batch_size"] == 32
    assert analysis["metrics_file_count"] == 2


def test_model_selection_analysis_uses_live_manifest_configuration(tmp_path):
    """Running configurations should be comparable before aggregation finishes."""
    experiment, config, selection_run, _ = _write_fixture_results(tmp_path)
    (config / "config_results.json").unlink()
    (selection_run / "model_manifest.json").write_text(
        json.dumps({"config": {"optimizer": {"lr": 0.02}}})
    )
    repository = ResultsRepository(experiment.parent)

    analysis = repository.model_selection_analysis(experiment.name, 1, 1)

    assert analysis["configurations"][0]["hyperparameters"]["optimizer.lr"] == 0.02


def test_risk_assessment_analysis_exposes_final_run_losses_and_scores(tmp_path):
    """Risk analysis should compare final runs without model-selection fields."""
    experiment, _, _, first_run = _write_fixture_results(tmp_path)
    second_run = first_run.parent / "final_run2"
    second_run.mkdir()
    torch.save(
        {
            "losses": {"validation_main_loss": [0.9, 0.4]},
            "scores": {"validation_main_score": [0.5, 0.85]},
            "diagnostics": {"gradient_norm": [3.0, 2.0]},
        },
        second_run / "metrics_data.torch",
    )
    repository = ResultsRepository(experiment.parent)

    analysis = repository.risk_assessment_analysis(experiment.name, 1)

    assert analysis["analysis_kind"] == "risk_assessment"
    assert analysis["inner_fold"] is None
    assert analysis["metrics_file_count"] == 2
    assert [item["number"] for item in analysis["configurations"]] == [1, 2]
    assert analysis["hyperparameters"] == [
        {"id": "final_run", "label": "Final runs", "values": [1, 2]}
    ]
    assert {item["group"] for item in analysis["series"]} == {"losses", "scores"}
    assert {item["run"] for item in analysis["series"]} == {1, 2}
    assert all(
        item["selected_value_source"] == "last_epoch"
        for item in analysis["series"]
    )


def test_details_loads_oversized_selection_without_caching(tmp_path):
    """The cache ceiling must never prevent an active selection from loading."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    repository = ResultsRepository(experiment.parent, cache_max_bytes=0)

    details = repository.details(
        selection_run.relative_to(experiment.parent).as_posix()
    )

    assert len(details["series"]) == 4
    assert details["cache"]["entries"] == 0
    assert details["cache"]["skipped"] == 1


def test_metrics_cache_hits_and_invalidates_changed_file(tmp_path):
    """Unchanged files should hit the cache and rewritten files should reload."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    repository = ResultsRepository(experiment.parent)
    relative_run = selection_run.relative_to(experiment.parent).as_posix()

    repository.details(relative_run)
    first = repository.cache_status()
    repository.details(relative_run)
    second = repository.cache_status()
    assert first["misses"] == 1
    assert second["hits"] == 1

    torch.save(
        {
            "losses": {},
            "scores": {"validation_main_score": [0.2, 0.5, 0.75, 0.9]},
        },
        selection_run / "metrics_data.torch",
    )
    details = repository.details(relative_run)
    assert details["cache"]["invalidations"] == 1
    assert details["cache"]["misses"] == 2
    assert details["series"][0]["values"][-1] == pytest.approx(0.9)


def test_metrics_cache_evicts_least_recently_used_entry(tmp_path):
    """Reducing the ceiling should retain only the most recent fitting data."""
    cache = MetricsCache(max_bytes=1024 * 1024)
    series = [
        {
            "group": "scores",
            "name": "validation_main_score",
            "values": [float(index) for index in range(100)],
        }
    ]
    first_path = tmp_path / "first.torch"
    second_path = tmp_path / "second.torch"
    assert cache.put(first_path, (1, 1), series)
    one_entry_bytes = cache.stats()["used_bytes"]
    cache.configure(one_entry_bytes)

    assert cache.put(second_path, (1, 1), series)

    status = cache.stats()
    assert status["entries"] == 1
    assert status["evictions"] == 1
    assert cache.get(first_path, (1, 1)) is None


def test_metrics_cache_reset_clears_entries_and_counters(tmp_path):
    """Resetting the cache should retain its limit but clear all cache state."""
    cache = MetricsCache(max_bytes=1024 * 1024)
    metrics_path = tmp_path / "metrics_data.torch"
    assert cache.put(
        metrics_path,
        (1, 1),
        [{"group": "scores", "name": "main_score", "values": [0.5]}],
    )
    assert cache.get(metrics_path, (1, 1)) is not None

    status = cache.clear()

    assert status["entries"] == 0
    assert status["used_bytes"] == 0
    assert status["max_mb"] == 1
    assert status["hits"] == 0
    assert status["misses"] == 0


def test_completed_experiment_filter_uses_aggregated_results(tmp_path):
    """Finished experiments should filter on config-level validation results."""
    experiment, config, _, _ = _write_fixture_results(tmp_path)
    results_path = config / "config_results.json"
    results = json.loads(results_path.read_text())
    results["avg_validation_aux_score"] = 0.63
    results["avg_training_score"] = 0.81
    results_path.write_text(json.dumps(results))
    repository = ResultsRepository(experiment.parent)

    data = repository.experiment_filter_data(experiment.name)

    config_path = next(iter(data["configurations"]))
    assert data["complete"] is True
    assert data["default_metric"] == "scores:main_score"
    assert data["value_source"] == "aggregated training/validation result"
    assert data["configurations"][config_path]["values"][
        "validation:scores:main_score"
    ] == pytest.approx(0.75)
    assert data["configurations"][config_path]["values"][
        "validation:scores:aux"
    ] == pytest.approx(0.63)
    assert data["configurations"][config_path]["values"][
        "training:scores:main_score"
    ] == pytest.approx(0.81)
    assert data["configurations"][config_path]["outer_fold"] == 1
    assert data["splits"] == ["validation", "training"]
    assert "scores:aux" in {metric["id"] for metric in data["metrics"]}
    aux_metric = next(
        metric for metric in data["metrics"] if metric["id"] == "scores:aux"
    )
    assert aux_metric["label"] == "Aux"
    assert data["hyperparameters"] == []
    assert data["configurations"][config_path]["hyperparameters"] == {"lr": 0.01}


def test_experiment_filter_discovers_nested_hyperparameter_values(tmp_path):
    """Filter data should expose every tried value and its owning config."""
    experiment, first_config, _, _ = _write_fixture_results(tmp_path)
    first_results_path = first_config / "config_results.json"
    first_results = json.loads(first_results_path.read_text())
    first_results["config"] = {
        "optimizer": {"lr": 0.01, "name": "adam"},
        "layers": [32, 16],
        "batch_size": 32,
    }
    first_results_path.write_text(json.dumps(first_results))
    second_config = first_config.parent / "config_3"
    second_config.mkdir()
    (second_config / "config_results.json").write_text(
        json.dumps(
            {
                "config": {
                    "optimizer": {"lr": 0.1, "name": "sgd"},
                    "layers": [64, 16],
                    "batch_size": 32,
                },
                "avg_validation_score": 0.7,
            }
        )
    )
    repository = ResultsRepository(experiment.parent)

    data = repository.experiment_filter_data(experiment.name)

    descriptors = {item["id"]: item for item in data["hyperparameters"]}
    assert descriptors["optimizer.lr"]["values"] == [0.01, 0.1]
    assert descriptors["optimizer.name"]["values"] == ["adam", "sgd"]
    assert descriptors["layers"]["values"] == [[32, 16], [64, 16]]
    assert "batch_size" not in descriptors
    second_path = second_config.relative_to(experiment.parent).as_posix()
    assert data["configurations"][second_path]["hyperparameters"] == {
        "optimizer.lr": 0.1,
        "optimizer.name": "sgd",
        "layers": [64, 16],
        "batch_size": 32,
    }


def test_configuration_space_reconstructs_all_concrete_values(tmp_path):
    """Configuration space should retain correlated nested variants."""
    experiment, first_config, _, _ = _write_fixture_results(tmp_path)
    variants = [
        ("torch.optim.Adam", 0.01, 0.0),
        ("torch.optim.AdamW", 0.005, 0.01),
    ]
    configurations = [
        {
            "optimizer": {
                "class_name": "example.Optimizer",
                "args": {
                    "optimizer_class_name": optimizer,
                    "lr": learning_rate,
                    "weight_decay": weight_decay,
                },
            },
            "engine": {"args": {"eval_training": eval_training}},
            "layers": [32, 16],
            "nullable": None,
            "fixed": "shared",
        }
        for optimizer, learning_rate, weight_decay in variants
        for eval_training in (False, True)
    ]
    for offset, configuration in enumerate(configurations):
        config_folder = first_config.parent / f"config_{offset + 2}"
        run_folder = config_folder / "INNER_FOLD_1" / "run_1"
        run_folder.mkdir(parents=True, exist_ok=True)
        artifact = (
            config_folder / "config_results.json"
            if offset < 3
            else run_folder / "model_manifest.json"
        )
        artifact.write_text(json.dumps({"config": configuration}))
    (first_config.parent / "config_6").mkdir()

    data = ResultsRepository(experiment.parent).configuration_space(
        experiment.name, 1
    )

    assert data["discovered_configuration_count"] == 5
    assert data["readable_configuration_count"] == 4
    assert data["unavailable_configurations"] == [6]
    assert data["reconstructed"]["optimizer"] == {
        "class_name": ["example.Optimizer"],
        "args": [
            {
                "optimizer_class_name": "torch.optim.Adam",
                "lr": 0.01,
                "weight_decay": 0.0,
            },
            {
                "optimizer_class_name": "torch.optim.AdamW",
                "lr": 0.005,
                "weight_decay": 0.01,
            },
        ],
    }
    assert data["reconstructed"]["engine"] == {
        "args": {"eval_training": [False, True]}
    }
    assert data["reconstructed"]["layers"] == [[32, 16]]
    assert data["reconstructed"]["nullable"] == [None]
    assert data["reconstructed"]["fixed"] == ["shared"]
    assert yaml.safe_load(data["yaml"]) == data["reconstructed"]


def test_configuration_space_uses_exact_root_variants_when_not_cartesian(tmp_path):
    """Incomplete or conditional root combinations must never be invented."""
    experiment, first_config, _, _ = _write_fixture_results(tmp_path)
    first = {"model": "one", "optional": True}
    second = {"model": "two"}
    (first_config / "config_results.json").write_text(
        json.dumps({"config": first})
    )
    second_config = first_config.parent / "config_3"
    second_config.mkdir()
    (second_config / "config_results.json").write_text(
        json.dumps({"config": second})
    )

    data = ResultsRepository(experiment.parent).configuration_space(
        experiment.name, 1
    )

    assert data["reconstructed"] == [first, second]
    assert yaml.safe_load(data["yaml"]) == [first, second]


@pytest.mark.parametrize(
    ("config_name", "search_name"),
    [
        ("template_grid_search.yml", "Grid"),
        ("template_random_search.yml", "RandomSearch"),
    ],
)
def test_configuration_space_matches_example_generated_configs(
    tmp_path, config_name, search_name
):
    """Example YAML candidates should round-trip through result artifacts."""
    from mlwiz.config_loader import load_experiment_config
    from mlwiz.evaluation.grid import Grid
    from mlwiz.evaluation.random_search import RandomSearch

    project_root = Path(__file__).parents[2]
    composed = load_experiment_config(
        project_root / "examples" / "MODEL_CONFIGS" / config_name
    )
    search_class = {"Grid": Grid, "RandomSearch": RandomSearch}[search_name]
    candidates = list(search_class(composed))
    selection = (
        tmp_path
        / "RESULTS"
        / "example"
        / "MODEL_ASSESSMENT"
        / "OUTER_FOLD_1"
        / "MODEL_SELECTION"
    )
    for index, candidate in enumerate(candidates, start=1):
        folder = selection / f"config_{index}"
        folder.mkdir(parents=True)
        (folder / "config_results.json").write_text(
            json.dumps({"config": candidate})
        )

    data = ResultsRepository(tmp_path / "RESULTS").configuration_space(
        "example", 1
    )
    assert data["readable_configuration_count"] == len(candidates)
    reconstructed = data["reconstructed"]
    if isinstance(reconstructed, list):
        expanded = reconstructed
    else:
        def expand_mapping(mapping):
            expanded_mappings = [{}]
            for key, value in mapping.items():
                choices = expand_mapping(value) if isinstance(value, dict) else value
                expanded_mappings = [
                    {**configuration, key: choice}
                    for configuration in expanded_mappings
                    for choice in choices
                ]
            return expanded_mappings

        expanded = expand_mapping(reconstructed)
    def canonical(values):
        return sorted(json.dumps(value, sort_keys=True) for value in values)

    assert canonical(expanded) == canonical(candidates)


def test_running_experiment_filter_uses_last_recorded_metrics(tmp_path):
    """In-progress experiments should use the latest validation history value."""
    experiment, config, selection_run, _ = _write_fixture_results(tmp_path)
    (experiment / "MODEL_ASSESSMENT" / "assessment_results.json").unlink()
    metrics_path = selection_run / "metrics_data.torch"
    metrics = torch.load(metrics_path, weights_only=True)
    metrics["scores"]["validation_aux"] = [0.1, 0.4, 0.7]
    torch.save(metrics, metrics_path)
    results_path = config / "config_results.json"
    results = json.loads(results_path.read_text())
    results.pop("config")
    results_path.write_text(json.dumps(results))
    (selection_run / "model_manifest.json").write_text(
        json.dumps({"config": {"optimizer": {"lr": 0.02}}})
    )
    repository = ResultsRepository(experiment.parent)

    data = repository.experiment_filter_data(experiment.name)

    config_values = next(iter(data["configurations"].values()))["values"]
    assert data["complete"] is False
    assert data["value_source"] == "last recorded training/validation epoch"
    assert config_values["validation:scores:main_score"] == pytest.approx(0.75)
    assert config_values["validation:scores:aux"] == pytest.approx(0.7)
    assert config_values["validation:losses:main_loss"] == pytest.approx(0.4)
    assert config_values["training:scores:main_score"] == pytest.approx(0.8)
    assert data["hyperparameters"] == []


def test_selected_experiment_overview_summarizes_run_times(tmp_path):
    """Details should include timing statistics only for their parent experiment."""
    experiment, _, selection_run, final_run = _write_fixture_results(tmp_path)
    (selection_run / "experiment.log").write_text(
        "Total time of the experiment in seconds: 10.0 \n"
        "Total time of the experiment in seconds: 2.5 \n"
    )
    (final_run / "experiment.log").write_text(
        "Total time of the experiment in seconds: 17.5 \n"
    )
    repository = ResultsRepository(experiment.parent)

    details = repository.details(
        selection_run.relative_to(experiment.parent).as_posix()
    )
    overview = details["overview"]

    assert overview["name"] == "mlp_MNIST"
    assert overview["state"] == "completed"
    assert overview["runs"] == {
        "total": 2,
        "completed": 2,
        "running": 0,
        "queued": 0,
        "failed": 0,
    }
    assert overview["configurations"] == {"total": 1, "completed": 1}
    assert overview["timing"]["recorded_total_seconds"] == pytest.approx(30.0)
    assert overview["timing"]["average_run_seconds"] == pytest.approx(15.0)
    assert overview["timing"]["median_run_seconds"] == pytest.approx(15.0)


def test_running_overview_estimates_remaining_compute_time(tmp_path):
    """Running experiments should estimate unfinished compute from timed runs."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    (experiment / "MODEL_ASSESSMENT" / "assessment_results.json").unlink()
    (selection_run / "experiment.log").write_text(
        "Total time of the experiment in seconds: 12.0 \n"
    )
    repository = ResultsRepository(experiment.parent)

    overview = repository.details(
        selection_run.relative_to(experiment.parent).as_posix()
    )["overview"]

    assert overview["state"] == "running"
    assert overview["runs"]["completed"] == 1
    assert overview["runs"]["running"] == 1
    assert overview["timing"]["estimated_remaining_compute_seconds"] == pytest.approx(
        12.0
    )


def test_details_aggregates_all_runs_below_configuration(tmp_path):
    """Clicking a configuration should collect histories from its child runs."""
    experiment, config, _, _ = _write_fixture_results(tmp_path)
    second_run = config / "INNER_FOLD_2" / "run_1"
    second_run.mkdir(parents=True)
    torch.save(
        {"losses": {}, "scores": {"validation_main_score": [0.1, 0.9]}},
        second_run / "metrics_data.torch",
    )
    repository = ResultsRepository(experiment.parent)

    details = repository.details(config.relative_to(experiment.parent).as_posix())

    assert details["selection"]["kind"] == "Model-selection configuration"
    assert details["selection"]["plot_scope"] == "model_selection_configuration"
    assert details["metrics_file_count"] == 2
    assert {item["source"] for item in details["series"]} == {
        "INNER_FOLD_1/run_1",
        "INNER_FOLD_2/run_1",
    }


def test_final_run_siblings_are_loaded_only_for_aggregation(tmp_path):
    """Final-run aggregation should load siblings lazily, not on first click."""
    experiment, _, _, final_run = _write_fixture_results(tmp_path)
    second_final = final_run.parent / "final_run2"
    second_final.mkdir()
    torch.save(
        {"losses": {}, "scores": {"validation_main_score": [0.4, 0.8]}},
        second_final / "metrics_data.torch",
    )
    repository = ResultsRepository(experiment.parent)
    relative = final_run.relative_to(experiment.parent).as_posix()

    selected = repository.details(relative)
    aggregated = repository.details(relative, include_final_siblings=True)

    assert selected["metrics_file_count"] == 1
    assert selected["selection"]["plot_scope"] == "final_runs"
    assert selected["selection"]["final_runs_included"] is False
    assert aggregated["metrics_file_count"] == 2
    assert aggregated["selection"]["final_runs_included"] is True
    assert {item["source"] for item in aggregated["series"]} == {
        "final_run1",
        "final_run2",
    }


def test_model_graph_uses_the_requested_checkpoint_and_manifest(tmp_path):
    """A live run should reconstruct the module graph of either checkpoint."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    model = _TinyGraphModel(2, 1, {})
    torch.save(
        {"epoch": 2, "model_state": model.state_dict()},
        selection_run / "last_checkpoint.pth",
    )
    torch.save(
        {"best_epoch": 0, "model_state": model.state_dict()},
        selection_run / "best_checkpoint.pth",
    )
    (selection_run / "model_manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "model": f"{__name__}._TinyGraphModel",
                "config": {},
                "dim_input_features": 2,
                "dim_target": 1,
            }
        )
    )
    (selection_run / MODEL_GRAPH_INPUT_SPEC_FILENAME).write_text(
        json.dumps(
            {
                "version": 1,
                "kind": "tensor",
                "shape": [2, 2],
                "dtype": "float32",
            }
        )
    )
    repository = ResultsRepository(experiment.parent)
    relative = selection_run.relative_to(experiment.parent).as_posix()

    graph = repository.model_graph(relative)
    cached = repository.model_graph(relative)
    explicit_last = repository.model_graph(relative, checkpoint_kind="last")
    operators = repository.model_graph(relative, graph_mode="operators")
    cached_operators = repository.model_graph(
        relative, graph_mode="operators"
    )
    info = repository.model_graph_info(relative)

    assert graph["checkpoint"]["kind"] == "best"
    assert graph["checkpoint"]["requested"] == "auto"
    assert set(graph["checkpoint"]["available"]) == {"best", "last"}
    assert graph["epoch"] == 1
    assert graph["graph_kind"] == "module"
    assert graph["warning"] is None
    assert {node["id"] for node in graph["nodes"]} >= {
        "__root__",
        "encoder",
        "encoder.0",
        "output",
    }
    assert cached["checkpoint"]["cache_hit"] is True
    assert explicit_last["checkpoint"]["kind"] == "last"
    assert explicit_last["epoch"] == 3
    assert operators["graph_mode"] == "operators"
    assert operators["graph_kind"] == "torch.export ATen operators"
    assert operators["summary"]["operators"] >= 3
    assert operators["summary"]["modules"] >= 3
    assert operators["edges"]
    assert {module["id"] for module in operators["modules"]} >= {
        "__root__",
        "encoder",
        "encoder.0",
        "encoder.1",
        "output",
    }
    assert any(
        "aten." in node["target"]
        for node in operators["nodes"]
        if node["op"] == "call_function"
    )
    assert any(
        node["module_stack"] == ["encoder", "encoder.0"]
        for node in operators["nodes"]
        if "aten.linear" in node["target"]
    )
    assert cached_operators["checkpoint"]["cache_hit"] is True
    assert info["checkpoint"]["kind"] == "best"
    assert set(info["checkpoint"]["loadable"]) == {"best", "last"}
    assert info["modes"]["operators"]["available"] is True


def test_concurrent_operator_graph_requests_share_one_trace(tmp_path, monkeypatch):
    """Threaded refreshes must not enter PyTorch graph tracing concurrently."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    torch.save(
        {"epoch": 0, "model_state": {}},
        selection_run / "last_checkpoint.pth",
    )
    repository = ResultsRepository(experiment.parent)
    relative = selection_run.relative_to(experiment.parent).as_posix()
    trace_started = threading.Event()
    concurrent_trace = threading.Event()
    release_trace = threading.Event()
    trace_calls = 0

    def slow_graph(*_args, **_kwargs):
        nonlocal trace_calls
        trace_calls += 1
        if trace_calls > 1:
            concurrent_trace.set()
        trace_started.set()
        assert release_trace.wait(timeout=2)
        return {
            "graph_kind": "test operators",
            "nodes": [],
            "edges": [],
            "modules": [],
            "summary": {},
            "epoch": 1,
            "warning": None,
        }

    monkeypatch.setattr(repository, "_load_checkpoint_graph", slow_graph)
    results = []
    errors = []

    def load():
        try:
            results.append(repository.model_graph(relative, graph_mode="operators"))
        except Exception as error:  # pragma: no cover - assertion reports details
            errors.append(error)

    first = threading.Thread(target=load)
    second = threading.Thread(target=load)
    first.start()
    assert trace_started.wait(timeout=2)
    second.start()
    assert not concurrent_trace.wait(timeout=0.1)
    release_trace.set()
    first.join(timeout=2)
    second.join(timeout=2)

    assert not errors
    assert trace_calls == 1
    assert len(results) == 2
    assert sorted(
        item["checkpoint"]["cache_hit"] for item in results
    ) == [False, True]


def test_large_operator_graph_prioritizes_computation_nodes(tmp_path, monkeypatch):
    """Truncation should not spend the visible-node budget on parameters."""
    model = torch.nn.Sequential(*[torch.nn.Linear(2, 2) for _ in range(8)])
    repository = ResultsRepository(tmp_path)
    monkeypatch.setattr("mlwiz.ui.dashboard._MAX_GRAPH_NODES", 5)

    graph = repository._operator_graph(
        model,
        (torch.zeros(1, 2),),
        {"shape": [1, 2], "dtype": "torch.float32", "bytes": 8},
    )

    assert graph["summary"]["truncated"] is True
    assert graph["summary"]["visible_nodes"] == 5
    assert sum(node["op"] == "call_function" for node in graph["nodes"]) == 4
    assert sum(node["type"] == "User Input" for node in graph["nodes"]) == 1
    assert not any(node["type"] == "Parameter" for node in graph["nodes"])


def test_model_graph_prefers_the_checkpoint_without_optimizer(
    tmp_path, monkeypatch
):
    """Dashboard graph inspection loads only the lightweight best checkpoint."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    model = _TinyGraphModel(2, 1, {})
    torch.save(
        {"best_epoch": 0, "model_state": model.state_dict()},
        selection_run / "best_checkpoint.pth",
    )
    torch.save(
        {"optimizer_state": {"state": {0: {"buffer": torch.ones(100)}}}},
        selection_run / "last_checkpoint.pth",
    )
    (selection_run / "model_manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "model": f"{__name__}._TinyGraphModel",
                "config": {},
                "dim_input_features": 2,
                "dim_target": 1,
            }
        )
    )
    loaded_paths = []
    original_load = torch.load

    def _recording_load(path, *args, **kwargs):
        loaded_paths.append(path)
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr("mlwiz.ui.dashboard.torch.load", _recording_load)
    repository = ResultsRepository(experiment.parent)
    relative = selection_run.relative_to(experiment.parent).as_posix()

    graph = repository.model_graph(relative)

    assert graph["checkpoint"]["kind"] == "best"
    assert [path.name for path in loaded_paths] == ["best_checkpoint.pth"]


def test_operator_graph_requires_a_recorded_tensor_input(tmp_path):
    """Old and custom-input runs should retain Architecture with a clear reason."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    model = _TinyGraphModel(2, 1, {})
    torch.save(
        {"epoch": 0, "model_state": model.state_dict()},
        selection_run / "last_checkpoint.pth",
    )
    (selection_run / "model_manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "model": f"{__name__}._TinyGraphModel",
                "config": {},
                "dim_input_features": 2,
                "dim_target": 1,
            }
        )
    )
    repository = ResultsRepository(experiment.parent)
    relative = selection_run.relative_to(experiment.parent).as_posix()

    architecture = repository.model_graph(relative)
    info = repository.model_graph_info(relative)

    assert architecture["graph_mode"] == "architecture"
    assert info["modes"]["operators"]["available"] is False
    assert "input shape" in info["modes"]["operators"]["reason"]
    with pytest.raises(ValueError, match="input shape"):
        repository.model_graph(relative, graph_mode="operators")


def test_operator_graph_uses_model_adapter_for_custom_input(tmp_path):
    """A model adapter should enable ATen tracing for a non-tensor batch."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    model = _DictionaryInputModel(2, 1, {})
    torch.save(
        {"epoch": 0, "model_state": model.state_dict()},
        selection_run / "last_checkpoint.pth",
    )
    (selection_run / "model_manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "model": f"{__name__}._DictionaryInputModel",
                "config": {},
                "dim_input_features": 2,
                "dim_target": 1,
            }
        )
    )
    (selection_run / MODEL_GRAPH_INPUT_SPEC_FILENAME).write_text(
        json.dumps(
            {
                "version": 1,
                "kind": "unsupported",
                "type": "builtins.dict",
            }
        )
    )
    repository = ResultsRepository(experiment.parent)
    relative = selection_run.relative_to(experiment.parent).as_posix()

    info = repository.model_graph_info(relative)
    graph = repository.model_graph(relative, graph_mode="operators")

    assert info["modes"]["operators"] == {"available": True, "reason": None}
    assert graph["graph_kind"] == "proxy-traced ATen operators"
    assert graph["summary"]["input"]["kind"] == "synthetic dictionary"
    assert any(
        node["op"] == "call_function" and "aten." in node["target"]
        for node in graph["nodes"]
    )


def test_completed_model_graph_prefers_best_checkpoint_with_fallback(tmp_path):
    """Completed runs prefer best state and old runs retain hierarchy support."""
    experiment, _, _, final_run = _write_fixture_results(tmp_path)
    (final_run / "experiment.log").write_text(
        "Total time of the experiment in seconds: 4.0\n"
    )
    (final_run / "run_1_results.dill").write_bytes(b"completed")
    torch.save(
        {
            "best_epoch": 4,
            "model_state": {
                "encoder.weight": torch.ones(3, 2),
                "encoder.bias": torch.ones(3),
            },
        },
        final_run / "best_checkpoint.pth",
    )
    torch.save(
        {"epoch": 8, "model_state": {"other.weight": torch.ones(1, 1)}},
        final_run / "last_checkpoint.pth",
    )
    repository = ResultsRepository(experiment.parent)

    graph = repository.model_graph(
        final_run.relative_to(experiment.parent).as_posix()
    )
    explicit_last = repository.model_graph(
        final_run.relative_to(experiment.parent).as_posix(),
        checkpoint_kind="last",
    )

    assert graph["run_state"] == "completed"
    assert graph["checkpoint"]["kind"] == "best"
    assert graph["epoch"] == 5
    assert graph["graph_kind"] == "checkpoint hierarchy"
    assert "predates model manifests" in graph["warning"]
    assert any(node["id"] == "encoder" for node in graph["nodes"])
    assert explicit_last["checkpoint"]["kind"] == "last"
    assert explicit_last["epoch"] == 9


def test_model_graph_skips_checkpoint_larger_than_cache(tmp_path):
    """Checkpoint graph loading must respect the cache memory ceiling."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    torch.save(
        {"epoch": 1, "model_state": {"layer.weight": torch.ones(2, 2)}},
        selection_run / "last_checkpoint.pth",
    )
    repository = ResultsRepository(experiment.parent, cache_max_bytes=1)
    relative = selection_run.relative_to(experiment.parent).as_posix()

    with pytest.raises(ValueError, match="exceeding the 0.00 MB cache limit"):
        repository.model_graph(relative)

    info = repository.model_graph_info(relative)
    assert info["checkpoint"]["available"] == ["last"]
    assert info["checkpoint"]["loadable"] == []


def test_details_reports_unreadable_metric_file(tmp_path):
    """A damaged artifact should not take down the dashboard API."""
    experiment, _, _, final_run = _write_fixture_results(tmp_path)
    (final_run / "metrics_data.torch").write_bytes(b"not a torch file")
    repository = ResultsRepository(experiment.parent)

    details = repository.details(final_run.relative_to(experiment.parent).as_posix())

    assert details["series"] == []
    assert details["metrics_file_count"] == 1
    assert len(details["errors"]) == 1


def test_repository_rejects_path_traversal(tmp_path):
    """The details API must never expose files outside the chosen logdir."""
    experiment, _, _, _ = _write_fixture_results(tmp_path)
    repository = ResultsRepository(experiment.parent)

    with pytest.raises(ValueError, match="outside"):
        repository.resolve("../../")


def test_cli_parses_dashboard_options(tmp_path):
    """Dashboard CLI flags should be usable without starting the server."""
    args = get_args(
        [
            "--logdir",
            str(tmp_path),
            "--host",
            "0.0.0.0",
            "--port",
            "6010",
            "--project-root",
            str(tmp_path),
            "--open",
            "--show-logs",
        ]
    )
    assert args.host == "0.0.0.0"
    assert args.port == 6010
    assert args.project_root == str(tmp_path)
    assert args.open_browser is True
    assert args.show_logs is True


def test_dashboard_access_logs_are_opt_in(capsys):
    """Request logs should be silent unless the server enables them."""
    handler = object.__new__(DashboardRequestHandler)
    handler.client_address = ("127.0.0.1", 12345)
    handler.server = type("Server", (), {"show_logs": False})()

    handler.log_message('"%s %s" %s', "GET", "/", "200")
    assert capsys.readouterr().out == ""

    handler.server.show_logs = True
    handler.log_message('"%s %s" %s', "GET", "/", "200")
    assert capsys.readouterr().out.startswith("[mlwiz-dashboard] ")


def test_dashboard_project_root_imports_custom_model(monkeypatch, tmp_path):
    """Console startup should expose project-local model classes to manifests."""
    module_name = "dashboard_project_model"
    (tmp_path / f"{module_name}.py").write_text(
        "class ProjectModel:\n    pass\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "path",
        [path for path in sys.path if path != str(tmp_path)],
    )

    resolved_root = _add_project_root(tmp_path)

    assert resolved_root == tmp_path.resolve()
    assert sys.path[0] == str(tmp_path.resolve())
    assert locate(f"{module_name}.ProjectModel") is not None


def test_frontend_filters_analysis_and_interacts_with_legends():
    """Analysis filters and scrollable, focusable legends should stay wired."""
    assets = Path(__file__).parents[2] / "mlwiz" / "ui" / "web_assets"
    app_script = (assets / "app.js").read_text(encoding="utf-8")
    stylesheet = (assets / "styles.css").read_text(encoding="utf-8")

    assert "function filteredAnalysisData" in app_script
    assert "configurationPassesFilter(experimentPath, configuration.path)" in app_script
    assert app_script.count("const data = filteredAnalysisData();") == 4
    assert "parallelCoordinateRows(filteredAnalysisData(), axes)" in app_script
    assert "refreshConfigurationFilterViews" in app_script
    assert "function mergeExperimentFilterData" in app_script
    assert "state.filterData[experimentPath], freshData" in app_script
    assert "...(previous.configurations?.[path]?.hyperparameters || {})" in app_script
    assert 'clause.type === "hyperparameter"' in app_script
    assert "(!clause.hyperparameter ? hyperparameters[0] : null)" in app_script
    assert "clause.hyperparameter = descriptor.id;" in app_script
    assert "if (!descriptor) return;" in app_script
    assert "configurationFilterStoredValueLabel" in app_script
    assert "temporarily unavailable" in app_script
    assert "No configurations match the active filters for this fold." in app_script
    assert "if (definition && !Array.isArray(definition.clauses))" in app_script
    assert "clauses: null" in app_script
    assert "definition.clauses = [];" in app_script
    assert "definition.clauses.push(newFilterClause(state.filterData" not in app_script
    assert '[["gte", "≥"], ["lte", "≤"], ["min", "Min"], ["max", "Max"]]' in app_script
    assert '["gte", "lte", "min", "max"].includes(clause.operator)' in app_script
    assert "function configurationHasMetricExtremum" in app_script
    assert "candidate.outer_fold !== configuration.outer_fold" in app_script
    assert "filterValue.disabled = selectsExtremum" in app_script
    assert ".filter-value:disabled" in stylesheet
    assert "function attachLegendFocus" in app_script
    assert app_script.count("attachLegendFocus(") == 5
    assert app_script.count(
        "attachLegendFocus(legend, chart, legendEntries, drawAnalysis3DChart)"
    ) == 2
    assert app_script.count(
        "attachLegendFocus(legend, chart, legendEntries, drawChart)"
    ) == 2
    assert "chartLineOpacity(chart, line)" in app_script
    assert "Hover or focus an entry to emphasize its line." in app_script
    assert ".chart-legend { min-height: 30px; max-height: 96px;" in stylesheet
    assert "overflow-y: auto; overscroll-behavior: contain; scrollbar-width: thin;" in stylesheet
    assert ".chart-legend.has-focus .legend-item:not(.is-focused)" in stylesheet


def test_frontend_smooths_model_analysis_trends():
    """Analysis trend plots should share smoothing with run-detail curves."""
    assets = Path(__file__).parents[2] / "mlwiz" / "ui" / "web_assets"
    page = (assets / "index.html").read_text(encoding="utf-8")
    app_script = (assets / "app.js").read_text(encoding="utf-8")
    plot_export_script = (assets / "plot_export.js").read_text(encoding="utf-8")

    assert 'id="analysis-smoothing-slider"' in page
    assert 'id="analysis-smoothing-value"' in page
    assert 'aria-label="Model analysis curve smoothing"' in page
    assert 'id="analysis-plot-navigator-sentinel"' in page
    assert 'class="plot-navigator analysis-plot-navigator"' in page
    assert page.index('id="analysis-selected-quantities"') < page.index(
        'id="analysis-plot-navigator-sentinel"'
    ) < page.index('id="analysis-smoothing-slider"') < page.index(
        'id="analysis-chart-grid"'
    )
    assert "function updateSmoothing" in app_script
    assert '["analysis-plot-navigator", "analysis-plot-navigator-sentinel"]' in app_script
    assert "if (state.analysisData) renderAnalysisPlotsPreservingScroll();" in app_script
    assert "chartGroup.lines.map((line, index) => smoothMetricLine" in app_script
    assert "function smoothCombinedTrendLine" in app_script
    assert "rawLeftValues: line.leftValues" in app_script
    assert "rawRightValues: line.rightValues" in app_script
    assert app_script.count("smoothing: state.smoothing") >= 3
    assert 'series.get("rawLeftValues")' in plot_export_script
    assert 'series.get("rawRightValues")' in plot_export_script


def test_frontend_shows_step_timestamps_and_epoch_markers():
    """Step plots should expose recording times and hoverable epoch boundaries."""
    assets = Path(__file__).parents[2] / "mlwiz" / "ui" / "web_assets"
    app_script = (assets / "app.js").read_text(encoding="utf-8")
    stylesheet = (assets / "styles.css").read_text(encoding="utf-8")
    plot_export_script = (assets / "plot_export.js").read_text(encoding="utf-8")

    assert "function seriesTimestamps" in app_script
    assert "function formatTrendTimestamp" in app_script
    assert "timestampRanges.push(mergeTimestampRanges" in app_script
    assert app_script.count("formatTrendTimestamp(") >= 4
    assert "formatTrendTimestamp([line], index)" in app_script
    assert "Recorded ${first === last ? first" in app_script
    assert "card.append(head, controls, epochLabel, wrap, legend);" in app_script
    assert "card.append(epochLabel, wrap, legend);" in app_script
    assert ".chart-epoch { display: block; height: 12px;" in stylesheet
    assert "function seriesEpochBoundaries" in app_script
    assert "function aggregateEpochBoundaries" in app_script
    assert "chart.epochMarkerGeometry" in app_script
    assert "Math.abs(nearestEpochMarker.x - pointerX) <= 6" in app_script
    assert 'marker.inferred ? " · estimated" : ""' in app_script
    assert 'marker.inferred ? "Estimated" : "Reached"' in app_script
    assert app_script.count("attachEpochMarkerTooltip(chart, wrap);") == 2
    assert ".epoch-marker-tooltip" in stylesheet
    assert 'series.get("epochBoundaries")' in plot_export_script
    assert "ax.axvline(" in plot_export_script


def test_frontend_supports_repeatable_box_zoom_for_2d_trends():
    """Two-dimensional trends should box-zoom and unwind one level at a time."""
    assets = Path(__file__).parents[2] / "mlwiz" / "ui" / "web_assets"
    app_script = (assets / "app.js").read_text(encoding="utf-8")
    stylesheet = (assets / "styles.css").read_text(encoding="utf-8")

    assert "function chartZoomOutButton" in app_script
    assert "function attachChartBoxZoom" in app_script
    assert app_script.count("attachChartBoxZoom(chart);") == 2
    assert "chart.zoomStack.push" in app_script
    assert "chart.zoomStack.pop()" in app_script
    assert "state.chartZooms[chart.zoomKey]" in app_script
    assert "const zoomDomain = chart.zoomStack?.at(-1)" in app_script
    assert 'ctx.setLineDash([5, 3])' in app_script
    assert ".chart-zoom-out" in stylesheet
    assert ".chart-wrap canvas.box-zooming" in stylesheet


def test_http_server_serves_frontend_and_api(tmp_path):
    """A startable server should expose both the page and tree API."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    model = _TinyGraphModel(2, 1, {})
    torch.save(
        {"epoch": 1, "model_state": model.state_dict()},
        selection_run / "last_checkpoint.pth",
    )
    (selection_run / "model_manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "model": f"{__name__}._TinyGraphModel",
                "config": {},
                "dim_input_features": 2,
                "dim_target": 1,
            }
        )
    )
    (selection_run / MODEL_GRAPH_INPUT_SPEC_FILENAME).write_text(
        json.dumps(
            {
                "version": 1,
                "kind": "tensor",
                "shape": [2, 2],
                "dtype": "float32",
            }
        )
    )
    server = create_server(experiment.parent, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        with urlopen(f"{base_url}/", timeout=3) as response:
            page = response.read().decode("utf-8")
        with urlopen(f"{base_url}/assets/app.js", timeout=3) as response:
            app_script = response.read().decode("utf-8")
        with urlopen(
            f"{base_url}/assets/plot_export.js", timeout=3
        ) as response:
            plot_export_script = response.read().decode("utf-8")
        with urlopen(f"{base_url}/assets/styles.css", timeout=3) as response:
            stylesheet = response.read().decode("utf-8")
        with urlopen(f"{base_url}/assets/mlwiz-logo.png", timeout=3) as response:
            logo = response.read()
        with urlopen(f"{base_url}/api/tree", timeout=3) as response:
            tree = json.loads(response.read())
        with urlopen(f"{base_url}/api/cache", timeout=3) as response:
            initial_cache = json.loads(response.read())
        with urlopen(
            f"{base_url}/api/experiment-filter?path=mlp_MNIST", timeout=3
        ) as response:
            filter_data = json.loads(response.read())
        with urlopen(
            f"{base_url}/api/configuration-space?path=mlp_MNIST&outer_fold=1",
            timeout=3,
        ) as response:
            configuration_space_data = json.loads(response.read())
        with pytest.raises(HTTPError) as missing_path_error:
            urlopen(f"{base_url}/api/configuration-space", timeout=3)
        with pytest.raises(HTTPError) as invalid_fold_error:
            urlopen(
                f"{base_url}/api/configuration-space?path=mlp_MNIST"
                "&outer_fold=invalid",
                timeout=3,
            )
        with urlopen(
            f"{base_url}/api/model-selection-analysis?path=mlp_MNIST"
            "&outer_fold=1&inner_fold=1",
            timeout=3,
        ) as response:
            analysis_data = json.loads(response.read())
        with urlopen(
            f"{base_url}/api/risk-assessment-analysis?path=mlp_MNIST"
            "&outer_fold=1",
            timeout=3,
        ) as response:
            risk_analysis_data = json.loads(response.read())
        graph_path = selection_run.relative_to(experiment.parent).as_posix()
        with urlopen(
            f"{base_url}/api/model-graph?path={graph_path}", timeout=3
        ) as response:
            graph_data = json.loads(response.read())
        with urlopen(
            f"{base_url}/api/model-graph-info?path={graph_path}", timeout=3
        ) as response:
            graph_info = json.loads(response.read())
        with urlopen(
            f"{base_url}/api/model-graph?path={graph_path}&mode=operators",
            timeout=3,
        ) as response:
            operator_graph = json.loads(response.read())
        cache_request = Request(
            f"{base_url}/api/cache",
            data=json.dumps({"max_mb": 64}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(cache_request, timeout=3) as response:
            updated_cache = json.loads(response.read())
        reset_request = Request(
            f"{base_url}/api/cache/reset",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(reset_request, timeout=3) as response:
            reset_cache = json.loads(response.read())
        assert "MLWiz Dashboard" in page
        assert "/assets/mlwiz-logo.png" in page
        assert 'id="scale-toggle"' in page
        assert 'id="smoothing-slider"' in page
        assert 'id="outlier-filter"' in page
        assert 'id="smoothing-value"' in page
        assert 'id="analysis-smoothing-slider"' in page
        assert 'id="analysis-smoothing-value"' in page
        assert 'id="analysis-tab"' in page
        assert 'id="risk-analysis-tab"' in page
        assert 'id="configuration-space-tab"' in page
        assert 'id="configuration-space-experiment"' in page
        assert 'id="configuration-space-outer-fold"' in page
        assert 'id="configuration-space-yaml"' in page
        assert 'id="configuration-space-copy"' in page
        assert 'id="configuration-space-table-body"' not in page
        assert "Risk assessment analysis" in page
        assert 'id="analysis-plot-type"' in page
        assert 'id="analysis-unit"' in page
        assert 'id="analysis-hyperparameter"' in page
        assert 'id="analysis-quantity"' in page
        assert 'id="analysis-second-quantity"' in page
        assert 'id="analysis-metric-quantity"' in page
        assert 'value="parallel-coordinates"' in page
        assert 'id="analysis-parallel-axis-field"' in page
        assert 'id="analysis-parallel-axis-builder"' in page
        assert 'id="analysis-add-quantity"' in page
        assert 'id="analysis-selected-quantities"' in page
        assert 'id="analysis-chart-grid"' in page
        assert 'id="cache-reset"' in page
        assert 'id="export-button"' in page
        assert 'id="metric-unit-select"' in page
        assert 'id="plot-mode-select"' in page
        assert 'id="inner-fold-aggregate"' in page
        assert 'id="plot-navigator"' in page
        assert 'id="navigator-navigation"' in page
        assert 'id="show-all-plots"' in page
        assert 'id="refresh-interval"' in page
        assert 'id="theme-toggle"' in page
        assert 'id="font-select"' in page
        assert 'id="font-size-input"' in page
        assert 'value="18" aria-label="Application font size' in page
        assert 'id="plot-code-dialog"' in page
        assert 'id="plot-code-bundle"' in page
        assert 'id="plot-code-palette"' in page
        assert 'id="plot-code-latex"' in page
        assert '/assets/plot_export.js' in page
        assert 'getJson(`/api/configuration-space?${query}`)' in app_script
        assert 'navigator.clipboard?.writeText' in app_script
        assert ".configuration-space-table" not in stylesheet
        assert 'id="experiment-overview"' in page
        assert 'id="model-graph-section"' in page
        assert 'id="model-graph-checkpoint-select"' in page
        assert 'id="model-graph-run-select"' in page
        assert 'id="model-graph-mode-select"' in page
        assert 'id="graph-zoom-controls"' in page
        assert 'id="graph-zoom-out"' in page
        assert 'id="graph-zoom-in"' in page
        assert 'id="graph-expand-all"' in page
        assert 'id="graph-collapse-all"' in page
        assert 'id="graph-view-toggle"' in page
        assert 'id="graph-search"' in page
        assert page.index('id="summary-grid"') < page.index(
            'id="model-graph-section"'
        ) < page.index('id="chart-toolbar"')
        assert page.index('id="plot-navigator"') < page.index(
            'id="metric-unit-field"'
        ) < page.index('id="smoothing-slider"') < page.index(
            'id="scale-toggle"'
        ) < page.index('id="navigator-navigation"')
        assert 'data-theme="dark"' in page
        assert 'id="tree-search"' not in page
        assert "sessionStorage" in app_script
        assert 'fetch("/api/export"' in app_script
        assert 'getJson("/api/snapshot-state")' in app_script
        assert "localStorage.setItem(themeStorageKey" in app_script
        assert "localStorage.setItem(fontStorageKey" in app_script
        assert "localStorage.setItem(fontSizeStorageKey" in app_script
        assert "plotCodeButton" in app_script
        assert "metricPlotExportSpec" in app_script
        assert "canvasFont()" in app_script
        assert "normalizedFontSize" in app_script
        assert "const defaultFontSize = 18" in app_script
        assert "const legacyDefaultFontSize = 16" in app_script
        assert "const canvasReferenceFontSize = 16" in app_script
        assert "openNodes" in app_script
        assert 'textContent = "Plot settings"' in app_script
        assert 'postJson("/api/cache"' in app_script
        assert 'postJson("/api/cache/reset"' in app_script
        assert "/api/experiment-filter" in app_script
        assert "/api/model-selection-analysis" in app_script
        assert "/api/risk-assessment-analysis" in app_script
        assert '"Aggregated — mean ± std"' in app_script
        assert '"Separate final runs"' in app_script
        assert 'state.analysisPlotType = "trends"' in app_script
        assert "analysisQuantityOptions" in app_script
        assert "analysisTrendQuantityOptions" in app_script
        assert "plotTrendUnitControl" in app_script
        assert "analysis-plot-group-control analysis-plot-unit-control" in app_script
        assert "Only ${unitLabel} histories are available for this plot" in app_script
        assert ".analysis-plot-unit-control select:disabled" in stylesheet
        assert '(series.unit || "epoch") !== plot.unit' in app_script
        assert "xLabel: plot.unit" in app_script
        assert "renderAnalysisCharts" in app_script
        assert "analysisQuantities" in app_script
        assert "analysisPlots" in app_script
        assert "analysisParallelAxes" in app_script
        assert "parallelCoordinateAxisOptions" in app_script
        assert "appendParallelCoordinatesPlot" in app_script
        assert "drawParallelCoordinates" in app_script
        assert "attachParallelCoordinatesInteraction" in app_script
        assert "Drag on an axis to filter" in app_script
        assert "function analysisScopeLabel" in app_script
        assert 'noAnalysisGroupingValue = "__all_runs__"' in app_script
        assert "normalizedAnalysisGrouping" in app_script
        assert '"None — average all runs"' in app_script
        assert 'plot.type !== "combined-trends" && !plot.secondaryHyperparameter' in app_script
        assert '"averaged across all runs"' in app_script
        assert "plotGroupingControl" in app_script
        assert "plotSecondaryGroupingControl" in app_script
        assert "plotDimensionControl" in app_script
        assert "plotTrendLogControl" in app_script
        assert "plotOutlierControl" in app_script
        assert "plotFamilyModeControl" in app_script
        assert 'node("span", "", "Series")' in app_script
        assert '"Together"' in app_script
        assert 'familyMode: "together"' in app_script
        assert 'plot.familyMode !== "separate"' in app_script
        assert 'label: `${quantity.label} · ${line.label}`' in app_script
        assert "runFamilyModes" in app_script
        assert "runMetricFamily" in app_script
        assert "runFamilyChartGroups" in app_script
        assert "runFamilyModeControl" in app_script
        assert 'metric.match(/^(.*\\/)?(layer|component)_(\\d+)$/)' in app_script
        assert 'state.runFamilyModes[family.id] !== "separate"' in app_script
        assert 'renderChartsPreservingScroll();' in app_script
        assert ".run-family-controls" in stylesheet
        assert "filterIqrOutliers" in app_script
        assert "firstQuartile - (1.5 * interquartileRange)" in app_script
        assert "thirdQuartile + (1.5 * interquartileRange)" in app_script
        assert "removeOutliers: Boolean(plot.removeOutliers)" in app_script
        assert "renderOutlierFilter" in app_script
        assert "createValueScale(values, scale = state.scale)" in app_script
        assert 'scale: useLog ? "log" : "linear"' in app_script
        assert 'scale: plot.log ? "log" : "linear"' in app_script
        assert 'state.scale === "log" ? "linear" : "log"' in app_script
        assert 'return ["log", "log-modulus", "symlog"].includes(value)' in app_script
        assert "adaptiveLinearThreshold" in app_script
        assert 'finite.every((value) => value > 0)' in app_script
        assert 'kind: "log"' in app_script
        assert 'kind: "symlog"' in app_script
        assert "maxMagnitude * 1e-6" in app_script
        assert "1 + Math.log10(scaled)" in app_script
        assert 'node("span", "", "Log scale")' in app_script
        assert "plot3DAlignmentControl" in app_script
        assert "Look along the ${axis} axis" in app_script
        assert "plotRemoveButton" in app_script
        assert "renderAnalysisPreservingScroll" in app_script
        assert "Grouped by ${plot.hyperparameter}" in app_script
        assert "appendCombinedTrendPlot" in app_script
        assert "drawAnalysis3DChart" in app_script
        assert "drawAnalysis3DAxisValues" in app_script
        assert "attachAnalysisHover" in app_script
        assert "metricHoverRegion" in app_script
        assert "drawAnalysis3DHoverDot" in app_script
        assert "plotExpandButton" in app_script
        assert "camera.zoom" in app_script
        assert "drawMetricViolinChart" in app_script
        assert "Raw points" in app_script
        assert "metricHeatmapLegend" in app_script
        assert "drawMetric3DHeatmap" in app_script
        assert "bottomCorners" in app_script
        assert 'plot.secondaryHyperparameter ? "Heatmap" : "Histogram"' in app_script
        assert "appendMetricVsHyperparameter" in app_script
        assert "appendMetricQuantity" in app_script
        assert "metricHyperparameterBars(plot, quantity.id)" in app_script
        assert "analysis-metric-card-controls" in app_script
        assert "drawMetricBarChart" in app_script
        assert "/api/model-graph" in app_script
        assert "/api/model-graph-info" in app_script
        assert "renderModelGraph" in app_script
        assert "graphCheckpointChoices" in app_script
        assert "graphFocusedRuns" in app_script
        assert "renderModelGraphRunSelector" in app_script
        assert "renderOperatorGraphCanvas" in app_script
        assert "renderGraphModeSelect" in app_script
        assert "buildOperatorExplorer" in app_script
        assert "operatorModuleFrames" in app_script
        assert "toggleOperatorModule" in app_script
        assert "setGraphZoom" in app_script
        assert "graphZooms" in app_script
        assert "graphNodePositions" in app_script
        assert "beginGraphPan" in app_script
        assert "beginOperatorNodeDrag" in app_script
        assert "updateGraphPointerDrag" in app_script
        assert "buildGraphExplorerModel" in app_script
        assert "graphParameterColor" in app_script
        assert "toggleGraphBlock" in app_script
        assert "setAllGraphBlocks" in app_script
        assert 'addEventListener("pointermove"' in app_script
        assert "createValueScale" in app_script
        assert "aggregateMetricLines" in app_script
        assert "font-size: 18px" in stylesheet
        assert "width: 4ch; min-width: 4ch" in stylesheet
        assert ".font-size-control input::-webkit-outer-spin-button" in stylesheet
        assert "@media (max-width: 1380px)" in stylesheet
        assert "@media (max-width: 520px)" in stylesheet
        assert "renderInnerFoldAggregation" in app_script
        assert "renderPlotNavigator" in app_script
        assert "moveNavigatorSelection" in app_script
        assert "renderChartsPreservingScroll" in app_script
        assert "observeStickyPlotNavigator" in app_script
        assert "drawMetricBand" in app_script
        assert "aggregate_final_runs=1" in app_script
        assert "configurationPassesFilter" in app_script
        assert 'node("option", "", "Hyper-parameter")' in app_script
        assert "configurationFilterValueKey" in app_script
        assert 'clause.type === "hyperparameter"' in app_script
        assert "scheduleRefresh" in app_script
        assert "applyTheme" in app_script
        assert "applyFont" in app_script
        assert "metadataViewer" in app_script
        assert '"Raw JSON"' in app_script
        assert "metadata-json:" in app_script
        assert "metadataModes" in app_script
        assert "metadataScrolls" in app_script
        assert "restoreScroll" in app_script
        assert "expandJsonDescendants" in app_script
        assert 'item.path.endsWith("#config")' in app_script
        assert "key === null || (expandCollections && hasChildren)" in app_script
        assert ".json-inspector" in stylesheet
        assert ".model-graph-section" in stylesheet
        assert ".parameter-legend" in stylesheet
        assert ".graph-node-card" in stylesheet
        assert ".operator-edge" in stylesheet
        assert ".graph-arrow-head" in stylesheet
        assert ".operator-module-frame-box" in stylesheet
        assert ".plot-navigator { position: sticky" in stylesheet
        assert ".plot-navigator.is-stuck" in stylesheet
        assert ".plot-code-dialog" in stylesheet
        assert ".plot-code-button" in stylesheet
        assert ".smoothing-control" in stylesheet
        assert "--app-font:" in stylesheet
        assert "--t-label: 0.7222rem" in stylesheet
        assert "font-size: var(--t-label)" in stylesheet
        assert "bundles.${options.bundle}" in plot_export_script
        assert "palettes.${options.palette}" in plot_export_script
        assert 'palette: "paultol_muted"' in plot_export_script
        assert "function generatePython" in plot_export_script
        assert "def adaptive_linear_threshold(values):" in plot_export_script
        assert "def adaptive_log_transform(values, reference=None):" in plot_export_script
        assert "def set_adaptive_log_scale(axis, direction, values):" in plot_export_script
        assert 'setter("log")' in plot_export_script
        assert '"symlog", base=10' in plot_export_script
        assert 'set_adaptive_log_scale(ax, "y"' in plot_export_script
        assert 'set_adaptive_log_scale(ax, "z"' in plot_export_script
        assert "color_values = adaptive_log_transform(heights)" in plot_export_script
        assert 'series.get("rawValues")' in plot_export_script
        assert 'label="_nolegend_"' in plot_export_script
        assert "function smoothMetricValues" in app_script
        assert "debiasWeight" in app_script
        assert "rawValues: line.values" in app_script
        assert 'kind: "trajectory3d"' in app_script
        assert 'series.get("xValues")' in plot_export_script
        assert ".content { min-width: 0;" in stylesheet
        assert "overflow: visible;" in stylesheet
        assert "[hidden] { display: none !important; }" in stylesheet
        assert logo.startswith(b"\x89PNG\r\n\x1a\n")
        assert tree["experiments"][0]["name"] == "mlp_MNIST"
        assert initial_cache["max_mb"] == 256
        assert updated_cache["max_mb"] == 64
        assert reset_cache["entries"] == 0
        assert reset_cache["max_mb"] == 64
        assert graph_data["checkpoint"]["kind"] == "last"
        assert graph_data["epoch"] == 2
        assert graph_info["checkpoint"]["kind"] == "last"
        assert graph_info["checkpoint"]["loadable"] == ["last"]
        assert graph_info["modes"]["operators"]["available"] is True
        assert operator_graph["graph_mode"] == "operators"
        assert operator_graph["summary"]["operators"] >= 3
        assert filter_data["default_metric"] == "scores:main_score"
        assert configuration_space_data["readable_configuration_count"] == 1
        assert configuration_space_data["reconstructed"] == {"lr": [0.01]}
        assert missing_path_error.value.code == 400
        assert invalid_fold_error.value.code == 400
        assert analysis_data["outer_fold"] == 1
        assert analysis_data["inner_fold"] == 1
        assert analysis_data["metrics_file_count"] == 1
        assert risk_analysis_data["analysis_kind"] == "risk_assessment"
        assert risk_analysis_data["metrics_file_count"] == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_snapshot_round_trip_contains_normalized_dashboard_data(tmp_path):
    """A portable archive should reproduce plots without raw Torch artifacts."""
    experiment, config, _, _ = _write_fixture_results(tmp_path)
    selected_path = config.relative_to(experiment.parent).as_posix()
    state = {
        "selectedPath": selected_path,
        "plotMode": "inner-fold",
        "query": "score",
    }

    snapshot = build_snapshot(ResultsRepository(experiment.parent), state)
    archive_path = write_snapshot(snapshot, tmp_path / "shared-view.mlwiz")
    imported = read_snapshot(archive_path)
    repository = SnapshotRepository(imported)

    assert repository.snapshot_state() == state
    assert repository.tree()["experiment_count"] == 1
    assert repository.tree()["root"] == "Portable dashboard snapshot"
    assert repository.details(selected_path)["metrics_file_count"] == 1
    assert repository.details(selected_path)["series"]
    assert repository.model_selection_analysis(experiment.name, 1, 1)[
        "metrics_file_count"
    ] == 1
    assert repository.risk_assessment_analysis(experiment.name, 1)[
        "metrics_file_count"
    ] == 1
    assert repository.configuration_space(experiment.name, 1)[
        "reconstructed"
    ] == {"lr": [0.01]}
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.namelist() == [SNAPSHOT_MEMBER]
        assert "metrics_data.torch" not in archive.read(SNAPSHOT_MEMBER).decode()
    with pytest.raises(ValueError, match="not included"):
        repository.model_graph_info(selected_path)


def test_old_snapshot_reports_configuration_space_unavailable(tmp_path):
    """Version-one snapshots predating this feature should remain readable."""
    experiment, _, _, _ = _write_fixture_results(tmp_path)
    snapshot = build_snapshot(ResultsRepository(experiment.parent), {})
    snapshot.pop("configuration_spaces")

    repository = SnapshotRepository(snapshot)

    with pytest.raises(ValueError, match="were not captured"):
        repository.configuration_space(experiment.name, 1)


def test_snapshot_export_does_not_require_a_selection(tmp_path):
    """An empty browser state should export the complete dashboard root."""
    experiment, config, selection_run, final_run = _write_fixture_results(tmp_path)
    shutil.copytree(experiment, experiment.parent / "second_experiment")

    snapshot = build_snapshot(ResultsRepository(experiment.parent), {})

    assert snapshot["state"] == {}
    assert snapshot["tree"]["experiment_count"] == 2
    assert {item["name"] for item in snapshot["tree"]["experiments"]} == {
        "mlp_MNIST",
        "second_experiment",
    }
    expected_paths = {
        config.relative_to(experiment.parent).as_posix(),
        selection_run.relative_to(experiment.parent).as_posix(),
        final_run.relative_to(experiment.parent).as_posix(),
    }
    assert expected_paths.issubset(snapshot["details"])


@pytest.mark.parametrize(
    "path", ["", "missing.js", "..", "../dashboard.py", "%2e%2e%2fdashboard.py", "__pycache__"]
)
def test_only_bundled_files_are_served_as_assets(tmp_path, path):
    server = create_server(tmp_path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/assets/{path}"
        with pytest.raises(HTTPError) as error:
            urlopen(url, timeout=3)
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_snapshot_server_restores_state_and_serves_details(tmp_path):
    """The import repository should satisfy the existing read-only HTTP API."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    selected_path = selection_run.relative_to(experiment.parent).as_posix()
    snapshot = build_snapshot(
        ResultsRepository(experiment.parent), {"selectedPath": selected_path}
    )
    server = DashboardServer(("127.0.0.1", 0), SnapshotRepository(snapshot))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        with urlopen(f"{base_url}/api/snapshot-state", timeout=3) as response:
            imported_state = json.loads(response.read())
        with urlopen(
            f"{base_url}/api/details?path={selected_path}", timeout=3
        ) as response:
            details = json.loads(response.read())

        assert imported_state["selectedPath"] == selected_path
        assert details["selection"]["path"] == selected_path
        assert details["series"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_dashboard_export_endpoint_returns_portable_archive(tmp_path):
    """The live dashboard should export the exact browser state as a download."""
    experiment, _, selection_run, _ = _write_fixture_results(tmp_path)
    selected_path = selection_run.relative_to(experiment.parent).as_posix()
    server = create_server(experiment.parent, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = Request(
            f"http://127.0.0.1:{server.server_address[1]}/api/export",
            data=json.dumps(
                {"selectedPath": selected_path, "scale": "symlog"}
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=10) as response:
            body = response.read()
            disposition = response.headers["Content-Disposition"]

        archive_path = tmp_path / "download.mlwiz"
        archive_path.write_bytes(body)
        imported = read_snapshot(archive_path)
        assert imported["state"]["scale"] == "symlog"
        assert "mlwiz-dashboard-view.mlwiz" in disposition
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_snapshot_cli_argument_parsers(tmp_path):
    """Both console scripts should expose predictable file-oriented CLIs."""
    results = tmp_path / "RESULTS"
    results.mkdir()
    snapshot = tmp_path / "view.mlwiz"
    snapshot.touch()

    export_args = export_get_args(
        ["--logdir", str(results), "--path", "exp/run_1", "-o", "out.mlwiz"]
    )
    export_all_args = export_get_args(
        ["--logdir", str(results), "-o", "everything.mlwiz"]
    )
    import_args = import_get_args(
        [str(snapshot), "--port", "0", "--show-logs"]
    )

    assert export_args.path == "exp/run_1"
    assert export_args.output == "out.mlwiz"
    assert export_all_args.path is None
    assert import_args.port == 0
    assert import_args.show_logs is True
