"""Tests for grid and random-search configuration generation.

Ensures the YAML-defined search space expands to the expected number of configurations.
"""

import random
from copy import deepcopy

import pytest

from mlwiz.config_loader import ConfigCompositionError, load_experiment_config
from mlwiz.evaluation.grid import Grid
from mlwiz.evaluation.random_search import RandomSearch
from mlwiz.static import RESOURCES, SYNC_BATCHNORM


@pytest.fixture
def search_method_config_length():
    """
    Provide search method classes and expected configuration counts.

    Returns:
        list[tuple[type, str, int]]: Tuples of ``(search_class, yaml_path, expected_len)``.
    """
    return [
        (Grid, "tests/evaluation/grid_search.yml", 6),
        (RandomSearch, "tests/evaluation/random_search.yml", 10),
    ]


def test_search_method(search_method_config_length):
    """
    Validate grid/random-search expand to the expected number of configurations.

    This test also checks that distinct indices yield distinct configurations
    unless the YAML explicitly produces duplicates.
    """
    for search_method, filepath, num_of_configs in search_method_config_length:
        search = search_method(
            load_experiment_config(filepath)
        )
        # Check the amount of configurations expected and those produced
        # are the same
        assert len(search) == num_of_configs
        assert all(
            config[SYNC_BATCHNORM] is False for config in search.hparams
        )

        # No two configurations should be equal
        # (unless it's intended from the config file)
        for i in range(len(search)):
            for j in range(i + 1, len(search)):
                assert search[i] != search[j]


def test_sync_batchnorm_resource_option_is_propagated_to_grid_runs():
    """Every resolved run should record the resource-level option."""
    config = deepcopy(load_experiment_config("tests/evaluation/grid_search.yml"))
    config[RESOURCES][SYNC_BATCHNORM] = True

    search = Grid(config)

    assert all(config[SYNC_BATCHNORM] is True for config in search.hparams)


def test_sync_batchnorm_resource_option_requires_a_boolean():
    """Search construction should reject ambiguous resource values."""
    config = deepcopy(load_experiment_config("tests/evaluation/grid_search.yml"))
    config[RESOURCES][SYNC_BATCHNORM] = "false"

    with pytest.raises(ValueError, match="must be a boolean"):
        Grid(config)


@pytest.mark.parametrize(
    "search_method, filepath, space",
    [
        (Grid, "tests/evaluation/grid_search.yml", "grid"),
        (RandomSearch, "tests/evaluation/random_search.yml", "random"),
    ],
)
def test_null_values_are_kept(search_method, filepath, space):
    """``null`` is a value like any other, also in lists and nested options."""
    config = deepcopy(load_experiment_config(filepath))
    config[space].update(
        scheduler=None, clipper=[None], nested={"a": None, "b": [None]}
    )

    for run_config in search_method(config).hparams:
        assert run_config["scheduler"] is None
        assert run_config["clipper"] is None
        assert run_config["nested"] == {"a": None, "b": None}


def test_random_search_depends_only_on_the_seed():
    """Every launch samples the same configurations, so it can be resumed."""
    config = deepcopy(load_experiment_config("tests/evaluation/random_search.yml"))
    random.seed(1)
    configurations = RandomSearch(config).hparams
    random.seed(2)
    assert RandomSearch(config).hparams == configurations

    config["reproducibility"]["seed"] += 1
    assert RandomSearch(config).hparams != configurations


def test_grid_rejects_conflicting_model_selection_keys():
    """
    ``Grid`` should reject configs that define both legacy and new selectors.
    """
    with pytest.raises(ValueError, match="cannot define both"):
        Grid(
            {
                "dataset": {
                    "storage_folder": "DATA",
                    "dataset_class": "builtins.list",
                    "data_splits_file": "dummy.splits",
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
                    "exp_name": "conflict",
                    "result_folder": "RESULTS",
                    "experiment": "mlwiz.experiment.Experiment",
                    "higher_results_are_better": True,
                    "model_selection_criteria": [
                        {"metric": "main_score", "direction": "max"}
                    ],
                    "evaluate_every": 1,
                    "risk_assessment_training_runs": 1,
                    "model_selection_training_runs": 1,
                },
                "grid": {"hp_id": [0, 1]},
            }
        )


def test_search_rejects_flat_pre_1_7_configuration():
    """Search constructors enforce the structured 1.7 experiment schema."""
    with pytest.raises(
        ConfigCompositionError,
        match=r"schema changed in MLWiz 1\.7\.0.*Flat pre-1\.7\.0",
    ):
        Grid({"device": "cpu", "grid": {"model": "Model"}})
