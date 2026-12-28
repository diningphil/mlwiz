"""Integration tests for dataset preprocessing and full experiment runs.

Exercises dataset creation, experiment execution, and artifact loading in debug mode,
and stopping an experiment that runs in parallel.
"""

import subprocess
import sys
import time
from importlib.util import find_spec
from pathlib import Path
from shutil import rmtree

import psutil
import pytest
import yaml

from mlwiz.active_experiments import stop_main
from mlwiz.config_loader import load_experiment_config
from mlwiz.data.util import preprocess_data
from mlwiz.evaluation.util import (
    retrieve_best_configuration,
    instantiate_dataset_from_config,
    instantiate_model_from_config,
    load_checkpoint,
    instantiate_data_provider_from_config,
)
from mlwiz.launch_experiment import evaluation
from mlwiz.static import DEBUG, CONFIG_FILE, SKIP_SPLITS_CHECK


def test_datasets_creation():
    """
    Build all fake datasets defined in integration data configs.

    This validates the dataset preprocessing pipeline (dataset creation,
    split generation, and on-disk caching) for each supported dataset type.

    Side effects:
        Writes processed datasets and split files under ``tests/tmp``.
    """
    yaml_files = [
        "tests/integration/DATA_CONFIGS/config_FakeMNIST.yml",
        "tests/integration/DATA_CONFIGS/config_FakeMNISTTemporal.yml",
        "tests/integration/DATA_CONFIGS/config_FakeToyIterableDataset.yml",
    ]
    if find_spec("torch_geometric"):
        yaml_files += [
            "tests/integration/DATA_CONFIGS/config_FakeNCI1.yml",
            "tests/integration/DATA_CONFIGS/config_FakeCora.yml",
        ]
    for y in yaml_files:
        config = yaml.load(
            open(y, "r"),
            Loader=yaml.FullLoader,
        )
        config[SKIP_SPLITS_CHECK] = False
        preprocess_data(config)


@pytest.mark.dependency(depends=["test_datasets_creation"])
def test_experiments():
    """
    Run a small end-to-end experiment suite in debug mode.

    This test executes the experiment entrypoint for multiple model configs,
    then verifies that:
      - the best configuration can be retrieved,
      - a model can be instantiated and a checkpoint can be loaded, and
      - inference can be run on a sample.

    Side effects:
        Writes experiment artifacts under ``tests/tmp/RESULTS``.
    """

    class MockConfig:
        """Wrap a dictionary to provide attribute-style access in the CLI entrypoint."""

        def __init__(self, d):
            """
            Wrap a dictionary as an object with attribute-style access.

            Args:
                d (dict): Mapping from option name to value.

            Side effects:
                Sets each key/value as an attribute on ``self``.
            """
            for key in d.keys():
                setattr(self, key, d[key])

    config_files = [
        "tests/integration/MODEL_CONFIGS/config_MLP.yml",
        "tests/integration/MODEL_CONFIGS/config_CNN.yml",
        "tests/integration/MODEL_CONFIGS/config_GRU.yml",
        "tests/integration/MODEL_CONFIGS/config_MLP_IterableDataset.yml",
    ]
    if find_spec("torch_geometric"):
        config_files += [
            "tests/integration/MODEL_CONFIGS/config_DGN.yml",
            "tests/integration/MODEL_CONFIGS/config_DGN_SingleGraph.yml",
        ]
    for i, config_file in enumerate(config_files):
        config = {}
        config[CONFIG_FILE] = config_file
        config[DEBUG] = True
        config[SKIP_SPLITS_CHECK] = False
        config = MockConfig(config)
        evaluation(config)

    config = retrieve_best_configuration(
        "tests/tmp/RESULTS/mlp_FakeMNIST/MODEL_ASSESSMENT/OUTER_FOLD_1/MODEL_SELECTION/"
    )
    splits_filepath = (
        "tests/tmp/DATA_SPLITS/FakeMNIST/FakeMNIST_outer3_inner2.splits"
    )
    device = "cpu"

    # instantiate dataset
    dataset = instantiate_dataset_from_config(config)

    # instantiate model
    model = instantiate_model_from_config(config, dataset)

    # load model's checkpoint, assuming the best configuration has been loaded
    checkpoint_location = "tests/tmp/RESULTS/mlp_FakeMNIST/MODEL_ASSESSMENT/OUTER_FOLD_1/final_run1/best_checkpoint.pth"
    load_checkpoint(checkpoint_location, model, device=device)

    # you can now call the forward method of your model
    y, embeddings = model(dataset[0][0])

    # ------------------------------------------------------------------ #
    # OPTIONAL: you can also instantiate a DataProvider to load TR/VL/TE splits specific to each fold

    data_provider = instantiate_data_provider_from_config(
        config, splits_filepath, 3, 2
    )
    # select outer fold 1 (indices start from 0)
    data_provider.set_outer_k(0)
    # select inner fold 1 (indices start from 0)
    data_provider.set_inner_k(0)

    # set exp seet for workers (does not affect inference)
    data_provider.set_exp_seed(42)  # any seed

    # load loaders associated with final runs of outer 1 split
    train_loader = data_provider.get_outer_train()
    val_loader = data_provider.get_outer_val()
    test_loader = data_provider.get_outer_test()
    for loader in (train_loader, val_loader, test_loader):
        assert len(loader) > 0

    # Please refer to the DataProvider documentation to use it properly.
    # ------------------------------------------------------------------ #


@pytest.mark.dependency(depends=["test_datasets_creation"])
def test_stop_active_experiment(tmp_path, monkeypatch):
    """
    ``mlwiz-stop`` ends a real ``mlwiz-exp`` and all the processes it started.
    """
    config = load_experiment_config(
        "tests/integration/MODEL_CONFIGS/config_MLP.yml"
    )
    config["grid"]["epochs"] = 10**6  # it cannot end on its own
    config["experiment"]["result_folder"] = str(tmp_path / "RESULTS")
    config_file = tmp_path / "config.yml"
    config_file.write_text(yaml.safe_dump(config))

    mlwiz_exp = Path(sys.executable).with_name("mlwiz-exp")
    output = tmp_path / "output.txt"
    with output.open("w") as stream:
        experiment = subprocess.Popen(
            [mlwiz_exp, "--config-file", config_file],
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 120
        while not list(tmp_path.rglob("last_checkpoint.pth")):
            assert experiment.poll() is None, output.read_text()
            assert time.monotonic() < deadline, output.read_text()
            time.sleep(0.5)
        started = psutil.Process(experiment.pid).children(recursive=True)

        monkeypatch.setattr("sys.argv", ["mlwiz-stop", str(experiment.pid)])
        stop_main()

        assert experiment.wait() == 0
        assert "Termination requested" in output.read_text()
        _, running = psutil.wait_procs(started, timeout=10)
        assert started and not running
    finally:
        experiment.kill()


@pytest.mark.dependency(depends=["test_experiments"])
def test_cleanup():
    """
    Remove temporary integration-test artifacts created under ``tests/tmp``.
    """
    rmtree("tests/tmp/")
