"""Rebuilding models and data from a real (tiny) MLWiz experiment."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from mlwiz.analysis import checkpoints, evaluations, extract, plugins, registry, render
from mlwiz.analysis.workspace import Workspace
from mlwiz.config_loader import load_config
from mlwiz.data.util import preprocess_data
from mlwiz.launch_experiment import evaluation
from mlwiz.static import CONFIG_FILE, DEBUG, SKIP_SPLITS_CHECK

REPOSITORY = Path(__file__).parents[2]


class _Args:
    def __init__(self, **values):
        self.__dict__.update(values)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    """One MLP experiment on fake MNIST: 3 outer folds, 2 inner folds, 2 epochs."""
    folder = tmp_path_factory.mktemp("checkpoints")
    data_config = yaml.safe_load((REPOSITORY / "tests/integration/DATA_CONFIGS/config_FakeMNIST.yml").read_text())
    data_config["splitter"]["splits_folder"] = str(folder / "DATA_SPLITS")
    data_config["dataset"]["args"]["storage_folder"] = str(folder / "DATA")
    data_config[SKIP_SPLITS_CHECK] = False
    preprocess_data(data_config)

    configs = folder / "MODEL_CONFIGS"
    shutil.copytree(REPOSITORY / "tests/integration/MODEL_CONFIGS", configs)
    dataset = yaml.safe_load((configs / "dataset/fake_mnist.yml").read_text())
    dataset["storage_folder"] = str(folder / "DATA")
    dataset["data_splits_file"] = str(folder / "DATA_SPLITS/FakeMNIST/FakeMNIST_outer3_inner2.splits")
    (configs / "dataset/fake_mnist.yml").write_text(yaml.safe_dump(dataset))
    settings = yaml.safe_load((configs / "experiment/default.yml").read_text())
    settings.update(result_folder=str(folder / "RESULTS"), risk_assessment_training_runs=1)
    (configs / "experiment/default.yml").write_text(yaml.safe_dump(settings))
    model = yaml.safe_load((configs / "config_MLP.yml").read_text())
    model["experiment"]["model_selection_training_runs"] = 1
    (configs / "config_MLP.yml").write_text(yaml.safe_dump(model))

    evaluation(_Args(**{CONFIG_FILE: str(configs / "config_MLP.yml"), DEBUG: True, SKIP_SPLITS_CHECK: False}))
    return folder / "RESULTS" / "mlp_FakeMNIST"


def test_dashboard_never_imports_checkpoint_loading():
    code = "import sys, mlwiz.ui.dashboard, mlwiz.ui.analysis_api, mlwiz.analysis.routines; print('mlwiz.analysis.checkpoints' in sys.modules)"
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPOSITORY)
    assert output.stdout.strip() == "False"


def test_load_run_rebuilds_the_trained_model(experiment):
    ref = next(extract.iter_runs(experiment, extract.FINAL_RUNS))
    run = checkpoints.load_run(ref, experiment)
    stored = torch.load(ref.path / "best_checkpoint.pth", map_location="cpu", weights_only=True)["model_state"]
    for name, tensor in run.model.state_dict().items():
        assert torch.equal(tensor, stored[name])
    assert not run.model.training and run.epoch >= 1
    assert checkpoints.fold_counts(experiment) == (3, 2)
    assert run.keys()["outer_fold"] == 1 and run.keys()["scope"] == extract.FINAL_RUNS


def test_real_results_keep_splits_apart(experiment):
    selection = extract.endpoint_values(experiment, ["result:*"], scope=extract.MODEL_SELECTION)
    final = extract.endpoint_values(experiment, ["result:*"], scope=extract.FINAL_RUNS)
    assert set(selection["quantity"].str.split("_").str[0]) == {"result:training", "result:validation"}
    assert "result:test" in set(final["quantity"].str.split("_").str[0])
    elapsed = extract.endpoint_values(experiment, ["derived:elapsed_seconds"], scope=extract.MODEL_SELECTION)
    assert elapsed["value"].notna().all()


def test_prepare_runs_before_the_checkpoint_is_loaded(experiment):
    ref = next(extract.iter_runs(experiment, extract.FINAL_RUNS))
    seen = {}

    def prepare(model, config):
        seen["optimizer"] = checkpoints.configured_optimizer(model, config)
        seen["untrained"] = {name: tensor.clone() for name, tensor in model.state_dict().items()}

    run = checkpoints.load_run(ref, experiment, prepare=prepare)
    assert type(seen["optimizer"].optimizer).__name__ == "Adam"
    assert any(not torch.equal(seen["untrained"][name], tensor) for name, tensor in run.model.state_dict().items())


def test_loaders_follow_the_run_fold(experiment):
    ref = next(extract.iter_runs(experiment, extract.FINAL_RUNS, outer_folds=[2]))
    run = checkpoints.load_run(ref, experiment)
    loaders = run.loaders(batch_size=8)
    assert set(loaders) == {"training", "validation", "test"}
    inputs, targets = next(iter(loaders["test"]))
    with torch.no_grad():
        output = run.model(inputs)
    assert output[0].shape[0] == targets.shape[0]

    selection = next(extract.iter_runs(experiment, extract.MODEL_SELECTION, outer_folds=[1], configs=[2]))
    inner = checkpoints.load_run(selection, experiment, checkpoint="last").loaders()
    assert set(inner) == {"training", "validation"}
    with pytest.raises(ValueError):
        checkpoints.load_run(ref, experiment, checkpoint="worst")


def test_iter_loaded_runs_shares_data_per_fold(experiment):
    ctx = render.Context(sources=[extract.Source("mlp", experiment)], root=experiment.parent)
    runs = list(checkpoints.iter_loaded_runs(ctx, ctx.sources[0], scope=extract.MODEL_SELECTION, outer_folds=[1]))
    assert len({(run.ref.config, run.ref.inner_fold) for run in runs}) == len(runs) > 1
    same_fold = [run for run in runs if run.ref.inner_fold == 1]
    assert same_fold[0].data_provider() is same_fold[1].data_provider()


def test_evaluator_end_to_end(experiment, tmp_path):
    from tests.analysis import plugin_example  # noqa: F401  (registers the evaluators)

    workspace, source = Workspace(experiment.parent, tmp_path), extract.Source("mlp", experiment)
    evaluations.evaluate("tests.accuracy", [source], workspace)
    rows = evaluations.read("tests.accuracy", [source], workspace)
    assert len(rows) == 9 and set(rows["split"]) == {"training", "validation", "test"}
    stored = {ref.outer_fold: checkpoints.LoadedRun(ref, experiment, ref.path / "best_checkpoint.pth").results
              for ref in extract.iter_runs(source, extract.FINAL_RUNS)}
    for row in rows[rows["split"] == "test"].itertuples():
        assert row.accuracy == pytest.approx(stored[row.outer_fold]["test_main_score"], abs=1e-3)


def test_a_finished_run_without_early_stopping_uses_its_last_epoch(experiment, tmp_path):
    copy = tmp_path / "mlp"
    shutil.copytree(experiment, copy)
    ref = next(extract.iter_runs(copy, extract.FINAL_RUNS))
    (ref.path / "best_checkpoint.pth").unlink()
    last = torch.load(ref.path / "last_checkpoint.pth", map_location="cpu", weights_only=True)
    run = checkpoints.load_run(ref, copy)
    assert run.epoch == last["epoch"] + 1 == 2
    assert all(torch.equal(tensor, last["model_state"][name]) for name, tensor in run.model.state_dict().items())

    next(ref.path.glob("run_*_results.dill")).unlink()
    with pytest.raises(checkpoints.UnfinishedRun):  # its best epoch is not known yet
        checkpoints.load_run(ref, copy).model  # noqa: B018


def test_the_example_of_the_custom_plots_tutorial(experiment, tmp_path):
    registry.load_plugins([str(REPOSITORY / "examples/CUSTOM_PLOTS/my_plots.py")])
    (figure,) = [item for item in plugins.shipped_figures([experiment.name]) if item["name"] == "Small and large MLP"]
    result = render.render(figure, root=experiment.parent, workspace=Workspace(experiment.parent, tmp_path))
    assert not result.warnings
    source = extract.Source("mlp", experiment)
    layers = evaluations.read("my_plots.layers", [source], Workspace(experiment.parent, tmp_path))
    assert set(layers["layer"]) == {1, 2, 3} and (layers["mean weight"] > 0).all()

    small, large = (load_config(REPOSITORY / f"examples/MODEL_CONFIGS/config_MLP_{size}.yml") for size in ("small", "large"))
    assert small["experiment"]["exp_name"] != large["experiment"]["exp_name"]
    assert small["grid"] | {"dim_embedding": 100} == large["grid"]


def test_runs_load_only_what_is_used(experiment):
    ref = next(extract.iter_runs(experiment, extract.FINAL_RUNS))
    run = checkpoints.LoadedRun(ref, experiment, ref.path / "missing.pth")
    assert run.results["test_main_score"] >= 0 and run.config["model"]
    with pytest.raises(checkpoints.UnfinishedRun, match="checkpoint: true"):
        run.model  # noqa: B018
