"""Tests for artifact parsing and tidy extraction."""

from __future__ import annotations

import json
import pickle

import dill
import pytest
import torch

from mlwiz.analysis import aggregate, artifacts, extract


def test_find_experiments_and_runs(example_root):
    experiments = extract.find_experiments(example_root)
    top_level = sorted(path.name for path in experiments if path.parent == example_root)
    assert top_level == ["adaptive_mlp", "adaptive_mlp_large_data", "fixed_mlp"]
    assert sum(path.parent.name == "scaling" for path in experiments) == 8

    final = extract.runs_table(example_root / "fixed_mlp", scope=extract.FINAL_RUNS)
    assert len(final) == 2 * 4
    assert set(final["outer_fold"]) == {1, 2}

    selection = extract.runs_table(example_root / "fixed_mlp", scope=extract.MODEL_SELECTION)
    assert len(selection) == 2 * 4 * 2
    assert {"hp.optimizer.args.lr", "hp.hidden_units"} <= set(extract.varying_hyperparameters(selection))


def test_load_series_supports_wildcards(example_root):
    series = extract.load_series(example_root / "adaptive_mlp", ["width:*"], outer_folds=[1])
    assert set(series["quantity"]) >= {"width:width_1", "width:width_2", "width:total_width"}
    first = series[series["quantity"] == "width:total_width"].groupby("run")["x"].agg(["min", "max"])
    assert (first["min"] == 1).all() and (first["max"] == 60).all()


def test_endpoint_values_best_last_and_derived(example_root):
    source = example_root / "fixed_mlp"
    quantities = ["scores:validation_main_score", "derived:parameter_count", "result:test_main_score", "derived:best_epoch"]
    best = extract.endpoint_values(source, quantities)
    assert set(best["quantity"]) == set(quantities)
    assert best["value"].notna().all()

    wide = extract.endpoint_wide(source, quantities)
    assert len(wide) == 8
    assert (wide["derived:parameter_count"] > 0).all()

    last = extract.endpoint_values(source, ["scores:validation_main_score"], at="last")
    assert (last["epoch"] == 60).all()


def test_endpoint_at_last_extremum_of_a_reference_history(example_root):
    source = example_root / "fixed_mlp"
    reference = "scores:validation_main_score"
    peak = extract.endpoint_values(source, [reference, "width:total_width"], at=f"max:{reference}")
    series = extract.load_series(source, [reference])
    peaks = series.groupby(["outer_fold", "run"])["value"].transform("max") == series["value"]
    expected = series.loc[peaks].groupby(["outer_fold", "run"])["x"].max()
    observed = peak[peak["quantity"] == reference].set_index(["outer_fold", "run"])["epoch"]
    assert (observed.sort_index().to_numpy() == expected.sort_index().to_numpy()).all()
    assert set(peak["origin"]) == {f"max_{reference}"}
    with pytest.raises(ValueError, match="'at' must be"):
        extract.endpoint_values(source, [reference], at="peak")


def test_quantity_ids_for_slashed_top_level_histories():
    assert extract.quantity_id({"group": "width/total_width", "name": "width/total_width"}) == "width:total_width"
    assert extract.quantity_id({"group": "weights_norm", "name": "weights_norm"}) == "weights_norm"
    assert extract.quantity_id({"group": "scores", "name": "validation_Depth"}) == "scores:validation_Depth"


def test_assessment_and_configuration_results(example_root):
    assessment = extract.assessment_results(example_root / "adaptive_mlp")
    main = assessment[(assessment["split"] == "test") & (assessment["metric"] == "main_score")]
    assert len(main) == 1 and main["avg"].iloc[0] > 0

    configs = extract.configuration_results(example_root / "adaptive_mlp")
    assert len(configs) == 2 * 4


def test_list_quantities_covers_every_namespace(example_root):
    quantities = extract.list_quantities(example_root / "fixed_mlp")
    for prefix in ("scores:", "losses:", "result:", "derived:"):
        assert any(quantity.startswith(prefix) for quantity in quantities), prefix


def test_restricted_unpickler_loads_results_and_refuses_code(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    def split(value):
        return {"loss": {"main_loss": torch.tensor(1 - value)}, "score": {"main_score": torch.tensor(value)}}

    payload = (split(0.5), split(0.4), split(0.3), 12.0)
    with open(run / "run_1_results.dill", "wb") as handle:
        dill.dump(payload, handle)
    assert artifacts.run_results(run)["test_main_score"] == pytest.approx(0.3)

    class Exploit:
        def __reduce__(self):
            return (print, ("owned",))

    with open(run / "run_1_results.dill", "wb") as handle:
        pickle.dump(({"main_score": Exploit()}, {}, {}, 0.0), handle)
    with pytest.raises(pickle.UnpicklingError):
        with open(run / "run_1_results.dill", "rb") as handle:
            artifacts.RestrictedUnpickler(handle).load()


def test_model_selection_runs_never_carry_test_results(example_root, tmp_path):
    selection = extract.list_quantities(extract.Source("fixed", example_root / "fixed_mlp"), extract.MODEL_SELECTION)
    final = extract.list_quantities(extract.Source("fixed", example_root / "fixed_mlp"), extract.FINAL_RUNS)
    assert not [q for q in selection if q.startswith("result:test_")]
    assert "result:test_main_score" in final

    split = {"loss": {"main_loss": torch.tensor(0.5)}, "score": {"main_score": torch.tensor(80.0)}}
    run = tmp_path / "run_1"
    run.mkdir()
    (run / "run_1_results.dill").write_bytes(pickle.dumps((split, split, 12.5)))
    results = artifacts.run_results(run)
    assert results["elapsed_seconds"] == 12.5
    assert {key.split("_")[0] for key in results if key != "elapsed_seconds"} == {"training", "validation"}


def test_reported_epoch_cannot_be_chosen_on_test_data(example_root):
    source = extract.Source("fixed", example_root / "fixed_mlp")
    for at in ("max:scores:test_main_score", "min:losses:test_main_loss"):
        with pytest.raises(ValueError, match="test data"):
            extract.endpoint_values(source, ["scores:validation_main_score"], at=at)
    assert len(extract.endpoint_values(source, ["scores:validation_main_score"], at="max:scores:validation_main_score"))


def _artifact_tree(tmp_path):
    outer = tmp_path / "exp" / "MODEL_ASSESSMENT" / "OUTER_FOLD_1"
    for run in (1, 2, 3):
        (outer / f"final_run{run}" / "shift").mkdir(parents=True)
    lines = [{"epoch": 1, "stage": {"id": 1}, "widths": [2, 3], "run": "mine"}, {"epoch": 2, "stage": {"id": 2}, "widths": [4]}]
    (outer / "final_run1" / "shift" / "trajectory.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    (outer / "final_run2" / "shift" / "trajectory.jsonl").write_text(json.dumps(lines[0]) + '\n{"epoch": 2, "sta')
    selection = outer / "MODEL_SELECTION"
    for config in (1, 2):
        run = selection / f"config_{config}" / "INNER_FOLD_1" / "run_1"
        run.mkdir(parents=True)
        (run / "probe.csv").write_text("step,loss\n0,1.5\n1,0.5\n")
        (run / "summary.json").write_text(json.dumps([{"a": config}, 7]))
    return tmp_path / "exp"


def test_run_artifacts_reads_project_files_with_run_keys(tmp_path):
    experiment = _artifact_tree(tmp_path)
    frame = extract.run_artifacts(experiment, "shift/trajectory.jsonl")
    assert list(frame.columns[:8]) == extract.RUN_KEYS + extract.ARTIFACT_KEYS
    assert frame["run"].tolist() == [1, 1, 2]
    assert frame["record"].tolist() == [0, 1, 0]
    assert frame["stage.id"].tolist() == [1, 2, 1]
    assert frame["widths"].iloc[0] == [2, 3]
    assert frame["artifact.run"].iloc[0] == "mine"
    assert set(frame["artifact"]) == {"shift/trajectory.jsonl"}

    csv = extract.run_artifacts(experiment, "probe.csv", scope=extract.MODEL_SELECTION, configs=[2])
    assert csv["config"].tolist() == [2, 2] and csv["loss"].tolist() == [1.5, 0.5]
    listed = extract.run_artifacts(experiment, "*.json", scope=extract.MODEL_SELECTION)
    assert listed["a"].dropna().tolist() == [1, 2] and listed["value"].dropna().tolist() == [7, 7]
    assert extract.run_artifacts(experiment, "missing/*.jsonl").empty


def test_run_artifacts_refuses_paths_outside_the_run(tmp_path):
    experiment = _artifact_tree(tmp_path)
    (tmp_path / "secret.jsonl").write_text('{"x": 1}\n')
    (experiment / "MODEL_ASSESSMENT" / "OUTER_FOLD_1" / "final_run3" / "link.jsonl").symlink_to(tmp_path / "secret.jsonl")
    assert extract.run_artifacts(experiment, "*.jsonl").empty
    for pattern in ("../../secret.jsonl", str(tmp_path / "secret.jsonl"), ""):
        with pytest.raises(ValueError):
            extract.run_artifacts(experiment, pattern)
    bad = experiment / "MODEL_ASSESSMENT" / "OUTER_FOLD_1" / "final_run3" / "shift" / "trajectory.jsonl"
    bad.write_text('{"epoch": 1\n{"epoch": 2}\n')
    with pytest.raises(ValueError, match="line 1"):
        extract.run_artifacts(experiment, "shift/trajectory.jsonl", outer_folds=[1])


def test_summarize_and_pareto():
    import pandas as pd

    frame = pd.DataFrame({"group": ["a", "a", "b", "b"], "value": [1.0, 3.0, 2.0, 2.0]})
    summary = aggregate.summarize(frame, ["group"], spread="std").set_index("group")
    assert summary.loc["a", "mean"] == pytest.approx(2.0)
    assert summary.loc["b", "spread"] == pytest.approx(0.0)
    assert summary.loc["a", "n"] == 2

    points = pd.DataFrame({"accuracy": [0.9, 0.8, 0.95, 0.7], "parameters": [100, 50, 200, 60]})
    ranks = aggregate.pareto_rank(points, {"accuracy": "max", "parameters": "min"})
    assert ranks.tolist() == [1, 1, 1, 2]
