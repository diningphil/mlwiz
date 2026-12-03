"""Stored data must use the existing extraction, aggregation and drawing path."""

import copy
import json

import pandas as pd
import pytest

from mlwiz.analysis import (
    aggregate,
    cli,
    input_examples,
    inputs,
    registry,
    render,
    documents as spec,
)
from mlwiz.analysis.workspace import Workspace
from mlwiz.ui.analysis_api import AnalysisService


@pytest.fixture
def stored(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    workspace = Workspace(root, tmp_path / "workspace")
    input_examples.build(root, workspace)
    return root, workspace


@pytest.mark.parametrize("index", range(4))
def test_example_renders_with_builtin(stored, index):
    root, workspace = stored
    template = input_examples.templates()[index]
    result = render.render(template["document"], root=root, workspace=workspace)
    assert not result.data.empty
    if index == 3:
        assert not result.table.empty
    else:
        assert result.figure.axes


def test_sweep_pairs_and_independence_unit(stored):
    root, workspace = stored
    template = input_examples.templates()[0]["document"]
    result = render.render_plot(template, root=root, workspace=workspace)
    assert len(result.data) == 64  # two models, four runs, two methods, four settings
    stats = aggregate.summarize(
        result.data, ["source", "method", "x"], spread="sample_std"
    )
    assert set(stats.n) == {
        4
    }  # pruning seeds are nuisance replicates, not trained runs
    assert stats["spread"].iloc[0] == pytest.approx(
        pd.Series([0.2, 0.4, 0.6, 0.8]).std()
    )
    scatter = copy.deepcopy(input_examples.templates()[1]["document"])
    scatter["options"]["color_by"] = ["hp:method"]
    points = render.render_plot(scatter, root=root, workspace=workspace).data
    assert len(points) == 64
    assert set(points["hp.method"]) == {"soft", "magnitude"}
    assert (
        points[points.source.eq("fixed_mlp")]
        .x.eq(1000 * points[points.source.eq("fixed_mlp")].fraction)
        .all()
    )


def test_stored_summary_is_preserved_and_cannot_be_reaveraged(stored):
    root, workspace = stored
    payload = copy.deepcopy(input_examples.templates()[3]["document"])
    result = render.render_table(payload, root=root, workspace=workspace)
    assert set(result.data.n) == {4}
    assert result.data.value.equals(result.data["mean"])
    assert result.data.stored_spread.equals(result.data.spread_value)
    payload["options"]["spread"] = "sem"
    with pytest.raises(ValueError, match="spread"):
        render.render_table(payload, root=root, workspace=workspace)
    payload["options"]["spread"] = "sample_std"
    payload["options"]["rows_by"] = ["source"]
    with pytest.raises(ValueError, match="cannot be averaged"):
        render.render_table(payload, root=root, workspace=workspace)


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda f, s: s.update(version=2), "version"),
        (lambda f, s: f.__setitem__("value", float("nan")), "finite"),
        (lambda f, s: f.__setitem__("fraction", None), "missing"),
        (lambda f, s: s.update(groups={"fraction": {"type": "number"}}), "distinct"),
        (lambda f, s: s.update(sampling_unit=["run"]), "retain"),
        (lambda f, s: f.__setitem__("scope", "model_selection"), "identifiers"),
    ],
)
def test_schema_rejects_ambiguous_data(change, message):
    frame, schema = input_examples.observations(), copy.deepcopy(input_examples.SCHEMA)
    change(frame, schema)
    with pytest.raises(ValueError, match=message):
        inputs.validate(frame, schema)


def test_duplicate_and_test_leakage_rejected():
    frame, schema = input_examples.observations(), copy.deepcopy(input_examples.SCHEMA)
    with pytest.raises(ValueError, match="Duplicate"):
        inputs.validate(pd.concat([frame, frame.iloc[:1]]), schema)
    frame["scope"], frame["config"], frame["inner_fold"] = "model_selection", 1, 1
    del schema["quantities"]["result:test_accuracy"]["split"]
    with pytest.raises(ValueError, match="Test measurements"):
        inputs.validate(frame, schema)


def test_cli_import_catalog_and_script_roundtrip(tmp_path, monkeypatch):
    root = tmp_path / "results"
    root.mkdir()
    folder = tmp_path / "workspace"
    csv, schema_path = tmp_path / "observations.csv", tmp_path / "schema.json"
    input_examples.observations().to_csv(csv, index=False)
    schema_path.write_text(json.dumps(input_examples.SCHEMA))
    assert (
        cli.plot_main(
            [
                "import-input",
                str(csv),
                "--name",
                "demo.compression",
                "--schema",
                str(schema_path),
                "--root",
                str(root),
                "--workspace",
                str(folder),
            ]
        )
        == 0
    )
    workspace = Workspace(root, folder)
    assert inputs.catalog(workspace)[0]["provenance"]["sha256"]
    payload = input_examples.templates()[1]["document"]
    assert spec.parse(payload, root).data.raw == payload["data"]
    script = spec.python_script(payload, root=root, workspace=folder, fmt="svg")
    monkeypatch.chdir(tmp_path)
    exec(compile(script, "exported.py", "exec"), {"__name__": "__main__"})
    assert (tmp_path / "scatter.svg").stat().st_size
    assert len(pd.read_csv(tmp_path / "scatter_data.csv")) == 64


def test_input_replacement_invalidates_data_cache(stored):
    root, workspace = stored
    payload = input_examples.templates()[1]["document"]
    cache = render.DataCache()
    before = render.render_plot(
        payload, root=root, workspace=workspace, cache=cache
    ).data
    frame = input_examples.observations()
    frame.loc[frame.quantity.eq("result:test_accuracy"), "value"] += 10
    inputs.import_frame(workspace, "demo.compression", frame, input_examples.SCHEMA)
    after = render.render_plot(
        payload, root=root, workspace=workspace, cache=cache
    ).data
    assert (after.y - before.y).eq(10).all()


def test_examples_are_isolated_and_available_in_dashboard(tmp_path):
    root = tmp_path / "real"
    root.mkdir()
    service = AnalysisService(
        root, workspace=tmp_path / "workspace", examples_folder=tmp_path / "synthetic"
    )
    templates = [t for t in service.examples() if t["id"].startswith("inputs:")]
    assert len(templates) == 4
    catalog = service.stored_inputs(True)["inputs"]
    assert len(catalog) == 3
    assert not service.stored_inputs(False)["inputs"]
    payload = templates[0]["document"]
    context = service.input_context({**payload, "examples": True})
    assert "fraction" in context["input_schema"]["coordinates"]
    assert "result:test_accuracy" in context["quantities"]
    result = service.render({"document": payload, "examples": True})
    assert result["rows"] == 64
    assert not list(root.iterdir())


def test_declared_evaluator_output_reuses_shared_input(stored, tmp_path):
    from dataclasses import dataclass

    root, workspace = stored

    @dataclass
    class Params:
        offset: float = 0

    @registry.register_evaluator(
        "test.shared_input",
        params=Params,
        title="Test evaluator",
        description="Synthetic evaluator",
        output_schema=input_examples.SCHEMA,
    )
    def evaluate(ctx, params):
        result = input_examples.observations()
        result = result[result.source.eq("adaptive_mlp")].copy()
        result["value"] += params.offset
        return result

    assert (
        cli.plot_main(
            [
                "evaluate",
                "test.shared_input",
                "--source",
                "adaptive_mlp",
                "--root",
                str(root),
                "--workspace",
                str(workspace.folder),
            ]
        )
        == 0
    )
    payload = copy.deepcopy(input_examples.templates()[2]["document"])
    payload["data"] = {
        "evaluation": "test.shared_input",
        "parameters": {"offset": 0},
        "experiments": ["adaptive_mlp"],
    }
    result = render.render_plot(payload, root=root, workspace=workspace)
    assert len(result.data) == 32


@pytest.mark.parametrize(
    "name,params",
    [
        (
            "endpoint_distribution",
            {"quantity": "result:test_accuracy", "group_by": ["source", "hp:method"]},
        ),
        (
            "metric_vs_hyperparameter",
            {
                "quantity": "result:test_accuracy",
                "hyperparameter": "fraction",
                "group_by": ["source", "hp:method"],
            },
        ),
        (
            "data_scaling",
            {
                "quantity": "result:test_accuracy",
                "hyperparameter": "fraction",
                "group_by": ["source", "hp:method"],
            },
        ),
        (
            "heatmap",
            {
                "quantity": "result:test_accuracy",
                "x_hyperparameter": "fraction",
                "y_hyperparameter": "method",
            },
        ),
        (
            "model_size",
            {
                "quantities": ["result:test_accuracy", "result:test_parameters"],
                "rows_by": ["source", "method", "fraction"],
                "spread": "sample_std",
            },
        ),
    ],
)
def test_other_supported_routines(stored, name, params):
    root, workspace = stored
    kind = registry.get(name).kind
    result = render.render(
        {kind: name, "data": {"artifact": "demo.compression"}, "options": params},
        root=root,
        workspace=workspace,
    )
    assert not result.data.empty


def test_dashboard_job_reuse_tracks_stored_revision(stored, monkeypatch):
    root, workspace = stored
    service = AnalysisService(root, workspace=workspace.folder)
    # Run the job synchronously so reuse checks are deterministic.
    import threading

    class InlineThread:
        def __init__(self, target, args, **kwargs):
            self.target, self.args = target, args

        def start(self):
            self.target(*self.args)

    monkeypatch.setattr(threading, "Thread", InlineThread)
    payload = {"document": input_examples.templates()[1]["document"]}
    first = service.start_render_job(payload)["job"]
    assert first["status"] == "finished"
    assert service.start_render_job(payload)["job"]["id"] == first["id"]
    frame = input_examples.observations()
    frame.loc[frame.quantity.eq("result:test_accuracy"), "value"] += 1
    inputs.import_frame(workspace, "demo.compression", frame, input_examples.SCHEMA)
    second = service.start_render_job(payload)["job"]
    assert second["status"] == "finished"
    assert second["id"] != first["id"]
    assert second["result"]["image"] != first["result"]["image"]


def test_summary_uncertainty_can_be_changed_with_cached_data(stored):
    root, workspace = stored
    cache = render.DataCache()
    payload = copy.deepcopy(input_examples.templates()[3]["document"])
    payload["options"]["spread"] = "none"
    hidden = render.render_table(payload, root=root, workspace=workspace, cache=cache)
    assert "±" not in hidden.table.to_string()
    payload["options"]["spread"] = "sample_std"
    shown = render.render_table(payload, root=root, workspace=workspace, cache=cache)
    assert "±" in shown.table.to_string()
    payload["options"]["spread"] = "sem"
    with pytest.raises(ValueError, match="spread"):
        render.render_table(payload, root=root, workspace=workspace, cache=cache)


def test_data_context_keeps_all_filter_choices_when_a_plot_selects_one_group(stored):
    root,workspace=stored
    service=AnalysisService(root,workspace=workspace.folder)
    data={"artifact":"demo.compression","coordinate":"fraction","where":{"method":"soft"}}
    context=service.input_context({"data":data})
    fields={field["name"]:field for field in context["data_filters"]}
    assert set(fields["method"]["values"])=={"soft","magnitude"}
    assert set(fields["source"]["values"])=={"fixed_mlp","adaptive_mlp"}
    first={"plot":"trajectory","data":data,"options":{"quantities":["result:test_accuracy"],"unit":"step"}}
    second=copy.deepcopy(first);second["data"]["where"]={"method":"magnitude"}
    result=render.render({"views":[first,second]},root=root,workspace=workspace)
    assert set(result.data[result.data.figure_view.eq(1)].method)=={"soft"}
    assert set(result.data[result.data.figure_view.eq(2)].method)=={"magnitude"}
