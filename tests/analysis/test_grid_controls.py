"""Figure layout (shared labels, legend and axes) and per-panel display choices."""

import copy
import pandas as pd
import pytest
from mlwiz.analysis import documents, render, inputs
from mlwiz.analysis.workspace import Workspace

FIXED = {"experiments": ["fixed_mlp"]}


def test_shared_labels_legend_limits_and_panel_overrides(example_root):
    document = {
        "name": "Comparison",
        "columns": 2,
        "size": [10, 4],
        "xlabel": "Common x",
        "ylabel": "Common y",
        "legend": "shared",
        "sharex": True,
        "sharey": True,
        "panels": [
            {"plot": "curves", "data": FIXED, "options": {"ymin": 0}},
            {
                "plot": "curves",
                "data": FIXED,
                "show": {"xlabel": True, "yticklabels": False},
                "options": {"xlabel": "Local x", "ymax": 150},
            },
        ],
    }
    original = copy.deepcopy(document)
    result = render.render(document, root=example_root)
    first, second = result.figure.axes
    assert first.get_xlabel() == ""
    assert second.get_xlabel() == "Local x"
    assert first.get_ylabel() == second.get_ylabel() == ""
    assert first.get_xlim() == second.get_xlim()
    assert first.get_ylim() == second.get_ylim()
    assert first.get_shared_x_axes().joined(first, second)
    assert len(result.figure.legends) == 1
    assert all(ax.get_legend() is None for ax in result.figure.axes)
    assert result.figure._supxlabel.get_text() == "Common x"
    assert result.figure._supylabel.get_text() == "Common y"
    assert not any(label.get_visible() for label in second.get_yticklabels())
    assert document == original
    assert b"<image" not in render.figure_bytes(result.figure, "svg")


def test_hidden_plot_keeps_its_slot_and_is_not_executed(example_root):
    document = {
        "columns": 2,
        "panels": [
            {"plot": "curves", "visible": False, "data": {"artifact": "unavailable"}},
            {"plot": "scatter", "data": FIXED},
        ],
    }
    result = render.render(document, root=example_root)
    assert set(result.data.panel) == {2}
    assert not result.figure.subfigs[0].get_visible()
    assert result.figure.subfigs[1].get_visible()


def test_display_changes_invalidate_previews_but_not_data(example_root):
    original = {"panels": [{"plot": "scatter", "data": FIXED}]}
    hidden = {"panels": [{"plot": "scatter", "data": FIXED, "show": {"xlabel": False}}]}
    key = lambda document: documents.data_key(documents.views(document, example_root)[0])
    assert key(original) == key(hidden)
    assert documents.fingerprint(original, example_root) != documents.fingerprint(hidden, example_root)
    named = {**original, "name": "A name", "description": "Text"}
    assert documents.fingerprint(original, example_root) == documents.fingerprint(named, example_root)


def test_scatter_frontier_and_points_read_the_same_imported_summary(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    workspace = Workspace(root, tmp_path / "workspace")
    rows = []
    for config, (size, accuracy) in enumerate([(10, 80), (20, 90), (30, 85)], 1):
        for quantity, value in [("result:validation_capacity", size), ("result:validation_accuracy", accuracy)]:
            rows.append(dict(source="Dataset", scope="model_selection", outer_fold=1, config=config, inner_fold=1, run=None,
                             dataset="Dataset", is_winner=int(config == 2), quantity=quantity, mean=value, n=5,
                             spread_type="none", spread_value=0))
    schema = {
        "version": 1,
        "kind": "summary",
        "coordinates": {},
        "groups": {"dataset": {"type": "string"}, "is_winner": {"type": "number"}},
        "quantities": {
            "result:validation_capacity": {"split": "validation", "direction": "min"},
            "result:validation_accuracy": {"split": "validation", "direction": "max"},
        },
        "sampling_unit": ["source", "outer_fold", "config"],
        "replicates": [],
    }
    inputs.import_frame(workspace, "selection", pd.DataFrame(rows), schema, {"synthetic": True})
    data = {"artifact": "selection"}
    common = {
        "scope": "model_selection",
        "level": "config",
        "x_quantity": "result:validation_capacity",
        "y_quantity": "result:validation_accuracy",
        "where": {"dataset": "Dataset"},
    }
    frontier = {"plot": "scatter", "data": data, "options": {
        **common,
        "objectives": ["min:result:validation_capacity", "max:result:validation_accuracy"],
        "relative": True,
        "connector": "line",
    }}
    result = render.render({"panels": [frontier]}, root=root, workspace=workspace)
    assert len(result.data) == 3 and set(result.data.n) == {5}
    assert result.data.pareto_rank.tolist() == [1, 1, 2]
    points = render.render({"panels": [{"plot": "scatter", "data": data, "options": common}]}, root=root, workspace=workspace)
    assert len(points.data) == 3
    assert sorted(points.data.x) == [10, 20, 30]
    assert set(points.data.n) == {5}


def test_a_panel_without_data_does_not_affect_the_others(example_root):
    document = {"columns": 2, "panels": [{"plot": "curves", "data": FIXED}, {"plot": "curves"}]}
    result = render.render(document, root=example_root)
    assert set(result.data.panel) == {1}
    assert "Plot 2: no data chosen yet." in result.warnings
    assert result.figure.subfigs[1].texts[0].get_text() == "Choose data for this plot"


def test_coordinate_ticks_follow_each_panels_dataset(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    workspace = Workspace(root, tmp_path / "workspace")
    for name, labels in [("datasets", ["Moon", "Spiral"]), ("sizes", ["Small", "Large"])]:
        frame = pd.DataFrame([dict(source="Model", scope="final_runs", outer_fold=1, run=run, position=position,
                                   quantity="result:score", value=position + run)
                              for run in (1, 2) for position in (1, 2)])
        schema = {"version": 1, "kind": "observations",
                  "coordinates": {"position": {"type": "number", "label": name, "ticks": dict(zip(["1", "2"], labels))}},
                  "groups": {}, "quantities": {"result:score": {"label": "Score"}},
                  "sampling_unit": ["source", "outer_fold", "run"], "replicates": []}
        inputs.import_frame(workspace, name, frame, schema, {})
    panels = [{"plot": "curves", "data": {"artifact": name, "coordinate": "position"},
               "options": {"quantities": ["result:score"], "unit": "step"}} for name in ("datasets", "sizes")]
    result = render.render({"panels": panels}, root=root, workspace=workspace)
    assert [tick.get_text() for tick in result.figure.axes[0].get_xticklabels()] == ["Moon", "Spiral"]
    assert [tick.get_text() for tick in result.figure.axes[1].get_xticklabels()] == ["Small", "Large"]
    panels[1]["options"]["xticks"] = {"1": "Custom"}
    result = render.render({"panels": panels}, root=root, workspace=workspace)
    assert [tick.get_text() for tick in result.figure.axes[1].get_xticklabels()] == ["Custom"]
