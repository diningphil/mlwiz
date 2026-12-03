"""Interactive grids preserve ordinary editable views and scientific data."""

import copy
import pandas as pd
import pytest
from mlwiz.analysis import documents, render, inputs
from mlwiz.analysis.workspace import Workspace


def test_grid_shared_labels_legend_limits_and_panel_overrides(example_root):
    document = {
        "name": "Comparison",
        "columns": 2,
        "size": [10, 4],
        "data": {"experiments": ["fixed_mlp"]},
        "xlabel": "Common x",
        "ylabel": "Common y",
        "legend": "shared",
        "sharex": True,
        "sharey": True,
        "views": [
            {"plot": "trajectory", "options": {"panel_by": "none", "ymin": 0}},
            {
                "plot": "trajectory",
                "show": {"xlabel": True, "yticklabels": False},
                "options": {"panel_by": "none", "xlabel": "Local x", "ymax": 150},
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
        "data": {"experiments": ["fixed_mlp"]},
        "views": [
            {
                "plot": "trajectory",
                "visible": False,
                "data": {"artifact": "unavailable"},
            },
            {"plot": "scatter"},
        ],
    }
    result = render.render(document, root=example_root)
    assert set(result.data.figure_view) == {2}
    assert not result.figure.subfigs[0].get_visible()
    assert result.figure.subfigs[1].get_visible()
    with pytest.raises(ValueError, match="visible"):
        documents.parse({"views": [{"plot": "scatter", "visible": False}]})


def test_presentation_changes_invalidate_previews_but_not_data(example_root):
    original = {"plot": "scatter", "data": {"experiments": ["fixed_mlp"]}}
    hidden = {**original, "show": {"xlabel": False}}
    assert documents.data_key(
        documents.parse(original, example_root)
    ) == documents.data_key(documents.parse(hidden, example_root))
    assert documents.fingerprint(original, example_root) != documents.fingerprint(
        hidden, example_root
    )


def test_standard_pareto_and_scatter_reuse_configuration_summary_input(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    workspace = Workspace(root, tmp_path / "workspace")
    rows = []
    for config, (size, accuracy) in enumerate([(10, 80), (20, 90), (30, 85)], 1):
        for quantity, value in [
            ("result:validation_capacity", size),
            ("result:validation_accuracy", accuracy),
        ]:
            rows.append(
                dict(
                    source="Dataset",
                    scope="model_selection",
                    outer_fold=1,
                    config=config,
                    inner_fold=1,
                    run=None,
                    dataset="Dataset",
                    is_winner=int(config == 2),
                    quantity=quantity,
                    mean=value,
                    n=5,
                    spread_type="none",
                    spread_value=0,
                )
            )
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
    inputs.import_frame(
        workspace, "selection", pd.DataFrame(rows), schema, {"synthetic": True}
    )
    data = {"artifact": "selection"}
    common = {
        "scope": "model_selection",
        "level": "config",
        "x_quantity": "result:validation_capacity",
        "y_quantity": "result:validation_accuracy",
        "where": {"dataset": "Dataset"},
    }
    pareto = {
        "plot": "pareto_frontier",
        "data": data,
        "options": {
            **common,
            "objectives": [
                "min:result:validation_capacity",
                "max:result:validation_accuracy",
            ],
            "relative": True,
            "connector": "line",
            "frontier_color": "#0072B2",
        },
    }
    result = render.render(pareto, root=root, workspace=workspace)
    assert len(result.data) == 3 and set(result.data.n) == {5}
    assert result.data.pareto_rank.tolist() == [1, 1, 2]
    selected = result.figure.axes[0].collections[-1].get_offsets()
    assert selected.tolist() == [[100, 100]]
    scatter = {"plot": "scatter", "data": data, "options": common}
    points = render.render(scatter, root=root, workspace=workspace)
    assert len(points.data) == 3
    assert sorted(points.data.x) == [10, 20, 30]
    assert set(points.data.n) == {5}


def test_unconfigured_panel_does_not_replace_other_panels_data(example_root):
    document={"columns":2,"views":[
        {"plot":"trajectory","data":{"experiments":["fixed_mlp"]}},
        {"plot":"trajectory","data":{}},
    ]}
    result=render.render(document,root=example_root)
    assert set(result.data.figure_view)=={1}
    assert any("View 2 has no data" in warning for warning in result.warnings)
    assert result.figure.subfigs[1].texts[0].get_text()=="Choose data for this plot"

def test_figure_data_shorthand_creates_independent_view_bindings(example_root):
    document={"data":{"experiments":["fixed_mlp"]},"views":[{"plot":"trajectory"},{"plot":"scatter"}]}
    parsed=documents.parse(document,example_root)
    assert parsed.views[0].data is not parsed.views[1].data
    parsed.views[0].data.experiments.clear()
    assert len(parsed.views[1].data.experiments)==1


def test_coordinate_ticks_follow_each_panels_dataset(tmp_path):
    root=tmp_path/"results";root.mkdir()
    workspace=Workspace(root,tmp_path/"workspace")
    for name, labels in [("datasets",["Moon","Spiral"]),("sizes",["Small","Large"])]:
        frame=pd.DataFrame([dict(source="Model",scope="final_runs",outer_fold=1,run=run,
                                 position=position,quantity="result:score",value=position+run)
                            for run in (1,2) for position in (1,2)])
        schema={"version":1,"kind":"observations","coordinates":{"position":{"type":"number",
                "label":name,"ticks":dict(zip(["1","2"],labels))}},"groups":{},
                "quantities":{"result:score":{"label":"Score"}},"sampling_unit":["source","outer_fold","run"],"replicates":[]}
        inputs.import_frame(workspace,name,frame,schema,{})
    views=[{"plot":"trajectory","data":{"artifact":name,"coordinate":"position"},
            "options":{"quantities":["result:score"],"panel_by":"none","unit":"step"}}
           for name in ("datasets","sizes")]
    result=render.render({"views":views},root=root,workspace=workspace)
    assert [tick.get_text() for tick in result.figure.axes[0].get_xticklabels()]==["Moon","Spiral"]
    assert [tick.get_text() for tick in result.figure.axes[1].get_xticklabels()]==["Small","Large"]
    views[1]["options"]["xticks"]={"1":"Custom"}
    result=render.render({"views":views},root=root,workspace=workspace)
    assert [tick.get_text() for tick in result.figure.axes[1].get_xticklabels()]==["Custom"]
