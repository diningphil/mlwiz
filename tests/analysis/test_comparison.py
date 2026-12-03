"""A table is built from independently selected rows, columns and cell overrides."""

import copy
import json
import shutil

import pandas as pd
import pytest

from mlwiz.analysis import comparison, documents, extract, render, tables
from mlwiz.analysis.workspace import Workspace
from mlwiz.ui.analysis_api import AnalysisService


def metric(name="result:test_main_score", **kwargs):
    return {"kind": "metric", "quantity": name, **kwargs}


def definition(rows, columns, strict=False):
    return {
        "table": "comparison",
        "data": {},
        "options": {"rows": rows, "columns": columns, "strict": strict},
    }


def test_add_rows_columns_and_manual_values_without_an_experiment(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    workspace = Workspace(root, tmp_path / "workspace")
    frame = pd.DataFrame({"Dataset": ["Moon", "Spiral"], "Features": ["2", "4"]})
    document = comparison.from_records(frame)
    document["options"]["rows"].append(
        {
            "id": "new",
            "name": "New dataset",
            "data": {},
            "cells": {"column_2": "12", "note": "Manual description"},
        }
    )
    document["options"]["columns"].append(
        {
            "id": "note",
            "name": "Description",
            "value": {"kind": "text", "text": "Existing dataset"},
        }
    )
    result = render.render(document, root, workspace)
    assert result.table.iloc[2].tolist() == ["New dataset", "12", "Manual description"]
    assert result.table.iloc[0].tolist() == ["Moon", "2", "Existing dataset"]
    assert set(result.data.unit) == {"manual"}
    service = AnalysisService(root, workspace=workspace.folder)
    response = service.render({"document": document})
    assert response["preview"].startswith("data:image/png;base64,")
    workspace.save_item(document, "edited")
    pd.testing.assert_frame_equal(
        render.render(workspace.get_item("edited")["document"], root, workspace).table,
        result.table,
    )


def test_rows_and_columns_choose_independent_sources_and_scopes(example_root, tmp_path):
    rows = [
        {"id": "a", "name": "A", "data": {"experiments": ["fixed_mlp"]}},
        {"id": "b", "name": "B", "data": {"experiments": ["adaptive_mlp"]}},
    ]
    columns = [
        {"id": "name", "name": "Model", "value": {"kind": "row_label"}},
        {"id": "test", "name": "Test", "value": metric(spread="sample_std")},
        {
            "id": "validation",
            "name": "Selection validation",
            "value": metric(
                "result:validation_main_score", scope="model_selection", configs=[1]
            ),
        },
    ]
    document = definition(rows, columns, True)
    result = render.render(document, example_root)
    for position, path in enumerate(("fixed_mlp", "adaptive_mlp")):
        source = extract.Source(path, example_root / path)
        points = extract.endpoint_values(
            source, ["result:test_main_score"], scope="final_runs"
        )
        expected = (
            points.groupby("outer_fold").value.mean()
            if points.outer_fold.nunique() > 1
            else points.value
        )
        row = result.data[
            (result.data.row == rows[position]["id"]) & (result.data.column == "test")
        ].iloc[0]
        assert row.value == pytest.approx(expected.mean())
        assert row.spread == pytest.approx(expected.std(ddof=1))
        assert row.n == len(expected)
    assert set(result.data[result.data.column == "validation"].scope) == {
        "model_selection"
    }
    changed = copy.deepcopy(document)
    changed["options"]["columns"][1]["value"]["data"] = {"experiments": ["fixed_mlp"]}
    fixed = render.render(changed, example_root)
    assert fixed.data[fixed.data.column == "test"].value.nunique() == 1
    assert document["options"]["rows"][1]["data"] == {"experiments": ["adaptive_mlp"]}


def test_hyperparameters_filters_and_cell_override(example_root):
    row = {
        "id": "row",
        "name": "Row",
        "data": {"experiments": ["fixed_mlp"]},
        "scope": "model_selection",
        "configs": [1],
    }
    expected = extract.runs_table(
        extract.Source("fixed_mlp", example_root / "fixed_mlp"),
        scope="model_selection",
        configs=[1],
    )["hp.hidden_units"].iloc[0]
    expected = expected.item() if hasattr(expected, "item") else expected
    columns = [
        {
            "id": "hp",
            "name": "Width",
            "value": {"kind": "hyperparameter", "path": "hidden_units"},
        },
        {
            "id": "value",
            "name": "Validation",
            "value": metric(
                "result:validation_main_score", where={"hidden_units": expected}
            ),
        },
    ]
    document = definition([row], columns, True)
    result = render.render(document, example_root)
    assert result.table.Width.iloc[0] == str(expected)
    selection = json.loads(result.data[result.data.column == "value"].selection.iloc[0])
    assert selection["configs"] == [1] and selection["where"] == {
        "hidden_units": expected
    }
    document["options"]["rows"][0]["cells"] = {"value": "Not reported"}
    changed = render.render(document, example_root)
    assert changed.table.Validation.iloc[0] == "Not reported"
    assert changed.data[changed.data.column == "value"].kind.iloc[0] == "text"




def test_explicit_null_hyperparameters_read_as_none(example_root, tmp_path):
    root = tmp_path / "results"
    shutil.copytree(example_root, root)
    paths = sorted(
        (root / "fixed_mlp" / "MODEL_ASSESSMENT").glob(
            "OUTER_FOLD_*/MODEL_SELECTION/config_*/config_results.json"
        )
    )
    assert paths
    for path in paths:
        payload = json.loads(path.read_text())
        config = int(path.parent.name.split("_")[1])
        payload["config"].pop("prior", None)
        if config in (1, 2):
            payload["config"]["prior"] = None if config == 1 else 10.0
        path.write_text(json.dumps(payload))

    def row(name, configs):
        return {
            "id": name,
            "name": name,
            "data": {"experiments": ["fixed_mlp"]},
            "scope": "model_selection",
            "configs": configs,
        }

    rows = [row("null", [1]), row("set", [2]), row("both", [1, 2]), row("absent", [3])]
    columns = [
        {"id": "prior", "name": "Prior", "value": {"kind": "hyperparameter", "path": "prior"}},
        {
            "id": "mean",
            "name": "Mean prior",
            "value": {"kind": "hyperparameter", "path": "prior", "statistic": "mean"},
        },
    ]
    result = render.render(definition(rows, columns), root)
    assert result.table.Prior.tolist() == ["none", "10.0", "none, 10.0", "Unavailable"]
    assert result.table["Mean prior"].tolist()[:3] == ["none", "10.00", "10.00"]
    error = result.data.set_index(["row", "column"]).error
    assert "not recorded" in error[("absent", "prior")]

def test_test_metrics_are_not_read_for_model_selection(example_root):
    document = definition(
        [{"id": "a", "data": {"experiments": ["fixed_mlp"]}}],
        [{"id": "test", "name": "Test", "value": metric(scope="model_selection")}],
    )
    result = render.render(document, example_root)
    assert result.table.iloc[0, 0] == "Unavailable"
    assert "Test metrics" in result.warnings[0]
    document["options"]["strict"] = True
    with pytest.raises(render.RenderError, match="Test metrics"):
        render.render(document, example_root)


def test_record_fields_and_nested_cache_revision(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    workspace = Workspace(root, tmp_path / "workspace")
    tables.import_records(
        workspace, "records", pd.DataFrame({"Dataset": ["A", "B"], "Value": [10, 20]})
    )
    document = definition(
        [{"id": "a", "data": {"artifact": "records", "where": {"Dataset": "A"}}}],
        [
            {
                "id": "value",
                "name": "Value",
                "value": {"kind": "field", "field": "Value", "statistic": "unique"},
            }
        ],
        True,
    )
    original = copy.deepcopy(document)
    cache = render.DataCache()
    first = render.render(document, root, workspace, cache)
    revision = documents.input_revision(document, root, workspace)
    assert first.table.iloc[0, 0] == "10"
    tables.import_records(
        workspace, "records", pd.DataFrame({"Dataset": ["A", "B"], "Value": [30, 20]})
    )
    second = render.render(document, root, workspace, cache)
    assert second.table.iloc[0, 0] == "30"
    assert documents.input_revision(document, root, workspace) != revision
    assert document == original


def test_missing_metric_does_not_destroy_manual_cells(example_root):
    document = definition(
        [{"id": "row", "name": "A", "data": {}, "cells": {"text": "Manual"}}],
        [
            {"id": "text", "name": "Notes", "value": {"kind": "text"}},
            {"id": "metric", "name": "Accuracy", "value": metric()},
        ],
    )
    result = render.render(document, example_root)
    assert result.table.iloc[0].tolist() == ["Manual", "Unavailable"]
    assert result.data.error.tolist()[0] == ""
    assert result.data.error.tolist()[1]


def test_nested_paths_remain_portable(example_root):
    data = {"experiments": [{"path": str(example_root / "fixed_mlp"), "label": "A"}]}
    document = definition(
        [
            {
                "id": "a",
                "data": data,
                "cells": {"metric": metric(data=copy.deepcopy(data))},
            }
        ],
        [{"id": "metric", "name": "Metric", "value": metric(data=copy.deepcopy(data))}],
    )
    relative = documents.relative_paths(document, example_root)
    assert (
        relative["options"]["rows"][0]["data"]["experiments"][0]["path"] == "fixed_mlp"
    )
    assert (
        relative["options"]["columns"][0]["value"]["data"]["experiments"][0]["path"]
        == "fixed_mlp"
    )
    assert (
        relative["options"]["rows"][0]["cells"]["metric"]["data"]["experiments"][0][
            "path"
        ]
        == "fixed_mlp"
    )
    assert document["options"]["rows"][0]["data"]["experiments"][0]["path"].startswith(
        str(example_root)
    )


@pytest.mark.parametrize(
    "options",
    [
        {"rows": [{"id": "same"}, {"id": "same"}], "columns": []},
        {"rows": [], "columns": [{"id": "a", "value": {"kind": "python"}}]},
        {"rows": [], "columns": [{"id": "a", "value": metric("result:test_*")}]},
        {"rows": [{"id": "row", "cells": {"unknown": "text"}}], "columns": []},
        {"rows": [], "columns": [{"id": "a", "value": metric(scope="invalid")}]},
    ],
)
def test_invalid_definitions_rejected(options):
    with pytest.raises(ValueError):
        documents.parse({"table": "comparison", "options": options})


def test_explicit_render_fetches_updated_native_values(
    example_root, tmp_path, monkeypatch
):
    import time

    service = AnalysisService(example_root, workspace=tmp_path / "workspace")
    document = definition(
        [{"id": "a", "data": {"experiments": ["fixed_mlp"]}}],
        [{"id": "metric", "name": "Score", "value": metric()}],
        True,
    )
    baseline = service.render({"document": document})
    original = extract.endpoint_values

    def updated(*args, **kwargs):
        frame = original(*args, **kwargs).copy()
        frame["value"] += 100
        return frame

    monkeypatch.setattr(extract, "endpoint_values", updated)
    job = service.start_render_job({"document": document, "reuse": False})["job"]
    deadline = time.monotonic() + 10
    while job["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.02)
        job = service.render_job(job["id"])["job"]
    assert job["status"] == "finished", job["errors"]
    assert job["result"]["html"] != baseline["html"]


def test_unavailable_cell_reasons_survive_presentation_cache(example_root):
    document = definition(
        [{"id": "a", "data": {}}],
        [{"id": "metric", "name": "Score", "value": metric()}],
    )
    cache = render.DataCache()
    first = render.render(document, example_root, cache=cache)
    document["presentation"] = {"caption": "Updated"}
    second = render.render(document, example_root, cache=cache)
    assert second.warnings == first.warnings and first.warnings
