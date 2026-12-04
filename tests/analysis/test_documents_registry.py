"""Tests for plot and table registration, option validation, documents and workspaces."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mlwiz.analysis import registry, documents
from mlwiz.analysis.workspace import Workspace, default_workspace


def test_every_builtin_plot_and_table_has_valid_templates(example_root):
    registry.ensure_builtins()
    routines = [routine for routine in registry.routines() if routine.kind != registry.EVALUATOR]
    assert {"curves", "distribution", "sweep", "scatter", "heatmap", "summary"} <= {routine.name for routine in routines}
    for routine in routines:
        for document in routine.template_documents():
            documents.validate(document, example_root)
            item = document if routine.kind == registry.TABLE else document["panels"][0]
            assert item[routine.kind] == routine.name


def test_old_names_point_to_their_replacement():
    for old, new in registry.RENAMED.items():
        with pytest.raises(KeyError, match=f"It is now '{new}'"):
            registry.get(old)


def test_parse_params_is_strict_and_coerces():
    routine = registry.get("curves", registry.PLOT)
    with pytest.raises(ValueError, match="Unknown parameter"):
        registry.parse_params(routine.params, {"evil": 1})
    with pytest.raises(ValueError):
        registry.parse_params(routine.params, {"unit": "fortnight"})
    parsed = registry.parse_params(routine.params, {"ymin": "40", "smoothing": 3.0})
    assert parsed.ymin == 40.0 and parsed.smoothing == 3


def test_schema_marks_draw_stage_axes():
    routine = registry.get("curves", registry.PLOT)
    fields = {field["name"]: field for field in registry.schema(routine.params)}
    assert fields["ymin"]["stage"] == "draw" and fields["ymin"]["section"] == "axes"
    assert fields["quantities"]["stage"] == "data"
    data, draw = registry.split_stages(routine.params, {"quantities": ["a:b"], "ymin": 1.0})
    assert "quantities" in data and "ymin" in draw and "ymin" not in data


def test_documents_reject_unknown_plots_fields_and_escaping_paths(example_root):
    with pytest.raises(ValueError, match=r"panels\[0\]: No plot or table named"):
        documents.parse({"panels": [{"plot": "os.system"}]}, example_root)
    with pytest.raises(ValueError, match="Unknown figure field"):
        documents.parse({"panels": [{"plot": "curves"}], "code": "print(1)"}, example_root)
    with pytest.raises(ValueError, match="outside"):
        documents.parse({"panels": [{"plot": "curves", "data": {"experiments": ["../.."]}}]}, example_root)


def test_data_key_ignores_draw_stage_parameters(example_root):
    base = {"plot": "curves", "data": {"experiments": ["fixed_mlp"]}, "options": {"quantities": ["width:*"]}}
    moved_axes = {**base, "options": {**base["options"], "ymin": 3.0, "title": "x"}}
    other_data = {**base, "options": {"quantities": ["scores:*"]}}
    key = lambda panel: documents.data_key(documents.views({"panels": [panel]}, example_root)[0])
    assert key(base) == key(moved_axes)
    assert key(base) != key(other_data)


def test_relative_paths_normalizes_strings(example_root):
    payload = {"panels": [{"plot": "curves", "data": {"experiments": [
        "fixed_mlp", {"path": str(example_root / "adaptive_mlp"), "label": "A"}]}}]}
    output = documents.relative_paths(payload, example_root)
    assert output["panels"][0]["data"]["experiments"] == [
        {"path": "fixed_mlp", "label": "fixed_mlp"},
        {"path": "adaptive_mlp", "label": "A"},
    ]


def test_workspace_is_outside_results_and_round_trips(example_root, workspace_home):
    folder = default_workspace(example_root)
    assert Path(folder).resolve().is_relative_to(workspace_home.resolve())
    with pytest.raises(ValueError):
        Workspace(example_root, example_root / "inside")

    workspace = Workspace(example_root)
    table = {"table": "summary", "name": "Main table"}
    first = workspace.save_item(table)
    second = workspace.save_item(table)
    assert first["id"] == "main-table" and second["id"] == "main-table-2"
    assert workspace.get_item("main-table")["document"]["table"] == "summary"
    assert workspace.save_item({"panels": [{"plot": "curves"}]})["id"] == "figure"

    reopened = Workspace(example_root)
    assert {record["id"] for record in reopened.list_items()} == {"main-table", "main-table-2", "figure"}
    reopened.delete_item("main-table")
    assert {record["id"] for record in reopened.list_items()} == {"main-table-2", "figure"}


def test_saved_items_in_the_old_format_are_migrated_on_read(example_root, workspace_home):
    workspace = Workspace(example_root)
    workspace.items_folder.mkdir(parents=True, exist_ok=True)
    old = {"plot": "endpoint_distribution", "name": "Old", "data": {"experiments": ["fixed_mlp"]}}
    (workspace.items_folder / "old.json").write_text(json.dumps({"id": "old", "updated": 1, "document": old}))
    record = workspace.get_item("old")
    assert record["document"]["panels"][0]["plot"] == "distribution"
    assert record["previous_document"] == old
    documents.validate(record["document"], example_root)
    stored = json.loads((workspace.items_folder / "old.json").read_text())
    assert stored["document"] == record["document"], "the upgraded document is written back"
