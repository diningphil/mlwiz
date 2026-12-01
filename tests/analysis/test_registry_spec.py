"""Tests for routine registration, parameter validation, specs and workspaces."""

from __future__ import annotations

from pathlib import Path

import pytest

from mlwiz.analysis import registry, spec
from mlwiz.analysis.workspace import Workspace, default_workspace


def test_every_builtin_routine_has_a_valid_example():
    registry.ensure_builtins()
    routines = [routine for routine in registry.routines() if routine.kind != registry.EVALUATOR]
    assert {"trajectory", "scatter", "summary"} <= {routine.name for routine in routines}
    for routine in routines:
        assert routine.example is not None, routine.name
        example = routine.example()
        assert example["routine"] == routine.name
        registry.parse_params(routine.params, example.get("params"))


def test_parse_params_is_strict_and_coerces():
    routine = registry.get("trajectory", registry.PLOT)
    with pytest.raises(ValueError, match="Unknown parameter"):
        registry.parse_params(routine.params, {"evil": 1})
    with pytest.raises(ValueError):
        registry.parse_params(routine.params, {"unit": "fortnight"})
    parsed = registry.parse_params(routine.params, {"ymin": "40", "smoothing": 3.0})
    assert parsed.ymin == 40.0 and parsed.smoothing == 3


def test_schema_marks_draw_stage_axes():
    routine = registry.get("trajectory", registry.PLOT)
    fields = {field["name"]: field for field in registry.schema(routine.params)}
    assert fields["ymin"]["stage"] == "draw" and fields["ymin"]["section"] == "axes"
    assert fields["quantities"]["stage"] == "data"
    data, draw = registry.split_stages(routine.params, {"quantities": ["a:b"], "ymin": 1.0})
    assert "quantities" in data and "ymin" in draw and "ymin" not in data


def test_spec_rejects_unknown_routines_fields_and_escaping_paths(example_root):
    with pytest.raises(ValueError, match="No routine"):
        spec.parse({"routine": "os.system"}, example_root)
    with pytest.raises(ValueError, match="Unknown spec field"):
        spec.parse({"routine": "trajectory", "code": "print(1)"}, example_root)
    with pytest.raises(ValueError, match="outside"):
        spec.parse({"routine": "trajectory", "sources": ["../.."]}, example_root)


def test_data_key_ignores_draw_stage_parameters(example_root):
    base = {"routine": "trajectory", "sources": ["fixed_mlp"], "params": {"quantities": ["width:*"]}}
    moved_axes = {**base, "params": {**base["params"], "ymin": 3.0, "title": "x"}}
    other_data = {**base, "params": {"quantities": ["scores:*"]}}
    key = spec.data_key(spec.parse(base, example_root))
    assert key == spec.data_key(spec.parse(moved_axes, example_root))
    assert key != spec.data_key(spec.parse(other_data, example_root))


def test_relative_sources_normalizes_strings(example_root):
    payload = {"routine": "trajectory", "sources": ["fixed_mlp", {"path": str(example_root / "adaptive_mlp"), "label": "A"}]}
    output = spec.relative_sources(payload, example_root)
    assert output["sources"] == [{"path": "fixed_mlp", "label": "fixed_mlp"}, {"path": "adaptive_mlp", "label": "A"}]


def test_workspace_is_outside_results_and_round_trips(example_root, workspace_home):
    folder = default_workspace(example_root)
    assert Path(folder).resolve().is_relative_to(workspace_home.resolve())
    with pytest.raises(ValueError):
        Workspace(example_root, example_root / "inside")

    workspace = Workspace(example_root)
    first = workspace.save_spec({"routine": "summary", "name": "Main table"})
    second = workspace.save_spec({"routine": "summary", "name": "Main table"})
    assert first["id"] == "main-table" and second["id"] == "main-table-2"
    assert workspace.get_spec("main-table")["spec"]["routine"] == "summary"

    reopened = Workspace(example_root)
    assert {record["id"] for record in reopened.list_specs()} == {"main-table", "main-table-2"}
    reopened.delete_spec("main-table")
    assert [record["id"] for record in reopened.list_specs()] == ["main-table-2"]
