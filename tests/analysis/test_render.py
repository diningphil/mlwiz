"""Rendering tests for the built-in routines."""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from mlwiz.analysis import registry, render  # noqa: E402
from mlwiz.analysis.workspace import Workspace  # noqa: E402


def _examples():
    registry.ensure_builtins()
    return [routine for routine in registry.routines() if routine.example is not None]


@pytest.mark.parametrize("routine", _examples(), ids=lambda routine: routine.name)
def test_every_example_renders(routine, example_root):
    result = render.render(routine.example(), root=example_root)
    if routine.kind == registry.PLOT:
        assert render.figure_bytes(result.figure, "svg").startswith(b"<?xml")
    else:
        assert not result.table.empty
        for fmt in ("markdown", "latex", "html", "csv"):
            assert render.table_text(result.table, fmt)


def test_axis_limits_are_applied(example_root):
    payload = {
        "routine": "trajectory",
        "sources": ["fixed_mlp"],
        "params": {"quantities": ["scores:validation_main_score"], "ymin": 40, "ymax": 95, "xmax": 30},
    }
    result = render.render_plot(payload, root=example_root)
    ax = result.figure.axes[0]
    assert ax.get_ylim() == pytest.approx((40, 95))
    assert ax.get_xlim()[1] == pytest.approx(30)


def test_hyperparameter_filter_and_config_selection(example_root):
    base = {"routine": "endpoint_distribution", "sources": ["fixed_mlp"], "params": {"scope": "model_selection", "quantity": "scores:validation_main_score"}}
    everything = render.render_plot(base, root=example_root).data
    filtered = render.render_plot({**base, "params": {**base["params"], "where": {"hidden_units": 16}}}, root=example_root).data
    chosen = render.render_plot({**base, "params": {**base["params"], "configs": [1, 2]}}, root=example_root).data
    assert len(filtered) == len(everything) // 2
    assert set(chosen["config"]) == {1, 2}


def test_summary_pivots_split_labels(example_root):
    payload = {
        "kind": "table",
        "routine": "summary",
        "sources": [{"path": "fixed_mlp", "label": "Task / Fixed"}, {"path": "adaptive_mlp", "label": "Task / Adaptive"}],
        "params": {"quantities": ["result:test_main_score"], "label_split": " / ", "spread_format": "()", "highlight": {"result:test_main_score": "max"}},
    }
    table = render.render_table(payload, root=example_root).table
    assert list(table.columns) == ["", "Fixed", "Adaptive"]
    assert table.loc[0, ""] == "Task" and "(" in table.loc[0, "Fixed"]
    assert table.attrs["bold"] == [(0, "Adaptive")]


def test_latex_table_escapes_and_bolds():
    table = pd.DataFrame({"name_with_underscore": ["a & b"], "acc": ["1.0 ± 0.1"]})
    render.mark_bold(table, [(0, "acc")])
    text = render.table_text(table, "latex", caption="Cap", label="tab:x")
    assert r"name\_with\_underscore" in text and r"a \& b" in text
    assert r"\textbf{1.0 $\pm$ 0.1}" in text and r"\label{tab:x}" in text


def test_exported_script_re_renders(example_root, tmp_path, monkeypatch):
    payload = {"routine": "scatter", "sources": ["fixed_mlp"]}
    script = render.python_script(payload, root=example_root)
    monkeypatch.chdir(tmp_path)
    exec(compile(script, "exported.py", "exec"), {"__name__": "__main__"})
    assert (tmp_path / "scatter.pdf").stat().st_size > 0


def test_documented_plugin_registers_and_renders(example_root):
    registry.load_plugins(["tests.analysis.plugin_example"])
    routine = registry.get("project.generalization_gap", registry.PLOT)
    assert routine.origin == "tests.analysis.plugin_example"
    result = render.render(routine.example(), root=example_root)
    assert list(result.data["source"].unique()) == ["Fixed", "Adaptive"]
    assert routine.tier == registry.SPECIAL and routine.help["how_to"]


def test_missing_evaluation_explains_cli_command(example_root, workspace_home):
    workspace = Workspace(example_root)
    ctx = render.Context(sources=[], root=example_root, workspace=workspace)
    source = render.Source("fixed", example_root / "fixed_mlp")
    with pytest.raises(LookupError, match="mlwiz-plot evaluate demo"):
        ctx.evaluation("demo", {"split": "test"}, source)
    key = render.evaluation_key("demo", {"split": "test"}, source)
    workspace.write_evaluation("demo", key, pd.DataFrame({"value": [1.0]}), {"evaluator": "demo"})
    assert ctx.evaluation("demo", {"split": "test"}, source)["value"].tolist() == [1.0]
