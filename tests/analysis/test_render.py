"""Rendering tests for the built-in plots and tables."""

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
    document=routine.example()
    workspace=None
    if any(item.get("data",{}).get("artifact") for item in document.get("panels",[document])):
        from mlwiz.analysis import input_examples
        from mlwiz.analysis.workspace import Workspace
        workspace=Workspace(example_root,example_root.parent/"input-examples")
        input_examples.build(example_root,workspace)
    result = render.render(document, root=example_root,workspace=workspace)
    if routine.kind == registry.PLOT:
        assert render.figure_bytes(result.figure, "svg").startswith(b"<?xml")
    else:
        assert not result.table.empty
        for fmt in ("markdown", "latex", "html", "csv"):
            assert render.table_text(result.table, fmt)


def test_axis_limits_are_applied(example_root):
    payload = {
        "plot": "curves",
        "data": {"experiments": ["fixed_mlp"]},
        "options": {
            "quantities": ["scores:validation_main_score"],
            "ymin": 40,
            "ymax": 95,
            "xmax": 30,
        },
    }
    result = render.render_plot(payload, root=example_root)
    ax = result.figure.axes[0]
    assert ax.get_ylim() == pytest.approx((40, 95))
    assert ax.get_xlim()[1] == pytest.approx(30)


def test_hyperparameter_filter_and_config_selection(example_root):
    base = {
        "plot": "distribution",
        "data": {"experiments": ["fixed_mlp"]},
        "options": {
            "scope": "model_selection",
            "quantity": "scores:validation_main_score",
        },
    }
    everything = render.render_plot(base, root=example_root).data
    filtered = render.render_plot(
        {**base, "options": {**base["options"], "where": {"hidden_units": 16}}},
        root=example_root,
    ).data
    chosen = render.render_plot(
        {**base, "options": {**base["options"], "configs": [1, 2]}}, root=example_root
    ).data
    assert len(filtered) == len(everything) // 2
    assert set(chosen["config"]) == {1, 2}


def test_summary_pivots_split_labels(example_root):
    payload = {
        "table": "summary",
        "data": {
            "experiments": [
                {"path": "fixed_mlp", "label": "Task / Fixed"},
                {"path": "adaptive_mlp", "label": "Task / Adaptive"},
            ]
        },
        "options": {
            "quantities": ["result:test_main_score"],
            "label_split": " / ",
            "spread_format": "()",
            "highlight": {"result:test_main_score": "max"},
        },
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
    payload = {"panels": [{"plot": "scatter", "data": {"experiments": ["fixed_mlp"]}}]}
    from mlwiz.analysis import documents

    script = documents.python_script(payload, root=example_root)
    monkeypatch.chdir(tmp_path)
    exec(compile(script, "exported.py", "exec"), {"__name__": "__main__"})
    assert (tmp_path / "figure.pdf").stat().st_size > 0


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
    workspace.write_evaluation(
        "demo", key, pd.DataFrame({"value": [1.0]}), {"evaluator": "demo"}
    )
    assert ctx.evaluation("demo", {"split": "test"}, source)["value"].tolist() == [1.0]


def test_colorblind_default_applies_to_automatic_lines_scatter_and_images():
    import numpy as np
    import matplotlib
    from matplotlib.colors import to_hex
    from mlwiz.analysis import documents as spec

    original_cycle = matplotlib.rcParams["axes.prop_cycle"]
    assert spec.STYLE_DEFAULTS["palette"] == "okabe_ito"
    colors = render.palette_colors("okabe_ito")
    figure, ax = render.new_figure(render.Context([]))
    (first,) = ax.plot([0, 1], [0, 1])
    (second,) = ax.plot([0, 1], [1, 0])
    assert [first.get_color(), second.get_color()] == colors[:2]
    assert first.get_linestyle() != second.get_linestyle()
    points = ax.scatter([0], [1])
    assert to_hex(points.get_facecolors()[0]).upper() == colors[0].upper()
    # Registered routines draw inside the renderer's rc context.
    with matplotlib.rc_context(figure._mlwiz_rc):
        assert ax.imshow(np.array([[0, 1], [1, 0]])).get_cmap().name == "cividis"
    assert render.figure_bytes(figure, "png").startswith(b"\x89PNG")
    assert matplotlib.rcParams["axes.prop_cycle"] == original_cycle


@pytest.mark.parametrize(
    "palette", ["okabe_ito", "paultol_muted", "paultol_bright", "paultol_high_contrast"]
)
def test_selected_palette_matches_helpers_and_automatic_axes(palette):
    ctx = render.Context([], style={"palette": palette, "bundle": "plain"})
    colors = render.palette_colors(palette)
    figure, ax = render.new_figure(ctx)
    assert ax.plot([0, 1])[0].get_color() == colors[0]
    styles = render.series_styles(len(colors) + 1, ctx.style)
    assert [style["color"] for style in styles[: len(colors)]] == colors
    first = (styles[0]["marker"], styles[0]["linestyle"])
    repeated = (styles[len(colors)]["marker"], styles[len(colors)]["linestyle"])
    assert first != repeated


def test_okabe_ito_does_not_depend_on_tueplots(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def without_tueplots(name, *args, **kwargs):
        if name.startswith("tueplots"):
            raise ImportError("tueplots not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_tueplots)
    assert render.palette_colors("okabe_ito")[:3] == ["#0072B2", "#E69F00", "#009E73"]
