"""A figure draws each panel exactly as the same plot alone, with native vector artists."""

import pytest
from mlwiz.analysis import render
from mlwiz.analysis.figures import render_figure


def test_panels_draw_like_single_plots_and_export_vectors(example_root):
    panels = [
        {"plot": "curves", "data": {"experiments": ["fixed_mlp"]}},
        {"plot": "scatter", "data": {"experiments": ["fixed_mlp", "adaptive_mlp"]}},
    ]
    result = render_figure({"panels": panels, "size": [9, 4]}, root=example_root)
    assert len(result.figure.subfigs) == 2
    assert tuple(result.figure.get_size_inches()) == (9, 4)
    for index, panel in enumerate(panels, 1):
        single = render.render({"panels": [panel]}, root=example_root)
        assert len(result.data[result.data.panel.eq(index)]) == len(single.data)
        assert len(result.figure.subfigs[index - 1].axes) == len(single.figure.axes)
    svg = render.figure_bytes(result.figure, "svg")
    assert b"<svg" in svg and b"<image" not in svg


def test_figures_are_validated_before_drawing(example_root):
    with pytest.raises(ValueError, match="columns"):
        render_figure({"panels": [{"plot": "scatter"}], "columns": 0}, root=example_root)
    with pytest.raises(ValueError, match=r"panels\[0\]"):
        render_figure({"panels": [{"table": "summary"}]}, root=example_root)


def test_warnings_name_their_plot_only_when_there_are_several(example_root):
    empty = {"plot": "curves", "data": {"experiments": ["fixed_mlp"]}, "options": {"quantities": ["missing:*"]}}
    single = render_figure({"panels": [empty]}, root=example_root)
    assert single.warnings and not any(w.startswith("Plot 1:") for w in single.warnings)
    several = render_figure({"panels": [{"plot": "scatter", "data": {"experiments": ["fixed_mlp"]}}, empty]}, root=example_root)
    assert any(w.startswith("Plot 2:") for w in several.warnings)
