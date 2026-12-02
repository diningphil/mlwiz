"""Composition must preserve native vector artists and routine data."""

import pytest
from mlwiz.analysis import render
from mlwiz.analysis.figures import render_figure


def test_composition_reuses_views_and_exports_vectors(example_root):
    views = [{"plot": "trajectory"}, {"plot": "scatter"}]
    shared = {"data": {"experiments": ["fixed_mlp"]}}
    result = render_figure(
        {**shared, "views": views, "size": [9, 4]}, root=example_root
    )
    assert len(result.figure.subfigs) == 2
    assert tuple(result.figure.get_size_inches()) == (9, 4)
    for index, view in enumerate(views, 1):
        single = render.render({**shared, **view}, root=example_root)
        actual = result.data[result.data.figure_view.eq(index)]
        assert len(actual) == len(single.data)
        assert len(result.figure.subfigs[index - 1].axes) == len(single.figure.axes)
    svg = render.figure_bytes(result.figure, "svg")
    assert b"<svg" in svg and b"<image" not in svg


def test_composition_validates_before_drawing(example_root):
    with pytest.raises(ValueError, match="columns"):
        render_figure({"views": [{"plot": "scatter"}], "columns": 0}, root=example_root)
    with pytest.raises(ValueError, match="plots"):
        render_figure({"views": [{"table": "summary"}]}, root=example_root)
