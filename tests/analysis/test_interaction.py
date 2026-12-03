"""Clicked-object styles work for every plot and stay with the panel that owns them."""

import copy
import xml.etree.ElementTree as ET
import pandas as pd
import pytest
from mlwiz.analysis import documents, interaction, registry, render
from mlwiz.analysis.workspace import Workspace

registry.ensure_builtins()
PLOTS = [routine for routine in registry.routines(registry.PLOT) if routine.template_documents()]
FIXED = {"experiments": ["fixed_mlp"]}


def single(panel):
    return {"panels": [panel]}


@pytest.mark.parametrize("routine", PLOTS, ids=lambda routine: routine.name)
def test_every_plot_exposes_styleable_svg_objects_and_preserves_data(routine, example_root):
    document = routine.template_documents()[0]
    before = render.render(document, root=example_root)
    catalogue = interaction.describe(before.figure)
    svg = render.figure_bytes(before.figure, "svg")
    ids = {node.get("id") for node in ET.fromstring(svg).iter() if node.get("id")}
    selectable = [obj for obj in catalogue if obj["element_id"] in ids]
    assert selectable
    assert len({obj["element_id"] for obj in catalogue}) == len(catalogue)
    obj = next((obj for obj in selectable if obj["kind"] in ("points", "band", "bar", "image")), selectable[0])
    assert obj["panel"] == 0
    edited = copy.deepcopy(document)
    edited["panels"][0].setdefault("objects", {})[obj["key"]] = {"alpha": 0.43}
    after = render.render(edited, root=example_root)
    pd.testing.assert_frame_equal(before.data, after.data)
    changed = next(item for item in interaction.describe(after.figure) if item["key"] == obj["key"])
    assert next(field["value"] for field in changed["properties"] if field["name"] == "alpha") == pytest.approx(0.43)
    key = lambda doc: documents.data_key(documents.views(doc, example_root)[0])
    assert key(document) == key(edited)
    assert documents.fingerprint(document, example_root) != documents.fingerprint(edited, example_root)
    assert render.figure_bytes(after.figure, "png").startswith(b"\x89PNG")
    assert render.figure_bytes(after.figure, "pdf").startswith(b"%PDF")


def test_series_are_named_by_their_legend_label(example_root):
    document = single({"plot": "curves", "data": {"experiments": [
        {"path": "fixed_mlp", "label": "Fixed"}, {"path": "adaptive_mlp", "label": "Adaptive"}]}})
    catalogue = interaction.describe(render.render(document, root=example_root).figure)
    assert {"Fixed", "Adaptive"} <= {obj["series"] for obj in catalogue if obj["kind"] == "line"}
    styled = copy.deepcopy(document)
    styled["panels"][0]["options"] = {"series_styles": {"Fixed": {"color": "#d55e00", "line_width": 3}}}
    figure = render.render(styled, root=example_root).figure
    lines = {line.get_label(): line for line in figure.axes[0].get_lines()}
    assert lines["Fixed"].get_linewidth() == 3
    assert lines["Adaptive"].get_linewidth() != 3


def test_object_ownership_persists_through_save_reopen_and_reorder(example_root, tmp_path):
    document = {
        "name": "Grid",
        "xlabel": "Shared x",
        "size": [9, 4],
        "panels": [
            {"plot": "curves", "data": FIXED, "options": {"title": "First"}},
            {"plot": "scatter", "data": FIXED, "options": {"title": "Second"}},
        ],
    }
    catalogue = interaction.describe(render.render(document, root=example_root).figure)
    title = next(obj for obj in catalogue if obj["panel"] == 1 and obj["key"] == "axes/0/title")
    shared = next(obj for obj in catalogue if obj["panel"] is None and obj["key"] == "figure/xlabel")
    document["panels"][1]["objects"] = {title["key"]: {"text": "Edited title", "fontsize": 18, "color": "#0072B2"}}
    document["objects"] = {shared["key"]: {"text": "Edited shared x", "fontsize": 14}}
    workspace = Workspace(example_root, tmp_path / "workspace")
    record = workspace.save_item(document, "clicked")
    loaded = workspace.get_item(record["id"])["document"]
    restored = render.render(loaded, root=example_root)
    assert restored.figure.axes[0].get_title() == "First"
    assert restored.figure.axes[1].get_title() == "Edited title"
    assert restored.figure.axes[1].title.get_fontsize() == 18
    assert restored.figure._supxlabel.get_text() == "Edited shared x"
    loaded["panels"].reverse()
    assert render.render(loaded, root=example_root).figure.axes[0].get_title() == "Edited title"


def test_hidden_object_remains_in_catalogue_for_restoring(example_root):
    panel = {"plot": "scatter", "data": FIXED}
    before = render.render(single(panel), root=example_root)
    obj = next(item for item in interaction.describe(before.figure) if item["kind"] == "points")
    panel["objects"] = {obj["key"]: {"visible": False}}
    after = render.render(single(panel), root=example_root)
    entry = next(item for item in interaction.describe(after.figure) if item["key"] == obj["key"])
    assert next(field["value"] for field in entry["properties"] if field["name"] == "visible") is False
    ids = {node.get("id") for node in ET.fromstring(render.figure_bytes(after.figure, "svg")).iter()}
    assert entry["element_id"] not in ids
    pd.testing.assert_frame_equal(before.data, after.data)


@pytest.mark.parametrize(
    "style",
    [{"__class__": "x"}, {"alpha": 2}, {"fontsize": float("nan")}, {"visible": "yes"}, {"marker": "__import__"}],
)
def test_object_style_schema_accepts_only_safe_properties(style):
    with pytest.raises(ValueError, match=r"panels\[0\]"):
        documents.parse(single({"plot": "scatter", "objects": {"axes/0/title": style}}))


@pytest.mark.parametrize("kind", ["box", "violin", "strip", "histogram", "bar"])
def test_distribution_variants_have_clickable_objects(kind, example_root):
    result = render.render(single({"plot": "distribution", "data": FIXED, "options": {"kind": kind}}), root=example_root)
    assert interaction.describe(result.figure)
    assert b"mlwiz-" in render.figure_bytes(result.figure, "svg")


def test_empty_object_styles_preserve_existing_preview_identity(example_root):
    document = single({"plot": "scatter", "data": FIXED})
    before = documents.fingerprint(document, example_root)
    assert documents.fingerprint(single({"plot": "scatter", "data": FIXED, "objects": {}}), example_root) == before
    assert "objects" not in documents.identity(document, example_root)["panels"][0]
