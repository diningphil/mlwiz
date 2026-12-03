"""Table presentation changes appearance while retaining source data."""

import copy
from pathlib import Path
import pandas as pd
import pytest
from mlwiz.analysis import documents, render, tables
from mlwiz.analysis.workspace import Workspace
from mlwiz.ui.analysis_api import AnalysisService


@pytest.fixture
def stored(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    workspace = Workspace(root, tmp_path / "workspace")
    frame = pd.DataFrame(
        {
            "Dataset": ["Moon", "Spiral", "Moon", "Spiral"],
            "Model": ["A", "A", "B", "B"],
            "Accuracy": ["9.0 ± 0.3", "12.0 ± 0.2", "11.0 ± 0.5", "10.0 ± 0.1"],
            "Parameters": [12000, 12000, 8000, 9000],
        }
    )
    tables.import_records(
        workspace, "benchmark", frame, {"title": "Recorded benchmark"}
    )
    return root, workspace, frame


def document(presentation=None):
    return {
        "table": "records",
        "data": {"artifact": "benchmark"},
        "presentation": presentation or {},
    }


def test_reorder_label_filter_numeric_sort_and_format_preserve_source(stored):
    root, workspace, frame = stored
    original = frame.copy(deep=True)
    view = document(
        {
            "columns": ["Model", "Accuracy"],
            "where": {"Dataset": "Moon"},
            "sort": [{"column": "Accuracy", "direction": "descending"}],
            "labels": {"Accuracy": "Validation (%)"},
            "formats": {
                "Accuracy": {"decimals": 1, "highlight": "max", "align": "right"}
            },
        }
    )
    result = render.render(view, root, workspace)
    assert list(result.table.columns) == ["Model", "Validation (%)"]
    assert result.table.Model.tolist() == ["B", "A"]
    assert result.table["Validation (%)"].tolist() == ["11.0 ± 0.5", "9.0 ± 0.3"]
    assert result.table.attrs["bold"] == [(0, "Validation (%)")]
    pd.testing.assert_frame_equal(result.data, original)
    pd.testing.assert_frame_equal(frame, original)
    html = render.table_text(result.table, "html")
    assert "<strong>11.0 ± 0.5</strong>" in html and "text-align:right" in html


def test_pivot_and_transpose_have_no_implicit_aggregation(stored):
    root, workspace, frame = stored
    result = render.render(
        document(
            {"pivot": {"rows": "Dataset", "columns": "Model", "value": "Accuracy"}}
        ),
        root,
        workspace,
    )
    assert list(result.table.columns) == ["Dataset", "A", "B"]
    assert result.table.loc[0, "A"] == "9.0 ± 0.3"
    tables.import_records(
        workspace, "duplicate", pd.concat([frame, frame.iloc[:1]], ignore_index=True)
    )
    with pytest.raises(render.RenderError, match="unique"):
        render.render(
            {
                "table": "records",
                "data": {"artifact": "duplicate"},
                "presentation": {
                    "pivot": {
                        "rows": "Dataset",
                        "columns": "Model",
                        "value": "Accuracy",
                    }
                },
            },
            root,
            workspace,
        )
    table = tables.configure(
        pd.DataFrame({"Name": ["A", "B"], "Score": [2, 1]}), {"transpose": True}
    )
    assert table.iloc[0, 0] == "Name"


def test_sort_formatted_numbers_is_numeric():
    frame = pd.DataFrame({"Value": ["9.0 ± 0.2", "100.0 ± 0.3", "12.0 ± 0.1"]})
    table = tables.configure(frame, {"sort": [{"column": "Value"}]})
    assert table.Value.tolist() == ["9.0 ± 0.2", "12.0 ± 0.1", "100.0 ± 0.3"]


def test_existing_bold_survives_sort_hide_and_rename():
    frame = pd.DataFrame({"Method": ["A", "B"], "Score": [2, 1]})
    render.mark_bold(frame, [(0, "Score")])
    result = tables.configure(
        frame,
        {
            "sort": [{"column": "Score"}],
            "columns": ["Score"],
            "labels": {"Score": "Accuracy"},
        },
    )
    assert result.attrs["bold"] == [(1, "Accuracy")]


@pytest.mark.parametrize(
    "presentation",
    [
        {"font_size": 100},
        {"formats": {"x": {"align": "javascript:evil"}}},
        {"sort": "x"},
        {"formats": {"x": {"decimals": -1}}},
        {"pivot": {"rows": "x"}},
        {"columns": ["x", "x"]},
        {"unknown": "x"},
        {"labels": {"x": 2}},
    ],
)
def test_invalid_presentation_rejected(presentation):
    with pytest.raises(ValueError):
        tables.validate(presentation)


def test_record_strings_are_not_inferred_or_dropped(tmp_path):
    workspace = Workspace(tmp_path / "results", tmp_path / "workspace")
    frame = pd.DataFrame({"Text": ["NA", "0012", "--", ""], "Value": [1, 2, 3, 4]})
    tables.import_records(workspace, "strings", frame)
    result, _, _ = tables.load_records(
        workspace, {"kind": "artifact", "name": "strings"}
    )
    pd.testing.assert_frame_equal(result, frame)


def test_preview_exports_identity_and_input_revision(stored):
    root, workspace, frame = stored
    service = AnalysisService(root, workspace=workspace.folder)
    view = document(
        {
            "caption": "<script>alert(1)</script>",
            "formats": {"Parameters": {"style": "thousands", "decimals": 1}},
        }
    )
    workspace.save_item(view, "benchmark")
    result = service.render({"document": view})
    assert result["preview"].startswith("data:image/png;base64,")
    assert workspace.get_preview(view)["image"] == result["preview"]
    assert len(result["columns"]) == 4
    assert "<script>" not in result["html"]
    assert "&lt;script&gt;" in result["html"]
    for fmt, signature in [("png", b"\x89PNG"), ("svg", b"<?xml"), ("pdf", b"%PDF")]:
        body, _, _ = service.download({"document": view, "format": fmt})
        assert body.startswith(signature)
    changed = document({"columns": ["Accuracy"]})
    assert documents.data_key(documents.parse(view, root)) == documents.data_key(
        documents.parse(changed, root)
    )
    assert documents.fingerprint(view, root) != documents.fingerprint(changed, root)
    revision = documents.input_revision(view, root, workspace)
    tables.import_records(workspace, "benchmark", frame.iloc[:2])
    assert documents.input_revision(view, root, workspace) != revision


def test_records_context_offers_columns_and_filters(stored):
    root, workspace, _ = stored
    service = AnalysisService(root, workspace=workspace.folder)
    context = service.input_context(
        {"data": {"artifact": "benchmark", "where": {"Dataset": "Moon"}}}
    )
    assert context["defaults"]["table_columns"] == [
        "Dataset",
        "Model",
        "Accuracy",
        "Parameters",
    ]
    assert next(item for item in context["data_filters"] if item["name"] == "Dataset")[
        "values"
    ] == ["Moon", "Spiral"]
