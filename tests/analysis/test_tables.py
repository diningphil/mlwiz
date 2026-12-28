"""Table presentation changes appearance while retaining source data."""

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


@pytest.mark.parametrize("index", [[0, 1, 2], [5, 6, 7], [1, 0, 2]])
def test_pivot_keeps_bold_cells_whatever_the_index(index):
    source = pd.DataFrame(
        {"Data": ["a", "a", "b"], "Model": ["M", "N", "M"], "Score": [1, 2, 3]},
        index=index,
    )
    render.mark_bold(source, [(1, "Score")])
    pivot = {"rows": "Data", "columns": "Model", "value": "Score"}
    table = tables.configure(source, {"pivot": pivot})
    assert table.attrs["bold"] == [(0, "N")]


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
    raw,_,_=service.download({"document":view,"format":"csv"})
    shown,_,_=service.download({"document":view,"format":"csv","data":False})
    assert b"12000" in raw and b"12.0k" in shown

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


def test_filtered_table_keeps_alternative_column_values_and_pivot_filters(stored):
    root, workspace, _ = stored
    result = render.render(document({"where": {"Dataset": "Moon"}}), root, workspace)
    assert next(
        item
        for item in result.table.attrs["config_columns"]
        if item["name"] == "Dataset"
    )["values"] == ["Moon", "Spiral"]
    result = render.render(
        document(
            {
                "pivot": {"rows": "Dataset", "columns": "Model", "value": "Accuracy"},
                "where": {"A": "9.0 ± 0.3"},
            }
        ),
        root,
        workspace,
    )
    assert result.table.Dataset.tolist() == ["Moon"]


def test_records_preserve_nulls_empty_strings_and_boolean_types(tmp_path):
    workspace = Workspace(tmp_path / "results", tmp_path / "workspace")
    frame = pd.DataFrame(
        {
            "Text": [None, "", "NA"],
            "Number": [1.0, float("nan"), 3.0],
            "Flag": [True, False, True],
        }
    )
    tables.import_records(workspace, "missing", frame)
    actual, _, _ = tables.load_records(
        workspace, {"kind": "artifact", "name": "missing"}
    )
    pd.testing.assert_frame_equal(actual, frame)


def test_common_importer_accepts_a_typed_records_schema(tmp_path):
    from mlwiz.analysis import inputs

    workspace = Workspace(tmp_path / "results", tmp_path / "workspace")
    path = tmp_path / "records.csv"
    path.write_text("ID,Score\n0012,12.5\nNA,9.5\n")
    schema = {
        "version": 1,
        "kind": "records",
        "columns": {"ID": {"type": "string"}, "Score": {"type": "number"}},
    }
    inputs.import_frame(workspace, "records", inputs.read_csv(path, schema), schema)
    frame, _, _ = tables.load_records(
        workspace, {"kind": "artifact", "name": "records"}
    )
    assert frame.ID.tolist() == ["0012", "NA"]
    assert frame.Score.tolist() == [12.5, 9.5]


def test_empty_table_preview_and_wrapped_rows_render_without_overlapping():
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    empty = tables.configure(
        pd.DataFrame({"Name": ["A"], "Value": [1]}), {"search": "absent"}
    )
    figure = tables.figure(empty)
    assert figure.axes[0].texts[0].get_text() == "No matching rows"
    frame = pd.DataFrame(
        {
            "Name": ["A"],
            "Description": [
                "A lengthy explanation of the measurement protocol and the independent observations included in this comparison."
            ],
        }
    )
    figure = tables.figure(tables.configure(frame))
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    for cell in figure.axes[0].tables[0].get_celld().values():
        assert (
            cell.get_text().get_window_extent(renderer).height
            <= cell.get_window_extent(renderer).height
        )
