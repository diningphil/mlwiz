import pytest
from mlwiz.analysis.documents import loads, parse, View, Figure


def test_readable_document_composes_existing_views(example_root):
    document = loads("""
name: Accuracy and capacity
data:
  experiments: [fixed_mlp]
columns: 2
views:
  - plot: trajectory
    options:
      quantities: [scores:validation_main_score]
  - plot: scatter
    options:
      x_quantity: derived:parameter_count
      y_quantity: result:test_main_score
""")
    result = __import__("mlwiz.analysis.render", fromlist=["render"]).render(
        document, root=example_root
    )
    assert len(result.figure.subfigs) == 2
    assert set(result.data.figure_view) == {1, 2}


def test_table_and_stored_data_have_explicit_meaning():
    document = loads("""
table: summary
description: Test accuracy across trained models.
data:
  artifact: compression
  where: {method: soft}
options:
  quantities: [result:test_accuracy]
  spread: sample_std
""")
    compiled = parse(document)
    assert compiled.kind == "table"
    assert compiled.data.reference["where"] == {"method": "soft"}
    assert compiled.description == document["description"]
    assert "routine" not in document


def test_data_override_replaces_shared_input():
    compiled = parse(
        {"plot": "scatter", "data": {"experiments": ["other"]}},
        defaults={"data": {"artifact": "compression"}},
    )
    assert not compiled.data.reference
    assert compiled.data.experiments[0].path.name == "other"


@pytest.mark.parametrize(
    "view",
    [
        {"plot": "scatter", "table": "summary"},
        {"plot": "scatter", "data": {"artifact": "a", "evaluation": "b"}},
        {"plot": "scatter", "unknown": 1},
    ],
)
def test_ambiguous_documents_are_rejected(view):
    with pytest.raises(ValueError):
        parse(view)


def test_yaml_cli_render_and_script(example_root, tmp_path, capsys, monkeypatch):
    from mlwiz.analysis.cli import plot_main

    path = tmp_path / "figure.yaml"
    path.write_text(
        "name: combined\ndata: {experiments: [fixed_mlp]}\nviews:\n  - plot: trajectory\n  - plot: scatter\n"
    )
    output = tmp_path / "combined.svg"
    workspace = tmp_path / "workspace"
    assert (
        plot_main(
            [
                "render",
                str(path),
                "--root",
                str(example_root),
                "--workspace",
                str(workspace),
                "-o",
                str(output),
            ]
        )
        == 0
    )
    assert output.stat().st_size
    capsys.readouterr()
    assert (
        plot_main(
            [
                "script",
                str(path),
                "--root",
                str(example_root),
                "--workspace",
                str(workspace),
                "--format",
                "svg",
            ]
        )
        == 0
    )
    script = capsys.readouterr().out
    monkeypatch.chdir(tmp_path)
    exec(compile(script, "figure.py", "exec"), {"__name__": "__main__"})
    assert (tmp_path / "combined_data.csv").stat().st_size


def test_execution_spec_is_not_a_second_accepted_language():
    with pytest.raises(ValueError, match="Unknown document fields"):
        parse({"kind": "plot", "routine": "trajectory", "sources": [], "params": {}})


def test_native_model_resolves_defaults_without_mutating_the_document():
    import copy
    from mlwiz.analysis import documents, render

    raw = {
        "data": {"experiments": ["experiment"]},
        "style": {"palette": "paultol_muted"},
        "views": [
            {"plot": "trajectory"},
            {
                "plot": "scatter",
                "data": {"artifact": "measurements"},
                "style": {"palette": "okabe_ito"},
            },
        ],
    }
    original = copy.deepcopy(raw)
    figure = parse(raw)
    assert isinstance(figure, Figure)
    assert isinstance(figure.views[0], View)
    assert figure.views[0].data.experiments[0].path.name == "experiment"
    assert not figure.views[1].data.experiments
    assert figure.views[1].data.reference["name"] == "measurements"
    assert figure.views[0].style["palette"] == "paultol_muted"
    assert figure.views[1].style["palette"] == "okabe_ito"
    assert raw == original
    assert documents.parse(figure) is figure
