import pytest
from mlwiz.analysis.documents import loads, view_spec, render_document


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
    result = render_document(document, root=example_root)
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
    compiled = view_spec(document)
    assert compiled["kind"] == "table"
    assert compiled["input"]["where"] == {"method": "soft"}
    assert compiled["notes"] == document["description"]
    assert "routine" not in document


def test_data_override_replaces_shared_input():
    compiled = view_spec({"plot": "scatter", "data": {"experiments": ["other"]}},
                         {"data": {"artifact": "compression"}})
    assert "input" not in compiled
    assert compiled["sources"] == ["other"]


@pytest.mark.parametrize("view", [
    {"plot": "scatter", "table": "summary"},
    {"plot": "scatter", "data": {"artifact": "a", "evaluation": "b"}},
    {"plot": "scatter", "unknown": 1},
])
def test_ambiguous_documents_are_rejected(view):
    with pytest.raises(ValueError):
        view_spec(view)

def test_yaml_cli_render_and_script(example_root, tmp_path, capsys, monkeypatch):
    from mlwiz.analysis.cli import plot_main
    path = tmp_path / "figure.yaml"
    path.write_text("name: combined\ndata: {experiments: [fixed_mlp]}\nviews:\n  - plot: trajectory\n  - plot: scatter\n")
    output = tmp_path / "combined.svg"
    workspace = tmp_path / "workspace"
    assert plot_main(["render", str(path), "--root", str(example_root), "--workspace", str(workspace), "-o", str(output)]) == 0
    assert output.stat().st_size
    capsys.readouterr()
    assert plot_main(["script", str(path), "--root", str(example_root), "--workspace", str(workspace), "--format", "svg"]) == 0
    script = capsys.readouterr().out
    monkeypatch.chdir(tmp_path)
    exec(compile(script, "figure.py", "exec"), {"__name__": "__main__"})
    assert (tmp_path / "combined_data.csv").stat().st_size
