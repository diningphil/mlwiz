import copy

import pytest
from mlwiz.analysis import documents
from mlwiz.analysis.documents import loads, parse, View, Figure


def test_a_figure_lists_its_plots_each_with_its_own_data(example_root):
    document = loads("""
name: Accuracy and capacity
columns: 2
panels:
  - plot: curves
    data: {experiments: [fixed_mlp]}
    options:
      quantities: [scores:validation_main_score]
  - plot: scatter
    data: {experiments: [fixed_mlp, adaptive_mlp]}
    options:
      x_quantity: scores:test_Parameters
      y_quantity: scores:test_main_score
""")
    result = __import__("mlwiz.analysis.render", fromlist=["render"]).render(
        document, root=example_root
    )
    assert len(result.figure.subfigs) == 2
    assert set(result.data.panel) == {1, 2}
    assert len(result.panels) == 2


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


@pytest.mark.parametrize(
    "document, message",
    [
        ({"panels": [{"plot": "scatter"}], "table": "summary"}, "Unknown figure field"),
        ({"panels": [{"plot": "scatter", "data": {"artifact": "a", "evaluation": "b"}}]}, r"panels\[0\]"),
        ({"panels": [{"plot": "scatter", "unknown": 1}]}, r"panels\[0\]: Unknown panel field"),
        ({"panels": [{"plot": "scatter", "style": {}}]}, "style"),
        ({"panels": []}, "nonempty"),
        ({"panels": [{"plot": "scatter", "visible": False}]}, "visible"),
    ],
)
def test_invalid_documents_name_the_wrong_field(document, message):
    with pytest.raises(ValueError, match=message):
        parse(document)


def test_option_errors_carry_the_panel_path():
    with pytest.raises(ValueError, match=r"panels\[1\]: .*'nope'"):
        parse({"panels": [{"plot": "scatter"}, {"plot": "curves", "options": {"nope": 1}}]})


def test_old_documents_are_refused_with_a_migration_hint():
    for old in ({"plot": "curves"}, {"views": [{"plot": "curves"}]}):
        with pytest.raises(ValueError, match="old format"):
            parse(old)
    with pytest.raises(ValueError, match="needs 'panels'"):
        parse({"kind": "plot", "routine": "trajectory", "sources": [], "params": {}})


def test_yaml_cli_render_and_script(example_root, tmp_path, capsys, monkeypatch):
    from mlwiz.analysis.cli import plot_main

    path = tmp_path / "figure.yaml"
    path.write_text(
        "name: combined\npanels:\n"
        "  - {plot: curves, data: {experiments: [fixed_mlp]}}\n"
        "  - {plot: scatter, data: {experiments: [fixed_mlp]}}\n"
    )
    output = tmp_path / "combined.svg"
    workspace = tmp_path / "workspace"
    common = ["--root", str(example_root), "--workspace", str(workspace)]
    assert plot_main(["render", str(path), *common, "-o", str(output)]) == 0
    assert output.stat().st_size
    capsys.readouterr()
    assert plot_main(["script", str(path), *common, "--format", "svg"]) == 0
    script = capsys.readouterr().out
    monkeypatch.chdir(tmp_path)
    exec(compile(script, "figure.py", "exec"), {"__name__": "__main__"})
    assert (tmp_path / "combined_data.csv").stat().st_size


def test_parsing_resolves_defaults_without_mutating_the_document():
    raw = {
        "style": {"palette": "paultol_muted"},
        "panels": [
            {"plot": "curves", "data": {"experiments": ["experiment"]}},
            {"plot": "scatter", "data": {"artifact": "measurements"}},
        ],
    }
    original = copy.deepcopy(raw)
    figure = parse(raw)
    assert isinstance(figure, Figure)
    assert isinstance(figure.panels[0], View)
    assert figure.panels[0].data.experiments[0].path.name == "experiment"
    assert not figure.panels[1].data.experiments
    assert figure.panels[1].data.reference["name"] == "measurements"
    assert all(panel.style["palette"] == "paultol_muted" for panel in figure.panels)
    assert raw == original
    assert documents.parse(figure) is figure


def test_migrate_converts_old_plots_figures_and_grids():
    doc, notes = documents.migrate(
        {"plot": "trajectory", "name": "Curves", "style": {"palette": "paultol_muted"},
         "data": {"experiments": ["fixed_mlp"]}, "options": {"quantities": ["scores:validation_main_score"]}}
    )
    assert doc == {
        "name": "Curves",
        "columns": 1,
        "style": {"palette": "paultol_muted"},
        "panels": [{"plot": "curves", "data": {"experiments": ["fixed_mlp"]},
                    "options": {"quantities": ["scores:validation_main_score"]}}],
    }
    figure, _ = documents.migrate(
        {"data": {"experiments": ["a"]}, "views": [{"plot": "trajectory"}, {"plot": "scatter", "data": {"experiments": ["b"]}}]}
    )
    assert [panel["data"] for panel in figure["panels"]] == [{"experiments": ["a"]}, {"experiments": ["b"]}]
    parse(figure)
    split, notes = documents.migrate(
        {"plot": "trajectory", "data": {"experiments": ["fixed_mlp", "adaptive_mlp"]},
         "options": {"panel_by": "source"}}
    )
    assert len(split["panels"]) == 2
    assert split["legend"] == "shared"
    assert any("panel" in note.lower() for note in notes)
    parse(split)
    same, notes = documents.migrate(split)
    assert same == split and notes == []


def test_plot_descriptions_survive_migration_and_do_not_change_previews():
    figure, _ = documents.migrate(
        {"views": [{"plot": "trajectory", "name": "A", "description": "Unit: trained run.",
                    "data": {"experiments": ["a"]}, "options": {"title": "A"}}]}
    )
    panel = figure["panels"][0]
    assert panel["description"] == "Unit: trained run." and "name" not in panel
    assert parse(figure).panels[0].description == "Unit: trained run."
    plain = {"panels": [{key: value for key, value in panel.items() if key != "description"}]}
    assert documents.fingerprint(figure) == documents.fingerprint(plain)
    with pytest.raises(ValueError, match=r"panels\[0\]: description must be text"):
        parse({"panels": [{"plot": "curves", "description": 3}]})


def test_split_panel_makes_one_titled_panel_per_value():
    figure = {"panels": [
        {"plot": "scatter", "data": {"experiments": ["a"]}},
        {"plot": "curves", "data": {"experiments": ["a"]},
         "options": {"quantities": ["width:*"], "group_by": ["source", "quantity"]}},
    ]}
    split = documents.split_panel(figure, 1, "quantity", ["width:width_1", "width:width_2"])
    assert figure["panels"][1]["options"]["quantities"] == ["width:*"]
    assert [panel["plot"] for panel in split["panels"]] == ["scatter", "curves", "curves"]
    titled = split["panels"][1:]
    assert [panel["options"]["quantities"] for panel in titled] == [["width:width_1"], ["width:width_2"]]
    assert all("quantity" not in panel["options"]["group_by"] for panel in titled)
    assert titled[0]["options"]["title"] != titled[1]["options"]["title"]
    assert split["legend"] == "shared" and split["outer_labels"] is True
    assert "sharey" not in split
    by_lr = documents.split_panel(figure, 1, "hp:optimizer.args.lr", [0.001, 0.01])
    assert by_lr["sharey"] is True
    assert [panel["options"]["where"] for panel in by_lr["panels"][1:]] == [
        {"optimizer.args.lr": 0.001}, {"optimizer.args.lr": 0.01}]
    parse(by_lr)
    with pytest.raises(ValueError):
        documents.split_panel(figure, 1, "colour", [1])


def test_schema_describes_the_structure_for_agents():
    schema = documents.schema()
    assert schema["figure"]["keys"] == list(documents.FIGURE_KEYS)
    assert "curves" in schema["panel"]["plot"]
    assert "summary" in schema["table"]["table"]
    assert "hp:<dotted.name>" in schema["split"]["by"]
