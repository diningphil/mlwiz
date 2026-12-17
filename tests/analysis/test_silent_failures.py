"""Cases where the harness used to give a wrong or empty output without failing."""

import json

import pytest

from mlwiz.analysis import documents, render
from mlwiz.analysis.cli import plot_main, table_main

SOURCES = [{"label": "Fixed", "path": "fixed_mlp"}, {"label": "Adaptive", "path": "adaptive_mlp"}]
PAIR = ["assessment:test_main_score", "scores:test_main_score"]


def _table(root, **options):
    document = {"table": "summary", "data": {"experiments": SOURCES}, "options": options}
    return render.render(document, root=root).table


# Options of 1.8.1 that differ from today's, as its dashboard saved them.
OLD_SPECS = {
    "trajectory": ({"panel_by": "none", "columns": 3, "sharey": False}, "curves"),
    "endpoint_distribution": ({}, "distribution"),
    "metric_vs_hyperparameter": ({"scope": "model_selection", "hyperparameter": "optimizer.args.lr"}, "sweep"),
    "data_scaling": ({"hyperparameter": "optimizer.args.lr"}, "sweep"),
    "scatter": ({"pareto": "none", "pareto_per_group": False}, "scatter"),
    "pareto_frontier": (
        {"objectives": ["max:scores:validation_main_score", "min:scores:validation_Parameters"],
         "panel_by": "none", "connect": False, "columns": 3},
        "scatter",
    ),
    "compare_experiments": ({"x_values": {}, "series": {}, "show_runs": True}, "distribution"),
}


@pytest.mark.parametrize("routine", OLD_SPECS)
def test_migrate_converts_plot_specs_of_1_8_1(example_root, workspace_home, routine):
    params, name = OLD_SPECS[routine]
    spec = {"version": 1, "kind": "plot", "routine": routine, "name": "Old",
            "sources": SOURCES, "params": params, "style": {"width": "full"}}
    document, _ = documents.migrate(spec)
    assert [panel["plot"] for panel in document["panels"]] == [name]
    assert document["name"] == "Old" and document["style"] == {"width": "full"}
    result = render.render(document, root=example_root)
    assert set(result.data.source) == {"Fixed", "Adaptive"}


def test_migrate_keeps_the_defaults_and_options_of_1_8_1():
    distribution, _ = documents.migrate({"routine": "endpoint_distribution", "sources": ["a"]})
    assert distribution["panels"][0]["options"]["quantity"] == "result:test_main_score"
    frontier, _ = documents.migrate({"routine": "pareto_frontier", "sources": ["a"], "params": {"connect": False}})
    options = frontier["panels"][0]["options"]
    assert options["connector"] == "none" and options["x_quantity"] == ""
    grid, _ = documents.migrate(
        {"routine": "trajectory", "sources": ["a", "b", "c"],
         "params": {"panel_by": "source", "columns": 2, "sharey": True}}
    )
    assert len(grid["panels"]) == 3 and grid["columns"] == 2 and grid["sharey"] is True


@pytest.mark.parametrize("extra", [{"kind": "table"}, {}])
def test_migrate_converts_table_specs_of_1_8_1(extra):
    document, _ = documents.migrate({"routine": "summary", "sources": SOURCES, **extra})
    assert document["table"] == "summary" and document["data"] == {"experiments": SOURCES}
    assert document["options"]["quantities"] == ["result:test_main_score", "derived:parameter_count"]
    size, _ = documents.migrate({"routine": "model_size", "sources": SOURCES, **extra})
    assert size["table"] == "summary" and size["options"]["quantities"] == ["derived:parameter_count"]


def test_migrate_command_reads_saved_specs_and_rejects_unknown_documents(tmp_path, capsys):
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps({"id": "x", "spec": {"routine": "trajectory", "sources": SOURCES}}))
    assert plot_main(["migrate", str(saved), "--root", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["panels"][0]["plot"] == "curves"
    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps({"name": "Not a figure"}))
    assert plot_main(["migrate", str(unknown), "--root", str(tmp_path)]) == 2


def test_summary_keeps_quantities_with_the_same_label_apart(example_root, workspace_home):
    table = _table(example_root, quantities=PAIR)
    assert list(table.columns)[1:] == ["test main score (assessment)", "test main score (scores)"]
    for column, quantity in zip(table.columns[1:], PAIR):
        assert table[column].tolist() == _table(example_root, quantities=[quantity])["test main score"].tolist()
    assert len(set(table.iloc[0, 1:])) == 2

    same = _table(example_root, quantities=PAIR, column_labels=dict.fromkeys(PAIR, "Accuracy"))
    assert list(same.columns)[1:] == ["Accuracy (assessment)", "Accuracy (scores)"]
    runs = ["scores:test_main_score", "scores:validation_main_score"]
    same = _table(example_root, quantities=runs, column_labels=dict.fromkeys(runs, "Accuracy"))
    assert list(same.columns)[1:] == [f"Accuracy ({q})" for q in runs]
    assert len(_table(example_root, quantities=PAIR, transpose=True)) == 2


def test_strict_writes_nothing_when_data_is_missing(example_root, workspace_home, tmp_path, capsys):
    missing, complete = tmp_path / "missing.json", tmp_path / "complete.json"
    for path, quantity in ((missing, "scores:nope"), (complete, "scores:validation_main_score")):
        path.write_text(json.dumps({"panels": [
            {"plot": "curves", "data": {"experiments": ["fixed_mlp"]}, "options": {"quantities": [quantity]}}]}))
    output, data = tmp_path / "figure.svg", tmp_path / "figure.csv"
    common = ["--root", str(example_root), "-o", str(output), "--data", str(data)]
    assert plot_main(["render", str(missing), *common, "--strict"]) == 1
    assert "scores:nope" in capsys.readouterr().err
    assert not output.exists() and not data.exists()
    assert plot_main(["render", str(missing), *common]) == 0 and output.exists()
    assert plot_main(["render", str(complete), *common, "--strict"]) == 0

    table = tmp_path / "table.json"
    table.write_text(json.dumps({"table": "summary", "data": {"experiments": ["fixed_mlp"]},
                                 "options": {"quantities": ["scores:nope"]}}))
    target = tmp_path / "table.md"
    command = [str(table), "--root", str(example_root), "-o", str(target)]
    assert table_main([*command, "--strict"]) == 1 and not target.exists()
    assert table_main(command) == 0 and target.exists()
