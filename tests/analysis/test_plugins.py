"""The language of project plots: ``@evaluator``, ``@plot`` and ``@figures``."""

from __future__ import annotations

import os
import shutil
import sys
import time

import pytest

from mlwiz.analysis import evaluations, evaluator, extract, plot, plugins, registry, render
from mlwiz.analysis.progress import Cancelled, silent
from mlwiz.analysis.workspace import Workspace
from mlwiz.ui.analysis_api import AnalysisService

from . import plugin_example  # noqa: F401  (registers its functions)

GAP = {"plot": "tests.gap_bars", "data": {"experiments": ["fixed_mlp", "adaptive_mlp"]}}
CALLS: list[str] = []


@evaluator(by=["layer", "kind"])
def widths(run):
    """Width of every layer"""
    CALLS.append(str(run.ref.path))
    score = run.results["test_main_score"]
    return [{"layer": layer, "kind": kind, "width": score + layer, "weight": None if layer else 1.0}
            for layer in (0, 1, 2) for kind in ("hidden", "readout")]


@pytest.fixture
def results(example_root, tmp_path):
    """A copy of the synthetic results that a test may change, and an empty workspace."""
    root = tmp_path / "results"
    shutil.copytree(example_root, root)
    CALLS.clear()
    return root, Workspace(root, tmp_path / "workspace")


def source(root, name="fixed_mlp"):
    return extract.Source(name, root / name)


def final_runs(root, name="fixed_mlp"):
    return list(extract.iter_runs(source(root, name), extract.FINAL_RUNS))


def change(path):
    """Write the results of a run again, with a new modification time."""
    (results,) = path.glob("run_*_results.dill")
    os.utime(results, ns=(0, results.stat().st_mtime_ns + 10**9))


def finish(service, job):
    deadline = time.monotonic() + 30
    while job["status"] in ("running", "cancelling"):
        assert time.monotonic() < deadline
        time.sleep(0.01)
        job = service.render_job(job["id"])["job"]
    return job


# -- writing a plugin ----------------------------------------------------- #


def test_example_plugin_draws_what_its_evaluator_returned(results):
    root, workspace = results
    result = render.render({"panels": [GAP]}, root=root, workspace=workspace)
    assert list(result.data.columns[:6]) == extract.RUN_KEYS and "gap" in result.data
    ax = result.figure.axes[0]
    assert [round(bar.get_height(), 6) for bar in ax.patches] == [
        round(value, 6) for value in result.data.groupby("source", sort=False)["gap"].mean()
    ]
    assert ax.get_ylabel() == "Training − test score"
    renamed = {**GAP, "options": {"ylabel": "Gap", "color": "black", "ymax": 50}}
    ax = render.render({"panels": [renamed]}, root=root, workspace=workspace).figure.axes[0]
    assert ax.get_ylabel() == "Gap" and ax.get_ylim()[1] == 50
    assert ax.patches[0].get_facecolor()[:3] == (0, 0, 0)


def test_arguments_and_docstring_describe_the_plot():
    info = registry.get("tests.gap_bars", registry.PLOT).describe()
    assert info["title"] == "Generalization gap per experiment"
    assert info["description"].startswith("One bar per experiment")
    assert info["evaluation"] == "tests.gap"
    options = {item["name"]: item for item in info["params"]}
    assert options["color"]["choices"] == ["black", "gray"] and options["color"]["default"] == "gray"
    assert options["width"]["type"] == "float" and options["width"]["default"] == 0.8
    assert "xlabel" in options


def test_mistakes_in_a_plot_are_explained():
    def no_default(ax, data, color): ...

    def taken(ax, data, xlabel=""): ...

    with pytest.raises(TypeError, match="'color' needs a default value"):
        plot(widths)(no_default)
    with pytest.raises(TypeError, match="already has the option 'xlabel'"):
        plot(widths)(taken)
    with pytest.raises(TypeError, match="not an evaluator"):
        plot(taken)
    with pytest.raises(TypeError, match="list of column names"):
        evaluator(by="layer")


@pytest.mark.parametrize("by, value, message", [
    ([], [{"a": 1}, {"a": 2}], "must return a dictionary"),
    ([], {"kind": "x"}, "'kind' is not numeric"),
    (["layer"], [{"layer": 1, "a": 1}, {"layer": 1, "a": 2}], "several rows with the same"),
    (["layer"], [{"a": 1}], r"did not return the column\(s\) \['layer'\]"),
    (["layer"], [{"layer": None, "a": 1}], "cannot have missing values"),
    (["layer"], [{"layer": 1, "source": 1}], "rename the column"),
])
def test_mistakes_in_an_evaluator_are_explained(results, by, value, message):
    root, workspace = results

    @evaluator(by=by)
    def mistaken(run):
        return value

    with pytest.raises(ValueError, match=message):
        evaluations.evaluate("tests.mistaken", [source(root)], workspace)


def test_an_error_in_an_evaluator_says_where_it_happened(results):
    root, workspace = results

    @evaluator
    def broken(run):
        return {"score": run.results["no_such_score"]}

    with pytest.raises(ValueError, match=r"tests.broken failed on .*final_run1: KeyError: 'no_such_score' \(.*test_plugins.py, line"):
        evaluations.evaluate("tests.broken", [source(root)], workspace)


def test_two_modules_cannot_use_one_name():
    def gap(run): ...

    gap.__module__ = "tests.other"
    with pytest.raises(ValueError, match="already registered by tests.analysis.plugin_example"):
        evaluator(gap)


def test_a_plugin_can_be_a_file(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    path = tmp_path / "loose_plots.py"
    path.write_text(
        "from mlwiz.analysis import evaluator, figures\n\n"
        "@evaluator\ndef depth(run):\n    return {'depth': 1}\n\n"
        "@figures\ndef one(experiments):\n    yield {'name': 'One', 'panels': [{'plot': 'heatmap', 'data': {'evaluation': depth}}]}\n"
    )
    assert registry.load_plugins([str(path)]) == [str(path)]
    assert plugins.get_evaluator("loose_plots.depth").title == "Depth"
    document = next(item for item in plugins.shipped_figures([]) if item["name"] == "One")
    assert document["panels"][0]["data"] == {"evaluation": "loose_plots.depth"}
    with pytest.raises(ValueError, match="Is the plugin that registers it loaded"):
        plugins.get_evaluator("loose_plots.other")


# -- evaluating only what is needed ---------------------------------------- #


def test_only_new_runs_are_evaluated_and_changed_ones_on_request(results):
    root, workspace = results
    runs = final_runs(root)
    evaluations.evaluate("tests.widths", [source(root)], workspace)
    assert len(CALLS) == len(runs)
    evaluations.evaluate("tests.widths", [source(root)], workspace)
    assert len(CALLS) == len(runs), "stored rows are reused"

    change(runs[0].path)
    assert evaluations.status("tests.widths", [source(root)], workspace) == ([], True)
    evaluations.evaluate("tests.widths", [source(root)], workspace)
    assert len(CALLS) == len(runs), "changed runs wait for a refresh"
    evaluations.evaluate("tests.widths", [source(root)], workspace, refresh=True)
    assert CALLS[len(runs):] == [str(runs[0].path)]
    assert evaluations.status("tests.widths", [source(root)], workspace) == ([], False)


def test_a_stopped_evaluation_resumes(results):
    root, workspace = results
    runs = final_runs(root)

    def stop_after_two(stage, detail="", completed=0, total=0):
        if completed == 2:
            raise Cancelled

    with pytest.raises(Cancelled):
        evaluations.evaluate("tests.widths", [source(root)], workspace, report=stop_after_two)
    assert len(CALLS) == 2
    steps = []
    evaluations.evaluate("tests.widths", [source(root)], workspace, report=lambda *step: steps.append(step))
    assert len(CALLS) == len(set(CALLS)) == len(runs)
    left = len(runs) - 2
    assert steps[0] == ("Evaluating", f"Width of every layer · fixed_mlp, run 1 of {left}", 0, left)


def test_changed_results_mark_the_plot_out_of_date(results):
    root, workspace = results
    document = {"panels": [GAP]}
    assert not render.render(document, root=root, workspace=workspace).data_info.get("outdated")
    assert render.outdated(document, root, workspace) == []
    change(final_runs(root)[0].path)
    assert render.outdated(document, root, workspace) == [0]
    result = render.render(document, root=root, workspace=workspace)
    assert result.data_info["outdated"] and render.OUTDATED in result.warnings
    assert not render.render(document, root=root, workspace=workspace, refresh=True).data_info.get("outdated")


def test_reloading_one_plot_marks_others_of_the_same_evaluator(results):
    root, workspace = results
    first = {"panels": [{**GAP, "options": {"title": "First"}}]}
    second = {"panels": [{"plot": "distribution", "data": {**GAP["data"], "evaluation": "tests.gap"}, "options": {"quantity": "gap"}}]}
    for document in (first, second):
        render.render(document, root=root, workspace=workspace)
        assert render.outdated(document, root, workspace) == []
    (path,) = final_runs(root)[0].path.glob("run_*_results.dill")
    shutil.copy(next(final_runs(root)[1].path.glob("run_*_results.dill")), path)
    os.utime(path, ns=(0, path.stat().st_mtime_ns + 10**9))
    render.render(first, root=root, workspace=workspace, refresh=True)
    assert render.outdated(first, root, workspace) == []
    assert render.outdated(second, root, workspace) == [0]


def test_runs_without_results_leave_the_other_plots_alone(results):
    root, workspace = results
    for ref in final_runs(root):
        next(ref.path.glob("run_*_results.dill")).unlink()
    empty = {"plot": "tests.gap_bars", "data": {"experiments": ["fixed_mlp"]}, "options": {"title": "Fixed"}}
    full = {"plot": "tests.gap_bars", "data": {"experiments": ["adaptive_mlp"]}}
    result = render.render({"panels": [empty, full]}, root=root, workspace=workspace)
    assert set(result.data.panel) == {2}
    text = result.figure.subfigs[0].texts[0].get_text()
    assert text.startswith("Fixed\n") and "fixed_mlp has no finished runs" in text
    assert any(message.startswith("Plot 1:") for message in result.warnings)


# -- built-in plots of an evaluator ----------------------------------------- #


def test_built_in_plots_show_an_evaluator(results):
    root, workspace = results
    data = {"evaluation": "tests.widths", "experiments": ["fixed_mlp"], "coordinate": "layer", "where": {"kind": "hidden"}}
    heatmap = {"plot": "heatmap", "data": data, "options": {"x_hyperparameter": "layer", "y_hyperparameter": "outer_fold", "quantity": "width"}}
    drawn = render.render({"panels": [heatmap]}, root=root, workspace=workspace)
    assert drawn.figure.axes and not drawn.data.empty

    rows, schema, x, _ = _resolved(root, workspace, data)
    assert x == "layer" and list(schema["coordinates"]) == ["layer"] and list(schema["groups"]) == ["kind"]
    assert set(rows["kind"]) == {"hidden"}
    runs = len(final_runs(root))
    assert len(rows[rows.quantity == "width"]) == 3 * runs
    assert len(rows[rows.quantity == "weight"]) == runs, "missing numbers are left out"


def _resolved(root, workspace, data):
    from mlwiz.analysis import documents, inputs

    parsed = documents.Data.parse(data, root)
    (table,), schema, x, revision = inputs.resolve(parsed.reference, parsed.experiments, workspace)
    return table.frame, schema, x, revision


def test_a_plot_of_one_evaluator_rejects_other_data(results):
    root, workspace = results
    other = {**GAP, "data": {**GAP["data"], "evaluation": "tests.widths"}}
    with pytest.raises(ValueError, match="shows tests.gap, not tests.widths"):
        render.render({"panels": [other]}, root=root, workspace=workspace)


# -- the dashboard ------------------------------------------------------------ #


def test_shipped_figures_are_installed_and_edited_ones_kept(results):
    _, workspace = results
    document = {"name": "Generalization gap", "panels": [GAP]}
    saved = lambda: workspace.get_item("generalization-gap")["document"]  # noqa: E731
    workspace.install(document)
    assert saved() == document
    newer = {**document, "description": "Second version"}
    workspace.install(newer)
    assert saved() == newer, "a figure that nobody edited follows the plugin"
    edited = {**newer, "columns": 1}
    workspace.save_item(edited, "generalization-gap")
    workspace.install({**document, "description": "Third version"})
    assert saved() == edited


def test_dashboard_installs_evaluates_and_reports(results, monkeypatch):
    root, workspace = results
    monkeypatch.setattr(plugins, "_FIGURES", {"tests.overview": plugin_example.overview})
    service = AnalysisService(root, workspace=workspace.folder)
    service.install_figures()
    job = finish(service, service.render_job()["job"])
    assert job["errors"] == [] and job["succeeded"] == job["total"] == 1
    (record,) = service.list_items("generalization-gap")
    assert record["preview"]["image"].startswith("data:image/png;base64,")
    monkeypatch.setattr(evaluations, "_store", lambda *_: pytest.fail("nothing is evaluated again"))
    service = AnalysisService(root, workspace=workspace.folder)
    service.install_figures()
    assert finish(service, service.render_job()["job"])["total"] == 0


def test_choosing_an_evaluator_measures_in_the_background(results):
    root, workspace = results
    service = AnalysisService(root, workspace=workspace.folder)
    assert "tests.widths" in [item["data"].get("evaluation") for item in service.stored_inputs()["inputs"]]
    data = {"evaluation": "tests.widths", "experiments": ["fixed_mlp"]}
    job = finish(service, service.start_render_job({"mode": "measure", "data": data})["job"])
    assert job["status"] == "finished" and len(CALLS) == len(final_runs(root))
    context = service.input_context({"data": data})
    assert list(context["input_schema"]["coordinates"]) == ["layer"]
    assert {"kind", "layer"} <= {item["name"] for item in context["data_filters"]}


def test_cancel_stops_an_evaluation_between_two_runs(results):
    import threading

    root, workspace = results
    entered, resume = threading.Event(), threading.Event()

    @evaluator
    def slow(run):
        entered.set()
        assert resume.wait(10)
        return {"value_of_run": 1}

    service = AnalysisService(root, workspace=workspace.folder)
    data = {"evaluation": "tests.slow", "experiments": ["fixed_mlp"]}
    job = service.start_render_job({"mode": "measure", "data": data})["job"]
    assert entered.wait(10)
    running = service.render_job(job["id"])["job"]
    assert running["progress"]["text"].startswith("Evaluating · Slow · fixed_mlp, run 1 of")
    assert service.cancel_render_job({"id": job["id"]})["job"]["status"] == "cancelling"
    resume.set()
    assert finish(service, running)["status"] == "cancelled"
    assert len(evaluations.read("tests.slow", [source(root)], workspace)) == 1


def test_the_editor_goes_before_an_update_of_the_previews(results):
    root, workspace = results
    service = AnalysisService(root, workspace=workspace.folder)
    jobs = service.jobs
    with jobs._changed:
        bulk = jobs._add("bulk", {"mode": "bulk"})
        editor = jobs._add("editor", {"mode": "editor"})
    import threading

    passed = threading.Event()
    thread = threading.Thread(target=lambda: (jobs._reporter(bulk)("Reading the experiments"), passed.set()))
    jobs._reporter(bulk)("Drawing")  # it holds the lock that the editor needs, so it does not wait
    thread.start()
    assert not passed.wait(0.1)
    jobs._end(editor, "finished")
    assert passed.wait(5)
    thread.join()


def test_reasons_for_missing_data_are_stored_with_it(results, monkeypatch):
    root, workspace = results
    document = {"panels": [{"plot": "curves", "data": {"experiments": ["fixed_mlp"]}, "options": {"quantities": ["absent:quantity", "history:validation_main_score"]}}]}
    first = render.render(document, root=root, workspace=workspace, cache=render.DataCache())
    monkeypatch.setattr(render, "_diagnosis", lambda *_: pytest.fail("the reasons are stored"))
    second = render.render(document, root=root, workspace=workspace, cache=render.DataCache())
    assert second.warnings == first.warnings


def test_silent_reports_nothing(capsys):
    silent("Drawing", "plot 1 of 2", 0, 2)
    assert capsys.readouterr() == ("", "")
