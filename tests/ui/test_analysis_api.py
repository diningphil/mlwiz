"""HTTP tests for the dashboard's /api/analysis endpoints."""

from __future__ import annotations

import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

pytest.importorskip("matplotlib")

from mlwiz.analysis.examples import build_example_results  # noqa: E402
from mlwiz.ui.dashboard import create_server  # noqa: E402


@pytest.fixture
def server(tmp_path):
    root = build_example_results(tmp_path / "results")
    instance = create_server(root, port=0, workspace=tmp_path / "workspace")
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{instance.server_address[1]}", tmp_path
    finally:
        instance.shutdown()
        instance.server_close()


def _get(url):
    with urlopen(url, timeout=30) as response:
        return json.loads(response.read())


def _post(url, payload, raw=False):
    request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=60) as response:
        body = response.read()
        return (body, response.headers.get("Content-Type")) if raw else json.loads(body)


def _error(url, payload):
    with pytest.raises(HTTPError) as error:
        _post(url, payload)
    assert error.value.code == 400
    return json.loads(error.value.read())["error"]


def test_registry_experiments_and_context(server):
    base, _ = server
    names = {routine["name"] for routine in _get(f"{base}/api/analysis/registry")["routines"]}
    assert {"trajectory", "scatter", "summary", "significance"} <= names
    experiments = [item["path"] for item in _get(f"{base}/api/analysis/experiments")["experiments"]]
    assert "fixed_mlp" in experiments
    context = _get(f"{base}/api/analysis/context?source=fixed_mlp&scope=model_selection")
    assert "width:total_width" in context["quantities"]
    assert "hidden_units" in json.dumps(context["hyperparameters"])


def test_render_plot_and_table(server):
    base, _ = server
    plot = _post(f"{base}/api/analysis/render", {"spec": {"routine": "trajectory", "sources": ["fixed_mlp"], "params": {"ymin": 40}}})
    assert plot["kind"] == "plot" and plot["image"].startswith("<?xml")
    table = _post(f"{base}/api/analysis/render", {"spec": {"routine": "summary", "kind": "table", "sources": ["fixed_mlp", "adaptive_mlp"]}})
    assert table["kind"] == "table" and "<table" in table["html"]


def test_render_rejects_unsafe_requests(server):
    base, _ = server
    url = f"{base}/api/analysis/render"
    assert "No routine" in _error(url, {"spec": {"routine": "os.system"}})
    assert "Unknown parameter" in _error(url, {"spec": {"routine": "trajectory", "sources": ["fixed_mlp"], "params": {"evil": 1}}})
    assert "outside" in _error(url, {"spec": {"routine": "trajectory", "sources": ["../../.."]}})


def test_render_explains_what_is_missing(server):
    base, _ = server
    url = f"{base}/api/analysis/render"
    empty = _post(url, {"spec": {"routine": "trajectory", "sources": ["fixed_mlp"], "params": {"quantities": ["scores:validation_main_scor"]}}})
    assert empty["rows"] == 0
    assert any("Did you mean 'scores:validation_main_score'" in warning for warning in empty["warnings"])

    with pytest.raises(HTTPError) as error:
        _post(url, {"spec": {"routine": "pareto_frontier", "sources": ["fixed_mlp"], "params": {"objectives": ["max:result:test_main_score", "min:derived:parameter_count"]}}})
    payload = json.loads(error.value.read())
    assert "test data" in payload["error"] and isinstance(payload["details"], list)


def test_specs_persist_in_workspace_not_results(server):
    base, tmp_path = server
    record = _post(f"{base}/api/analysis/specs", {"spec": {"routine": "scatter", "name": "Accuracy vs size", "sources": ["fixed_mlp"]}})
    assert record["id"] == "accuracy-vs-size"
    assert (tmp_path / "workspace" / "specs" / "accuracy-vs-size.json").is_file()
    assert not list((tmp_path / "results").rglob("accuracy-vs-size*"))
    assert [item["id"] for item in _get(f"{base}/api/analysis/specs")["specs"]] == ["accuracy-vs-size"]
    _post(f"{base}/api/analysis/specs/delete", {"id": "accuracy-vs-size"})
    assert _get(f"{base}/api/analysis/specs")["specs"] == []


def test_downloads_and_examples(server):
    base, _ = server
    body, content_type = _post(f"{base}/api/analysis/download", {"spec": {"routine": "scatter", "sources": ["fixed_mlp"]}, "format": "pdf"}, raw=True)
    assert content_type == "application/pdf" and body.startswith(b"%PDF")
    script, _ = _post(f"{base}/api/analysis/download", {"spec": {"routine": "scatter", "sources": ["fixed_mlp"]}, "format": "script"}, raw=True)
    assert b"render.render_plot" in script
    examples = _get(f"{base}/api/analysis/examples")["examples"]
    from mlwiz.analysis.documents import execution_specs
    assert examples and all(
        execution_specs(example["spec"])[0]["routine"] == example["routine"]
        for example in examples
    )
    preview = _post(f"{base}/api/analysis/render", {"spec": examples[0]["spec"], "examples": True, "format": "png"})
    assert preview["image"].startswith("data:image/png;base64,")


def test_saved_plot_preview_follows_successful_render(server, monkeypatch):
    from mlwiz.ui.analysis_api import AnalysisService
    from mlwiz.analysis import render

    base, tmp_path = server
    spec = {"routine": "trajectory", "name": "Rendered plot", "sources": ["fixed_mlp"]}
    record = _post(f"{base}/api/analysis/specs", {"spec": spec})
    assert _get(f"{base}/api/analysis/specs")["specs"][0]["preview"] is None

    _post(f"{base}/api/analysis/render", {"spec": record["spec"]})
    saved = _get(f"{base}/api/analysis/specs")["specs"][0]
    assert saved["preview"]["image"].startswith("data:image/png;base64,")
    assert saved["preview"]["rendered"] > 0
    assert not list((tmp_path / "results").rglob("previews"))

    # Listing after a restart reads the previous image; it never re-renders.
    service = AnalysisService(tmp_path / "results", workspace=tmp_path / "workspace")
    def unexpected_render(*args, **kwargs):
        pytest.fail("Listing saved plots must not render them")
    monkeypatch.setattr(render, "render_plot", unexpected_render)
    assert service.list_specs()[0]["preview"] == saved["preview"]

    edited = dict(record["spec"], params={"ymin": 50})
    _post(f"{base}/api/analysis/specs", {"id": record["id"], "spec": edited})
    assert _get(f"{base}/api/analysis/specs")["specs"][0]["preview"] is None


def test_render_before_save_can_supply_saved_preview(server):
    base, _ = server
    spec = {"routine": "trajectory", "name": "Render then save", "sources": ["fixed_mlp"]}
    _post(f"{base}/api/analysis/render", {"spec": spec, "format": "png"})
    _post(f"{base}/api/analysis/specs", {"spec": spec})
    assert _get(f"{base}/api/analysis/specs")["specs"][0]["preview"]["image"].startswith("data:image/png;base64,")


def test_empty_render_does_not_create_preview(server):
    base, _ = server
    spec = {"routine": "trajectory", "name": "No data", "sources": ["fixed_mlp"],
            "params": {"quantities": ["absent:quantity"]}}
    _post(f"{base}/api/analysis/render", {"spec": spec})
    _post(f"{base}/api/analysis/specs", {"spec": spec})
    assert _get(f"{base}/api/analysis/specs")["specs"][0]["preview"] is None


def test_editor_render_jobs_reconnect_and_reuse_results(server):
    import time
    base, _ = server
    spec = {"routine": "trajectory", "name": "Persistent editor", "sources": ["fixed_mlp"]}
    job = _post(f"{base}/api/analysis/jobs/start", {"mode": "editor", "spec": spec})["job"]
    deadline = time.monotonic() + 15
    while job["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.02)
        job = _get(f"{base}/api/analysis/jobs?id={job['id']}")["job"]
    assert job["status"] == "finished"
    assert job["result"]["image"].startswith("data:image/png;base64,")
    resumed = _post(f"{base}/api/analysis/jobs/start", {"mode": "editor", "spec": spec})["job"]
    assert resumed["id"] == job["id"]
    assert resumed["result"] == job["result"]


def test_server_owned_bulk_queue_survives_clients_and_cancels(tmp_path, monkeypatch):
    import threading
    import time
    from mlwiz.ui.analysis_api import AnalysisService
    service = AnalysisService(build_example_results(tmp_path / "results"), workspace=tmp_path / "workspace")
    for name in ("A", "B"):
        service.save_spec({"spec": {"routine": "trajectory", "name": name, "sources": ["fixed_mlp"]}})
    entered, finish = threading.Event(), threading.Event()
    calls = []
    def slow_render(payload):
        calls.append(payload["spec"]["name"])
        entered.set()
        assert finish.wait(5)
        return {"kind": "plot", "rows": 1, "image": "data:image/png;base64,abc"}
    monkeypatch.setattr(service, "render", slow_render)
    job = service.start_render_job({"mode": "bulk"})["job"]
    try:
        assert entered.wait(5)
        assert service.render_job(mode="bulk")["job"]["id"] == job["id"]
        assert service.start_render_job({"mode": "bulk"})["job"]["id"] == job["id"]
        service.cancel_render_job({"id": job["id"]})
    finally:
        finish.set()
    deadline = time.monotonic() + 5
    while service.render_job(job["id"])["job"]["status"] == "cancelling":
        assert time.monotonic() < deadline
        time.sleep(0.01)
    done = service.render_job(job["id"])["job"]
    assert done["status"] == "cancelled" and done["completed"] == 1
    assert len(calls) == 1
    assert done["last_preview"]["image"].startswith("data:image/png")


def test_saved_sparse_recipe_finds_editor_preview_with_expanded_defaults(server):
    from mlwiz.analysis import spec as spec_module
    from mlwiz.analysis.workspace import Workspace
    base, tmp_path = server
    root = tmp_path / "results"
    workspace = Workspace(root, tmp_path / "workspace")
    recipe = {"version": 1, "kind": "plot", "routine": "trajectory", "name": "Imported recipe",
              "sources": ["fixed_mlp"], "params": {}, "style": {"bundle": "iclr2024"},
              "notes": "Recipe metadata not sent by the editor"}
    workspace.save_spec(recipe, "imported")
    editor = dict(recipe)
    editor.pop("notes")
    editor["sources"] = [{"path": "fixed_mlp", "label": ""}]
    expanded = spec_module.parse(editor, root).raw
    _post(f"{base}/api/analysis/render", {"spec": expanded})
    saved = _get(f"{base}/api/analysis/specs")["specs"][0]
    assert saved["preview"]["image"].startswith("data:image/png;base64,")
    # Real appearance changes must still invalidate the preview.
    changed = dict(recipe, params={"ymin": 42})
    workspace.save_spec(changed, "imported")
    assert _get(f"{base}/api/analysis/specs")["specs"][0]["preview"] is None


def test_missing_only_queue_skips_existing_previews_and_tables(server):
    import time
    from mlwiz.analysis.workspace import Workspace
    base, tmp_path = server
    workspace = Workspace(tmp_path / "results", tmp_path / "workspace")
    ready = {"routine": "trajectory", "name": "Already rendered", "sources": ["fixed_mlp"], "params": {"ymin": 40}}
    missing = dict(ready, name="Missing", params={"ymin": 50})
    workspace.save_spec(ready, "ready")
    workspace.save_spec(missing, "missing")
    workspace.save_spec({"routine": "summary", "kind": "table", "name": "Table", "sources": ["fixed_mlp"]}, "table")
    _post(f"{base}/api/analysis/render", {"spec": ready})
    job = _post(f"{base}/api/analysis/jobs/start", {"mode": "bulk", "missing_only": True})["job"]
    assert job["total"] == 1
    assert [s["name"] for s in job["specs"]] == ["Missing"]
    deadline = time.monotonic() + 15
    while job["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.02)
        job = _get(f"{base}/api/analysis/jobs?id={job['id']}")["job"]
    assert job["succeeded"] == 1
    again = _post(f"{base}/api/analysis/jobs/start", {"mode": "bulk", "missing_only": True})["job"]
    assert again["total"] == 0


def test_cancelled_queue_can_resume_only_unrendered_plots(tmp_path, monkeypatch):
    import threading
    import time
    from mlwiz.ui.analysis_api import AnalysisService
    service = AnalysisService(build_example_results(tmp_path / "results"), workspace=tmp_path / "workspace")
    for number in (40, 50):
        service.workspace.save_spec({"routine": "trajectory", "name": str(number), "sources": ["fixed_mlp"],
                                     "params": {"ymin": number}}, str(number))
    entered, finish = threading.Event(), threading.Event()
    calls = []
    def slow_render(payload):
        calls.append(payload["spec"]["name"])
        entered.set()
        assert finish.wait(5)
        image = "data:image/png;base64,abc"
        service.workspace.save_preview(payload["spec"], image)
        return {"kind": "plot", "rows": 1, "image": image}
    monkeypatch.setattr(service, "render", slow_render)
    job = service.start_render_job({"mode": "bulk"})["job"]
    try:
        assert entered.wait(5)
        service.cancel_render_job({"id": job["id"]})
    finally:
        finish.set()
    deadline = time.monotonic() + 5
    while service.render_job(job["id"])["job"]["status"] == "cancelling":
        assert time.monotonic() < deadline
        time.sleep(0.01)
    first = calls[0]
    resumed = service.start_render_job({"mode": "bulk", "missing_only": True})["job"]
    assert resumed["total"] == 1
    assert resumed["specs"][0]["name"] != first
    deadline = time.monotonic() + 5
    while service.render_job(resumed["id"])["job"]["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert len(calls) == 2 and len(set(calls)) == 2


def test_legacy_editor_preview_is_recovered_for_imported_recipe(server):
    from mlwiz.analysis import spec as spec_module
    from mlwiz.analysis.workspace import Workspace
    base, tmp_path = server
    root = tmp_path / "results"
    workspace = Workspace(root, tmp_path / "workspace")
    recipe = {"routine": "trajectory", "name": "Legacy", "sources": ["fixed_mlp"],
              "notes": "Original metadata", "style": {"bundle": "iclr2024"}}
    workspace.save_spec(recipe, "legacy")
    editor = dict(recipe)
    editor.pop("notes")
    editor["sources"] = [{"path": "fixed_mlp", "label": ""}]
    expanded = spec_module.parse(editor, root).raw
    old_path = workspace._preview_path(expanded, canonical=False)
    old_path.parent.mkdir(exist_ok=True)
    old_path.write_text(json.dumps({"image": "data:image/png;base64,abc", "rendered": 123}))
    preview = _get(f"{base}/api/analysis/specs")["specs"][0]["preview"]
    assert preview["image"] == "data:image/png;base64,abc"
    assert preview["rendered"] == 123
    assert workspace._preview_path(recipe).is_file()

def test_stored_input_http_catalog_context_and_examples(server):
    base, _ = server
    catalog = _get(f"{base}/api/analysis/inputs?examples=1")["inputs"]
    assert len(catalog) == 3
    assert _get(f"{base}/api/analysis/inputs")["inputs"] == []
    examples = _get(f"{base}/api/analysis/examples")["examples"]
    item = next(item for item in examples if item["id"] == "inputs:sweep")
    context = _post(f"{base}/api/analysis/input-context", {**item["spec"], "examples": True})
    assert "fraction" in context["input_schema"]["coordinates"]
    result = _get(f"{base}/api/analysis/thumbnail?id=inputs:sweep")
    assert result["rows"] == 64
    assert result["image"].startswith("data:image/png;base64,")

def test_composed_document_save_render_and_download(server):
    base, _ = server
    document = {"name": "Combined comparison", "data": {"experiments": ["fixed_mlp"]},
                "views": [{"plot": "trajectory"}, {"plot": "scatter"}]}
    record = _post(f"{base}/api/analysis/specs", {"spec": document})
    assert record["spec"]["views"] == document["views"]
    result = _post(f"{base}/api/analysis/render", {"spec": document, "format": "png"})
    assert result["rows"] > 0 and result["kind"] == "plot"
    saved = _get(f"{base}/api/analysis/specs")["specs"]
    assert next(item for item in saved if item["id"] == record["id"])["preview"]
    svg, _ = _post(f"{base}/api/analysis/download", {"spec": document, "format": "svg"}, raw=True)
    assert b"<svg" in svg and b"<image" not in svg
    script, _ = _post(f"{base}/api/analysis/download", {"spec": document, "format": "script"}, raw=True)
    assert b"render_document" in script


def test_previews_distinguish_stored_inputs(server):
    from mlwiz.analysis.workspace import Workspace
    base, folder = server
    workspace = Workspace(folder / "results", folder / "workspace")
    a = {"routine": "scatter", "input": {"kind": "artifact", "name": "first"}}
    b = {"routine": "scatter", "input": {"kind": "artifact", "name": "second"}}
    workspace.save_preview(a, "data:image/png;base64,abc")
    assert workspace.get_preview(a)
    assert workspace.get_preview(b) is None
