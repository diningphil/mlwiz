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
    request = Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=60) as response:
        body = response.read()
        return (body, response.headers.get("Content-Type")) if raw else json.loads(body)


def figure(panel, **extra):
    return {**extra, "panels": [panel]}


def _error(url, payload):
    with pytest.raises(HTTPError) as error:
        _post(url, payload)
    assert error.value.code == 400
    return json.loads(error.value.read())["error"]


def test_registry_experiments_and_context(server):
    base, _ = server
    names = {
        routine["name"] for routine in _get(f"{base}/api/analysis/registry")["routines"]
    }
    assert {"curves", "scatter", "summary", "significance"} <= names
    experiments = [
        item["path"] for item in _get(f"{base}/api/analysis/experiments")["experiments"]
    ]
    assert "fixed_mlp" in experiments
    context = _get(
        f"{base}/api/analysis/context?source=fixed_mlp&scope=model_selection"
    )
    assert "width:total_width" in context["quantities"]
    assert "hidden_units" in json.dumps(context["hyperparameters"])


def test_render_plot_and_table(server):
    base, _ = server
    plot = _post(
        f"{base}/api/analysis/render",
        {
            "document": figure(
                {
                    "plot": "curves",
                    "data": {"experiments": ["fixed_mlp"]},
                    "options": {"ymin": 40},
                }
            )
        },
    )
    assert plot["kind"] == "plot" and plot["image"].startswith("<?xml")
    table = _post(
        f"{base}/api/analysis/render",
        {
            "document": {
                "table": "summary",
                "data": {"experiments": ["fixed_mlp", "adaptive_mlp"]},
            }
        },
    )
    assert table["kind"] == "table" and "<table" in table["html"]


def test_render_rejects_unsafe_requests(server):
    base, _ = server
    url = f"{base}/api/analysis/render"
    unknown = _error(url, {"document": figure({"plot": "os.system"})})
    assert unknown.startswith("panels[0]") and "No plot or table named" in unknown
    assert "old format" in _error(url, {"document": {"plot": "curves"}})
    assert "Unknown parameter" in _error(
        url,
        {
            "document": figure(
                {
                    "plot": "curves",
                    "data": {"experiments": ["fixed_mlp"]},
                    "options": {"evil": 1},
                }
            )
        },
    )
    assert "outside" in _error(
        url,
        {"document": figure({"plot": "curves", "data": {"experiments": ["../../.."]}})},
    )


def test_render_explains_what_is_missing(server):
    base, _ = server
    url = f"{base}/api/analysis/render"
    empty = _post(
        url,
        {
            "document": figure(
                {
                    "plot": "curves",
                    "data": {"experiments": ["fixed_mlp"]},
                    "options": {"quantities": ["scores:validation_main_scor"]},
                }
            )
        },
    )
    assert empty["rows"] == 0
    assert any(
        "Did you mean 'scores:validation_main_score'" in warning
        for warning in empty["warnings"]
    )

    with pytest.raises(HTTPError) as error:
        _post(
            url,
            {
                "document": figure(
                    {
                        "plot": "scatter",
                        "data": {"experiments": ["fixed_mlp"]},
                        "options": {
                            "objectives": [
                                "max:result:test_main_score",
                                "min:derived:parameter_count",
                            ]
                        },
                    }
                )
            },
        )
    payload = json.loads(error.value.read())
    assert "test data" in payload["error"] and isinstance(payload["details"], list)


def test_specs_persist_in_workspace_not_results(server):
    base, tmp_path = server
    record = _post(
        f"{base}/api/analysis/items",
        {
            "document": figure(
                {"plot": "scatter", "data": {"experiments": ["fixed_mlp"]}},
                name="Accuracy vs size",
            )
        },
    )
    assert record["id"] == "accuracy-vs-size"
    assert (tmp_path / "workspace" / "items" / "accuracy-vs-size.json").is_file()
    assert not list((tmp_path / "results").rglob("accuracy-vs-size*"))
    assert [item["id"] for item in _get(f"{base}/api/analysis/items")["items"]] == [
        "accuracy-vs-size"
    ]
    _post(f"{base}/api/analysis/items/delete", {"id": "accuracy-vs-size"})
    assert _get(f"{base}/api/analysis/items")["items"] == []


def test_downloads_and_examples(server):
    base, _ = server
    body, content_type = _post(
        f"{base}/api/analysis/download",
        {
            "document": figure({"plot": "scatter", "data": {"experiments": ["fixed_mlp"]}}),
            "format": "pdf",
        },
        raw=True,
    )
    assert content_type == "application/pdf" and body.startswith(b"%PDF")
    script, _ = _post(
        f"{base}/api/analysis/download",
        {
            "document": figure({"plot": "scatter", "data": {"experiments": ["fixed_mlp"]}}),
            "format": "script",
        },
        raw=True,
    )
    assert b"render.render(" in script
    examples = _get(f"{base}/api/analysis/examples")["examples"]
    from mlwiz.analysis.documents import views

    assert examples and all(views(example["document"]) for example in examples)
    assert not any(example["id"].startswith("inputs:") for example in examples)
    preview = _post(
        f"{base}/api/analysis/render",
        {"document": examples[0]["document"], "examples": True, "format": "png"},
    )
    assert preview["image"].startswith("data:image/png;base64,")


def test_saved_plot_preview_follows_successful_render(server, monkeypatch):
    from mlwiz.ui.analysis_api import AnalysisService
    from mlwiz.analysis import render

    base, tmp_path = server
    spec = figure(
        {"plot": "curves", "data": {"experiments": ["fixed_mlp"]}}, name="Rendered plot"
    )
    record = _post(f"{base}/api/analysis/items", {"document": spec})
    assert _get(f"{base}/api/analysis/items")["items"][0]["preview"] is None

    _post(f"{base}/api/analysis/render", {"document": record["document"]})
    saved = _get(f"{base}/api/analysis/items")["items"][0]
    assert saved["preview"]["image"].startswith("data:image/png;base64,")
    assert saved["preview"]["rendered"] > 0
    assert not list((tmp_path / "results").rglob("previews"))

    # Listing after a restart reads the previous image; it never re-renders.
    service = AnalysisService(tmp_path / "results", workspace=tmp_path / "workspace")

    def unexpected_render(*args, **kwargs):
        pytest.fail("Listing saved plots must not render them")

    monkeypatch.setattr(render, "render", unexpected_render)
    assert service.list_items()[0]["preview"] == saved["preview"]

    edited = figure(dict(record["document"]["panels"][0], options={"ymin": 50}), name=record["document"]["name"])
    _post(f"{base}/api/analysis/items", {"id": record["id"], "document": edited})
    assert _get(f"{base}/api/analysis/items")["items"][0]["preview"] is None


def test_render_before_save_can_supply_saved_preview(server):
    base, _ = server
    spec = figure(
        {"plot": "curves", "data": {"experiments": ["fixed_mlp"]}}, name="Render then save"
    )
    _post(f"{base}/api/analysis/render", {"document": spec, "format": "png"})
    _post(f"{base}/api/analysis/items", {"document": spec})
    assert _get(f"{base}/api/analysis/items")["items"][0]["preview"][
        "image"
    ].startswith("data:image/png;base64,")


def test_empty_render_does_not_create_preview(server):
    base, _ = server
    spec = figure(
        {
            "plot": "curves",
            "data": {"experiments": ["fixed_mlp"]},
            "options": {"quantities": ["absent:quantity"]},
        },
        name="No data",
    )
    _post(f"{base}/api/analysis/render", {"document": spec})
    _post(f"{base}/api/analysis/items", {"document": spec})
    assert _get(f"{base}/api/analysis/items")["items"][0]["preview"] is None


def test_editor_render_jobs_reconnect_and_reuse_results(server):
    import time

    base, _ = server
    spec = figure(
        {"plot": "curves", "data": {"experiments": ["fixed_mlp"]}}, name="Persistent editor"
    )
    job = _post(
        f"{base}/api/analysis/jobs/start", {"mode": "editor", "document": spec}
    )["job"]
    deadline = time.monotonic() + 15
    while job["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.02)
        job = _get(f"{base}/api/analysis/jobs?id={job['id']}")["job"]
    assert job["status"] == "finished"
    assert job["result"]["format"] == "svg"
    assert job["result"]["image"].startswith("<?xml")
    assert job["result"]["objects"]
    assert job["progress"]["text"].startswith("Drawing")
    resumed = _post(
        f"{base}/api/analysis/jobs/start", {"mode": "editor", "document": spec}
    )["job"]
    assert resumed["id"] == job["id"]
    assert resumed["result"] == job["result"]


def test_server_owned_bulk_queue_survives_clients_and_cancels(tmp_path, monkeypatch):
    import threading
    import time
    from mlwiz.ui.analysis_api import AnalysisService

    service = AnalysisService(
        build_example_results(tmp_path / "results"), workspace=tmp_path / "workspace"
    )
    for name in ("A", "B"):
        service.save_item(
            {
                "document": figure(
                    {"plot": "curves", "data": {"experiments": ["fixed_mlp"]}},
                    name=name,
                )
            }
        )
    entered, finish = threading.Event(), threading.Event()
    calls = []

    def slow_render(payload, report, deliver):
        calls.append(payload["document"]["name"])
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
    assert done["succeeded"] == 1 and done["last_preview"]["id"] in ("a", "b")


def test_saved_sparse_recipe_finds_editor_preview_with_expanded_defaults(server):
    from mlwiz.analysis import documents
    from mlwiz.analysis.workspace import Workspace

    base, tmp_path = server
    root = tmp_path / "results"
    workspace = Workspace(root, tmp_path / "workspace")
    recipe = figure(
        {"plot": "curves", "data": {"experiments": ["fixed_mlp"]}, "options": {}},
        name="Imported recipe",
        description="Recipe metadata not sent by the editor",
        style={"bundle": "iclr2024"},
    )
    workspace.save_item(recipe, "imported")
    editor = figure(
        {"plot": "curves", "data": {"experiments": [{"path": "fixed_mlp", "label": ""}]}},
        name="Imported recipe",
        style={"bundle": "iclr2024"},
    )
    expanded = documents.parse(editor, root).raw
    _post(f"{base}/api/analysis/render", {"document": expanded})
    saved = _get(f"{base}/api/analysis/items")["items"][0]
    assert saved["preview"]["image"].startswith("data:image/png;base64,")
    # Real appearance changes must still invalidate the preview.
    changed = dict(recipe, panels=[dict(recipe["panels"][0], options={"ymin": 42})])
    workspace.save_item(changed, "imported")
    assert _get(f"{base}/api/analysis/items")["items"][0]["preview"] is None


def test_update_only_queue_skips_existing_previews_and_includes_tables(server):
    import time
    from mlwiz.analysis.workspace import Workspace

    base, tmp_path = server
    workspace = Workspace(tmp_path / "results", tmp_path / "workspace")
    panel = {"plot": "curves", "data": {"experiments": ["fixed_mlp"]}}
    ready = figure(dict(panel, options={"ymin": 40}), name="Already rendered")
    missing = figure(dict(panel, options={"ymin": 50}), name="Missing")
    workspace.save_item(ready, "ready")
    workspace.save_item(missing, "missing")
    workspace.save_item(
        {"table": "summary", "name": "Table", "data": {"experiments": ["fixed_mlp"]}},
        "table",
    )
    _post(f"{base}/api/analysis/render", {"document": ready})
    job = _post(
        f"{base}/api/analysis/jobs/start", {"mode": "bulk", "update_only": True}
    )["job"]
    deadline = time.monotonic() + 15
    while job["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.02)
        job = _get(f"{base}/api/analysis/jobs?id={job['id']}")["job"]
    assert job["total"] == job["succeeded"] == 2
    again = _post(
        f"{base}/api/analysis/jobs/start", {"mode": "bulk", "update_only": True}
    )["job"]
    while again["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.02)
        again = _get(f"{base}/api/analysis/jobs?id={again['id']}")["job"]
    assert again["total"] == 0


def test_cancelled_queue_can_resume_only_unrendered_plots(tmp_path, monkeypatch):
    import threading
    import time
    from mlwiz.ui.analysis_api import AnalysisService

    service = AnalysisService(
        build_example_results(tmp_path / "results"), workspace=tmp_path / "workspace"
    )
    for number in (40, 50):
        service.workspace.save_item(
            figure(
                {
                    "plot": "curves",
                    "data": {"experiments": ["fixed_mlp"]},
                    "options": {"ymin": number},
                },
                name=str(number),
            ),
            str(number),
        )
    entered, finish = threading.Event(), threading.Event()
    calls = []

    def slow_render(payload, report, deliver):
        calls.append(payload["document"]["name"])
        entered.set()
        assert finish.wait(5)
        image = "data:image/png;base64,abc"
        service.workspace.save_preview(payload["document"], image)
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
    resumed = service.start_render_job({"mode": "bulk", "update_only": True})["job"]
    deadline = time.monotonic() + 5
    while service.render_job(resumed["id"])["job"]["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert service.render_job(resumed["id"])["job"]["total"] == 1
    assert len(calls) == 2 and calls[1] != first


def test_preview_identity_ignores_descriptions_and_explicit_defaults(server):
    from mlwiz.analysis import documents, registry
    from mlwiz.analysis.workspace import Workspace

    base, tmp_path = server
    root = tmp_path / "results"
    workspace = Workspace(root, tmp_path / "workspace")
    recipe = figure(
        {"plot": "curves", "data": {"experiments": ["fixed_mlp"]}}, name="Imported"
    )
    workspace.save_item(recipe, "imported")
    view = documents.views(recipe, root)[0]
    expanded = figure(
        {
            "plot": "curves",
            "data": {"experiments": [{"path": "fixed_mlp", "label": ""}]},
            "options": registry.params_to_dict(view.options),
        },
        name="Renamed",
        description="More context",
        style=documents.parse(recipe, root).style,
    )
    path = workspace._preview_path(expanded)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"image": "data:image/png;base64,abc", "rendered": 123}))
    preview = _get(f"{base}/api/analysis/items")["items"][0]["preview"]
    assert preview["image"] == "data:image/png;base64,abc"
    assert preview["rendered"] == 123
    assert path == workspace._preview_path(recipe)


def test_stored_input_http_catalog_context_and_render(server):
    from mlwiz.analysis import input_examples

    base, _ = server
    catalog = _get(f"{base}/api/analysis/inputs?examples=1")["inputs"]
    assert len(catalog) == 3
    own = _get(f"{base}/api/analysis/inputs")["inputs"]
    assert not any("artifact" in item["data"] for item in own)
    document = input_examples.templates()[0]["document"]
    context = _post(
        f"{base}/api/analysis/input-context",
        {"data": document["panels"][0]["data"], "examples": True},
    )
    assert "fraction" in context["input_schema"]["coordinates"]
    result = _post(
        f"{base}/api/analysis/render",
        {"document": document, "examples": True, "format": "png"},
    )
    assert result["rows"] == 64
    assert result["image"].startswith("data:image/png;base64,")


def test_composed_document_save_render_and_download(server):
    base, _ = server
    data = {"experiments": ["fixed_mlp"]}
    document = {
        "name": "Combined comparison",
        "columns": 2,
        "panels": [{"plot": "curves", "data": data}, {"plot": "scatter", "data": data}],
    }
    record = _post(f"{base}/api/analysis/items", {"document": document})
    assert [panel["plot"] for panel in record["document"]["panels"]] == ["curves", "scatter"]
    result = _post(
        f"{base}/api/analysis/render", {"document": document, "format": "png"}
    )
    assert result["rows"] > 0 and result["kind"] == "plot"
    saved = _get(f"{base}/api/analysis/items")["items"]
    assert next(item for item in saved if item["id"] == record["id"])["preview"]
    svg, _ = _post(
        f"{base}/api/analysis/download",
        {"document": document, "format": "svg"},
        raw=True,
    )
    assert b"<svg" in svg and b"<image" not in svg
    script, _ = _post(
        f"{base}/api/analysis/download",
        {"document": document, "format": "script"},
        raw=True,
    )
    assert b"render.render(" in script


def test_previews_distinguish_stored_inputs(server):
    from mlwiz.analysis.workspace import Workspace

    base, folder = server
    workspace = Workspace(folder / "results", folder / "workspace")
    a = figure({"plot": "scatter", "data": {"artifact": "first"}})
    b = figure({"plot": "scatter", "data": {"artifact": "second"}})
    workspace.save_preview(a, "data:image/png;base64,abc")
    assert workspace.get_preview(a)
    assert workspace.get_preview(b) is None
