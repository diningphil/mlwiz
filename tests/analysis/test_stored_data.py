"""Data read from the experiments is stored in the workspace, reused, and known
to be out of date exactly when a file it was read from changes."""

import os
import shutil

from mlwiz.analysis import render
from mlwiz.analysis.workspace import Workspace
from mlwiz.ui.analysis_api import AnalysisService

COMPARISON = {
    "table": "comparison",
    "options": {
        "rows": [{"id": "fixed", "name": "Fixed", "data": {"experiments": ["fixed_mlp"]}}],
        "columns": [
            {"id": "test", "name": "Test", "value": {"kind": "metric", "quantity": "result:test_main_score"}}
        ],
    },
}
CURVES = {"panels": [
    {"plot": "curves", "data": {"experiments": ["fixed_mlp"]}},
    {"plot": "curves", "data": {"experiments": ["adaptive_mlp"]}},
]}


def touch(path):
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))


def copy_results(example_root, tmp_path):
    root = tmp_path / "results"
    shutil.copytree(example_root, root)
    return root, Workspace(root, tmp_path / "workspace")


def test_stored_data_is_reused_until_a_file_it_read_changes(example_root, tmp_path):
    root, workspace = copy_results(example_root, tmp_path)
    first = render.render(COMPARISON, root, workspace)
    assert first.data_info["computed"]
    again = render.render(COMPARISON, root, workspace)
    assert again.data_info == {"stored": first.data_info["stored"], "computed": False}
    assert again.data.equals(first.data)
    assert render.OUTDATED not in again.warnings

    touch(next((root / "fixed_mlp" / "MODEL_ASSESSMENT").glob("OUTER_FOLD_*/final_run*/run_*_results.dill")))
    stale = render.render(COMPARISON, root, workspace)
    assert stale.data_info["outdated"] and render.OUTDATED in stale.warnings

    service = AnalysisService(root, workspace=workspace.folder)
    assert service.render({"document": COMPARISON})["data_info"]["outdated"]
    response = service.render({"document": COMPARISON, "refresh": True})
    assert response["data_info"]["computed"] and render.OUTDATED not in response["warnings"]
    restarted = AnalysisService(root, workspace=workspace.folder)
    response = restarted.render({"document": COMPARISON})
    assert response["data_info"] == {"stored": response["data_info"]["stored"], "computed": False}


def test_each_panel_knows_whether_its_own_curves_are_current(example_root, tmp_path):
    root, workspace = copy_results(example_root, tmp_path)
    first = render.render(CURVES, root, workspace)
    assert all(info["computed"] for info in first.panels)
    assert render.outdated(CURVES, root, workspace) == []

    metrics = next((root / "adaptive_mlp" / "MODEL_ASSESSMENT").glob("OUTER_FOLD_*/final_run*/metrics_data.torch"))
    touch(metrics)
    assert render.outdated(CURVES, root, workspace) == [1]
    stale = render.render(CURVES, root, workspace)
    assert [bool(info.get("outdated")) for info in stale.panels] == [False, True]
    assert stale.data_info["outdated"]

    reloaded = render.render(CURVES, root, workspace, refresh=[1])
    assert [bool(info.get("computed")) for info in reloaded.panels] == [False, True]
    assert render.outdated(CURVES, root, workspace) == []


def test_update_previews_renders_only_new_or_changed_items(example_root, tmp_path):
    root, workspace = copy_results(example_root, tmp_path)
    service = AnalysisService(root, workspace=workspace.folder)
    service.save_item({"document": CURVES})
    service.save_item({"document": COMPARISON})

    def run():
        job = service.start_render_job({"mode": "bulk", "update_only": True})["job"]
        while job["status"] in ("running", "cancelling"):
            job = service.render_job(job["id"])["job"]
        return job

    assert run()["total"] == 2
    assert run()["total"] == 0
    touch(next((root / "adaptive_mlp" / "MODEL_ASSESSMENT").glob("OUTER_FOLD_*/final_run*/metrics_data.torch")))
    job = run()
    assert job["total"] == 1 and job["succeeded"] == 1
    assert run()["total"] == 0
