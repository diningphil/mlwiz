"""Extracted data is stored in the workspace and reused until it is refreshed."""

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
PLOT = {"plot": "scatter", "data": {"experiments": ["fixed_mlp"]}}


def test_views_reuse_stored_data_until_refreshed(example_root, tmp_path):
    root = tmp_path / "results"
    shutil.copytree(example_root, root)
    workspace = Workspace(root, tmp_path / "workspace")
    for document in (COMPARISON, PLOT):
        first = render.render(document, root, workspace)
        assert first.data_info["computed"]
        again = render.render(document, root, workspace)
        assert again.data_info == {"stored": first.data_info["stored"], "computed": False}
        assert again.data.equals(first.data)
        assert render.OUTDATED not in again.warnings
    assert len(list((workspace.folder / "data").glob("*.pkl"))) == 2

    result = next((root / "fixed_mlp" / "MODEL_ASSESSMENT").glob("OUTER_FOLD_*/final_run*/run_*_results.dill"))
    stat = result.stat()
    os.utime(result, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    stale = render.render(COMPARISON, root, workspace)
    assert stale.data_info["outdated"] and render.OUTDATED in stale.warnings

    service = AnalysisService(root, workspace=workspace.folder)
    response = service.render({"document": COMPARISON})
    assert response["data_info"]["outdated"]
    response = service.render({"document": COMPARISON, "refresh": True})
    assert response["data_info"]["computed"] and render.OUTDATED not in response["warnings"]
    response = service.render({"document": COMPARISON})
    assert response["data_info"]["computed"] and not response["data_info"].get("outdated")
    restarted = AnalysisService(root, workspace=workspace.folder)
    response = restarted.render({"document": COMPARISON})
    assert response["data_info"] == {"stored": response["data_info"]["stored"], "computed": False}
