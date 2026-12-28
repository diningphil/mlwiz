"""Render jobs owned by the server, so they outlive dashboard requests.

``editor`` jobs render the document being edited; ``bulk`` jobs update the
previews of saved items (all of them, or with ``update_only`` those without a
preview or whose data was read from files that changed since).
"""

from __future__ import annotations
import copy
import threading
import time
import uuid
from typing import Any
from mlwiz.analysis import documents


class RenderJobs:
    """Background renders, of the edited document or of the saved items, that can be followed and cancelled."""

    def __init__(self, workspace, execute, root_for, input_workspace):
        """Store how to render a payload and where to find its files."""
        self.workspace = workspace
        self.execute = execute
        self.root_for = root_for
        self.input_workspace = input_workspace
        self._jobs = {}
        self._jobs_lock = threading.Lock()

    def read(self, job_id: str = "", mode: str = "bulk") -> dict[str, Any]:
        """Read a render job without tying its lifetime to an HTTP request."""
        with self._jobs_lock:
            job = (
                self._jobs.get(job_id)
                if job_id
                else next(
                    (
                        j
                        for j in reversed(list(self._jobs.values()))
                        if j["mode"] == mode
                    ),
                    None,
                )
            )
            if job_id and job is None:
                raise ValueError("Render job is no longer available.")
            return {"job": copy.deepcopy(job)}

    def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Start or reconnect to a server-owned editor render or saved queue."""
        mode = payload.get("mode", "editor")
        if mode not in ("editor", "bulk"):
            raise ValueError("Unknown render job mode.")
        items = (
            [payload.get("document")]
            if mode == "editor"
            else [r["document"] for r in self.workspace.list_items()]
        )
        refreshes = [payload.get("refresh", False)] * len(items)
        if mode == "bulk" and payload.get("update_only"):
            from mlwiz.analysis import render

            pending = []
            for document in items:
                try:
                    stale = render.outdated(document, self.root_for(payload), self.workspace)
                except ValueError:
                    stale = []
                if stale or self.workspace.get_preview(document) is None:
                    pending.append((document, stale))
            items = [document for document, _ in pending]
            refreshes = [stale for _, stale in pending]
        revision = ""
        if mode == "editor":
            documents.validate(items[0], self.root_for(payload))
            revision = documents.input_revision(
                items[0],
                self.root_for(payload),
                self.input_workspace(bool(payload.get("examples"))),
            )
        examples = bool(payload.get("examples"))
        with self._jobs_lock:
            for job in reversed(list(self._jobs.values())):
                if job["mode"] != mode:
                    continue
                if mode == "bulk" and job["status"] in ("running", "cancelling"):
                    return {"job": copy.deepcopy(job)}
                if (
                    mode == "editor"
                    and payload.get("reuse", True)
                    and not payload.get("refresh")
                    and job["items"] == items
                    and job["examples"] == examples
                    and job.get("input_revision", "") == revision
                    and job["status"] != "failed"
                ):
                    result = job.get("result")
                    if not examples and result and (result.get("preview") or result.get("image")):
                        self.workspace.save_preview(items[0], result.get("preview") or result["image"])
                    return {"job": copy.deepcopy(job)}
            # Bound retained results; active jobs are never evicted.
            for key in list(self._jobs):
                if len(self._jobs) < 32:
                    break
                if self._jobs[key]["status"] not in ("running", "cancelling"):
                    del self._jobs[key]
            job = dict(
                id=uuid.uuid4().hex,
                mode=mode,
                items=items,
                examples=examples,
                refresh=payload.get("refresh", False),
                refreshes=refreshes,
                input_revision=revision,
                status="running",
                completed=0,
                succeeded=0,
                total=len(items),
                current="",
                errors=[],
                result=None,
            )
            self._jobs[job["id"]] = job
        threading.Thread(target=self._run_render_job, args=(job,), daemon=True).start()
        return self.read(job["id"])

    def _run_render_job(self, job: dict[str, Any]) -> None:
        for document, refresh in zip(job["items"], job["refreshes"]):
            with self._jobs_lock:
                if job["status"] == "cancelling":
                    break
                job["current"] = document.get("name") or document.get("table") or "Figure"
            try:
                result = self.execute(
                    {
                        "document": document,
                        "examples": job["examples"],
                        "refresh": refresh,
                        "format": "svg" if job["mode"] == "editor" else "png",
                    }
                )
                if not result["rows"]:
                    raise ValueError(
                        "\n".join(result["warnings"]) or "No data to render."
                    )
                with self._jobs_lock:
                    job["succeeded"] += 1
                    if job["mode"] == "editor":
                        job["result"] = result
                    elif result.get("preview") or result.get("image"):
                        job["last_preview"] = {
                            "document": document,
                            "image": result.get("preview") or result["image"],
                            "rendered": time.time(),
                        }
            except Exception as error:  # noqa: BLE001 - record failure and continue the saved queue
                with self._jobs_lock:
                    job["errors"].append(
                        {"name": job["current"], "message": str(error)}
                    )
            finally:
                with self._jobs_lock:
                    job["completed"] += 1
        with self._jobs_lock:
            job["status"] = (
                "cancelled"
                if job["status"] == "cancelling"
                else (
                    "failed"
                    if job["mode"] == "editor" and job["errors"]
                    else "finished"
                )
            )
            job["current"] = ""

    def cancel(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Ask a running job to stop, and return its current state."""
        with self._jobs_lock:
            job = self._jobs.get(payload.get("id"))
            if job is None:
                raise ValueError("Unknown render job.")
            if job["status"] == "running":
                job["status"] = "cancelling"
        return self.read(job["id"])
