"""Background work owned by the server, so it outlives dashboard requests.

``editor`` jobs render the document being edited. ``measure`` jobs run an
evaluator on the experiments chosen in the editor. ``bulk`` jobs update the
previews of saved items: all of them, or with ``update_only`` those without a
preview or whose data changed since it was read.
"""

from __future__ import annotations

import copy
import threading
import time
import uuid
from typing import Any, Iterator

from mlwiz.analysis import documents, render
from mlwiz.analysis.progress import DRAWING, Cancelled

MODES = ("editor", "measure", "bulk")
ACTIVE = ("running", "cancelling")
MAX_JOBS = 32


class RenderJobs:
    """Background jobs that can be followed and cancelled."""

    def __init__(self, workspace, execute, root_for, input_workspace):
        """Store how to execute a request (``execute(request, report, deliver)``) and where its files are."""
        self.workspace = workspace
        self.execute = execute
        self.root_for = root_for
        self.input_workspace = input_workspace
        self._jobs: dict[str, dict[str, Any]] = {}
        self._changed = threading.Condition()  # guards the jobs, and tells when one ends

    def read(self, job_id: str = "", mode: str = "bulk") -> dict[str, Any]:
        """State of a job, or of the last one of ``mode``."""
        with self._changed:
            job = self._jobs.get(job_id) if job_id else self._last(mode)
            if job_id and job is None:
                raise ValueError("Render job is no longer available.")
            if job is None:
                return {"job": None}
            state = {key: value for key, value in job.items() if key not in ("request", "revision", "ended")}
            state["elapsed"] = round((job["ended"] or time.time()) - job["started"], 1)
            return {"job": copy.deepcopy(state)}

    def _last(self, mode: str) -> dict[str, Any] | None:
        return next((job for job in reversed(self._jobs.values()) if job["mode"] == mode), None)

    def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Start a job, or reconnect to the one that already does the same."""
        mode = payload.get("mode", "editor")
        if mode not in MODES:
            raise ValueError("Unknown render job mode.")
        if mode == "editor":
            documents.validate(payload.get("document"), self.root_for(payload))
        with self._changed:
            job = self._reusable(mode, payload)
            if job is None:
                job = self._add(mode, payload)
                threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return self.read(job["id"])

    def _add(self, mode: str, payload: dict[str, Any]) -> dict[str, Any]:
        ended = [key for key, job in self._jobs.items() if job["status"] not in ACTIVE]
        for key in ended[: len(self._jobs) - MAX_JOBS + 1]:
            del self._jobs[key]
        job = {
            "id": uuid.uuid4().hex,
            "mode": mode,
            "request": copy.deepcopy(payload),
            "revision": None,
            "status": "running",
            "started": time.time(),
            "ended": None,
            "progress": {"text": "Starting", "completed": 0, "total": 0},
            "current": None,
            "completed": 0,
            "succeeded": 0,
            "total": 0 if mode == "bulk" else 1,
            "errors": [],
            "last_preview": None,
            "result": None,
        }
        self._jobs[job["id"]] = job
        return job

    def _reusable(self, mode: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        """A job that does the same: the running update, or a render of the same document and data."""
        if mode == "bulk":
            job = self._last(mode)
            return job if job and job["status"] in ACTIVE else None
        if payload.get("refresh") or not payload.get("reuse", True):
            return None

        def content(request):
            return request.get("document"), request.get("data"), bool(request.get("examples"))

        for job in reversed(self._jobs.values()):
            if job["mode"] == mode and content(job["request"]) == content(payload):
                if job["status"] == "running":
                    return job
                if mode == "editor" and job["status"] == "finished" and job["revision"] == self._revision(payload):
                    return job
        return None

    def _revision(self, request: dict[str, Any]) -> str:
        """Changes when imported data or evaluator rows of the document change."""
        workspace = self.input_workspace(bool(request.get("examples")))
        return documents.input_revision(request["document"], self.root_for(request), workspace)

    # ------------------------------------------------------------------ #
    # Running a job, in its own thread
    # ------------------------------------------------------------------ #

    def _run(self, job: dict[str, Any]) -> None:
        try:
            if job["mode"] == "bulk":
                self._update_items(job)
            else:
                self._run_request(job, job["request"])
        except Cancelled:
            pass
        except Exception as error:  # noqa: BLE001 - the browser shows it
            self._record_error(job, "", error)
        failed = job["mode"] != "bulk" and job["errors"]
        self._end(job, "failed" if failed else "finished")

    def _run_request(self, job: dict[str, Any], request: dict[str, Any]) -> None:
        def deliver(result):
            if not result["rows"]:
                raise ValueError("\n".join(result["warnings"]) or "No data to render.")
            job.update(result=result, revision=self._revision(request))
            self._end(job, "finished")

        self.execute(request, self._reporter(job), deliver)

    def _update_items(self, job: dict[str, Any]) -> None:
        requests = list(self._outdated_items(job))
        with self._changed:
            job["total"] = len(requests)
        for record, request in requests:
            name = record["document"].get("name") or record["id"]
            job["current"] = {"id": record["id"], "name": name}
            report = self._reporter(job)
            report("Starting")
            try:
                result = self.execute(request, report, lambda _: None)
                if not result["rows"]:
                    raise ValueError("\n".join(result["warnings"]) or "No data to render.")
                job["succeeded"] += 1
                job["last_preview"] = {"id": record["id"], "rendered": time.time()}
            except Cancelled:
                raise
            except Exception as error:  # noqa: BLE001 - record it and continue with the next item
                self._record_error(job, name, error)
            job["completed"] += 1
        job["current"] = None

    def _outdated_items(self, job: dict[str, Any]) -> Iterator[tuple[dict, dict]]:
        """Saved items to render, with the panels whose data must be read again."""
        request, report = job["request"], self._reporter(job)
        records = self.workspace.list_items()
        for index, record in enumerate(records):
            report("Checking which results changed", "", index, len(records))
            document, refresh = record["document"], request.get("refresh", False)
            if request.get("update_only"):
                try:
                    refresh = render.outdated(document, self.root_for(request), self.workspace)
                except ValueError:
                    refresh = []  # rendering it reports the error
                if not refresh and self.workspace.get_preview(document) is not None:
                    continue
            yield record, {"document": document, "refresh": refresh, "format": "png"}

    def _reporter(self, job: dict[str, Any]):
        """The ``report`` function of a job: it shows the progress, and stops a cancelled job.

        An update of the saved items also waits here while the user renders
        something in the editor, except when it is drawing, because the editor
        needs the drawing lock that it holds.
        """

        def report(stage: str, detail: str = "", completed: int = 0, total: int = 0) -> None:
            with self._changed:
                if job["mode"] == "bulk" and stage != DRAWING:
                    self._changed.wait_for(lambda: job["status"] != "running" or not self._editor_is_waiting())
                if job["status"] == "cancelling":
                    raise Cancelled
                text = f"{stage} · {detail}" if detail else stage
                job["progress"] = {"text": text, "completed": completed, "total": total}

        return report

    def _editor_is_waiting(self) -> bool:
        return any(job["mode"] != "bulk" and job["status"] == "running" for job in self._jobs.values())

    def _record_error(self, job: dict[str, Any], name: str, error: Exception) -> None:
        with self._changed:
            job["errors"].append({"name": name, "message": str(error)})

    def _end(self, job: dict[str, Any], status: str) -> None:
        with self._changed:
            if job["status"] in ACTIVE:
                job["status"] = "cancelled" if job["status"] == "cancelling" else status
                job["ended"] = time.time()
                self._changed.notify_all()

    def cancel(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Stop a running job before its next step, and return its state."""
        with self._changed:
            job = self._jobs.get(payload.get("id"))
            if job is None:
                raise ValueError("Unknown render job.")
            if job["status"] == "running":
                job["status"] = "cancelling"
                self._changed.notify_all()
        return self.read(job["id"])
