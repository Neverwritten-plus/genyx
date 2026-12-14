"""A small in-memory job table for the reference server.

The server exposes generation as a job because a clip takes minutes and any
proxy in front of it — a Cloudflare quick tunnel, a load balancer — will cut
a request that stays silent for long enough. Submitting returns at once,
polling is short, and the clip is fetched when the job is done.

The table is deliberately tiny: a dict, a lock and a worker thread per job.
It is enough to make the tunnel path work and to test the state machine
without a GPU.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable


class JobTable:
    """Tracks submitted jobs and the response each one produced."""

    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def submit(self, job_id: str, work: Callable[[], Any]) -> None:
        """Register a job and run `work` on a daemon thread.

        `work` returns a VideoResponse-shaped object with `.as_dict()`, or
        raises. A job that raises is recorded as failed with the message,
        never left running.
        """

        with self._lock:
            self._jobs[job_id] = {
                "status": "running",
                "response": None,
                "error": "",
                "created_at": time.time(),
                "updated_at": time.time(),
            }

        def run() -> None:
            try:
                response = work()
                payload = response.as_dict() if hasattr(response, "as_dict") else dict(response)
                ok = payload.get("status") == "completed"
                self._finish(
                    job_id,
                    "completed" if ok else "failed",
                    payload,
                    "" if ok else str(payload.get("error") or "the job failed"),
                )
            except Exception as error:  # noqa: BLE001 - a job must never die silently
                self._finish(job_id, "failed", None, str(error))

        threading.Thread(target=run, daemon=True).start()

    def _finish(
        self,
        job_id: str,
        status: str,
        response: dict | None,
        error: str,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["status"] = status
            job["response"] = response
            job["error"] = error
            job["updated_at"] = time.time()

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def count(self) -> int:
        with self._lock:
            return len(self._jobs)
