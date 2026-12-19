"""Tests for the job table that keeps the tunnel path alive.

A clip takes minutes and Cloudflare cuts a silent request at 100 seconds, so
generation has to be submit-and-poll. These tests pin the state machine and
the HTTP shape that the notebook and the web proxy rely on.
"""

from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from dataclasses import dataclass

from genyx_vision import api
from genyx_vision.jobs import JobTable


@dataclass
class _FakeResponse:
    status: str
    video_path: str | None = None
    error: str | None = None
    model: str = "Fake/Wan"
    effective_prompt: str = "a prompt"
    mime_type: str = "video/mp4"

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "video_path": self.video_path,
            "error": self.error,
            "model": self.model,
            "effective_prompt": self.effective_prompt,
            "mime_type": self.mime_type,
        }


def _wait(job_id: str, table: JobTable, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = table.get(job_id)
        if job and job["status"] != "running":
            return job
        time.sleep(0.01)
    raise AssertionError("job never finished")


class TestJobTable(unittest.TestCase):
    def test_a_completed_job_stores_its_response(self):
        table = JobTable()
        gate = threading.Event()
        table.submit("j1", lambda: (gate.wait(2), _FakeResponse("completed"))[1])
        self.assertEqual(table.get("j1")["status"], "running")
        gate.set()
        job = _wait("j1", table)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["response"]["model"], "Fake/Wan")
        self.assertEqual(job["error"], "")

    def test_a_failed_response_is_a_failed_job(self):
        table = JobTable()
        table.submit("j2", lambda: _FakeResponse("failed", error="out of memory"))
        job = _wait("j2", table)
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["error"], "out of memory")

    def test_an_exception_is_a_failed_job_not_a_hang(self):
        table = JobTable()
        table.submit("j3", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        job = _wait("j3", table)
        self.assertEqual(job["status"], "failed")
        self.assertIn("boom", job["error"])

    def test_unknown_job_is_none(self):
        self.assertIsNone(JobTable().get("nope"))


class TestJobHTTP(unittest.TestCase):
    """Start the real server on an ephemeral port and drive the job API."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = __import__("tempfile").TemporaryDirectory()
        cls.clip = __import__("pathlib").Path(cls.tmp.name) / "clip.mp4"
        cls.clip.write_bytes(b"FAKE-MP4-BYTES")

        original_run = api.run

        def fake_run(request, device="cuda", provided=None):
            time.sleep(0.05)
            return _FakeResponse("completed", video_path=str(cls.clip))

        api.run = fake_run
        cls.addClassCleanup(setattr, api, "run", original_run)

        import socket

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        cls.port = sock.getsockname()[1]
        sock.close()

        cls.thread = threading.Thread(
            target=api.serve,
            args=("127.0.0.1", cls.port, "cpu"),
            daemon=True,
        )
        cls.thread.start()
        base = f"http://127.0.0.1:{cls.port}"
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                urllib.request.urlopen(base + "/health", timeout=1).read()
                break
            except Exception:
                time.sleep(0.05)
        cls.base = base

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        request = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def test_health_advertises_the_job_feature(self):
        # The Colab notebook reads this to tell a current server from a stale
        # one; without it a re-run hits an old process and gets a bare 404.
        with urllib.request.urlopen(self.base + "/health", timeout=5) as response:
            health = json.loads(response.read())
        self.assertIn("jobs", health.get("features", []))

    def test_submit_returns_a_job_id_immediately(self):
        started = time.time()
        code, body = self._post("/v1/jobs", {"prompt": "a red ball"})
        self.assertEqual(code, 202)
        self.assertIn("job_id", body)
        self.assertLess(time.time() - started, 1.0)

    def test_poll_reaches_completed_then_clip_is_served(self):
        _, body = self._post("/v1/jobs", {"prompt": "a red ball"})
        job_id = body["job_id"]
        deadline = time.time() + 5
        status = "running"
        while time.time() < deadline:
            with urllib.request.urlopen(
                f"{self.base}/v1/jobs/{job_id}", timeout=5
            ) as response:
                status = json.loads(response.read())["status"]
            if status != "running":
                break
            time.sleep(0.02)
        self.assertEqual(status, "completed")

        with urllib.request.urlopen(
            f"{self.base}/v1/jobs/{job_id}/clip", timeout=5
        ) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.read(), b"FAKE-MP4-BYTES")
            self.assertEqual(response.headers.get("X-Honey-Model"), "Fake/Wan")

    def test_clip_before_completion_is_a_conflict_not_a_hang(self):
        _, body = self._post("/v1/jobs", {"prompt": "slow"})
        job_id = body["job_id"]
        # The fake run sleeps 50 ms; an immediate request is still running.
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(
                f"{self.base}/v1/jobs/{job_id}/clip", timeout=5
            )
        self.assertEqual(caught.exception.code, 409)

    def test_unknown_job_is_404(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(f"{self.base}/v1/jobs/nope", timeout=5)
        self.assertEqual(caught.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
