"""Tests for the Colab worker path.

The Colab worker is a user-run notebook behind a tunnel, so there is no
credential and no Space to probe. What matters is that the status probe
never invents a backend: no URL, a URL that does not answer, and a URL that
answers are three different reports, and only the last is "available".
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from genyx_vision import runner


class _Health(BaseHTTPRequestHandler):
    status = "ok"

    def do_GET(self):  # noqa: N802 - the http.server API
        if not self.path.startswith("/health"):
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps(
            {"status": self.status, "version": "v1", "device": "NVIDIA T4"}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # noqa: D401 - silence the test server
        pass


class TestColabStatus(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        patcher = mock.patch.dict(
            os.environ, {"HOME": self.home.name}, clear=False
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("HONEY_COLAB_URL", None)

    def _serve(self, status="ok"):
        handler = type("H", (_Health,), {"status": status})
        server = HTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def stop():
            server.shutdown()
            server.server_close()

        self.addCleanup(stop)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_no_url_is_reported_as_unavailable_with_a_reason(self):
        result = runner.colab_status()
        self.assertFalse(result["available"])
        self.assertFalse(result["reachable"])
        self.assertIn("No Colab worker URL", result["error"])

    def test_a_url_in_the_environment_is_probed(self):
        url = self._serve()
        with mock.patch.dict(os.environ, {"HONEY_COLAB_URL": url}):
            result = runner.colab_status()
        self.assertTrue(result["reachable"])
        self.assertTrue(result["available"])
        self.assertEqual(result["device"], "NVIDIA T4")

    def test_a_saved_url_is_read_back(self):
        url = self._serve()
        cache = Path(self.home.name) / ".cache" / "honey" / "colab.json"
        cache.parent.mkdir(parents=True)
        cache.write_text(json.dumps({"url": url}))
        result = runner.colab_status()
        self.assertTrue(result["available"])
        self.assertEqual(result["url"], url)

    def test_an_unreachable_url_is_not_available(self):
        with mock.patch.dict(
            os.environ, {"HONEY_COLAB_URL": "http://127.0.0.1:1"}
        ):
            result = runner.colab_status()
        self.assertFalse(result["available"])
        self.assertFalse(result["reachable"])
        self.assertTrue(result["error"])

    def test_a_worker_that_answers_not_ok_is_not_available(self):
        url = self._serve(status="starting")
        with mock.patch.dict(os.environ, {"HONEY_COLAB_URL": url}):
            result = runner.colab_status()
        self.assertTrue(result["reachable"])
        self.assertFalse(result["available"])

    def test_status_includes_the_colab_section(self):
        status = runner.status()
        self.assertIn("colab", status)
        self.assertIn("available", status["colab"])


if __name__ == "__main__":
    unittest.main()
