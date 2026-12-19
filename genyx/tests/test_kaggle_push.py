"""The push logic has to refuse to duplicate work and to give up politely.

A Kaggle account has two GPU sessions. Pushing a kernel that is already
queued wastes one of them, and pushing the same kernel twice from two
scripts wastes both. These tests check the decisions the script makes, with
the Kaggle command itself stubbed out.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import kaggle_push


class StatusTests(unittest.TestCase):
    def test_the_status_is_read_out_of_the_output(self):
        with mock.patch.object(
            kaggle_push,
            "run_kaggle",
            return_value=(0, 'k has status "KernelWorkerStatus.QUEUED"'),
        ):
            self.assertEqual(kaggle_push.status_of("k"), "QUEUED")

    def test_a_failure_is_unknown(self):
        with mock.patch.object(kaggle_push, "run_kaggle", return_value=(1, "boom")):
            self.assertEqual(kaggle_push.status_of("k"), "UNKNOWN")

    def test_output_without_a_status_is_unknown(self):
        with mock.patch.object(kaggle_push, "run_kaggle", return_value=(0, "hello")):
            self.assertEqual(kaggle_push.status_of("k"), "UNKNOWN")


class PushTests(unittest.TestCase):
    def test_a_clean_push_is_accepted(self):
        with mock.patch.object(
            kaggle_push,
            "run_kaggle",
            return_value=(0, "Kernel version 3 successfully pushed"),
        ):
            accepted, _ = kaggle_push.push("k", Path("."))
        self.assertTrue(accepted)

    def test_a_full_account_is_not_accepted(self):
        # Kaggle reports this on stderr and still exits zero.
        with mock.patch.object(
            kaggle_push,
            "run_kaggle",
            return_value=(0, "Kernel push error: Maximum batch GPU session count of 2 reached"),
        ):
            accepted, text = kaggle_push.push("k", Path("."))
        self.assertFalse(accepted)
        self.assertIn("Maximum batch GPU session count", text)

    def test_a_non_zero_exit_is_not_accepted(self):
        with mock.patch.object(kaggle_push, "run_kaggle", return_value=(1, "no such kernel")):
            accepted, _ = kaggle_push.push("k", Path("."))
        self.assertFalse(accepted)


class StateTests(unittest.TestCase):
    def test_the_state_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            kaggle_push.write_state(path, {"kernel": {"attempts": 2}})
            self.assertEqual(
                kaggle_push.read_state(path), {"kernel": {"attempts": 2}}
            )

    def test_a_missing_state_file_is_an_empty_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.json"
            self.assertEqual(kaggle_push.read_state(path), {})

    def test_a_corrupt_state_file_is_an_empty_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text("not json", "utf8")
            self.assertEqual(kaggle_push.read_state(path), {})


class MainTests(unittest.TestCase):
    def _run(self, args, **patches):
        with mock.patch.object(sys, "argv", ["kaggle_push.py", *args]):
            return kaggle_push.main()

    def test_a_queued_kernel_is_not_pushed_again(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state.json"
            with mock.patch.object(
                kaggle_push, "status_of", return_value="QUEUED"
            ), mock.patch.object(kaggle_push, "push") as push:
                code = self._run(
                    [
                        "--kernel",
                        "k",
                        "--directory",
                        ".",
                        "--state-file",
                        str(state),
                    ]
                )
            self.assertEqual(code, 0)
            push.assert_not_called()

    def test_the_attempt_limit_is_respected(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state.json"
            state.write_text(json.dumps({"k": {"attempts": 3}}), "utf8")
            with mock.patch.object(
                kaggle_push, "status_of", return_value="IDLE"
            ), mock.patch.object(kaggle_push, "push") as push:
                code = self._run(
                    [
                        "--kernel",
                        "k",
                        "--directory",
                        ".",
                        "--max-attempts",
                        "3",
                        "--state-file",
                        str(state),
                    ]
                )
            self.assertEqual(code, 1)
            push.assert_not_called()

    def test_an_idle_kernel_is_pushed(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state.json"
            with mock.patch.object(
                kaggle_push, "status_of", return_value="IDLE"
            ), mock.patch.object(
                kaggle_push,
                "push",
                return_value=(True, "pushed"),
            ):
                code = self._run(
                    [
                        "--kernel",
                        "k",
                        "--directory",
                        ".",
                        "--state-file",
                        str(state),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(state.read_text())["k"]["attempts"], 1)

    def test_the_status_can_be_reported_without_pushing(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state.json"
            with mock.patch.object(
                kaggle_push, "status_of", return_value="QUEUED"
            ), mock.patch.object(kaggle_push, "push") as push:
                code = self._run(
                    [
                        "--kernel",
                        "k",
                        "--directory",
                        ".",
                        "--check-only",
                        "--state-file",
                        str(state),
                    ]
                )
            self.assertEqual(code, 0)
            push.assert_not_called()


if __name__ == "__main__":
    unittest.main()
