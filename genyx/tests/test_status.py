"""Tests for what the web app is told about the local installation.

The studio asks the runner what it has, and the answer decides whether the
tab offers a button or a wall. The tests cover the reading of the training
logs, because a status that says "still training" when the run has finished
is worse than one that says nothing.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from genyx import runner


class TestTrainingProgress(unittest.TestCase):
    def _with_log(self, name: str, lines: list[dict]):
        """Point the runner at a temporary directory holding one log."""

        directory = Path(tempfile.mkdtemp())
        logs = directory / "genyx" / "checkpoints"
        logs.mkdir(parents=True)
        (logs / name).write_text(
            "\n".join(json.dumps(line) for line in lines)
        )

        project_root = mock.patch.object(
            runner, "PROJECT_ROOT", directory
        )
        return directory, project_root

    def test_a_log_that_is_not_there_reports_nothing(self):
        directory = Path(tempfile.mkdtemp())
        (directory / "genyx" / "checkpoints").mkdir(parents=True)

        with mock.patch.object(runner, "PROJECT_ROOT", directory):
            progress = runner.training_progress()

        self.assertEqual(progress["vae"]["step"], 0)
        self.assertFalse(progress["vae"]["running"])

    def test_the_last_line_of_the_log_is_the_step(self):
        directory, patch = self._with_log(
            "vae_train.jsonl",
            [
                {"step": 25, "loss": 1.4},
                {"step": 50, "loss": 1.1},
                {"step": 75, "loss": 0.9},
            ],
        )

        with patch:
            progress = runner.training_progress()

        self.assertEqual(progress["vae"]["step"], 75)
        self.assertAlmostEqual(progress["vae"]["loss"], 0.9)

    def test_a_log_that_was_touched_moments_ago_is_a_running_run(self):
        directory, patch = self._with_log("vae_train.jsonl", [{"step": 10, "loss": 1.0}])

        with patch:
            progress = runner.training_progress()

        # The file was written a moment ago, so the run is still going on.
        self.assertTrue(progress["vae"]["running"])

    def test_a_corrupt_log_does_not_break_the_status(self):
        directory = Path(tempfile.mkdtemp())
        logs = directory / "genyx" / "checkpoints"
        logs.mkdir(parents=True)
        (logs / "vae_train.jsonl").write_text("not json at all\n")

        with mock.patch.object(runner, "PROJECT_ROOT", directory):
            progress = runner.training_progress()

        self.assertEqual(progress["vae"]["step"], 0)


class TestStatus(unittest.TestCase):
    def test_the_status_says_whether_the_weights_are_there(self):
        directory = Path(tempfile.mkdtemp())

        with mock.patch.object(runner, "PROJECT_ROOT", directory):
            state = runner.status()

        self.assertFalse(state["ready"])
        self.assertFalse(state["vaeCheckpoint"])
        self.assertFalse(state["diffusionCheckpoint"])

    def test_the_status_carries_the_training_progress(self):
        """A tab that is waiting for weights should say how long for."""

        directory = Path(tempfile.mkdtemp())

        with mock.patch.object(runner, "PROJECT_ROOT", directory):
            state = runner.status()

        self.assertIn("training", state)
        self.assertIn("vae", state["training"])
        self.assertIn("diffusion", state["training"])


if __name__ == "__main__":
    unittest.main()
