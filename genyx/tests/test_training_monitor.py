"""The training monitor has to make the right decisions on its own.

These tests are about the bookkeeping, not about the model: when to stop,
which checkpoint to keep, and whether a restart forgets what the previous
run knew.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from genyx.training_monitor import BestCheckpoint, EarlyStopper


class EarlyStopperTests(unittest.TestCase):
    def test_a_better_score_resets_the_patience(self):
        stopper = EarlyStopper(patience=2, mode="max")
        stopper.update(0.5, 10)
        stopper.update(0.4, 20)
        self.assertFalse(stopper.should_stop)
        stopper.update(0.9, 30)
        self.assertFalse(stopper.should_stop)
        self.assertEqual(stopper.since_improvement, 0)
        self.assertEqual(stopper.best_step, 30)

    def test_it_stops_after_the_patience_runs_out(self):
        stopper = EarlyStopper(patience=2, mode="max")
        stopper.update(1.0, 10)
        stopper.update(0.9, 20)
        self.assertFalse(stopper.should_stop)
        stopper.update(0.8, 30)
        self.assertTrue(stopper.should_stop)

    def test_a_patience_of_zero_never_stops(self):
        stopper = EarlyStopper(patience=0, mode="max")
        for index in range(20):
            stopper.update(1.0 - index * 0.1, index)
        self.assertFalse(stopper.should_stop)

    def test_the_smaller_score_wins_in_min_mode(self):
        stopper = EarlyStopper(patience=1, mode="min")
        self.assertTrue(stopper.update(0.5, 10))
        self.assertFalse(stopper.update(0.6, 20))
        self.assertTrue(stopper.should_stop)

    def test_a_change_smaller_than_the_delta_is_not_an_improvement(self):
        stopper = EarlyStopper(patience=1, min_delta=0.05, mode="max")
        stopper.update(0.50, 10)
        self.assertFalse(stopper.update(0.52, 20))
        self.assertTrue(stopper.should_stop)

    def test_the_counters_survive_a_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            stopper = EarlyStopper(patience=3, mode="max")
            stopper.update(0.7, 100)
            stopper.update(0.6, 200)
            stopper.save_state(path)

            restored = EarlyStopper(patience=3, mode="max")
            restored.restore(json.loads(path.read_text()))
            self.assertEqual(restored.best, 0.7)
            self.assertEqual(restored.best_step, 100)
            self.assertEqual(restored.since_improvement, 1)

    def test_an_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            EarlyStopper(mode="sideways")


class BestCheckpointTests(unittest.TestCase):
    def _write(self, path: Path, text: str) -> Path:
        path.write_text(text, "utf8")
        return path

    def test_the_first_candidate_becomes_the_best(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self._write(root / "step_000010.pt", "ten")
            best = BestCheckpoint(root / "best.pt", mode="max")
            self.assertTrue(best.update(source, 0.5, 10))
            self.assertEqual((root / "best.pt").read_text(), "ten")
            self.assertEqual(best.score, 0.5)

    def test_a_worse_candidate_does_not_replace_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self._write(root / "a.pt", "first")
            second = self._write(root / "b.pt", "second")
            best = BestCheckpoint(root / "best.pt", mode="max")
            best.update(first, 0.9, 10)
            self.assertFalse(best.update(second, 0.4, 20))
            self.assertEqual((root / "best.pt").read_text(), "first")
            self.assertEqual(best.step, 10)

    def test_a_better_candidate_replaces_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self._write(root / "a.pt", "first")
            second = self._write(root / "b.pt", "second")
            best = BestCheckpoint(root / "best.pt", mode="max")
            best.update(first, 0.4, 10)
            self.assertTrue(best.update(second, 0.8, 20))
            self.assertEqual((root / "best.pt").read_text(), "second")

    def test_the_best_score_survives_a_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self._write(root / "a.pt", "first")
            best = BestCheckpoint(root / "best.pt", mode="max")
            best.update(source, 0.9, 10)
            best.save_state(root / "state.json")

            restored = BestCheckpoint(root / "best.pt", mode="max")
            restored.restore_state(root / "state.json")
            self.assertEqual(restored.score, 0.9)
            self.assertEqual(restored.step, 10)
            # A worse candidate still loses after the restart.
            other = self._write(root / "b.pt", "second")
            self.assertFalse(restored.update(other, 0.5, 20))

    def test_a_missing_source_is_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            best = BestCheckpoint(root / "best.pt", mode="max")
            self.assertFalse(best.update(root / "missing.pt", 0.9, 10))
            self.assertIsNone(best.score)


if __name__ == "__main__":
    unittest.main()
