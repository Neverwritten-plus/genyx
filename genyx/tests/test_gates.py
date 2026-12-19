"""Tests for the quality gate.

A gate is only worth having if it fails when it should. The tests here make
videos that are broken in each of the ways a generator breaks them — too
short, the wrong length, a still image with a video extension, a file that
is not a video at all — and check that each one is caught.

Nothing here needs a GPU or a model: the gates read files.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from genyx import gates
from genyx.media import write_video


class GateFixture(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())

    def _write(self, frames: np.ndarray, fps: int = 12, name: str = "clip.mp4") -> Path:
        path = self.directory / name
        write_video(path, frames, fps=fps)
        return path


class TestHealthyVideo(GateFixture):
    def _moving(self, count: int = 12, size: int = 64) -> np.ndarray:
        """A clip with something moving in it."""

        frames = np.zeros((count, size, size, 3), dtype=np.uint8)
        for index in range(count):
            frames[index, :, :, 0] = (index * 17) % 256
            frames[index, index % size, :, 1] = 200
        return frames

    def test_a_healthy_video_passes_every_check(self):
        path = self._write(self._moving())

        report = gates.validate_video(path, frames=12, fps=12, size=(64, 64))

        self.assertTrue(report.passed, report.summary())
        self.assertEqual(report.failures, [])

    def test_every_check_is_reported(self):
        path = self._write(self._moving())

        report = gates.validate_video(path)

        names = {check.name for check in report.checks}
        self.assertIn("decodes", names)
        self.assertIn("not_blank", names)
        self.assertIn("has_motion", names)

    def test_a_healthy_video_reports_its_own_geometry(self):
        path = self._write(self._moving(count=8))

        report = gates.validate_video(path)

        values = {check.name: check.value for check in report.checks}
        self.assertEqual(values["frame_rate"], 12.0)
        self.assertEqual(values["resolution"], [64, 64])


class TestBrokenVideos(GateFixture):
    def _moving(self, count: int = 12, size: int = 64) -> np.ndarray:
        frames = np.zeros((count, size, size, 3), dtype=np.uint8)
        for index in range(count):
            frames[index, :, :, 0] = (index * 17) % 256
            frames[index, index % size, :, 1] = 200
        return frames

    def _still(self, count: int = 10, size: int = 64) -> np.ndarray:
        """A picture with detail in it that never changes."""

        frame = np.zeros((size, size, 3), dtype=np.uint8)
        frame[:, :, 0] = np.linspace(0, 255, size, dtype=np.uint8)[None, :]
        frame[:, :, 1] = np.linspace(0, 255, size, dtype=np.uint8)[:, None]
        return np.repeat(frame[None], count, axis=0)

    def test_a_missing_file_is_caught(self):
        report = gates.validate_video(self.directory / "nothing.mp4")

        self.assertFalse(report.passed)
        self.assertIn("does not exist", report.summary())

    def test_a_file_that_is_not_a_video_is_caught(self):
        path = self.directory / "notavideo.mp4"
        path.write_bytes(b"this is not a video at all, not even close" * 20)

        report = gates.validate_video(path)

        self.assertFalse(report.passed)
        self.assertIn("does not decode", report.summary())

    def test_an_empty_file_is_caught(self):
        path = self.directory / "empty.mp4"
        path.write_bytes(b"")

        report = gates.validate_video(path)

        self.assertFalse(report.passed)

    def test_a_clip_with_the_wrong_number_of_frames_is_caught(self):
        path = self._write(self._moving(count=12))

        report = gates.validate_video(path, frames=24)

        self.assertFalse(report.passed)
        self.assertIn("frame_count", [check.name for check in report.failures])

    def test_a_clip_at_the_wrong_frame_rate_is_caught(self):
        path = self._write(self._moving(), fps=12)

        report = gates.validate_video(path, fps=24)

        self.assertFalse(report.passed)
        self.assertIn("frame_rate", [check.name for check in report.failures])

    def test_a_clip_at_the_wrong_resolution_is_caught(self):
        path = self._write(self._moving())

        report = gates.validate_video(path, size=(128, 128))

        self.assertFalse(report.passed)
        self.assertIn("resolution", [check.name for check in report.failures])

    def test_a_still_image_with_a_video_extension_is_caught(self):
        """The failure that matters most: a clip that never moves."""

        path = self._write(self._still())

        report = gates.validate_video(path)

        self.assertFalse(report.passed)
        self.assertIn("has_motion", [check.name for check in report.failures])

    def test_a_blank_clip_is_caught(self):
        blank = np.zeros((10, 64, 64, 3), dtype=np.uint8)
        path = self._write(blank)

        report = gates.validate_video(path)

        self.assertFalse(report.passed)
        self.assertIn("not_blank", [check.name for check in report.failures])

    def test_a_motion_check_can_be_asked_for(self):
        """A still clip is a legitimate still, when the caller says so."""

        path = self._write(self._still())

        report = gates.validate_video(path, require_motion=False)

        self.assertTrue(report.passed, report.summary())


class TestProbe(GateFixture):
    def test_probe_reports_the_geometry_of_a_file(self):
        frames = np.zeros((6, 32, 32, 3), dtype=np.uint8)
        frames[:, :, :, 0] = np.arange(32, dtype=np.uint8)[None, None, :]
        path = self._write(frames, fps=10)

        result = gates.probe(path)

        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 6)
        self.assertEqual(result["width"], 32)
        self.assertEqual(result["height"], 32)
        self.assertAlmostEqual(result["fps"], 10.0, places=1)

    def test_probe_says_why_a_file_cannot_be_read(self):
        path = self.directory / "junk.mp4"
        path.write_bytes(b"junk" * 100)

        result = gates.probe(path)

        self.assertFalse(result["ok"])
        self.assertTrue(result["reason"])


if __name__ == "__main__":
    unittest.main()
