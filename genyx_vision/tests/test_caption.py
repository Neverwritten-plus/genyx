"""Tests for the fine-tuning data pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from genyx_vision.caption import BlipCaptioner, FolderCaptioner, caption_videos, find_videos
from genyx_vision.dataset import read_metadata


class StubCaptioner:
    """A captioner that writes what the test tells it to write."""

    def __init__(self, text: str = "a person moving"):
        self.text = text
        self.calls: list[str] = []

    def caption(self, frames, relative_path: str = "") -> str:
        self.calls.append(relative_path)
        return self.text


def write_clip(path: Path, frames: int = 6, size: int = 32) -> None:
    from genyx.media import write_video

    array = np.stack(
        [np.full((size, size, 3), index * 20 % 255, dtype=np.uint8) for index in range(frames)]
    )
    write_video(path, array, fps=8)


class TestFolderCaptioner(unittest.TestCase):
    def test_the_folder_name_becomes_the_caption(self):
        captioner = FolderCaptioner(Path("/videos"))

        caption = captioner.caption([], "playing_guitar/clip_01.mp4")

        self.assertEqual(caption, "playing guitar")

    def test_a_clip_without_a_folder_has_no_caption(self):
        captioner = FolderCaptioner(Path("/videos"))

        self.assertEqual(captioner.caption([], ""), "")


class TestCaptionVideos(unittest.TestCase):
    def test_every_clip_gets_a_row(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_clip(root / "playing_guitar" / "a.mp4")
            write_clip(root / "playing_guitar" / "b.mp4")
            write_clip(root / "swimming" / "c.mp4")

            captioner = StubCaptioner("a person moving")
            metadata = caption_videos(root, captioner=captioner)
            rows = read_metadata(metadata)

            self.assertEqual(len(rows), 3)
            self.assertEqual(len(captioner.calls), 3)
            self.assertTrue(all(caption == "a person moving" for caption, _ in rows))
            self.assertIn("playing_guitar/a.mp4", [path for _, path in rows])

    def test_a_broken_clip_does_not_stop_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_clip(root / "good" / "a.mp4")
            (root / "bad").mkdir()
            (root / "bad" / "broken.mp4").write_bytes(b"not a video")

            metadata = caption_videos(root, captioner=StubCaptioner("a clip"))
            rows = read_metadata(metadata)

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][1], "good/a.mp4")

    def test_the_limit_is_respected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(3):
                write_clip(root / "clips" / f"{index}.mp4")

            metadata = caption_videos(
                root, captioner=StubCaptioner("a clip"), max_videos=2
            )

            self.assertEqual(len(read_metadata(metadata)), 2)

    def test_videos_are_found_recursively(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_clip(root / "a" / "b" / "one.mp4")

            self.assertEqual(len(find_videos(root)), 1)


class TestBlipCaptionerIsLazy(unittest.TestCase):
    def test_the_image_model_is_not_loaded_until_it_is_needed(self):
        captioner = BlipCaptioner()

        self.assertIsNone(captioner._model)
        self.assertIsNone(captioner._processor)


if __name__ == "__main__":
    unittest.main()
