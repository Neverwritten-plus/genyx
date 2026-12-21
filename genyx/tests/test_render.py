"""Tests for the timeline compositor.

The compositor turns the studio's own clip list into one video file. These
tests check the parts that are easy to get wrong: that the plan is refused
when it does not describe a render, that the written file has the length
the plan asked for, that text and audio survive the trip, and that the
source media is never touched.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from genyx import render as reel_render
from genyx.media import write_video


def _frames(count: int, width: int = 64, height: int = 48) -> np.ndarray:
    array = np.zeros((count, height, width, 3), dtype=np.uint8)
    for index in range(count):
        array[index][:, :, 0] = (index * 20) % 255
        array[index][:, :, 1] = 40
        array[index][:, :, 2] = 90
    return array


def _video_clip(asset_id: str, start: float, duration: float) -> dict:
    return {
        "id": f"clip_{asset_id}",
        "kind": "video",
        "assetId": asset_id,
        "name": "source",
        "start": start,
        "duration": duration,
        "inPoint": 0.0,
        "speed": 1.0,
        "scale": 1.0,
        "x": 0.0,
        "y": 0.0,
        "rotation": 0.0,
        "crop": {"top": 0.0, "right": 0.0, "bottom": 0.0, "left": 0.0},
        "opacity": 1.0,
        "fit": "cover",
        "filter": {
            "brightness": 1.0,
            "contrast": 1.0,
            "saturation": 1.0,
            "blur": 0.0,
        },
        "volume": 1.0,
        "text": "",
        "fontSize": 0.09,
        "color": "#ffffff",
        "bold": True,
        "animation": "none",
    }


def _text_clip(start: float, duration: float, text: str) -> dict:
    clip = _video_clip("none", start, duration)
    clip.update({"id": "text_1", "kind": "text", "text": text})
    clip.pop("assetId")
    return clip


def _image_clip(asset_id: str, start: float, duration: float) -> dict:
    clip = _video_clip(asset_id, start, duration)
    clip.update({"id": f"clip_{asset_id}", "kind": "image"})
    return clip


def _audio_clip(asset_id: str, start: float, duration: float) -> dict:
    clip = _video_clip(asset_id, start, duration)
    clip.update({"id": f"clip_{asset_id}", "kind": "audio"})
    return clip


def _picture(path: Path, colour: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> Path:
    from PIL import Image

    Image.new("RGB", size, colour).save(path)
    return path


def _sound(path: Path, seconds: float = 1.0, rate: int = 22050) -> Path:
    import wave

    count = int(rate * seconds)
    tone = (np.sin(np.linspace(0, 2 * np.pi * 440, count)) * 8000).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(tone.tobytes())
    return path


class PlanTests(unittest.TestCase):
    def test_a_plan_needs_a_canvas(self):
        with self.assertRaises(reel_render.RenderPlanError):
            reel_render.parse_plan({"width": 0, "height": 720, "fps": 30}, Path("/tmp"))

    def test_an_empty_plan_is_refused(self):
        with self.assertRaises(reel_render.RenderPlanError):
            reel_render.parse_plan(
                {"width": 320, "height": 240, "fps": 30, "clips": []}, Path("/tmp")
            )

    def test_a_plan_must_be_an_object(self):
        with self.assertRaises(reel_render.RenderPlanError):
            reel_render.parse_plan([1, 2, 3], Path("/tmp"))

    def test_the_duration_comes_from_the_clips(self):
        plan = reel_render.parse_plan(
            {
                "width": 320,
                "height": 240,
                "fps": 30,
                "clips": [_video_clip("a", 1.0, 2.0), _video_clip("b", 4.0, 1.5)],
            },
            Path("/tmp"),
        )
        self.assertAlmostEqual(plan.duration, 5.5)

    def test_a_plan_longer_than_the_limit_is_refused(self):
        with self.assertRaises(reel_render.RenderPlanError):
            reel_render.parse_plan(
                {
                    "width": 320,
                    "height": 240,
                    "fps": 30,
                    "clips": [_video_clip("a", 0.0, 700.0)],
                },
                Path("/tmp"),
            )


class RenderTests(unittest.TestCase):
    def test_a_render_has_the_length_the_plan_asked_for(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = write_video(base / "source.mp4", _frames(24), fps=12)
            plan = reel_render.parse_plan(
                {
                    "width": 64,
                    "height": 48,
                    "fps": 12,
                    "clips": [_video_clip("asset_1", 0.0, 2.0)],
                    "media": {"asset_1": source.name},
                },
                base,
            )
            out = base / "out.mp4"
            report = reel_render.render(plan, base, out)

            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 0)
            self.assertEqual(report["frames"], 24)
            self.assertAlmostEqual(report["duration"], 2.0, places=3)

            import av

            with av.open(str(out)) as container:
                stream = container.streams.video[0]
                frames = sum(1 for _ in container.decode(stream))
            self.assertEqual(frames, 24)

    def test_the_source_file_is_not_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = write_video(base / "source.mp4", _frames(12), fps=12)
            before = hashlib.sha256(source.read_bytes()).hexdigest()
            plan = reel_render.parse_plan(
                {
                    "width": 64,
                    "height": 48,
                    "fps": 12,
                    "clips": [_video_clip("asset_1", 0.0, 1.0)],
                    "media": {"asset_1": source.name},
                },
                base,
            )
            reel_render.render(plan, base, base / "out.mp4")
            after = hashlib.sha256(source.read_bytes()).hexdigest()
            self.assertEqual(before, after)

    def test_text_is_drawn_over_the_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = write_video(base / "source.mp4", _frames(12), fps=12)
            plan = reel_render.parse_plan(
                {
                    "width": 64,
                    "height": 48,
                    "fps": 12,
                    "clips": [
                        _video_clip("asset_1", 0.0, 1.0),
                        _text_clip(0.0, 1.0, "hello"),
                    ],
                    "media": {"asset_1": source.name},
                },
                base,
            )
            out = base / "out.mp4"
            reel_render.render(plan, base, out)
            self.assertTrue(out.exists())

    def test_a_plan_cannot_reach_outside_its_own_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            clip = _video_clip("asset_1", 0.0, 1.0)
            plan = reel_render.parse_plan(
                {
                    "width": 64,
                    "height": 48,
                    "fps": 12,
                    "clips": [clip],
                    "media": {"asset_1": "../secret.mp4"},
                },
                base,
            )
            with self.assertRaises(reel_render.RenderPlanError):
                reel_render._source_for(clip, plan, base)

    def test_an_image_is_held_on_the_screen(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            picture = _picture(base / "still.png", (20, 120, 200))
            plan = reel_render.parse_plan(
                {
                    "width": 64,
                    "height": 48,
                    "fps": 12,
                    "clips": [_image_clip("asset_1", 0.0, 1.0)],
                    "media": {"asset_1": picture.name},
                },
                base,
            )
            out = base / "out.mp4"
            report = reel_render.render(plan, base, out)

            self.assertTrue(out.exists())
            self.assertEqual(report["frames"], 12)

            import av

            with av.open(str(out)) as container:
                frames = [
                    frame.to_ndarray(format="rgb24")
                    for frame in container.decode(container.streams.video[0])
                ]
            self.assertTrue(frames)
            middle = frames[len(frames) // 2]
            # The picture is blue-ish, so the blue channel is well above red.
            self.assertGreater(int(middle[..., 2].mean()), int(middle[..., 0].mean()) + 20)

    def test_a_timeline_of_only_audio_still_makes_a_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sound = _sound(base / "tone.wav", seconds=1.0)
            plan = reel_render.parse_plan(
                {
                    "width": 64,
                    "height": 48,
                    "fps": 12,
                    "clips": [_audio_clip("asset_1", 0.0, 1.0)],
                    "media": {"asset_1": sound.name},
                },
                base,
            )
            out = base / "out.mp4"
            reel_render.render(plan, base, out)

            self.assertTrue(out.exists())

            import av

            with av.open(str(out)) as container:
                self.assertIsNotNone(container.streams.audio)
                self.assertTrue(container.streams.audio)

    def test_progress_is_reported(self):
        seen: list[float] = []
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = write_video(base / "source.mp4", _frames(12), fps=12)
            plan = reel_render.parse_plan(
                {
                    "width": 64,
                    "height": 48,
                    "fps": 12,
                    "clips": [_video_clip("asset_1", 0.0, 1.0)],
                    "media": {"asset_1": source.name},
                },
                base,
            )
            reel_render.render(plan, base, base / "out.mp4", progress=seen.append)
        self.assertTrue(seen)
        self.assertLessEqual(max(seen), 1.0)
        self.assertGreater(max(seen), 0.0)


class CommandLineTests(unittest.TestCase):
    def test_the_command_reports_a_bad_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            plan_path = base / "plan.json"
            plan_path.write_text(json.dumps({"width": 0}), encoding="utf-8")
            code = reel_render.main(
                ["--plan", str(plan_path), "--out", str(base / "out.mp4")]
            )
            self.assertEqual(code, 2)

    def test_the_command_renders_a_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = write_video(base / "source.mp4", _frames(12), fps=12)
            plan_path = base / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "width": 64,
                        "height": 48,
                        "fps": 12,
                        "clips": [_video_clip("asset_1", 0.0, 1.0)],
                        "media": {"asset_1": source.name},
                    }
                ),
                encoding="utf-8",
            )
            out = base / "out.mp4"
            code = reel_render.main(["--plan", str(plan_path), "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
