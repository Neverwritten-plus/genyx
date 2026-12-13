"""Tests for the free GPU path the web app uses.

Nothing here reaches the network. The tests cover the decisions that decide
*where* a clip came from and *what* was asked for, because a mistake there
produces a clip that is quietly wrong rather than an error.
"""

from __future__ import annotations

import unittest
from unittest import mock

from honey_vision import space_generate
from honey_vision.runner import remote_status


class TestRemoteStatus(unittest.TestCase):
    def test_a_space_that_answers_is_reported_as_available(self):
        with mock.patch(
            "honey_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        ):
            status = remote_status()

        self.assertTrue(status["available"])
        self.assertEqual(status["space"], "a-space.hf.space")
        self.assertEqual(status["error"], "")

    def test_a_space_that_cannot_be_reached_is_reported_as_unavailable(self):
        with mock.patch(
            "honey_vision.remote_space.describe",
            side_effect=OSError("no such host"),
        ):
            status = remote_status()

        self.assertFalse(status["available"])
        self.assertIn("no such host", status["error"])

    def test_the_hardware_is_named(self):
        """A run that cannot say where it ran is not evidence."""

        with mock.patch(
            "honey_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": []},
        ):
            status = remote_status()

        self.assertIn("A10G", status["hardware"])
        self.assertIn("ZeroGPU", status["hardware"])

    def test_the_weights_are_described_as_the_upstream_ones(self):
        with mock.patch(
            "honey_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": []},
        ):
            status = remote_status()

        self.assertIn("upstream open weights", status["weights"])


class TestGenerateClip(unittest.TestCase):
    def _endpoint(self, requires_image=False):
        from honey_vision.remote_space import Endpoint

        params = [
            {"id": 0, "type": "textbox", "label": "Prompt", "default": ""},
            {"id": 1, "type": "slider", "label": "Inference Steps", "default": 4,
             "minimum": 1, "maximum": 8},
        ]
        if requires_image:
            params.insert(
                0,
                {"id": 0, "type": "image", "label": "Input Image", "default": None},
            )
        return Endpoint(api_name="generate_video", fn_index=1, params=params)

    def test_a_clip_is_downloaded_and_the_report_says_where_it_came_from(self):
        endpoint = self._endpoint()

        with mock.patch(
            "honey_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        ), mock.patch(
            "honey_vision.remote_space.find_endpoints",
            return_value={"generate_video": endpoint},
        ), mock.patch(
            "honey_vision.remote_space.run",
            return_value=[{"video": "/tmp/clip.mp4"}],
        ), mock.patch(
            "honey_vision.remote_space.download_file",
            return_value=None,
        ):
            report = space_generate.generate_clip(
                prompt="a wave",
                output="/tmp/out.mp4",
                space_id="a/space",
                steps=8,
            )

        self.assertEqual(report["space"], "a-space.hf.space")
        self.assertEqual(report["space_id"], "a/space")
        self.assertEqual(report["prompt"], "a wave")
        self.assertEqual(report["steps"], 8)
        self.assertFalse(report["local"])

    def test_the_clip_is_never_described_as_a_honey_trained_one(self):
        endpoint = self._endpoint()

        with mock.patch(
            "honey_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        ), mock.patch(
            "honey_vision.remote_space.find_endpoints",
            return_value={"generate_video": endpoint},
        ), mock.patch(
            "honey_vision.remote_space.run",
            return_value=[{"video": "/tmp/clip.mp4"}],
        ), mock.patch(
            "honey_vision.remote_space.download_file",
            return_value=None,
        ):
            report = space_generate.generate_clip(
                prompt="a wave",
                output="/tmp/out.mp4",
                space_id="a/space",
            )

        self.assertIn("upstream open weights", report["weights"])
        self.assertNotIn("honey", report["weights"].lower())

    def test_an_empty_prompt_is_refused(self):
        with self.assertRaises(ValueError):
            space_generate.generate_clip(prompt="   ", output="/tmp/out.mp4")

    def test_a_space_that_needs_a_frame_says_so(self):
        endpoint = self._endpoint(requires_image=True)

        with mock.patch(
            "honey_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        ), mock.patch(
            "honey_vision.remote_space.find_endpoints",
            return_value={"generate_video": endpoint},
        ):
            with self.assertRaises(ValueError):
                space_generate.generate_clip(
                    prompt="a wave",
                    output="/tmp/out.mp4",
                    space_id="a/space",
                )


if __name__ == "__main__":
    unittest.main()
