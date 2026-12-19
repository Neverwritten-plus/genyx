"""Tests for the free GPU path the web app uses.

Nothing here reaches the network. The tests cover the decisions that decide
*where* a clip came from and *what* was asked for, because a mistake there
produces a clip that is quietly wrong rather than an error.
"""

from __future__ import annotations

import unittest
from unittest import mock

from genyx_vision import remote_space, space_generate
from genyx_vision.runner import remote_status


def _write_a_clip(space_id: str, remote_path: str, destination):
    """Stand in for the download by writing a real video.

    The quality gate reads the file that was downloaded, so a test that
    mocked the download away would be testing nothing.
    """

    import numpy as np

    from genyx.media import write_video

    frames = np.zeros((6, 32, 32, 3), dtype=np.uint8)
    frames[:, :, :, 0] = np.linspace(0, 255, 32, dtype=np.uint8)[None, None, :]
    frames[1:, :, :, 1] = 80
    write_video(destination, frames, fps=12)
    return destination


class TestRunToken(unittest.TestCase):
    def test_a_token_is_used_only_for_the_run_that_supplied_it(self):
        """A token somebody typed for this run must not outlive it."""

        self.assertEqual(remote_space.hf_token(), "")

        with remote_space.run_token("hf_one_run"):
            self.assertEqual(remote_space.hf_token(), "hf_one_run")

        self.assertEqual(remote_space.hf_token(), "")

    def test_a_token_the_environment_holds_is_used_when_there_is_none(self):
        with mock.patch.dict("os.environ", {"HF_TOKEN": "hf_from_the_machine"}):
            self.assertEqual(remote_space.hf_token(), "hf_from_the_machine")

    def test_a_token_for_this_run_wins_over_the_machine_one(self):
        """Somebody typing a token meant it for this run."""

        with mock.patch.dict("os.environ", {"HF_TOKEN": "hf_from_the_machine"}):
            with remote_space.run_token("hf_for_this_run"):
                self.assertEqual(remote_space.hf_token(), "hf_for_this_run")

    def test_the_token_is_never_written_into_the_report(self):
        endpoint = TestGenerateClip()._endpoint()

        with mock.patch(
            "genyx_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        ), mock.patch(
            "genyx_vision.remote_space.find_endpoints",
            return_value={"generate_video": endpoint},
        ), mock.patch(
            "genyx_vision.remote_space.run",
            return_value=[{"video": "/tmp/clip.mp4"}],
        ), mock.patch(
            "genyx_vision.remote_space.download_file",
            side_effect=_write_a_clip,
        ):
            report = space_generate.generate_clip(
                prompt="a wave",
                output="/tmp/out.mp4",
                space_id="a/space",
                token="hf_secret_token",
            )

        self.assertNotIn("hf_secret_token", str(report))


class TestRemoteStatus(unittest.TestCase):
    def test_a_space_that_answers_is_reported_as_available(self):
        with mock.patch(
            "genyx_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        ):
            status = remote_status()

        self.assertTrue(status["available"])
        self.assertEqual(status["space"], "a-space.hf.space")
        self.assertEqual(status["error"], "")

    def test_a_space_that_cannot_be_reached_is_reported_as_unavailable(self):
        with mock.patch(
            "genyx_vision.remote_space.describe",
            side_effect=OSError("no such host"),
        ):
            status = remote_status()

        self.assertFalse(status["available"])
        self.assertIn("no such host", status["error"])

    def test_the_hardware_is_named(self):
        """A run that cannot say where it ran is not evidence."""

        with mock.patch(
            "genyx_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": []},
        ):
            status = remote_status()

        self.assertIn("A10G", status["hardware"])
        self.assertIn("ZeroGPU", status["hardware"])

    def test_the_weights_are_described_as_the_upstream_ones(self):
        with mock.patch(
            "genyx_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": []},
        ):
            status = remote_status()

        self.assertIn("upstream open weights", status["weights"])


class TestGenerateClip(unittest.TestCase):
    def _endpoint(self, requires_image=False):
        from genyx_vision.remote_space import Endpoint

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
            "genyx_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        ), mock.patch(
            "genyx_vision.remote_space.find_endpoints",
            return_value={"generate_video": endpoint},
        ), mock.patch(
            "genyx_vision.remote_space.run",
            return_value=[{"video": "/tmp/clip.mp4"}],
        ), mock.patch(
            "genyx_vision.remote_space.download_file",
            side_effect=_write_a_clip,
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
            "genyx_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        ), mock.patch(
            "genyx_vision.remote_space.find_endpoints",
            return_value={"generate_video": endpoint},
        ), mock.patch(
            "genyx_vision.remote_space.run",
            return_value=[{"video": "/tmp/clip.mp4"}],
        ), mock.patch(
            "genyx_vision.remote_space.download_file",
            side_effect=_write_a_clip,
        ):
            report = space_generate.generate_clip(
                prompt="a wave",
                output="/tmp/out.mp4",
                space_id="a/space",
            )

        self.assertIn("upstream open weights", report["weights"])
        self.assertNotIn("honey", report["weights"].lower())

    def test_the_prompt_is_expanded_before_it_is_sent(self):
        """A bare sentence renders a bare clip; the engine adds the camera."""

        endpoint = self._endpoint()
        sent = {}

        def capture(space_id, api_name, values, timeout=1800):
            sent["values"] = values
            return [{"video": "/tmp/clip.mp4"}]

        with mock.patch(
            "genyx_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        ), mock.patch(
            "genyx_vision.remote_space.find_endpoints",
            return_value={"generate_video": endpoint},
        ), mock.patch(
            "genyx_vision.remote_space.run",
            side_effect=capture,
        ), mock.patch(
            "genyx_vision.remote_space.download_file",
            side_effect=_write_a_clip,
        ):
            report = space_generate.generate_clip(
                prompt="a woman smiles at the camera",
                output="/tmp/out.mp4",
                space_id="a/space",
            )

        self.assertNotEqual(report["prompt"], report["effective_prompt"])
        self.assertIn("85mm", report["effective_prompt"])
        self.assertEqual(report["prompt_profile"], "portrait")

    def test_the_negative_prompt_keeps_the_cheap_artefacts_out(self):
        endpoint = self._endpoint()

        with mock.patch(
            "genyx_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        ), mock.patch(
            "genyx_vision.remote_space.find_endpoints",
            return_value={"generate_video": endpoint},
        ), mock.patch(
            "genyx_vision.remote_space.run",
            return_value=[{"video": "/tmp/clip.mp4"}],
        ), mock.patch(
            "genyx_vision.remote_space.download_file",
            side_effect=_write_a_clip,
        ):
            report = space_generate.generate_clip(
                prompt="a wave",
                output="/tmp/out.mp4",
                space_id="a/space",
            )

        self.assertIn("plastic skin", report["negative_prompt"])
        self.assertIn("flicker", report["negative_prompt"])

    def test_the_second_pass_is_reported(self):
        """A clip that was refined says so, and a clip that was not says why."""

        endpoint = self._endpoint()

        with mock.patch(
            "genyx_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        ), mock.patch(
            "genyx_vision.remote_space.find_endpoints",
            return_value={"generate_video": endpoint},
        ), mock.patch(
            "genyx_vision.remote_space.run",
            return_value=[{"video": "/tmp/clip.mp4"}],
        ), mock.patch(
            "genyx_vision.remote_space.download_file",
            side_effect=_write_a_clip,
        ):
            report = space_generate.generate_clip(
                prompt="a wave",
                output="/tmp/out.mp4",
                space_id="a/space",
                quality="draft",
            )

        self.assertFalse(report["refine"]["applied"])

    def test_an_empty_prompt_is_refused(self):
        with self.assertRaises(ValueError):
            space_generate.generate_clip(prompt="   ", output="/tmp/out.mp4")

    def test_a_space_that_needs_a_frame_says_so(self):
        endpoint = self._endpoint(requires_image=True)

        with mock.patch(
            "genyx_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        ), mock.patch(
            "genyx_vision.remote_space.find_endpoints",
            return_value={"generate_video": endpoint},
        ):
            with self.assertRaises(ValueError):
                space_generate.generate_clip(
                    prompt="a wave",
                    output="/tmp/out.mp4",
                    space_id="a/space",
                )


class TestSpaceFallback(unittest.TestCase):
    """The list of Spaces is walked until one of them answers."""

    def test_a_space_that_needs_a_frame_is_skipped_without_one(self):
        without = space_generate.available_spaces()
        with_image = space_generate.available_spaces("frame.png")

        self.assertLess(len(without), len(with_image))
        self.assertTrue(
            all(
                entry["space_id"] != "prashant-AI-ML/Wan-2.2-pro-Superb"
                for entry in without
            )
        )

    def test_a_space_with_a_spent_quota_is_skipped(self):
        with mock.patch(
            "genyx_vision.quota.quota_state",
            return_value={"known": True, "exhausted": True, "message": "spent"},
        ):
            self.assertEqual(space_generate.available_spaces(), [])

    def test_a_failing_space_is_recorded_and_the_next_is_tried(self):
        calls = []

        def fake_generate(**kwargs):
            calls.append(kwargs["space_id"])
            if len(calls) == 1:
                raise RuntimeError("the quota for this Space is spent")
            return {"space": "second.hf.space", "space_id": kwargs["space_id"]}

        with mock.patch.object(
            space_generate, "generate_clip", side_effect=fake_generate
        ):
            report = space_generate.generate_clip_any(
                prompt="a wave", output="/tmp/o.mp4", start_image="frame.png"
            )

        self.assertEqual(len(calls), 2)
        self.assertEqual(report["space_id"], calls[1])
        self.assertEqual(report["spaces_tried"], 2)
        self.assertFalse(report["space_attempts"][0]["ok"])

    def test_every_space_failing_is_reported_as_such(self):
        with mock.patch.object(
            space_generate,
            "generate_clip",
            side_effect=RuntimeError("the quota for this Space is spent"),
        ):
            with self.assertRaises(RuntimeError) as caught:
                space_generate.generate_clip_any(
                    prompt="a wave", output="/tmp/o.mp4", start_image="frame.png"
                )

        self.assertIn("Every free GPU Space failed", str(caught.exception))

    def test_no_usable_space_says_what_to_do(self):
        with mock.patch(
            "genyx_vision.quota.quota_state",
            return_value={"known": True, "exhausted": True, "message": "spent"},
        ):
            with self.assertRaises(RuntimeError) as caught:
                space_generate.generate_clip_any(prompt="a wave", output="/tmp/o.mp4")

        self.assertIn("token", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
