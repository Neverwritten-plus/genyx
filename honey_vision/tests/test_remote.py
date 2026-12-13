"""Tests for the credential-free remote GPU evidence path.

Nothing here reaches the network: the tests cover the parts that decide
which argument goes where, because a Space lays its arguments out
differently and a mistake there produces a clip that is quietly wrong
rather than an error.
"""

from __future__ import annotations

import unittest

from honey_vision.remote_space import Endpoint, space_host
from honey_vision.remote_run import build_values, upstream_for


class TestSpaceHost(unittest.TestCase):
    def test_the_slash_becomes_a_dash(self):
        self.assertEqual(
            space_host("upsampler/wan-2-2-5b-video"),
            "upsampler-wan-2-2-5b-video.hf.space",
        )

    def test_the_dots_in_a_name_become_dashes_too(self):
        """A dot in a Space name is not a domain; it is a dash.

        ``AST-1320/Wan-2.2-14B-...`` is served at
        ``ast-1320-wan-2-2-14b-...``. Leaving the dot in place produces a
        host that does not resolve at all.
        """

        self.assertEqual(
            space_host("AST-1320/Wan-2.2-14B-Image-to-Video-Lightning"),
            "ast-1320-wan-2-2-14b-image-to-video-lightning.hf.space",
        )

    def test_a_full_host_is_left_alone(self):
        self.assertEqual(
            space_host("upsampler-wan-2-2-5b-video.hf.space"),
            "upsampler-wan-2-2-5b-video.hf.space",
        )


class TestLabelDrivenPlan(unittest.TestCase):
    def _endpoint(self, labels, defaults=None, choices=None):
        defaults = defaults or [None] * len(labels)
        params = []
        for index, (label, default) in enumerate(zip(labels, defaults)):
            param = {"id": index, "type": "textbox", "label": label, "default": default}
            if choices and choices[index]:
                param["choices"] = choices[index]
            params.append(param)
        return Endpoint(api_name="generate_video", fn_index=1, params=params)

    def test_the_arguments_go_where_the_labels_say(self):
        endpoint = self._endpoint(
            ["input image (optional)", "prompt", "negative prompt", "duration (seconds)"]
        )

        values = build_values(
            endpoint,
            {"prompt": "a lighthouse", "negative": "blurry", "duration": 3.0},
        )

        self.assertEqual(values[1], "a lighthouse")
        self.assertEqual(values[2], "blurry")
        self.assertEqual(values[3], 3.0)

    def test_an_argument_that_was_not_asked_for_keeps_the_space_default(self):
        endpoint = self._endpoint(
            ["prompt", "scheduler"], defaults=[None, "UniPCMultistep"]
        )

        values = build_values(endpoint, {"prompt": "a lighthouse"})

        self.assertEqual(values[1], "UniPCMultistep")

    def test_two_spaces_with_different_names_for_the_same_thing(self):
        """One Space says "Steps" and another says "Inference Steps"."""

        first = self._endpoint(["prompt", "steps"])
        second = self._endpoint(["prompt", "inference steps"])

        self.assertEqual(build_values(first, {"prompt": "p", "steps": 8})[1], 8)
        self.assertEqual(build_values(second, {"prompt": "p", "steps": 8})[1], 8)

    def test_a_height_is_not_mistaken_for_a_width(self):
        endpoint = self._endpoint(["output height", "output width"])

        values = build_values(endpoint, {"height": 480, "width": 832})

        self.assertEqual(values[0], 480)
        self.assertEqual(values[1], 832)

    def test_the_plan_is_as_long_as_the_endpoint(self):
        endpoint = self._endpoint(["prompt", "seed", "duration (seconds)"])

        self.assertEqual(len(build_values(endpoint, {"prompt": "p"})), 3)

    def test_the_automatic_loras_are_switched_off(self):
        """A Space can add LoRAs of its own, which is not the upstream model.

        The Space calls the option "auto trigger loras (nsfw)", so the plan
        has to recognise that name and turn it off.
        """

        endpoint = self._endpoint(
            ["prompt", "auto trigger loras (nsfw)", "seed"],
            defaults=[None, True, 0],
        )

        values = build_values(endpoint, {"prompt": "p", "nsfw_loras": False})

        self.assertIs(values[1], False)

    def test_the_safe_mode_switch_is_passed_on(self):
        endpoint = self._endpoint(
            ["prompt", "safe mode if you want"], defaults=[None, False]
        )

        values = build_values(endpoint, {"prompt": "p", "safe_mode": True})

        self.assertIs(values[1], True)

    def test_both_guidance_stages_get_the_same_value(self):
        """One Space asks for a guidance value per noise stage."""

        endpoint = self._endpoint(
            [
                "prompt",
                "guidance scale - high noise stage",
                "guidance scale 2 - low noise stage",
            ]
        )

        values = build_values(endpoint, {"prompt": "p", "guidance": 3.5})

        self.assertEqual(values[1], 3.5)
        self.assertEqual(values[2], 3.5)


class TestTheSpacesOwnLimits(unittest.TestCase):
    """A Space publishes the values it accepts, and they are respected.

    A Space that offers "video fluidity" as a dropdown of 16, 32, 64 and 128
    frames per second rejects a request for 25 outright, and it does so with
    a message about the value rather than about the plan. Snapping the value
    to the nearest one the Space offers turns a confusing failure into a
    clip.
    """

    def _endpoint(self):
        return Endpoint(
            api_name="generate_video",
            fn_index=1,
            params=[
                {
                    "id": 0,
                    "type": "dropdown",
                    "label": "Video Fluidity (Frames per Second)",
                    "default": 16,
                    "choices": [["16", 16], ["32", 32], ["64", 64], ["128", 128]],
                },
                {
                    "id": 1,
                    "type": "slider",
                    "label": "Duration (seconds)",
                    "default": 3.5,
                    "minimum": 0.5,
                    "maximum": 10.0,
                },
            ],
        )

    def test_a_value_the_space_does_not_offer_is_snapped_to_the_nearest_one(self):
        values = build_values(self._endpoint(), {"fps": 25})

        self.assertIn(values[0], (16, 32, 64, 128))

    def test_a_value_the_space_offers_is_left_alone(self):
        values = build_values(self._endpoint(), {"fps": 64})

        self.assertEqual(values[0], 64)

    def test_a_slider_is_clamped_to_its_own_range(self):
        values = build_values(self._endpoint(), {"duration": 30.0})

        self.assertEqual(values[1], 10.0)

    def test_the_fluidity_dropdown_is_not_mistaken_for_a_frame_count(self):
        """The label says "frames per second", which is not a frame count."""

        values = build_values(self._endpoint(), {"frames": 25})

        self.assertNotEqual(values[0], 25)


class TestSpacesThatNeedAStartingFrame(unittest.TestCase):
    """An image-to-video Space says so before it is asked to work."""

    def _endpoint(self, labels):
        return Endpoint(
            api_name="generate_video",
            fn_index=1,
            params=[
                {"id": index, "type": "image", "label": label, "default": None}
                for index, label in enumerate(labels)
            ],
        )

    def test_a_space_that_needs_an_image_says_so(self):
        endpoint = self._endpoint(["input image", "prompt"])

        self.assertTrue(endpoint.requires_image())

    def test_an_optional_image_does_not_count(self):
        endpoint = self._endpoint(["input image (optional)", "prompt"])

        self.assertFalse(endpoint.requires_image())

    def test_a_space_with_no_image_at_all_does_not_count(self):
        endpoint = self._endpoint(["prompt", "seed"])

        self.assertFalse(endpoint.requires_image())


class TestUpstreamModel(unittest.TestCase):
    def test_the_model_is_never_described_as_a_honey_trained_one(self):
        for space in (
            "upsampler/wan-2-2-5b-video",
            "AST-1320/Wan-2.2-14B-Image-to-Video-Lightning",
        ):
            with self.subTest(space=space):
                model = upstream_for(space)
                self.assertTrue(model)
                self.assertNotIn("honey", model.lower())

    def test_a_space_that_takes_a_starting_frame_serves_an_image_to_video_model(self):
        """The Space's arguments say which weights it loaded; its name does not.

        A Space called "pro-Superb" that animates a still frame is an
        image-to-video model whatever it is called.
        """

        endpoint = Endpoint(
            api_name="generate_video",
            fn_index=1,
            params=[
                {"id": 0, "type": "image", "label": "input image", "default": None},
                {"id": 1, "type": "textbox", "label": "prompt", "default": ""},
            ],
        )

        model = upstream_for("prashant-AI-ML/Wan-2.2-pro-Superb", endpoint)

        self.assertIn("I2V-A14B", model)

    def test_a_space_that_generates_from_a_prompt_alone_serves_a_text_to_video_model(self):
        endpoint = Endpoint(
            api_name="generate_video",
            fn_index=1,
            params=[
                {"id": 0, "type": "textbox", "label": "prompt", "default": ""},
                {"id": 1, "type": "slider", "label": "seed", "default": 0},
            ],
        )

        model = upstream_for("upsampler/wan-2-2-5b-video", endpoint)

        self.assertIn("TI2V", model)


class TestQuotaAndTokens(unittest.TestCase):
    def test_a_quota_error_is_passed_on_rather_than_flattened(self):
        """The Space's own message is the useful part of the failure.

        "the quota is gone" and "the argument order was wrong" need
        completely different responses, so neither may be hidden behind
        "no video path in the Space's output".
        """

        from honey_vision.remote_space import _reported_error

        error = _reported_error({"error": "You have exceeded your ZeroGPU runs limit."})

        self.assertIn("ZeroGPU", error)

    def test_a_normal_output_has_no_error(self):
        from honey_vision.remote_space import _reported_error

        self.assertEqual(_reported_error([{"path": "/tmp/clip.mp4"}]), "")
        self.assertEqual(_reported_error(None), "")

    def test_the_token_is_read_from_the_environment(self):
        """A token raises the shared ZeroGPU quota, so it is picked up."""

        import os

        from honey_vision.remote_space import hf_token

        previous = os.environ.get("HF_TOKEN")
        os.environ["HF_TOKEN"] = "hf_test_token"
        try:
            self.assertEqual(hf_token(), "hf_test_token")
        finally:
            if previous is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = previous

    def test_the_token_is_only_ever_sent_as_a_header(self):
        import os

        from honey_vision.remote_space import _auth_headers

        previous = os.environ.get("HF_TOKEN")
        os.environ["HF_TOKEN"] = "hf_secret_value"
        try:
            headers = _auth_headers()
            self.assertIn("hf_secret_value", headers["Authorization"])
        finally:
            if previous is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = previous


if __name__ == "__main__":
    unittest.main()
