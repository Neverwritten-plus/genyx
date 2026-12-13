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
    def _endpoint(self, labels, defaults=None):
        defaults = defaults or [None] * len(labels)
        return Endpoint(
            api_name="generate_video",
            fn_index=1,
            params=[
                {"id": index, "type": "textbox", "label": label, "default": default}
                for index, (label, default) in enumerate(zip(labels, defaults))
            ],
        )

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
