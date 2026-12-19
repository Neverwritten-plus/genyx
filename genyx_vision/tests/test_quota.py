"""Tests for what is remembered about the shared free GPU quota.

The free GPU Spaces are free to call, but the quota they draw on runs out.
A status check that only asks whether the Space is up will say yes while the
quota is spent, and the studio will then offer a backend that cannot produce
anything. These tests cover the memory of what happened, because it is the
only thing that can tell the two apart.

Nothing here touches the network, and the state is written to a temporary
directory, so the machine's own state is never disturbed.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from genyx_vision import quota
from genyx_vision.runner import remote_status


class TestQuotaState(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        patcher = mock.patch.object(
            quota, "STATE_PATH", self.directory / "quota.json"
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_nothing_is_known_to_begin_with(self):
        state = quota.quota_state("a/space")

        self.assertFalse(state["known"])
        self.assertFalse(state["exhausted"])

    def test_a_spent_quota_is_remembered(self):
        quota.note_exhausted("a/space", "You have exceeded your ZeroGPU runs limit")

        state = quota.quota_state("a/space")

        self.assertTrue(state["known"])
        self.assertTrue(state["exhausted"])
        self.assertIn("ZeroGPU", state["message"])

    def test_a_success_clears_the_memory(self):
        """A Space that answers has quota, whatever it had before."""

        quota.note_exhausted("a/space", "no quota")
        quota.note_success("a/space")

        state = quota.quota_state("a/space")

        self.assertTrue(state["known"])
        self.assertFalse(state["exhausted"])
        self.assertEqual(state["message"], "")

    def test_the_state_of_one_space_does_not_affect_another(self):
        quota.note_exhausted("a/space", "no quota")

        self.assertFalse(quota.quota_state("another/space")["exhausted"])

    def test_an_old_failure_is_not_a_statement_about_the_present(self):
        """The quota is refilled over time, so old news is stale news."""

        quota.note_exhausted("a/space", "no quota")

        with mock.patch.object(quota, "TTL_SECONDS", 0):
            state = quota.quota_state("a/space")

        self.assertTrue(state["known"])
        self.assertFalse(state["exhausted"])
        self.assertTrue(state["stale"])

    def test_the_quota_message_is_recognised(self):
        self.assertTrue(
            quota.is_quota_message(
                "You have exceeded your ZeroGPU runs limit. Authenticate ..."
            )
        )
        self.assertFalse(
            quota.is_quota_message("this Space generates video from a starting frame")
        )


class TestRemoteStatusWithQuota(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        patcher = mock.patch.object(
            quota, "STATE_PATH", self.directory / "quota.json"
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _describe(self):
        return mock.patch(
            "genyx_vision.remote_space.describe",
            return_value={"host": "a-space.hf.space", "endpoints": ["generate_video"]},
        )

    def test_a_spent_quota_is_reported_as_spent(self):
        quota.note_exhausted("upsampler/wan-2-2-5b-video", "no quota left")

        with self._describe():
            status = remote_status()

        self.assertEqual(status["quota"], "spent")
        self.assertIn("no quota left", status["error"])

    def test_an_unknown_quota_says_so(self):
        with self._describe():
            status = remote_status()

        self.assertEqual(status["quota"], "unknown")
        self.assertEqual(status["error"], "")

    def test_a_restored_quota_is_reported_as_restored(self):
        quota.note_exhausted("upsampler/wan-2-2-5b-video", "no quota left")
        quota.note_success("upsampler/wan-2-2-5b-video")

        with self._describe():
            status = remote_status()

        self.assertEqual(status["quota"], "restored")


if __name__ == "__main__":
    unittest.main()
