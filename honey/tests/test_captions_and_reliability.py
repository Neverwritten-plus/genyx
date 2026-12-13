"""Tests for the caption library and the training reliability helpers."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from honey.data.captions import (
    ACTION_PARAPHRASES,
    action_name,
    all_caption_variants,
    caption_for,
    paraphrases_for,
)
from honey.training_reliability import (
    CheckpointStore,
    LossGuard,
    file_digest,
    restore_rng_state,
    rng_state,
)


class Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)


class CaptionTests(unittest.TestCase):
    def test_action_name_reads_the_ucf_filename(self):
        self.assertEqual(action_name(Path("v_BasketballDunk_g14_c06.avi")), "BasketballDunk")
        self.assertEqual(action_name(Path("v_ApplyEyeMakeup_g08_c01.avi")), "ApplyEyeMakeup")

    def test_caption_is_stable_for_the_same_clip(self):
        path = Path("v_BasketballDunk_g14_c06.avi")
        self.assertEqual(caption_for(path), caption_for(path))

    def test_caption_states_the_action(self):
        path = Path("v_BasketballDunk_g14_c06.avi")
        caption = caption_for(path)
        self.assertIn(caption, paraphrases_for(action_name(path)))
        self.assertIn("dunk", caption.lower())

    def test_every_class_has_paraphrases(self):
        for name in ACTION_PARAPHRASES:
            options = paraphrases_for(name)
            self.assertGreaterEqual(len(options), 3, name)
            self.assertEqual(len(set(options)), len(options), name)

    def test_paraphrases_of_one_class_describe_the_same_event(self):
        # A paraphrase may reword the event but may not introduce a claim the
        # pixels cannot support, so the paraphrases of one class share their
        # subject: the noun the class is about has to appear in all of them.
        for name, options in ACTION_PARAPHRASES.items():
            subjects = {option.lower().split()[0] for option in options}
            self.assertLessEqual(
                len(subjects), 2, f"{name} paraphrases start with {subjects}"
            )

    def test_unknown_class_still_gets_a_caption(self):
        caption = caption_for(Path("v_SomethingElse_g01_c01.avi"))
        self.assertTrue(caption.strip())
        self.assertIn("something", caption.lower())

    def test_all_variants_cover_every_paraphrase(self):
        variants = all_caption_variants()
        expected = {p for options in ACTION_PARAPHRASES.values() for p in options}
        self.assertEqual(set(variants), expected)
        self.assertEqual(len(variants), len(expected))


class CheckpointStoreTests(unittest.TestCase):
    def test_round_trip_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CheckpointStore(Path(tmp), keep=2)
            model = Tiny()
            store.save(model, step=10)
            self.assertTrue(store.latest_path.exists())

            digest = store.digest_of(store.latest_path.name)
            self.assertEqual(digest, file_digest(store.latest_path))

            other = Tiny()
            step, _ = store.load(other)
            self.assertEqual(step, 10)

    def test_a_moved_checkpoint_is_still_verified(self):
        # A run resumed from another directory must not be refused just
        # because the digest lives in the manifest beside that other copy.
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            source = CheckpointStore(Path(first))
            source.save(Tiny(), step=42)
            moved = Path(second) / "diffusion_last.pt"
            shutil.copyfile(source.latest_path, moved)
            shutil.copyfile(source.manifest_path, Path(second) / "manifest.json")

            target = CheckpointStore(Path(second))
            ok, reason = target.verify(moved)
            self.assertTrue(ok, reason)

            step, _ = target.load(Tiny(), moved)
            self.assertEqual(step, 42)

    def test_a_moved_corrupted_checkpoint_is_still_refused(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            source = CheckpointStore(Path(first))
            source.save(Tiny(), step=7)
            moved = Path(second) / "diffusion_last.pt"
            payload = bytearray(source.latest_path.read_bytes())
            payload[0] = payload[0] ^ 0xFF
            moved.write_bytes(bytes(payload))
            shutil.copyfile(source.manifest_path, Path(second) / "manifest.json")

            target = CheckpointStore(Path(second))
            ok, _ = target.verify(moved)
            self.assertFalse(ok)

    def test_corrupted_checkpoint_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CheckpointStore(Path(tmp))
            store.save(Tiny(), step=1)
            target = store.latest_path
            payload = bytearray(target.read_bytes())
            payload[0] = payload[0] ^ 0xFF
            target.write_bytes(bytes(payload))

            ok, reason = store.verify(target)
            self.assertFalse(ok)
            self.assertIn("digest", reason)

            with self.assertRaises(ValueError):
                store.load(Tiny())

    def test_retention_keeps_only_the_newest(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CheckpointStore(Path(tmp), keep=2)
            for step in (1, 2, 3, 4):
                store.save(Tiny(), step=step)
            numbered = sorted(Path(tmp).glob("diffusion_[0-9]*.pt"))
            self.assertEqual(len(numbered), 2)
            self.assertEqual(
                [p.name for p in numbered],
                ["diffusion_000003.pt", "diffusion_000004.pt"],
            )

    def test_best_model_is_promoted_by_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CheckpointStore(Path(tmp))
            store.save(Tiny(), step=1, score=0.5)
            store.save(Tiny(), step=2, score=0.9)
            store.save(Tiny(), step=3, score=0.1)
            self.assertTrue(store.best_path.exists())
            payload = torch.load(store.best_path, weights_only=False)
            self.assertEqual(payload["step"], 2)

    def test_rng_state_round_trips(self):
        torch.manual_seed(1)
        state = rng_state()
        first = torch.randn(3)
        torch.manual_seed(99)
        self.assertTrue(restore_rng_state(state))
        second = torch.randn(3)
        self.assertTrue(torch.allclose(first, second))


class LossGuardTests(unittest.TestCase):
    def test_finite_losses_pass(self):
        guard = LossGuard()
        ok, reason = guard.check(0.25)
        self.assertTrue(ok)
        self.assertEqual(reason, "")
        self.assertEqual(guard.last_good, 0.25)

    def test_nan_is_caught(self):
        guard = LossGuard()
        ok, reason = guard.check(float("nan"))
        self.assertFalse(ok)
        self.assertIn("finite", reason)

    def test_infinite_is_caught(self):
        guard = LossGuard()
        ok, _ = guard.check(float("inf"))
        self.assertFalse(ok)

    def test_blowup_is_caught(self):
        guard = LossGuard(limit=1e3)
        ok, reason = guard.check(5e4)
        self.assertFalse(ok)
        self.assertIn("plausible", reason)

    def test_bad_step_is_recorded_once(self):
        guard = LossGuard()
        guard.check(float("nan"))
        guard.note_step(42)
        guard.note_step(43)
        self.assertEqual(guard.bad_step, 42)


if __name__ == "__main__":
    unittest.main()
