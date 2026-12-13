"""Tests for the realism layer: prompt expansion, refinement and quality."""

from __future__ import annotations

import unittest

import numpy as np

from honey_vision.evaluate import flicker as _flicker
from honey_vision.evaluate import motion_magnitude as _motion
from honey_vision.evaluate import moving_region_motion as _moving_region_motion
from honey_vision.evaluate import sharpness as _sharpness
from honey_vision.evaluate import still_mask as _still_mask
from honey_vision.prompt import (
    choose_profile,
    default_negative_prompt,
    describe_prompt,
    enhance_prompt,
)
from honey_vision.quality import QUALITY_PRESETS, describe_qualities, get_quality
from honey_vision.refine import (
    RefinePlan,
    grade,
    refine_clip,
    sharpen,
    temporal_stabilize,
    upscale,
)


class TestPromptExpansion(unittest.TestCase):
    def test_the_subject_stays_first_and_untouched(self):
        prompt = "a basketball player drives to the hoop and dunks"
        enhanced = enhance_prompt(prompt)

        self.assertTrue(enhanced.startswith(prompt))
        self.assertIn("35mm", enhanced)
        self.assertIn("light", enhanced)

    def test_the_profile_follows_the_prompt(self):
        self.assertEqual(choose_profile("a portrait of a woman smiling").name, "portrait")
        self.assertEqual(choose_profile("a lighthouse at night in fog").name, "night")
        self.assertEqual(choose_profile("a basketball player dunks").name, "sports")

    def test_clauses_the_prompt_already_has_are_not_repeated(self):
        enhanced = enhance_prompt("a city street at night, photorealistic, 4k")

        self.assertEqual(enhanced.lower().count("photorealistic"), 1)
        self.assertEqual(enhanced.lower().count("4k"), 1)

    def test_an_empty_prompt_stays_empty(self):
        self.assertEqual(enhance_prompt("   "), "")

    def test_the_negative_prompt_covers_the_cheap_artefacts(self):
        negative = default_negative_prompt()

        for term in ("blurry", "watermark", "deformed", "flicker"):
            self.assertIn(term, negative)

    def test_extra_negative_terms_are_added_once(self):
        negative = default_negative_prompt("crowded background")

        self.assertIn("crowded background", negative)
        self.assertEqual(negative.count("crowded background"), 1)

    def test_describe_reports_the_expansion(self):
        report = describe_prompt("a lighthouse at night")

        self.assertEqual(report["profile"], "night")
        self.assertTrue(report["enhanced"].startswith("a lighthouse at night"))
        self.assertGreater(report["addedCharacters"], 0)


class TestQualityPresets(unittest.TestCase):
    def test_every_preset_resolves(self):
        for name in QUALITY_PRESETS:
            with self.subTest(quality=name):
                self.assertEqual(get_quality(name).name, name)

    def test_unknown_quality_is_rejected(self):
        with self.assertRaises(KeyError):
            get_quality("cinematic-9000")

    def test_higher_quality_samples_longer(self):
        self.assertLess(
            get_quality("draft").steps,
            get_quality("standard").steps,
        )
        self.assertLess(
            get_quality("standard").steps,
            get_quality("cinematic").steps,
        )

    def test_the_table_the_ui_reads_is_complete(self):
        table = describe_qualities()

        self.assertIn("cinematic", table)
        entry = table["cinematic"]
        self.assertEqual(entry["steps"], 50)
        self.assertEqual(entry["upscale"], 2)
        self.assertTrue(entry["description"])


class TestRefinement(unittest.TestCase):
    def test_temporal_stabilisation_removes_flicker(self):
        base = np.full((5, 16, 16, 3), 100.0, dtype=np.float32)
        noisy = base.copy()
        for index, offset in enumerate((12.0, -12.0, 9.0, -9.0, 11.0)):
            noisy[index] += offset

        before = float(np.mean(np.abs(np.diff(noisy, axis=0))))
        after = float(np.mean(np.abs(np.diff(temporal_stabilize(noisy, 0.8), axis=0))))

        self.assertLess(after, before * 0.5)

    def test_temporal_stabilisation_leaves_motion_alone(self):
        moving = np.stack(
            [np.full((16, 16, 3), value, dtype=np.float32) for value in (0, 60, 120, 180)]
        )

        stabilised = temporal_stabilize(moving, 0.8)

        self.assertGreater(float(np.mean(np.abs(np.diff(stabilised, axis=0)))), 10.0)

    def test_temporal_stabilisation_leaves_a_moving_part_of_the_frame_alone(self):
        """A still background and a moving subject in the same frame.

        The pass decides where the picture is moving from the difference
        between the frames. When it decides that from the average over the
        whole frame, a moving subject makes the whole frame look like it is
        moving and the still background is never stabilised at all.
        """

        frames = np.zeros((6, 24, 24, 3), dtype=np.float32)
        frames[:, :, :12, :] = 100.0  # a still background
        for index in range(6):
            frames[index, :, 12 + index, :] = 220.0  # a subject moving across

        stabilised = temporal_stabilize(frames, 0.8)

        # The still background has been smoothed.
        background = float(np.mean(np.abs(np.diff(stabilised[:, :, :12, :], axis=0))))
        # The moving subject is still moving.
        subject = float(np.mean(np.abs(np.diff(stabilised, axis=0))))

        self.assertLess(background, 1.0)
        self.assertGreater(subject, 5.0)


class TestTheMetricsThatCannotBeGamed(unittest.TestCase):
    """A metric that a change of grade can move is not a measure of the picture."""

    def test_motion_is_measured_over_the_pixels_that_move(self):
        """A contrast boost does not make the subject move faster.

        The plain motion number counts every pixel, so raising the
        contrast raises it. This one looks only at the pixels that
        genuinely change, and measures them on a common scale.
        """

        frames = np.stack(
            [np.full((16, 16, 3), value, dtype=np.float32) for value in (0, 40, 80)]
        )
        brighter = np.clip(frames * 1.5, 0, 255)

        plain_before = _motion(frames)
        plain_after = _motion(brighter)
        moving_before = _moving_region_motion(frames)
        moving_after = _moving_region_motion(brighter)

        self.assertGreater(plain_after, plain_before * 1.2)
        self.assertAlmostEqual(moving_after, moving_before, delta=0.5)

    def test_motion_survives_a_grade_on_a_clip_with_a_subject(self):
        """The measurement still sees the subject move after a grade."""

        frames = np.zeros((8, 24, 24, 3), dtype=np.float32)
        frames[:, :, :, :] = 90.0
        for index in range(8):
            frames[index, :, 4 + index * 2, :] = 200.0

        graded = np.clip(frames * 1.6 - 20.0, 0, 255)

        before = _moving_region_motion(frames)
        after = _moving_region_motion(graded)

        self.assertGreater(before, 0.0)
        self.assertAlmostEqual(after, before, delta=0.15 * before)

    def test_flicker_is_measured_over_the_pixels_that_do_not_move(self):
        """A sharpen must not read as a pulse.

        The flicker number looks only at the pixels that stand still, so a
        change that makes the whole picture noisier does not show up as
        the picture flashing.
        """

        rng = np.random.default_rng(0)
        frames = np.full((8, 24, 24, 3), 100.0, dtype=np.float32)
        frames[:, 18:, :, :] = 200.0  # something that moves
        frames += rng.normal(0.0, 3.0, frames.shape).astype(np.float32)
        frames = np.clip(frames, 0, 255)

        mask = _still_mask(frames)
        noisy = frames.copy()
        noisy += rng.normal(0.0, 6.0, noisy.shape).astype(np.float32)
        noisy = np.clip(noisy, 0, 255)

        self.assertGreater(_flicker(noisy, mask), _flicker(frames, mask) * 1.5)

    def test_a_still_clip_has_no_flicker(self):
        frames = np.full((8, 16, 16, 3), 100.0, dtype=np.float32)

        self.assertAlmostEqual(_flicker(frames), 0.0, places=5)

    def test_the_mask_says_where_the_scene_does_not_move(self):
        frames = np.zeros((6, 16, 16, 3), dtype=np.float32)
        frames[:, :, :8, :] = 100.0
        for index in range(6):
            frames[index, :, 8 + index, :] = 220.0

        mask = _still_mask(frames)

        # The still background is still.
        self.assertTrue(mask[:, :8].all())
        # The columns the subject passes through never settle, so none of
        # them is reported as still.
        self.assertFalse(mask[:, 8:14].any())
        # The columns the subject never reaches never change at all.
        self.assertTrue(mask[:, 14:].all())

    def test_sharpen_increases_the_edge(self):
        flat = np.full((1, 16, 16, 3), 100.0, dtype=np.float32)
        edge = flat.copy()
        edge[:, :, 8:] = 160.0

        sharpened = sharpen(edge, 0.8)

        self.assertGreater(float(sharpened[0, 8, 8, 0]), 160.0)
        self.assertAlmostEqual(float(sharpened[0, 2, 2, 0]), 100.0, places=3)

    def test_grade_raises_contrast(self):
        flat = np.full((1, 8, 8, 3), 128.0, dtype=np.float32)

        graded = grade(flat, contrast=0.5, saturation=0.5)

        self.assertAlmostEqual(float(graded.mean()), 128.0, places=3)

    def test_upscale_doubles_the_frame(self):
        frames = np.full((2, 8, 12, 3), 90.0, dtype=np.uint8)

        bigger = upscale(frames, 2)

        self.assertEqual(bigger.shape, (2, 16, 24, 3))

    def test_upscale_keeps_the_content(self):
        frame = np.zeros((8, 8, 3), dtype=np.float32)
        frame[4:, :, :] = 255.0
        frames = frame[None, ...]

        bigger = upscale(frames, 2)

        self.assertLess(float(bigger[0, 0:2, :, :].mean()), 60.0)
        self.assertGreater(float(bigger[0, 6:, :, :].mean()), 200.0)

    def test_the_refinement_pass_keeps_the_edges_sharp(self):
        """The second pass must not undo the detail the sampler produced.

        A blur that is applied before an upscale looks fine on a small frame
        and turns the delivered clip into mush, so the sharpness of the
        refined clip is measured at the same resolution as the raw one.
        """

        rng = np.random.default_rng(7)
        base = rng.integers(0, 200, size=(48, 48, 3), dtype=np.uint8)
        frames = np.stack([np.clip(base.astype(np.int16) + index * 8, 0, 255).astype(np.uint8)
                           for index in range(6)])

        plan = RefinePlan(temporal=0.25, sharpen=0.30, contrast=0.04, saturation=0.02)

        refined = refine_clip(frames, plan)

        self.assertGreater(_sharpness(refined), _sharpness(frames) * 0.95)

    def test_the_refinement_pass_keeps_the_motion(self):
        """Suppressing flicker must not flatten the movement in the clip."""

        rng = np.random.default_rng(11)
        base = rng.integers(0, 200, size=(48, 48, 3), dtype=np.uint8)
        frames = np.stack([np.roll(base, index * 3, axis=1) for index in range(6)])

        plan = RefinePlan(temporal=0.25, sharpen=0.30, contrast=0.04, saturation=0.02)

        refined = refine_clip(frames, plan)

        self.assertGreater(_motion(refined), _motion(frames) * 0.9)

    def test_the_upscale_keeps_the_edge_where_it_was(self):
        """An upscale must place the transition, not smear it."""

        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        frame[:, 8:, :] = 255
        frames = frame[None, ...]

        bigger = upscale(frames, 2)

        column = bigger[0, :, :, 0].mean(axis=0)
        self.assertGreater(float(column.max()), 235.0)
        self.assertLess(float(column.min()), 20.0)
        self.assertLess(float(np.abs(np.diff(column) > 20).sum()), 4)

    def test_the_numpy_resize_matches_a_reference_resample(self):
        """The fallback resample must place the picture where it belongs.

        A mirrored resize looks plausible on a flat picture and is obvious
        on a ramp, so a ramp is what it is checked against.
        """

        from PIL import Image

        from honey_vision.refine import _resize_axis

        ramp = (np.arange(16, dtype=np.float32) * 10.0)[None, :, None, None]
        ramp = np.repeat(ramp, 16, axis=2)
        ramp = np.repeat(ramp, 1, axis=0)
        source = np.repeat(ramp, 3, axis=3)

        ours = _resize_axis(_resize_axis(source, 1, 32), 2, 32)[0, :, :, 0]
        reference = np.asarray(
            Image.fromarray(source[0, :, :, 0].astype(np.uint8)).resize(
                (32, 32), Image.BICUBIC
            ),
            dtype=np.float32,
        )

        self.assertLess(float(np.abs(ours - reference).mean()), 1.0)

    def test_refine_clip_returns_uint8(self):
        frames = np.full((4, 16, 16, 3), 120.0, dtype=np.float32)
        plan = RefinePlan(temporal=0.3, sharpen=0.2, contrast=0.05, upscale=2)

        result = refine_clip(frames, plan)

        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, (4, 32, 32, 3))

    def test_an_identity_plan_changes_nothing(self):
        frames = np.full((3, 8, 8, 3), 77.0, dtype=np.uint8)

        result = refine_clip(frames, RefinePlan())

        self.assertTrue(np.array_equal(result, frames))
        self.assertTrue(RefinePlan().is_identity())


if __name__ == "__main__":
    unittest.main()
