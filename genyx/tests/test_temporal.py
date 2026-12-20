"""The temporal-consistency term has to separate flicker from motion.

The term exists because the flicker in a sampled clip is the model's own,
and the fix has to remove the flicker without removing the movement. These
tests pin down that distinction: a clip that moves smoothly must not be
charged, a clip that oscillates must be.
"""

from __future__ import annotations

import unittest

import torch

from genyx.temporal import temporal_consistency_loss


def clip(values: list[float], frames: int = 1) -> torch.Tensor:
    """One clip of shape (1, 1, frames, 1, 1) with the given per-frame values."""

    return torch.tensor(values, dtype=torch.float32).view(1, 1, frames, 1, 1)


class TestStructureMode(unittest.TestCase):
    def test_a_prediction_that_matches_the_clip_is_free(self):
        moving = clip([0.0, 1.0, 2.0, 3.0], frames=4)
        loss = temporal_consistency_loss(moving, moving, mode="structure")
        self.assertAlmostEqual(float(loss), 0.0, places=6)

    def test_extra_movement_is_charged(self):
        """A prediction that moves more than the clip has is charged."""

        target = clip([0.0, 1.0, 2.0, 3.0], frames=4)
        predicted = clip([0.0, 2.0, 4.0, 6.0], frames=4)
        loss = temporal_consistency_loss(predicted, target, mode="structure")
        self.assertGreater(float(loss), 0.0)

    def test_the_charge_is_the_squared_error_of_the_differences(self):
        target = clip([0.0, 1.0, 2.0, 3.0], frames=4)
        predicted = clip([0.0, 2.0, 4.0, 6.0], frames=4)
        # The real differences are 1; the predicted ones are 2; the error is 1.
        loss = temporal_consistency_loss(predicted, target, mode="structure")
        self.assertAlmostEqual(float(loss), 1.0, places=6)

    def test_a_prediction_with_no_movement_is_charged_against_a_moving_clip(self):
        target = clip([0.0, 1.0, 2.0, 3.0], frames=4)
        predicted = clip([0.0, 0.0, 0.0, 0.0], frames=4)
        loss = temporal_consistency_loss(predicted, target, mode="structure")
        self.assertGreater(float(loss), 0.0)


class TestSmoothMode(unittest.TestCase):
    def test_smooth_motion_is_free(self):
        """A clip that moves linearly has no second difference."""

        moving = clip([0.0, 1.0, 2.0, 3.0], frames=4)
        loss = temporal_consistency_loss(moving, moving, mode="smooth")
        self.assertAlmostEqual(float(loss), 0.0, places=6)

    def test_an_oscillation_is_charged(self):
        """A clip that alternates is the flicker, and it is charged."""

        flickering = clip([0.0, 1.0, 0.0, 1.0], frames=4)
        loss = temporal_consistency_loss(flickering, flickering, mode="smooth")
        self.assertGreater(float(loss), 0.0)

    def test_smooth_movement_scores_below_flicker(self):
        moving = clip([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], frames=6)
        flickering = clip([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], frames=6)
        smooth_loss = temporal_consistency_loss(moving, moving, mode="smooth")
        flicker_loss = temporal_consistency_loss(flickering, flickering, mode="smooth")
        self.assertLess(float(smooth_loss), float(flicker_loss))


class TestEdgeCases(unittest.TestCase):
    def test_a_single_frame_has_no_time_axis(self):
        loss = temporal_consistency_loss(clip([1.0], frames=1), clip([1.0], frames=1))
        self.assertAlmostEqual(float(loss), 0.0)

    def test_an_unknown_mode_is_an_error(self):
        with self.assertRaises(ValueError):
            temporal_consistency_loss(
                clip([0.0, 1.0], frames=2), clip([0.0, 1.0], frames=2), mode="nonsense"
            )

    def test_the_loss_is_a_scalar(self):
        loss = temporal_consistency_loss(
            clip([0.0, 1.0, 0.0], frames=3), clip([0.0, 1.0, 2.0], frames=3)
        )
        self.assertEqual(loss.shape, torch.Size([]))

    def test_the_per_sample_reduction_gives_one_value_per_clip(self):
        predicted = torch.stack([clip([0.0, 1.0, 0.0], frames=3)] * 4)
        target = torch.stack([clip([0.0, 1.0, 2.0], frames=3)] * 4)
        per_sample = temporal_consistency_loss(
            predicted, target, mode="structure", reduction="none"
        )
        self.assertEqual(per_sample.shape, torch.Size([4]))

    def test_an_unknown_reduction_is_an_error(self):
        with self.assertRaises(ValueError):
            temporal_consistency_loss(
                clip([0.0, 1.0], frames=2),
                clip([0.0, 1.0], frames=2),
                reduction="sum",
            )


class TestGradientDirection(unittest.TestCase):
    def test_a_step_down_the_gradient_removes_the_flicker(self):
        """The term has to point the model at the smoother prediction.

        The loss is only useful if following its gradient makes the
        prediction temporally smoother, and not merely smaller. This takes a
        flickering prediction, takes one step down the gradient of the
        temporal term, and checks that the flicker went down.
        """

        predicted = torch.tensor(
            [[[[[0.0]], [[1.0]], [[0.0]], [[1.0]]]]], dtype=torch.float32
        ).requires_grad_(True)
        target = torch.zeros_like(predicted)

        loss = temporal_consistency_loss(predicted, target, mode="smooth")
        loss.backward()

        def flicker(value: torch.Tensor) -> float:
            first = value[:, :, 1:] - value[:, :, :-1]
            second = first[:, :, 1:] - first[:, :, :-1]
            return float(second.pow(2).mean().detach())

        before = flicker(predicted)
        with torch.no_grad():
            # A small step: the term is a direction, not a jump, and a large
            # one overshoots the smooth prediction it points at.
            improved = predicted - 0.1 * predicted.grad
        self.assertLess(flicker(improved), before)

    def test_the_structure_gradient_moves_towards_the_real_differences(self):
        """The structure term points at the clip's own temporal change."""

        target = torch.tensor(
            [[[[[0.0]], [[1.0]], [[2.0]], [[3.0]]]]], dtype=torch.float32
        )
        predicted = torch.tensor(
            [[[[[0.0]], [[0.0]], [[0.0]], [[0.0]]]]], dtype=torch.float32
        ).requires_grad_(True)

        loss = temporal_consistency_loss(predicted, target, mode="structure")
        loss.backward()
        with torch.no_grad():
            improved = predicted - 0.5 * predicted.grad

        # The predicted differences should now point towards the target's.
        target_difference = float(target[:, :, 1:].mean() - target[:, :, :-1].mean())
        improved_difference = float(
            improved[:, :, 1:].mean() - improved[:, :, :-1].mean()
        )
        self.assertGreater(improved_difference, 0.0)


class TestExcessMode(unittest.TestCase):
    """The excess mode charges only for movement the model invented."""

    def test_moving_less_than_the_footage_is_free(self):
        """A calmer prediction is not charged.

        The structure term charges it, which is why that mode made the
        flicker worse; the excess mode must not repeat the mistake.
        """

        target = torch.tensor(
            [[[[[0.0]], [[1.0]], [[2.0]], [[3.0]]]]], dtype=torch.float32
        )
        still = torch.zeros_like(target)
        self.assertEqual(
            float(temporal_consistency_loss(still, target, mode="excess")), 0.0
        )

    def test_moving_more_than_the_footage_is_charged(self):
        target = torch.tensor(
            [[[[[0.0]], [[1.0]], [[2.0]], [[3.0]]]]], dtype=torch.float32
        )
        jittery = torch.tensor(
            [[[[[0.0]], [[5.0]], [[0.0]], [[5.0]]]]], dtype=torch.float32
        )
        self.assertGreater(
            float(temporal_consistency_loss(jittery, target, mode="excess")), 0.0
        )

    def test_the_gradient_removes_the_added_movement(self):
        target = torch.tensor(
            [[[[[0.0]], [[1.0]], [[2.0]], [[3.0]]]]], dtype=torch.float32
        )
        predicted = torch.tensor(
            [[[[[0.0]], [[4.0]], [[0.0]], [[4.0]]]]], dtype=torch.float32
        ).requires_grad_(True)

        loss = temporal_consistency_loss(predicted, target, mode="excess")
        loss.backward()
        with torch.no_grad():
            improved = predicted - 0.1 * predicted.grad

        def spread(value: torch.Tensor) -> float:
            first = value[:, :, 1:] - value[:, :, :-1]
            return float(first.abs().mean().detach())

        before = float(
            temporal_consistency_loss(predicted.detach(), target, mode="excess")
        )
        after = float(
            temporal_consistency_loss(improved, target, mode="excess")
        )
        self.assertLess(after, before)
        self.assertLess(spread(improved), spread(predicted))


if __name__ == "__main__":
    unittest.main()
