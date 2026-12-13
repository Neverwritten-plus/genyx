"""Tests for the caption-ranking loss.

The claim under test is narrow: the loss is zero when the correct caption
already explains the noise better than a wrong one by the margin, positive
when it does not, and the pairing never puts a caption back with its own
clip. Whether training with it improves retrieval is measured by the
training runs, not here.
"""

import unittest

import torch

from honey.caption_binding import (
    binding_accuracy,
    caption_binding_loss,
    pair_captions,
)


class ToyUNet(torch.nn.Module):
    """A model whose prediction is the caption's own number.

    It stands in for a model that has learnt one number per caption. The
    toy is deliberately simple, so the loss can be computed by hand and
    the sign of the term checked.
    """

    def __init__(self, size=8):
        super().__init__()
        self.values = torch.nn.Parameter(torch.zeros(size))

    def forward(self, noisy, t, context):
        key = context.reshape(context.shape[0], -1)[:, 0].long()
        bias = self.values[key]
        return bias[:, None, None, None, None].expand_as(noisy)


class PairCaptionsTest(unittest.TestCase):
    def test_a_caption_never_keeps_its_own_clip(self):
        generator = torch.Generator().manual_seed(0)
        for _ in range(50):
            context = torch.arange(16, dtype=torch.float32).reshape(4, 4)
            paired = pair_captions(context, generator)
            self.assertEqual(paired.shape, context.shape)
            for index in range(4):
                self.assertFalse(
                    torch.equal(paired[index], context[index]),
                    "a caption was paired with the clip it belongs to",
                )

    def test_a_batch_of_one_is_left_alone(self):
        context = torch.randn(1, 4, generator=torch.Generator().manual_seed(0))
        paired = pair_captions(context)
        self.assertTrue(torch.equal(paired, context))

    def test_the_pairing_stays_within_the_batch(self):
        generator = torch.Generator().manual_seed(7)
        context = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        paired = pair_captions(context, generator)
        self.assertEqual(sorted(paired[:, 0].tolist()), [0.0, 4.0, 8.0])


class CaptionBindingLossTest(unittest.TestCase):
    """Two clips, two captions, and a model that knows one number each.

    Clip 0 carries caption 0 and clip 1 carries caption 1. The model
    predicts the caption's number, so a correct pairing costs nothing and
    a wrong pairing costs the square of the distance between the numbers.
    """

    def _batch(self):
        context = torch.tensor([[0.0], [1.0]])
        noisy = torch.zeros(2, 1, 1, 1, 1)
        t = torch.zeros(2, dtype=torch.long)
        # Each clip's noise target is the number its own caption predicts.
        target = torch.zeros(2, 1, 1, 1, 1)
        target[1] = 4.0
        return noisy, t, context, target

    def _model(self, correct_first=True):
        model = ToyUNet(size=8)
        with torch.no_grad():
            if correct_first:
                model.values[0] = 0.0
                model.values[1] = 4.0
            else:
                # The model has the pairing the wrong way round.
                model.values[0] = 4.0
                model.values[1] = 0.0
        return model

    def test_the_loss_is_zero_when_the_correct_caption_wins(self):
        model = self._model(correct_first=True)
        noisy, t, context, target = self._batch()
        loss = caption_binding_loss(model, noisy, t, context, target, margin=2.0)
        self.assertLess(float(loss.detach()), 1e-3)

    def test_the_loss_is_positive_when_the_wrong_caption_wins(self):
        model = self._model(correct_first=False)
        noisy, t, context, target = self._batch()
        loss = caption_binding_loss(model, noisy, t, context, target, margin=0.0)
        self.assertGreater(float(loss.detach()), 0.1)

    def test_the_margin_makes_the_loss_harder_to_satisfy(self):
        model = self._model(correct_first=True)
        noisy, t, context, target = self._batch()
        easy = float(caption_binding_loss(model, noisy, t, context, target, 0.0).detach())
        strict = float(caption_binding_loss(model, noisy, t, context, target, 5.0).detach())
        self.assertGreater(strict, easy)

    def test_the_loss_keeps_a_gradient(self):
        model = self._model(correct_first=False)
        noisy, t, context, target = self._batch()
        loss = caption_binding_loss(model, noisy, t, context, target)
        loss.backward()
        self.assertIsNotNone(model.values.grad)
        self.assertGreater(float(model.values.grad.abs().sum()), 0.0)


class BindingAccuracyTest(unittest.TestCase):
    def _batch(self):
        context = torch.tensor([[0.0], [1.0]])
        noisy = torch.zeros(2, 1, 1, 1, 1)
        t = torch.zeros(2, dtype=torch.long)
        target = torch.zeros(2, 1, 1, 1, 1)
        target[1] = 4.0
        return noisy, t, context, target

    def test_accuracy_follows_the_model(self):
        noisy, t, context, target = self._batch()

        correct = ToyUNet(size=8)
        with torch.no_grad():
            correct.values[0] = 0.0
            correct.values[1] = 4.0
        self.assertAlmostEqual(
            binding_accuracy(correct, noisy, t, context, target), 1.0, places=3
        )

        wrong = ToyUNet(size=8)
        with torch.no_grad():
            wrong.values[0] = 4.0
            wrong.values[1] = 0.0
        self.assertAlmostEqual(
            binding_accuracy(wrong, noisy, t, context, target), 0.0, places=3
        )


if __name__ == "__main__":
    unittest.main()
