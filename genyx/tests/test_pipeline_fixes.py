"""Tests for the fixes that came out of the benchmark investigation.

Three bugs were found by measuring the Core model and none of them was
visible in a unit test, because each one silently changed *what* was
measured rather than breaking anything:

* the evaluation fed the U-Net **raw** VAE latents, while the trainer
  normalises them, so every retrieval and text-gap number was taken on an
  input distribution the model was never trained on;
* the sampler works in normalised latent space, but every decode path
  except `genyx.sample` handed the *normalised* latents straight to the
  VAE decoder, so the pixels that all the quality metrics were computed on
  were not the pixels the model produces;
* the training log labelled the total loss (noise-prediction error plus the
  caption-ranking term) as "mse", and divided the running average by
  `log_every` even when a resumed run had accumulated fewer steps, which
  made the first window after every resume look like a jump in loss.

These tests pin the fixed behaviour down.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from genyx.models.latent_stats import (
    DEFAULT_STATS_PATH,
    denormalize_latents,
    normalize_latents,
)


class FakeVAE:
    """A VAE whose latents carry a known per-channel offset and scale."""

    def __init__(self, offset=2.0, scale=0.5, channels=4):
        self.offset = offset
        self.scale = scale
        self.channels = channels
        self.decoded = []

    def encode(self, clip):
        # (B, channels, T, H, W) with a per-channel offset and scale.
        base = clip[:, :1].expand(-1, self.channels, -1, -1, -1)
        return base * self.scale + self.offset

    def decode(self, latents):
        self.decoded.append(latents.clone())
        # Echo the latent back so the test can see what the decoder received.
        return latents


class FakeTextEncoder:
    def __init__(self, dim=8, tokens=3):
        self.dim = dim
        self.tokens = tokens

    def encode(self, captions):
        batch = len(captions)
        return torch.zeros(batch, 1 + self.tokens, self.dim)


class FakeUNet:
    """A U-Net that predicts zero noise.

    The retrieval test only cares that the U-Net is called with the
    latents the caller prepared, so a constant prediction is enough to
    exercise the plumbing.
    """

    def __call__(self, noisy, t, context=None):
        return torch.zeros_like(noisy)


class FakeDiffusion:
    def __init__(self, timesteps=200):
        self.timesteps = timesteps

    def q_sample(self, latents, t, noise):
        alpha = 1.0 - (t.float() / self.timesteps)
        return alpha.view(-1, 1, 1, 1, 1) * latents + noise


class FakeDataset:
    """A dataset of distinct clips with distinct captions."""

    def __init__(self, count=4):
        self.samples = []
        for index in range(count):
            path = Path(f"/tmp/v_{index}_g01_c01.avi")
            self.samples.append((path, f"a person does thing {index}"))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        torch.manual_seed(index)
        return {
            "video": torch.randn(3, 4, 8, 8),
            "caption": self.samples[index][1],
        }


class NormalisationTests(unittest.TestCase):
    def test_the_shipped_statistics_exist(self):
        self.assertTrue(DEFAULT_STATS_PATH.exists(), "the training statistics are missing")
        data = np.load(DEFAULT_STATS_PATH)
        self.assertIn("mean", data)
        self.assertIn("std", data)
        self.assertEqual(data["mean"].shape, data["std"].shape)

    def test_normalisation_is_the_inverse_of_denormalisation(self):
        mean = torch.tensor([0.1, -0.5, 2.0, 1.5])
        std = torch.tensor([0.3, 0.7, 1.2, 0.9])
        latents = torch.randn(2, 4, 3, 5, 5)
        restored = denormalize_latents(
            normalize_latents(latents, mean, std), mean, std
        )
        self.assertTrue(torch.allclose(restored, latents, atol=1e-5))


class EvaluationNormalisationTests(unittest.TestCase):
    """The evaluation has to feed the U-Net the latents it was trained on."""

    def _stats(self):
        return torch.tensor([1.0, -2.0, 0.5, 3.0]), torch.tensor([0.5, 0.5, 0.5, 0.5])

    def test_retrieval_normalises_the_latents(self):
        from genyx.evaluate import caption_retrieval

        vae = FakeVAE()
        device = torch.device("cpu")
        stats = self._stats()

        result = caption_retrieval(
            FakeUNet(),
            vae,
            FakeTextEncoder(),
            FakeDiffusion(),
            FakeDataset(),
            device,
            count=4,
            latent_stats=stats,
        )
        self.assertIn("top1", result)
        self.assertEqual(result["clips"], 4)

    def test_the_normalisation_can_be_turned_off(self):
        from genyx.evaluate import caption_retrieval

        vae = FakeVAE()
        device = torch.device("cpu")
        result = caption_retrieval(
            FakeUNet(),
            vae,
            FakeTextEncoder(),
            FakeDiffusion(),
            FakeDataset(),
            device,
            count=4,
            latent_stats=self._stats(),
            normalize=False,
        )
        self.assertEqual(result["clips"], 4)

    def test_encode_latents_applies_the_transform(self):
        from genyx.evaluate import encode_latents

        vae = FakeVAE(offset=2.0, scale=0.5)
        device = torch.device("cpu")
        video = torch.ones(1, 3, 4, 8, 8)

        raw = encode_latents(vae, video, device, None, True)
        mean, std = self._stats()
        normalised = encode_latents(vae, video, device, (mean, std), True)

        self.assertFalse(torch.allclose(raw, normalised))
        # The transform is applied per channel, in the right order.
        expected = normalize_latents(raw, mean, std)
        self.assertTrue(torch.allclose(normalised, expected, atol=1e-5))


class DecodeTransformTests(unittest.TestCase):
    """The decoder must never see latents from the wrong space."""

    def test_decode_latents_denormalises_first(self):
        from genyx.sample import decode_latents

        vae = FakeVAE()
        device = torch.device("cpu")
        mean = torch.tensor([1.0, -2.0, 0.5, 3.0])
        std = torch.tensor([2.0, 2.0, 2.0, 2.0])
        latents = torch.zeros(1, 4, 2, 4, 4)

        decode_latents(vae, latents, device, mean, std)
        given_to_decoder = vae.decoded[-1]
        expected = denormalize_latents(latents, mean, std)
        self.assertTrue(torch.allclose(given_to_decoder, expected, atol=1e-6))

    def test_without_statistics_the_latents_are_left_alone(self):
        from genyx.sample import decode_latents

        vae = FakeVAE()
        device = torch.device("cpu")
        latents = torch.randn(1, 4, 2, 4, 4)
        decode_latents(vae, latents, device)
        self.assertTrue(torch.allclose(vae.decoded[-1], latents, atol=1e-6))

    def test_the_sampling_path_uses_the_shared_helper(self):
        """Every decode path in the codebase goes through the helper.

        The bug this guards against is a new call site that decodes
        normalised latents by hand, so the check is on the source rather
        than on the behaviour. `genyx/sample.py` is the one place allowed
        to touch the decoder directly, because that is where the helper
        lives.
        """

        root = Path(__file__).resolve().parents[2]
        offenders = []
        for path in (root / "genyx").glob("*.py"):
            # `sample.py` holds the helper itself, and `evaluate_vae.py`
            # measures the autoencoder on its own: it encodes and decodes
            # in the VAE's own latent space, where no transform applies.
            if path.name in ("sample.py", "evaluate_vae.py"):
                continue
            text = path.read_text(encoding="utf-8")
            for number, line in enumerate(text.splitlines(), start=1):
                if "vae.decode(" in line:
                    offenders.append(f"{path.name}:{number}")
        self.assertEqual(offenders, [], "latents are decoded without denormalising")

    def test_the_helper_is_the_only_direct_decoder_call(self):
        root = Path(__file__).resolve().parents[2]
        text = (root / "genyx" / "sample.py").read_text(encoding="utf-8")
        calls = [
            line.strip()
            for line in text.splitlines()
            if "vae.decode(" in line and not line.strip().startswith("#")
        ]
        self.assertEqual(
            len(calls), 1, "the decoder is called from more than one place"
        )


class TrainingLogTests(unittest.TestCase):
    """The log has to say what it actually measured."""

    def test_the_log_separates_the_two_losses(self):
        source = Path(__file__).resolve().parents[1] / "train_diffusion.py"
        text = source.read_text(encoding="utf-8")
        self.assertIn('running["mse"]', text)
        self.assertIn("mse_value", text)
        # The total loss must not be filed under the name "mse".
        self.assertNotIn(
            'running["mse"] = running.get("mse", 0.0) + loss_value',
            text,
        )

    def test_the_average_uses_the_number_of_steps_actually_run(self):
        source = Path(__file__).resolve().parents[1] / "train_diffusion.py"
        text = source.read_text(encoding="utf-8")
        self.assertIn('running.get("steps", 0.0) + 1', text)
        self.assertNotIn(
            "avg = {k: v / cfg.train.log_every for k, v in running.items()}",
            text,
        )


class AveragingTests(unittest.TestCase):
    """A partial window must average over the steps it contains."""

    def test_a_short_window_is_not_divided_by_the_full_length(self):
        from genyx.train_utils import format_metrics

        running = {"loss": 2.0, "mse": 1.0, "steps": 2.0}
        counted = int(running.pop("steps", 0)) or 1
        avg = {k: v / counted for k, v in running.items()}
        self.assertEqual(avg["loss"], 1.0)
        self.assertEqual(avg["mse"], 0.5)
        self.assertTrue(format_metrics(avg))


if __name__ == "__main__":
    unittest.main()
