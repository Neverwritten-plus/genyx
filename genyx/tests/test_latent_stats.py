"""Tests for latent normalisation.

The contract is small and worth pinning down: normalise then denormalise is
the identity, normalised latents have zero mean and unit variance, and the
statistics survive a save/load round trip.
"""

import tempfile
import unittest
from pathlib import Path

import torch

from genyx.models.latent_stats import (
    denormalize_latents,
    fit_latent_stats,
    load_latent_stats,
    normalize_latents,
)


class FakeVAE:
    """An encoder whose latents have a known, non-standard distribution."""

    def __init__(self):
        self.calls = 0

    def encode(self, clip):
        self.calls += 1
        # (B, 4, T, H, W) with a different offset per channel.
        offsets = torch.tensor([1.0, -2.0, 0.5, 3.0]).view(1, 4, 1, 1, 1)
        return clip[:, :4] * 0.5 + offsets


class FakeDataset:
    def __init__(self, count=8):
        self.items = [torch.randn(4, 2, 4, 4) for _ in range(count)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return {"video": self.items[index]}


class LatentStatsTest(unittest.TestCase):
    def _stats(self):
        mean = torch.tensor([0.1, -0.5, 2.0, 1.5])
        std = torch.tensor([0.3, 0.7, 1.2, 0.9])
        return mean, std

    def test_round_trip_is_the_identity(self):
        mean, std = self._stats()
        latents = torch.randn(2, 4, 3, 5, 5)
        restored = denormalize_latents(normalize_latents(latents, mean, std), mean, std)
        self.assertTrue(torch.allclose(restored, latents, atol=1e-5))

    def test_normalised_latents_have_zero_mean_and_unit_std(self):
        mean, std = self._stats()
        # Draw from the distribution the statistics describe.
        latents = torch.randn(4, 4, 8, 12, 12) * std.view(1, 4, 1, 1, 1) + mean.view(1, 4, 1, 1, 1)
        normalised = normalize_latents(latents, mean, std)
        for channel in range(4):
            self.assertAlmostEqual(float(normalised[:, channel].mean()), 0.0, delta=0.05)
            self.assertAlmostEqual(float(normalised[:, channel].std()), 1.0, delta=0.05)

    def test_the_transform_is_per_channel(self):
        mean, std = self._stats()
        latents = torch.zeros(1, 4, 1, 1, 1)
        normalised = normalize_latents(latents, mean, std)
        # A constant latent becomes a constant per-channel offset.
        for channel in range(4):
            self.assertAlmostEqual(
                float(normalised[0, channel, 0, 0, 0]),
                float(-mean[channel] / std[channel]),
                places=5,
            )

    def test_fit_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latent_stats.npz"
            vae = FakeVAE()
            dataset = FakeDataset()
            fit_latent_stats(vae, dataset, "cpu", count=8, path=path)
            self.assertTrue(path.exists())

            mean, std = load_latent_stats(path)
            self.assertEqual(tuple(mean.shape), (4,))
            self.assertTrue(torch.all(std > 0))
            # The fitted mean should recover the encoder's per-channel offsets.
            self.assertAlmostEqual(float(mean[0]), 1.0, delta=0.35)
            self.assertAlmostEqual(float(mean[3]), 3.0, delta=0.35)

    def test_a_missing_file_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_latent_stats(Path(tmp) / "absent.npz")

    def test_no_clips_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                fit_latent_stats(FakeVAE(), FakeDataset(0), "cpu", count=8, path=Path(tmp) / "s.npz")


if __name__ == "__main__":
    unittest.main()
