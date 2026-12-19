"""Self-tests for the latent cache and the EMA blending.

Run with:

    python3 -m unittest discover -s honey/tests -t .

The cache is the piece that decides whether a retrained encoder silently
poisons training, so the tests check the identity contract (a cache built for
one encoder or shape is refused by another) rather than only the happy path.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from genyx.data.latent_cache import (
    LatentCacheDataset,
    build_latent_cache,
    cache_meta,
    load_latent_cache,
)
from genyx.data.dataset import SyntheticVideoDataset
from genyx.models.vae import VideoVAE
from genyx.sample import load_weights


def _small_vae() -> VideoVAE:
    return VideoVAE(
        latent_channels=4,
        base_channels=8,
        channel_multipliers=(1, 2),
        num_res_blocks=1,
        spatial_downsample=2,
        temporal_downsample=2,
        groups=4,
    ).eval()


def _cfg(resolution: int = 32, frames: int = 4) -> SimpleNamespace:
    return SimpleNamespace(
        name="test_cache",
        data=SimpleNamespace(
            resolution=resolution,
            frames=frames,
            frame_stride=2,
            max_clips_per_video=1,
            cache_dir="unused",
            train_dir="unused",
        ),
    )


class TestLatentCacheDataset(unittest.TestCase):
    def test_shapes_and_lookup(self):
        latents = torch.randn(3, 4, 2, 8, 8)
        cached = LatentCacheDataset(latents, ["a", "b", "c"])
        self.assertEqual(len(cached), 3)
        item = cached[1]
        self.assertTrue(torch.equal(item["latent"], latents[1]))
        self.assertEqual(item["caption"], "b")

    def test_a_caption_count_mismatch_is_refused(self):
        with self.assertRaises(ValueError):
            LatentCacheDataset(torch.randn(3, 4, 2, 8, 8), ["a", "b"])


class TestCacheIdentity(unittest.TestCase):
    def test_meta_tracks_the_clip_shape(self):
        small = cache_meta(
            _cfg(resolution=32), vae_path="v.pt", latent_stats_path="s.npz"
        )
        large = cache_meta(
            _cfg(resolution=64), vae_path="v.pt", latent_stats_path="s.npz"
        )
        self.assertNotEqual(small, large)

    def test_a_stale_cache_is_a_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latents.pt"
            torch.save(
                {"meta": {"version": 1}, "latents": torch.randn(2, 4, 2, 8, 8),
                 "captions": ["a", "b"]},
                path,
            )
            meta = cache_meta(
                _cfg(), vae_path="v.pt", latent_stats_path="s.npz"
            )
            self.assertIsNone(load_latent_cache(path, meta))


class TestCacheBuild(unittest.TestCase):
    def test_build_encode_and_reload_roundtrip(self):
        dataset = SyntheticVideoDataset(length=4, resolution=32, frames=4)
        vae = _small_vae()
        cfg = _cfg()

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latents.pt"
            meta = cache_meta(cfg, vae_path="v.pt", latent_stats_path="s.npz")
            built = build_latent_cache(
                vae,
                dataset,
                torch.device("cpu"),
                path,
                meta,
                torch.zeros(4),
                torch.ones(4),
                batch_size=2,
                num_workers=0,
                log=lambda *_: None,
            )

            self.assertEqual(len(built), 4)
            self.assertEqual(built.latents.shape[1], 4)

            reloaded = load_latent_cache(path, meta)
            self.assertIsNotNone(reloaded)
            self.assertEqual(len(reloaded), 4)
            self.assertTrue(torch.allclose(reloaded.latents, built.latents))


class TestEmaWeight(unittest.TestCase):
    def _checkpoint(self, path: Path) -> None:
        model = {"weight": torch.ones(1, 1)}
        ema = {
            "shadow": {"weight": torch.full((1, 1), 3.0)},
            "steps": 500,
            "decay": 0.999,
        }
        torch.save({"model": model, "ema": ema, "step": 500}, path)

    def test_pure_ema_and_pure_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.pt"
            self._checkpoint(path)

            model = torch.nn.Linear(1, 1, bias=False)
            load_weights(model, path, torch.device("cpu"), ema_weight=1.0)
            self.assertAlmostEqual(float(model.weight[0, 0].detach()), 3.0, places=5)

            load_weights(model, path, torch.device("cpu"), ema_weight=0.0)
            self.assertAlmostEqual(float(model.weight[0, 0].detach()), 1.0, places=5)

    def test_blend_sits_between_the_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.pt"
            self._checkpoint(path)

            model = torch.nn.Linear(1, 1, bias=False)
            load_weights(model, path, torch.device("cpu"), ema_weight=0.5)
            self.assertAlmostEqual(float(model.weight[0, 0].detach()), 2.0, places=5)


if __name__ == "__main__":
    unittest.main()
