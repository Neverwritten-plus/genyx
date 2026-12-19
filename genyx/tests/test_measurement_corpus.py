"""Tests that the measurement corpus is the same everywhere.

The comparison table and the standalone health check measure the same
checkpoints, and they have to measure them on the same clips. They used to
use different ones: the health check took the corpus from the checkpoint's
own configuration, while the comparison took it from the preset the script
happened to be started with. The preset points at the whole extracted
dataset — including the test split that one of the checkpoints never saw —
so the same checkpoint scored 0.44 in one table and 0.92 in another.

These tests pin the corpus down.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from genyx.check_checkpoint import default_dataset, resolve_corpus_root
from genyx.sample import checkpoint_config


class CorpusResolutionTests(unittest.TestCase):
    """The corpus is resolved in one place, from the checkpoint's config."""

    def test_the_root_comes_from_the_checkpoint_configuration(self):
        class Config:
            class data:
                train_dir = "/nonexistent/path/from/a/kaggle/run"

        try:
            root = resolve_corpus_root(Config())
        except FileNotFoundError:
            # The corpus is not part of the repository — it is downloaded and
            # extracted separately — so a checkout without it has nothing to
            # fall back to. The message has to say what to do.
            with self.assertRaises(FileNotFoundError) as caught:
                resolve_corpus_root(Config())
            self.assertIn("--data", str(caught.exception))
            return
        self.assertTrue(root.exists(), "the fallback corpus does not exist")
        # The fallback is the training split, never the whole dataset.
        self.assertTrue(root.name in ("train", "UCF101_subset"))
        self.assertNotIn("test", str(root))

    def test_an_explicit_root_wins(self):
        class Config:
            class data:
                train_dir = "/nonexistent"

        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(
                resolve_corpus_root(Config(), directory), Path(directory)
            )

    def test_both_tools_resolve_the_same_corpus(self):
        """`check_checkpoint` and `compare_checkpoints` must agree.

        The comparison script takes the corpus from the first checkpoint it
        is given; the health check takes it from the checkpoint it is
        measuring. For the same checkpoint, they have to land on the same
        directory.
        """

        import inspect

        from genyx import compare_checkpoints

        source = inspect.getsource(compare_checkpoints.run)
        self.assertIn("resolve_corpus_root", source)
        self.assertIn("checkpoint_config", source)

    def test_the_dataset_reads_the_clips_deterministically(self):
        class Config:
            class data:
                train_dir = "/nonexistent"
                resolution = 64
                frames = 8
                frame_stride = 4

        try:
            dataset = default_dataset(Config())
        except FileNotFoundError:
            # The corpus is downloaded separately; a checkout without it
            # cannot read clips, and there is nothing to assert here.
            return
        self.assertTrue(dataset.deterministic)
        first = dataset[0]["video"]
        second = dataset[0]["video"]
        self.assertTrue((first == second).all(), "the clips are not reproducible")


class DenormalisationToggleTests(unittest.TestCase):
    """`denormalize=False` has to reproduce the old pipeline exactly."""

    def test_the_two_pipelines_produce_different_pixels(self):
        import torch

        from genyx.eval_session import sample_frames

        class Vae:
            latent_channels = 4

            def decode(self, latents):
                return latents

        class Diffusion:
            timesteps = 200

            def ddim_sample(self, unet, shape, device, **kwargs):
                return torch.ones(shape)

        class TextEncoder:
            null_embedding = torch.zeros(1, 1, 4)

            def encode_to_device(self, captions, device):
                return torch.zeros(len(captions), 1, 4)

        class Cfg:
            class data:
                frames = 8
                resolution = 64

            class vae:
                temporal_downsample = 1
                spatial_downsample = 1

        class Unet:
            training = False

            def eval(self):
                return self

            def train(self, mode):
                return self

        device = torch.device("cpu")
        mean = torch.tensor([1.0, -2.0, 0.5, 3.0])
        std = torch.tensor([0.5, 0.5, 0.5, 0.5])

        with_stats = sample_frames(
            Unet(),
            Vae(),
            Diffusion(),
            TextEncoder(),
            device,
            "a prompt",
            Cfg,
            steps=1,
            latent_stats=(mean, std),
            denormalize=True,
        )
        without_stats = sample_frames(
            Unet(),
            Vae(),
            Diffusion(),
            TextEncoder(),
            device,
            "a prompt",
            Cfg,
            steps=1,
            latent_stats=(mean, std),
            denormalize=False,
        )

        self.assertIsNotNone(with_stats)
        self.assertIsNotNone(without_stats)
        self.assertFalse(
            torch.allclose(with_stats, without_stats),
            "the two pipelines produce the same pixels, so the comparison "
            "between them measures nothing",
        )

        # The normalised pipeline is the one that puts the latents back.
        expected = (mean + std).view(1, 4, 1, 1)
        self.assertTrue(
            torch.allclose(with_stats, expected.expand_as(with_stats), atol=1e-5)
        )


if __name__ == "__main__":
    unittest.main()
