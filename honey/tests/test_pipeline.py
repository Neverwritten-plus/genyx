"""Self-tests for the HONEY pipeline.

Run with:

    python3 -m unittest discover -s honey/tests -t .

The tests are deliberately small and fast: they check the contracts that the
rest of the pipeline relies on (shapes, channel bookkeeping, diffusion algebra,
video I/O) rather than training quality.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from honey.config import get_config
from honey.data.dataset import caption_from_path
from honey.diffusion.schedule import GaussianDiffusion
from honey.media import write_video
from honey.models.unet3d import UNet3D, pool_context
from honey.models.vae import VideoVAE


class TestCaptions(unittest.TestCase):
    def test_caption_from_ucf_filename(self):
        path = Path("v_BasketballDunk_g14_c06.avi")
        self.assertEqual(caption_from_path(path), "Basketball dunk")

    def test_caption_without_group_and_clip(self):
        self.assertEqual(caption_from_path(Path("v_ApplyEyeMakeup.avi")), "Apply eye makeup")


class TestVAE(unittest.TestCase):
    def test_roundtrip_shapes_match_cpu_preset(self):
        cfg = get_config("cpu_tiny")
        vae = VideoVAE(
            in_channels=cfg.vae.in_channels,
            latent_channels=cfg.vae.latent_channels,
            base_channels=cfg.vae.base_channels,
            channel_multipliers=cfg.vae.channel_multipliers,
            num_res_blocks=cfg.vae.num_res_blocks,
            spatial_downsample=cfg.vae.spatial_downsample,
            temporal_downsample=cfg.vae.temporal_downsample,
            groups=cfg.vae.groups,
        )
        video = torch.randn(1, 3, 8, 64, 64)
        recon, latent = vae(video)
        self.assertEqual(recon.shape, video.shape)
        self.assertEqual(latent.shape, (1, 4, 4, 16, 16))

    def test_loss_is_finite_and_differentiable(self):
        vae = VideoVAE(
            latent_channels=4,
            base_channels=8,
            channel_multipliers=(1, 2),
            num_res_blocks=1,
            spatial_downsample=2,
            temporal_downsample=2,
            groups=4,
        )
        loss, metrics = vae.loss(torch.randn(1, 3, 4, 32, 32))
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("l1", metrics)
        loss.backward()
        self.assertIsNotNone(vae.encoder.conv_out.weight.grad)


class TestPerceptualLosses(unittest.TestCase):
    def test_the_gradient_loss_punishes_blur(self):
        from honey.models.losses import MultiScaleGradientLoss

        target = torch.zeros(1, 3, 2, 16, 16)
        target[:, :, :, 8:, :] = 1.0

        sharp = target.clone()
        blurred = torch.full_like(target, 0.5)
        blurred[:, :, :, 8:, :] = 0.6

        loss = MultiScaleGradientLoss()

        self.assertGreater(
            float(loss(blurred, target)),
            float(loss(sharp, target)),
        )

    def test_the_gradient_loss_is_zero_for_an_identical_pair(self):
        from honey.models.losses import MultiScaleGradientLoss

        target = torch.randn(1, 3, 2, 16, 16)

        self.assertAlmostEqual(float(MultiScaleGradientLoss()(target, target)), 0.0, places=6)

    def test_the_vae_loss_accepts_a_perceptual_term(self):
        from honey.models.losses import MultiScaleGradientLoss

        vae = VideoVAE(
            latent_channels=4,
            base_channels=8,
            channel_multipliers=(1, 2),
            num_res_blocks=1,
            spatial_downsample=2,
            temporal_downsample=2,
            groups=4,
        )
        video = torch.randn(1, 3, 4, 32, 32)

        plain, plain_metrics = vae.loss(video)
        with_perceptual, metrics = vae.loss(
            video,
            perceptual_fn=MultiScaleGradientLoss(),
            perceptual_weight=1.0,
        )

        self.assertNotIn("perceptual", plain_metrics)
        self.assertIn("perceptual", metrics)
        self.assertTrue(torch.isfinite(with_perceptual))
        self.assertGreater(float(with_perceptual.detach()), float(plain.detach()))


class TestUNet(unittest.TestCase):
    def _net(self, **kwargs):
        defaults = dict(
            in_channels=4,
            out_channels=4,
            model_channels=16,
            channel_multipliers=(1, 2),
            num_res_blocks=1,
            attention_levels=(0, 1),
            num_heads=2,
            context_dim=512,
            groups=4,
        )
        defaults.update(kwargs)
        return UNet3D(**defaults)

    def test_forward_preserves_shape(self):
        net = self._net()
        latent = torch.randn(1, 4, 4, 16, 16)
        out = net(latent, torch.tensor([3]), torch.randn(1, 77, 512))
        self.assertEqual(out.shape, latent.shape)

    def test_gradients_flow(self):
        net = self._net()
        latent = torch.randn(1, 4, 4, 16, 16)
        net(latent, torch.tensor([3]), torch.randn(1, 77, 512)).mean().backward()
        self.assertIsNotNone(net.conv_out.weight.grad)

    def test_context_can_be_none(self):
        net = self._net(attention_levels=())
        latent = torch.randn(1, 4, 4, 16, 16)
        out = net(latent, torch.tensor([3]), None)
        self.assertEqual(out.shape, latent.shape)

    def test_timestep_changes_the_output(self):
        net = self._net()
        net.eval()
        latent = torch.randn(1, 4, 4, 16, 16)
        context = torch.randn(1, 77, 512)
        with torch.no_grad():
            a = net(latent, torch.tensor([1]), context)
            b = net(latent, torch.tensor([900]), context)
        self.assertFalse(torch.allclose(a, b))

    def test_windowed_temporal_attention(self):
        net = self._net()
        net.middle_temp.window = 2
        latent = torch.randn(1, 4, 6, 16, 16)
        out = net(latent, torch.tensor([3]), torch.randn(1, 77, 512))
        self.assertEqual(out.shape, latent.shape)

    def test_output_depends_on_the_prompt(self):
        net = self._net()
        net.eval()
        latent = torch.randn(1, 4, 4, 16, 16)
        # The text pathway starts switched off (zero initialisation), so the
        # prompt must be trained in before it can change anything.
        with torch.no_grad():
            net.text_in.weight.fill_(0.1)
            net.text_proj.weight.fill_(0.1)
            net.text_in.bias.fill_(0.1)
            net.text_proj.bias.fill_(0.1)
            a = net(latent, torch.tensor([1]), torch.randn(1, 77, 512))
            b = net(latent, torch.tensor([1]), torch.randn(1, 77, 512))
        self.assertFalse(torch.allclose(a, b))

    def test_prompt_summary_is_read_from_the_first_context_position(self):
        net = self._net()
        net.eval()
        context = torch.zeros(2, 78, 512)
        context[0, 0] = torch.randn(512)
        context[1, 0] = torch.randn(512)
        context[:, 1:] = torch.randn(2, 77, 512)

        summary = pool_context(context)
        self.assertTrue(torch.allclose(summary, context[:, 0]))
        self.assertFalse(torch.allclose(summary[0], summary[1]))


class TestDiffusion(unittest.TestCase):
    def setUp(self):
        self.diffusion = GaussianDiffusion(timesteps=100, schedule="cosine")

    def test_q_sample_at_t0_is_approximately_x0(self):
        x0 = torch.randn(2, 4, 2, 8, 8)
        noise = torch.randn_like(x0)
        xt = self.diffusion.q_sample(x0, torch.zeros(2, dtype=torch.long), noise)
        # alphas_cumprod[0] is just below 1, so a little noise survives.
        self.assertTrue(torch.allclose(xt, x0, atol=0.15))

    def test_q_sample_at_large_t_is_approximately_noise(self):
        x0 = torch.randn(2, 4, 2, 8, 8)
        noise = torch.randn_like(x0)
        t = torch.full((2,), 99, dtype=torch.long)
        xt = self.diffusion.q_sample(x0, t, noise)
        self.assertTrue(torch.allclose(xt, noise, atol=0.2))

    def test_x0_and_eps_predictions_roundtrip(self):
        x0 = torch.randn(2, 4, 2, 8, 8)
        eps = torch.randn_like(x0)
        t = torch.full((2,), 50, dtype=torch.long)
        xt = self.diffusion.q_sample(x0, t, eps)
        recovered_x0 = self.diffusion.predict_x0_from_eps(xt, t, eps)
        recovered_eps = self.diffusion.predict_eps_from_x0(xt, t, recovered_x0)
        self.assertTrue(torch.allclose(recovered_eps, eps, atol=1e-3))

    def test_ddim_returns_expected_shape(self):
        class ZeroModel:
            def __call__(self, x, t, context):
                return torch.zeros_like(x)

        out = self.diffusion.ddim_sample(
            ZeroModel(),
            (1, 4, 2, 8, 8),
            torch.device("cpu"),
            context=torch.randn(1, 77, 512),
            guidance_scale=2.0,
            steps=4,
        )
        self.assertEqual(out.shape, (1, 4, 2, 8, 8))

    def test_a_start_latent_is_kept_at_low_strength(self):
        # With a model that predicts zero noise, the sampler returns its
        # input almost unchanged; at low strength that input is the start
        # frame, so the clip begins as the image rather than as noise.
        class ZeroModel:
            def __call__(self, x, t, context):
                return torch.zeros_like(x)

        start = torch.full((1, 4, 2, 8, 8), 0.5)
        out = self.diffusion.ddim_sample(
            ZeroModel(),
            (1, 4, 2, 8, 8),
            torch.device("cpu"),
            context=None,
            steps=10,
            init_latents=start,
            strength=0.2,
        )
        self.assertEqual(out.shape, start.shape)
        self.assertLess(float((out - start).abs().mean()), 0.25)

    def test_a_start_latent_of_the_wrong_shape_is_refused(self):
        class ZeroModel:
            def __call__(self, x, t, context):
                return torch.zeros_like(x)

        with self.assertRaises(ValueError):
            self.diffusion.ddim_sample(
                ZeroModel(),
                (1, 4, 2, 8, 8),
                torch.device("cpu"),
                steps=4,
                init_latents=torch.zeros(1, 4, 2, 4, 4),
                strength=0.5,
            )

    def test_strength_changes_how_far_the_clip_moves(self):
        # The start latent survives more at low strength than at high.
        class ZeroModel:
            def __call__(self, x, t, context):
                return torch.zeros_like(x)

        start = torch.full((1, 4, 2, 8, 8), 0.5)
        torch.manual_seed(0)
        low = self.diffusion.ddim_sample(
            ZeroModel(),
            (1, 4, 2, 8, 8),
            torch.device("cpu"),
            steps=10,
            init_latents=start,
            strength=0.1,
        )
        torch.manual_seed(0)
        high = self.diffusion.ddim_sample(
            ZeroModel(),
            (1, 4, 2, 8, 8),
            torch.device("cpu"),
            steps=10,
            init_latents=start,
            strength=0.9,
        )
        low_distance = float((low - start).abs().mean())
        high_distance = float((high - start).abs().mean())
        self.assertGreater(high_distance, low_distance)

    def test_guidance_moves_the_prediction(self):
        class Model:
            def __call__(self, x, t, context):
                return torch.ones_like(x) * context.sum()

        class ConstantModel:
            def __call__(self, x, t, context):
                return torch.ones_like(x) * (0.0 if context is None else 1.0)

        base = Model()
        x = torch.randn(1, 4, 2, 8, 8)
        t = torch.zeros(1, dtype=torch.long)
        cond = torch.randn(1, 77, 512)
        with_guidance = self.diffusion._model_eps(base, x, t, cond, 3.0)
        without = self.diffusion._model_eps(base, x, t, cond, 1.0)
        self.assertFalse(torch.allclose(with_guidance, without))


class TestMedia(unittest.TestCase):
    def test_write_video_produces_a_decodable_clip(self):
        import av

        frames = (np.random.rand(6, 32, 32, 3) * 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_video(Path(tmp) / "clip.mp4", frames, fps=6)
            self.assertTrue(path.exists())
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                decoded = sum(1 for _ in container.decode(stream))
            self.assertEqual(decoded, 6)

    def test_a_long_clip_is_written_and_survives_the_flush(self):
        """A clip of a real length must not fail on the way out.

        The encoder was told one time base and the codec context another,
        so the frames were resampled into a base the mux did not agree
        with. That surfaced as "Invalid argument" when the clip was closed,
        and only for clips long enough to flush more than one group of
        packets, so a six-frame test never saw it.
        """

        import av

        frames = np.full((49, 64, 64, 3), 120, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_video(Path(tmp) / "clip.mp4", frames, fps=16)
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                times = [float(frame.time) for frame in container.decode(stream)]
            self.assertEqual(len(times), 49)
            # The frames are 16 per second apart, so the clip is three
            # seconds long and not, say, half a second or an hour.
            self.assertAlmostEqual(times[-1] - times[0], 48 / 16, places=2)


if __name__ == "__main__":
    unittest.main()
