"""Tests for how the sampler is started.

The runner resolves the checkpoint paths and then starts the sampler as a
subprocess. The paths it resolved have to reach the sampler, otherwise the
sampler goes looking for its own defaults and may pick a different file, or
none at all.
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from honey import runner
from honey.media import write_video


class TestSampleCommand(unittest.TestCase):
    def _run(self, vae: Path | None, unet: Path | None) -> list[str]:
        """Start the sampler with fake checkpoints and return its arguments."""

        directory = Path(tempfile.mkdtemp())
        output = directory / "out.mp4"
        # A real video, because the runner checks the file it is given
        # before it hands it on.
        frames = np.zeros((4, 32, 32, 3), dtype=np.uint8)
        frames[:, :, :, 0] = np.linspace(0, 255, 32, dtype=np.uint8)[None, None, :]
        frames[1:, :, :, 1] = 90
        write_video(output, frames, fps=8)

        completed = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="", stderr=""
        )

        with mock.patch.object(runner, "PROJECT_ROOT", directory), mock.patch.object(
            runner.subprocess, "run", return_value=completed
        ) as run:
            runner.sample(
                "a red kite over a beach",
                output,
                vae=vae,
                unet=unet,
            )

        return run.call_args.args[0]

    def test_the_resolved_checkpoints_reach_the_sampler(self):
        directory = Path(tempfile.mkdtemp())
        vae = directory / "vae_last.pt"
        unet = directory / "diffusion_last.pt"
        vae.write_bytes(b"x")
        unet.write_bytes(b"x")

        command = self._run(vae, unet)

        self.assertIn("--vae", command)
        self.assertIn("--unet", command)
        self.assertEqual(command[command.index("--vae") + 1], str(vae))
        self.assertEqual(command[command.index("--unet") + 1], str(unet))

    def test_the_prompt_and_the_seed_are_passed_on(self):
        directory = Path(tempfile.mkdtemp())
        vae = directory / "vae_last.pt"
        unet = directory / "diffusion_last.pt"
        vae.write_bytes(b"x")
        unet.write_bytes(b"x")

        command = self._run(vae, unet)

        self.assertEqual(command[command.index("--prompt") + 1], "a red kite over a beach")
        self.assertEqual(command[command.index("--seed") + 1], "0")


class TestUnetResolution(unittest.TestCase):
    def test_the_flat_checkpoint_is_used_when_there_is_no_preset_one(self):
        directory = Path(tempfile.mkdtemp())
        logs = directory / "honey" / "checkpoints"
        logs.mkdir(parents=True)
        (logs / "diffusion_last.pt").write_bytes(b"x")

        with mock.patch.object(runner, "PROJECT_ROOT", directory):
            resolved = runner.resolve_unet()

        self.assertEqual(resolved.name, "diffusion_last.pt")
        self.assertTrue(resolved.exists())

    def test_the_preset_checkpoint_is_preferred(self):
        directory = Path(tempfile.mkdtemp())
        logs = directory / "honey" / "checkpoints" / "cpu_base"
        logs.mkdir(parents=True)
        (logs / "diffusion_last.pt").write_bytes(b"x")

        with mock.patch.object(runner, "PROJECT_ROOT", directory):
            resolved = runner.resolve_unet()

        self.assertEqual(resolved.parent.name, "cpu_base")


if __name__ == "__main__":
    unittest.main()
