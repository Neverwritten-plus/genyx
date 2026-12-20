"""The sampler must not quietly produce noise from missing checkpoints.

The failure mode this pins down is subtle: the sampler used to warn that a
checkpoint was missing and then carry on with random weights, which returns
coloured noise.  That output looks like a broken model rather than a broken
path, so the CLI now refuses to sample at all unless the caller asks for the
random-weight behaviour explicitly.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class SampleCliGuardTests(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "genyx.sample", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=600,
        )

    def test_missing_checkpoint_is_an_error(self):
        result = self._run(
            "--prompt",
            "a bouncing ball",
            "--unet",
            "genyx/checkpoints/does_not_exist.pt",
            "--vae",
            "genyx/checkpoints/does_not_exist.pt",
            "--steps",
            "1",
            "--output",
            "/tmp/genyx_missing_checkpoint.mp4",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no checkpoint found", result.stdout + result.stderr)

    def test_the_random_weight_fallback_is_opt_in(self):
        result = self._run("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--allow-random-weights", result.stdout)

    def test_the_defaults_resolve_to_the_real_checkpoints(self):
        result = self._run("--help")
        self.assertEqual(result.returncode, 0)
        # The defaults are printed as argparse options; what matters is that
        # they point inside the package rather than beside it.
        self.assertNotIn("genyx/genyx/checkpoints", result.stdout)


if __name__ == "__main__":
    unittest.main()
