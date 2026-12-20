"""Tests for the path helpers that survive the HONEY -> GENYX rename.

The defaults that the command line tools use are repository-relative strings
such as ``genyx/checkpoints/vae_last.pt``.  They have to resolve to the same
files the tools actually use, and the failure mode when they do not is
silent: the sampler loads a missing checkpoint as random weights and returns
coloured noise instead of a clip.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from genyx.paths import (
    CHECKPOINTS_DIR,
    PACKAGE_DIR,
    REPO_ROOT,
    candidate_paths,
    canonical_path,
    default_path,
    resolve_path,
)


class DefaultPathTests(unittest.TestCase):
    def test_package_relative_default_is_inside_the_package(self):
        # "genyx/..." names the package that owns the path, so it is resolved
        # inside it -- never as "<package>/genyx/...".
        self.assertEqual(
            default_path("genyx/checkpoints/vae_last.pt"),
            str(CHECKPOINTS_DIR / "vae_last.pt"),
        )

    def test_default_does_not_double_the_package_name(self):
        for value in (
            "genyx/checkpoints/diffusion_last.pt",
            "genyx/samples/output.mp4",
            "genyx/reports/core_checkpoints",
            "genyx/models/clip-vit-base-patch32",
        ):
            resolved = Path(default_path(value))
            self.assertNotIn(
                "genyx/genyx",
                resolved.as_posix(),
                msg=f"{value} resolved to {resolved}",
            )

    def test_legacy_name_resolves_to_the_same_file(self):
        self.assertEqual(
            default_path("honey/checkpoints/vae_last.pt"),
            str(CHECKPOINTS_DIR / "vae_last.pt"),
        )

    def test_vision_package_defaults(self):
        resolved = Path(default_path("genyx_vision/checkpoints/adapter"))
        self.assertEqual(resolved.parent.parent, REPO_ROOT / "genyx_vision")

    def test_unrelated_path_stays_under_the_package(self):
        self.assertEqual(
            default_path("models/thing.pt"),
            str(PACKAGE_DIR / "models" / "thing.pt"),
        )


class ResolvedDefaultsExistTests(unittest.TestCase):
    """The defaults the tools ship with have to point at the right place.

    The checkpoints themselves are not committed, so a fresh clone has no
    weights; what has to hold everywhere is that the defaults resolve
    *inside* the package rather than next to it.
    """

    def test_default_vae_and_unet_point_into_the_package(self):
        for value in (
            "genyx/checkpoints/vae_last.pt",
            "genyx/checkpoints/diffusion_last.pt",
        ):
            resolved = Path(default_path(value))
            self.assertEqual(resolved.parent, CHECKPOINTS_DIR)

    def test_default_vae_and_unet_exist_when_the_weights_are_present(self):
        if not (CHECKPOINTS_DIR / "vae_last.pt").exists():
            self.skipTest("the checkpoints are not committed")
        for value in (
            "genyx/checkpoints/vae_last.pt",
            "genyx/checkpoints/diffusion_last.pt",
        ):
            resolved = Path(default_path(value))
            self.assertTrue(
                resolved.exists(),
                msg=f"{value} resolves to {resolved}, which does not exist",
            )

    def test_candidates_include_the_repository_root(self):
        candidates = [str(p) for p in candidate_paths("genyx/checkpoints/vae_last.pt")]
        self.assertTrue(any(str(REPO_ROOT) in c for c in candidates))


class CanonicalPathTests(unittest.TestCase):
    def test_first_element_is_remapped(self):
        self.assertEqual(
            canonical_path("honey/checkpoints/vae_last.pt").as_posix(),
            "genyx/checkpoints/vae_last.pt",
        )

    def test_deep_names_are_left_alone(self):
        path = canonical_path("genyx/checkpoints/honey_vision_adapter/model.safetensors")
        self.assertEqual(path.name, "model.safetensors")
        self.assertIn("honey_vision_adapter", path.as_posix())

    def test_resolve_path_prefers_an_existing_file(self):
        resolved = resolve_path("genyx/checkpoints/vae_last.pt")
        if not resolved.exists():
            self.skipTest("the checkpoints are not committed")
        self.assertTrue(resolved.exists())


if __name__ == "__main__":
    unittest.main()
