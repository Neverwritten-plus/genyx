"""Where the repository lives on disk, and how legacy paths are resolved.

The project was renamed from HONEY to GENYX.  The package directory moved
from ``genyx/`` to ``genyx/`` and ``genyx_vision/`` to ``genyx_vision/``,
but plenty of things on disk still carry the old names: a checkpoint stores
the training paths it was trained with, a Kaggle dataset ships a
``genyx/checkpoints`` folder, and a shell script still points at the old
directory.

This module is the one place that knows about the rename.  It resolves a
path by trying the literal location first and the renamed location second,
so both layouts keep working and nothing has to be rewritten in place.
"""

from __future__ import annotations

from pathlib import Path

#: The package directory, i.e. ``<repo>/genyx``.
PACKAGE_DIR = Path(__file__).resolve().parent

#: The repository root, i.e. the directory that holds ``genyx/``.
REPO_ROOT = PACKAGE_DIR.parent

#: Directories that were renamed. The first element of a repository-relative
#: path is remapped through this table.
RENAMED_DIRECTORIES = {
    "honey": "genyx",
    "honey_vision": "genyx_vision",
}


#: Where checkpoints live.  They moved with the package, so the directory is
#: relative to the package rather than to the repository root.
CHECKPOINTS_DIR = PACKAGE_DIR / "checkpoints"

#: Where samples are written.
SAMPLES_DIR = PACKAGE_DIR / "samples"


def checkpoints_dir() -> Path:
    """The checkpoint directory, honouring a legacy layout.

    A repository that still has a top-level ``genyx/checkpoints`` directory
    keeps using it, so existing checkpoints are found without being moved.
    """

    legacy = REPO_ROOT / "honey" / "checkpoints"
    if legacy.exists() and not CHECKPOINTS_DIR.exists():
        return legacy
    return CHECKPOINTS_DIR


def canonical_path(value: str | Path) -> Path:
    """The same path with the renamed directories mapped to their new names.

    Only the first element is remapped: ``genyx/checkpoints/vae_last.pt``
    becomes ``genyx/checkpoints/vae_last.pt``.  Anything deeper is left
    alone, because those names are not ours to change.
    """

    path = Path(value)
    parts = path.parts
    if parts and parts[0] in RENAMED_DIRECTORIES:
        return Path(RENAMED_DIRECTORIES[parts[0]], *parts[1:])
    return path


def default_path(value: str) -> str:
    """A CLI default that follows the package around.

    The old defaults were repository-relative strings such as
    ``genyx/checkpoints/vae_last.pt`` which only resolved when the process
    happened to be started from the repository root.  They are now anchored
    to the package, so ``python -m genyx.sample`` works from anywhere.

    The first element names the package that owns the path: ``genyx`` and
    ``honey`` both point at the Core package, ``genyx_vision`` and
    ``honey_vision`` at the Vision package.  A path that starts with the
    package name is therefore resolved *inside* that package, not next to
    it — ``genyx/checkpoints/vae_last.pt`` is
    ``<repo>/genyx/checkpoints/vae_last.pt``, not ``<repo>/genyx/genyx/…``.
    """

    path = Path(value)
    parts = path.parts
    if not parts:
        return value
    head = parts[0]
    if head in RENAMED_DIRECTORIES:
        if head == "honey":
            return str(PACKAGE_DIR.joinpath(*parts[1:]))
        if head == "honey_vision":
            legacy = REPO_ROOT / "honey_vision"
            base = legacy if legacy.exists() else REPO_ROOT / RENAMED_DIRECTORIES[head]
            return str(base.joinpath(*parts[1:]))
        return str(PACKAGE_DIR.joinpath(*parts[1:]))
    if head == "genyx":
        return str(PACKAGE_DIR.joinpath(*parts[1:]))
    if head == "genyx_vision":
        base = REPO_ROOT / "genyx_vision"
        legacy = REPO_ROOT / "honey_vision"
        if not base.exists() and legacy.exists():
            base = legacy
        return str(base.joinpath(*parts[1:]))
    return str(PACKAGE_DIR / path)


def candidate_paths(value: str | Path) -> list[Path]:
    """Every location a repository-relative path could live in."""

    path = Path(value)
    if path.is_absolute():
        return [path]

    candidates: list[Path] = []
    for base in (Path.cwd(), REPO_ROOT):
        for variant in (path, canonical_path(path)):
            candidate = base / variant
            if candidate not in candidates:
                candidates.append(candidate)
    return candidates


def resolve_path(value: str | Path, *, must_exist: bool = False) -> Path:
    """Resolve a repository-relative path, honouring the old layout.

    The first candidate that exists wins.  When nothing exists the canonical
    (renamed) location is returned, so a path that is about to be written
    lands in the new layout and a path that is about to be read produces a
    sensible "file not found" rather than a legacy one.
    """

    for candidate in candidate_paths(value):
        if candidate.exists():
            return candidate

    fallback = Path.cwd() / canonical_path(value)
    if must_exist:
        raise FileNotFoundError(
            f"{value} was not found; looked in "
            + ", ".join(str(c) for c in candidate_paths(value))
        )
    return fallback


def resolve_legacy_path(value: str | Path) -> Path:
    """Resolve a path that is known to come from the legacy layout.

    Used for the paths stored inside old checkpoints and datasets, where the
    new name is tried first and the old one is the fallback.
    """

    path = Path(value)
    if path.is_absolute():
        return path
    renamed = REPO_ROOT / canonical_path(path)
    if renamed.exists():
        return renamed
    legacy = REPO_ROOT / path
    if legacy.exists():
        return legacy
    return renamed


def remap_config_path(value: str | Path | None) -> str | Path | None:
    """Point a configured path at the directory that actually exists.

    A checkpoint written before the rename carries paths such as
    ``genyx/data/extracted/UCF101_subset/train``.  The directory has moved
    to ``genyx/data/...``, so the stored path is remapped when the new one
    is there and the old one is not.  A path that does not exist anywhere
    is left alone: it may belong to another machine.

    The result stays relative, because a stored configuration is written
    into the next checkpoint and has to stay portable.
    """

    if value is None:
        return None
    path = Path(value)
    if path.is_absolute():
        return value

    canonical = canonical_path(path)
    for base in (Path.cwd(), REPO_ROOT):
        if (base / path).exists():
            return value
        if canonical != path and (base / canonical).exists():
            return str(canonical)
    return value
