"""Making a long training run survivable.

A CPU run in this sandbox takes hours, and the ways it dies are ordinary:
the process is killed, the disk fills, a checkpoint is truncated, the loss
turns into NaN and the run keeps writing NaNs for another hour. None of
these are hard to detect once they have happened, and all of them are easy
to survive if the run is built to notice them.

This module provides:

* `CheckpointStore` — writes checkpoints with a SHA-256 manifest, keeps a
  rolling window of the most recent ones, promotes the best model by a
  score the run reports, and refuses to load a checkpoint whose digest does
  not match its manifest.
* `rng_state` / `restore_rng_state` — so a resumed run continues the same
  random stream instead of a different one.
* `LossGuard` — notices a loss that has stopped being a number or has
  blown up, and says so instead of training on noise.

The digest matters most in practice: a truncated checkpoint that still
loads as a tensor file is worse than no checkpoint at all, because the run
resumes from garbage and the damage is only visible much later.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


def file_digest(path: str | Path, chunk: int = 1 << 20) -> str:
    """The SHA-256 of a file, read in chunks so a big checkpoint is not held."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def rng_state() -> dict[str, Any]:
    """The state of every random source the run uses."""

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():  # pragma: no cover - needs a GPU
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> bool:
    """Put the random sources back where they were.

    Returns whether anything was restored. A checkpoint without the state
    is still usable — the run simply continues with a fresh stream.
    """

    if not state:
        return False
    try:
        if "python" in state:
            random.setstate(state["python"])
        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "torch" in state:
            torch.set_rng_state(state["torch"])
        if "torch_cuda" in state and torch.cuda.is_available():  # pragma: no cover
            torch.cuda.set_rng_state_all(state["torch_cuda"])
    except Exception:
        return False
    return True


@dataclass
class CheckpointStore:
    """A checkpoint directory with a manifest, retention and a best model."""

    directory: Path
    keep: int = 3
    prefix: str = "diffusion"
    manifest_name: str = "manifest.json"
    _best_score: float | None = field(default=None, init=False)
    _seen: list[Path] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.directory = Path(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    # -- paths ---------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.directory / self.manifest_name

    def path_for(self, step: int) -> Path:
        return self.directory / f"{self.prefix}_{step:06d}.pt"

    @property
    def latest_path(self) -> Path:
        return self.directory / f"{self.prefix}_last.pt"

    @property
    def best_path(self) -> Path:
        return self.directory / f"{self.prefix}_best.pt"

    # -- manifest ------------------------------------------------------
    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"entries": {}}
        try:
            data = json.loads(self.manifest_path.read_text("utf8"))
        except (OSError, ValueError):
            return {"entries": {}}
        if not isinstance(data, dict):
            return {"entries": {}}
        data.setdefault("entries", {})
        return data

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        temporary = self.manifest_path.with_name(self.manifest_path.name + ".tmp")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf8")
        os.replace(temporary, self.manifest_path)

    def record(self, path: str | Path, step: int, score: float | None = None) -> str:
        """Add a checkpoint to the manifest and return its digest."""

        digest = file_digest(path)
        manifest = self._load_manifest()
        manifest["entries"][Path(path).name] = {
            "step": int(step),
            "sha256": digest,
            "bytes": Path(path).stat().st_size,
            "score": score,
        }
        manifest.setdefault("best", None)
        self._write_manifest(manifest)
        return digest

    def digest_of(self, name: str) -> str | None:
        entry = self._load_manifest()["entries"].get(name)
        return entry["sha256"] if entry else None

    def _manifest_near(self, path: Path) -> dict[str, Any]:
        """The manifest that governs `path`.

        A checkpoint can be resumed from a directory other than the one the
        store writes to — a run moved to another disk, or an experiment
        copied in — and its digest lives in the manifest beside *it*, not in
        this store's. Reading that one is what lets a valid checkpoint be
        resumed across directories; falling back to this store's manifest
        keeps the in-place case unchanged.
        """

        if path.parent.resolve() == self.directory.resolve():
            return self._load_manifest()
        sibling = path.parent / self.manifest_name
        if not sibling.exists():
            return self._load_manifest()
        try:
            data = json.loads(sibling.read_text("utf8"))
        except (OSError, ValueError):
            return self._load_manifest()
        if not isinstance(data, dict):
            return self._load_manifest()
        data.setdefault("entries", {})
        return data

    # -- verification --------------------------------------------------
    def verify(self, path: str | Path) -> tuple[bool, str]:
        """Check a checkpoint against the manifest.

        A checkpoint that is not in the manifest is *unverified*, not broken:
        it may have been written before the manifest existed. That is
        reported separately from a digest mismatch, which means corruption.

        The manifest consulted is the one beside the checkpoint when it is
        outside the store's directory, so a run can be resumed after it is
        moved without the digest check refusing a perfectly good file.
        """

        path = Path(path)
        if not path.exists():
            return False, "the file is missing"
        entry = self._manifest_near(path)["entries"].get(path.name)
        expected = entry["sha256"] if entry else None
        if expected is None:
            return True, "not in the manifest, so it cannot be verified"
        actual = file_digest(path)
        if actual != expected:
            return False, (
                f"the digest does not match the manifest "
                f"(expected {expected[:12]}, found {actual[:12]})"
            )
        return True, "the digest matches the manifest"

    # -- writing -------------------------------------------------------
    def save(
        self,
        model: torch.nn.Module,
        step: int,
        ema=None,
        optimizer=None,
        config: dict | None = None,
        score: float | None = None,
        rng: dict | None = None,
    ) -> Path:
        """Write a checkpoint, update the manifest and apply retention."""

        from .train_utils import check_disk_headroom

        target = self.path_for(step)
        payload = {
            "model": model.state_dict(),
            "step": int(step),
            "config": config or {},
        }
        if ema is not None:
            payload["ema"] = ema.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if rng is not None:
            payload["rng"] = rng

        check_disk_headroom(target)
        temporary = target.with_name(target.name + ".tmp")
        try:
            torch.save(payload, temporary)
            os.replace(temporary, target)
        except OSError as error:
            temporary.unlink(missing_ok=True)
            raise OSError(f"could not write {target}: {error}") from error

        self.record(target, step, score)
        shutil.copyfile(target, self.latest_path)
        self.record(self.latest_path, step, score)
        self._prune()
        if score is not None and (self._best_score is None or score > self._best_score):
            self._best_score = score
            shutil.copyfile(target, self.best_path)
            self.record(self.best_path, step, score)
        return target

    def _prune(self) -> None:
        """Keep the most recent `keep` numbered checkpoints."""

        numbered = sorted(self.directory.glob(f"{self.prefix}_[0-9]*.pt"))
        for old in numbered[: max(0, len(numbered) - self.keep)]:
            old.unlink(missing_ok=True)
            manifest = self._load_manifest()
            manifest["entries"].pop(old.name, None)
            self._write_manifest(manifest)

    def load(
        self,
        model: torch.nn.Module,
        path: str | Path | None = None,
        ema=None,
        optimizer=None,
        map_location: str | torch.device = "cpu",
    ) -> tuple[int, bool]:
        """Load a checkpoint, refusing one whose digest does not match.

        Returns the step and whether the random stream was restored.
        """

        path = Path(path) if path else self.latest_path
        if not path.exists():
            raise FileNotFoundError(f"no checkpoint at {path}")

        ok, reason = self.verify(path)
        if not ok:
            raise ValueError(f"refusing to load {path}: {reason}")

        payload = torch.load(path, map_location=map_location, weights_only=False)
        result = model.load_state_dict(payload["model"], strict=False)
        if result.missing_keys:
            print(f"[honey] checkpoint {path} is missing keys: {result.missing_keys}")
        if result.unexpected_keys:
            print(f"[honey] checkpoint {path} has unused keys: {result.unexpected_keys}")
        if ema is not None and "ema" in payload:
            ema.load_state_dict(payload["ema"])
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        restored = restore_rng_state(payload.get("rng"))
        return int(payload.get("step", 0)), restored


class LossGuard:
    """Notice a loss that has stopped being a number.

    A NaN loss does not stop a run by itself: the gradients become NaN, the
    weights become NaN, and the checkpoint becomes a file full of NaNs that
    loads without complaint. The guard catches the first bad step and says
    so, and it remembers the last good value so the report can say how far
    the run had come.
    """

    def __init__(self, limit: float = 1e6):
        self.limit = limit
        self.last_good: float | None = None
        self.bad_step: int | None = None

    def check(self, loss: float) -> tuple[bool, str]:
        """Whether the loss is usable, and why not when it is not."""

        if loss is None or not math.isfinite(loss):
            return False, "the loss is not a finite number"
        if abs(loss) > self.limit:
            return False, f"the loss ({loss:.3g}) is far outside any plausible range"
        self.last_good = loss
        return True, ""

    def note_step(self, step: int) -> None:
        """Record which step went bad."""

        if self.bad_step is None:
            self.bad_step = step
