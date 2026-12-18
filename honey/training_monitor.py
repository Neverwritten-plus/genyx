"""Deciding when to stop, and which checkpoint to keep.

A training run that goes to its step limit and hands back the last
checkpoint is not always the best answer. The last checkpoint is the one
that saw the most data, but the model may have been getting worse for hours
— the held-out loss can climb while the training loss keeps falling, which
is what overfitting looks like from the outside.

So a run needs two decisions, both of which are made on the *held-out*
measure and not on the training loss:

* **which checkpoint to keep** — the one with the best held-out score;
* **whether to keep going at all** — stop when the held-out score has not
  improved for a while.

Both live here as plain, testable objects: they hold no tensors and no
device state, so they can be reasoned about (and unit-tested) without
running a model.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EarlyStopper:
    """Stop when the held-out score stops improving.

    `mode` is `"max"` when a bigger score is better (retrieval accuracy,
    CLIP alignment) and `"min"` when a smaller one is (loss, error).

    `patience` is the number of *evaluations* without an improvement that
    are allowed before the run stops. `min_delta` is the smallest change
    that counts as an improvement, which keeps the run from reacting to
    noise in a metric measured on a few dozen clips.
    """

    patience: int = 0
    min_delta: float = 0.0
    mode: str = "max"
    best: float | None = None
    best_step: int | None = None
    since_improvement: int = 0
    evaluations: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("max", "min"):
            raise ValueError(f"unknown mode {self.mode!r}; use 'max' or 'min'")
        if self.patience < 0:
            raise ValueError("patience cannot be negative")

    def _is_better(self, score: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "max":
            return score > self.best + self.min_delta
        return score < self.best - self.min_delta

    def update(self, score: float, step: int) -> bool:
        """Record a score. Returns whether it is a new best."""

        self.evaluations += 1
        if self._is_better(score):
            self.best = score
            self.best_step = step
            self.since_improvement = 0
            return True
        self.since_improvement += 1
        return False

    @property
    def should_stop(self) -> bool:
        """Whether the patience has run out."""

        if self.patience <= 0:
            return False
        return self.since_improvement >= self.patience

    def state(self) -> dict[str, Any]:
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "best": self.best,
            "best_step": self.best_step,
            "since_improvement": self.since_improvement,
            "evaluations": self.evaluations,
        }

    def restore(self, state: dict[str, Any] | None) -> None:
        """Put the counters back after a restart."""

        if not state:
            return
        self.best = state.get("best")
        self.best_step = state.get("best_step")
        self.since_improvement = int(state.get("since_improvement", 0))
        self.evaluations = int(state.get("evaluations", 0))

    def save_state(self, path: str | Path) -> None:
        """Remember the counters so a restart does not lose the patience."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.state(), indent=2), "utf8")


@dataclass
class BestCheckpoint:
    """Keeps a copy of the checkpoint with the best held-out score.

    The copy is a plain file copy, so it survives a restart of the process
    and can be published to a dataset without the run having to be alive.
    """

    path: Path
    mode: str = "max"
    score: float | None = None
    step: int | None = None
    _history: list[dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)

    def _is_better(self, score: float) -> bool:
        if self.score is None:
            return True
        if self.mode == "max":
            return score > self.score
        return score < self.score

    def update(self, source: str | Path, score: float, step: int) -> bool:
        """Consider `source` for the best slot. Returns whether it won."""

        self._history.append({"step": step, "score": score})
        if not self._is_better(score):
            return False
        source = Path(source)
        if not source.exists():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, self.path)
        self.score = score
        self.step = step
        return True

    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def save_state(self, path: str | Path) -> None:
        """Remember the best score so a restart does not lose it."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "score": self.score,
                    "step": self.step,
                    "mode": self.mode,
                    "history": self._history[-50:],
                },
                indent=2,
            ),
            "utf8",
        )

    def restore_state(self, path: str | Path) -> None:
        """Read a saved best score back."""

        path = Path(path)
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text("utf8"))
        except (OSError, ValueError):
            return
        self.score = data.get("score")
        self.step = data.get("step")
        self._history = list(data.get("history", []))
