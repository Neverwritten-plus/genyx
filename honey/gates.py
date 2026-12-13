"""Quality gates: what a generated video has to satisfy before it is reported.

A generator that fails silently is worse than one that fails loudly, because
the failure is discovered downstream, in an edit, or by a viewer. A clip that
is empty, truncated, a still image with a video extension, or a different
length from the one that was asked for has not been generated, whatever the
process reported.

The checks here are the ones that can be made on the file itself, without a
GPU and without a judgement call: the file exists and has bytes, the
container decodes, the frame count and the frame rate are the ones that were
asked for, the resolution is the one that was asked for, the frames are not
blank, and the frames actually move. Everything that needs to be compared
against a reference — prompt adherence, character identity — is measured by
the evaluation code and reported separately.

Usage:
    from honey.gates import validate_video

    report = validate_video(path, frames=24, fps=12, size=(128, 128))
    if not report.passed:
        raise RuntimeError(report.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: The smallest file that can be a video.
MIN_BYTES = 512

#: A frame whose standard deviation is below this is a flat colour.
BLANK_STD = 1.0

#: The mean absolute difference between neighbouring frames below which the
#: clip is treated as a still image with a video extension.
STILL_DIFF = 0.35

#: How close to the requested frame rate a file has to be to count as it.
FPS_TOLERANCE = 0.5

#: How close to the requested resolution a file has to be to count as it.
SIZE_TOLERANCE = 2


@dataclass
class GateCheck:
    """One check and its outcome."""

    name: str
    passed: bool
    detail: str = ""
    value: object = None

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
            "value": self.value,
        }


@dataclass
class GateReport:
    """The outcome of every check on one file."""

    path: str = ""
    checks: list[GateCheck] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str = "", value: object = None) -> None:
        self.checks.append(GateCheck(name=name, passed=passed, detail=detail, value=value))

    @property
    def failures(self) -> list[GateCheck]:
        return [check for check in self.checks if not check.passed]

    @property
    def passed(self) -> bool:
        return not self.failures

    def summary(self) -> str:
        """The failures, as one sentence."""

        if self.passed:
            return f"{self.path or 'the clip'} passed every check"
        return "; ".join(f"{check.name}: {check.detail}" for check in self.failures)

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "passed": self.passed,
            "checks": [check.as_dict() for check in self.checks],
            "failures": [check.name for check in self.failures],
        }


def probe(path: str | Path) -> dict:
    """Read what the file actually is: its size, its frames and its rate.

    Returns a dictionary with ``ok`` false and a ``reason`` when the file
    cannot be read, rather than raising, so that a gate report can record
    the reason the file is unusable.
    """

    import av

    file_path = Path(path)
    if not file_path.exists():
        return {"ok": False, "reason": "the file does not exist"}

    size = file_path.stat().st_size
    if size < MIN_BYTES:
        return {"ok": False, "reason": f"the file is {size} bytes, which is too small to be a video"}

    try:
        container = av.open(str(file_path))
    except Exception as error:
        return {"ok": False, "reason": f"the file does not decode: {str(error)[:200]}"}

    try:
        stream = container.streams.video[0]
        rate = float(stream.average_rate) if stream.average_rate else 0.0
        frames: list[np.ndarray] = []
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
        if not frames:
            return {"ok": False, "reason": "the file decodes but holds no video frames"}

        array = np.stack(frames)
        width, height = int(stream.width), int(stream.height)
    except Exception as error:
        return {"ok": False, "reason": f"the frames could not be read: {str(error)[:200]}"}
    finally:
        try:
            container.close()
        except Exception:
            pass

    return {
        "ok": True,
        "bytes": size,
        "frames": array,
        "count": int(array.shape[0]),
        "fps": rate,
        "width": width,
        "height": height,
        "duration": (array.shape[0] / rate) if rate else 0.0,
    }


def validate_video(
    path: str | Path,
    frames: int | None = None,
    fps: float | None = None,
    size: tuple[int, int] | None = None,
    require_motion: bool = True,
) -> GateReport:
    """Check a generated video against what was asked for.

    `frames`, `fps` and `size` are the request. A value of None means the
    request did not state one, and the check is skipped rather than guessed.
    """

    report = GateReport(path=str(path))
    result = probe(path)

    if not result["ok"]:
        report.add("decodes", False, result["reason"])
        return report

    report.add("decodes", True, "the container and its frames were read")
    report.add("not_empty", True, f"{result['bytes']} bytes", result["bytes"])

    count = result["count"]
    if frames is not None:
        passed = count == frames
        report.add(
            "frame_count",
            passed,
            f"{count} frames, {frames} were asked for",
            count,
        )

    rate = result["fps"]
    if fps is not None:
        passed = abs(rate - float(fps)) <= FPS_TOLERANCE
        report.add("frame_rate", passed, f"{rate:.2f} fps, {fps} were asked for", rate)
    else:
        # The rate is always reported, even when none was asked for, because
        # a clip's rate is part of what was produced.
        report.add("frame_rate", True, f"{rate:.2f} fps", rate)

    width, height = result["width"], result["height"]
    if size is not None:
        want_width, want_height = size
        passed = (
            abs(width - want_width) <= SIZE_TOLERANCE
            and abs(height - want_height) <= SIZE_TOLERANCE
        )
        report.add(
            "resolution",
            passed,
            f"{width}x{height}, {want_width}x{want_height} were asked for",
            [width, height],
        )
    else:
        report.add("resolution", True, f"{width}x{height}", [width, height])

    array = result["frames"]
    stds = [float(frame.std()) for frame in array]
    blank = [index for index, value in enumerate(stds) if value < BLANK_STD]
    report.add(
        "not_blank",
        not blank,
        "every frame has detail" if not blank else f"{len(blank)} frames are flat",
        stds,
    )

    if require_motion and count > 1:
        difference = float(
            np.abs(array[1:].astype(np.float32) - array[:-1].astype(np.float32)).mean()
        )
        moved = difference > STILL_DIFF
        report.add(
            "has_motion",
            moved,
            f"the frames change by {difference:.2f} on average",
            difference,
        )

    return report
