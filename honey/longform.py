"""Long clips: plan the segments, stitch them, and measure the seams.

A 5-second clip is what a diffusion model can hold in its head. A
30-second scene is not. The honest way to build one is to generate it in
segments and be explicit about what happens at the joins.

This module does the part that can be measured on any machine:

* `plan_segments` decides how many segments a shot needs and where the
  seams fall.
* `stitch_segments` joins the segments with a short cross-fade, so the
  cut is a dissolve rather than a jump.
* `continuity_report` compares the frame difference across each seam
  with the frame difference inside the segments. A seam that looks like
  the rest of the clip is a seam the viewer will not notice; a seam
  that is an order of magnitude worse is a cut, and the report says so
  instead of pretending the clip is continuous.

What this is not: it is not reference-frame propagation. The segments are
generated independently here, and the dissolve hides the difference
rather than removing it. A model that can take the last frame of a
segment as the first frame of the next is a different mechanism, and
this module does not pretend to be one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SegmentPlan:
    """How one long shot is cut into pieces."""

    segment_frames: int
    segment_count: int
    seam_indices: tuple[int, ...]
    blend_frames: int

    @property
    def total_frames(self) -> int:
        return self.segment_count * self.segment_frames


def plan_segments(
    total_frames: int,
    segment_frames: int,
    blend_frames: int = 4,
) -> SegmentPlan:
    """Cut `total_frames` into segments of `segment_frames`.

    The blend length is clamped so it can never eat more than a quarter
    of a segment: a long dissolve over a short segment would just be a
    second copy of the same picture.
    """

    total_frames = max(int(total_frames), 1)
    segment_frames = max(int(segment_frames), 1)
    blend_frames = max(int(blend_frames), 0)

    limit = max(segment_frames // 4, 0)
    blend_frames = min(blend_frames, limit)

    count = max(1, -(-total_frames // segment_frames))
    seams = tuple(index * segment_frames for index in range(1, count))

    return SegmentPlan(
        segment_frames=segment_frames,
        segment_count=count,
        seam_indices=seams,
        blend_frames=blend_frames,
    )


def stitch_segments(
    segments: list[np.ndarray],
    blend_frames: int = 4,
) -> np.ndarray:
    """Join segments with a cross-fade over `blend_frames` at each seam.

    Each segment is (T, H, W, 3) uint8. The frames that overlap the seam
    are averaged, so the picture moves from one segment into the next
    instead of cutting.
    """

    if not segments:
        raise ValueError("no segments to stitch")
    if len(segments) == 1:
        return np.asarray(segments[0]).copy()

    blend_frames = max(int(blend_frames), 0)
    result = np.asarray(segments[0]).copy()

    for segment in segments[1:]:
        segment = np.asarray(segment)
        if blend_frames == 0:
            result = np.concatenate([result, segment], axis=0)
            continue

        # The frames at the end of the previous segment and the start of
        # this one are paired off and averaged.
        tail = result[-blend_frames:]
        head = segment[:blend_frames]
        pairs = min(tail.shape[0], head.shape[0])
        if pairs == 0:
            result = np.concatenate([result, segment], axis=0)
            continue

        weights = np.linspace(0.0, 1.0, pairs, dtype=np.float32)[:, None, None, None]
        mixed = (tail[:pairs] * (1.0 - weights) + head[:pairs] * weights).astype(np.uint8)

        result = np.concatenate([result[:-pairs], mixed, segment[pairs:]], axis=0)

    return result


def _frame_difference(frames: np.ndarray) -> float:
    """Mean absolute difference between consecutive frames."""

    if len(frames) < 2:
        return 0.0
    diff = np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32))
    return float(diff.mean())


def continuity_report(
    frames: np.ndarray,
    seam_indices: tuple[int, ...] | list[int],
) -> dict:
    """Compare the motion across each seam with the motion inside the clip.

    `seam_indices` are the frame positions where one segment ends and
    the next begins.
    """

    video = np.asarray(frames)
    if video.ndim != 4:
        raise ValueError("frames must be (T, H, W, 3)")

    interior = _frame_difference(video)

    seams = []
    for index in seam_indices:
        if index <= 0 or index >= len(video):
            continue
        jump = float(
            np.abs(
                video[index].astype(np.float32) - video[index - 1].astype(np.float32)
            ).mean()
        )
        ratio = jump / interior if interior > 1e-6 else (0.0 if jump < 1e-6 else float("inf"))
        seams.append({"index": index, "jump": round(jump, 4), "ratio": round(ratio, 3)})

    worst = max((seam["ratio"] for seam in seams), default=0.0)
    return {
        "frames": int(len(video)),
        "interior_difference": round(interior, 4),
        "seams": seams,
        "worst_seam_ratio": round(worst, 3),
        # A seam that moves like the rest of the clip is invisible. Twice
        # the interior motion is a visible jump.
        "continuous": worst <= 2.0,
    }
