"""Build a long clip out of segments and measure the joins.

    python scripts/long_form.py --prompt "a basketball player dunking" \
        --segments 4 --frames 32 --output honey/samples/long.mp4

Each segment is sampled on its own seed; the segments are then joined
with a short dissolve and the frame difference across every seam is
compared with the frame difference inside the clips. The report is
printed, not assumed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from honey import audio as honey_audio  # noqa: E402
from honey.longform import continuity_report, plan_segments, stitch_segments  # noqa: E402
from honey.media import write_video  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def sample_segment(
    prompt: str,
    output: Path,
    seed: int,
    frames: int,
    steps: int,
    fps: int,
) -> np.ndarray:
    """Sample one segment and return its frames."""

    subprocess.run(
        [
            sys.executable,
            "-m",
            "honey.sample",
            "--prompt",
            prompt,
            "--output",
            str(output),
            "--seed",
            str(seed),
            "--frames",
            str(frames),
            "--steps",
            str(steps),
            "--fps",
            str(fps),
        ],
        check=True,
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
    )

    decoded, _ = honey_audio.decode_video(output)
    return decoded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="a basketball player dunking at the hoop")
    parser.add_argument("--segments", type=int, default=3)
    parser.add_argument("--frames", type=int, default=32, help="frames per segment")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--blend", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="honey/samples/long.mp4")
    args = parser.parse_args()

    plan = plan_segments(args.segments * args.frames, args.frames, args.blend)
    print(
        f"[honey] {plan.segment_count} segments of {plan.segment_frames} frames, "
        f"seams at {list(plan.seam_indices)}, {plan.blend_frames}-frame dissolve"
    )

    with tempfile.TemporaryDirectory() as tmp:
        segments = []
        for index in range(plan.segment_count):
            seed = args.seed + index
            path = Path(tmp) / f"segment_{index}.mp4"
            frames = sample_segment(
                args.prompt, path, seed, plan.segment_frames, args.steps, args.fps
            )
            print(f"[honey] segment {index} (seed {seed}): {frames.shape[0]} frames")
            segments.append(frames)

        stitched = stitch_segments(segments, plan.blend_frames)
        report = continuity_report(stitched, plan.seam_indices)

        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(output, stitched, fps=args.fps)
        print(f"[honey] wrote {output}")

    report_path = output.with_suffix(".continuity.json")
    report_path.write_text(json.dumps(report, indent=1))
    print(f"[honey] continuity: {json.dumps(report)}")


if __name__ == "__main__":
    main()
