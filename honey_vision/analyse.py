"""Measure the refinement pass on clips that are already on disk.

The free GPU Spaces share a per-IP quota, and a run that cannot reach a
GPU should still be able to produce evidence about the second pass rather
than nothing at all. This measures the clips that exist and writes the
numbers out.

    python3 -m honey_vision.remote_run --analyse honey_vision/outputs/remote \\
        --refine cinematic --output honey_vision/reports
"""

from __future__ import annotations

import json
from pathlib import Path

from .remote_run import analyse_existing


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Measure the refinement pass on clips that are already on disk"
    )
    parser.add_argument(
        "--clips",
        default="honey_vision/outputs/remote",
        help="the folder of clips to measure",
    )
    parser.add_argument("--refine", default="cinematic", help="the quality preset")
    parser.add_argument("--output", default="honey_vision/reports")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    report = analyse_existing(
        args.clips,
        quality_name=args.refine,
        output_dir=args.output,
        device=args.device,
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"refinement_{args.refine}.json"
    path.write_text(json.dumps(report, indent=2))

    print(f"[honey-vision] measured {len(report['per_clip'])} clips")
    print(f"[honey-vision] report written to {path}")
    print(
        f"[honey-vision] motion {report['delta']['motion']:+.3f}, "
        f"sharpness {report['delta']['sharpness']:+.2f}, "
        f"flicker {report['delta']['flicker']:+.4f}, "
        f"consistency {report['delta']['temporal_consistency']:+.4f}"
    )


if __name__ == "__main__":
    main()
