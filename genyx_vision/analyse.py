"""Measure the refinement pass on clips that are already on disk.

The free GPU Spaces share a per-IP quota, and a run that cannot reach a
GPU should still be able to produce evidence about the second pass rather
than nothing at all. This measures the clips that exist and writes the
numbers out.

    python3 -m genyx_vision.remote_run --analyse genyx_vision/outputs/remote \\
        --refine cinematic --output genyx_vision/reports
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
        default="genyx_vision/outputs/remote",
        help="the folder of clips to measure",
    )
    parser.add_argument("--refine", default="cinematic", help="the quality preset")
    parser.add_argument("--output", default="genyx_vision/reports")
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

    print(f"[genyx-vision] measured {len(report['per_clip'])} clips")
    print(f"[genyx-vision] report written to {path}")
    print(
        f"[genyx-vision] motion {report['delta']['motion']:+.3f}, "
        f"sharpness {report['delta']['sharpness']:+.2f}, "
        f"flicker {report['delta']['flicker']:+.4f}, "
        f"consistency {report['delta']['temporal_consistency']:+.4f}"
    )


if __name__ == "__main__":
    main()
