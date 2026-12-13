"""CLI behind the HONEY Vision web route.

The web app knows nothing about model paths, offload strategies or licences;
it calls this and gets a video back, or a clear error explaining that the
foundation model is not installed on this machine.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import PRESETS, get_config
from .registry import REGISTRY, describe

PROJECT_ROOT = Path(__file__).resolve().parents[1]

#: Where a local snapshot of the foundation model can live. On Colab this is
#: the Drive or Kaggle cache; on a workstation it is a download directory.
MODEL_DIR_ENV = "HONEY_VISION_MODEL_DIR"


def local_model_dir() -> str:
    return os.environ.get(MODEL_DIR_ENV, "").strip()


def status() -> dict:
    """Describe whether HONEY Vision can run here, and why not if it cannot."""

    model_dir = local_model_dir()
    installed = bool(model_dir) and Path(model_dir).exists()
    try:
        import torch

        cuda = torch.cuda.is_available()
        device = torch.cuda.get_device_name(0) if cuda else "cpu"
    except Exception:  # pragma: no cover - torch is always present in practice
        cuda = False
        device = "cpu"

    return {
        "ready": installed and cuda,
        "modelInstalled": installed,
        "modelDir": model_dir,
        "cuda": cuda,
        "device": device,
        "availableModels": sorted(REGISTRY),
        "presets": sorted(PRESETS),
        "defaultModel": get_config("wan-1.3b-t2v").repo_id,
        "note": (
            "HONEY Vision runs a pretrained open-weight video foundation. "
            "It needs a CUDA GPU and a local copy of the weights; see "
            "honey_vision/README.md."
        ),
    }


def sample(
    prompt: str,
    output: Path,
    preset: str = "wan-1.3b-t2v",
    steps: int | None = None,
    guidance: float | None = None,
    seed: int = 0,
    height: int | None = None,
    width: int | None = None,
    frames: int | None = None,
    adapter: str | None = None,
    device: str = "cuda",
) -> dict:
    """Generate one clip with the foundation model."""

    from .pipeline import build_pipeline, generate, load_lora_adapter, write_video

    config = get_config(preset)
    if local_model_dir():
        config.local_dir = local_model_dir()
    if steps is not None:
        config.num_inference_steps = steps
    if guidance is not None:
        config.guidance_scale = guidance
    if height is not None:
        config.height = height
    if width is not None:
        config.width = width
    if frames is not None:
        config.num_frames = frames
    config.seed = seed

    pipe = build_pipeline(config, device=device)
    if adapter:
        load_lora_adapter(pipe, adapter)

    clip, report = generate(pipe, config, prompt, seed=seed, device=device)
    written = write_video(output, clip, fps=config.fps)
    return {"path": str(written), **report.__dict__}


def main() -> None:
    parser = argparse.ArgumentParser(description="HONEY Vision runtime helper")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("status", help="print the status as JSON")

    sample_parser = subparsers.add_parser("sample", help="generate a clip")
    sample_parser.add_argument("--prompt", required=True)
    sample_parser.add_argument("--output", required=True)
    sample_parser.add_argument("--preset", default="wan-1.3b-t2v")
    sample_parser.add_argument("--steps", type=int, default=None)
    sample_parser.add_argument("--guidance", type=float, default=None)
    sample_parser.add_argument("--seed", type=int, default=0)
    sample_parser.add_argument("--height", type=int, default=None)
    sample_parser.add_argument("--width", type=int, default=None)
    sample_parser.add_argument("--frames", type=int, default=None)
    sample_parser.add_argument("--adapter", default=None)
    sample_parser.add_argument("--device", default="cuda")
    sample_parser.add_argument(
        "--report", default="", help="also write the run report as JSON to this path"
    )

    models_parser = subparsers.add_parser("models", help="list the supported foundations")
    models_parser.add_argument("--json", action="store_true")

    acceptance_parser = subparsers.add_parser(
        "acceptance", help="check a run's evidence against the acceptance criteria"
    )
    acceptance_parser.add_argument("--report", required=True)
    acceptance_parser.add_argument("--tuned", default=None)
    acceptance_parser.add_argument("--output", default=None)

    args = parser.parse_args()

    if args.command == "acceptance":
        from .acceptance import check_report, check_tuning

        report_path = Path(args.report)
        report = json.loads(report_path.read_text())
        verdict = check_report(report, report_path)
        print(verdict.render())
        result = {"baseline": verdict.as_dict()}
        if args.tuned:
            tuned_path = Path(args.tuned)
            tuned = json.loads(tuned_path.read_text())
            tuning = check_tuning(report, tuned)
            print()
            print(tuning.render())
            result["tuning"] = tuning.as_dict()
        if args.output:
            Path(args.output).write_text(json.dumps(result, indent=2))
            print(f"\nwritten to {args.output}")
        ok = verdict.passed and (not args.tuned or result["tuning"]["passed"])
        raise SystemExit(0 if ok else 1)

    if args.command == "status":
        print(json.dumps(status(), indent=2))
        return

    if args.command == "models":
        if args.json:
            print(json.dumps({key: vars(facts) for key, facts in REGISTRY.items()}, indent=2))
        else:
            print(describe())
        return

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = sample(
        prompt=args.prompt,
        output=output,
        preset=args.preset,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
        height=args.height,
        width=args.width,
        frames=args.frames,
        adapter=args.adapter,
        device=args.device,
    )
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
