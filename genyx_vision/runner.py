"""CLI behind the GENYX Vision web route.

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

from .compat import env_var, state_dir
from .config import PRESETS, get_config
from .quality import describe_qualities, get_quality
from .registry import REGISTRY, describe

PROJECT_ROOT = Path(__file__).resolve().parents[1]

#: Where a local snapshot of the foundation model can live. On Colab this is
#: the Drive or Kaggle cache; on a workstation it is a download directory.
#: The old name, `GENYX_VISION_MODEL_DIR`, is still read as a fallback.
MODEL_DIR_ENV = "GENYX_VISION_MODEL_DIR"

#: The foundation used when a still frame is given as the starting point.
I2V_PRESET = "wan-14b-i2v"


def local_model_dir() -> str:
    return env_var(MODEL_DIR_ENV)


def load_image(source: str):
    """Read a still frame and hand it to the pipeline.

    `source` is a path to an image file or a data URL. A data URL is what a
    browser can send without touching the filesystem, so it is accepted
    directly.

    The image is handed over as it is. The image-to-video pipeline resizes
    its input to the nearest supported size itself, and doing it here would
    only crop the picture a second time.
    """

    import base64
    import io

    from PIL import Image

    if source.startswith("data:"):
        _, _, payload = source.partition(",")
        raw = base64.b64decode(payload)
        return Image.open(io.BytesIO(raw)).convert("RGB")

    return Image.open(source).convert("RGB")


def core_status() -> dict:
    """Whether the local GENYX Core model can be sampled on this machine.

    GENYX Core is trained from scratch and runs on a CPU, so it is the path
    that still works on a machine with no GPU at all. It is reported here so
    the Vision tab can offer it rather than offering nothing.
    """

    try:
        from genyx.runner import status as core

        state = core()
    except Exception:  # pragma: no cover - the core package is always present
        return {"ready": False}

    return {
        "ready": bool(state.get("ready")),
        "vaeCheckpoint": bool(state.get("vaeCheckpoint")),
        "diffusionCheckpoint": bool(state.get("diffusionCheckpoint")),
        "training": state.get("training", {}),
    }


def status() -> dict:
    """Describe whether GENYX Vision can run here, and why not if it cannot.

    There are three ways to get a clip. The local one needs a CUDA GPU and a
    local copy of the foundation weights. The remote one hands the job to a
    free GPU Space over HTTP, which needs neither. The third is GENYX Core,
    our own model, which runs on a CPU. All three are reported, because a
    machine with no GPU is not a machine that cannot make video.
    """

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
        "qualities": describe_qualities(),
        "defaultModel": get_config("wan-1.3b-t2v").repo_id,
        "remote": remote_status(),
        "core": core_status(),
        "colab": colab_status(),
        "note": (
            "GENYX Vision runs a pretrained open-weight video foundation. "
            "It needs a CUDA GPU and a local copy of the weights to run "
            "locally; without them it runs on a free GPU Space instead, or "
            "on GENYX Core, our own model, which needs only a CPU. "
            "See genyx_vision/README.md."
        ),
    }


def colab_status() -> dict:
    """Describe the Colab GPU path: a user-run notebook behind a tunnel.

    Colab has no inbound network, so the notebook runs the reference server
    and publishes it through a Cloudflare quick tunnel, which needs no
    account. The worker URL is set with `GENYX_COLAB_URL` (or saved once in
    `~/.cache/genyx/colab.json`). Nothing here fabricates a backend: the
    probe is a real HTTP request to the worker's `/health`, and a URL that
    does not answer is reported as unreachable.
    """

    import json
    import os
    import urllib.request
    from pathlib import Path

    cache = state_dir() / "colab.json"
    url = env_var("GENYX_COLAB_URL")
    if not url and cache.exists():
        try:
            url = str(json.loads(cache.read_text()).get("url") or "").strip()
        except (OSError, ValueError):
            url = ""

    result: dict[str, object] = {
        "available": False,
        "reachable": False,
        "url": url,
        "hardware": "Google Colab GPU (T4 / L4, free tier)",
        "weights": "upstream open weights, unmodified",
        "error": "",
    }

    if not url:
        result["error"] = (
            "No Colab worker URL set. Run the Colab notebook and paste the "
            "tunnel URL into the studio, or set GENYX_COLAB_URL."
        )
        return result

    try:
        request = urllib.request.Request(
            f"{url.rstrip('/')}/health", headers={"User-Agent": "honey-vision"}
        )
        with urllib.request.urlopen(request, timeout=8) as response:
            payload = json.loads(response.read().decode() or "{}")
        result["reachable"] = True
        result["available"] = payload.get("status") == "ok"
        result["device"] = payload.get("device", "")
        result["version"] = payload.get("version", "")
        features = payload.get("features") or []
        result["features"] = features
        result["job_api"] = "jobs" in features
        if result["available"] and not result["job_api"]:
            result["error"] = (
                "The Colab worker is an older build without the job API. "
                "Restart the notebook runtime and Run all, then reconnect."
            )
        if result["available"]:
            result["hardware"] = f"Colab GPU · {payload.get('device', 'CUDA')}"
    except Exception as error:  # noqa: BLE001 - any failure is "unreachable"
        result["error"] = f"The Colab worker did not answer: {error}"

    return result


def remote_status() -> dict:
    """Describe the free GPU path, and whether it can be reached right now.

    Two things have to be true for a clip to come back from a Space: the
    Space has to be up, and the shared ZeroGPU quota for this machine has to
    have something left in it. Asking the Space whether it is up says
    nothing about the second, so the outcome of the last run is read back
    and reported: a quota that is spent is a reason not to offer the path,
    not a reason to pretend it is there.
    """

    from .space_generate import DEFAULT_SPACE, SPACES

    result: dict[str, object] = {
        "available": False,
        "reachable": False,
        "space": DEFAULT_SPACE,
        "spaceId": DEFAULT_SPACE,
        "hardware": "NVIDIA A10G (24 GB, Hugging Face ZeroGPU)",
        "weights": "upstream open weights, unmodified",
        "error": "",
        "quota": "unknown",
    }

    try:
        from . import remote_space
        from .quota import quota_state

        space = remote_space.describe(DEFAULT_SPACE)
        result["space"] = space["host"]
        # The Space is up. Whether the shared quota it draws on is spent is
        # a separate fact, kept here, because only a run can tell.
        result["reachable"] = True
        result["available"] = True

        quota = quota_state(DEFAULT_SPACE)
        # "stale" means the failure we recorded is old enough that we no
        # longer trust it -- not that the quota came back. Only a recorded
        # success says that.
        result["quota"] = (
            "spent"
            if quota["exhausted"]
            else "stale"
            if quota.get("stale")
            else "restored"
            if quota.get("restored")
            else "unknown"
        )
        if quota["exhausted"]:
            result["error"] = (
                quota["message"]
                or "The shared free GPU quota for this machine is spent."
            )

        # The quota is drawn down per Space as well as per machine, so a
        # quota that is spent on one Space is often still there on another.
        # The studio shows which ones are worth trying.
        result["spaces"] = [
            {
                "spaceId": entry["space_id"],
                "note": entry["note"],
                "requiresImage": entry["requires_image"],
                "quota": (
                    "spent"
                    if quota_state(entry["space_id"])["exhausted"]
                    else "stale"
                    if quota_state(entry["space_id"]).get("stale")
                    else "restored"
                    if quota_state(entry["space_id"]).get("restored")
                    else "unknown"
                ),
            }
            for entry in SPACES
        ]
    except Exception as error:
        result["error"] = str(error)[:400]

    return result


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
    quality: str = "standard",
    negative_prompt: str = "",
    enhance: bool = True,
    upscale: int | None = None,
    image: str | None = None,
) -> dict:
    """Generate one clip with the foundation model.

    `image` is the path to a still frame. When it is given the clip is
    generated from that image instead of from the prompt alone.
    """

    from dataclasses import replace

    from .pipeline import build_pipeline, generate, load_lora_adapter, write_video
    from .prompt import default_negative_prompt, enhance_prompt
    from .refine import refine_clip

    quality_preset = get_quality(quality)

    config = get_config(preset)
    if local_model_dir():
        config.local_dir = local_model_dir()
    if image and config.task != "i2v":
        # The text-to-video pipelines have no image input at all; asking them
        # for one fails inside diffusers with a message that says nothing about
        # the cause. The image-to-video foundation is used instead.
        config = get_config(I2V_PRESET)
        if local_model_dir():
            config.local_dir = local_model_dir()
    if steps is not None:
        config.num_inference_steps = steps
    else:
        config.num_inference_steps = quality_preset.steps
    if guidance is not None:
        config.guidance_scale = guidance
    else:
        config.guidance_scale = quality_preset.guidance
    if height is not None:
        config.height = height
    if width is not None:
        config.width = width
    if frames is not None:
        config.num_frames = frames
    config.seed = seed

    effective_prompt = enhance_prompt(prompt) if enhance else prompt.strip()
    negative = default_negative_prompt(negative_prompt)

    pipe = build_pipeline(config, device=device)
    if adapter:
        load_lora_adapter(pipe, adapter)

    clip, report = generate(
        pipe,
        config,
        effective_prompt,
        negative_prompt=negative,
        image=load_image(image) if image else None,
        seed=seed,
        device=device,
    )

    plan = quality_preset.plan
    if upscale is not None:
        plan = replace(plan, upscale=max(1, int(upscale)))
    if not plan.is_identity():
        clip = refine_clip(clip, plan)

    written = write_video(output, clip, fps=config.fps)
    return {
        "path": str(written),
        "quality": quality_preset.name,
        "effectivePrompt": effective_prompt,
        "negativePrompt": negative,
        "refine": plan.as_dict(),
        **report.__dict__,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GENYX Vision runtime helper")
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
        "--quality",
        default="standard",
        help="draft | standard | cinematic | ultra | custom",
    )
    sample_parser.add_argument(
        "--negative-prompt",
        default="",
        help="extra terms to keep out of the clip, on top of the defaults",
    )
    sample_parser.add_argument(
        "--no-enhance",
        action="store_true",
        help="send the prompt exactly as written, without the camera and light clauses",
    )
    sample_parser.add_argument(
        "--upscale",
        type=int,
        default=None,
        help="override the upscale factor the quality preset asks for",
    )
    sample_parser.add_argument(
        "--report", default="", help="also write the run report as JSON to this path"
    )
    sample_parser.add_argument(
        "--image",
        default=None,
        help="path to a still frame to animate instead of generating from the prompt alone",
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
        quality=args.quality,
        negative_prompt=args.negative_prompt,
        enhance=not args.no_enhance,
        upscale=args.upscale,
        image=args.image,
    )
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
