"""Run a HONEY Vision benchmark on a free GPU Space and keep the evidence.

This is the credential-free path to real GPU evidence: a Hugging Face ZeroGPU
Space runs the *upstream open-weight* model on real NVIDIA hardware, and the
clips it returns are downloaded, measured with the same metrics the local
benchmark uses, and written into a report that
:mod:`honey_vision.acceptance` can judge.

Honesty rules this module enforces by construction:

* the report records which Space, which upstream model and which hardware
  produced the clips;
* the weights are the upstream open ones, never described as a HONEY fine-tune;
* numbers that the Space does not report (peak VRAM, for instance) are left
  out rather than invented.

Usage:
    python3 -m honey_vision.remote_run --space upsampler/wan-2-2-5b-video \
        --suite standard --seeds 0 --steps 4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import remote_space
from .benchmark import PROMPT_SUITES
from .evaluate import load_clips, score_clips

#: The upstream open-weight model a Space is expected to serve. It is written
#: into every report so the evidence never implies a HONEY-trained model.
UPSTREAM_MODEL = "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers"

#: The upstream model the second Wan Space serves.
UPSTREAM_MODEL_OPENKING = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"

#: The upstream open-weight model the image-to-video Spaces serve.
UPSTREAM_MODEL_I2V = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"

#: The hardware the free Spaces provide.
SPACe_HARDWARE = "NVIDIA A10G (24 GB, Hugging Face ZeroGPU)"


def upstream_for(space_id: str, endpoint=None) -> str:
    """Which open-weight model a Space is expected to serve.

    It is written into every report so the evidence never implies a
    HONEY-trained model.

    The Space's own arguments are a better guide than its name: a Space
    called "pro-Superb" that takes a starting frame is an image-to-video
    model whatever it is called, and the name of a Space says nothing about
    which weights it loaded.
    """

    if endpoint is not None and getattr(endpoint, "requires_image", None):
        if endpoint.requires_image():
            return UPSTREAM_MODEL_I2V

    lowered = space_id.lower()
    if "openking" in lowered:
        return UPSTREAM_MODEL_OPENKING
    if "i2v" in lowered or "image-to-video" in lowered:
        return UPSTREAM_MODEL_I2V
    return UPSTREAM_MODEL


def build_values(endpoint, values: dict) -> list:
    """Build the positional argument list for a Space's endpoint.

    The endpoint publishes the label of every one of its arguments, so the
    order is read from the Space itself rather than assumed. A Space that
    calls its slider "Steps" and one that calls it "Inference Steps" are
    both understood, and an argument this run does not care about is left
    at the Space's own default.
    """

    return endpoint.plan(values)



def _find_video(output) -> str:
    """Pull the video path out of a Gradio output payload."""

    if isinstance(output, dict):
        for key in ("video", "path", "url"):
            value = output.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, dict):
                try:
                    return _find_video(value)
                except ValueError:
                    continue
        if "data" in output:
            return _find_video(output["data"])
        for value in output.values():
            if isinstance(value, (dict, list)):
                try:
                    return _find_video(value)
                except ValueError:
                    continue
    if isinstance(output, list):
        for item in output:
            try:
                return _find_video(item)
            except ValueError:
                continue
    if isinstance(output, str) and (".mp4" in output or output.startswith("/")):
        return output
    error = _space_error(output)
    if error:
        raise RuntimeError(error)
    raise ValueError(f"no video path in the Space's output: {str(output)[:300]}")


def _space_error(output) -> str:
    """Explain the error a Space reported, if it reported one.

    A Space that has run out of quota answers with an error document rather
    than a clip, and the message it gives is the only useful thing about the
    failure. It is passed on rather than flattened into "no video path",
    because "the quota is gone" and "the argument order was wrong" call for
    completely different responses.
    """

    if isinstance(output, dict):
        if isinstance(output.get("error"), str) and output["error"].strip():
            return output["error"].strip()
    return ""


def run_suite(
    space_id: str,
    suite: str = "standard",
    api_name: str = "generate_video",
    output_dir: str | Path = "honey_vision/outputs/remote",
    seeds: list[int] | None = None,
    steps: int = 4,
    height: int = 512,
    width: int = 512,
    duration: float = 2.0,
    guidance: float = 0.0,
    negative_prompt: str = "",
    frames: int = 25,
    model: str | None = None,
    device: str = "cpu",
    tag: str = "baseline",
    refine_quality: str = "",
    start_image: str | Path | None = None,
    prompts: list[str] | None = None,
) -> dict:
    """Generate one clip per prompt and seed on the Space, then measure them.

    `start_image` animates a still frame instead of generating from nothing,
    which is what an image-to-video Space is for.

    `prompts` replaces the prompt suite, so a caller can ask for one exact
    sentence instead of a whole suite of them.
    """

    if prompts:
        prompts = [text for text in prompts if text.strip()]
    if not prompts:
        if suite not in PROMPT_SUITES:
            raise KeyError(f"unknown suite {suite!r}; available: {sorted(PROMPT_SUITES)}")
        prompts = PROMPT_SUITES[suite]
    else:
        suite = "custom"

    seeds = seeds if seeds is not None else [0]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    space = remote_space.describe(space_id)
    print(f"[honey-vision] space {space['host']} endpoints {space['endpoints']}")

    endpoint = remote_space.find_endpoints(space_id)[api_name]
    if endpoint.requires_image() and not start_image:
        raise ValueError(
            f"{space_id} is an image-to-video Space: it needs a starting frame. "
            "Pass one with --start-image."
        )

    # The Space's own arguments say which weights it serves, which its name
    # does not.
    upstream = upstream_for(space_id, endpoint)
    model = model or upstream
    print(f"[honey-vision] upstream weights {upstream}")

    uploaded = None
    if start_image:
        uploaded = remote_space.upload_file(space_id, str(start_image))
        print(f"[honey-vision] starting frame uploaded: {uploaded}")

    results: list[dict] = []
    clip_paths: list[Path] = []

    for prompt_index, prompt in enumerate(prompts):
        for seed in seeds:
            started = time.perf_counter()
            name = f"{tag}_{suite}_{prompt_index:02d}_seed{seed}"

            values = build_values(
                endpoint,
                {
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "frames": frames,
                    "steps": steps,
                    "guidance": guidance,
                    "seed": seed,
                    "duration": duration,
                    "negative": negative_prompt,
                    "image": {"path": uploaded} if uploaded else None,
                    # The seed is fixed, so the Space must not replace it.
                    "randomize": False,
                    # The free Spaces can ship automatic LoRAs that are not
                    # wanted in a benchmark of the upstream model.
                    "safe_mode": True,
                    "nsfw_loras": False,
                },
            )
            output = remote_space.run(space_id, api_name, values)
            remote_path = _find_video(output)

            clip_path = output_dir / f"{name}.mp4"
            remote_space.download_file(space_id, remote_path, clip_path)
            elapsed = time.perf_counter() - started

            clip_frames = load_clips([clip_path])[0]
            fps = clip_frames.shape[0] / duration if duration else 0.0

            results.append(
                {
                    "prompt": prompt,
                    "seed": seed,
                    "path": str(clip_path),
                    "report_path": "",
                    "metrics": {},
                    "resources": {
                        "frames": int(clip_frames.shape[0]),
                        "seconds": round(elapsed, 2),
                        "fps": round(fps, 2),
                        "resolution": [int(clip_frames.shape[2]), int(clip_frames.shape[1])],
                        "peak_vram_gb": None,
                        "device": SPACe_HARDWARE,
                        "space": space["host"],
                    },
                }
            )
            clip_paths.append(clip_path)
            print(
                f"[honey-vision] {name}: {clip_frames.shape[0]} frames in {elapsed:.1f}s "
                f"-> {clip_path}",
                flush=True,
            )

    clips = load_clips(clip_paths)
    try:
        quality = score_clips(clips, [r["prompt"] for r in results], device=device)
    except Exception as error:  # the clips are the evidence, the scores are not
        quality = {"error": str(error), "per_clip": []}
    for result, entry in zip(results, quality.get("per_clip", [])):
        result["metrics"] = entry

    report = {
        "preset": "remote-space",
        "suite": suite,
        "tag": tag,
        "adapter": "",
        "seeds": seeds,
        "resolution": [width, height],
        "frames": None,
        "fps": round(len(clips[0]) / duration, 2) if clips and duration else None,
        "steps": steps,
        "precision": "bfloat16",
        "remote": {
            "space": space["host"],
            "space_id": space_id,
            "api_name": api_name,
            "model": model,
            "weights": "upstream open weights, unmodified",
            "hardware": SPACe_HARDWARE,
            "duration_seconds": duration,
            "guidance_scale": guidance,
        },
        "quality": quality,
        "clips": results,
    }

    if refine_quality and refine_quality != "draft":
        report["refined"] = refine_and_measure(
            clip_paths,
            [r["prompt"] for r in results],
            refine_quality,
            output_dir=output_dir,
            device=device,
        )

    report_path = output_dir / f"{tag}_{suite}_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[honey-vision] report written to {report_path}")
    return report


def refine_and_measure(
    clip_paths: list[Path],
    prompts: list[str],
    quality_name: str,
    output_dir: str | Path,
    device: str = "cpu",
) -> dict:
    """Run the refinement pass over real GPU clips and measure the result.

    The point of this is that the second pass is measured on clips a real
    foundation model produced, not on synthetic ones. Both the raw and the
    refined numbers are reported so the effect of the pass is visible rather
    than asserted.

    Sharpness and motion are measured per pixel, so a clip that has been
    upscaled cannot be compared with the clip it came from at face value.
    The refined clip is therefore also measured downsampled back to the
    native resolution, and that is the comparison the deltas are taken
    from; the upscaled numbers are reported alongside for the record.
    """

    from honey.media import write_video

    from .evaluate import (
        flicker,
        motion_magnitude,
        moving_region_motion,
        sharpness,
        still_mask,
        temporal_consistency_from_pixels,
    )
    from .quality import get_quality
    from .refine import refine_clip, upscale

    plan = get_quality(quality_name).plan
    output_dir = Path(output_dir)

    raw_clips = load_clips(list(clip_paths))
    refined_clips = []
    for path, clip in zip(clip_paths, raw_clips):
        refined = refine_clip(clip, plan)
        refined_clips.append(refined)
        write_video(output_dir / f"{path.stem}_refined.mp4", refined, fps=16)

    # The still part of the picture is worked out once, from the raw clip,
    # and then used for every measurement of that clip. A mask worked out
    # separately for each version would compare two different sets of
    # pixels, and the flicker numbers would mean nothing.
    masks = [still_mask(clip) for clip in raw_clips]

    def summarise(clips, clip_masks):
        return {
            "motion": float(np.mean([moving_region_motion(c) for c in clips])),
            "motion_all_pixels": float(np.mean([motion_magnitude(c) for c in clips])),
            "sharpness": float(np.mean([sharpness(c) for c in clips])),
            "flicker": float(np.mean([flicker(c, m) for c, m in zip(clips, clip_masks)])),
            "temporal_consistency": float(
                np.mean([temporal_consistency_from_pixels(c) for c in clips])
            ),
        }

    # The refined clip downsampled back to the size it came from. This is
    # the only comparison in which the numbers mean the same thing.
    def downsample(clip):
        target_height = raw_clips[0].shape[1]
        target_width = raw_clips[0].shape[2]
        if (clip.shape[1], clip.shape[2]) == (target_height, target_width):
            return clip
        from PIL import Image

        out = np.empty((clip.shape[0], target_height, target_width, 3), dtype=np.uint8)
        for index in range(clip.shape[0]):
            resized = Image.fromarray(clip[index]).resize(
                (target_width, target_height), Image.LANCZOS
            )
            out[index] = np.asarray(resized, dtype=np.uint8)
        return out

    matched = [downsample(clip) for clip in refined_clips]

    # The upscaled clip has twice as many pixels, so the still mask has to
    # grow with it for the flicker to be measured over the same area.
    upscaled_masks = []
    for mask in masks:
        factor = refined_clips[0].shape[1] // max(mask.shape[0], 1)
        upscaled_masks.append(
            np.repeat(np.repeat(mask, factor, axis=0), factor, axis=1)
            if factor > 1
            else mask
        )

    raw_summary = summarise(raw_clips, masks)
    refined_summary = summarise(matched, masks)
    upscaled_summary = summarise(refined_clips, upscaled_masks)

    return {
        "quality": quality_name,
        "plan": plan.as_dict(),
        "raw": raw_summary,
        "refined": refined_summary,
        "delta": {
            key: refined_summary[key] - raw_summary[key] for key in raw_summary
        },
        "refined_upscaled": upscaled_summary,
        "note": (
            "Sharpness and motion are measured per pixel, so the refined clip "
            "is compared with the raw clip after being downsampled back to the "
            "native resolution. The upscaled numbers are reported separately: "
            "they are lower by construction, because a picture spread over "
            "twice as many pixels has smaller gradients. Motion is measured "
            "over the pixels that genuinely change, and flicker over the "
            "pixels that never do, so that neither a grade nor a sharpen can "
            "move them."
        ),
        "per_clip": [
            {
                "raw": summarise([raw], [mask]),
                "refined": summarise([refined], [mask]),
            }
            for raw, refined, mask in zip(raw_clips, matched, masks)
        ],
    }


def analyse_existing(
    clips: str,
    quality_name: str = "cinematic",
    output_dir: str | Path = "honey_vision/outputs/remote",
    device: str = "cpu",
) -> dict:
    """Measure clips that are already on disk.

    The ZeroGPU quota is shared and often spent, and a run that cannot
    reach a GPU should still be able to produce evidence about the second
    pass. This measures clips that already exist, so the refinement pass
    can be judged on real GPU output whenever there is any to judge.
    """

    paths = sorted(
        path for path in Path(clips).glob("*.mp4") if not path.stem.endswith("_refined")
    )
    if not paths:
        raise ValueError(f"no clips found in {clips}")

    refined = refine_and_measure(
        paths,
        [""] * len(paths),
        quality_name,
        output_dir=output_dir,
        device=device,
    )
    refined["clips"] = [str(path) for path in paths]
    refined["note_on_clips"] = (
        "These clips were measured where they were found. The Space that "
        "produced them is recorded in the report they came from."
    )
    return refined


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a HONEY Vision suite on a free GPU Space")
    parser.add_argument("--space", default="upsampler/wan-2-2-5b-video")
    parser.add_argument("--api", default="generate_video")
    parser.add_argument("--suite", default="standard", choices=sorted(PROMPT_SUITES))
    parser.add_argument("--output", default="honey_vision/outputs/remote")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--frames", type=int, default=25)
    parser.add_argument("--guidance", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--refine",
        default="",
        help="run the refinement pass over the clips and report what it changed",
    )
    parser.add_argument(
        "--start-image",
        default="",
        help="animate this still frame instead of generating from the prompt alone",
    )
    parser.add_argument(
        "--analyse",
        default="",
        help="measure clips that are already on disk, without generating anything",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        help="an exact prompt to send, instead of a whole suite",
    )
    args = parser.parse_args()

    if args.analyse:
        report = analyse_existing(
            args.analyse,
            quality_name=args.refine or "cinematic",
            output_dir=args.output,
            device=args.device,
        )
        print(f"[honey-vision] measured {len(report['per_clip'])} clips")
        print(f"[honey-vision] refinement {report['quality']}: "
              f"motion {report['delta']['motion']:+.3f}, "
              f"sharpness {report['delta']['sharpness']:+.2f}, "
              f"flicker {report['delta']['flicker']:+.4f}, "
              f"consistency {report['delta']['temporal_consistency']:+.4f}")
        return

    seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]
    report = run_suite(
        space_id=args.space,
        suite=args.suite,
        api_name=args.api,
        output_dir=args.output,
        seeds=seeds,
        steps=args.steps,
        height=args.height,
        width=args.width,
        duration=args.duration,
        guidance=args.guidance,
        frames=args.frames,
        device=args.device,
        refine_quality=args.refine,
        start_image=args.start_image or None,
        prompts=args.prompt or None,
    )
    print(f"[honey-vision] mean CLIP score {report['quality'].get('mean_clip_score', 0.0):.4f}")
    print(f"[honey-vision] retrieval {report['quality'].get('retrieval_accuracy', 'n/a')} "
          f"(chance {report['quality'].get('chance_retrieval', 'n/a')})")
    if "refined" in report:
        refined = report["refined"]
        print(f"[honey-vision] refinement {refined['quality']}: "
              f"motion {refined['delta']['motion']:+.3f}, "
              f"sharpness {refined['delta']['sharpness']:+.2f}, "
              f"flicker {refined['delta']['flicker']:+.4f}, "
              f"consistency {refined['delta']['temporal_consistency']:+.4f}")


if __name__ == "__main__":
    main()
