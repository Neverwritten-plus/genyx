"""Generate one clip on a free GPU Space, for the web app.

The HONEY Vision tab is meant to be usable on a machine that has no GPU.
That is possible because a Hugging Face ZeroGPU Space serves the foundation
model over HTTP and needs no account to be called. This module is the thin
layer that turns one prompt into one clip on such a Space.

What it deliberately does not do is pretend the compute was local. The
returned report names the Space, the upstream weights and the hardware, so
a clip produced here can never be mistaken for one produced by a local
HONEY checkpoint.

Usage:
    python3 -m honey_vision.space_generate --prompt "a wave" --output clip.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import quota, remote_space
from .remote_run import build_values, upstream_for

#: The Space used when the caller does not name one.
DEFAULT_SPACE = "upsampler/wan-2-2-5b-video"

#: The endpoint used when the caller does not name one.
DEFAULT_API = "generate_video"

#: The environment variable a token is passed in through.
TOKEN_ENV = "HONEY_RUN_TOKEN"

#: How long the Space is given to produce a clip.
TIMEOUT = 1800


def generate_clip(
    prompt: str,
    output: str | Path,
    space_id: str = DEFAULT_SPACE,
    api_name: str = DEFAULT_API,
    seed: int = 0,
    steps: int = 20,
    height: int = 512,
    width: int = 512,
    frames: int = 49,
    guidance: float = 0.0,
    negative_prompt: str = "",
    start_image: str | Path | None = None,
    token: str = "",
) -> dict:
    """Generate one clip on a Space and write it to `output`.

    The Space's own published arguments decide the order and the values of
    the call, so a Space whose sliders are named differently still works.

    A `token` raises the shared ZeroGPU quota for this run. It is never
    written to the report and never stored; it lives only for the run.
    """

    prompt = prompt.strip()
    if not prompt:
        raise ValueError("write a prompt first")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    space = remote_space.describe(space_id)
    endpoint = remote_space.find_endpoints(space_id)[api_name]

    if endpoint.requires_image() and not start_image:
        raise ValueError(
            "this Space generates video from a starting frame; one is needed"
        )

    upstream = upstream_for(space_id, endpoint)

    uploaded = None
    if start_image:
        uploaded = remote_space.upload_file(space_id, str(start_image))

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
            "negative": negative_prompt,
            "image": {"path": uploaded} if uploaded else None,
            "randomize": False,
            "safe_mode": True,
            "nsfw_loras": False,
        },
    )

    started = time.perf_counter()
    with remote_space.run_token(token):
        try:
            result = remote_space.run(space_id, api_name, values, timeout=TIMEOUT)
        except RuntimeError as error:
            # A Space that has run out of quota says so in its own words.
            # That is worth remembering, because the status check cannot
            # see it and would otherwise offer a path that cannot work.
            if quota.is_quota_message(str(error)):
                quota.note_exhausted(space_id, str(error))
            raise
    elapsed = time.perf_counter() - started

    quota.note_success(space_id)

    from .remote_run import _find_video

    remote_path = _find_video(result)
    remote_space.download_file(space_id, remote_path, output)

    return {
        "path": str(output),
        "prompt": prompt,
        "seed": seed,
        "steps": steps,
        "resolution": [width, height],
        "frames": frames,
        "seconds": round(elapsed, 2),
        "space": space["host"],
        "space_id": space_id,
        "api_name": api_name,
        "model": upstream,
        "weights": "upstream open weights, unmodified",
        "hardware": "NVIDIA A10G (24 GB, Hugging Face ZeroGPU)",
        "local": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate one clip on a free GPU Space"
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--space", default=DEFAULT_SPACE)
    parser.add_argument("--api", default=DEFAULT_API)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--frames", type=int, default=49)
    parser.add_argument("--guidance", type=float, default=0.0)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--start-image", default=None)
    parser.add_argument("--report", default="")
    args = parser.parse_args()

    # The token is read from the environment and never from the command line,
    # because a command line is visible to every process on the machine.
    token = os.environ.get(TOKEN_ENV, "").strip()

    try:
        report = generate_clip(
            prompt=args.prompt,
            output=args.output,
            space_id=args.space,
            api_name=args.api,
            seed=args.seed,
            steps=args.steps,
            height=args.height,
            width=args.width,
            frames=args.frames,
            guidance=args.guidance,
            negative_prompt=args.negative_prompt,
            start_image=args.start_image,
            token=token,
        )
    except Exception as error:
        # The reason a run failed is the only useful thing about it, so it is
        # printed on its own rather than buried in a traceback.
        print(f"[honey-vision] {error}", file=sys.stderr)
        raise SystemExit(1)

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
