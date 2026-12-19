"""Generate one clip on a free GPU Space, for the web app.

The GENYX Vision tab is meant to be usable on a machine that has no GPU.
That is possible because a Hugging Face ZeroGPU Space serves the foundation
model over HTTP and needs no account to be called. This module is the thin
layer that turns one prompt into one clip on such a Space.

What it deliberately does not do is pretend the compute was local. The
returned report names the Space, the upstream weights and the hardware, so
a clip produced here can never be mistaken for one produced by a local
GENYX checkpoint.

Usage:
    python3 -m genyx_vision.space_generate --prompt "a wave" --output clip.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import quota, remote_space
from .compat import env_var
from .remote_run import build_values, upstream_for

#: The Space used when the caller does not name one.
DEFAULT_SPACE = "upsampler/wan-2-2-5b-video"

#: The endpoint used when the caller does not name one.
DEFAULT_API = "generate_video"

#: The Spaces tried, in order, when the caller does not name one.
#:
#: The shared ZeroGPU quota is drawn down per machine and per Space, so a
#: quota that is spent on one Space is often still available on another.
#: The list is walked until one of them answers. `requires_image` marks the
#: Spaces whose video endpoint will only run from a starting frame; those
#: are skipped when the caller did not supply one.
SPACES: tuple[dict, ...] = (
    {
        "space_id": "upsampler/wan-2-2-5b-video",
        "api_name": "generate_video",
        "requires_image": False,
        "note": "Wan 2.2 5B, text to video",
    },
    {
        "space_id": "prashant-AI-ML/Wan-2.2-pro-Superb",
        "api_name": "generate_video",
        "requires_image": True,
        "note": "Wan 2.2 Pro, image to video",
    },
)

#: The environment variable a token is passed in through. The old name,
#: `GENYX_RUN_TOKEN`, is still read as a fallback.
TOKEN_ENV = "GENYX_RUN_TOKEN"

#: How long the Space is given to produce a clip.
TIMEOUT = 1800


def refine_remote_clip(path: str | Path, quality: str) -> dict:
    """Run the second pass over a clip that came back from a Space.

    The Space produces the clip; the second pass is what a clip looks like
    when it has been stabilised, sharpened and graded, and it is applied
    here so that a free GPU clip and a local one are finished the same way.
    The plan that was used is returned, so the report says what was done
    rather than asserting that it was done.
    """

    from genyx.media import write_video

    from .evaluate import load_clips
    from .quality import get_quality
    from .refine import refine_clip

    try:
        plan = get_quality(quality).plan
    except KeyError:
        return {"applied": False, "reason": f"unknown quality {quality!r}"}

    if plan.is_identity():
        return {"applied": False, "reason": "this quality asks for no second pass"}

    try:
        frames = load_clips([Path(path)])[0]
        refined = refine_clip(frames, plan)
        # The clip keeps the frame rate it came with; a second pass is not a
        # reason to change how long the clip lasts.
        write_video(path, refined, fps=_clip_fps(path))
    except Exception as error:  # a second pass must never lose a good clip
        return {"applied": False, "reason": str(error)[:200]}

    return {"applied": True, "plan": plan.as_dict()}


def _clip_fps(path: str | Path) -> int:
    """The frame rate of a file that is already written."""

    try:
        import av

        container = av.open(str(path))
        try:
            stream = container.streams.video[0]
            if stream.average_rate:
                return int(round(float(stream.average_rate)))
        finally:
            container.close()
    except Exception:
        pass
    return 16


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
    quality: str = "standard",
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

    # The foundation model reads the prompt literally, so a bare sentence
    # produces a bare result. The prompt engine adds the camera, the light
    # and the surface, and the negative prompt keeps the cheap artefacts
    # out. Both are recorded in the report, so what was actually asked for
    # is never a mystery.
    from .prompt import default_negative_prompt, describe_prompt, enhance_prompt

    described = describe_prompt(prompt)
    effective_prompt = enhance_prompt(prompt)
    effective_negative = default_negative_prompt(negative_prompt)

    # The cinematic contract turns camera direction into words, and character
    # profiles keep a face the same from shot to shot. Both are applied
    # after the style expansion so the camera terms read as the most
    # important instruction, which is what they are.
    from .characters import apply_profiles, consistency_report
    from .cinematic import expand_cinematic
    from .prompt import PROFILES

    profile_clauses = ()
    if described["profile"] in PROFILES:
        chosen = PROFILES[described["profile"]]
        profile_clauses = (chosen.shot, chosen.lens, chosen.lighting)

    with_characters = apply_profiles(effective_prompt)
    cinematic = expand_cinematic(with_characters, profile_clauses=profile_clauses)
    effective_prompt = cinematic.expanded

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
            "prompt": effective_prompt,
            "width": width,
            "height": height,
            "frames": frames,
            "steps": steps,
            "guidance": guidance,
            "seed": seed,
            "negative": effective_negative,
            "image": {"path": uploaded} if start_image else None,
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

    refined = refine_remote_clip(output, quality)

    # The clip is checked before it is handed on. A Space that returns a
    # file with the wrong length, or a still image with a video extension,
    # has not produced a clip, and the run must not be reported as a success.
    from genyx.gates import validate_video

    gate = validate_video(output)
    if not gate.passed:
        raise RuntimeError(
            f"the Space returned a video that failed the quality gate: {gate.summary()}"
        )

    return {
        "path": str(output),
        "prompt": prompt,
        "effective_prompt": effective_prompt,
        "negative_prompt": effective_negative,
        "prompt_profile": described["profile"],
        "camera_terms": cinematic.applied,
        "characters": consistency_report(prompt)["characters"],
        "quality": quality,
        "refine": refined,
        "gate": gate.as_dict(),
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


def available_spaces(start_image: str | Path | None = None) -> list[dict]:
    """The Spaces worth trying, best first, with the spent ones left out.

    A Space whose quota was spent recently is skipped: trying it again
    would fail the same way and would spend the time of the caller. The
    list is still returned, because a quota that is spent is a fact about
    the last quarter of an hour, not a permanent property.
    """

    usable = []
    for entry in SPACES:
        if entry["requires_image"] and not start_image:
            continue
        state = quota.quota_state(entry["space_id"])
        if state.get("exhausted"):
            continue
        usable.append(entry)
    return usable


def generate_clip_any(
    prompt: str,
    output: str | Path,
    start_image: str | Path | None = None,
    **kwargs,
) -> dict:
    """Generate a clip on the first Space that will answer.

    Each Space is tried in turn. A Space that has run out of quota is
    remembered and the next one is tried; a Space that fails for any
    other reason is tried as well, because a broken Space should not
    stop a run that another Space could serve. The report says which
    Space produced the clip and what happened to the others.
    """

    attempts: list[dict] = []
    candidates = available_spaces(start_image)
    # Each Space publishes its own endpoint name, so a caller who left the
    # API at the default gets the endpoint each Space actually has.
    requested_api = kwargs.pop("api_name", DEFAULT_API)

    if not candidates:
        raise RuntimeError(
            "No free GPU Space is available: every candidate's shared quota "
            "is spent, or every candidate needs a starting frame and none was "
            "given. Add a Hugging Face token to raise the quota."
        )

    last_error: Exception | None = None

    for entry in candidates:
        try:
            report = generate_clip(
                prompt=prompt,
                output=output,
                space_id=entry["space_id"],
                api_name=(
                entry["api_name"]
                if requested_api == DEFAULT_API
                else requested_api
            ),
                start_image=start_image,
                **kwargs,
            )
        except Exception as error:
            message = str(error)[:300]
            attempts.append({"space_id": entry["space_id"], "ok": False, "error": message})
            last_error = error
            continue

        attempts.append({"space_id": entry["space_id"], "ok": True})
        report["space_attempts"] = attempts
        report["spaces_tried"] = len(attempts)
        return report

    raise RuntimeError(
        "Every free GPU Space failed. "
        + "; ".join(f"{a['space_id']}: {a.get('error', 'failed')}" for a in attempts)
        + (f" (last error: {last_error})" if last_error else "")
    )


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
    parser.add_argument("--quality", default="standard")
    args = parser.parse_args()

    # The token is read from the environment and never from the command line,
    # because a command line is visible to every process on the machine.
    token = env_var(TOKEN_ENV)

    common = dict(
        prompt=args.prompt,
        output=args.output,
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
        quality=args.quality,
    )

    try:
        if args.space:
            # A named Space is used exactly as asked, failures included.
            report = generate_clip(space_id=args.space, **common)
        else:
            # No Space named: the list is walked until one answers.
            report = generate_clip_any(**common)
    except Exception as error:
        # The reason a run failed is the only useful thing about it, so it is
        # printed on its own rather than buried in a traceback.
        print(f"[genyx-vision] {error}", file=sys.stderr)
        raise SystemExit(1)

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
