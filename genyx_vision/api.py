"""The inference interface GENYX Vision exposes to other systems.

This module defines a **contract**, not an integration. The ETERNYX Universe,
the ETERNYX Agent and NeverWritten are production platforms, and nothing here
touches them. What this file does is pin down the request and response shapes
so that, when a platform is ready to call a video engine, the call does not
have to be re-invented.

The contract is versioned (`v1`), the error format is uniform, and every
response carries the measurements that were taken while the clip was made —
the resource numbers are part of the answer, not an afterthought.

See `API.md` for the wire format.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

API_VERSION = "v1"

#: Capabilities this build of the server exposes. A client (and the Colab
#: notebook) can read this from `/health` to tell a current server from one
#: started before a feature existed — a stale process on the same port would
#: otherwise answer with a 404 that looks like a client bug.
FEATURES = ("jobs",)

#: The limits the contract guarantees. A request outside them is rejected
#: with a clear error rather than being silently clamped.
LIMITS = {
    "prompt_max_chars": 2000,
    "width_min": 64,
    "width_max": 1920,
    "height_min": 64,
    "height_max": 1920,
    "width_multiple": 16,
    "height_multiple": 16,
    "frames_min": 5,
    "frames_max": 121,
    "steps_min": 4,
    "steps_max": 100,
    "guidance_min": 1.0,
    "guidance_max": 15.0,
}


@dataclass
class VideoRequest:
    """A text-to-video request.

    Defaults match the 480p preset so a minimal request is a sensible one.
    """

    prompt: str
    negative_prompt: str = ""
    width: int = 832
    height: int = 480
    num_frames: int = 49
    steps: int = 30
    guidance: float = 5.0
    seed: int = 0
    fps: int = 16
    preset: str = "wan-1.3b-t2v"
    adapter: str | None = None
    #: Set to false to skip the metrics; they need CLIP and cost a little time.
    measure: bool = True
    #: draft | standard | cinematic | ultra | custom
    quality: str = "standard"
    #: Set to false to send the prompt exactly as written.
    enhance_prompt: bool = True
    #: A still frame to animate, as a path or a data URL.
    image: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class VideoResponse:
    """The answer to a request."""

    request_id: str
    status: str  # queued | running | completed | failed
    version: str = API_VERSION
    created_at: float = field(default_factory=time.time)
    video_path: str | None = None
    video_bytes: int | None = None
    mime_type: str = "video/mp4"
    seed: int = 0
    prompt: str = ""
    effective_prompt: str = ""
    quality: str = ""
    model: str = ""
    adapter: str = ""
    measurements: dict = field(default_factory=dict)
    error: str | None = None
    attribution: str = (
        "Generated with GENYX Vision, which fine-tunes the pretrained open-weight "
        "video foundation Wan2.1 (Alibaba, Apache-2.0)."
    )

    def as_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), indent=2)


class RequestError(ValueError):
    """A request that cannot be served, with a machine-readable reason."""

    def __init__(self, message: str, field_name: str = "", status: int = 400):
        super().__init__(message)
        self.field_name = field_name
        self.status = status

    def as_dict(self) -> dict:
        return {
            "error": str(self),
            "field": self.field_name,
            "status": self.status,
        }


def validate(request: VideoRequest) -> VideoRequest:
    """Check a request against the contract, or explain why it cannot be served."""

    prompt = (request.prompt or "").strip()
    if not prompt:
        raise RequestError("a prompt is required", "prompt")
    if len(prompt) > LIMITS["prompt_max_chars"]:
        raise RequestError(
            f"the prompt is longer than {LIMITS['prompt_max_chars']} characters",
            "prompt",
        )

    for name in ("width", "height"):
        value = getattr(request, name)
        if value < LIMITS[f"{name}_min"] or value > LIMITS[f"{name}_max"]:
            raise RequestError(
                f"{name} must be between {LIMITS[f'{name}_min']} and {LIMITS[f'{name}_max']}",
                name,
            )
        if value % LIMITS[f"{name}_multiple"]:
            raise RequestError(
                f"{name} must be a multiple of {LIMITS[f'{name}_multiple']}",
                name,
            )

    if not (LIMITS["frames_min"] <= request.num_frames <= LIMITS["frames_max"]):
        raise RequestError(
            f"num_frames must be between {LIMITS['frames_min']} and {LIMITS['frames_max']}",
            "num_frames",
        )
    if not (LIMITS["steps_min"] <= request.steps <= LIMITS["steps_max"]):
        raise RequestError(
            f"steps must be between {LIMITS['steps_min']} and {LIMITS['steps_max']}",
            "steps",
        )
    if not (LIMITS["guidance_min"] <= request.guidance <= LIMITS["guidance_max"]):
        raise RequestError(
            f"guidance must be between {LIMITS['guidance_min']} and {LIMITS['guidance_max']}",
            "guidance",
        )

    from .quality import QUALITY_PRESETS

    if request.quality not in QUALITY_PRESETS:
        raise RequestError(
            f"quality must be one of: {', '.join(sorted(QUALITY_PRESETS))}",
            "quality",
        )

    request.prompt = prompt
    return request


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


def _frames_are_finite(frames) -> bool:
    """True when every pixel is a real number.

    A sampler that overflows in fp16 fills the frames with NaNs, and NaNs
    become a black clip instead of an error. The contract reports failures,
    so they are caught before the clip is written.
    """

    import numpy as np

    array = np.asarray(frames)
    if array.size == 0:
        return True
    return bool(np.isfinite(array).all())


def run(
    request: VideoRequest,
    device: str = "cuda",
    provided: set[str] | None = None,
) -> VideoResponse:
    """Serve a request: validate it, generate the clip, measure it.

    This is the reference implementation of the contract. It is blocking,
    because a free GPU session generates a clip in minutes and a queue would
    add state without adding value.

    `provided` names the fields the caller actually sent. A field that was
    left at its default follows the quality preset; a field the caller set
    wins over it.
    """

    request_id = new_request_id()
    try:
        validate(request)
    except RequestError as error:
        return VideoResponse(
            request_id=request_id,
            status="failed",
            prompt=(request.prompt or "")[:200],
            error=str(error),
        )

    from .config import get_config
    from .pipeline import (
        build_pipeline,
        generate_with_recovery,
        get_pipeline,
        load_lora_adapter,
        save_result,
    )
    from .prompt import default_negative_prompt, enhance_prompt
    from .quality import get_quality
    from .refine import refine_clip
    from .runner import I2V_PRESET, load_image

    sent = provided or set()
    quality = get_quality(request.quality)

    output_dir = Path("genyx_vision/outputs/api")
    try:
        config = get_config(request.preset)
        image = load_image(request.image) if request.image else None
        if image is not None and config.task != "i2v":
            config = get_config(I2V_PRESET)
        config.height = request.height
        config.width = request.width
        config.num_frames = request.num_frames
        config.fps = request.fps
        config.num_inference_steps = (
            request.steps if "steps" in sent else quality.steps
        )
        config.guidance_scale = (
            request.guidance if "guidance" in sent else quality.guidance
        )
        config.seed = request.seed

        effective_prompt = (
            enhance_prompt(request.prompt) if request.enhance_prompt else request.prompt
        )
        negative_prompt = default_negative_prompt(request.negative_prompt)

        pipe = get_pipeline(config, device=device, adapter=request.adapter)

        frames, report = generate_with_recovery(
            pipe,
            config,
            effective_prompt,
            build_pipe=lambda cfg: get_pipeline(
                cfg, device=device, adapter=request.adapter
            ),
            negative_prompt=negative_prompt,
            image=image,
            seed=request.seed,
            device=device,
        )

        # A sampler that overflowed produces NaNs, which become a black clip
        # rather than an error. That is worse than a failure, so it is caught
        # here and reported as one.
        if not _frames_are_finite(frames):
            raise RuntimeError(
                "the sampler produced non-finite pixels; the request is too "
                "large for this GPU. Ask for fewer frames or a smaller size."
            )

        if not quality.plan.is_identity():
            frames = refine_clip(frames, quality.plan)
            report.extra["refine"] = quality.plan.as_dict()

        written, report_path = save_result(
            output_dir / f"{request_id}.mp4",
            frames,
            report,
            fps=request.fps,
            report_path=output_dir / f"{request_id}.json",
        )

        measurements = report.as_dict()
        if request.measure:
            from .evaluate import clip_score, ClipScorer

            scorer = ClipScorer(device=device)
            measurements["clip_score"] = clip_score(scorer, frames, request.prompt)

        model = config.repo_id
        if request.adapter:
            # The clip comes from the base weights *plus* the trained adapter,
            # and the client is told which.
            model = f"{config.repo_id} + GENYX Vision adapter"

        return VideoResponse(
            request_id=request_id,
            status="completed",
            video_path=str(written),
            video_bytes=written.stat().st_size,
            seed=request.seed,
            prompt=request.prompt,
            effective_prompt=effective_prompt,
            quality=quality.name,
            model=model,
            adapter=request.adapter or "",
            measurements=measurements,
        )
    except Exception as error:  # noqa: BLE001 - the contract reports failures
        return VideoResponse(
            request_id=request_id,
            status="failed",
            prompt=(request.prompt or "")[:200],
            error=str(error),
        )


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    device: str = "cuda",
    adapter: str | None = None,
) -> None:
    """A small reference server exposing the contract over HTTP.

    It exists so the contract can be exercised end to end before any
    production platform is pointed at it. Nothing here is a recommendation
    about how ETERNYX or NeverWritten should integrate.

    Generation is exposed as a **job**, not a blocking call. A clip takes
    minutes on a GPU, and anything in front of this server — a Cloudflare
    quick tunnel, a load balancer — will cut a request that produces no bytes
    for long enough. Cloudflare's edge gives up at 100 seconds and answers
    the caller with a 524. A blocking generate would therefore work over a
    LAN and fail over a tunnel, which is exactly the bug this shape removes:
    the submit call returns at once, the work happens on a worker thread, and
    the client polls. No single request outlives the timeout.

    Endpoints:

      GET  /health                -> liveness, device, limits
      POST /v1/videos             -> run one clip, blocking (the JSON contract)
      POST /v1/clip               -> run one clip, blocking (the MP4; LAN only)
      POST /v1/jobs               -> submit a job, returns {job_id} at once
      GET  /v1/jobs/<id>          -> job state, and the measurements so far
      GET  /v1/jobs/<id>/clip     -> the MP4 once the job is completed
    """

    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from .jobs import JobTable

    JOBS = JobTable()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: dict, content_type="application/json"):
            body = json.dumps(payload, indent=2).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_clip(self, response: dict) -> None:
            video_path = response.get("video_path")
            if not video_path or not Path(video_path).exists():
                self._send(500, {"error": "the job has no clip on disk"})
                return
            try:
                data = Path(video_path).read_bytes()
            except OSError as error:
                self._send(500, {"error": str(error)})
                return
            self.send_response(200)
            self.send_header("Content-Type", response.get("mime_type", "video/mp4"))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Honey-Model", str(response.get("model", "")))
            self.send_header("X-Honey-Prompt", str(response.get("effective_prompt", "")))
            self.send_header("X-Honey-Where", f"Colab GPU · {response.get('model', '')}")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802 - the http.server API
            path = self.path.rstrip("/")
            if path in ("/health", f"/{API_VERSION}/health"):
                self._send(
                    200,
                    {
                        "status": "ok",
                        "version": API_VERSION,
                        "features": list(FEATURES),
                        "device": device,
                        "adapter": bool(adapter),
                        "limits": LIMITS,
                        "jobs": JOBS.count(),
                    },
                )
                return

            prefix = f"/{API_VERSION}/jobs/"
            if path.startswith(prefix):
                rest = path[len(prefix):]
                job_id, _, action = rest.partition("/")
                snapshot = JOBS.get(job_id)
                if snapshot is None:
                    self._send(404, {"error": f"no job {job_id}"})
                    return
                if action == "clip":
                    if snapshot["status"] != "completed":
                        self._send(
                            409,
                            {
                                "error": "the clip is not ready",
                                "status": snapshot["status"],
                                "job_id": job_id,
                            },
                        )
                        return
                    self._send_clip(snapshot["response"])
                    return
                if action:
                    self._send(404, {"error": "not found"})
                    return
                response = snapshot.get("response") or {}
                self._send(
                    200,
                    {
                        "job_id": job_id,
                        "status": snapshot["status"],
                        "error": snapshot["error"],
                        "created_at": snapshot["created_at"],
                        "updated_at": snapshot["updated_at"],
                        "response": response,
                    },
                )
                return

            self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802 - the http.server API
            path = self.path.rstrip("/")
            if path not in (
                f"/{API_VERSION}/videos",
                f"/{API_VERSION}/clip",
                f"/{API_VERSION}/jobs",
            ):
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                self._send(400, RequestError("the body is not valid JSON").as_dict())
                return

            known = {field.name for field in VideoRequest.__dataclass_fields__.values()}
            unknown = set(payload) - known
            if unknown:
                self._send(
                    400,
                    RequestError(
                        f"unknown fields: {', '.join(sorted(unknown))}", "", 400
                    ).as_dict(),
                )
                return

            request = VideoRequest(**payload)
            # A server-wide adapter is the default; a request may override it.
            if adapter and not request.adapter:
                request.adapter = adapter

            # Submit-and-poll: the only shape that survives a tunnel.
            if path.endswith("/jobs"):
                job_id = new_request_id()
                provided = {
                    field.name for field in VideoRequest.__dataclass_fields__.values()
                }
                JOBS.submit(
                    job_id,
                    lambda: run(request, device=device, provided=provided),
                )
                self._send(
                    202,
                    {
                        "job_id": job_id,
                        "status": "running",
                        "poll": f"/{API_VERSION}/jobs/{job_id}",
                        "clip": f"/{API_VERSION}/jobs/{job_id}/clip",
                    },
                )
                return

            response = run(request, device=device, provided=set(payload.keys()))

            # `/clip` answers with the MP4 itself. It blocks for the whole
            # generate, so it is only usable on a LAN or a direct connection;
            # over a tunnel use the job endpoints.
            if path.endswith("/clip"):
                if response.status != "completed" or not response.video_path:
                    self._send(500, response.as_dict())
                    return
                self._send_clip(response.as_dict())
                return

            self._send(200 if response.status == "completed" else 500, response.as_dict())

        def log_message(self, format, *args):  # noqa: A002 - the http.server API
            print(f"[genyx-vision] {format % args}")

    # Threaded so a poll does not have to wait behind a running job.
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"[genyx-vision] serving {API_VERSION} on http://{host}:{port}")
    server.serve_forever()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="GENYX Vision inference server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt", default=None, help="generate one clip and exit")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=49)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--quality", default="standard")
    parser.add_argument("--negative-prompt", default="")
    args = parser.parse_args()

    if args.prompt:
        request = VideoRequest(
            prompt=args.prompt,
            width=args.width,
            height=args.height,
            num_frames=args.frames,
            steps=args.steps,
            guidance=args.guidance,
            seed=args.seed,
            adapter=args.adapter,
            quality=args.quality,
            negative_prompt=args.negative_prompt,
        )
        response = run(request, device=args.device, provided={"steps", "guidance"})
        print(response.to_json())
        raise SystemExit(0 if response.status == "completed" else 1)

    serve(args.host, args.port, args.device, adapter=args.adapter)


if __name__ == "__main__":
    main()
