"""Render a studio timeline into one video file.

This is the server side of the export. The browser can record a timeline in
real time, which is quick but ties up the tab and lands in WebM. This module
takes the same timeline, as a small JSON plan, and writes a proper file with
PyAV: every frame is composed at the frame rate the plan asks for, the
frames are encoded to H.264, and any audio clips are mixed and muxed in.

The plan looks like this::

    {
      "width": 1280, "height": 720, "fps": 30,
      "clips": [ { "kind": "video", "assetId": "asset_1", ... }, ... ],
      "media": { "asset_1": "input_0.mp4" }
    }

The clip fields mirror the studio's own clip type, so the browser can write
the plan straight from its timeline.

Progress is printed to stdout as one JSON object per line, so the caller
can follow a render without polling a file.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import numpy as np

AUDIO_RATE = 48000

DEFAULT_CROP = {"top": 0.0, "right": 0.0, "bottom": 0.0, "left": 0.0}
DEFAULT_FILTER = {
    "brightness": 1.0,
    "contrast": 1.0,
    "saturation": 1.0,
    "blur": 0.0,
}


class RenderPlanError(ValueError):
    """The plan does not describe a render the compositor can run."""


@dataclass
class Source:
    """One media file the plan refers to."""

    asset_id: str
    path: Path
    kind: str


@dataclass
class Plan:
    width: int
    height: int
    fps: int
    clips: list[dict[str, Any]]
    media: dict[str, str]
    duration: float


def _number(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def parse_plan(raw: Any, base_dir: Path) -> Plan:
    """Reads a plan and checks it can be rendered."""

    if not isinstance(raw, dict):
        raise RenderPlanError("The render plan is not an object.")

    width = int(_number(raw.get("width"), 0))
    height = int(_number(raw.get("height"), 0))
    fps = int(_number(raw.get("fps"), 0))
    if width <= 0 or height <= 0:
        raise RenderPlanError("The render plan has no canvas size.")
    if fps <= 0 or fps > 120:
        raise RenderPlanError("The render plan has an unusable frame rate.")
    if width > 4096 or height > 4096:
        raise RenderPlanError("The render plan asks for a canvas that is too large.")

    clips = raw.get("clips")
    if not isinstance(clips, list):
        raise RenderPlanError("The render plan has no clip list.")

    media_raw = raw.get("media")
    media: dict[str, str] = {}
    if isinstance(media_raw, dict):
        for asset_id, name in media_raw.items():
            if isinstance(asset_id, str) and isinstance(name, str):
                media[asset_id] = name

    parsed: list[dict[str, Any]] = []
    duration = 0.0
    for clip in clips:
        if not isinstance(clip, dict):
            raise RenderPlanError("The render plan has a clip it cannot read.")
        kind = str(clip.get("kind", "video"))
        start = _number(clip.get("start"))
        length = _number(clip.get("duration"))
        if start < 0 or length < 0:
            raise RenderPlanError("The render plan has a clip with a bad time.")
        duration = max(duration, start + length)
        parsed.append(clip)

    if duration <= 0:
        raise RenderPlanError("The render plan is empty.")

    if duration > 600:
        raise RenderPlanError("The render is longer than the ten minute limit.")

    return Plan(
        width=width,
        height=height,
        fps=fps,
        clips=parsed,
        media=media,
        duration=duration,
    )


def _source_for(clip: dict[str, Any], plan: Plan, base_dir: Path) -> Source | None:
    asset_id = clip.get("assetId")
    if not isinstance(asset_id, str):
        return None
    name = plan.media.get(asset_id)
    if not name:
        return None
    path = (base_dir / name).resolve()
    if not str(path).startswith(str(base_dir.resolve())):
        raise RenderPlanError("The render plan points outside its own folder.")
    if not path.exists():
        return None
    kind = "video"
    if str(clip.get("kind")) == "audio":
        kind = "audio"
    elif path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
        kind = "image"
    return Source(asset_id=asset_id, path=path, kind=kind)


def _smooth_step(value: float) -> float:
    return value * value * (3 - 2 * value)


def animation_state(clip: dict[str, Any], t: float) -> tuple[float, float, float, float]:
    """The alpha, scale and offset of a clip at a point in time."""

    animation = str(clip.get("animation", "none"))
    duration = max(0.001, _number(clip.get("duration")))
    elapsed = t - _number(clip.get("start"))
    progress = _clamp(elapsed / duration, 0.0, 1.0)
    ramp = min(0.4, duration * 0.4)
    in_phase = _smooth_step(_clamp(elapsed / ramp, 0.0, 1.0)) if ramp > 0 else 1.0
    out_phase = (
        _smooth_step(_clamp((duration - elapsed) / ramp, 0.0, 1.0)) if ramp > 0 else 1.0
    )

    alpha, scale, offset_x, offset_y = 1.0, 1.0, 0.0, 0.0
    if animation == "fade":
        alpha = min(in_phase, out_phase)
    elif animation == "fade-in":
        alpha = in_phase
    elif animation == "fade-out":
        alpha = out_phase
    elif animation == "zoom-in":
        scale = 1.0 + 0.14 * progress
    elif animation == "zoom-out":
        scale = 1.14 - 0.14 * progress
    elif animation == "slide-up":
        alpha = in_phase
        offset_y = 0.12 * (1 - in_phase)
    elif animation == "slide-down":
        alpha = in_phase
        offset_y = -0.12 * (1 - in_phase)
    return alpha, scale, offset_x, offset_y


class FrameReader:
    """Reads frames out of one video file, one at a time.

    Frames are decoded in order and the last frame at or before the wanted
    time is kept, which is what a timeline needs: the playhead moves
    forward, so the decoder moves forward too.
    """

    def __init__(self, path: Path):
        import av

        self._av = av
        self.container = av.open(str(path))
        if not self.container.streams.video:
            raise RenderPlanError("A media file in the plan has no video.")
        self.stream = self.container.streams.video[0]
        self.rate = float(self.stream.average_rate or 24.0)
        self._current: tuple[float, np.ndarray] | None = None
        self._pending: tuple[float, np.ndarray] | None = None
        self._eof = False

    def close(self) -> None:
        try:
            self.container.close()
        except Exception:
            pass

    def _decode_next(self) -> bool:
        if self._eof:
            return False
        try:
            for frame in self.container.decode(self.stream):
                if frame.pts is None:
                    continue
                time = float(frame.pts * self.stream.time_base)
                array = frame.to_ndarray(format="rgb24")
                self._pending = (time, array)
                return True
        except Exception:
            pass
        self._eof = True
        return False

    def frame_at(self, t: float) -> np.ndarray | None:
        if self._current is not None and self._current[0] > t + 0.001:
            # The playhead went backwards: start again from a keyframe.
            self._seek(t)
        while True:
            if self._pending is None and not self._decode_next():
                break
            if self._pending is None:
                break
            time, array = self._pending
            if time > t + 0.5 and self._current is not None:
                # Keep the frame we already have; the next one is far away.
                self._pending = (time, array)
                break
            self._current = (time, array)
            self._pending = None
            if time >= t:
                break
        if self._current is None:
            return None
        return self._current[1]

    def _seek(self, t: float) -> None:
        try:
            offset = int(t / float(self.stream.time_base))
            self.container.seek(offset, stream=self.stream, backward=True)
        except Exception:
            pass
        self._current = None
        self._pending = None
        self._eof = False


def _crop_region(clip: dict[str, Any], width: int, height: int) -> tuple[int, int, int, int]:
    crop = clip.get("crop") if isinstance(clip.get("crop"), dict) else DEFAULT_CROP
    left = _clamp(_number(crop.get("left")), 0.0, 0.95)
    right = _clamp(_number(crop.get("right")), 0.0, 0.95)
    top = _clamp(_number(crop.get("top")), 0.0, 0.95)
    bottom = _clamp(_number(crop.get("bottom")), 0.0, 0.95)
    x = int(round(left * width))
    y = int(round(top * height))
    w = max(1, int(round(width * (1 - left - right))))
    h = max(1, int(round(height * (1 - top - bottom))))
    return x, y, w, h


def _apply_filter(image, clip: dict[str, Any]):
    from PIL import ImageEnhance, ImageFilter

    settings = clip.get("filter") if isinstance(clip.get("filter"), dict) else DEFAULT_FILTER
    brightness = _number(settings.get("brightness"), 1.0)
    contrast = _number(settings.get("contrast"), 1.0)
    saturation = _number(settings.get("saturation"), 1.0)
    blur = _number(settings.get("blur"), 0.0)

    if brightness != 1.0:
        image = ImageEnhance.Brightness(image).enhance(brightness)
    if contrast != 1.0:
        image = ImageEnhance.Contrast(image).enhance(contrast)
    if saturation != 1.0:
        image = ImageEnhance.Color(image).enhance(saturation)
    if blur > 0:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur))
    return image


def _font(size: int, bold: bool):
    from PIL import ImageFont

    candidates = []
    if bold:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size)
    except Exception:
        return ImageFont.load_default()


def _wrap(draw, text: str, font, max_width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            continue
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            width = draw.textlength(candidate, font=font)
            if width > max_width and current:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
    return lines


def draw_text_clip(canvas, clip: dict[str, Any], t: float, width: int, height: int):
    from PIL import ImageDraw

    text = str(clip.get("text", "")).strip()
    if not text:
        return
    draw = ImageDraw.Draw(canvas)
    alpha, scale, offset_x, offset_y = animation_state(clip, t)
    size = max(10, int(_number(clip.get("fontSize"), 0.09) * height))
    font = _font(size, bool(clip.get("bold")))
    lines = _wrap(draw, text, font, int(width * 0.86))
    line_height = int(size * 1.2)
    centre_x = width / 2 + (_number(clip.get("x")) + offset_x) * width
    centre_y = height / 2 + (_number(clip.get("y")) + offset_y) * height
    top = centre_y - ((len(lines) - 1) * line_height) / 2
    colour = str(clip.get("color", "#ffffff"))
    opacity = _clamp(_number(clip.get("opacity"), 1.0) * alpha, 0.0, 1.0)

    for index, line in enumerate(lines):
        line_width = draw.textlength(line, font=font)
        position = (centre_x - line_width / 2, top + index * line_height)
        # A dark outline keeps the text readable over any footage.
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            draw.text(
                (position[0] + dx, position[1] + dy),
                line,
                font=font,
                fill=(0, 0, 0, int(200 * opacity)),
            )
        draw.text(
            position,
            line,
            font=font,
            fill=colour,
        )
    return opacity


def composite_clip(canvas, clip: dict[str, Any], t: float, source_frame, width: int, height: int):
    """Draw one media clip onto the canvas."""

    from PIL import Image

    if source_frame is None:
        return
    image = Image.fromarray(source_frame).convert("RGBA")
    sw, sh = image.size
    x, y, cw, ch = _crop_region(clip, sw, sh)
    image = image.crop((x, y, x + cw, y + ch))

    alpha, scale, offset_x, offset_y = animation_state(clip, t)
    fit = str(clip.get("fit", "cover"))
    cover = max(width / cw, height / ch)
    contain = min(width / cw, height / ch)
    base = (cover if fit == "cover" else contain) * _number(clip.get("scale"), 1.0) * scale
    dw = max(1, int(round(cw * base)))
    dh = max(1, int(round(ch * base)))
    image = image.resize((dw, dh), Image.LANCZOS)

    rotation = _number(clip.get("rotation"))
    if rotation:
        image = image.rotate(-rotation, expand=True, resample=Image.BICUBIC)

    image = _apply_filter(image, clip)

    opacity = _clamp(_number(clip.get("opacity"), 1.0) * alpha, 0.0, 1.0)
    if opacity < 1.0:
        channel = image.getchannel("A").point(lambda value: int(value * opacity))
        image.putalpha(channel)

    centre_x = width / 2 + (_number(clip.get("x")) + offset_x) * width
    centre_y = height / 2 + (_number(clip.get("y")) + offset_y) * height
    left = int(round(centre_x - dw / 2))
    top = int(round(centre_y - dh / 2))
    canvas.alpha_composite(image, (left, top))


def _visible_clips(clips: Iterable[dict[str, Any]], t: float) -> list[dict[str, Any]]:
    visible = []
    for clip in clips:
        start = _number(clip.get("start"))
        length = _number(clip.get("duration"))
        if length <= 0:
            continue
        if start <= t < start + length:
            visible.append(clip)
    return visible


def _source_time(clip: dict[str, Any], t: float) -> float:
    in_point = _number(clip.get("inPoint"))
    speed = max(0.01, _number(clip.get("speed"), 1.0))
    return in_point + (t - _number(clip.get("start"))) * speed


def _decode_audio(path: Path) -> tuple[np.ndarray, int]:
    """Decode the first audio track of a file into mono float samples."""

    import av

    parts: list[np.ndarray] = []
    rate = AUDIO_RATE
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return np.zeros(0, dtype=np.float32), rate
        stream = container.streams.audio[0]
        rate = int(stream.rate or AUDIO_RATE)
        for frame in container.decode(stream):
            array = frame.to_ndarray()
            if array.ndim == 2:
                array = array.mean(axis=0)
            array = np.asarray(array)
            name = str(getattr(frame.format, "name", "")).lower()
            if name.startswith("f") or array.dtype.kind == "f":
                array = array.astype(np.float32)
            elif name.startswith("u") or array.dtype.kind == "u":
                scale = float(2 ** (8 * array.dtype.itemsize) - 1)
                array = (array.astype(np.float32) - scale / 2.0) / scale
            else:
                scale = float(2 ** (8 * array.dtype.itemsize - 1))
                array = array.astype(np.float32) / scale
            parts.append(array)
    if not parts:
        return np.zeros(0, dtype=np.float32), rate
    return np.concatenate(parts).astype(np.float32), rate


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if samples.size == 0 or source_rate == target_rate:
        return samples
    count = int(round(samples.size * target_rate / source_rate))
    if count <= 0:
        return np.zeros(0, dtype=np.float32)
    positions = np.linspace(0, samples.size - 1, count, dtype=np.float64)
    return np.interp(positions, np.arange(samples.size), samples).astype(np.float32)


def mix_audio(plan: Plan, base_dir: Path) -> np.ndarray | None:
    """Mix every audio clip into one track, or None when there is no audio."""

    total = int(round(plan.duration * AUDIO_RATE))
    track = np.zeros(total, dtype=np.float32)
    found = False

    for clip in plan.clips:
        if str(clip.get("kind")) != "audio":
            continue
        source = _source_for(clip, plan, base_dir)
        if source is None:
            continue
        try:
            samples, rate = _decode_audio(source.path)
        except Exception:
            continue
        if samples.size == 0:
            continue
        found = True
        samples = _resample(samples, rate, AUDIO_RATE)

        in_point = int(round(_number(clip.get("inPoint")) * AUDIO_RATE))
        offset = int(round(_number(clip.get("start")) * AUDIO_RATE))
        volume = _clamp(_number(clip.get("volume"), 1.0), 0.0, 4.0)
        block = samples[in_point:] * volume
        end = min(track.size, offset + block.size)
        if end <= offset:
            continue
        usable = block[: end - offset]
        track[offset:end] += usable

    if not found:
        return None
    peak = float(np.max(np.abs(track))) if track.size else 0.0
    if peak > 1.0:
        track = track / peak
    return track


def _codec_name() -> str:
    import av

    available = set(av.codecs_available)
    for name in ("libx264", "h264"):
        if name in available:
            return name
    raise RenderPlanError("This machine cannot encode H.264 video.")


def render(
    plan: Plan,
    base_dir: Path,
    out_path: Path,
    progress: Any = None,
) -> dict[str, Any]:
    """Render the plan into a file and return what was written."""

    from PIL import Image

    total_frames = max(1, int(round(plan.duration * plan.fps)))
    readers: dict[str, FrameReader] = {}
    images: dict[str, Any] = {}

    def reader_for(asset_id: str, path: Path) -> FrameReader:
        if asset_id not in readers:
            readers[asset_id] = FrameReader(path)
        return readers[asset_id]

    def image_for(asset_id: str, path: Path):
        if asset_id not in images:
            images[asset_id] = Image.open(path).convert("RGB")
        return images[asset_id]

    audio = mix_audio(plan, base_dir)

    import av

    out_path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(out_path), "w", format="mp4")
    try:
        video_stream = container.add_stream(_codec_name(), rate=plan.fps)
        video_stream.width = plan.width
        video_stream.height = plan.height
        video_stream.pix_fmt = "yuv420p"
        video_stream.time_base = Fraction(1, plan.fps)
        video_stream.options = {"crf": "23", "preset": "veryfast"}

        audio_stream = None
        if audio is not None and audio.size:
            audio_stream = container.add_stream("aac", rate=AUDIO_RATE)
            audio_stream.layout = "mono"

        for index in range(total_frames):
            t = index / plan.fps
            canvas = Image.new("RGBA", (plan.width, plan.height), (0, 0, 0, 255))
            visible = _visible_clips(plan.clips, t)
            media_clips = [c for c in visible if str(c.get("kind")) in {"video", "image"}]
            text_clips = [c for c in visible if str(c.get("kind")) == "text"]

            for clip in media_clips:
                source = _source_for(clip, plan, base_dir)
                if source is None:
                    continue
                try:
                    if source.kind == "image":
                        frame = np.asarray(image_for(source.asset_id, source.path))
                    else:
                        reader = reader_for(source.asset_id, source.path)
                        frame = reader.frame_at(_source_time(clip, t))
                except Exception:
                    continue
                if frame is None:
                    continue
                composite_clip(canvas, clip, t, frame, plan.width, plan.height)

            for clip in text_clips:
                draw_text_clip(canvas, clip, t, plan.width, plan.height)

            picture = canvas.convert("RGB")
            frame = av.VideoFrame.from_ndarray(np.asarray(picture), format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, plan.fps)
            for packet in video_stream.encode(frame):
                container.mux(packet)

            if progress is not None and index % 5 == 0:
                progress((index + 1) / total_frames)

        for packet in video_stream.encode(None):
            container.mux(packet)

        if audio_stream is not None and audio is not None:
            chunk = 1024
            pcm = np.clip(audio, -1.0, 1.0).astype("<f4")
            for start in range(0, len(pcm), chunk):
                block = pcm[start : start + chunk]
                frame = av.AudioFrame.from_ndarray(
                    block.reshape(1, -1), format="fltp", layout="mono"
                )
                frame.sample_rate = AUDIO_RATE
                frame.pts = start
                for packet in audio_stream.encode(frame):
                    container.mux(packet)
            for packet in audio_stream.encode(None):
                container.mux(packet)
    finally:
        for reader in readers.values():
            reader.close()
        container.close()

    return {
        "frames": total_frames,
        "duration": total_frames / plan.fps,
        "width": plan.width,
        "height": plan.height,
        "fps": plan.fps,
        "bytes": out_path.stat().st_size if out_path.exists() else 0,
    }


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a studio timeline.")
    parser.add_argument("--plan", required=True, help="Path to the render plan JSON.")
    parser.add_argument("--out", required=True, help="Path of the video to write.")
    parser.add_argument(
        "--base-dir",
        default="",
        help="Folder the plan's media names are relative to (defaults to the plan's folder).",
    )
    args = parser.parse_args(argv)

    plan_path = Path(args.plan)
    base_dir = Path(args.base_dir) if args.base_dir else plan_path.parent
    out_path = Path(args.out)

    try:
        raw = json.loads(plan_path.read_text(encoding="utf-8"))
    except Exception:
        _emit({"error": "The render plan could not be read.", "code": "plan-error"})
        return 2

    try:
        plan = parse_plan(raw, base_dir)
    except RenderPlanError as error:
        _emit({"error": str(error), "code": "plan-error"})
        return 2

    try:
        report = render(plan, base_dir, out_path, progress=lambda value: _emit({"progress": value}))
    except RenderPlanError as error:
        _emit({"error": str(error), "code": "plan-error"})
        return 3
    except Exception as error:  # noqa: BLE001 - the detail goes to the log
        # The detail can name a path on the server, so it goes to the log
        # rather than to stdout, which the browser reads.
        print(f"genyx.render failed: {error}", file=sys.stderr)
        _emit({"error": "The render failed while writing the file.", "code": "render-error"})
        return 3

    _emit({"done": True, **report})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
