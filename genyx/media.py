"""Video I/O helpers built on PyAV (a prebuilt ffmpeg), so no system ffmpeg
binary is required.

`write_video` encodes a sequence of uint8 RGB frames (T, H, W, 3) into an
MP4 (H.264) or WebM (VP9) file, picking the first codec the local ffmpeg build
actually supports.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np


def _even(value: int) -> int:
    """H.264 requires even dimensions; round down so we never upscale."""

    return value if value % 2 == 0 else value - 1


def select_codec(path: str | Path) -> tuple[str, str | None]:
    """Return (codec_name, container_suffix) for the requested output path."""

    import av

    suffix = Path(path).suffix.lower()
    if suffix in {".webm", ".mkv"}:
        candidates = [("libvpx-vp9", ".webm"), ("libvpx", ".webm")]
    else:
        candidates = [("libx264", ".mp4"), ("mpeg4", ".mp4"), ("libvpx-vp9", ".webm")]

    available = set(av.codecs_available)
    for codec, fallback_suffix in candidates:
        if codec in available:
            return codec, fallback_suffix
    raise RuntimeError(
        f"no usable video codec found (tried {[c for c, _ in candidates]})"
    )


def save_frame_grid(path: str | Path, frames: np.ndarray, columns: int = 4) -> Path:
    """Save a contact sheet of frames as a PNG, used for training previews."""

    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(frames, list):
        frames = np.stack(frames)
    count = frames.shape[0]
    rows = (count + columns - 1) // columns
    height, width = frames.shape[1], frames.shape[2]

    sheet = np.zeros((rows * height, columns * width, 3), np.uint8)
    for index in range(count):
        row, column = divmod(index, columns)
        tile = frames[index][:height, :width]
        sheet[
            row * height : (row + 1) * height,
            column * width : (column + 1) * width,
        ] = tile

    Image.fromarray(sheet).save(path)
    return path


def upscale_frames(frames: np.ndarray | list[np.ndarray], scale: int) -> np.ndarray:
    """Lanczos-upscale decoded frames.

    The model decodes at 64x64, which the browser would otherwise stretch with
    bilinear filtering into a soft blob. Lanczos keeps the edges crisper; it
    adds no new detail, it only presents what the model produced.
    """

    from PIL import Image

    if scale <= 1:
        return np.stack(frames) if isinstance(frames, list) else frames

    stack = np.stack(frames) if isinstance(frames, list) else frames
    height, width = stack.shape[1], stack.shape[2]
    target = (width * scale, height * scale)
    out = np.empty((stack.shape[0], height * scale, width * scale, 3), np.uint8)
    for index, frame in enumerate(stack):
        resized = Image.fromarray(frame).resize(target, Image.LANCZOS)
        out[index] = np.asarray(resized)
    return out


def write_video(
    path: str | Path,
    frames: np.ndarray | list[np.ndarray],
    fps: int = 8,
    codec: str | None = None,
) -> Path:
    """Encode RGB frames to a video file. `frames` is (T, H, W, 3) uint8."""

    import av

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(frames, list):
        frames = np.stack(frames)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected (T, H, W, 3) frames, got {frames.shape}")
    if frames.dtype != np.uint8:
        frames = np.clip(frames, 0, 255).astype(np.uint8)

    height = _even(int(frames.shape[1]))
    width = _even(int(frames.shape[2]))

    if codec is None:
        codec, fallback_suffix = select_codec(path)
        if fallback_suffix and path.suffix.lower() != fallback_suffix:
            path = path.with_suffix(fallback_suffix)
    else:
        path = path.with_suffix(".webm" if "vpx" in codec else ".mp4")

    container = av.open(str(path), mode="w")
    try:
        stream = container.add_stream(codec, rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"

        # The time base has to be set on the codec context as well as on the
        # stream. With only the stream set, PyAV leaves the codec's time base
        # to be inferred, and the encoder then resamples the frame
        # timestamps into a base it does not agree with. That shows up as
        # "Invalid argument" when the clip is muxed, and only for clips long
        # enough to flush more than one packet group, so it hides until
        # somebody writes a real 49-frame clip.
        time_base = Fraction(1, fps)
        stream.time_base = time_base
        stream.codec_context.time_base = time_base

        for index in range(frames.shape[0]):
            array = frames[index][:height, :width]
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts = index
            frame.time_base = time_base
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()

    return path
