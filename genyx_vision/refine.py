"""The pass between the sampler and the file the viewer sees.

A diffusion sampler produces frames that are correct but not yet footage: they
carry frame-to-frame flicker, edges that are softer than the subject deserves
and a flat response that no camera would give. None of that is fixed by
sampling harder — it is fixed by a second pass over the frames.

Everything here is numpy only and runs on the CPU in milliseconds, so it
works on the machine that decodes the clip regardless of where the clip was
sampled.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class RefinePlan:
    """What the second pass should do.

    Every field is off by default, so a plan that is not configured changes
    nothing.
    """

    #: How hard to suppress frame-to-frame flicker, 0 to 1.
    temporal: float = 0.0
    #: Unsharp-mask amount, 0 to 1.
    sharpen: float = 0.0
    #: Contrast around mid grey, -1 to 1.
    contrast: float = 0.0
    #: Saturation, -1 to 1.
    saturation: float = 0.0
    #: Warmth, -1 (cool) to 1 (warm).
    warmth: float = 0.0
    #: Corner darkening, 0 to 1.
    vignette: float = 0.0
    #: Film grain amount, 0 to 1.
    grain: float = 0.0
    #: Integer upscale factor applied last.
    upscale: int = 1

    def is_identity(self) -> bool:
        return self == RefinePlan()

    def as_dict(self) -> dict:
        return asdict(self)


def _to_float(frames: np.ndarray) -> np.ndarray:
    array = np.asarray(frames)
    if array.dtype == np.uint8:
        return array.astype(np.float32)
    return array.astype(np.float32)


def _to_uint8(frames: np.ndarray) -> np.ndarray:
    return np.clip(frames, 0, 255).astype(np.uint8)


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """A centred moving average with the ends held in place."""

    if window <= 1:
        return values.copy()
    half = window // 2
    padded = np.pad(values, (half, half), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def _box_blur(array: np.ndarray, radius: int = 1) -> np.ndarray:
    """A separable box blur over the last two axes.

    The blur runs over the two spatial axes whatever the array's shape, so
    the same function serves the four-dimensional frames and the
    two-dimensional map of where the picture is moving.
    """

    out = array
    for axis in (-2, -1):
        length = out.shape[axis]
        indices = np.arange(length)
        left = np.clip(indices - radius, 0, length - 1)
        right = np.clip(indices + radius, 0, length - 1)
        centre = out
        out = (np.take(centre, left, axis=axis) + centre + np.take(centre, right, axis=axis)) / 3.0
    return out


def _local_motion(current: np.ndarray, neighbour: np.ndarray, radius: int = 2) -> np.ndarray:
    """How much each part of the picture is moving, pixel by pixel.

    The difference between two frames is blurred a little so that a single
    noisy pixel does not read as motion. The result is a map the size of the
    frame: large where something is actually moving and small where it is
    not.
    """

    difference = np.abs(current - neighbour).mean(axis=-1)
    return _box_blur(difference, radius=radius)


def temporal_stabilize(
    frames: np.ndarray,
    strength: float = 0.4,
    motion_threshold: float = 12.0,
) -> np.ndarray:
    """Remove the two things that make a clip flicker.

    The first is a jump in overall brightness. A generated clip often changes
    exposure from frame to frame, and the eye reads that as cheap. The
    correction follows the smooth trend of the brightness and removes what
    deviates from it, so a genuine exposure ramp survives and the jitter does
    not.

    The second is per-frame noise. Each frame is pulled towards its
    neighbours, but only where the picture is not actually moving: a still
    frame is stabilised, a fast one is left alone.

    Where "not moving" is decided matters more than it looks. Deciding it
    from the average difference across the whole frame means a clip with a
    small moving subject in a still background is treated as moving
    everywhere, and a clip with a slow camera move is treated as still
    everywhere. Either way the pass flattens real movement along with the
    jitter. The decision is therefore made per pixel, from a blurred map of
    where the picture actually changes, so the still parts of a frame are
    smoothed and the moving parts are left alone.

    The frames are processed one at a time, so a long clip does not need a
    second full-size buffer.
    """

    array = _to_float(frames)
    count = array.shape[0]
    if strength <= 0 or count < 3:
        return array

    means = array.reshape(count, -1).mean(axis=1).astype(np.float32)
    residual = means - _moving_average(means, 5)

    out = np.empty_like(array)
    out[0] = array[0] - strength * residual[0]
    out[count - 1] = array[count - 1] - strength * residual[count - 1]

    for index in range(1, count - 1):
        previous = array[index - 1] - strength * residual[index - 1]
        current = array[index] - strength * residual[index]
        following = array[index + 1] - strength * residual[index + 1]
        neighbour = (previous + following) * 0.5

        # The weight is a map, not a number: a pixel that is moving is
        # left as it is and a pixel that is still is pulled towards its
        # neighbours.
        motion = _local_motion(current, neighbour)
        weight = strength * np.exp(-motion / max(motion_threshold, 1e-6))
        weight = weight[:, :, None]

        out[index] = current + weight * (neighbour - current)
    return out


def sharpen(frames: np.ndarray, amount: float = 0.3) -> np.ndarray:
    """Unsharp mask: the difference between the frame and a blurred copy."""

    array = _to_float(frames)
    if amount <= 0:
        return array
    blurred = _box_blur(array)
    return array + amount * (array - blurred)


def grade(
    frames: np.ndarray,
    contrast: float = 0.0,
    saturation: float = 0.0,
    warmth: float = 0.0,
) -> np.ndarray:
    """Give the picture the response a camera and a colourist would give it."""

    array = _to_float(frames)

    if contrast:
        factor = 1.0 + contrast
        array = (array - 128.0) * factor + 128.0

    if saturation:
        grey = array.mean(axis=-1, keepdims=True)
        array = grey + (array - grey) * (1.0 + saturation)

    if warmth:
        shift = warmth * 14.0
        array = array + np.array([shift, shift * 0.25, -shift], dtype=np.float32)

    return array


def vignette(frames: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Darken the corners the way a real lens does."""

    array = _to_float(frames)
    if strength <= 0:
        return array

    height, width = array.shape[1], array.shape[2]
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    radius = np.sqrt(xs * xs + ys * ys) / math.sqrt(2.0)
    mask = (1.0 - strength * np.clip(radius, 0.0, 1.0) ** 2).astype(np.float32)
    return array * mask[:, :, None]


def grain(frames: np.ndarray, amount: float = 0.0, seed: int = 0) -> np.ndarray:
    """Add fine sensor noise, which is what makes a frame read as photographed."""

    array = _to_float(frames)
    if amount <= 0:
        return array
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, amount * 6.0, size=array.shape).astype(np.float32)
    return array + noise


def _cubic(t: np.ndarray) -> np.ndarray:
    """The Catmull-Rom kernel, sampled at the given offsets.

    The kernel peaks at 1 for an offset of 0 and reaches 0 at an offset of 2,
    which is what makes a four-tap interpolation reproduce the sample it lands
    on instead of blurring it.
    """

    absolute = np.abs(t)
    inner = 1.5 * absolute**3 - 2.5 * absolute**2 + 1.0
    outer = -0.5 * absolute**3 + 2.5 * absolute**2 - 4.0 * absolute + 2.0
    return np.where(absolute <= 1.0, inner, np.where(absolute < 2.0, outer, 0.0))


def _resize_axis(array: np.ndarray, axis: int, out_length: int) -> np.ndarray:
    """Bicubic resize along one axis using Catmull-Rom weights."""

    in_length = array.shape[axis]
    scale = in_length / out_length
    # The centre of output pixel i sits at (i + 0.5) * scale - 0.5 in the
    # source. Getting this the wrong way round mirrors the picture.
    positions = (np.arange(out_length, dtype=np.float32) + 0.5) * scale - 0.5

    base = np.floor(positions).astype(np.int64)
    fraction = positions - base

    taps = [base - 1, base, base + 1, base + 2]
    weights = [
        _cubic(fraction + 1.0),
        _cubic(fraction),
        _cubic(1.0 - fraction),
        _cubic(2.0 - fraction),
    ]
    weights = [w / np.sum(np.stack(weights, axis=0), axis=0) for w in weights]

    out = np.zeros(
        tuple(out_length if index == axis else size for index, size in enumerate(array.shape)),
        dtype=np.float32,
    )
    for tap, weight in zip(taps, weights):
        clipped = np.clip(tap, 0, in_length - 1)
        gathered = np.take(array, clipped, axis=axis)
        shape = [1] * gathered.ndim
        shape[axis] = out_length
        out += gathered * weight.reshape(shape)
    return out


def upscale(
    frames: np.ndarray,
    factor: int = 2,
    chunk: int = 4,
) -> np.ndarray:
    """Upscale the clip so it is displayed at the size it deserves.

    A Lanczos resample is used because it is the one filter that keeps the
    edges of an upscaled picture sharp; the hand-rolled bicubic that used to
    live here blurred them badly enough to undo any sharpen applied before
    it.

    The frames are resized a few at a time. A whole 49-frame clip at 512x512
    costs several hundred megabytes as float32, and a sandbox that is also
    running a development server does not have that to spare.
    """

    array = _to_float(frames)
    if factor <= 1:
        return array

    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - pillow is a dependency
        Image = None

    count = array.shape[0]
    height = array.shape[1] * factor
    width = array.shape[2] * factor

    if Image is None:  # pragma: no cover - fallback for a missing pillow
        out = _resize_axis(array, 1, height)
        return _resize_axis(out, 2, width)

    out = np.empty((count, height, width, 3), dtype=np.float32)

    step = max(1, chunk)
    for start in range(0, count, step):
        piece = array[start : start + step]
        for offset in range(piece.shape[0]):
            resized = Image.fromarray(
                np.clip(piece[offset], 0, 255).astype(np.uint8)
            ).resize((width, height), Image.LANCZOS)
            out[start + offset] = np.asarray(resized, dtype=np.float32)

    return out


def refine_clip(frames: np.ndarray, plan: RefinePlan) -> np.ndarray:
    """Run the whole second pass and return uint8 frames.

    The clip is walked one frame at a time. A 49-frame 512x512 clip is a
    hundred and fifty megabytes as float32, and a second pass that copies it
    two or three times is enough to take a sandbox down; this one only holds
    the frames it is working on and the output it is writing.
    """

    source = np.asarray(frames)
    if source.ndim != 4:
        raise ValueError(f"expected (T, H, W, 3) frames, got {source.shape}")
    # The grade below works in 0..255. Frames that arrive as floats in 0..1
    # are scaled up first, otherwise every pixel is rounded down to black.
    if source.size and np.issubdtype(source.dtype, np.floating):
        if float(np.nanmax(source)) <= 1.0:
            source = source * 255.0
    count = source.shape[0]
    if count == 0:
        return source.astype(np.uint8)

    factor = plan.upscale if plan.upscale > 1 else 1
    height = source.shape[1] * factor
    width = source.shape[2] * factor
    out = np.empty((count, height, width, 3), dtype=np.uint8)

    means = source.reshape(count, -1).mean(axis=1).astype(np.float32)
    residual = means - _moving_average(means, 5)

    for index in range(count):
        frame = source[index].astype(np.float32)

        if plan.temporal:
            frame = frame - strength_shift(plan.temporal, residual[index])
            if 0 < index < count - 1:
                previous = source[index - 1].astype(np.float32) - strength_shift(
                    plan.temporal, residual[index - 1]
                )
                following = source[index + 1].astype(np.float32) - strength_shift(
                    plan.temporal, residual[index + 1]
                )
                neighbour = (previous + following) * 0.5
                # The weight is a map and not a number, so the still parts
                # of the frame are smoothed and the moving parts are left
                # alone.
                motion = _local_motion(frame, neighbour)
                weight = plan.temporal * np.exp(-motion / 12.0)
                weight = weight[:, :, None]
                frame = frame + weight * (neighbour - frame)

        batch = frame[None, ...]
        if plan.contrast or plan.saturation or plan.warmth:
            batch = grade(
                batch,
                contrast=plan.contrast,
                saturation=plan.saturation,
                warmth=plan.warmth,
            )
        if plan.vignette:
            batch = vignette(batch, strength=plan.vignette)
        if plan.grain:
            batch = grain(batch, amount=plan.grain, seed=index)
        if factor > 1:
            batch = upscale(batch, factor=factor)
        if plan.sharpen:
            batch = sharpen(batch, amount=plan.sharpen)

        out[index] = np.clip(batch[0], 0, 255).astype(np.uint8)

    return out


def strength_shift(strength: float, residual: float) -> float:
    """How much brightness a frame is corrected by."""

    return strength * residual
