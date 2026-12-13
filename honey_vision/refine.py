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
    """

    array = _to_float(frames)
    count = array.shape[0]
    if strength <= 0 or count < 3:
        return array

    means = array.reshape(count, -1).mean(axis=1).astype(np.float32)
    residual = means - _moving_average(means, 5)

    corrected = array.copy()
    for index in range(count):
        corrected[index] = array[index] - strength * residual[index]

    out = corrected.copy()
    for index in range(1, count - 1):
        neighbour = (corrected[index - 1] + corrected[index + 1]) * 0.5
        motion = float(np.mean(np.abs(neighbour - corrected[index])))
        weight = strength * math.exp(-motion / max(motion_threshold, 1e-6))
        out[index] = corrected[index] + weight * (neighbour - corrected[index])
    return out


def _box_blur(array: np.ndarray, radius: int = 1) -> np.ndarray:
    """A separable box blur over the two spatial axes."""

    out = array
    for axis in (1, 2):
        length = out.shape[axis]
        indices = np.arange(length)
        left = np.clip(indices - radius, 0, length - 1)
        right = np.clip(indices + radius, 0, length - 1)
        centre = out
        out = (np.take(centre, left, axis=axis) + centre + np.take(centre, right, axis=axis)) / 3.0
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
    absolute = np.abs(t)
    inner = 1.5 * absolute**3 - 0.5 * absolute**5
    outer = 2.0 * absolute**3 - 3.0 * absolute**2 + 1.0
    return np.where(absolute <= 1.0, inner, np.where(absolute < 2.0, outer, 0.0))


def _resize_axis(array: np.ndarray, axis: int, out_length: int) -> np.ndarray:
    """Bicubic resize along one axis using Catmull-Rom weights."""

    in_length = array.shape[axis]
    scale = in_length / out_length
    positions = (np.arange(out_length, dtype=np.float32) + 0.5) / scale - 0.5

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


def upscale(frames: np.ndarray, factor: int = 2) -> np.ndarray:
    """Bicubic upscale. It cannot invent detail, but it stops the clip from
    being displayed at a size it was not rendered at."""

    array = _to_float(frames)
    if factor <= 1:
        return array
    array = _resize_axis(array, 1, array.shape[1] * factor)
    array = _resize_axis(array, 2, array.shape[2] * factor)
    return array


def refine_clip(frames: np.ndarray, plan: RefinePlan) -> np.ndarray:
    """Run the whole second pass and return uint8 frames."""

    array = _to_float(frames)

    if plan.temporal:
        array = temporal_stabilize(array, strength=plan.temporal)
    if plan.sharpen:
        array = sharpen(array, amount=plan.sharpen)
    if plan.contrast or plan.saturation or plan.warmth:
        array = grade(
            array,
            contrast=plan.contrast,
            saturation=plan.saturation,
            warmth=plan.warmth,
        )
    if plan.vignette:
        array = vignette(array, strength=plan.vignette)
    if plan.grain:
        array = grain(array, amount=plan.grain, seed=0)
    if plan.upscale and plan.upscale > 1:
        array = upscale(array, factor=plan.upscale)

    return _to_uint8(array)
