"""Video clip dataset for GENYX.

Reads real videos (UCF101 subset, and anything else that PyAV can decode),
samples fixed-length clips at a target resolution, and returns
(B, 3, T, H, W) tensors in [-1, 1].

    Every video also yields a caption derived from its filename
    (`v_BasketballDunk_g14_c06.avi` -> "Basketball Dunk"), which is used as the
    text condition during training.

    The caption style is selectable. `"class"` uses the bare action name;
    `"rich"` uses the descriptive caption from `genyx.data.captions`, which
    states what the subject is doing and how the shot looks. The rich style is
    the one that conditions the model: the class names are identical for every
    clip of a class, so a network can fit them without ever reading the
    prompt.
    """

from __future__ import annotations

import math
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def caption_from_path(path: Path) -> str:
    """Derive a human-readable caption from a UCF101-style filename.

    `v_BasketballDunk_g14_c06.avi` becomes "Basketball dunk". The action name
    in UCF101 is CamelCase, so it is split into words before being lowercased;
    CLIP handles natural phrases far better than run-together identifiers.

    This is the *class* caption. It is kept because it is the label the corpus
    is actually built from, but on its own it teaches the network very little:
    every clip of a class carries the same string, so the loss can be
    satisfied without reading the prompt at all. See `genyx.data.captions`
    for the descriptive captions used for training.
    """

    stem = path.stem
    stem = re.sub(r"^v_", "", stem)
    stem = re.sub(r"_g\d+_c\d+$", "", stem)
    stem = re.sub(r"\.\w+$", "", stem)

    parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+|\d+", stem)
    if not parts:
        return stem.replace("_", " ").strip().lower()

    words = [word.lower() for word in parts]
    phrase = " ".join(words)
    return phrase[:1].upper() + phrase[1:]


def _crop_resize(frame: np.ndarray, size: int, rng: random.Random | None = None) -> np.ndarray:
    """Short-side resize then crop to a square `size`.

    With an rng a random crop is taken instead of the centre one, which
    prevents the model from memorising a single framing per video.
    """

    h, w = frame.shape[:2]
    scale = size / min(h, w)
    new_h, new_w = max(size, int(round(h * scale))), max(size, int(round(w * scale)))
    # Nearest-neighbour resize keeps this dependency-free and fast enough on CPU.
    y_idx = (np.arange(new_h) / scale).astype(np.int32).clip(0, h - 1)
    x_idx = (np.arange(new_w) / scale).astype(np.int32).clip(0, w - 1)
    resized = frame[y_idx][:, x_idx]

    if rng is None:
        top = (new_h - size) // 2
        left = (new_w - size) // 2
    else:
        top = rng.randint(0, new_h - size)
        left = rng.randint(0, new_w - size)
    return resized[top : top + size, left : left + size]


def _augment(clip: np.ndarray, rng: random.Random) -> np.ndarray:
    """Horizontal flip and mild brightness/contrast jitter."""

    if rng.random() < 0.5:
        clip = clip[:, :, ::-1]

    brightness = rng.uniform(0.85, 1.15)
    contrast = rng.uniform(0.85, 1.15)
    clip = clip.astype(np.float32)
    clip = (clip - 128.0) * contrast + 128.0
    clip = clip * brightness
    return clip.clip(0, 255).astype(np.uint8)


class VideoClipDataset(Dataset):
    """Fixed-length clips sampled from a directory of videos."""

    def __init__(
        self,
        root: str | Path,
        resolution: int = 64,
        frames: int = 8,
        frame_stride: int = 2,
        captions: list[str] | None = None,
        extensions: tuple[str, ...] = (".avi", ".mp4", ".mkv", ".webm", ".mov"),
        deterministic: bool = False,
        max_clips_per_video: int = 1,
        caption_style: str = "rich",
    ):
        self.root = Path(root)
        self.resolution = resolution
        self.frames = frames
        self.frame_stride = frame_stride
        self.extensions = extensions
        self.deterministic = deterministic
        self.max_clips_per_video = max(1, max_clips_per_video)
        if caption_style not in ("rich", "class"):
            raise ValueError(
                f"unknown caption style {caption_style!r}; use 'rich' or 'class'"
            )
        self.caption_style = caption_style

        if not self.root.exists():
            raise FileNotFoundError(f"video root not found: {self.root}")

        if captions:
            self.captions = list(captions)
            self.samples: list[tuple[Path, str]] = []
            for caption in self.captions:
                for path in sorted(self.root.rglob("*")):
                    if path.suffix.lower() in extensions:
                        self.samples.append((path, caption))
                        break
        else:
            videos = [
                p for p in sorted(self.root.rglob("*")) if p.suffix.lower() in extensions
            ]
            if not videos:
                raise FileNotFoundError(f"no videos under {self.root}")
            self.captions = [
                self._caption_for(p) for p in videos
            ]
            self.samples = list(zip(videos, self.captions))

        self._frame_counts: dict[Path, int] = {}

    def __len__(self) -> int:
        return len(self.samples) * self.max_clips_per_video

    def _caption_for(self, path: Path) -> str:
        """The caption this clip is conditioned on."""

        if self.caption_style == "class":
            return caption_from_path(path)
        from .captions import caption_for

        return caption_for(path)

    def _frame_count(self, path: Path) -> int:
        """Number of frames in a video, cached after the first read."""

        if path not in self._frame_counts:
            import av

            try:
                with av.open(str(path)) as container:
                    stream = container.streams.video[0]
                    count = int(stream.frames or 0)
                    if count <= 0:
                        count = sum(1 for _ in container.decode(stream))
            except Exception:
                count = 0
            self._frame_counts[path] = count
        return self._frame_counts[path]

    def _read_clip(
        self, path: Path, start: int = 0, rng: random.Random | None = None
    ) -> np.ndarray | None:
        """Decode one clip as uint8 (T, H, W, 3), starting at frame `start`."""

        import av

        try:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                frames: list[np.ndarray] = []
                taken = 0
                for i, frame in enumerate(container.decode(stream)):
                    if i < start:
                        continue
                    if (i - start) % self.frame_stride:
                        continue
                    arr = frame.to_ndarray(format="rgb24")
                    frames.append(_crop_resize(arr, self.resolution, rng))
                    taken += 1
                    if taken >= self.frames:
                        break
        except Exception:
            return None

        if len(frames) < self.frames:
            if not frames:
                return None
            # Pad by repeating the final frame.
            while len(frames) < self.frames:
                frames.append(frames[-1])
        return np.stack(frames)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        path, caption = self.samples[index % len(self.samples)]
        rng = random.Random(index if self.deterministic else None)

        # Random temporal crop: the same video contributes different moments
        # across the epoch instead of always starting at frame zero.
        need = self.frames * self.frame_stride
        total = self._frame_count(path)
        span = max(0, total - need)
        start = rng.randint(0, span) if span > 0 else 0

        clip = self._read_clip(path, start=start, rng=rng)
        if clip is None:
            # Fall back to a mid clip so a single corrupt file cannot kill a run.
            clip = np.zeros((self.frames, self.resolution, self.resolution, 3), np.uint8)
        else:
            clip = _augment(clip, rng)

        tensor = torch.from_numpy(clip).float().permute(3, 0, 1, 2) / 255.0
        tensor = tensor * 2.0 - 1.0
        return {"video": tensor, "caption": caption}


class SyntheticVideoDataset(Dataset):
    """Deterministic procedural clips for tests and smoke runs.

    Shapes and textures move over time so a model trained on them learns
    temporal consistency, and the smoke tests do not depend on a dataset.
    """

    def __init__(self, length: int = 64, resolution: int = 32, frames: int = 8):
        self.length = length
        self.resolution = resolution
        self.frames = frames

    def __len__(self) -> int:
        return self.length

    @property
    def captions(self) -> list[str]:
        return ["a bouncing ball"]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        res = self.resolution
        t = torch.linspace(0, 1, self.frames)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, res), torch.linspace(-1, 1, res), indexing="ij"
        )
        video = torch.empty(self.frames, 3, res, res)
        phase = index * 0.7
        for i, ti in enumerate(t):
            cx = 0.5 * torch.sin(2 * math.pi * ti + phase)
            cy = 0.5 * torch.cos(2 * math.pi * ti + phase)
            dist = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            ball = torch.exp(-((dist / 0.22) ** 2))
            bg = 0.35 + 0.25 * torch.sin(4 * xx + 2 * ti * math.pi)
            video[i, 0] = bg + ball
            video[i, 1] = 0.4 + 0.2 * torch.cos(4 * yy + 2 * ti * math.pi) + ball * 0.5
            video[i, 2] = 0.5 + 0.3 * torch.exp(-(((dist - 0.55) / 0.18) ** 2))
        video = (video * 2 - 1).clamp(-1, 1)
        return {"video": video.permute(1, 0, 2, 3), "caption": "a bouncing ball"}
