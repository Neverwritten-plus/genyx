"""Dataset plumbing for GENYX Vision fine-tuning.

A fine-tuning set is a folder of videos plus a metadata CSV with one row per
clip:

    caption,video_file
    "a person playing guitar",guitar/clip_001.mp4

`write_metadata` builds that CSV from a folder of class subdirectories, which
is the shape most people already have (UCF-101, a folder of own recordings),
so a first fine-tune needs no manual preparation.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def write_metadata(
    root: str | Path,
    output: str | Path | None = None,
    caption_from_folder: bool = True,
    extensions: tuple[str, ...] = VIDEO_SUFFIXES,
) -> Path:
    """Build a metadata CSV from a directory of class folders.

    Each class directory becomes a caption, and the videos inside it become
    the rows. `caption_from_folder=False` writes an empty caption, which is
    what a text-free style transfer run wants.
    """

    root = Path(root)
    rows: list[tuple[str, str]] = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        caption = class_dir.name if caption_from_folder else ""
        for video in sorted(class_dir.rglob("*")):
            if video.suffix.lower() in extensions:
                rows.append((caption, str(video.relative_to(root))))

    output = Path(output) if output else root / "metadata.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["caption", "video_file"])
        writer.writerows(rows)
    return output


def read_metadata(path: str | Path) -> list[tuple[str, str]]:
    """Read a metadata CSV into (caption, video path) pairs."""

    rows: list[tuple[str, str]] = []
    with Path(path).open(newline="") as handle:
        for record in csv.DictReader(handle):
            caption = (record.get("caption") or "").strip()
            video = (record.get("video_file") or "").strip()
            if video:
                rows.append((caption, video))
    return rows


def read_video_frames(
    path: str | Path,
    num_frames: int,
    height: int,
    width: int,
    fps: int,
) -> list:
    """Decode a video into a list of PIL frames at the requested size.

    Frames are sampled evenly across the clip, so a long video still yields
    the requested number of frames.
    """

    import av
    from PIL import Image

    container = av.open(str(path))
    try:
        decoded = [frame.to_image() for frame in container.decode(video=0)]
    finally:
        container.close()

    if not decoded:
        raise ValueError(f"no frames decoded from {path}")

    if len(decoded) >= num_frames:
        indices = [round(i * (len(decoded) - 1) / (num_frames - 1)) for i in range(num_frames)]
    else:
        indices = list(range(len(decoded)))
        indices += [len(decoded) - 1] * (num_frames - len(decoded))

    return [
        decoded[index].convert("RGB").resize((width, height), Image.BICUBIC)
        for index in indices
    ]


class VideoCaptionDataset:
    """A map-style dataset of (video frames, caption) pairs."""

    def __init__(
        self,
        root: str | Path,
        metadata: str | Path | None = None,
        num_frames: int = 49,
        height: int = 480,
        width: int = 832,
        fps: int = 16,
        max_samples: int | None = None,
        seed: int = 0,
    ):
        self.root = Path(root)
        metadata_path = Path(metadata) if metadata else self.root / "metadata.csv"
        self.rows = read_metadata(metadata_path)
        if max_samples is not None and len(self.rows) > max_samples:
            random.Random(seed).shuffle(self.rows)
            self.rows = self.rows[:max_samples]
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.fps = fps

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        import numpy as np
        import torch

        caption, relative = self.rows[index]
        path = self.root / relative
        frames = read_video_frames(path, self.num_frames, self.width, self.height, self.fps)
        array = np.stack([np.asarray(frame, dtype=np.float32) for frame in frames]) / 127.5 - 1.0
        # (T, H, W, 3) -> (C, T, H, W), the layout the transformers expect.
        video = torch.from_numpy(array).permute(3, 0, 1, 2)
        return {"video": video, "caption": caption, "path": str(path)}
