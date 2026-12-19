"""Turning a folder of videos into a fine-tuning set.

A LoRA teaches a model one thing: what the words mean in *this* footage. To
teach it, every clip needs a caption that describes what is actually in it,
and no clip can be left uncaptioned — an uncaptioned clip is a clip the model
is told to associate with nothing, which is how a fine-tune ends up washing
out the very thing it was trained on.

Two captioners are available. The image captioner reads the frames and writes
what it sees; the folder captioner uses the directory name, which is free and
exact for a corpus that is already organised by action.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".webm")

DEFAULT_CAPTION_MODEL = "Salesforce/blip-image-captioning-base"


class FolderCaptioner:
    """Captions a clip with the name of the folder it sits in."""

    def __init__(self, root: Path):
        self.root = root

    def caption(self, frames, relative_path: str = "") -> str:
        if not relative_path:
            return ""
        parent = Path(relative_path).parent.name
        return parent.replace("_", " ").replace("-", " ").strip()


class BlipCaptioner:
    """Captions a clip with an image captioner reading a few of its frames.

    The model sees still frames, so the caption describes what is in the shot
    rather than how it moves. The frame list is sampled across the clip, so a
    scene that changes is described by all of its parts.
    """

    def __init__(self, model_name: str = DEFAULT_CAPTION_MODEL, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._processor = None
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import BlipForConditionalGeneration, BlipProcessor

            self._processor = BlipProcessor.from_pretrained(self.model_name)
            self._model = BlipForConditionalGeneration.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
        return self._processor, self._model

    def caption(self, frames, relative_path: str = "") -> str:
        import torch

        processor, model = self._load()
        texts: list[str] = []
        with torch.inference_mode():
            for frame in frames:
                inputs = processor(frame, return_tensors="pt").to(self.device)
                tokens = model.generate(**inputs, max_new_tokens=32)
                text = processor.decode(tokens[0], skip_special_tokens=True).strip()
                if text and text.lower() not in {existing.lower() for existing in texts}:
                    texts.append(text)
        return ", ".join(texts)


def sample_frames(
    path: str | Path,
    num_frames: int = 3,
    height: int = 256,
    width: int = 256,
):
    """Read a few frames spread across a clip."""

    from .dataset import read_video_frames

    return read_video_frames(path, num_frames, height, width, fps=8)


def find_videos(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(
        path
        for path in root.rglob("*")
        if path.suffix.lower() in VIDEO_SUFFIXES
    )


def caption_videos(
    root: str | Path,
    output: str | Path | None = None,
    captioner=None,
    num_frames: int = 3,
    height: int = 256,
    width: int = 256,
    max_videos: int | None = None,
    skip_errors: bool = True,
) -> Path:
    """Caption every video under `root` and write the metadata CSV.

    The CSV has the same shape the trainer reads: a caption and the path of
    the clip, relative to the root.
    """

    root = Path(root)
    videos = find_videos(root)
    if max_videos is not None:
        videos = videos[:max_videos]

    if captioner is None:
        captioner = BlipCaptioner()

    rows: list[tuple[str, str]] = []
    for video in videos:
        relative = str(video.relative_to(root))
        try:
            frames = sample_frames(video, num_frames, height, width)
            caption = captioner.caption(frames, relative)
        except Exception as error:  # noqa: BLE001 - one bad clip must not stop the run
            if not skip_errors:
                raise
            print(f"[genyx-vision] skipped {relative}: {error}")
            continue
        if not caption:
            continue
        rows.append((caption, relative))

    output_path = Path(output) if output else root / "metadata.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["caption", "video_file"])
        writer.writerows(rows)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Caption a folder of videos")
    parser.add_argument("--videos", required=True, help="root folder of clips")
    parser.add_argument("--output", default=None, help="where to write metadata.csv")
    parser.add_argument(
        "--folder-captions",
        action="store_true",
        help="caption each clip with its folder name instead of an image model",
    )
    parser.add_argument("--model", default=DEFAULT_CAPTION_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--max-videos", type=int, default=None)
    args = parser.parse_args()

    root = Path(args.videos)
    captioner = (
        FolderCaptioner(root)
        if args.folder_captions
        else BlipCaptioner(args.model, args.device)
    )

    path = caption_videos(
        root,
        args.output,
        captioner=captioner,
        num_frames=args.frames,
        max_videos=args.max_videos,
    )
    print(f"written to {path}")


if __name__ == "__main__":
    main()
