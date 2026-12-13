"""Measure the quality of generated clips instead of guessing at it.

Four numbers are computed for every clip, all of them cheap enough to run on
a free GPU or on the CPU:

* **CLIP score** — the cosine similarity between the clip's frames and its
  prompt. It says whether the picture matches the words.
* **Retrieval accuracy** — the clip is scored against every prompt in the
  set; the metric is how often its own prompt wins. It is much harder to
  fake than the CLIP score, because the wrong prompts are right there.
* **Temporal consistency** — the cosine similarity between consecutive frame
  embeddings. A model that flickers or drifts scores low.
* **Motion and sharpness** — mean frame-to-frame pixel change, and the mean
  gradient magnitude. Together they separate "static and clean" from "moving
  and clean" and from "static and mush".

Usage:
    python3 -m honey_vision.evaluate --videos honey/samples/evaluation --prompts "a cat" "a dog"
    python3 -m honey_vision.evaluate --preset wan-1.3b-t2v --steps 30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_CLIP = "honey/models/clip-vit-base-patch32"


# --------------------------------------------------------------------------- #
# metrics that need no model
# --------------------------------------------------------------------------- #
def motion_magnitude(frames: np.ndarray) -> float:
    """Mean absolute change between consecutive frames."""

    if frames.shape[0] < 2:
        return 0.0
    total = 0.0
    for index in range(frames.shape[0] - 1):
        pair = frames[index + 1].astype(np.float32) - frames[index].astype(np.float32)
        total += float(np.abs(pair).mean())
        del pair
    return total / (frames.shape[0] - 1)


def sharpness(frames: np.ndarray) -> float:
    """Mean gradient magnitude. Higher means crisper edges."""

    total = 0.0
    for frame in frames:
        grey = frame.astype(np.float32).mean(axis=-1)
        dx = np.abs(np.diff(grey, axis=1)).mean() if grey.shape[1] > 1 else 0.0
        dy = np.abs(np.diff(grey, axis=0)).mean() if grey.shape[0] > 1 else 0.0
        total += float((dx + dy) / 2)
    return total / max(frames.shape[0], 1)


def temporal_consistency_from_pixels(frames: np.ndarray) -> float:
    """Fallback consistency measure that does not need CLIP."""

    if frames.shape[0] < 2:
        return 1.0
    scores = []
    for index in range(frames.shape[0] - 1):
        a = frames[index].astype(np.float32).reshape(-1)
        b = frames[index + 1].astype(np.float32).reshape(-1)
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        scores.append(float(a @ b / denominator) if denominator else 0.0)
        del a, b
    return float(np.mean(scores))


# --------------------------------------------------------------------------- #
# CLIP based metrics
# --------------------------------------------------------------------------- #
class ClipScorer:
    """Embeds frames and prompts with CLIP."""

    def __init__(self, model_dir: str = DEFAULT_CLIP, device: str = "cpu"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = torch.device(device)
        self.model = CLIPModel.from_pretrained(model_dir).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_dir)

    def image_features(self, frames: np.ndarray) -> np.ndarray:
        from PIL import Image

        torch = self.torch
        with torch.no_grad():
            embeddings = []
            for index in range(0, frames.shape[0], 8):
                batch = frames[index : index + 8]
                images = [
                    Image.fromarray(frame).resize((224, 224), Image.BICUBIC) for frame in batch
                ]
                inputs = self.processor(images=images, return_tensors="pt").to(self.device)
                features = self.model.get_image_features(**inputs).float().cpu()
                embeddings.append(features)
            return torch.cat(embeddings).numpy()

    def text_features(self, prompts: list[str]) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            inputs = self.processor(
                text=prompts, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)
            features = self.model.get_text_features(**inputs).float().cpu()
        return features.numpy()


def clip_score(scorer: ClipScorer, frames: np.ndarray, prompt: str) -> float:
    """Cosine similarity between a clip and its prompt."""

    image = scorer.image_features(frames)
    text = scorer.text_features([prompt])[0]
    image = image / (np.linalg.norm(image, axis=1, keepdims=True) + 1e-8)
    text = text / (np.linalg.norm(text) + 1e-8)
    return float((image @ text).mean())


def frame_consistency(scorer: ClipScorer, frames: np.ndarray) -> float:
    """Cosine similarity between consecutive frame embeddings."""

    features = scorer.image_features(frames)
    features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)
    if len(features) < 2:
        return 1.0
    return float(np.mean(np.sum(features[1:] * features[:-1], axis=1)))


def retrieval_matrix(scorer: ClipScorer, clips: list[np.ndarray], prompts: list[str]) -> np.ndarray:
    """Cosine similarity between every clip and every prompt."""

    text = scorer.text_features(prompts)
    text = text / (np.linalg.norm(text, axis=1, keepdims=True) + 1e-8)
    rows = []
    for frames in clips:
        image = scorer.image_features(frames)
        image = image / (np.linalg.norm(image, axis=1, keepdims=True) + 1e-8)
        rows.append((image @ text.T).mean(axis=0))
    return np.array(rows)


# --------------------------------------------------------------------------- #
# scoring a set of clips
# --------------------------------------------------------------------------- #
def score_clips(clips: list[np.ndarray], prompts: list[str], clip_dir: str = DEFAULT_CLIP,
                device: str = "cpu") -> dict:
    """Score a list of clips against their prompts."""

    scorer = ClipScorer(clip_dir, device)
    per_clip = []
    for frames, prompt in zip(clips, prompts):
        per_clip.append(
            {
                "prompt": prompt,
                "clip_score": clip_score(scorer, frames, prompt),
                "temporal_consistency": frame_consistency(scorer, frames),
                "pixel_consistency": temporal_consistency_from_pixels(frames),
                "motion": motion_magnitude(frames),
                "sharpness": sharpness(frames),
                "frames": int(frames.shape[0]),
                "resolution": [int(frames.shape[1]), int(frames.shape[2])],
            }
        )

    # The retrieval task is over *distinct* prompts. With several seeds the
    # same prompt appears many times, and scoring against duplicated text
    # columns would both flatter the score (the same answer counted as
    # several candidates) and mis-handle the ties in the argmax.
    unique_prompts: list[str] = []
    prompt_index: dict[str, int] = {}
    targets: list[int] = []
    for prompt in prompts:
        if prompt not in prompt_index:
            prompt_index[prompt] = len(unique_prompts)
            unique_prompts.append(prompt)
        targets.append(prompt_index[prompt])

    matrix = retrieval_matrix(scorer, clips, unique_prompts)
    winners = matrix.argmax(axis=1)
    correct = int((winners == np.array(targets)).sum())
    ranks = [int((row > row[target]).sum()) + 1 for row, target in zip(matrix, targets)]

    summary = {
        "clips": len(clips),
        "mean_clip_score": float(np.mean([c["clip_score"] for c in per_clip])),
        "mean_temporal_consistency": float(np.mean([c["temporal_consistency"] for c in per_clip])),
        "mean_pixel_consistency": float(np.mean([c["pixel_consistency"] for c in per_clip])),
        "mean_motion": float(np.mean([c["motion"] for c in per_clip])),
        "mean_sharpness": float(np.mean([c["sharpness"] for c in per_clip])),
        "retrieval_accuracy": f"{correct}/{len(clips)}",
        "retrieval_correct": correct,
        "mean_rank": float(np.mean(ranks)),
        "chance_retrieval": f"1/{len(unique_prompts)}",
        "chance_rank": (len(unique_prompts) + 1) / 2,
        "distinct_prompts": len(unique_prompts),
        "above_chance": bool(correct / len(clips) > 1 / len(unique_prompts)),
        "per_clip": per_clip,
    }
    return summary


def load_clips(paths: list[Path]) -> list[np.ndarray]:
    """Read MP4 clips into uint8 arrays."""

    import av

    clips = []
    for path in paths:
        container = av.open(str(path))
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        container.close()
        clips.append(np.stack(frames))
    return clips


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure HONEY Vision clip quality")
    parser.add_argument("--videos", nargs="*", default=[], help="clips to score")
    parser.add_argument("--prompts", nargs="*", default=[], help="the matching prompts")
    parser.add_argument("--clip", default=DEFAULT_CLIP)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="honey_vision/reports/quality.json")
    args = parser.parse_args()

    if not args.videos:
        raise SystemExit("pass at least one --videos file")

    paths = [Path(path) for path in args.videos]
    prompts = args.prompts or [path.stem.replace("_", " ") for path in paths]
    if len(prompts) != len(paths):
        raise SystemExit("the number of --prompts must match the number of --videos")

    clips = load_clips(paths)
    report = score_clips(clips, prompts, args.clip, args.device)

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))

    print(f"[honey-vision] {report['clips']} clips")
    print(f"[honey-vision] CLIP score            {report['mean_clip_score']:.4f}")
    print(f"[honey-vision] temporal consistency  {report['mean_temporal_consistency']:.4f}")
    print(f"[honey-vision] motion                {report['mean_motion']:.2f}")
    print(f"[honey-vision] sharpness             {report['mean_sharpness']:.2f}")
    print(f"[honey-vision] retrieval accuracy    {report['retrieval_accuracy']} "
          f"(chance {report['chance_retrieval']}, mean rank {report['mean_rank']:.2f})")
    print(f"[honey-vision] report written to {output}")


if __name__ == "__main__":
    main()
