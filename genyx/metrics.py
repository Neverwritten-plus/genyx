"""The measurements a training run reports, beyond the loss.

The loss says the model is fitting the corpus. It says nothing about whether
the model *reads the prompt*, whether the frames move smoothly, or whether
the pictures are worth looking at. Those are the questions a user of the
product actually cares about, so the training loop measures them on the
held-out clips and writes them next to the loss.

Three of the four measurements are pure functions on frame arrays, which
keeps them cheap, deterministic and easy to test:

* **temporal consistency** — how much the picture changes from frame to
  frame. A model that ignores time produces a clip that is either frozen or
  that flickers; both are visible in the difference between neighbouring
  frames.
* **visual quality** — how much detail is in the frames (sharpness) and
  whether they carry any contrast at all.
* **prompt adherence** — how well the produced frames match the words that
  asked for them, measured with CLIP's shared image/text space.

**Generalisation** is measured by the retrieval test on the held-out groups
and lives in `genyx/evaluate.py`; it is a property of the model rather than
of a single clip, so it does not belong here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: A frame whose pixel standard deviation is below this is a flat colour.
BLANK_STD = 1.0

#: Frames are resized to this side before CLIP sees them.
CLIP_SIDE = 224


def _as_uint8(frames: np.ndarray) -> np.ndarray:
    """Frames as (T, H, W, 3) uint8, whatever they came in as."""

    array = np.asarray(frames)
    if array.ndim == 4 and array.shape[1] == 3:  # (T, 3, H, W)
        array = np.transpose(array, (0, 2, 3, 1))
    if array.dtype != np.uint8:
        array = np.clip(array * 255.0 if array.max() <= 1.0 else array, 0, 255)
        array = array.astype(np.uint8)
    return array


def frame_differences(frames: np.ndarray) -> np.ndarray:
    """The mean absolute difference between each pair of neighbouring frames."""

    array = _as_uint8(frames).astype(np.float32)
    if array.shape[0] < 2:
        return np.zeros(0, dtype=np.float32)
    return np.abs(array[1:] - array[:-1]).mean(axis=(1, 2, 3))


def temporal_consistency(frames: np.ndarray) -> dict[str, float]:
    """How steady the motion is across the clip.

    Two failure modes sit at opposite ends and both are caught here:

    * a **frozen** clip has almost no difference between frames at all;
    * a **flickering** clip has a difference that jumps around wildly from
      one frame pair to the next, which is what a model that treats each
      frame independently produces.

    The reported `consistency` is high when the frame-to-frame change is
    steady and non-trivial: it rewards a clip that moves at a roughly
    constant rate. A clip that does not move at all is *consistent* but not
    *useful*, so the motion itself is reported separately and the caller
    can tell the two apart.
    """

    differences = frame_differences(frames)
    if differences.size == 0:
        return {
            "consistency": 0.0,
            "flicker": 0.0,
            "motion": 0.0,
            "moving": 0.0,
        }

    motion = float(differences.mean())
    flicker = float(differences.std())
    steady = 1.0 / (1.0 + flicker / max(motion, 1e-6))
    return {
        "consistency": float(steady),
        "flicker": flicker,
        "motion": motion,
        # Whether the clip moves at all; a still image is not a video.
        "moving": float(motion > 0.5),
    }


def visual_quality(frames: np.ndarray) -> dict[str, float]:
    """Detail and contrast of the frames.

    `sharpness` is the mean gradient magnitude: a blurred or averaged frame
    has small gradients, a detailed one has large ones. `contrast` is the
    spread of the pixel values, which is what separates a real picture from
    a flat colour. `blank` is the share of frames that carry no information
    at all.
    """

    array = _as_uint8(frames).astype(np.float32)
    if array.size == 0:
        return {"sharpness": 0.0, "contrast": 0.0, "blank": 1.0}

    grey = array.mean(axis=-1)
    if grey.shape[1] > 1:
        dx = np.abs(grey[:, 1:] - grey[:, :-1]).mean()
    else:
        dx = 0.0
    if grey.shape[2] > 1:
        dy = np.abs(grey[:, :, 1:] - grey[:, :, :-1]).mean()
    else:
        dy = 0.0

    per_frame_std = array.reshape(array.shape[0], -1).std(axis=1)
    blank = float((per_frame_std < BLANK_STD).mean())
    return {
        "sharpness": float((dx + dy) / 2.0),
        "contrast": float(array.reshape(array.shape[0], -1).std()),
        "blank": blank,
    }


class ClipAligner:
    """Scores how well a set of frames matches a prompt.

    CLIP puts images and sentences in one space; the cosine similarity of an
    image embedding and a text embedding is the usual measure of prompt
    adherence. The model is loaded lazily and cached, because it is only
    needed at evaluation time and it is the largest thing in the process.

    When the weights are not available the aligner reports `None` instead of
    failing: a missing metric must never take a training run down.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        self.model_name = model_name
        self._model = None
        self._processor = None
        self._torch = None

    def _load(self):
        if self._model is not None:
            return True
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            source = self.model_name
            if Path(self.model_name).exists():
                source = self.model_name
            self._model = CLIPModel.from_pretrained(source)
            self._processor = CLIPProcessor.from_pretrained(source)
            self._model.eval()
            self._torch = torch
            return True
        except Exception as error:  # a metric must never kill a training run
            print(f"[genyx] CLIP alignment unavailable: {error}", flush=True)
            return False

    @staticmethod
    def _features(output):
        """The projected features, whichever shape the library returns.

        Newer versions of the library hand back a small object with the
        features in `pooler_output`; older ones hand back the tensor
        itself. Both are accepted so the metric does not depend on the
        version installed on the machine.
        """

        import torch

        if isinstance(output, torch.Tensor):
            return output
        for attribute in ("pooler_output", "text_embeds", "image_embeds"):
            value = getattr(output, attribute, None)
            if isinstance(value, torch.Tensor):
                return value
        raise AttributeError("the CLIP output carries no features")

    def score(self, frames: np.ndarray, prompt: str) -> float | None:
        """The mean CLIP similarity between the frames and the prompt."""

        if not self._load():
            return None
        torch = self._torch
        array = _as_uint8(frames)
        if array.shape[0] == 0:
            return None

        from PIL import Image

        images = [
            Image.fromarray(frame).resize((CLIP_SIDE, CLIP_SIDE)) for frame in array
        ]
        with torch.no_grad():
            inputs = self._processor(
                text=[prompt], images=images, return_tensors="pt", padding=True
            )
            image_features = self._features(
                self._model.get_image_features(pixel_values=inputs["pixel_values"])
            )
            text_features = self._features(
                self._model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )
            )
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            similarity = (image_features @ text_features.T).squeeze(-1)
        return float(similarity.mean())

    def embed_images(self, frames: np.ndarray) -> "np.ndarray | None":
        """The normalised CLIP embedding of a clip's frames, averaged.

        One vector per clip, so clips can be compared with each other and
        with prompts in the same space.
        """

        if not self._load():
            return None
        torch = self._torch
        array = _as_uint8(frames)
        if array.shape[0] == 0:
            return None

        from PIL import Image

        images = [
            Image.fromarray(frame).resize((CLIP_SIDE, CLIP_SIDE)) for frame in array
        ]
        with torch.no_grad():
            inputs = self._processor(images=images, return_tensors="pt")
            features = self._features(
                self._model.get_image_features(pixel_values=inputs["pixel_values"])
            )
            features = features.float().cpu().numpy()
        vector = features.mean(axis=0)
        norm = float((vector**2).sum() ** 0.5)
        if norm <= 0.0:
            return None
        return vector / norm

    def embed_texts(self, texts: list[str]) -> "np.ndarray | None":
        """The normalised CLIP embedding of each prompt, one row per prompt."""

        if not self._load():
            return None
        torch = self._torch
        if not texts:
            return None

        with torch.no_grad():
            inputs = self._processor(text=texts, return_tensors="pt", padding=True, truncation=True)
            features = self._features(
                self._model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )
            )
            features = features.float().cpu().numpy()
        norms = (features**2).sum(axis=1, keepdims=True) ** 0.5
        norms[norms == 0.0] = 1.0
        return features / norms


def describe(path: str | Path) -> dict[str, float]:
    """The metrics of a clip already on disk, read with OpenCV if it is there."""

    import cv2

    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        return {"consistency": 0.0, "flicker": 0.0, "motion": 0.0, "moving": 0.0}
    array = np.stack(frames)
    report = temporal_consistency(array)
    report.update(visual_quality(array))
    return report
