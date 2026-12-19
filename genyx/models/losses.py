"""Decoder losses for the GENYX video autoencoder.

The pixel loss the VAE is trained with (L1 plus a gradient term) is enough to
make the decoder learn a smooth version of the picture, and a smooth version
is not what a camera recorded. The decoder is the ceiling for everything the
model produces: if it throws away contrast and edges, no diffusion model
downstream can put them back.

Two extra losses are available here:

* `grad` — a multi-scale gradient loss. It costs nothing, needs no weights
  and runs on the CPU, and it penalises exactly the blur that L1 is happy
  with.
* `vgg` — a feature loss on a pretrained VGG. It is the strongest of the two
  and the most expensive, so it belongs on a GPU.

The VGG weights come from torchvision and are downloaded once.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_images(video: torch.Tensor) -> torch.Tensor:
    """Fold a clip batch into an image batch the feature extractors accept."""

    if video.ndim == 4:
        return video
    if video.ndim != 5:
        raise ValueError(f"expected (B, C, T, H, W) or (B, C, H, W), got {tuple(video.shape)}")
    batch, channels, frames, height, width = video.shape
    return video.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)


def gradient_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The difference between the gradients of two images."""

    def grad(x: torch.Tensor, dim: int) -> torch.Tensor:
        return x.diff(dim=dim).abs()

    total = torch.zeros((), device=pred.device, dtype=pred.dtype)
    for dim in (-1, -2, -3):
        if pred.shape[dim] < 2:
            continue
        total = total + F.l1_loss(grad(pred, dim), grad(target, dim))
    return total


class MultiScaleGradientLoss(nn.Module):
    """A gradient loss measured at several resolutions.

    The finest level carries the edges; the coarser levels carry the larger
    shapes, so a reconstruction that has the right layout but soft texture
    still pays.
    """

    def __init__(self, scales: int = 3, weight: float = 1.0):
        super().__init__()
        self.scales = max(1, scales)
        self.weight = weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = torch.zeros((), device=pred.device, dtype=pred.dtype)
        for scale in range(self.scales):
            if scale > 0:
                pred = self._pool(pred)
                target = self._pool(target)
            total = total + gradient_l1(pred, target)
        return self.weight * total / self.scales

    @staticmethod
    def _pool(video: torch.Tensor) -> torch.Tensor:
        """Halve the picture, keeping every frame."""

        if video.ndim == 4:
            if min(video.shape[-2:]) < 2:
                return video
            return F.avg_pool2d(video, kernel_size=2, ceil_mode=True)
        if min(video.shape[-2:]) < 2:
            return video
        return F.avg_pool3d(video, kernel_size=(1, 2, 2), ceil_mode=True)


class VGGPerceptualLoss(nn.Module):
    """A feature loss on a pretrained VGG, in the spirit of LPIPS.

    The features are normalised before they are compared, so the loss measures
    the difference in *structure* rather than the difference in activation
    magnitude, which is what makes it stable to train with.
    """

    LAYERS = (3, 8, 15, 22)

    def __init__(self, layers: tuple[int, ...] = LAYERS, weight: float = 1.0):
        super().__init__()
        try:
            from torchvision import models
        except ImportError as error:  # pragma: no cover - depends on the host
            raise RuntimeError(
                "the VGG loss needs torchvision (pip install torchvision)"
            ) from error

        self.weight = weight
        self.layers = tuple(layers)
        backbone = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        self.features = nn.Sequential(*[backbone[index] for index in self.layers])
        self.features.eval()
        for parameter in self.features.parameters():
            parameter.requires_grad_(False)

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def train(self, mode: bool = True):  # noqa: D102 - keeps the extractor frozen
        super().train(mode)
        self.features.eval()
        return self

    def _normalize(self, images: torch.Tensor) -> torch.Tensor:
        images = images.clamp(-1, 1).add(1).div(2)
        return (images - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_images = self._normalize(_to_images(pred))
        target_images = self._normalize(_to_images(target))

        total = torch.zeros((), device=pred.device, dtype=pred.dtype)
        for index in range(len(self.layers)):
            pred_images = self.features[index](pred_images)
            target_images = self.features[index](target_images)
            pred_norm = F.normalize(pred_images, dim=1)
            target_norm = F.normalize(target_images, dim=1)
            total = total + (pred_norm - target_norm).pow(2).mean()
        return self.weight * total / len(self.layers)


def build_perceptual_loss(kind: str, device: str | torch.device = "cpu") -> nn.Module | None:
    """Build a perceptual loss by name, or nothing when the name is `none`.

    A missing torchvision is not a crash: the caller is told and the run
    continues with the pixel loss alone.
    """

    if kind in ("", "none"):
        return None
    if kind == "grad":
        return MultiScaleGradientLoss().to(device)
    if kind == "vgg":
        try:
            return VGGPerceptualLoss().to(device)
        except RuntimeError as error:
            print(f"[genyx] {error}; falling back to the gradient loss")
            return MultiScaleGradientLoss().to(device)
    raise ValueError(f"unknown perceptual loss {kind!r}")
