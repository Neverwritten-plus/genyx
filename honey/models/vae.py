"""Spatial-temporal autoencoder for HONEY.

The encoder maps a clip of RGB frames (B, 3, T, H, W) to a compact latent
(B, C, T/s, H/s, W/s); the decoder inverts it. We use 3D convolutions with
(stride 1, 2, 2) for spatial downsampling and (stride 2, 1, 1) for temporal
downsampling, so the VAE is fully convolutional and resolution agnostic.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def group_norm(channels: int, groups: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(groups, channels), channels)


class ResBlock3D(nn.Module):
    """Residual block operating on (B, C, T, H, W) volumes."""

    def __init__(self, in_channels: int, out_channels: int, groups: int = 32):
        super().__init__()
        self.norm1 = group_norm(in_channels, groups)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.norm2 = group_norm(out_channels, groups)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Conv3d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Encoder3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        channel_multipliers: tuple[int, ...],
        num_res_blocks: int,
        temporal_downsample: int,
        groups: int,
    ):
        super().__init__()
        self.conv_in = nn.Conv3d(in_channels, base_channels, 3, padding=1)

        blocks: list[nn.Module] = []
        ch = base_channels
        # Temporal downsampling happens on the first level only, so the
        # temporal receptive field stays large relative to the clip length.
        for level, mult in enumerate(channel_multipliers):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                blocks.append(ResBlock3D(ch, out_ch, groups))
                ch = out_ch
            if level < len(channel_multipliers) - 1:
                blocks.append(
                    nn.Conv3d(
                        ch,
                        ch,
                        kernel_size=(3, 3, 3),
                        stride=(1, 2, 2),
                        padding=(1, 1, 1),
                    )
                )
        self.blocks = nn.Sequential(*blocks)

        # Optional temporal stride-2 pass.
        if temporal_downsample > 1:
            self.temporal = nn.Sequential(
                nn.Conv3d(ch, ch, 3, stride=(2, 1, 1), padding=(1, 1, 1)),
                ResBlock3D(ch, ch, groups),
            )
        else:
            self.temporal = nn.Identity()

        self.norm_out = group_norm(ch, groups)
        self.conv_out = nn.Conv3d(ch, 4, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        h = self.blocks(h)
        h = self.temporal(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class Decoder3D(nn.Module):
    def __init__(
        self,
        latent_channels: int,
        out_channels: int,
        base_channels: int,
        channel_multipliers: tuple[int, ...],
        num_res_blocks: int,
        temporal_downsample: int,
        groups: int,
    ):
        super().__init__()
        mults = list(channel_multipliers)
        ch = base_channels * mults[-1]
        self.conv_in = nn.Conv3d(latent_channels, ch, 3, padding=1)

        self.middle = ResBlock3D(ch, ch, groups)

        blocks: list[nn.Module] = []
        for level in reversed(range(len(mults))):
            out_ch = base_channels * mults[level]
            for _ in range(num_res_blocks):
                blocks.append(ResBlock3D(ch, out_ch, groups))
                ch = out_ch
            if level > 0:
                blocks.append(
                    nn.ConvTranspose3d(
                        ch,
                        ch,
                        kernel_size=(3, 3, 3),
                        stride=(1, 2, 2),
                        padding=(1, 1, 1),
                        output_padding=(0, 1, 1),
                    )
                )
        self.blocks = nn.Sequential(*blocks)

        if temporal_downsample > 1:
            self.temporal = nn.Sequential(
                nn.ConvTranspose3d(
                    ch,
                    ch,
                    kernel_size=(3, 1, 1),
                    stride=(2, 1, 1),
                    padding=(1, 0, 0),
                    output_padding=(1, 0, 0),
                ),
                ResBlock3D(ch, ch, groups),
            )
        else:
            self.temporal = nn.Identity()

        self.norm_out = group_norm(ch, groups)
        self.conv_out = nn.Conv3d(ch, out_channels, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        h = self.middle(h)
        h = self.blocks(h)
        h = self.temporal(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class VideoVAE(nn.Module):
    """Full autoencoder with an L1 + gradient objective and an optional
    perceptual term.

    The pixel loss is deliberately simple so the same code trains on CPU and
    GPU, but a decoder trained on it alone throws away contrast and edges,
    and it sets the sharpness ceiling for everything downstream. The
    perceptual loss in `honey.models.losses` is the way to raise that ceiling:
    `grad` is free, `vgg` is the strongest.
    """

    def __init__(
        self,
        in_channels: int = 3,
        latent_channels: int = 4,
        base_channels: int = 32,
        channel_multipliers: tuple[int, ...] = (1, 2, 4),
        num_res_blocks: int = 2,
        spatial_downsample: int = 8,
        temporal_downsample: int = 2,
        groups: int = 32,
    ):
        super().__init__()
        self.spatial_downsample = spatial_downsample
        self.temporal_downsample = temporal_downsample
        self.latent_channels = latent_channels
        self.encoder = Encoder3D(
            in_channels,
            base_channels,
            channel_multipliers,
            num_res_blocks,
            temporal_downsample,
            groups,
        )
        self.decoder = Decoder3D(
            latent_channels,
            in_channels,
            base_channels,
            channel_multipliers,
            num_res_blocks,
            temporal_downsample,
            groups,
        )

    @property
    def downsample_factor(self) -> int:
        return self.spatial_downsample * self.temporal_downsample

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z

    def loss(
        self,
        x: torch.Tensor,
        perceptual_fn=None,
        perceptual_weight: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        recon, z = self.forward(x)
        l1 = F.l1_loss(recon, x)
        grad_l1 = self._gradient_loss(recon, x)
        loss = l1 + 0.5 * grad_l1
        metrics = {
            "loss": float(loss.detach()),
            "l1": float(l1.detach()),
            "grad_l1": float(grad_l1.detach()),
        }
        if perceptual_fn is not None and perceptual_weight > 0:
            perceptual = perceptual_fn(recon, x)
            loss = loss + perceptual_weight * perceptual
            metrics["perceptual"] = float(perceptual.detach())
            metrics["loss"] = float(loss.detach())
        return loss, metrics

    @staticmethod
    def _gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        def grad(x: torch.Tensor, dim: int) -> torch.Tensor:
            return x.diff(dim=dim).abs()

        px, py = pred.diff(dim=-1), target.diff(dim=-1)
        px2, py2 = pred.diff(dim=-2), target.diff(dim=-2)
        px3, py3 = pred.diff(dim=-3), target.diff(dim=-3)
        return (
            F.l1_loss(px, py)
            + F.l1_loss(px2, py2)
            + F.l1_loss(px3, py3)
        )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
