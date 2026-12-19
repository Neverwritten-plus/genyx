"""Latent video diffusion backbone for GENYX.

A 3D U-Net that consumes a noisy latent clip (B, C, T, H, W) plus a diffusion
timestep and a CLIP text embedding, and predicts the noise (or velocity) that
should be removed.

Design notes:

  * Spatial attention uses 2D convolutions over each frame independently.
  * Temporal attention mixes information across frames with 1D convolutions
    over the time axis, optionally within a local window so cost stays
    tractable for long clips.
  * Cross-attention injects the text embedding at every resolution level.
  * Timestep conditioning uses FiLM-style scale/shift from a sinusoidal
    embedding.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vae import group_norm


def pool_context(context: torch.Tensor) -> torch.Tensor:
    """Read the prompt summary out of a context tensor.

    The context layout is (B, 1 + tokens, dim): position 0 is the summary
    (the whitened CLIP EOS embedding), the rest are the token embeddings.
    The summary is used directly rather than mean-pooled, because mean
    pooling dilutes it with the much larger token residual.
    """

    return context[:, 0]


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal embedding of diffusion timesteps."""

    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class ResBlock3D(nn.Module):
    """Residual block with timestep conditioning."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int, groups: int):
        super().__init__()
        self.norm1 = group_norm(in_channels, groups)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels * 2)
        self.norm2 = group_norm(out_channels, groups)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Conv3d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_proj(F.silu(temb))[:, :, None, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class SpatialAttention(nn.Module):
    """Self-attention applied to each frame independently."""

    def __init__(self, channels: int, num_heads: int, groups: int):
        super().__init__()
        self.num_heads = num_heads
        self.norm = group_norm(channels, groups)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = 1 / math.sqrt(channels // num_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        y = self.norm(x)
        y = y.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        qkv = self.qkv(y).reshape(b * t, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv.unbind(1)
        # (B*T, heads, C/head, HW) -> (B*T, heads, HW, C/head): attend over pixels.
        q, k, v = (z.permute(0, 1, 3, 2) for z in (q, k, v))
        attn = torch.softmax(torch.einsum("bhnd,bhmd->bhnm", q * self.scale, k), dim=-1)
        out = torch.einsum("bhnm,bhmd->bhnd", attn, v)
        # (N, heads, HW, C/head) -> (N, heads, C/head, HW) -> (N, C, HW) so the
        # channel ordering matches the qkv projection.
        out = out.permute(0, 1, 3, 2).reshape(b * t, c, h, w)
        out = self.proj(out).reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        return x + out


class TemporalAttention(nn.Module):
    """Self-attention across time for each spatial location."""

    def __init__(self, channels: int, num_heads: int, groups: int, window: int = 0):
        super().__init__()
        self.num_heads = num_heads
        self.window = window
        self.norm = group_norm(channels, groups)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj = nn.Conv1d(channels, channels, 1)
        self.scale = 1 / math.sqrt(channels // num_heads)

    def _attend(self, seq: torch.Tensor) -> torch.Tensor:
        """Attend over the time axis of (N, T, C)."""

        n, t, c = seq.shape
        qkv = self.qkv(seq.transpose(1, 2))
        qkv = qkv.reshape(n, 3, self.num_heads, c // self.num_heads, t)
        q, k, v = qkv.unbind(1)
        # (N, heads, C/head, T) -> (N, heads, T, C/head): attend over frames.
        q, k, v = (z.permute(0, 1, 3, 2) for z in (q, k, v))
        attn = torch.softmax(torch.einsum("bhnd,bhmd->bhnm", q * self.scale, k), dim=-1)
        out = torch.einsum("bhnm,bhmd->bhnd", attn, v)
        return out.permute(0, 2, 1, 3).reshape(n, t, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        y = self.norm(x)
        # (B, C, T, H, W) -> (B*H*W, T, C)
        seq = y.permute(0, 3, 4, 2, 1).reshape(b * h * w, t, c)

        if self.window and t > self.window:
            left = self.window // 2
            right = self.window - 1 - left
            padded = F.pad(seq.transpose(1, 2), (left, right), mode="replicate").transpose(1, 2)
            windows = padded.unfold(1, self.window, 1)  # (N, T, C, window)
            n, tt, ch, wsize = windows.shape
            flat = windows.permute(0, 1, 3, 2).reshape(n * tt, wsize, ch)
            attended = self._attend(flat).reshape(n, tt, wsize, ch)
            # Take the centre of each window so every frame is attended once.
            out = attended[:, :, wsize // 2]
        else:
            out = self._attend(seq)

        # (B*H*W, T, C) -> (B, C, T, H, W)
        out = self.proj(out.transpose(1, 2)).transpose(1, 2)
        out = out.reshape(b, h, w, t, c).permute(0, 4, 3, 1, 2)
        return x + out


class SpatialTransformer(nn.Module):
    """Spatial self-attention + cross-attention to the text embedding."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        context_dim: int,
        groups: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = group_norm(channels, groups)
        self.attn1 = SpatialAttention(channels, num_heads, groups)
        self.norm2 = group_norm(channels, groups)
        self.attn2 = CrossAttention(channels, num_heads, context_dim, groups, dropout)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None) -> torch.Tensor:
        x = self.attn1(x)
        if context is not None:
            x = self.attn2(x, context)
        return x


class CrossAttention(nn.Module):
    """Attention from video latents to text tokens."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        context_dim: int,
        groups: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.norm = group_norm(channels, groups)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(context_dim, channels)
        self.to_v = nn.Linear(context_dim, channels)
        self.proj = nn.Linear(channels, channels)
        self.dropout = nn.Dropout(dropout)
        self.scale = 1 / math.sqrt(channels // num_heads)

        # Zero-initialised output projection: the text pathway starts switched
        # off, so the model has to *learn* to read the prompt instead of
        # settling into the much easier unconditional solution.
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        ctx = context
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(1)
        # (B, tokens, dim) -> (B*T, tokens, dim)
        ctx = ctx.unsqueeze(1).expand(b, t, ctx.shape[1], ctx.shape[2])
        ctx = ctx.reshape(b * t, ctx.shape[2], ctx.shape[3])
        tokens = ctx.shape[1]

        y = self.norm(x)
        # (B, C, T, H, W) -> (B*T, HW, C)
        seq = y.permute(0, 2, 3, 4, 1).reshape(b * t, h * w, c)

        q = self.to_q(seq).reshape(b * t, h * w, self.num_heads, c // self.num_heads)
        q = q.permute(0, 2, 1, 3)
        k = self.to_k(ctx).reshape(b * t, tokens, self.num_heads, c // self.num_heads)
        k = k.permute(0, 2, 1, 3)
        v = self.to_v(ctx).reshape(b * t, tokens, self.num_heads, c // self.num_heads)
        v = v.permute(0, 2, 1, 3)

        attn = torch.softmax(
            torch.einsum("bhnd,bhmd->bhnm", q * self.scale, k), dim=-1
        )
        out = torch.einsum("bhnm,bhmd->bhnd", attn, v)
        out = out.permute(0, 2, 1, 3).reshape(b * t, h * w, c)
        out = self.proj(out)
        out = out.reshape(b, t, h, w, c).permute(0, 4, 1, 2, 3)
        return x + self.dropout(out)


class Downsample3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.Conv3d(channels, channels, 3, stride=(1, 2, 2), padding=(1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.ConvTranspose3d(
            channels, channels, 3, stride=(1, 2, 2), padding=(1, 1, 1), output_padding=(0, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class UNet3D(nn.Module):
    """Text-conditioned 3D U-Net over latent video clips."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        model_channels: int = 320,
        channel_multipliers: tuple[int, ...] = (1, 2, 3, 4),
        num_res_blocks: int = 2,
        attention_levels: tuple[int, ...] = (1, 2, 3),
        num_heads: int = 8,
        num_layers: int = 1,
        context_dim: int = 768,
        dropout: float = 0.0,
        groups: int = 32,
        text_init_std: float = 0.02,
    ):
        super().__init__()
        self.model_channels = model_channels
        self.num_res_blocks = num_res_blocks
        self.channel_multipliers = tuple(channel_multipliers)
        time_dim = model_channels * 4
        self.time_proj = nn.Sequential(
            nn.Linear(model_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        # A direct path from the prompt to the FiLM conditioning, alongside the
        # cross-attention path. Attention alone is a slow way to learn text
        # dependence; this one-layer projection gives the model an immediate
        # gradient signal to read the caption with.
        self.text_proj = nn.Linear(context_dim, time_dim)
        nn.init.normal_(self.text_proj.weight, std=text_init_std)
        nn.init.zeros_(self.text_proj.bias)
        # A second, more direct path: the pooled prompt summary becomes a
        # feature-space bias added to the output of the first convolution.
        # Cross attention on its own can be bypassed by the network; this
        # bias cannot, so the model is forced to read the prompt.
        #
        # Both text paths start with a small *non-zero* weight. Starting from
        # exactly zero means the prompt has no effect at all on the first
        # step, and the easiest solution to reach is the unconditional one —
        # after which the network has to unlearn it. A small initial weight
        # keeps the conditional solution available from the start.
        self.text_in = nn.Linear(context_dim, model_channels)
        nn.init.normal_(self.text_in.weight, std=text_init_std)
        nn.init.zeros_(self.text_in.bias)

        # Channel count at each resolution level.
        self.level_channels = [model_channels * m for m in channel_multipliers]
        levels = len(channel_multipliers)

        self.conv_in = nn.Conv3d(in_channels, model_channels, 3, padding=1)

        # ---- down path ----
        # One skip is stored per level: the features *before* that level's
        # downsample, so the up path can mirror the down path exactly.
        self.down_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        channels = model_channels
        for level, mult in enumerate(channel_multipliers):
            out_ch = self.level_channels[level]
            for _ in range(num_res_blocks):
                block = nn.ModuleList(
                    [
                        ResBlock3D(channels, out_ch, time_dim, groups),
                        SpatialTransformer(out_ch, num_heads, context_dim, groups, dropout)
                        if level in attention_levels
                        else nn.Identity(),
                        TemporalAttention(out_ch, num_heads, groups)
                        if level in attention_levels
                        else nn.Identity(),
                    ]
                )
                channels = out_ch
                self.down_blocks.append(block)
            if level < levels - 1:
                self.downsamplers.append(Downsample3D(channels))
            else:
                self.downsamplers.append(nn.Identity())

        # ---- middle ----
        deep = self.level_channels[-1]
        self.middle_res = ResBlock3D(deep, deep, time_dim, groups)
        self.middle_attn = SpatialTransformer(deep, num_heads, context_dim, groups, dropout)
        self.middle_temp = TemporalAttention(deep, num_heads, groups)

        # ---- up path ----
        # The up path mirrors the down path: at each level the incoming
        # features (from the deeper level) are concatenated with that level's
        # skip, then the level's blocks run.
        self.up_blocks = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        for level in reversed(range(levels)):
            skip_ch = self.level_channels[level]
            prev_ch = self.level_channels[level + 1] if level < levels - 1 else skip_ch
            in_ch = prev_ch + skip_ch
            for i in range(num_res_blocks):
                block = nn.ModuleList(
                    [
                        ResBlock3D(in_ch if i == 0 else skip_ch, skip_ch, time_dim, groups),
                        SpatialTransformer(skip_ch, num_heads, context_dim, groups, dropout)
                        if level in attention_levels
                        else nn.Identity(),
                        TemporalAttention(skip_ch, num_heads, groups)
                        if level in attention_levels
                        else nn.Identity(),
                    ]
                )
                self.up_blocks.append(block)
            if level > 0:
                self.upsamplers.append(Upsample3D(skip_ch))
            else:
                self.upsamplers.append(nn.Identity())

        self.norm_out = group_norm(self.level_channels[0], groups)
        self.conv_out = nn.Conv3d(self.level_channels[0], out_channels, 3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        temb = self.time_proj(timestep_embedding(timesteps, self.model_channels))
        pooled = None
        if context is not None:
            # Mean-pooled prompt summary added to the timestep embedding.
            # Padding tokens are zero, so they are excluded from the mean.
            pooled = pool_context(context)
            temb = temb + self.text_proj(pooled)

        h = self.conv_in(x)
        if pooled is not None:
            h = h + self.text_in(pooled)[:, :, None, None, None]
        skips: list[torch.Tensor] = []

        block_index = 0
        for level in range(len(self.channel_multipliers)):
            for _ in range(self.num_res_blocks):
                res, spatial, temporal = self.down_blocks[block_index]
                block_index += 1
                h = res(h, temb)
                if not isinstance(spatial, nn.Identity):
                    h = spatial(h, context)
                if not isinstance(temporal, nn.Identity):
                    h = temporal(h)
            # Store the skip before downsampling.
            skips.append(h)
            h = self.downsamplers[level](h)

        h = self.middle_res(h, temb)
        h = self.middle_attn(h, context)
        h = self.middle_temp(h)

        block_index = 0
        levels = len(self.channel_multipliers)
        for level in reversed(range(levels)):
            skip = skips.pop()
            for i in range(self.num_res_blocks):
                res, spatial, temporal = self.up_blocks[block_index]
                block_index += 1
                if i == 0:
                    h = torch.cat([h, skip], dim=1)
                h = res(h, temb)
                if not isinstance(spatial, nn.Identity):
                    h = spatial(h, context)
                if not isinstance(temporal, nn.Identity):
                    h = temporal(h)
            h = self.upsamplers[levels - 1 - level](h)

        return self.conv_out(F.silu(self.norm_out(h)))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
