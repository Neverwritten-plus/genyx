"""Diffusion schedule, forward process and samplers for GENYX."""

from __future__ import annotations

import math

import torch


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Nichol & Dhariwal cosine schedule — noticeably better than linear."""

    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((t / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999).to(torch.float32)


def linear_beta_schedule(
    timesteps: int, beta_start: float = 0.00085, beta_end: float = 0.012
) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)


def build_schedule(name: str, timesteps: int) -> torch.Tensor:
    if name == "cosine":
        return cosine_beta_schedule(timesteps)
    if name == "linear":
        return linear_beta_schedule(timesteps)
    raise ValueError(f"unknown schedule {name!r}")


class GaussianDiffusion:
    """Forward and reverse processes for epsilon-prediction diffusion."""

    def __init__(self, timesteps: int = 1000, schedule: str = "cosine"):
        self.timesteps = timesteps
        betas = build_schedule(schedule, timesteps)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat(
            [torch.ones(1), self.alphas_cumprod[:-1]]
        )
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)

    def to(self, device: torch.device | str) -> "GaussianDiffusion":
        for name in (
            "betas",
            "alphas",
            "alphas_cumprod",
            "alphas_cumprod_prev",
            "sqrt_alphas_cumprod",
            "sqrt_one_minus_alphas_cumprod",
            "sqrt_recip_alphas_cumprod",
            "sqrt_recipm1_alphas_cumprod",
        ):
            setattr(self, name, getattr(self, name).to(device))
        return self

    @staticmethod
    def _view(v: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        return v.view(-1, *([1] * (like.dim() - 1)))

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample x_t from x_0 with the closed-form forward process."""

        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_ac = self._view(self.sqrt_alphas_cumprod[t], x_start)
        sqrt_1m_ac = self._view(self.sqrt_one_minus_alphas_cumprod[t], x_start)
        return sqrt_ac * x_start + sqrt_1m_ac * noise

    def predict_x0_from_eps(
        self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor
    ) -> torch.Tensor:
        sqrt_recip = self._view(self.sqrt_recip_alphas_cumprod[t], x_t)
        sqrt_recipm1 = self._view(self.sqrt_recipm1_alphas_cumprod[t], x_t)
        return sqrt_recip * x_t - sqrt_recipm1 * eps

    def predict_eps_from_x0(
        self, x_t: torch.Tensor, t: torch.Tensor, x0: torch.Tensor
    ) -> torch.Tensor:
        sqrt_ac = self._view(self.sqrt_alphas_cumprod[t], x_t)
        sqrt_1m_ac = self._view(self.sqrt_one_minus_alphas_cumprod[t], x_t)
        return (x_t - sqrt_ac * x0) / sqrt_1m_ac

    @torch.no_grad()
    def ddim_sample(
        self,
        model,
        shape: tuple[int, ...],
        device: torch.device,
        context: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
        steps: int | None = None,
        eta: float = 0.0,
        progress: bool = False,
        callback=None,
        uncond_context: torch.Tensor | None = None,
        init_latents: torch.Tensor | None = None,
        strength: float = 1.0,
    ) -> torch.Tensor:
        """DDIM sampler with classifier-free guidance.

        With `init_latents`, the sampler starts from that latent instead of
        pure noise: it is noised forward to `strength` of the schedule and
        denoised from there. That is the image-to-video path — the clip
        begins as the given frame and the prompt moves it — and `strength`
        is how much of the frame is allowed to change (0 keeps it, 1
        ignores it).
        """

        total = self.timesteps
        steps = steps or total
        times = torch.linspace(total - 1, 0, steps).long().to(device)

        if init_latents is not None:
            if tuple(init_latents.shape) != tuple(shape):
                raise ValueError(
                    f"init_latents has shape {tuple(init_latents.shape)}, "
                    f"expected {tuple(shape)}"
                )
            strength = min(max(float(strength), 0.0), 1.0)
            t_start = int(round(strength * (total - 1)))
            times = times[times <= t_start]
            if times.numel() < 2:
                times = torch.tensor([t_start, 0], dtype=torch.long, device=device)
            x = self.q_sample(init_latents, times[0].repeat(shape[0]))
        else:
            x = torch.randn(shape, device=device)

        iterator = range(len(times) - 1)
        if progress:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, desc="sampling")

        for i in iterator:
            t = times[i]
            t_batch = t.repeat(shape[0])
            eps = self._model_eps(model, x, t_batch, context, guidance_scale, uncond_context)
            x0 = self.predict_x0_from_eps(x, t_batch, eps).clamp(-4, 4)

            t_prev = times[i + 1]
            a_t = self.alphas_cumprod[t]
            # A transition to t=0 is the final denoise: the result is x0.
            a_prev = (
                torch.ones_like(a_t)
                if t_prev == 0
                else self.alphas_cumprod[t_prev]
            )

            sigma = eta * ((1 - a_prev) / (1 - a_t)).sqrt() * (1 - a_t / a_prev).sqrt()
            dir_xt = (1 - a_prev - sigma**2).clamp(min=0).sqrt() * eps
            x = a_prev.sqrt() * x0 + dir_xt
            if eta > 0:
                x = x + sigma * torch.randn_like(x)

            if callback is not None:
                callback(i, len(times) - 1, x)

        return x

    def _model_eps(
        self,
        model,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor | None,
        guidance_scale: float,
        uncond_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if context is None or guidance_scale <= 1.0:
            return model(x, t, context)

        if uncond_context is None:
            uncond = torch.zeros_like(context)
        else:
            uncond = uncond_context.expand_as(context)
        cond_eps = model(x, t, context)
        uncond_eps = model(x, t, uncond)
        return uncond_eps + guidance_scale * (cond_eps - uncond_eps)
