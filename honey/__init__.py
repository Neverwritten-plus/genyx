"""HONEY — a text-conditioned video diffusion model, trained from scratch.

The package is split into:
  honey.config      — model/training configs with CPU and GPU presets
  honey.data        — video dataset acquisition and clip sampling
  honey.models      — VAE, UNet3D, text encoder
  honey.diffusion   — noise schedule, losses, samplers
"""

__version__ = "0.1.0"
