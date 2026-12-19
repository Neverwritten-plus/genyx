"""GENYX — a text-conditioned video diffusion model, trained from scratch.

The package is split into:
  genyx.config      — model/training configs with CPU and GPU presets
  genyx.data        — video dataset acquisition and clip sampling
  genyx.models      — VAE, UNet3D, text encoder
  genyx.diffusion   — noise schedule, losses, samplers
"""

__version__ = "0.1.0"
