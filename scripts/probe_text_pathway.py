"""Probe whether the trained U-Net's text pathway actually changes its output.

A text gap of zero has two possible causes: the captions carry no signal, or
the network ignores the text it is given. This script separates them by
holding the latents and the timestep fixed and swapping the caption.
"""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genyx.config import Config  # noqa: E402
from genyx.models.text_encoder import TextEncoder  # noqa: E402
from genyx.train_diffusion import build_models  # noqa: E402
from genyx.train_utils import load_checkpoint  # noqa: E402

cfg = Config.load("/tmp/genyx_diff2.json")
device = torch.device("cpu")

vae, unet = build_models(cfg, device)
step = load_checkpoint("genyx/checkpoints/diffusion_last.pt", unet)
print(f"checkpoint step {step}")

te = TextEncoder(
    model_dir=cfg.text_encoder_dir,
    model_name=cfg.text_encoder,
    device="cpu",
)

prompts = [
    "Basketball dunk",
    "Apply eye makeup",
    "Archery",
    "Baby crawling",
    "Bench press",
]
ctx = te.encode_to_device(prompts, device)
print("context", tuple(ctx.shape), "summary norm", ctx[:, 0].norm(dim=1).tolist())

s = ctx[:, 0]
s = s / s.norm(dim=1, keepdim=True)
print("summary cosine matrix:")
print((s @ s.T).numpy().round(3))

torch.manual_seed(0)
x = torch.randn(1, cfg.vae.latent_channels, 8, 16, 16)
t = torch.tensor([500])

with torch.no_grad():
    outs = [unet(x, t, ctx[i : i + 1]) for i in range(len(prompts))]
    stack = torch.stack(outs)
    base = stack[0]
    print("\nrelative output change vs caption 0:")
    for i, p in enumerate(prompts):
        d = ((stack[i] - base).norm() / base.norm()).item()
        print(f"  {p:22s} rel_diff={d:.6f}")

    o_null = unet(x, t, None)
    print(
        "rel_diff(no context vs caption 0) =",
        ((o_null - base).norm() / base.norm()).item(),
    )

ctx_grad = ctx[0:1].clone().requires_grad_(True)
o = unet(x, t, ctx_grad)
o.square().mean().backward()
print("grad norm on summary:", ctx_grad.grad[0, 0].norm().item())
print("grad norm on tokens:", ctx_grad.grad[0, 1:].norm().item())
