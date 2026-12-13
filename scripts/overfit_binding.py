"""Can the U-Net bind text to content at all?

The text gap is flat and the caption-retrieval accuracy is at chance. Two
explanations fit that evidence equally well:

  * the architecture cannot bind a caption to a clip, or
  * the corpus is too small and the training too short to learn the binding.

This script tells them apart. It takes a handful of clips with *different*
captions and trains the U-Net on nothing else until it fits those clips. A
model that can bind text has to drive the retrieval accuracy to the top; one
that cannot stays at chance no matter how long it trains.

Run it on a handful of classes:

    python -m scripts.overfit_binding --config /tmp/honey_diff2.json --steps 400
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from honey.config import Config  # noqa: E402
from honey.diffusion.schedule import GaussianDiffusion  # noqa: E402
from honey.evaluate import caption_retrieval  # noqa: E402
from honey.models.text_encoder import TextEncoder  # noqa: E402
from honey.train_diffusion import build_dataset, build_models  # noqa: E402
from honey.train_utils import load_checkpoint, seed_everything  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Overfit the text binding")
    parser.add_argument("--config", default="/tmp/honey_diff2.json")
    parser.add_argument("--unet", default="honey/checkpoints/diffusion_last.pt", help="empty string starts from random weights")
    parser.add_argument("--classes", type=int, default=4)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    seed_everything(args.seed)
    cfg = Config.load(args.config)
    device = torch.device("cpu")

    vae, unet = build_models(cfg, device)
    if args.unet and Path(args.unet).exists():
        step = load_checkpoint(args.unet, unet)
        print(f"[honey] started from checkpoint at step {step}")
    else:
        print("[honey] starting from random weights")

    text_encoder = TextEncoder(
        model_dir=cfg.text_encoder_dir, model_name=cfg.text_encoder, device=device
    )
    diffusion = GaussianDiffusion(
        timesteps=cfg.diffusion.timesteps, schedule=cfg.diffusion.schedule
    ).to(device)
    dataset = build_dataset(cfg, synthetic=False)

    # One clip per class, with a different class for each.
    picked: list[int] = []
    seen: set[str] = set()
    for index, (path, _) in enumerate(dataset.samples):
        from honey.data.captions import action_name

        key = action_name(path)
        if key in seen:
            continue
        seen.add(key)
        picked.append(index)
        if len(picked) == args.classes:
            break

    items = [dataset[i] for i in picked]
    captions = [dataset.samples[i][1] for i in picked]
    print(f"[honey] overfitting {len(items)} clips:")
    for caption in captions:
        print(f"    {caption}")

    video = torch.stack([item["video"] for item in items])
    with torch.no_grad():
        latents = vae.encode(video)

    context = text_encoder.encode_to_device(captions, device)
    optimiser = torch.optim.AdamW(unet.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)

    unet.train()
    for step in range(1, args.steps + 1):
        t = torch.randint(0, diffusion.timesteps, (len(items),), generator=generator)
        noise = torch.randn(latents.shape, generator=generator)
        noisy = diffusion.q_sample(latents, t, noise)
        prediction = unet(noisy, t, context)
        loss = torch.nn.functional.mse_loss(prediction, noise)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        optimiser.step()
        if step % 50 == 0 or step == 1:
            print(f"[honey] step {step}/{args.steps} loss={loss.item():.5f}", flush=True)

    unet.eval()
    with torch.no_grad():
        result = caption_retrieval(
            unet,
            vae,
            text_encoder,
            diffusion,
            dataset,
            device,
            count=len(items),
            timestep=150,
            seed=args.seed,
        )
    print(
        f"[honey] retrieval top1={result['top1']}/{result['clips']} "
        f"(chance {result['chance']:.2f}) mean_rank={result['mean_rank']:.2f}"
    )


if __name__ == "__main__":
    main()
