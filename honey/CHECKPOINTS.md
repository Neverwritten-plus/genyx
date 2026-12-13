# HONEY Core checkpoints

The checkpoints are gitignored — they are large and they are reproducible from
the training scripts. This file records what exists, where it came from, and
what to do if one is lost.

| file | stage | step | status |
|---|---|---|---|
| `honey/checkpoints/preserved/vae_core_step800.pt` | VAE | 800 | good — the decoder the web app serves |
| `honey/checkpoints/preserved/diffusion_core_step3500.pt` | diffusion U-Net | 3500 | good — the text-conditioned model |
| `honey/checkpoints/vae_last.pt` | VAE | 800 | copy of the preserved decoder |
| `honey/checkpoints/cpu_base/diffusion_last.pt` | diffusion U-Net | 3500 | copy of the preserved U-Net |
| `honey/checkpoints/vae_q/vae_train.jsonl` | VAE | 3000 | training curve of a later run whose weights were lost |

## What was lost, and why

A longer VAE run reached step 3000 with a reconstruction MAE of 21.9 (against
36.6 for the preserved decoder) and then **the disk filled up**. The
checkpoint write failed half way through and left a zero-byte file, which
destroyed the step-2500 checkpoint that was there before.

Two things were changed because of it:

1. **Checkpoints are written atomically.** `save_checkpoint` writes to a
   temporary file in the same directory and renames it into place, so an
   interrupted or failing write can never replace a good checkpoint with a
   truncated one.
2. **There is a disk guard.** Before writing, the trainer checks the free
   space and refuses to write rather than filling the disk, and it says how
   much room is left.

## Keeping the machine healthy

A CPU training run on a two-core box competes with the development server
and with anything GPU-related that needs the CPU. Both trainers therefore
accept a wall-clock budget:

```bash
python3 -m honey.train_vae --preset cpu_base --steps 8000 --max-seconds 3600
```

The run stops cleanly at the budget, saving a checkpoint on the way out.
`--max-seconds 0` means no limit.

## Restoring

```bash
cp honey/checkpoints/preserved/vae_core_step800.pt honey/checkpoints/vae_last.pt
cp honey/checkpoints/preserved/diffusion_core_step3500.pt honey/checkpoints/cpu_base/diffusion_last.pt
```

The web app reads `honey/checkpoints/vae_last.pt` and
`honey/checkpoints/cpu_base/diffusion_last.pt`; `honey.runner` reports which
files it resolved.
