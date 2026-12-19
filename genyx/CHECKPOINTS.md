# GENYX Core checkpoints

The checkpoints are gitignored — they are large and they are reproducible from
the training scripts. This file records where the trainers write them, where
the web app looks for them, and what to do if one is lost.

## Where the trainers write

Both trainers write into a single flat directory, `genyx/checkpoints/`, and
both name their output after the stage:

| file | stage | written by |
|---|---|---|
| `genyx/checkpoints/vae_last.pt` | VAE autoencoder | `genyx.train_vae` |
| `genyx/checkpoints/diffusion_last.pt` | diffusion U-Net | `genyx.train_diffusion` |
| `genyx/checkpoints/vae_train.jsonl` | VAE training curve | `genyx.train_vae` |
| `genyx/checkpoints/diffusion_train.jsonl` | diffusion training curve | `genyx.train_diffusion` |

The curve files are one JSON object per logged step. They hold the step, the
loss and the elapsed seconds, and `genyx.runner.training_progress()` reads the
last line of each to report how far a run has got. A curve file touched within
the last two minutes means the stage is still running.

## Where the web app looks

`genyx.runner` resolves the paths when it is asked for them, not when the
module is imported, because the root of the repository is not known until then
in some setups:

- the autoencoder is `genyx/checkpoints/vae_last.pt`;
- the U-Net is looked for in `genyx/checkpoints/cpu_base/diffusion_last.pt`
  first and `genyx/checkpoints/diffusion_last.pt` second, and the second is
  the one the trainers write.

`genyx.runner.status()` reports which files it resolved, so the studio can say
what it found instead of guessing.

## Writing a checkpoint

Checkpoints are written atomically: `save_checkpoint` writes to a temporary
file in the same directory and renames it into place, so an interrupted or
failing write can never replace a good checkpoint with a truncated one.

There is also a disk guard. Before writing, the trainer checks the free space
and refuses to write rather than filling the disk, and it says how much room
is left.

## What the numbers mean

Two numbers are printed while the diffusion model trains, and they answer
different questions.

- **text gap** — the loss difference between the caption a clip was given and
  a caption that describes a different action. It grows while the text tower
  learns to tell the classes apart.
- **retrieval top-1** — how often the model picks the right caption out of a
  set of held-out candidates. The chance level is printed next to it.

Both are measured on a **held-out** set: `genyx.config` sets
`data.val_fraction` (5% of the videos) and `train.eval_count` (32 clips).
The split is made by video rather than by clip, because the clips of one
video are near-duplicates — a split that cuts between them lets the model meet
a validation clip it has already memorised, and the score then measures
memorisation instead of generalisation. The seed is fixed, so every run holds
out the same videos and two runs can be compared.

An earlier run reported 3 of 10 correct on videos it had trained on. That
number was memorisation, not skill; the held-out number is the one that
counts, and it is lower.

## Keeping the machine healthy

A CPU training run on a two-core box competes with the development server
and with anything GPU-related that needs the CPU. Both trainers therefore
accept a wall-clock budget:

```bash
python3 -m genyx.train_vae --preset cpu_base --steps 8000 --max-seconds 3600
python3 -m genyx.train_diffusion --preset cpu_base --max-seconds 3600 \
    --vae genyx/checkpoints/vae_last.pt
```

The run stops cleanly at the budget, saving a checkpoint on the way out.
`--max-seconds 0` means no limit.

The stages cannot overlap: the diffusion model is trained on the latents the
autoencoder produces, so it has to wait for the autoencoder that will produce
them. Run the autoencoder first, then the diffusion model.

## Restoring

If a checkpoint is lost, retrain the stage rather than hunting for a copy:

```bash
python3 -m genyx.train_vae --preset cpu_base --steps 3000 \
    --config /tmp/honey_vae.json --max-seconds 5400
python3 -m genyx.train_diffusion --preset cpu_base --steps 4000 \
    --config /tmp/honey_diff.json --vae genyx/checkpoints/vae_last.pt \
    --max-seconds 7000
```

`genyx/CHECKPOINTS.md` used to list a `preserved/` directory of older
checkpoints. Those files are gone from the disk and from the history, so the
document no longer refers to them.
