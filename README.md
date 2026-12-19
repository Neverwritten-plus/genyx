# GENYX

**Intelligence That Creates.**

GENYX is an open-weight AI video studio: a browser-based timeline editor, and
two video generation models that run on hardware you control.

| | |
|---|---|
| **GENYX Studio** | the editor — timeline, media, text, audio, effects, filters, captions, lip sync, export |
| **GENYX Core** | our own text-to-video model: a video VAE and a 3D U-Net trained from scratch on UCF-101, running on CPU |
| **GENYX Vision** | a LoRA adapter over an open-weight video foundation (Wan 2.1 T2V-1.3B), running on a free Colab or Kaggle GPU |

No cloud account is required. No upload is required. The editor runs in the
browser; the models run on your machine or on a GPU session you start
yourself.

## Layout

```
genyx/          the from-scratch model: VAE, diffusion, data, training, evaluation
genyx_vision/   the open-weight foundation engine: registry, LoRA, workers, benchmarks
honey/          legacy alias package — `import honey` still works
honey_vision/   legacy alias package — `import honey_vision` still works
public/         brand assets and the web app's static files
src/            the Next.js app: Studio, the landing page, the API routes
```

The two `honey*` directories exist only for backward compatibility. They are
thin aliases in front of `genyx/` and `genyx_vision/`; see
[`MIGRATION.md`](MIGRATION.md).

## Repository

The repository was renamed from `Neverwritten-plus/honey` to
`Neverwritten-plus/genyx`, on GitHub and in every remote.

```bash
git clone https://github.com/Neverwritten-plus/genyx.git
```

The legacy slug still resolves — GitHub keeps a redirect from
`Neverwritten-plus/honey` to the current name — so old clone URLs, CI configs
and saved notebook cells continue to work. If you cloned before the rename,
point the remote at the current name:

```bash
scripts/sync_remote.sh          # updates origin if the new slug is live
scripts/sync_remote.sh --check  # reports which slug answers, changes nothing
```

The script is safe to run repeatedly and never deletes a remote or rewrites
history.

## Quick start

```bash
bun install
bun run dev          # the app on http://localhost:4000
bun run typecheck    # the type checker
```

The Python side needs Python 3.11 with PyTorch. The model packages can be
imported either way:

```bash
cd honey
python3 -m genyx.runner status
python3 -m genyx.sample --prompt "a bouncing ball" --steps 50 --guidance 3.0
python3 -m honey.sample --prompt "a bouncing ball"   # the old name still works
```

## Documentation

| document | what it covers |
|---|---|
| [`BENCHMARK.md`](BENCHMARK.md) | what the two models actually do, measured, with the commands to reproduce it |
| [`MIGRATION.md`](MIGRATION.md) | what changed in the HONEY → GENYX rename, and what deliberately did not |
| [`DESIGN_SYSTEM.md`](DESIGN_SYSTEM.md) | the brand: palette, tokens, motion, accessibility |
| [`genyx/README.md`](genyx/README.md) | the from-scratch model in detail |
| [`genyx_vision/README.md`](genyx_vision/README.md) | the foundation engine in detail |
| [`genyx/CHECKPOINTS.md`](genyx/CHECKPOINTS.md) | the checkpoints on disk and how they were made |

## The honest state of the models

GENYX Core generates at 64×64 and the studio upscales that to 256×256. It
reads its caption — on **independent test footage**, the step-60k checkpoint
scores 0.427 against a chance of 0.100, with a 95% interval of
[0.207, 0.647] that excludes chance — but the decoded output does not yet
carry the detail a caption asks for. The model runs at 96×96 and 128×128
without failing, though it was trained at 64×64. [`BENCHMARK.md`](BENCHMARK.md)
has the numbers, the limitations, and what to do about them.

GENYX Vision's LoRA has not yet been compared against its own base model,
because the training kernel is still waiting for a GPU slot. No claim is made
that it improves on the base model until that comparison exists.

## The measurements

| command | what it answers |
|---|---|
| `python3 -m genyx.caption_eval --unet genyx/checkpoints/diffusion_last.pt --data genyx/data/extracted/UCF101_subset/test --count 10 --timesteps 25,50,75,100,150 --seeds 0,1,2 --baseline untrained` | does the checkpoint read its caption on footage it has never seen, with a confidence interval that accounts for the repeated trials |
| `python3 -m genyx.quality_sweep --resolutions 64,96,128 --steps 8 --guidance 2.0` | what happens above the trained resolution, and what the VAE's own ceiling is |
| `python3 -m genyx.quality_sweep --mitigations --steps 8 --guidance 2.0 --smooth 0.25,0.5,0.75` | which flicker mitigation is worth its cost |
| `python3 -m genyx.compare_checkpoints --checkpoints step60k=genyx/checkpoints/diffusion_last.pt --prompt-set full --prompt-count 32 --seeds 0,1,2` | which checkpoint is better, on identical prompts and seeds |
