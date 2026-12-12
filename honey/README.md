# HONEY

HONEY is a text-to-video diffusion model built from scratch in this repository.
There are no third-party video APIs: the VAE, the U-Net, the diffusion schedule
and the samplers are all implemented here, and the only pretrained component is
the frozen CLIP text tower that turns a prompt into an embedding.

The model trains on CPU today and is configured so that moving to a GPU is a
change of preset, not a change of code.

## Architecture

Two stages, trained in order.

**Stage 1 — video VAE** (`honey/models/vae.py`)

A fully convolutional 3D autoencoder. Frames enter as `(B, 3, T, H, W)` and are
compressed to a latent grid `(B, 4, T/2, H/4, W/4)` on the CPU preset. Spatial
downsampling happens through stride-`(1, 2, 2)` convolutions, temporal
downsampling through a stride-`(2, 1, 1)` convolution. The objective is L1 plus
a gradient-L1 term over three axes, which keeps sharpness without pulling in a
perceptual network.

**Stage 2 — latent video diffusion** (`honey/models/unet3d.py`)

A 3D U-Net over the latent grid, conditioned on the diffusion timestep and the
CLIP text embedding:

- FiLM-style timestep conditioning on every residual block.
- Spatial self-attention per frame, over pixels.
- Temporal self-attention across frames, per pixel, optionally windowed so cost
  stays bounded on long clips.
- Cross-attention to the text tokens at every resolution level.
- A direct prompt-to-timestep path: the mean-pooled CLIP embedding is
  projected and added to the timestep embedding, so the caption modulates
  every FiLM scale and shift as well as the attention.
- Classifier-free guidance: text embeddings are replaced by the empty-prompt
  embedding for a random fraction of training steps, so the model learns an
  unconditional branch that guidance can be applied against.

Two details matter more than they look:

- The cross-attention output projection is **zero-initialised**, so the text
  pathway starts switched off. Otherwise the model settles on the much easier
  unconditional solution and never learns to read the prompt.
- The text pathway gets a **larger learning rate** than the rest of the
  network (`TrainConfig.text_lr_multiplier`). The unconditional fit is
  genuinely easier, and without the extra pressure the optimiser keeps
  choosing it.

CLIP padding positions are zeroed out before the embeddings reach the model,
otherwise cross-attention treats the 77-token padding as real tokens.

The diffusion process itself (`honey/diffusion/schedule.py`) uses the cosine
schedule, epsilon prediction, and a DDIM sampler with classifier-free guidance.

## Layout

```
honey/
  config.py            dataclass configs + the cpu_tiny / gpu_base presets
  models/
    vae.py             stage-1 video autoencoder
    unet3d.py          stage-2 text-conditioned 3D U-Net
    text_encoder.py    frozen CLIP text tower with an embedding cache
  diffusion/
    schedule.py        noise schedule, forward process, DDIM sampler
  data/
    dataset.py         video clip dataset + a synthetic dataset for smoke runs
  media.py             PyAV video encoding (no system ffmpeg needed)
  train_vae.py         stage-1 training
  train_diffusion.py   stage-2 training
  sample.py            text -> video sampling CLI
  evaluate.py          measures how much the model actually uses the prompt
  runner.py            CLI the Next.js route talks to (status + sample)
```

## Setup

```bash
python3 -m pip install --break-system-packages \
    "torch==2.5.1+cpu" "numpy<2" av "transformers==4.46.3" safetensors einops tqdm pillow
```

The CLIP text encoder weights are expected in `honey/models/clip-vit-base-patch32`
(the loader falls back to downloading `openai/clip-vit-base-patch32` if absent).

### Data

Training uses UCF-101. The full corpus (13,320 clips across 101 action
classes) is not committed; download and extract it with:

```bash
curl -L -o honey/data/UCF-101.zip \
  https://huggingface.co/datasets/quchenyuan/UCF101-ZIP/resolve/main/UCF-101.zip
python3 -c "
import zipfile
zipfile.ZipFile('honey/data/UCF-101.zip').extractall('honey/data/extracted')"
rm honey/data/UCF-101.zip
```

A 400-video subset is also available for quick runs, and downloads much
faster:

```bash
curl -L -o honey/data/UCF101_subset.tar.gz \
  https://huggingface.co/datasets/sayakpaul/ucf101-subset/resolve/main/UCF101_subset.tar.gz
tar xf honey/data/UCF101_subset.tar.gz -C honey/data/extracted
```

Note the `.gz` extension is misleading — the archive is a plain tar.

Corpus size matters more than anything else here. A model trained on 400
videos memorises them: it reaches a low loss, produces plausible-looking
output, and ignores the prompt entirely. The same architecture trained on the
full corpus has to read the caption to make progress.

## Training

```bash
# stage 1: the autoencoder
python3 -m honey.train_vae --preset cpu_base

# stage 2: the diffusion model, using the frozen stage-1 encoder
python3 -m honey.train_diffusion --preset cpu_base --vae honey/checkpoints/vae_last.pt
```

Add `--synthetic` to either command for a dependency-free smoke run that uses
procedurally generated clips instead of the dataset.

Both scripts log to `honey/checkpoints/*_train.jsonl` and checkpoint to
`honey/checkpoints/*_last.pt`. `--resume <path>` continues an interrupted run.

### Presets

| | `cpu_tiny` | `cpu_base` | `gpu_base` |
|---|---|---|---|
| Corpus | 400 clips | 13,320 clips | whatever you point it at |
| Resolution | 64x64 | 64x64 | 256x256 |
| Frames | 8 | 8 | 16 |
| U-Net channels | 48 | 64 | 320 |
| Attention levels | 1 | 0, 1 | 1, 2, 3 |
| Diffusion steps | 200 | 200 | 1000 |
| Batch size | 2 | 4 | 2 |
| Mixed precision | off | off | on |

`cpu_tiny` is sized for quick smoke runs. `cpu_base` is the real training
configuration on this machine. `gpu_base` is the shape to train when a GPU is
available; the code paths are identical apart from device placement and
mixed precision.

## Evaluating

```bash
python3 -m honey.evaluate --preset cpu_base --unet honey/checkpoints/cpu_base/diffusion_last.pt
```

A diffusion model can reach a low loss while ignoring the prompt completely.
This script reports the noise-prediction loss against the *correct* caption, a
*mismatched* caption and an *empty* caption: only a model that reads the
prompt scores strictly better on the correct one. It also writes a contact
sheet per prompt so the result can be inspected by eye.

## Sampling

```bash
python3 -m honey.sample --prompt "a bouncing ball" --steps 50 --guidance 3.0
```

The result is written to `honey/samples/output.mp4` (H.264 via the bundled
PyAV ffmpeg).

## Presets

See the preset table above — `cpu_tiny`, `cpu_base` and `gpu_base`.

## Web app

The Next.js app exposes HONEY on the "HONEY model" tab of `/`. Both routes
talk to the Python side through `python3 -m honey.runner`, which owns the
checkpoint paths:

```
GET  /api/honey/status   -> {"ready": true, "vaeCheckpoint": true, ...}
POST /api/honey          -> { prompt, steps, guidance, seed } -> video/mp4
```

The browser studio tab remains the instant path and needs none of this.

## Measured on this machine

2 CPU cores, 3 GB RAM, no GPU, PyTorch 2.5.1 CPU.

| | result |
|---|---|
| VAE | 1.11M parameters, 800 steps in 16 min, loss 0.85 -> 0.37 |
| U-Net | 4.95M parameters, 2500 steps in 17 min, loss 0.59 -> 0.19 |
| Sampling | ~9 DDIM steps/s, a 30-step 8-frame clip in ~7 s end to end |

The trained autoencoder reconstructs real UCF101 frames with recognisable
structure — a face, a hand, the background — but heavily smoothed. That is
what 1.1M parameters and 800 steps buys on a CPU.

## What to expect

HONEY is a small model trained on a small dataset. On this CPU-scale setup the
output is a low-resolution, blurry, roughly-coloured clip that moves — not
photoreal footage. Realism in this architecture comes from scale: a larger
U-Net, a much larger and more diverse video corpus, far longer training, and a
perceptual decoder loss. The pipeline here is built so that swapping in those
things is configuration and data, not a rewrite.

## Tests

```bash
python3 -m unittest discover -s honey/tests -t .
```

The suite checks the contracts the pipeline depends on — tensor shapes,
U-Net channel bookkeeping, the diffusion algebra in both directions, caption
parsing and video encoding — rather than training quality.
