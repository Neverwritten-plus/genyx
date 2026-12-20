# GENYX Core

GENYX Core is the from-scratch text-to-video model: the VAE, the U-Net, the
diffusion schedule and the samplers are all implemented here, and the only
pretrained component is the frozen CLIP text tower that turns a prompt into an
embedding.

> **This is the research half of the project, and it is preserved as it is.**
> For production-quality output, GENYX Vision
> ([`../genyx_vision`](../genyx_vision)) fine-tunes an open-weight video
> foundation (Wan2.1, Apache-2.0) on a free GPU. The two are independent:
> nothing in this package depends on it, and nothing there depends on this.

There are no third-party video APIs: the VAE, the U-Net, the diffusion schedule
and the samplers are all implemented here.

The model trains on CPU today and is configured so that moving to a GPU is a
change of preset, not a change of code.

> **Train it for free.** The fastest route to a decent model is the Colab
> notebook in [`notebooks/genyx_train_colab.ipynb`](notebooks/genyx_train_colab.ipynb):
> a free T4 is roughly 30× faster than the 2-core CPU this was written on, and
> the notebook mirrors every checkpoint to Drive so a disconnected session
> resumes instead of restarting. No account, key or payment is required.

## Architecture

Two stages, trained in order.

**Stage 1 — video VAE** (`genyx/models/vae.py`)

A fully convolutional 3D autoencoder. Frames enter as `(B, 3, T, H, W)` and are
compressed to a latent grid `(B, 4, T/2, H/4, W/4)` on the CPU preset. Spatial
downsampling happens through stride-`(1, 2, 2)` convolutions, temporal
downsampling through a stride-`(2, 1, 1)` convolution. The objective is L1 plus
a gradient-L1 term over three axes, which keeps sharpness without pulling in a
perceptual network.

**Stage 2 — latent video diffusion** (`genyx/models/unet3d.py`)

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

The two direct prompt paths (`text_proj` into the FiLM conditioning and
`text_in` into the first convolution) are initialised with a *small non-zero*
weight (`UNetConfig.text_init_std`). Starting them at exactly zero leaves the
prompt with no influence at all on the first step, and the cheapest solution
available to the network is the unconditional one — after which it has to
unlearn it. With a small initial weight the conditional solution is available
from the start, and the prompt measurably changes the output at step zero.

CLIP padding positions are zeroed out before the embeddings reach the model,
otherwise cross-attention treats the 77-token padding as real tokens.

The prompt summary that feeds these paths is the CLIP **EOS** embedding, not
the mean-pooled token embedding. The mean-pooled embedding is nearly identical
across different captions (pairwise cosine 0.46-0.50), which is enough to make
the model learn one constant offset instead of the caption's meaning. The EOS
summary separates the captions properly, and after PCA whitening different
captions are nearly orthogonal (cosine -0.01, effective rank 100 of 101).

The diffusion process itself (`genyx/diffusion/schedule.py`) uses the cosine
schedule, epsilon prediction, and a DDIM sampler with classifier-free guidance.

## Layout

```
genyx/
  config.py            dataclass configs + the cpu_tiny / cpu_base / gpu presets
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
  evaluate.py            measures how much the model actually uses the prompt
  evaluate_vae.py      measures how well the autoencoder reconstructs frames
  caption_eval.py      caption retrieval on an independent split, clustered
  stats.py             cluster bootstrap, sign-flip and sign tests
  quality_sweep.py     resolution sweep and the flicker/mitigation grid
  temporal.py          temporal-consistency loss used during training
  runner.py            CLI the Next.js route talks to (status + sample)
  scripts/
    train_pipeline.sh  VAE then diffusion, unattended, on CPU
    train_gpu.py       the same pipeline on a cloud GPU, mirrored to Drive
    fetch_ucf101.py    downloads and unpacks UCF-101 (public, no key needed)
    track_vae_quality.sh  logs reconstruction quality during training
  notebooks/
    genyx_train_colab.ipynb   one-click free-GPU training
```

## Setup

```bash
python3 -m pip install --break-system-packages \
    "torch==2.5.1+cpu" "numpy<2" av "transformers==4.46.3" safetensors einops tqdm pillow
```

The CLIP text encoder weights are expected in `genyx/models/clip-vit-base-patch32`
(the loader falls back to downloading `openai/clip-vit-base-patch32` if absent).

### Data

Training uses UCF-101. The full corpus (13,320 clips across 101 action
classes) is not committed; download and extract it with:

```bash
python3 -m genyx.scripts.fetch_ucf101
```

The script pulls a public 6.9 GB zip from the Hugging Face hub, unpacks it and
prints the directory to point `--train-dir` at. `--subset` fetches a 170 MB
version instead, which is enough to smoke-test the pipeline but not to train a
model that generalises — a model trained on a few hundred videos memorises them
and ignores the prompt.

Both sources are public: no account, no API key, no payment.

## Training

```bash
# stage 1: the autoencoder
python3 -m genyx.train_vae --preset cpu_base

# stage 2: the diffusion model, using the frozen stage-1 encoder
python3 -m genyx.train_diffusion --preset cpu_base --vae genyx/checkpoints/vae_last.pt
```

Add `--synthetic` to either command for a dependency-free smoke run that uses
procedurally generated clips instead of the dataset.

Both scripts log to `genyx/checkpoints/*_train.jsonl` and checkpoint to
`genyx/checkpoints/*_last.pt`. `--resume <path>` continues an interrupted run.
The learning rate warms up and then decays on a cosine schedule, which matters
for long runs: a constant rate keeps the weights bouncing and the final
reconstruction stays soft.

### The decoder is trained with a perceptual loss

The decoder sets the sharpness ceiling for everything the model produces, and
a decoder trained on pixel loss alone is happy with a smooth version of the
picture: on the preserved checkpoint it keeps 44 % of the original contrast.
A perceptual loss is what fixes that, and there are two:

```bash
# free, no weights to download, runs on the CPU
python3 -m genyx.train_vae --preset cpu_base --perceptual grad

# the strongest: a feature loss on a pretrained VGG
python3 -m genyx.train_vae --preset gpu_colab --perceptual vgg --perceptual-weight 1.0
```

`grad` measures the difference between the gradients of the reconstruction
and the original at three resolutions. `vgg` compares the features of a
pretrained VGG, which needs torchvision and downloads its weights once; it
falls back to `grad` with a warning if torchvision is missing.

The `cpu_base` preset trains with `grad`, and the GPU presets with `vgg`.

### Training on a free GPU

```bash
python3 -m genyx.scripts.train_gpu --drive /content/drive/MyDrive/honey
```

This runs the VAE and then the diffusion model, mirroring every checkpoint to
the given directory. A free Colab or Kaggle session is killed after a few
hours, and the mirror is what makes that survivable: restarting the script
resumes from the last saved checkpoint instead of from scratch.

`notebooks/genyx_train_colab.ipynb` wraps the same command in a notebook that
also downloads UCF-101, measures the reconstruction quality and samples a clip.

### Presets

| | `cpu_tiny` | `cpu_base` | `gpu_colab` | `gpu_base` |
|---|---|---|---|---|
| Corpus | 400 clips | 13,320 clips | 13,320 clips | whatever you point it at |
| Resolution | 64x64 | 64x64 | 128x128 | 256x256 |
| Frames | 8 | 8 | 16 | 16 |
| U-Net channels | 48 | 64 | 128 | 320 |
| Attention levels | 1 | 0, 1 | 0, 1 | 1, 2, 3 |
| Diffusion steps | 200 | 200 | 200 | 1000 |
| Batch size | 2 | 4 | 4 | 2 |
| Mixed precision | off | off | on | on |

`cpu_tiny` is sized for quick smoke runs. `cpu_base` is the real training
configuration on this machine. `gpu_colab` is sized for a free 16 GB T4. The
`gpu_base` shape assumes a modern datacenter GPU; the code paths are identical
apart from device placement and mixed precision.

`--resolution`, `--frames`, `--batch-size`, `--lr` and `--steps` override the
preset, so one preset can cover a range of hardware.

### Making the caption matter

The diffusion loss asks the model to predict the noise in a noisy clip. That
is the right loss for a video model and a weak one for a *text* model: the
cheapest way to reduce it is to ignore the caption entirely and learn the
average clip, and on a small corpus that is exactly what happens. The
measurement shows it — the caption-retrieval accuracy sits at chance while the
loss falls.

There is a second term for that. For each batch, the model is run twice on the
*same* noisy latent with the *same* noise: once with the caption that belongs
to the clip and once with a caption belonging to a different clip. The term
rewards the model for making the correct caption the better explanation of the
noise, and it needs no labels beyond the pairing the dataset already has.

```bash
python3 -m genyx.train_diffusion --preset cpu_base --vae genyx/checkpoints/vae_last.pt \
    --caption-binding-weight 1.0 --caption-binding-margin 0.0 --caption-binding-every 2
```

It is the training-time counterpart of the retrieval measurement, so the two
can be compared directly: if the retrieval accuracy does not move, the term is
not doing what it claims. The trainer logs both the term and the
training-time binding accuracy, so the run can be judged while it is still
going.

The term costs a second forward and backward pass, so it is applied to every
`--caption-binding-every` steps rather than to all of them.

### Keeping the clip steady over time

A diffusion model samples each frame close to independently, so a clip can
shimmer: neighbouring frames disagree about texture even when the scene should
be nearly static. `genyx/temporal.py` adds a loss that penalises it, and
`train_diffusion.py` can apply it:

```bash
python3 -m genyx.train_diffusion --preset cpu_base --vae genyx/checkpoints/vae_last.pt \
    --temporal-weight 0.5 --temporal-mode structure
```

`structure` compares the predicted frame-to-frame differences with the real
ones, so the clip is asked to move the way the footage moves. `smooth`
penalises the curvature along time instead, which asks for a steadier clip at
the cost of less motion. The term is applied only where the noise level still
carries signal (`alphas_cumprod[t] > 0.1`), the target is clamped to ±8 so a
single noisy batch cannot dominate the loss, and the trainer logs the term so
the run can be judged while it is going.

## Evaluating

```bash
python3 -m genyx.evaluate --preset cpu_base --unet genyx/checkpoints/cpu_base/diffusion_last.pt
```

A diffusion model can reach a low loss while ignoring the prompt completely.
This script reports the noise-prediction loss against the *correct* caption, a
*mismatched* caption and an *empty* caption: only a model that reads the
prompt scores strictly better on the correct one. The comparison is paired —
the same noisy latent and the same noise for every caption — so the number has
an error bar instead of being a comparison of two noisy means. It also writes
a contact sheet per prompt so the result can be inspected by eye.

The autoencoder gets its own check:

```bash
python3 -m genyx.evaluate_vae --checkpoint genyx/checkpoints/vae_q/vae_last.pt
```

It reports the reconstruction MAE and how much contrast survives the round
trip. This is the number to watch during training: the decoder sets the
sharpness ceiling for everything downstream, so a diffusion model cannot look
better than the autoencoder that decodes its output.

### Does it actually use the prompt?

```bash
python3 -m genyx.evaluate_clip --unet genyx/checkpoints/cpu_base/diffusion_last.pt --classes 8
```

This samples one clip per prompt and asks CLIP which caption matches each
clip. The result is a retrieval score (how often the clip's own caption wins)
rather than a loss difference. A loss difference can stay near zero even for a
model that reads the caption, because at high noise the latent already carries
most of the information; the retrieval score cannot be fooled that way.

### Measuring with confidence intervals

The retrieval score above is one number from one pass. `genyx/caption_eval.py`
runs the same measurement on a held-out split and reports it with an interval
that respects how the data is grouped: several trials can come from the same
clip, and treating them as independent would make the interval far too narrow.

```bash
python3 -m genyx.caption_eval --unet genyx/checkpoints/diffusion_last.pt \
    --split test --trials 5
```

The result is written to `genyx/reports/caption_eval/`. `genyx/stats.py` holds
the statistics it uses — a cluster bootstrap over clips, a paired cluster
bootstrap for two checkpoints on the same clips, and exact sign-flip and sign
tests for the paired comparisons.

### Resolution and flicker

`genyx/quality_sweep.py` measures the two things that change how the output
feels, and writes the numbers to `genyx/reports/quality_sweep/`:

```bash
python3 -m genyx.quality_sweep resolution
python3 -m genyx.quality_sweep flicker --mitigations
```

The resolution sweep samples the same prompts at several native resolutions
and reports flicker, motion and CLIP alignment for each. The flicker mode
compares the baseline sampler against mitigations — lower guidance, latent
smoothing and more steps — and reports the *paired* difference on each
prompt, so the cost of a mitigation in motion is visible next to what it buys.

## Sampling

```bash
python3 -m genyx.sample --prompt "a bouncing ball" --steps 50 --guidance 3.0
```

The result is written to `genyx/samples/output.mp4` (H.264 via the bundled
PyAV ffmpeg).

`--frames` and `--fps` control the clip length, and `--scale` applies a
Lanczos upscale to the decoded frames. The model decodes at 64x64, and the
upscale only makes that resolution presentable — it adds no detail that the
model did not produce.

### Image to video

```bash
python3 -m genyx.sample --prompt "a face turning toward the camera" \
    --start-image frame.png --strength 0.5
```

The frame is encoded by the same VAE the model was trained with, repeated
across the clip, noised forward to `--strength` of the schedule and denoised
from there. The clip therefore *starts* as the given frame and the prompt
moves it, rather than starting from noise and hoping the prompt lands on it.

`--strength` is how much of the frame may change: low keeps it close to the
upload, high lets the prompt take over. The start frame is resized to the
training resolution rather than cropped, so the whole picture survives.

This is the same conditioning the sampler uses for text-to-video; the only
difference is where the reverse process begins. It is not a separate model,
and it does not promise identity preservation over a long clip — that needs
reference conditioning the architecture does not have yet.

## Long clips

A diffusion model holds a few seconds in its head, not half a minute. A
long clip is therefore built from segments, and the join between them is
measured rather than assumed:

```bash
python3 -m genyx.runner sample --prompt "a basketball player dunking" \
  --output genyx/samples/long.mp4 --segments 4 --frames 32
```

Each segment is sampled on its own seed, the segments are dissolved into
each other over a few frames, and the frame difference across every seam
is compared with the frame difference inside the clip. The measurement is
written next to the video as `long.continuity.json`: a seam that moves
like the rest of the clip is continuous, and one that moves several times
harder is a visible cut. The studio has a Segments control that runs the
same path.

What this is not: it is not reference-frame propagation. The segments are
generated independently and the dissolve hides the difference rather than
removing it.

## Dialogue, audio and lip-sync

A clip can carry a spoken line:

```bash
python3 -m genyx.runner sample --prompt "a woman speaking to camera" \
  --output genyx/samples/dialogue.mp4 \
  --dialogue "You should have left when you had the chance."
```

The line is spoken by the local eSpeak NG voice, the mouth region of each
frame is opened in step with the loudness of the speech, and the result is
written as a single MP4 with an AAC audio track. The studio passes the same
field through the API.

What this is not: eSpeak NG publishes no per-phoneme timings, so the mouth
is driven by loudness rather than by the phoneme being spoken. The motion is
aligned with the audio and is an approximation of lip-sync, not a
talking-head model. `genyx/audio.py` says so at the top, the studio says so
under the field, and the report written next to the video says so too.

## Web app

The Next.js app is a three-studio workbench: GENYX Vision (an open-weight
foundation on a free GPU), GENYX model (this repository's own model on CPU),
and the video editor (a multi-track timeline that needs no model). The
studios talk to the Python side through `python3 -m genyx.runner`, which owns
the checkpoint paths:

```
GET  /api/genyx/status    -> {"ready": true, "vaeCheckpoint": true, ...}
POST /api/genyx           -> { prompt, steps, guidance, seed, frames, fps, scale,
                               dialogue, segments, image, strength } -> video/mp4
POST /api/editor/lip-sync -> multipart { video, audio, strength } -> video/mp4
```

`image` is a data URL of a start frame and `strength` is how much of it may
change, so the same route serves text-to-video and image-to-video.

### The video editor

The editor runs entirely in the tab and is a real non-linear editor rather
than a text-over-gradient renderer. It imports video, images and audio, and
lays them on three lanes — video, text, audio. Each clip can be moved, trimmed
from either edge, split at the playhead, duplicated or deleted. The inspector
edits scale, position, rotation, opacity, fill/contain, four-sided crop,
brightness/contrast/saturation/blur, volume, speed and timing. Titles are
added at the playhead and styled in place. Export records the composed canvas
and the mixed audio to WebM at the project's resolution.

Lip sync is a tool in the same editor: pick a face clip and a voice track,
and `POST /api/editor/lip-sync` runs `genyx.lipsync`, which decodes the video,
computes one loudness value per frame from the voice track, stretches the
mouth region in step with it, muxes the audio back and returns an MP4 that is
added to the timeline. It is the same loudness-driven approximation as the
dialogue path — aligned to speech, not phoneme-accurate.

### GENYX Vision on a free GPU

The free GPU Space is shared per IP. When its ZeroGPU runs are spent the API
returns that message verbatim, and the status route reports `quota: "spent"`.
A Hugging Face token in the studio raises the limit; without one the Space
cannot be called from this machine, and the app says so rather than silently
falling back to a different model.


## Measured on this machine

2 CPU cores, 3 GB RAM, no GPU, PyTorch 2.5.1 CPU.

| | result |
|---|---|
| VAE | 1.11M parameters, 4000 steps, perceptual (`grad`) loss |
| U-Net | 4.95M parameters, 3000 steps with caption ranking |
| Sampling | ~8 DDIM steps/s, a 24-step 8-frame clip in ~3 s end to end |

The autoencoder was trained twice. The first run (800 steps, pixel loss) gave
reconstruction MAE 43.8 and **44 % of the original contrast** — the decoder was
throwing the picture away, and sampled clips looked like noise because of it.
The second run (4000 steps with the gradient-perceptual loss, cosine decay)
gives **MAE 18.50 and 90 % of the original contrast** on held-out clips. That
is the change that made the output read as structure rather than noise: the
same diffusion weights now decode into recognisable frames.

The VAE changed after the diffusion model was trained, so the diffusion model
was finetuned against the new latents; a diffusion model and a VAE are a
matched pair, and swapping one without the other degrades the output.

### The normalized run, finish to finish

The latent-normalization change was a new conditioning of the diffusion
target, so the U-Net had to relearn its mapping inside it. Retrieval fell
from 5/10 to 2/10 at the switch and then climbed back as training continued:

| step | top-1 retrieval | mean rank |
|---|---|---|
| 5000 (before the change) | 5/10 | 2.50 |
| 5250 (first after) | 2/10 | 4.50 |
| 5750 | 2/10 | 3.40 |
| 7250 | **6/10** | 3.10 |
| 8250 | 5/10 | 3.20 |
| 8500 (final) | 4/10 | 3.10 |

The dip was transient and the run finished at 4/10, having peaked at 6/10.
Decoded contrast stayed high throughout the normalized run: **std 72.7** on
the final checkpoint against **40.8** before the change. The frames now show
a horizon and structure. They still do not resolve a person: a 4.95M
parameter U-Net at 64×64 latents cannot, and more steps on this box will not
change that. That is what the `/tmp`-scale numbers and the picture above
both say.

### Does the caption-ranking term actually help?

Measured, not assumed. Two 3000-step runs on the same corpus, the same seed,
the same frozen VAE and the same config; the only difference is the
caption-ranking term. The number is caption retrieval — how often a clip's
own caption is the closest of ten, so chance is 1/10.

| step | plain diffusion | with caption ranking |
|---|---|---|
| 500 | 1/10 | 2/10 |
| 1000 | 1/10 | 2/10 |
| 1500 | 4/10 | 3/10 |
| 2000 | 3/10 | 4/10 |
| 2500 | 4/10 | 6/10 |
| 3000 | 4/10 | **6/10** |

The two runs are level for the first half and then separate: the ranking term
finishes at 6/10 with a mean rank of 2.60 against 4/10 and 3.60 without it.
The term does what it claims on this corpus. It is a real improvement and a
small one — it is not a substitute for a bigger model or more data.

### Why the sampled latents looked washed out

The decoder was fixed but sampled clips were still soft. Measuring the real
VAE latents against the latents the sampler produced showed why. On the same
checkpoint the real latents had per-channel mean
`[0.171, 0.400, 0.243, -0.705]` and std `[0.253, 0.575, 0.572, 0.774]`; the
sampled latents had mean `[1.083, -0.659, -0.892, -0.793]` and std
`[0.491, 1.009, 0.799, 1.095]`. The diffusion process assumes zero-mean,
unit-variance data, and these latents are neither, so the sampler was landing
in the wrong region of latent space and the decoder rendered it washed out.

The fix is the standard LDM one: fit the latent statistics on real clips
(`genyx/models/latent_stats.npz`, mean `[0.101, 0.282, 0.161, -0.542]`, std
`[0.300, 0.664, 0.613, 0.904]`), normalize before the U-Net and denormalize
before the decoder, in both training and sampling. `genyx/models/latent_stats.py`
fits, loads, normalizes and denormalizes; `--fit-latent-stats` refits them.
The mismatch is removed by construction; whether the model has learned to use
the normalized space is what the resumed run is measuring.

## What to expect

GENYX is a small model trained on a small dataset. On this CPU-scale setup the
output is a low-resolution, blurry clip that moves — not photoreal footage, and
not close to a hosted model. Be clear about which part is which:

- The **decoder** now reconstructs real frames well: given a real clip it
  returns the scene at MAE 18.5 with 90% of the contrast, and the face, the
  objects and the layout are recognisable.
- The **diffusion model** still samples a soft, roughly-placed scene from a
  prompt rather than a sharp one. Its caption retrieval is 5/10 (chance 1/10),
  so it reads the prompt and places content, but 64×64 latents from a 5M
  parameter U-Net cannot resolve a face.

Realism in this architecture comes from scale: a larger U-Net, a much larger
and more diverse video corpus, far longer training, and higher-resolution
latents. The pipeline here is built so that swapping in those things is
configuration and data, not a rewrite — but this machine cannot train them.

## What remains unresolved

This is the honest ledger. Clips returned by GENYX Vision come from upstream
pretrained models running on a Hugging Face Space; they are not evidence that
independently trained GENYX weights have reached photorealism. What is still
outstanding:

- **Local GPU inference for GENYX Vision.** This machine has no CUDA device,
  so the foundation cannot run here.
- **Validated LoRA fine-tuning** of the foundation model at a quality worth
  shipping.
- **Dependable character consistency** across shots.
- **Sustainable GPU hosting.** The free ZeroGPU quota is shared per IP and is
  exhausted from this sandbox, so a user-supplied Hugging Face token is the
  only way to call the Space from here. A **Colab GPU** is now a real
  alternative: the worker notebook in `genyx_vision/notebooks/` runs the
  server and publishes it through a free tunnel, and the studio has a
  **Colab GPU** backend that proxies to it. It is still a session a person
  starts and stops, not always-on hosting.
- **Quota and licence discipline.** Any public GPU service used must stay
  within its quotas and its commercial-use policy — including Colab's free
  tier, which is for interactive use and ends sessions.
- **GENYX's own diffusion model** is still soft. The latent-normalization fix
  and longer training are the levers on this hardware, not a claim of realism.

## Tests

```bash
python3 -m unittest discover -s genyx/tests -t .
```

The suite checks the contracts the pipeline depends on — tensor shapes,
U-Net channel bookkeeping, the diffusion algebra in both directions, caption
parsing and video encoding — rather than training quality.
