# HONEY — benchmark report

This is the honest measurement of what the two HONEY models do today. Every
number below was produced by a command in this repository on the machine
that ran it, and the commands are given so the numbers can be produced again.

**HONEY Core is not production ready.** It reads the prompt weakly, it
generates at 64×64, and the trained checkpoints do not beat an untrained
network of the same shape by a margin that would survive a hard look. The
measurements are here so that claim can be checked rather than taken on
trust.

---

## 1. What was measured, and how

| model | what it is | where it runs |
|---|---|---|
| **HONEY Core** | our own VAE + latent video diffusion model, ~7M parameters, 64×64, 8 frames | CPU (sandbox, 2 cores) |
| **HONEY Vision** | LoRA adapter over open-weight Wan 2.1 T2V-1.3B | one free Kaggle T4 (16 GB) |

The measurements are:

* **CLIP** — the similarity between the generated frames and the prompt, in
  CLIP's shared image/text space. It is the number that says whether the
  model *reads* the prompt.
* **consistency** — how steady the motion is from frame to frame. A frozen
  clip and a flickering clip both score badly, in opposite ways.
* **motion** — how much actually changes between neighbouring frames.
* **sharpness / contrast / blank** — whether the frames carry any detail, and
  how many of them are flat colour.
* **retrieval top-1** — the share of clips whose own prompt was recognised
  best out of all the prompts. Chance is `1 / prompts`.

The Core comparison is produced by:

```bash
python3 -m honey.compare_checkpoints \
  --checkpoints step9000=honey/checkpoints/diffusion_009000.pt \
  --checkpoints step9500=honey/checkpoints/diffusion_009500.pt \
  --checkpoints step9615=honey/checkpoints/diffusion_009615.pt \
  --checkpoints step60k=honey/checkpoints/diffusion_last.pt \
  --vae honey/checkpoints/vae_last.pt \
  --seeds 0,1 --steps 50 --guidance 3 \
  --output honey/reports/core_checkpoints
```

It holds the prompts, the seeds, the steps, the guidance, the VAE and the
text encoder fixed and changes only the weights, and it includes an
**untrained** variant — the same architecture with random weights — because
without that floor "it got better" is a claim about nothing. The generated
clips, the side-by-side videos and the machine-readable table are in
[`reports/core_checkpoints`](reports/core_checkpoints).

---

## 2. HONEY Core

### 2.1 The measurements

Eight held-out prompts, two seeds each, 50 sampling steps, guidance 3,
64×64×8 frames, on the CPU of the sandbox. `chance` for retrieval is 0.125.

| checkpoint | CLIP | consistency | motion | sharpness | contrast | blank | retrieval | s/clip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step9000 | 0.2189 | 0.9066 | 50.10 | 17.61 | 76.38 | 0.0000 | 0.1250 | 8.09 |
| step9500 | 0.2165 | 0.9068 | 49.72 | 18.17 | 74.02 | 0.0000 | 0.0000 | 7.06 |
| step9615 | 0.2159 | 0.9064 | 49.66 | 18.28 | 73.52 | 0.0000 | 0.0000 | 6.96 |
| step60k | 0.2215 | 0.8269 | 57.57 | 16.32 | 75.21 | 0.0000 | 0.1250 | 6.99 |
| untrained | 0.2123 | 0.9110 | 76.75 | 30.15 | 84.35 | 0.0000 | 0.1250 | 7.16 |

### 2.2 What the numbers mean

* **Retrieval is at chance everywhere.** 0.125 is exactly `1/8`. The 60,000
  step model picks the right prompt as often as a coin does. On these
  prompts, the model is not demonstrably reading its caption.
* **CLIP alignment is barely above the untrained floor.** 0.2215 (60k)
  against 0.2123 (untrained) is a real difference, but a small one, and the
  earlier checkpoints sit between the two. It is not the kind of margin that
  turns "caption sensitive" into "caption followed".
* **The 60,000 step checkpoint trades flicker for motion.** Its consistency
  falls from ~0.906 to 0.827 and its flicker rises from ~5.3 to 13.4 while
  its motion rises from ~50 to ~58. It moves more, less steadily. That is a
  *regression* in temporal quality against the 9,615 step checkpoint, and it
  is why the training loop now keeps the best checkpoint by a held-out score
  instead of the last one.
* **Sharpness and contrast fall below the untrained baseline.** The untrained
  network produces noise, and noise is sharp. A trained model that scores
  lower on sharpness has learned to produce smooth, lower-contrast pictures —
  which is the right direction, but it is not yet a *good* picture.
* **Nothing is blank.** No clip was a flat colour, so the failure mode is
  not a broken decoder.

The honest summary: the trained checkpoints are slightly better at matching
the prompt and produce steadier, less noisy pictures than noise, but the
margin over an untrained network of the same shape is too small to call a
demonstrable improvement on prompt adherence.

### 2.3 What it cost

| | |
|---|---|
| hardware | CPU only (sandbox, 2 cores) — no GPU was used for Core |
| VAE (autoencoder) | 4,000 steps, 3,669 s ≈ 1.02 h, final reconstruction L1 0.138 |
| diffusion | steps 9,625 → 60,000 in 6,163 s ≈ 1.71 h; median 0.117 s/step (≈30,800 steps/h) |
| diffusion (earlier) | steps 2,800 → 9,615 in the same curve, from the same run |
| training data | UCF-101, one clip per video per epoch, random temporal crop |
| inference | 50 steps, 64×64×8 frames: **~7 s per clip on the CPU**; 8 steps: ~1.2 s |
| resolution | the model generates at **64×64**; the studio's route upscales it by 4× to **256×256** with `honey.media.upscale_frames`, so the served video is an upscale, not a higher-resolution generation |
| parameters | ~7M (VAE + diffusion together) |

The 8-step generation the studio actually uses took **11.1 s** end to end on
the CPU, including process start-up, model loading and encoding the MP4.

### 2.4 The training run, as it stands

The 60,000 step run is a **CPU** run. Its own log
(`honey/checkpoints/diffusion_train.jsonl`) reports, at the last step:

| measurement | value |
|---|---|
| text gap (correct vs mismatched caption) | 0.959 ± 0.936 |
| retrieval top-1 | 3 / 10 |
| retrieval mean rank | 3.6 of 10 |

The text gap is the encouraging number: the loss on the *correct* caption is
measurably lower than on a mismatched one, so the text tower is not being
ignored. But the retrieval figure was measured on the training corpus, and
the held-out retrieval above is at chance — which is exactly the difference
between memorisation and generalisation that the held-out split exists to
expose.

### 2.5 The next Core run

`kaggle_train/honey_core_train.ipynb` is queued on Kaggle and will run on a
T4. It resumes from `diffusion_last.pt`, holds out whole source-video groups
(`honey.train_diffusion.group_key` / `holdout_split`), evaluates every 500
steps, keeps the best checkpoint by `retrieval_top1`, stops early after 6
evaluations without improvement, and restores its own state after an
interrupted session.

---

## 3. HONEY Vision

### 3.1 The setup

| | |
|---|---|
| backbone | Wan 2.1 T2V-1.3B (fp16 on the T4 — Turing has no bf16) |
| adapter | LoRA, rank 32, alpha 8, `adamw8bit`, lr 1e-4, `blocks_to_swap 8` |
| trainer | musubi-tuner (`wan_train_network.py`), 512×288, 33 frames (4N+1) |
| budget | 3,000 steps over the whole UCF-101 corpus, every one of the 101 classes, 20 clips each |
| captions | five wordings per class from `honey.data.ucf101_paraphrases` (505 captions), so the adapter learns the action rather than one phrasing |
| checkpoints | saved every 400 steps, so a session can be resumed |
| handover | musubi-format LoRA → diffusers PEFT adapter via `honey_vision.wan_lora`; checked against diffusers' own converter on a T4: all 600 tensors bit-identical, identical frames out |

### 3.2 What has been measured on a real T4

* **Memory.** At 832×480 and 49 frames the peak is **≈13.5 GB of the 14.5 GB**
  a T4 has. A bigger request is not refused, it is recovered from: fewer
  frames, then a smaller frame, then less precision.
* **Throughput.** The base model samples 832×480×49 on a T4 in the low
  minutes; the exact per-step cost is printed by the worker and recorded in
  each response (`honey_vision.API`).
* **The pipeline is sound.** The worker loads the weights once, converts the
  frames to `uint8` correctly, and refuses a sampler that produced NaNs
  instead of writing a black video.

### 3.3 The comparison that is still missing

The base model and the LoRA have **not yet been compared on identical
prompts, seeds and sampling parameters**, because the training kernel is
still queued for a GPU slot and no adapter exists yet. The tool that will do
it is `honey_vision.compare_checkpoints`: it samples the base model and every
step-400/800/… checkpoint with the same prompts and seeds, writes the
metrics table and the side-by-side clips.

Until that comparison exists, **no claim is made that the LoRA improves on
the base model**, and HONEY Vision is not declared ready.

---

## 4. Limitations

1. **HONEY Core does not demonstrably follow the prompt.** Retrieval is at
   chance on the held-out prompts; CLIP alignment is only slightly above the
   untrained floor.
2. **HONEY Core is 64×64.** The 256×256 the studio serves is an upscale.
3. **HONEY Core flickers more at 60,000 steps than at 9,615.** The best
   checkpoint by held-out score is not the last one.
4. **HONEY Vision's adapter is unmeasured.** The comparison is written and
   waiting for a GPU slot.
5. **Everything runs on free tiers.** Two Kaggle T4 sessions can run at a
   time, and the queue is currently the bottleneck, not the code.
6. **The evaluation prompts are eight.** Enough to catch a collapse, not
   enough to be a benchmark. The prompt set should grow before the numbers
   are treated as a score.

---

## 5. Recommended next steps

1. **Run the Vision comparison** the moment the adapter exists:
   `python3 -m honey_vision.compare_checkpoints --base "" --adapters step400=… --adapters step800=…`,
   then keep the adapter only if it beats the base model on prompt adherence
   *and* temporal consistency.
2. **Grow the Core evaluation** from 8 prompts to at least 32, drawn from the
   held-out groups, and report retrieval with a confidence interval.
3. **Train Core on the T4** (the queued kernel) rather than on the CPU, and
   let the early-stopping decide the step count instead of a fixed 60,000.
4. **Attack the flicker** directly: the 60k checkpoint's flicker of 13.4 is
   the clearest regression in the table, and a temporal-consistency term in
   the loss is the obvious thing to try.
5. **Only then** raise the resolution, which is pointless while the model
   cannot follow the prompt.

## 6. Reproducing everything

```bash
# HONEY Core comparison (about 12 minutes on two CPU cores)
python3 -m honey.compare_checkpoints \
  --checkpoints step60k=honey/checkpoints/diffusion_last.pt \
  --vae honey/checkpoints/vae_last.pt \
  --seeds 0,1 --steps 50 --guidance 3 \
  --output honey/reports/core_checkpoints

# the test suites
cd honey && python3 -m unittest discover -s honey/tests -t .
cd honey && python3 -m unittest discover -s honey_vision/tests -t .
```
