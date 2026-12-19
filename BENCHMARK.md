# GENYX — benchmark report

This is the honest measurement of what the two GENYX models do today. Every
number below was produced by a command in this repository on the machine
that ran it, and the commands are given so the numbers can be produced again.

**The headline changed after three measurement bugs were fixed.** The earlier
version of this report concluded that GENYX Core "does not read the prompt".
That conclusion was an artefact of how the model was measured, not a fact
about the model. With the decoding path fixed, the evidence is:

* The trained models **do** read the caption, in latent space, on held-out
  clips — 4.4× chance at the best checkpoint, p ≈ 5 × 10⁻²⁷.
* Pixel-level retrieval of decoded 64×64 frames is **intrinsically blind**:
  at that resolution a correct prompt cannot be told from a wrong one by
  CLIP, so "retrieval at chance" there says nothing about prompt following.
* The trained models are **healthy**: their noise-prediction error is well
  below the trivial predictor's 1.0, and the untrained control is not.

**GENYX Core is still not production ready** — but for different reasons,
listed in §4. The honest summary is now: the conditioning works, the
decoding and the resolution do not yet.

---

## 1. What was measured, and how

| model | what it is | where it runs |
|---|---|---|
| **GENYX Core** | our own VAE + latent video diffusion model, ~7M parameters, 64×64, 8 frames | CPU (sandbox, 2 cores) |
| **GENYX Vision** | LoRA adapter over open-weight Wan 2.1 T2V-1.3B | one free Kaggle T4 (16 GB) |

The measurements are:

* **CLIP** — the similarity between the generated frames and the prompt, in
  CLIP's shared image/text space.
* **consistency** — how steady the motion is from frame to frame.
* **motion** — how much actually changes between neighbouring frames.
* **flicker** — frame-to-frame change that is *not* smooth motion.
* **sharpness / contrast / blank** — whether the frames carry any detail, and
  how many of them are flat colour.
* **eps-MSE** — the noise-prediction error on real clips, measured through
  the training pipeline. The trivial predictor — predicting zero noise —
  scores 1.0, so anything below that beats doing nothing.
* **video retrieval** — the share of *decoded* clips whose own prompt was
  recognised best out of all the prompts. Chance is `1 / prompts`.
* **caption retrieval** — the share of *latents* whose own caption the model
  prefers over the other captions, measured on the same noisy latents the
  model was trained on. This is the measurement that speaks to prompt
  following, and it is the one the earlier version of this report got wrong.

### 1.1 The three bugs that had to be fixed first

Everything below was measured **after** these were fixed. Each one made a
model look worse than it is, so each one changed a conclusion.

1. **Raw latents were fed to the U-Net during evaluation.** The evaluation
   path skipped the latent normalisation the training path applies, so every
   evaluation was run on inputs the model had never seen in that form.
2. **Normalised latents were decoded without denormalisation.** In every
   path except `genyx.sample`, the decoder received normalised latents and
   returned the wrong picture. The clips that were scored were not the clips
   the model produced.
3. **The trainer logged the total loss under the key `"mse"` and divided it
   by `cfg.train.log_every`.** Every loss number in the training log was
   wrong by that factor.

A fourth bug was in the harness rather than the model: the caption
collection ran *before* the hold-out split, so held-out captions leaked into
training. And a fifth: the corpus root resolution could compare a checkpoint
against data from a different corpus, which is why `compare_checkpoints` now
takes the corpus from the first checkpoint's own config.

The like-for-like reruns before the fix are kept, so the improvement is
checkable: [`reports/core_checkpoints_32_before_fix_rerun`](genyx/reports/core_checkpoints_32_before_fix_rerun)
and [`reports/core_checkpoints_32`](genyx/reports/core_checkpoints_32).

---

## 2. GENYX Core

### 2.1 Health — the trained models beat the trivial predictor

Native pipeline, trivial-predictor baseline **1.0**:

| checkpoint | eps-MSE | healthy? |
|---|---|---|
| step9000 | 0.4165 | yes |
| step9500 | 0.4385 | yes |
| step9615 | 0.4439 | yes |
| step60k | 0.3872 | yes |
| untrained | 1.0790 – 1.1021 | **no** |

Every trained checkpoint is less than half the trivial predictor's error.
The untrained control is *worse than predicting zero noise*, which is exactly
what an untrained network should be. The models are learning.

### 2.2 Caption retrieval — the trained models do read the prompt

This is the measurement that matters, and it is made in latent space
(`genyx.caption_probe`), where the model's own representation of the clip is
compared against the caption it was given. 10 clips × 5 timesteps × 3 seeds
= 150 trials, chance = 0.100.

| checkpoint | split | hits | accuracy | chance | mean rank | p (binomial) |
|---|---|---|---|---|---|---|
| step60k | val (held out) | 66 / 150 | **0.440** | 0.100 | 2.39 | 5.3 × 10⁻²⁷ |
| step60k | train | 85 / 150 | 0.567 | 0.100 | 1.62 | 2.8 × 10⁻⁴⁵ |
| step9615 | val (held out) | 49 / 150 | **0.327** | 0.100 | 4.07 | 3.1 × 10⁻¹⁴ |
| step9615 | train | 46 / 150 | 0.307 | 0.100 | 3.15 | 2.3 × 10⁻¹² |
| untrained | val | 15 / 150 | **0.100** | 0.100 | 6.01 | 0.54 (not significant) |
| untrained | train | 15 / 150 | 0.100 | 0.100 | 5.63 | 0.54 (not significant) |

The untrained control lands on **exactly** chance, in both splits, at every
timestep — the sanity check that the probe measures conditioning and not
something else. The trained models are 3.3× and 4.4× chance on **held-out**
clips, with p-values small enough that the effect cannot be sampling noise.

This is a different conclusion from the one the earlier report gave, and it
is the correct one: the conditioning pathway works.

### 2.3 The 32-prompt clip benchmark

32 held-out prompts, seeds 0, 1 and 2 — 96 clips per variant:

```bash
python3 -m genyx.compare_checkpoints \
  --checkpoints step9615=genyx/checkpoints/diffusion_009615.pt \
  --checkpoints step60k=genyx/checkpoints/diffusion_last.pt \
  --prompt-set full --prompt-count 32 --seeds 0,1,2 --steps 50 --guidance 3 \
  --output genyx/reports/core_checkpoints_32
```

| checkpoint | CLIP | consistency | motion | flicker | sharpness | contrast | blank | video retrieval | eps-MSE |
|---|---|---|---|---|---|---|---|---|---|
| step9615 | 0.2117 | 0.8942 | 38.16 | 4.71 | 13.87 | 57.87 | 0.0000 | 0.0312 | 0.4439 |
| step60k | 0.2153 | 0.8189 | 50.41 | 12.05 | 14.24 | 66.08 | 0.0000 | 0.0312 | 0.3872 |
| untrained | 0.2103 | 0.8952 | 66.57 | 7.82 | 25.41 | 76.49 | 0.0000 | 0.0312 | 1.0999 |

Chance for video retrieval is `1/32 = 0.0312`, and every variant sits on it.
**That number must not be read as "the model ignores the prompt."**

At 64×64×8, a decoded clip is an 8-frame strip of a 64-pixel-wide image.
CLIP sees a blurrier, more abstract image than a human does, and at that
resolution the prompt-to-image relationship is largely washed out — the
untrained control, which provably knows nothing, scores 0.2103 against the
trained model's 0.2117. A metric that cannot separate a trained model from
an untrained one cannot measure prompt following. §2.2 is the measurement
that can, and it does.

What this table *does* show is temporal behaviour, and it shows it clearly:

* **step60k moves more and flickers more.** Motion rises from 38.2 to 50.4
  while consistency falls from 0.894 to 0.819 and flicker rises from 4.71 to
  12.05. The 60,000-step checkpoint is a temporal regression against the
  9,615-step one, which is why the training loop keeps the best checkpoint by
  a held-out score rather than the last one.
* **Sharpness and contrast fall below the untrained baseline.** The untrained
  network produces noise, and noise is sharp. A trained model scoring lower
  on sharpness has learned to produce smooth, lower-contrast pictures — the
  right direction, but not yet a *good* picture.
* **Nothing is blank.** No clip was a flat colour, so the failure mode is
  not a broken decoder.

### 2.4 What it cost

| | |
|---|---|
| hardware | CPU only (sandbox, 2 cores) — no GPU was used for Core |
| VAE (autoencoder) | 4,000 steps, 3,669 s ≈ 1.02 h, final reconstruction L1 0.138 |
| diffusion | steps 9,625 → 60,000 in 6,163 s ≈ 1.71 h; median 0.117 s/step (≈30,800 steps/h) |
| diffusion (earlier) | steps 2,800 → 9,615 in the same curve, from the same run |
| training data | UCF-101, one clip per video per epoch, random temporal crop |
| inference | 50 steps, 64×64×8 frames: **~7 s per clip on the CPU**; 8 steps: ~1.2 s |
| resolution | the model generates at **64×64**; the studio's route upscales it by 4× to **256×256** with `genyx.media.upscale_frames`, so the served video is an upscale, not a higher-resolution generation |
| parameters | ~7M (VAE + diffusion together) |

The 8-step generation the studio actually uses took **11.1 s** end to end on
the CPU, including process start-up, model loading and encoding the MP4.

### 2.5 The next Core run

`kaggle_train/genyx_core_train.ipynb` is queued on Kaggle and will run on a
T4. It resumes from `diffusion_last.pt`, holds out whole source-video groups
(`genyx.train_diffusion.group_key` / `holdout_split`), evaluates every 500
steps, keeps the best checkpoint by `retrieval_top1`, stops early after 6
evaluations without improvement, and restores its own state after an
interrupted session.

---

## 3. GENYX Vision

### 3.1 The setup

| | |
|---|---|
| backbone | Wan 2.1 T2V-1.3B (fp16 on the T4 — Turing has no bf16) |
| adapter | LoRA, rank 32, alpha 8, `adamw8bit`, lr 1e-4, `blocks_to_swap 8` |
| trainer | musubi-tuner (`wan_train_network.py`), 512×288, 33 frames (4N+1) |
| budget | 3,000 steps over the whole UCF-101 corpus, every one of the 101 classes, 20 clips each |
| captions | five wordings per class from `genyx.data.ucf101_paraphrases` (505 captions), so the adapter learns the action rather than one phrasing |
| checkpoints | saved every 400 steps, so a session can be resumed |
| handover | musubi-format LoRA → diffusers PEFT adapter via `genyx_vision.wan_lora`; checked against diffusers' own converter on a T4: all 600 tensors bit-identical, identical frames out |

### 3.2 What has been measured on a real T4

* **Memory.** At 832×480 and 49 frames the peak is **≈13.5 GB of the 14.5 GB**
  a T4 has. A bigger request is not refused, it is recovered from: fewer
  frames, then a smaller frame, then less precision.
* **Throughput.** The base model samples 832×480×49 on a T4 in the low
  minutes; the exact per-step cost is printed by the worker and recorded in
  each response (`genyx_vision.API`).
* **The pipeline is sound.** The worker loads the weights once, converts the
  frames to `uint8` correctly, and refuses a sampler that produced NaNs
  instead of writing a black video.

### 3.3 The comparison that is still missing

The base model and the LoRA have **not yet been compared on identical
prompts, seeds and sampling parameters**, because the training kernel is
still queued for a GPU slot and no adapter exists yet. The tool that will do
it is `genyx_vision.compare_checkpoints`: it samples the base model and every
step-400/800/… checkpoint with the same prompts and seeds, writes the
metrics table and the side-by-side clips.

Until that comparison exists, **no claim is made that the LoRA improves on
the base model**, and GENYX Vision is not declared ready.

---

## 4. Limitations

1. **GENYX Core generates at 64×64.** The 256×256 the studio serves is an
   upscale, not a higher-resolution generation.
2. **Decoded-frame retrieval cannot measure prompt following at this
   resolution.** The metric is saturated at chance for trained and untrained
   models alike; latent caption retrieval (§2.2) is the measurement that
   discriminates, and it should replace pixel retrieval in the clip
   benchmark rather than be reported beside it as if it meant the same thing.
3. **GENYX Core flickers more at 60,000 steps than at 9,615.** The best
   checkpoint by held-out score is not the last one.
4. **GENYX Vision's adapter is unmeasured.** The comparison is written and
   waiting for a GPU slot.
5. **Everything runs on free tiers.** Two Kaggle T4 sessions can run at a
   time, and the queue is currently the bottleneck, not the code.
6. **The training-time evaluation still uses eight prompts.** The benchmark
   above uses 32; the loop inside the training run still uses eight, because
   every evaluation is a full sampling run and the loop runs one every few
   hundred steps. The two should be brought closer together once the
   training run is on a GPU and the evaluation is affordable.
7. **Caption retrieval uses 10 held-out clips.** 150 trials is enough for a
   p-value this small, but not enough to characterise the *shape* of the
   failure cases.

---

## 5. Recommended next steps

1. **Raise the resolution before anything else.** At 64×64 the model has
   fewer pixels than the caption has words; decoded output cannot carry the
   detail a caption asks for, whatever the conditioning does. This is the
   binding constraint on output quality, and it is a training-compute
   problem, not an architecture one.
2. **Replace pixel retrieval with latent caption retrieval in the clip
   benchmark.** The measurement exists (`genyx.caption_probe`); wiring it into
   `compare_checkpoints` removes a number that is currently meaningless.
3. **Attack the flicker directly.** The 60k checkpoint's flicker of 12.05
   against the 9,615 step's 4.71 is the clearest regression in the table, and
   a temporal-consistency term in the loss is the obvious thing to try.
4. **Run the Vision comparison** the moment the adapter exists:
   `python3 -m genyx_vision.compare_checkpoints --base "" --adapters step400=… --adapters step800=…`,
   then keep the adapter only if it beats the base model on prompt adherence
   *and* temporal consistency.
5. **Report retrieval with a confidence interval**, so "no better than
   chance" is a statement about the measurement and not about one sample.
6. **Train Core on the T4** (the queued kernel) rather than on the CPU, and
   let the early-stopping decide the step count instead of a fixed 60,000.

## 6. Reproducing everything

```bash
# GENYX Core comparison, 32 prompts, three seeds
python3 -m genyx.compare_checkpoints \
  --checkpoints step9615=genyx/checkpoints/diffusion_009615.pt \
  --checkpoints step60k=genyx/checkpoints/diffusion_last.pt \
  --prompt-set full --prompt-count 32 --seeds 0,1,2 --steps 50 --guidance 3 \
  --output genyx/reports/core_checkpoints_32

# the caption probe, in latent space, on held-out clips
python3 -m genyx.caption_probe \
  --unet genyx/checkpoints/diffusion_last.pt \
  --split val --output genyx/reports/caption_probe

# the test suites
cd honey && python3 -m unittest discover -s genyx/tests -t .
cd honey && python3 -m unittest discover -s genyx_vision/tests -t .
```
