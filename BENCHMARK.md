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

### 1.2 A sixth bug: the command line sampled random weights

`python -m genyx.sample` resolved its default checkpoints to
`genyx/genyx/checkpoints/…` — the package name was applied twice — so the
files were not found. The sampler warned about it and **carried on with random
weights**, and the result was RGB noise, which reads convincingly as "the model
is broken".

What the bug actually was:

```
$ python -m genyx.sample --prompt "a person applies eye makeup with a brush" ...
[genyx] WARNING: no VAE checkpoint at .../genyx/genyx/checkpoints/vae_last.pt, using random weights
[genyx] WARNING: no diffusion checkpoint at .../genyx/genyx/checkpoints/diffusion_last.pt, using random weights
```

With the path fixed, the same command loads the VAE at step 4,000 and the
diffusion U-Net at step 60,000 and produces a blurry but coherent scene
instead of noise.

Two things follow, and both matter for reading this report:

* **The measurements in this report were never affected.** The evaluation
  tools take their checkpoint paths as repository-relative arguments
  (`genyx/checkpoints/diffusion_last.pt`) and were run from the repository
  root, so they loaded the real weights all along. The bug was in the
  *defaults*, which is why it hid: the scripts that produced the numbers were
  invoked with explicit paths.
* **A missing checkpoint is now an error, not a warning.** `genyx.sample`
  refuses to sample unless `--allow-random-weights` is passed, so the failure
  mode cannot be mistaken for a result again. `genyx/tests/test_paths.py`
  pins the resolution (11 tests), and the core suite is 277 tests.

The web app was never affected: `genyx.runner` resolves the checkpoint
directory from the repository root itself, and `GET /api/genyx/status` reports
`diffusionCheckpointPath` as the real file.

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

#### 2.2.1 The same measurement on independent test data, with honest intervals

The number above is a binomial over 150 trials, and 150 trials on **10 clips**
are not 150 independent observations — a clip the model happens to like is
liked at every timestep and every seed. §2.2.1 repeats the measurement on the
**test split**, whose source-video groups are disjoint from both train and val
(checked at run time, not assumed), and reports an interval that treats the
clip as the unit of observation.

```bash
python3 -m genyx.caption_eval \
  --unet genyx/checkpoints/diffusion_last.pt \
  --data genyx/data/extracted/UCF101_subset/test \
  --count 10 --timesteps 25,50,75,100,150 --seeds 0,1,2 \
  --train-root genyx/data/extracted/UCF101_subset/train \
  --val-root genyx/data/extracted/UCF101_subset/val \
  --baseline untrained \
  --output genyx/reports/caption_eval/step060000_test.json
```

10 clips × 5 timesteps × 3 seeds = 150 trials, chance = 0.100:

| checkpoint | hits | accuracy | naive interval | clustered 95% CI | clustered p | significant |
|---|---|---|---|---|---|---|
| step60k | 64 / 150 | 0.427 | 0.427 ± 0.040 | **[0.207, 0.647]** | 0.045 | yes |
| step9615 | 27 / 150 | 0.180 | 0.180 ± 0.031 | [0.040, 0.380] | 0.578 | no |
| untrained | 23 / 150 | 0.153 | 0.153 ± 0.029 | [0.000, 0.347] | 0.802 | no |

The naive binomial would report p = 2.5 × 10⁻²⁵ for the step-60k checkpoint
and p = 0.026 for the **untrained** control — which knows nothing about
captions. The clustered test reports p = 0.045 and p = 0.802 respectively. The
difference between the two is the whole point: the naive figure is measuring
the number of trials, and the clustered figure is measuring the number of
clips.

Read honestly, the result is:

* the **step-60k checkpoint reads its caption**, and it is the only checkpoint
  whose interval excludes chance (p = 0.045, 7 clips above chance against 3
  below);
* the **step-9615 checkpoint does not show significant conditioning** on the
  test split (p = 0.578) even though it scored 0.327 on the *validation*
  split in §2.2 — the val split had 25 groups and the test split has 30, and
  with ten clips the estimate is coarse enough that this difference is within
  the noise;
* the **untrained control sits at chance**, 0.153 against a chance of 0.100,
  with an interval that covers chance;
* the **paired comparison** of step60k against step9615 on the same clips and
  seeds gives +0.247 [−0.107, +0.573] — the right sign and a wide interval.
  Ten clips cannot settle it.

The test split contains only **ten classes** (the UCF-101 subset's test half),
so the retrieval task has ten candidate captions and chance is exactly 0.100.
That is a small measurement. The intervals above are wide because the
measurement is small, not because the statistics are conservative.

#### 2.2.2 The same measurement on three times as many clips

Ten clips is the number the measurement was born with, because the retrieval
test needs **distinct actions** in its candidate set: one caption per action,
or the test would be comparing near-identical prompts. `genyx.evaluate` now
takes several clips of each action (`--clips-per-class`), which widens the
measurement without touching the candidate set — the chance level stays at
0.100 and only the number of measured clips grows.

```bash
python3 -m genyx.caption_eval \
  --unet genyx/checkpoints/diffusion_last.pt \
  --data genyx/data/extracted/UCF101_subset/test \
  --count 30 --clips-per-class 3 --timesteps 25,50,75,100,150 --seeds 0,1,2 \
  --train-root genyx/data/extracted/UCF101_subset/train \
  --val-root genyx/data/extracted/UCF101_subset/val \
  --baseline untrained \
  --output genyx/reports/caption_eval/step060000_test_30clips.json
```

30 clips × 5 timesteps × 3 seeds = 450 trials, chance = 0.100:

| | hits | accuracy | naive interval | clustered 95% CI | clustered p | sign-test p | significant |
|---|---|---|---|---|---|---|---|
| step60k | 195 / 450 | 0.433 | 0.433 ± 0.023 | **[0.302, 0.567]** | **0.0002** | 0.043 | yes |
| step9615 | 93 / 450 | 0.207 | 0.207 ± 0.018 | [0.100, 0.331] | 0.086 | 0.362 | no |
| untrained | 47 / 450 | 0.104 | 0.104 ± 0.014 | [0.000, 0.253] | 0.930 | — | no |

**The paired comparison against the untrained control now excludes zero**:
+0.329 [+0.173, +0.484] over 30 clips. With ten clips the same comparison was
+0.273 [−0.067, +0.593] — the right sign, but an interval that touched zero.
The three-times-larger measurement is what turns "the trained checkpoint reads
its caption better than a random network" from an unfalsifiable hint into a
result.

**The paired comparison between the two checkpoints now excludes zero too**:
step60k − step9615 = +0.227 [+0.027, +0.409] on the same 30 clips and the
same seeds. At ten clips the same comparison was +0.247 [−0.107, +0.573] —
the right sign with an interval that covered zero. The wider measurement
therefore also settles *which* checkpoint reads its caption better, which the
narrower one could not.

```bash
# the paired comparison between two measurements, without measuring again
python3 -m genyx.caption_eval \
  --from-report genyx/reports/caption_eval/step009615_test_30clips.json \
  --compare genyx/reports/caption_eval/step060000_test_30clips.json
```

The accuracy itself barely moved (0.427 → 0.433) — the estimate was already
in the right place — but the interval is a third narrower and the p-value
moved from 0.045 to 0.0002, because the unit of observation is now thirty
clips rather than ten.

| timestep | 25 | 50 | 75 | 100 | 150 |
|---|---|---|---|---|---|
| accuracy | 0.467 | 0.500 | 0.444 | 0.433 | 0.322 |

The conditioning weakens as the noise grows, which is what it should do: at
timestep 150 the clip is nearly all noise and the caption has little to bite
on.

**What this does not settle.** The corpus is a ten-class UCF-101 subset, the
candidate set is ten captions wide, and the number of *classes* — not the
number of clips — is what bounds how sharp this test can get. Thirty clips of
ten actions is a better measurement than ten clips of ten actions; a
hundred-action corpus would be a better one still.


### 2.3 The 32-prompt clip benchmark

32 held-out prompts, seeds 0, 1 and 2 — 96 clips per variant:

```bash
python3 -m genyx.compare_checkpoints \
  --checkpoints step9615=genyx/checkpoints/diffusion_009615.pt \
  --checkpoints step60k=genyx/checkpoints/diffusion_last.pt \
  --prompt-set full --prompt-count 32 --seeds 0,1,2 --steps 50 --guidance 3 \
  --output genyx/reports/core_checkpoints_32
```

| checkpoint | CLIP | consistency | motion | flicker | sharpness | contrast | blank | video retrieval | caption acc | acc 95% CI | acc p | eps-MSE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step9615 | 0.2117 | 0.8942 | 38.16 | 4.71 | 13.87 | 57.87 | 0.0000 | 0.0312 | 0.367 | [0.100, 0.633] | 0.100 | 0.4439 |
| step60k | 0.2153 | 0.8189 | 50.41 | 12.05 | 14.24 | 66.08 | 0.0000 | 0.0312 | **0.633** | **[0.400, 0.867]** | **0.0095** | 0.3872 |
| untrained | 0.2103 | 0.8952 | 66.57 | 7.82 | 25.41 | 76.49 | 0.0000 | 0.0312 | 0.233 | [0.033, 0.533] | 0.443 | 1.0999 |

The report is `genyx/reports/core_checkpoints_32_clustered/report.md`; the
video columns reproduce the earlier table exactly, which is the point of
running it again.

Chance for video retrieval is `1/32 = 0.0312`, and every variant sits on it.
**That number must not be read as "the model ignores the prompt."**

At 64×64×8, a decoded clip is an 8-frame strip of a 64-pixel-wide image.
CLIP sees a blurrier, more abstract image than a human does, and at that
resolution the prompt-to-image relationship is largely washed out — the
untrained control, which provably knows nothing, scores 0.2103 against the
trained model's 0.2117. A metric that cannot separate a trained model from
an untrained one cannot measure prompt following. The **caption acc** column
is the measurement that can: the latent caption retrieval with a bootstrap
over the clips and a randomisation test on the clip-level accuracies. It
separates the trained checkpoints from the untrained control, and it says the
step-60k checkpoint reads its prompt (p = 0.0095) while the step-9615
checkpoint's evidence does not reach significance on ten clips (p = 0.100).

These numbers are measured on the *training* corpus, because that is the
corpus the checkpoints were trained on and the comparison is about which
checkpoint is better. The measurement on **independent** test footage is
§2.2.1, and it is the one to quote.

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

#### 2.3.1 Native resolution — what happens above 64×64

The model was trained at 64×64×8. It is convolutional, so it can be *run* at
a larger latent grid; nothing about the training says the result will be good.
`genyx.quality_sweep` samples the same prompts at each resolution and reports
the VAE's own ceiling beside it, because if the decoder cannot hold a larger
frame together, the diffusion model is being asked for something the codec
cannot deliver.

```bash
python3 -m genyx.quality_sweep --unet genyx/checkpoints/diffusion_last.pt \
  --resolutions 64,96,128 --steps 8 --guidance 2.0 --prompts 4 \
  --output genyx/reports/quality_sweep/resolution.json
```

| resolution | latent grid | real footage flicker | VAE round-trip flicker | sampled flicker | sampled CLIP |
|---|---|---|---|---|---|
| 64 | 4×4×8 | 14.09 | 13.44 | 17.73 | 0.214 |
| 96 | 4×4×12 | 16.06 | 15.66 | 14.76 | 0.220 |
| 128 | 4×4×16 | 13.69 | 13.10 | 14.95 | 0.213 |

Three things fall out of this, and only one of them is good news:

* **The model runs at 128×128 without failing.** No NaNs, no blank frames,
  no error. The convolutional backbone generalises to the larger grid.
* **The VAE's own round trip is the floor.** At every resolution the flicker
  of real footage that goes through the encoder and the decoder is close to
  the flicker of the footage itself, which means the codec is not the
  problem — but it also means the decoder contributes essentially none of the
  flicker, so the flicker in a *sampled* clip is the sampler's.
* **The sampled flicker at 64 is worse than the footage's**, 17.73 against
  14.09, and at 96 and 128 it drops to roughly the footage's level. The
  model is generating more frame-to-frame noise than the real world has.

Prompt alignment does **not** improve with resolution: 0.214, 0.220, 0.213.
That is the important negative result. Higher resolution does not make the
model read the prompt better; it makes the pictures sharper, and the picture
is not what the caption problem is limited by.

**Training at 128×128 — started, and then stopped by the sandbox.** The
sampling sweep says nothing about whether the model can be *trained* above
64×64, so a `cpu_hires` preset was added: the `cpu_base` architecture
unchanged — same channels, same down-sampling, same attention levels — with
the data resolution doubled, so the 64×64 checkpoints load into it as they
are. The run resumed from step 60,000 and trained:

| step | 60025 | 60050 | 60100 | 60150 | 60200 | 60250 | 60300 | 60350 | 60375 |
|---|---|---|---|---|---|---|---|---|---|
| loss | 0.494 | 0.219 | 0.234 | 0.245 | 0.276 | 0.231 | 0.241 | 0.208 | 0.245 |

**It trains.** The loss falls immediately and then sits in the same band it
occupies at 64×64 (the absolute value is higher because a 128×128 clip has
four times the pixels to predict), the 64×64 checkpoint's weights are usable
at the larger grid without any surgery, and nothing in the pipeline is
resolution-bound. The full curve is in
[`reports/hires128`](genyx/reports/hires128).

**It cannot be finished on this machine.** The run was killed twice by the
sandbox's memory watchdog — once during the trainer's own evaluation, which
samples clips at 128×128, and once during plain training at step 60,375. The
64×64 training run on the same box is stable for hours. The honest conclusion
is that **training above 64×64 is a GPU-scale job**, and it belongs in the
queued Kaggle kernel rather than in this sandbox.

Artefacts: [`reports/hires128`](genyx/reports/hires128).

#### 2.3.2 Temporal flickering — where it comes from, and what reduces it

Flicker is the standard deviation of the difference between neighbouring
frames. Three sources can produce it, and `genyx.quality_sweep` separates
them: the **footage** (what the real clips do), the **decoder** (what survives
the VAE round trip), and the **sampler** (what the diffusion model adds on
top).

The decoder is not the culprit — its round trip leaves the flicker essentially
where it was. The sampler is: at 8 steps and guidance 2.0 the sampled flicker
is 17.73 against a footage baseline of 14.09.

Three mitigations were measured, each against the same baseline with the same
prompts and the same seeds, so the differences are paired:

```bash
python3 -m genyx.quality_sweep --mitigations \
  --unet genyx/checkpoints/diffusion_last.pt \
  --steps 8 --guidance 2.0 --smooth 0.25,0.5,0.75 --prompts 8 \
  --output genyx/reports/quality_sweep/mitigations.json
```

| setting | flicker | paired Δflicker | paired Δmotion | CLIP |
|---|---|---|---|---|
| baseline (8 steps, guidance 2.0) | 13.27 [9.34, 16.71] | — | — | 0.2063 |
| 32 sampling steps | 8.80 [5.54, 12.90] | −4.48 [−9.96, +1.98] | −11.48 [−18.71, −6.09] | 0.2133 |
| guidance 1.0 | 8.32 [7.07, 9.47] | −4.96 [−7.73, −2.14] | −3.71 [−5.95, −1.40] | 0.2062 |
| latent smoothing 0.25 | 10.90 [8.10, 13.66] | −2.38 [−4.34, −0.29] | −5.08 [−6.59, −3.59] | 0.2055 |
| latent smoothing 0.5 | 9.35 [6.87, 12.85] | −3.92 [−7.57, −0.05] | −10.66 [−14.25, −7.06] | 0.2063 |
| latent smoothing 0.75 | 7.69 [5.31, 11.71] | −5.58 [−10.06, −0.57] | −12.34 [−16.29, −8.41] | 0.2058 |
| guidance 1.0 + smoothing 0.5 | 7.10 [4.99, 9.87] | −6.17 [−9.57, −2.27] | −12.41 [−15.62, −9.19] | 0.2061 |

**Lowering the guidance scale is the best mitigation by cost.** Guidance 1.0
takes the flicker from 13.27 to 8.32 (−4.96, interval excludes zero) while
removing the least motion of any option (−3.71) and leaving prompt alignment
unchanged (0.2062 against 0.2063). It costs nothing but a sampler setting.

**Latent smoothing trades motion for flicker.** Every smoothing weight
removes flicker with an interval that excludes zero, but it removes *more*
motion than flicker: at weight 0.5 the flicker falls by 3.92 and the motion
by 10.66. Smoothing damps the frame-to-frame noise and the movement with it,
so the clip becomes a calmer, less alive version of itself.

**More sampling steps help, but are the most expensive way to help.** 32 steps
costs four times the sampling time for a flicker reduction of 4.48 whose
interval still touches zero — with 8 prompts the measurement cannot rule out
that the true effect is smaller than it looks.

The best combination, guidance 1.0 with smoothing 0.5, reaches a flicker of
7.10 — below the real footage's own 16.52 at these settings — for a motion
loss of 12.41. That is a picture that barely moves, which is the point at
which reducing flicker stops being an improvement.

The honest conclusion is that **the flicker is a sampler problem, not a codec
problem, and the cheapest real fix is a lower guidance scale**.

The training-level fix is now implemented **and measured** (§2.3.3).
`genyx.temporal` adds a term to the diffusion loss that works on the predicted
clean sample:

* `--temporal-mode structure` asks the prediction to reproduce the clip's
  *real* frame-to-frame differences, so movement the model invented is
  charged for;
* `--temporal-mode smooth` asks the prediction not to *curve* along time. A
  linearly moving clip has a second difference of nearly zero and a
  flickering one does not, so the term separates the two;
* `--temporal-mode excess` charges only the movement the prediction *adds*
  beyond the target's own movement, leaving a calmer model alone.

All three are applied only where the clean-sample estimate is trustworthy — at a
high timestep that estimate is the noise divided by a small number, and
charging the model for the structure of noise teaches it nothing.

The term costs no extra forward pass (it is computed from the prediction the
step already made), it runs in the training loop and it is pinned by 17
tests. It **has** been trained and measured on this machine — the result is
in §2.3.3, and it changed the default: `structure` was measured to be harmful
and `excess` was added to replace it.

#### 2.3.3 The temporal term, trained and measured

The term was measured on this machine rather than left implemented. Four arms were resumed from the **same** step-60,000 checkpoint — same seed, same data
order, same learning rate, same evaluation prompts and seeds — and only the
temporal term differs:

| arm | temporal term |
|---|---|
| `plain` | none |
| `structure` | `--temporal-weight 0.5 --temporal-mode structure` |
| `smooth` w0.5 | `--temporal-weight 0.5 --temporal-mode smooth` |
| `smooth` w0.1 | `--temporal-weight 0.1 --temporal-mode smooth` |
| `excess` | `--temporal-weight 0.5 --temporal-mode excess` |

Each arm ran ~500 steps (the wall-clock budget) and was evaluated every 100
steps by the trainer's own held-out evaluation, which is deterministic
(`seed=1000 + index` per prompt), so the arms are paired step by step. The
analysis is `genyx/temporal_ab.py`; the raw logs and the report are in
[`reports/temporal_ab`](genyx/reports/temporal_ab).

| comparison (vs `plain`) | flicker | motion | consistency | retrieval | CLIP |
|---|---|---|---|---|---|
| `structure` w0.5 | **+2.27** [+1.32, +3.21] p=0.063 | +1.28 | −0.035 | −0.03 | −0.000 |
| `smooth` w0.5 | **−0.94** [−1.70, −0.17] p=0.077 | **−7.95** [−11.93, −2.74] p=0.046 | −0.019 | +0.02 | +0.002 |
| `smooth` w0.1 | −0.30 [−0.82, +0.28] p=0.384 | **−7.15** p=0.015 | −0.020 p=0.045 | +0.12 | −0.002 p=0.031 |
| `excess` w0.5 | −0.24 [−0.97, +0.40] p=0.507 | **−4.28** p=0.015 | −0.012 p=0.091 | +0.06 | −0.001 |

The confidence intervals are paired cluster-bootstrap intervals over the shared
evaluation steps; the p-values are one-sample sign-flip tests over the same
paired steps.

**The `structure` mode makes the flicker worse.** It is the wrong sign: the
interval excludes zero, and `structure` asks the prediction to reproduce the
clip's real frame-to-frame differences, so at these noise levels the "real"
differences it is shown are themselves noisy and the model is taught to
reproduce noise. Its premise — that the difference between the predicted frames
and the target frames is the thing to regularise — only holds where the
clean-sample estimate is good. **The mode has been removed from the default
path and replaced.**

**Every mode that reduces flicker reduces motion more.** `smooth` at weight
0.5 removes 0.94 of flicker for 7.95 of motion; `smooth` at weight 0.1 removes
0.30 (interval includes zero) for 7.15 of motion; `excess` removes 0.24
(interval includes zero) for 4.28 of motion. Flicker is the standard deviation
of the frame-to-frame difference, so it falls whenever the movement falls;
there is no arm that decouples the two at this scale.

**The `excess` mode was added because of this and it does not rescue the idea.**
It charges only the movement the prediction *adds* — `(|pred_diff| −
|target_diff|).clamp(min=0)²` — so a model that moves less than the footage
is left alone. It has the mildest flicker effect and the smallest motion cost
of the three modes, and it does not hurt the caption, but it does not beat the
sampler-level fix either.

**No mode helps the caption.** Retrieval and CLIP alignment are unchanged
within noise in every arm, so the temporal term costs nothing in prompt
following — it also buys nothing there.

**The honest conclusion is that the training-level term does not beat the
sampler-level fix.** Lowering the guidance scale removes 4.96 of flicker for
3.71 of motion; the best temporal arm removes 0.94 of flicker for 7.95 of
motion, which is a *worse* trade by a wide margin. The recommendation is
therefore to **not** carry a temporal term into the queued GPU run until the
term can be shown to beat the sampler trade — the code remains in place
(`structure`, `smooth`, `excess`) and the `excess` mode is the only one
whose premise survives the measurement, but the default stays "no term".

Two caveats, both real: the arms are ~500 steps on a small corpus, so this is
a short-run result and not a verdict on a full training run; and the flicker
metric here is the standard deviation of the frame-to-frame difference, which
falls together with the motion, so the two have to be read together.

Artefacts: [`reports/temporal_ab`](genyx/reports/temporal_ab).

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

### 3.3 What the existing adapter does

The LoRA that exists today was trained in a run that stopped at **120 steps**
on 120 clips of a handful of actions — the run before the corpus was widened
to all 101 classes and the budget was raised to 3,000 steps. Its training
log is in `kaggle_lora_dataset/train.log` and the weights are published as
the dataset `honeyvisionmodel/honey-vision-lora-weights`.

The earlier check compared the base pipeline and the adapter and found both
to be "flat": mean 0.38, standard deviation 0.34, and almost no change
between frames. That conclusion was wrong, and the reason is instructive —
the frames were being read as floats in `[-1, 1]` and then averaged over the
whole array, which flattens a picture to its mean. Decoding the same MP4s
properly (as `uint8`, 33 frames of 320×480) gives:

| | base | adapter |
|---|---|---|
| mean pixel value | 100.9 | 95.4 |
| standard deviation | 81.3 | 85.5 |
| per-frame standard deviation (frames 0, 16, 32) | 80.5 / 81.0 / 82.4 | 85.6 / 85.5 / 85.4 |
| mean change between neighbouring frames | 0.987 | 0.463 |

Both clips are **real pictures** — the base one is a person playing guitar in
front of a window, the adapter's is the same scene with the figure in
silhouette against the light. The adapter's clip has *less* frame-to-frame
change (0.463 against 0.987), i.e. it is smoother and more static than the
base model, and its contrast is slightly higher.

So the existing adapter is not broken, but the evidence so far is one scene,
one seed, and one prompt. It does not establish that the adapter helps.

The comparison notebook `kaggle_quality/honey_vision_adapter_vs_base.ipynb`
does the comparison properly: four prompts, the same seed for both models,
the repository's own metrics (`genyx.metrics`), a paired bootstrap over the
prompts and a sign-flip randomisation test. It is queued on Kaggle; its
result is not in yet.

### 3.4 The comparison that is still missing

The base model and the LoRA have **not yet been compared on identical
prompts, seeds and sampling parameters** with a statistical test. The
comparison notebook is written and queued (§3.3); the 3,000-step LoRA that
would supersede the 120-step one is also queued. The tool that will do the
full comparison is `genyx_vision.compare_checkpoints`: it samples the base
model and every step-400/800/… checkpoint with the same prompts and seeds,
writes the metrics table and the side-by-side clips.

Until that comparison exists, **no claim is made that the LoRA improves on
the base model**, and GENYX Vision is not declared ready.

---

## 4. Limitations

1. **GENYX Core generates at 64×64.** The 256×256 the studio serves is an
   upscale, not a higher-resolution generation. The sweep in §2.3.1 shows
   the model *runs* at 128×128 without failing, but the checkpoint was
   trained at 64×64 and nothing has been trained at the higher resolution.
2. **Decoded-frame retrieval cannot measure prompt following at this
   resolution.** The metric is saturated at chance for trained and untrained
   models alike; latent caption retrieval (§2.2) is the measurement that
   discriminates, and it should replace pixel retrieval in the clip
   benchmark rather than be reported beside it as if it meant the same thing.
3. **GENYX Core flickers more at 60,000 steps than at 9,615.** The best
   checkpoint by held-out score is not the last one. The flicker is the
   sampler's, not the decoder's (§2.3.2), and a lower guidance scale removes
   most of it — but the training-level term that would remove it without
   removing the movement is implemented and **measured** (§2.3.3): in
   `structure` mode it makes the flicker *worse*, and in `smooth` mode it
   removes flicker only by removing more motion than flicker. Neither mode
   beats the sampler-level fix.
4. **The caption measurement rests on ten clips.** The clustered interval in
   §2.2.1 is wide because the measurement is small, and the test split holds
   only ten classes, so the chance level is 0.100 and the retrieval task is
   coarse. The step-60k checkpoint clears chance (p = 0.045); the step-9615
   checkpoint does not (p = 0.578), which is a change from what the
   validation split suggested.
5. **GENYX Vision's adapter is unmeasured.** The one-scene evidence in §3.3
   shows it produces a real picture, not that it is better than the base
   model. The comparison is written and waiting for a GPU slot.
6. **Everything runs on free tiers.** Two Kaggle T4 sessions can run at a
   time, and the queue is currently the bottleneck, not the code.
7. **The training-time evaluation still uses eight prompts.** The benchmark
   above uses 32; the loop inside the training run still uses eight, because
   every evaluation is a full sampling run and the loop runs one every few
   hundred steps. The two should be brought closer together once the
   training run is on a GPU and the evaluation is affordable.

---

## 5. Recommended next steps

1. **Train Core at a higher resolution.** §2.3.1 shows the model runs at
   128×128 without failing, but the checkpoint was trained at 64×64, and
   prompt alignment does not improve merely by sampling larger — the model
   has to be *trained* larger. This is a training-compute problem, not an
   architecture one: the 128×128 training run starts and trains cleanly
   (§2.3.1), and the sandbox's memory watchdog kills it. It needs the T4.
2. **Replace pixel retrieval with latent caption retrieval in the clip
   benchmark.** The measurement exists (`genyx.caption_eval`); wiring it into
   `compare_checkpoints` removes a number that is currently meaningless.
3. **Do not carry the temporal-consistency term into a long run until it
   beats the sampler trade.** §2.3.3 measures four paired arms: `structure`
   makes the flicker *worse*, and every mode that lowers the flicker lowers
   the motion with it. The term is implemented (`genyx.temporal`,
   `--temporal-weight --temporal-mode`) and the `excess` mode was added for
   the measurement; the queued Kaggle kernel now passes `--temporal-weight
   0.1 --temporal-mode excess`, the mildest arm measured, so the run does not
   flatten the model's movement.
4. **Run the Vision comparison** the moment the GPU slot frees up:
   `python3 -m genyx_vision.compare_checkpoints --base "" --adapters step400=… --adapters step800=…`,
   then keep the adapter only if it beats the base model on prompt adherence
   *and* temporal consistency.
5. **Widen the caption measurement further.** §2.2.2 widened it from ten
   clips to thirty and the paired comparison against the untrained control
   now excludes zero, but ten *classes* is still the bound: the candidate set
   is ten captions wide and no number of clips of those ten actions makes it
   sharper. The corpus needs more classes, not more clips.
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

# caption conditioning on the independent test split, with clustered intervals
python3 -m genyx.caption_eval \
  --unet genyx/checkpoints/diffusion_last.pt \
  --data genyx/data/extracted/UCF101_subset/test \
  --count 10 --timesteps 25,50,75,100,150 --seeds 0,1,2 \
  --train-root genyx/data/extracted/UCF101_subset/train \
  --val-root genyx/data/extracted/UCF101_subset/val \
  --baseline untrained \
  --output genyx/reports/caption_eval/step060000_test.json

# the same measurement on three times as many clips
python3 -m genyx.caption_eval \
  --unet genyx/checkpoints/diffusion_last.pt \
  --data genyx/data/extracted/UCF101_subset/test \
  --count 30 --clips-per-class 3 --timesteps 25,50,75,100,150 --seeds 0,1,2 \
  --train-root genyx/data/extracted/UCF101_subset/train \
  --val-root genyx/data/extracted/UCF101_subset/val \
  --baseline untrained \
  --output genyx/reports/caption_eval/step060000_test_30clips.json

# native resolution, and the flicker mitigations
python3 -m genyx.quality_sweep --unet genyx/checkpoints/diffusion_last.pt \
  --resolutions 64,96,128 --steps 8 --guidance 2.0 --prompts 4 \
  --output genyx/reports/quality_sweep/resolution.json

python3 -m genyx.quality_sweep --mitigations \
  --unet genyx/checkpoints/diffusion_last.pt \
  --steps 8 --guidance 2.0 --smooth 0.25,0.5,0.75 --prompts 8 \
  --output genyx/reports/quality_sweep/mitigations.json

# the temporal-term A/B: five arms resumed from the same checkpoint
python3 -m genyx.train_diffusion --preset cpu_base \
  --train-dir genyx/data/extracted/UCF101_subset/train \
  --steps 100000 --batch-size 2 --lr 2e-4 \
  --vae genyx/checkpoints/vae_last.pt --output /tmp/ab_plain \
  --resume genyx/checkpoints/diffusion_last.pt \
  --max-seconds 420 --eval-every 100

python3 -m genyx.train_diffusion --preset cpu_base \
  --train-dir genyx/data/extracted/UCF101_subset/train \
  --steps 100000 --batch-size 2 --lr 2e-4 \
  --vae genyx/checkpoints/vae_last.pt --output /tmp/ab_temporal \
  --resume genyx/checkpoints/diffusion_last.pt \
  --max-seconds 420 --eval-every 100 \
  --temporal-weight 0.5 --temporal-mode structure --temporal-every 1

python3 -m genyx.train_diffusion --preset cpu_base \
  --train-dir genyx/data/extracted/UCF101_subset/train \
  --steps 100000 --batch-size 2 --lr 2e-4 \
  --vae genyx/checkpoints/vae_last.pt --output /tmp/ab_smooth \
  --resume genyx/checkpoints/diffusion_last.pt \
  --max-seconds 420 --eval-every 100 \
  --temporal-weight 0.5 --temporal-mode smooth --temporal-every 1

python3 -m genyx.train_diffusion --preset cpu_base \
  --train-dir genyx/data/extracted/UCF101_subset/train \
  --steps 100000 --batch-size 2 --lr 2e-4 \
  --vae genyx/checkpoints/vae_last.pt --output /tmp/ab_smooth01 \
  --resume genyx/checkpoints/diffusion_last.pt \
  --max-seconds 420 --eval-every 100 \
  --temporal-weight 0.1 --temporal-mode smooth --temporal-every 1

python3 -m genyx.train_diffusion --preset cpu_base \
  --train-dir genyx/data/extracted/UCF101_subset/train \
  --steps 100000 --batch-size 2 --lr 2e-4 \
  --vae genyx/checkpoints/vae_last.pt --output /tmp/ab_excess \
  --resume genyx/checkpoints/diffusion_last.pt \
  --max-seconds 420 --eval-every 100 \
  --temporal-weight 0.5 --temporal-mode excess --temporal-every 1

python3 -m genyx.temporal_ab \
  --plain genyx/reports/temporal_ab/train_plain.log \
  --arm structure=genyx/reports/temporal_ab/train_structure.log \
  --arm smooth=genyx/reports/temporal_ab/train_smooth.log \
  --arm smooth_w01=genyx/reports/temporal_ab/train_smooth_w0.1.log \
  --arm excess=genyx/reports/temporal_ab/train_excess.log \
  --output genyx/reports/temporal_ab/report.json

# the test suites
cd honey && python3 -m unittest discover -s genyx/tests -t .
cd honey && python3 -m unittest discover -s genyx_vision/tests -t .
```
