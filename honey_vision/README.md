# HONEY Vision

HONEY Vision is the practical half of this project: a video generation engine
built on an **open-weight pretrained foundation**, with a memory-efficient
inference path, a LoRA fine-tuning recipe that fits a free GPU, a quality
harness that measures results instead of guessing, and a bridge into the
existing Video Studio.

> **Attribution, stated plainly.** The weights are not ours. HONEY Vision
> downloads a pretrained video diffusion model published by Alibaba
> (**Wan2.1**, Apache-2.0) and fine-tunes it. Anything this engine produces
> is a derivative of that model and inherits its licence. The from-scratch
> architecture developed in this repository is a separate thing and lives in
> [`../honey`](../honey) — see [`../honey/README.md`](../honey/README.md).

## Why a pretrained foundation

The from-scratch model in `honey/` proved the pipeline works — VAE, 3D U-Net,
diffusion schedule, classifier-free guidance, evaluation, a web studio — but
on two CPU cores it cannot learn photoreal appearance or reliable semantics.
Realistic text-to-video needs orders of magnitude more compute and data than a
free CPU sandbox can provide, and the honest engineering answer is to stand on
an open foundation and put the effort into the parts that are actually ours:
the fine-tuning recipe, the memory strategy, the evaluation harness and the
product surface.

## Model selection

The candidates were compared on the criteria that decide whether a model is
usable here: licence, memory floor on a free 16 GB GPU, quality, and whether
it can be fine-tuned there.

| model | licence | inference VRAM | LoRA training | quality | T2V | I2V |
|---|---|---|---|---|---|---|
| **Wan2.1-T2V-1.3B** (default) | **Apache-2.0** | 8.19 GB | DiffSynth recipe, rank 32 | VBench 83.96 | yes | no |
| Wan2.1-I2V-14B-480P | Apache-2.0 | ~13 GB (group offload) | DiffSynth scripts | Wan 14B: VBench 86.22 | no | yes |
| CogVideoX-2B | Apache-2.0 | 4 GB fp16 / 3.6 GB int8 | official diffusers script | no VBench published | yes | yes |
| LTX-Video 2B distilled | LTXV Open Weights | ~10 GB | official trainer, rank 32 | no VBench published | yes | yes |
| Mochi-1 | Apache-2.0 | 22 GB bf16 | none | not published | yes | no |
| HunyuanVideo 13B | custom (Tencent) | 45-60 GB | 8-GPU only | human eval 41.3% | yes | yes |
| Wan2.2 A14B | Apache-2.0 | 80 GB | none published | Wan-Bench 2.0 (images) | yes | yes |
| ZeroScope v2 | **CC-BY-NC-4.0** | 7.9 GB | community | none | yes | no |
| Stable Video Diffusion | community (non-commercial) | small | none | — | **no text control** | yes |

Sources: the model cards and repositories are listed in
[`registry.py`](registry.py), with the URL for every figure.

**Why Wan2.1-T2V-1.3B is the default:** it is the only candidate that is
permissive (Apache-2.0, no revenue threshold), strong enough to be worth
fine-tuning (VBench total 83.96) *and* small enough to infer and fine-tune on
a free 16 GB GPU (8.19 GB). The alternatives each fail one of those tests:

* **LTX-Video 2B** trains most easily and samples fastest, but its licence
  requires a paid agreement above 10M USD of annual revenue.
* **CogVideoX-2B** has the smallest memory footprint and the best-documented
  training script, but it is the oldest of the three and is locked to
  480x720 at 8 fps.
* **Mochi, HunyuanVideo 13B, Wan2.2 A14B and LTX-2** need 22-80 GB and are
  out of reach on a free GPU.
* **ZeroScope** is non-commercial and **Stable Video Diffusion cannot be
  controlled by text at all**, so neither can serve a text-to-video product.

Image-to-video is registered separately as `wan-14b-i2v`, which uses the same
pipeline family and the same LoRA recipe but needs ~90 GB of downloads and
minutes per clip on a T4.

## Image to video

A clip can start from a still frame instead of from nothing. The frame is
given to the sampler as the first image of the sequence, and the model
continues it into motion — the strongest way to keep a subject looking like
the subject.

From the command line:

```bash
python3 -m honey_vision.runner sample \
  --prompt "the wind moves the hair, a slow push in" \
  --image path/to/portrait.png \
  --output honey_vision/outputs/i2v.mp4
```

Over HTTP, the `image` field of a request carries either a path or a data
URL:

```bash
curl -X POST http://127.0.0.1:8765/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "the wind moves the hair, a slow push in",
       "image": "data:image/png;base64,iVBORw0KGgoAAA..."}'
```

The web studio has an upload button for the same thing.

When a frame is given the request is served by the image-to-video
foundation (`wan-14b-i2v`), because the text-to-video pipelines have no
image input at all and would fail inside diffusers with a message that says
nothing about the cause. Everything else about the request — the prompt
expansion, the quality preset, the refinement pass, the seed — behaves
exactly as it does for text-to-video.

## Install

HONEY Vision needs a newer torch than HONEY Core's CPU build, so keep the two
in separate environments:

```bash
pip install -r honey_vision/requirements-gpu.txt
```

## Before you run anything: preflight

```bash
python3 -m honey_vision.preflight --preset wan-1.3b-smoke
```

It checks the GPU and its compute capability, the precision the run will
actually use, the system RAM the offloaded text encoder needs, the free disk
for the weights, and the dependency stack. It exits non-zero when something
would block the run.

### Precision is chosen by the hardware, not by preference

`dtype: "auto"` resolves per machine:

| GPU | compute capability | format | why |
|---|---|---|---|
| T4 (Turing) | 7.5 | **FP16** | no native BF16; BF16 is emulated and slow |
| A100 / L4 / RTX 30-40 | 8.0+ | **BF16** | native BF16 tensor cores, no loss scaling |
| CPU | — | FP32 | correct, slow |

`select_precision()` reports the choice and the reason. Asking for BF16 on a
T4 is honoured by **downgrading to FP16** with a warning, not by silently
running an emulated kernel.

The numerically sensitive operations are validated separately:
`validate_sensitive_operations` checks that the flow-matching target
(`noise - latents`) stays inside the range of the chosen format and reports
the measured headroom, because an FP16 overflow there shows up as a NaN loss
several steps later rather than as an error.

## Getting the weights

```bash
python3 -m honey_vision.download --preset wan-1.3b-t2v --destination /content/models
```

The downloader plans before it fetches: it keeps the safetensors of one
precision and skips the duplicates in another, plus every alternative format
(`.bin`, `.pth`, ONNX) that this engine never loads. `--plan-only` prints
the plan without downloading anything.

## Inference

```bash
python3 -m honey_vision.runner status
python3 -m honey_vision.runner sample \
    --prompt "a basketball player drives to the hoop and dunks" \
    --output honey_vision/outputs/clip.mp4 --steps 30 --seed 0
```

The loader applies the memory strategy for the chosen preset: the
hardware-appropriate dtype, model CPU offload by default, VAE tiling, and
optional int8 or nf4 quantisation. Set `HONEY_VISION_MODEL_DIR` to a local
snapshot of the weights to avoid re-downloading them.

### Out of memory is recovered, not fatal

`generate_with_recovery` walks a ladder when a generation does not fit:
fewer sampling steps, then fewer frames, then a lower resolution, then int8
quantisation, then sequential offloading. Each fallback is recorded in the
report under `recoveries`, so a clip produced at a lower resolution than
asked for says so.

### Presets

| preset | resolution | frames | steps | purpose |
|---|---|---|---|---|
| `wan-1.3b-smoke` | 416x240 | 17 | 20 | the first thing to run: one prompt, a couple of minutes, small enough not to OOM |
| `wan-1.3b-t2v` | 832x480 | 49 | 30 | the benchmark configuration |
| `wan-1.3b-portrait` | 480x848 | 49 | 30 | vertical 9:16 |
| `wan-14b-i2v` | 832x480 | 49 | 30 | image-to-video, needs the image encoder |
| `cogvideox-2b` | 720x480 | 49 | 50 | the fallback with the best-documented training script |

## The realism layer

The sampler produces correct frames, not footage. Three things separate the
two, and HONEY Vision treats all three as part of the engine rather than as
post-processing someone else might do.

### The prompt is expanded, not just sent

A foundation model reads a sentence literally. "a cat" produces a cat on an
empty background, because the sentence never asked for a place, a lens, light
or texture. `honey_vision/prompt.py` expands the sentence with exactly those
things and nothing else: the user's subject stays first and untouched, and
the added clauses describe how that subject is seen.

```python
from honey_vision.prompt import enhance_prompt

enhance_prompt("a lighthouse at night in fog")
```

The profile is chosen from the subject — a portrait, a sports action, a
street, a night scene — and clauses the prompt already contains are not
repeated. Set `enhance_prompt=False` (or pass `--no-enhance`) to send the
sentence exactly as written.

### The negative prompt is never empty

Blur, watermarks, deformed faces, text on screen and flicker are all things
the model will happily produce if they are not ruled out. The defaults cover
them; a caller's own terms are added to them.

### The frames get a second pass

`honey_vision/refine.py` runs over the decoded frames on the CPU, in
milliseconds:

* **flicker removal** — the brightness of each frame is compared with the
  smooth trend of the clip and the deviation is removed, so a clip stops
  pulsing. Per-frame noise is then pulled towards the neighbours, but only
  where the picture is not moving.
* **a sharpen, a grade and a vignette** — the response a camera and a
  colourist would give it, not a flat frame.
* **an upscale** — a Lanczos resample, so the clip is presented at the size
  it is watched at without softening its edges. It cannot invent detail the
  model did not produce, but it does not throw away what was there.

The pass is chosen by the quality preset:

| quality | steps | guidance | the second pass |
|---|---|---|---|
| `draft` | 16 | 4.0 | none |
| `standard` | 30 | 5.0 | flicker, a sharpen, a gentle grade |
| `cinematic` | 50 | 5.5 | the same plus a full grade and a two-times upscale |
| `ultra` | 60 | 6.0 | the same plus grain and the heaviest sharpen |
| `custom` | as sent | as sent | none |

```bash
python3 -m honey_vision.runner sample \
    --prompt "a lighthouse at night in fog" \
    --quality cinematic --output honey_vision/outputs/clip.mp4
```

The web studio has the same selector, and the prompt the model actually
received is shown under the finished clip.

#### How the second pass is measured

Sharpness and motion are measured per pixel, so a clip that has been
upscaled cannot be compared with the clip it came from at face value: the
same picture spread over twice as many pixels has smaller gradients, and
looks softer to a metric that does not know it was scaled. The refined clip
is therefore measured after being downsampled back to the native resolution,
and that is the comparison the numbers are taken from. The upscaled numbers
are reported next to them, because they are the ones a viewer sees.

Measured over the real GPU clips in `outputs/remote/` with the `cinematic`
preset, at the native resolution:

| | motion (moving pixels) | sharpness | flicker | temporal consistency |
|---|---|---|---|---|
| raw | 0.5568 | 3.929 | 0.00214 | 0.9672 |
| refined | 0.5499 | 3.977 | 0.00212 | 0.9635 |
| change | −0.0069 | +0.048 | −0.00002 | −0.0037 |

The metrics are chosen so that a grade cannot pass as an improvement:

* **motion** is measured over the pixels that genuinely move, on a clip
  whose brightness and contrast have been normalised away. A contrast boost
  makes every pixel different and used to look like motion.
* **flicker** is measured over the pixels that never move, on a blurred
  clip. Grain and sensor noise used to look like flicker.

So the numbers say what actually happened: the pass adds a little
sharpness and removes a little flicker, and it pays for that with a little
motion and a little steadiness. A refinement that claimed to have added
detail to a clip would be claiming something the numbers do not support.

The motion figure is the fraction of the clip's contrast that moves, so it
is dimensionless and comparable between clips; the older "motion over all
pixels" figure is still reported in the JSON as `motion_all_pixels` for
anyone who wants it.

The measurement can be reproduced without a GPU at all, because it only
needs clips that already exist:

```bash
python3 -m honey_vision.analyse \
    --clips honey_vision/outputs/remote --refine cinematic --output honey_vision/reports
```

The report it writes is in `reports/refinement_cinematic.json`.

## Fine-tuning (LoRA)

```bash
# a dataset is a folder of class folders; the folder name is the caption
python3 -m honey_vision.dataset.write_metadata mydata

python3 -m honey_vision.finetune \
    --preset wan-1.3b-t2v \
    --data mydata \
    --steps 2000 --rank 32 --alpha 32 --learning-rate 1e-4 \
    --output honey_vision/checkpoints/lora \
    --mirror /content/drive/MyDrive/honey_vision
```

### Building the dataset

A clip without a caption teaches the model that those frames mean nothing, so
every clip needs one. When the footage is already organised by class, the
folder name is the caption and nothing else is needed:

```bash
python3 -m honey_vision.caption --videos mydata --folder-captions
```

When it is not, an image captioner reads three frames from each clip and
writes what it sees. The captions are short and describe the shot rather than
the movement, which is what the model has to learn:

```bash
python3 -m honey_vision.caption --videos mydata --output mydata/metadata.csv
```

The CSV is the format the trainer reads: a caption and the clip, relative to
the dataset root. A clip that cannot be decoded is skipped and reported
rather than stopping the run.

The captions should be checked once by eye before a run that costs hours. A
caption that describes the wrong thing is worse than no caption, because it
teaches the wrong thing confidently.

What the loop does to fit a 16 GB card:

* LoRA adapters on the transformer's attention and feed-forward projections
  only — the VAE and the text encoder stay frozen
* gradient checkpointing on the transformer
* bf16 autocast, with 8-bit Adam when `bitsandbytes` is available
* the text encoder runs once per caption and is cached
* the adapter, the optimiser state and the step counter are checkpointed
  together, so an interrupted run resumes instead of restarting
* `--mirror` keeps a second copy on persistent storage (Drive on Colab, a
  Kaggle output dataset)

### Measure the memory before training for hours

```bash
python3 -m honey_vision.finetune --preset wan-1.3b-t2v --data mydata \
    --memory-probe 3 --resolution 480 --frames 25
```

The probe runs a few steps and writes `memory_probe.json` with the peak VRAM,
the reserved VRAM, the resolution, the frame count and the seconds per step.
If the probe does not fit on the card, the real run would die at some random
later step instead.

## Measuring results

```bash
python3 -m honey_vision.evaluate \
    --videos outputs/clip_00.mp4 outputs/clip_01.mp4 \
    --prompts "a person playing basketball" "a person swimming"
```

The report contains, per clip and averaged:

| metric | what it measures |
|---|---|
| CLIP score | does the picture match the words |
| retrieval accuracy | does the clip match its own prompt better than the others |
| temporal consistency | do consecutive frames stay the same subject |
| motion | is anything actually moving |
| sharpness | are the edges crisp or mush |

Retrieval accuracy is the one to watch: a CLIP score can be high for a clip
that matches every prompt equally, and a loss-based gap can look flat even
when the model understands the caption.

## Benchmarking

```bash
# the 480p suite: six prompts, fixed seeds
python3 -m honey_vision.benchmark --preset wan-1.3b-t2v --suite standard --seeds 0,1,2

# vertical 9:16
python3 -m honey_vision.benchmark --preset wan-1.3b-portrait --suite portrait --seeds 0,1

# the cinematic suite in the register of The Last Signal
python3 -m honey_vision.benchmark --preset wan-1.3b-t2v --suite last_signal --seeds 0,1

# the same suite with a fine-tune, compared against the baseline run
python3 -m honey_vision.benchmark --preset wan-1.3b-t2v --suite standard \
    --adapter honey_vision/checkpoints/lora/adapter \
    --compare outputs/benchmark/baseline_standard_report.json
```

Every clip and its measurements are written the moment they exist, so a
disconnected notebook loses nothing. The comparison is paired on
(prompt, seed), so a difference is attributable to the adapter rather than to
luck.

The baseline run is validated before anything else is attempted:
`validate_baseline` refuses to continue unless real clips exist on disk with
frames in them. A fine-tune of a broken baseline is still broken, and the
falling loss hides it.

## Running against a free GPU

Not every machine has a GPU, and the claims in this README should not have to
wait for one. The credential-free Hugging Face ZeroGPU Spaces run Wan for
anybody with an internet connection, and this module drives one end to end.

```bash
# generate on a free GPU Space, then measure the clips it produced
python3 -m honey_vision.remote_run \
    --space upsampler/wan-2-2-5b-video --suite standard --seeds 0 --steps 4

# the same, with the refinement pass measured over the real clips
python3 -m honey_vision.remote_run \
    --space upsampler/wan-2-2-5b-video --suite standard --seeds 0 --steps 4 \
    --refine cinematic

# animate a still frame on an image-to-video Space
python3 -m honey_vision.remote_run \
    --space FanzCEO/WAMU-Merge-VisualEffects-WAN2.2-I2V-LIGHTNING \
    --suite standard --seeds 0 --steps 4 \
    --start-image honey_vision/outputs/remote/frame.png
```

Two details make this work against Spaces that were not written for it:

* **The argument order is read from the Space, not assumed.** Gradio takes a
  Space's arguments by position and every Space lays them out differently,
  so `remote_space.Endpoint.plan()` matches the labels the Space publishes
  (`Steps` or `Inference Steps`, `Output Height` or `Height`) against a table
  of intents. An argument the run does not care about is left at the Space's
  own default rather than given a nonsense value.
* **The Space's own extras are switched off.** The seed is fixed, the safe
  mode is on, and the automatic LoRA trigger is off, so the clip is the
  upstream model and nothing else.

The Space's own limits are respected too. A dropdown publishes the values it
accepts, so a request for 25 frames per second against a Space that offers
16, 32, 64 and 128 becomes the nearest one it offers rather than a
rejection. A slider is clamped to its own range. Without this a Space
rejects the run with a message about the *value*, which says nothing about
the fact that the argument order was right and the value was not.

An image-to-video Space is told so before it is asked to work: it needs a
starting frame, and the run says that rather than letting the Space answer
"Please upload an input image".

Every report records the upstream weights the Space serves. A clip from a
public Space is evidence about Wan, never about a HONEY-trained model, and
the report says so.

The ZeroGPU quota is per IP and shared, so a run can fail for lack of quota
rather than for lack of code. A Hugging Face token raises that limit; without
one the Spaces are used anonymously. The token is read from the environment
(`HF_TOKEN`) and is only ever sent as an `Authorization` header, never
written into a report:

```bash
export HF_TOKEN=hf_...
python3 -m honey_vision.remote_run --space upsampler/wan-2-2-5b-video --suite standard
```

When the quota is gone the Space says so, and that message is passed on
rather than being flattened into "no video path", because the two failures
need completely different responses.

#### One clip, for the web app

The benchmark above generates a whole suite, which is what a measurement
wants. The web app wants one clip for one prompt, so there is a separate
entry point for that:

```bash
python3 -m honey_vision.space_generate \
    --prompt "a basketball player drives to the hoop and dunks" \
    --output clip.mp4
```

The web app calls it through `POST /api/honey-vision/space`, and the tab
falls back to it automatically when the machine has no GPU. The clip it
returns says where it was made — the Space, the upstream weights and the
hardware — because a clip that cannot say where it ran is not evidence.

## Acceptance: turning a run into a verdict

A GPU session ends with files. The question that matters is whether those
files prove the engine works, and that question is answered by the artefacts,
not by how the run felt. The validator does it on any CPU:

```bash
python3 -m honey_vision.acceptance \
    --report outputs/benchmark/baseline_standard_report.json

# with a fine-tune, compared against its baseline
python3 -m honey_vision.acceptance \
    --report outputs/benchmark/baseline_standard_report.json \
    --tuned outputs/benchmark/tuned_standard_report.json
```

It checks nine things, and fails the run if any of them fails:

| check | what it refuses to accept |
|---|---|
| `clips_produced` | a run that reported no clips |
| `clips_on_disk` | clips that are missing or zero bytes |
| `frames_present` | clips with no frames in them |
| `moves` | a still image passed off as a video |
| `sharp` | a blank or noise-filled output |
| `temporally_consistent` | flicker or drift between frames |
| `prompt_aligned` | output that does not match the prompt |
| `above_chance_retrieval` | a model that cannot tell its own prompt from the others |
| `gpu_run` | a run with no GPU precision or no VRAM record |

It exits non-zero on failure and can write `acceptance.json` for the record.
The thresholds live at the top of `acceptance.py` and are stated there.

## Notebooks

| notebook | what it does |
|---|---|
| [`notebooks/honey_vision_infer_colab.ipynb`](notebooks/honey_vision_infer_colab.ipynb) | baseline inference on a free Colab T4: preflight, download, smoke test, validate, benchmark |
| [`notebooks/honey_vision_lora_colab.ipynb`](notebooks/honey_vision_lora_colab.ipynb) | baseline first, memory probe, then the LoRA run and the paired comparison |
| [`notebooks/honey_vision_lora_kaggle.ipynb`](notebooks/honey_vision_lora_kaggle.ipynb) | the same on Kaggle, where the disk is big enough for the weights |
| [`notebooks/honey_vision_colab_worker.ipynb`](notebooks/honey_vision_colab_worker.ipynb) | turn a Colab GPU into the web app's backend: runs `honey_vision.api` and publishes it through a free Cloudflare tunnel |
| [`notebooks/honey_vision_kaggle_worker.ipynb`](notebooks/honey_vision_kaggle_worker.ipynb) | the same on a Kaggle GPU (T4 x2), with the cache on Kaggle's local disk and no Drive needed |

The notebooks label their output: clips made before an adapter is applied are
the **unmodified upstream model's** output, and clips made after are the
**HONEY Vision fine-tune**. The two are never described as the same thing.

## Running the studio on your own Colab or Kaggle GPU

Colab and Kaggle each give roughly 30 GPU hours a week on the free tier, and
neither has inbound network. The worker notebooks solve both: they start the
reference server (`python3 -m honey_vision.api --device cuda`) on the GPU and
expose it through a **Cloudflare quick tunnel**, which needs no account and no
token.

1. Open `notebooks/honey_vision_colab_worker.ipynb` in Colab (set
   *Runtime → Change runtime type → T4 GPU*) or
   `notebooks/honey_vision_kaggle_worker.ipynb` on Kaggle (set
   *Accelerator → GPU T4 x2* and **Internet → on** in Notebook options).
2. **Run all.** It installs the GPU dependencies, clones the repo, starts the
   server, starts the tunnel, and prints a `https://….trycloudflare.com` URL.
3. In the studio's HONEY Vision tab, choose **Run on → Colab GPU**, paste the
   URL, and press **Test connection**. Then generate. The field accepts the
   Kaggle worker's URL too; Kaggle is the better fallback when Colab's GPU
   quota is used up.

The weights are **~29 GB** (the fp32 UMT5 text encoder is most of it), so the
notebook caches them on Colab's local disk, not on Drive — a free Drive is
15 GB and a download that runs out of room leaves a truncated `.safetensors`,
which the loader reports as `Error while deserializing header: header too
large`. If that error still appears, the loader clears the corrupt snapshot
and fetches it again on the next run.

The app reaches the worker through `POST /api/honey-vision/colab`, a thin
proxy. Generation is a **job**, not a blocking call: `POST /v1/jobs` returns
a `job_id` at once, the app polls `GET /v1/jobs/<id>`, and
`GET /v1/jobs/<id>/clip` returns the MP4 when it is done.

That shape is not a style choice. Cloudflare's edge closes any request that
produces no response for **100 seconds** and answers the caller with an HTTP
**524**. A 49-frame clip takes minutes on a T4, so a blocking `POST /v1/clip`
works on a LAN and dies over a tunnel — the 524 is the tunnel, not the model.
The job endpoints remove the ceiling because no single request lives long
enough to hit it. The blocking `/v1/clip` and `/v1/videos` endpoints are kept
for direct, local use.

The status route probes the worker's `/health` and reports it as a third
backend next to the free Space and HONEY Core; it never invents a backend, so
a URL that does not answer is reported as unreachable rather than used.

`/health` advertises a `features` list, and the notebook and the studio both
check it for `"jobs"`. Re-running a notebook cell restarts the server on the
same port, so an old process can otherwise keep answering: it would look
connected and then return a bare **404** on `POST /v1/jobs`. The start cell now
kills any previous worker and tunnel first, and both the notebook and **Test
connection** say "older build — restart the runtime" instead of failing with a
404 when the feature is missing.

The clip is generated on the Colab GPU from the **upstream open weights**.
When the trained adapter is on disk — on Kaggle it arrives as an attached
dataset, on Colab as a folder in `/content` — the worker serves the model
**with the adapter attached**, and the studio says so: the clip's model label
reads `Wan-AI/Wan2.1-T2V-1.3B-Diffusers + HONEY Vision adapter` instead of
the bare model name. A worker without the adapter serves the base model and
says that too, so the two are never confused.

Respect Colab's own terms and quotas: the free tier is for interactive use,
and a session that ends takes the tunnel URL with it — run the notebook again
and paste the new one.

### What has been checked on a real T4

* **The adapter handover is exact.** The LoRA is trained by `musubi-tuner`
  and served through diffusers, and that handover is where things break
  silently. The conversion in [`wan_lora.py`](wan_lora.py) was compared
  against diffusers' own `_convert_musubi_wan_lora_to_diffusers` on a T4: all
  600 tensors are bit-identical, all 300 target modules map onto real
  modules of the transformer, and generating the same clip both ways produces
  **identical frames** (maximum difference 0.0).
* **The base model and the adapter both make a real picture.** At 480x320 and
  33 frames on a T4 the base model produces a coherent scene that matches the
  prompt, and the adapter produces a coherent, visibly different one.
* **The server writes the picture it sampled.** The frames come back from
  diffusers as floats in 0..1; casting them straight to `uint8` produced a
  black clip with the right length and no error, which is the worst kind of
  failure. The conversion now scales them, a sampler that overflowed into
  NaNs is an error instead of a black video, and
  [`tests/test_api_clip.py`](tests/test_api_clip.py) reads the written file
  back to check it.
* **The weights are loaded once.** The pipeline is built per configuration
  and reused, so the second clip on a worker does not pay for reading tens of
  gigabytes of weights off the disk again.
* **A T4 has a ceiling.** Wan 1.3B samples comfortably at 832x480 for 49
  frames; the peak is about 13.5 GB of the 14.5 GB the card has. A larger
  request is not refused, it is recovered from: fewer frames, then a smaller
  frame, then less precision. The studio asks for the project's own shape at
  the model's own size and fits the clip into the project afterwards.

## Video Studio

The Next.js app exposes HONEY Vision on its own tab. The route calls
`python3 -m honey_vision.runner`, which owns the model paths and the licence
reporting; when no local model is installed the tab says so instead of
failing.

```
GET  /api/honey-vision/status   -> {"ready": false, "modelInstalled": false, ...}
POST /api/honey-vision          -> { prompt, quality, negativePrompt, steps, guidance, seed } -> video/mp4
```

The response carries the prompt the model actually received in the
`X-Honey-Prompt` header, and the quality it ran at in `X-Honey-Quality`.

## The inference contract

[`API.md`](API.md) describes the versioned interface HONEY Vision offers to
whatever will call it: the request and response shapes, the limits, the
error format, and the measurements every response carries.

It is a **contract, not an integration**. The ETERNYX Universe, the ETERNYX
Agent and NeverWritten are production platforms and nothing here touches
them. What exists is the specification and a reference server
(`python3 -m honey_vision.api`), so that when a platform is ready to call a
video engine the call does not have to be re-invented.

```bash
python3 -m honey_vision.api --prompt "a lighthouse at night" --width 480 --height 848
python3 -m honey_vision.api --host 0.0.0.0 --port 8765
```

## Honest limitations

* The foundation model is a **pretrained third-party model**. HONEY Vision is
  a fine-tuning and serving layer on top of it, not an independent model.
* The weights are gated by disk, not by money: the 1.3B diffusers repository is
  ~45 GB (the umT5-XXL text encoder is more than half of it). Kaggle sessions
  have the room; Colab sessions may need the weights on Drive or an
  attachment.
* Fine-tuning teaches the model a style, subject, motion pattern or caption
  vocabulary. It does not turn a 1.3B model into a 14B one.
* The fine-tuning objective for Wan is flow matching, which is what the Wan
  release itself uses; CogVideoX uses epsilon prediction. Both are
  implemented, but only the Wan path has been exercised against real weights.
* Published VBench numbers belong to the upstream model, not to a fine-tune
  of it. The numbers that matter for this project are the ones the harness
  produces after a fine-tune, and they are written next to the adapter.
* **The local engine has not yet run on a GPU.** The code here has been
  checked against the tests and the contract, but the first real Wan
  inference on this machine, and its VRAM numbers, still come from a Colab
  or Kaggle session. Real GPU output does exist: the free Hugging Face
  ZeroGPU Spaces described below have generated the clips in
  `outputs/remote/`, and the refinement pass has been measured on them. The
  acceptance validator is what turns any session into a verdict either way:
  it cannot be argued with, only run.

## Tests

```bash
python3 -m unittest discover -s honey_vision/tests -t .
```

The suite covers the parts that do not need a GPU: the registry and its
licence metadata, the config presets, the LoRA target-module resolution, the
dataset metadata round trip, the training objective maths, the quality
metrics, the precision policy, the preflight checks, the download plan, the
out-of-memory ladder, the benchmark comparison, the API contract and the
acceptance validator — including that the validator rejects a missing clip, a
still image, a blank output, a flickering output, a prompt-agnostic model and
a CPU run.

It also covers the realism layer: that the prompt expander keeps the subject
and does not repeat itself, that the negative prompt covers the cheap
artefacts, that the quality presets are ordered by effort, that the flicker
pass removes jitter without smearing motion, that the upscale keeps the
picture and that the captioner writes one row per clip and survives a broken
file.

And the remote GPU path: that the Space host name is built correctly, that
the argument plan follows the labels a Space publishes, that an argument the
run does not want keeps the Space's default, that the automatic LoRAs are
switched off, and that a report never describes an upstream model as a
HONEY-trained one.
