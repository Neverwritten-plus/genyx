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

## Install

HONEY Vision needs a newer torch than HONEY Core's CPU build, so keep the two
in separate environments:

```bash
pip install -r honey_vision/requirements-gpu.txt
```

## Inference

```bash
python3 -m honey_vision.runner status
python3 -m honey_vision.runner sample \
    --prompt "a basketball player drives to the hoop and dunks" \
    --output honey_vision/outputs/clip.mp4 --steps 30 --seed 0
```

The loader applies the memory strategy for the chosen preset: bf16 weights,
model CPU offload by default, VAE tiling, and optional int8 or nf4
quantisation (`--quantization`). Set `HONEY_VISION_MODEL_DIR` to a local
snapshot of the weights to avoid re-downloading them.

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

## Notebooks

| notebook | what it does |
|---|---|
| [`notebooks/honey_vision_infer_colab.ipynb`](notebooks/honey_vision_infer_colab.ipynb) | baseline inference on a free Colab T4: download, generate, measure |
| [`notebooks/honey_vision_lora_colab.ipynb`](notebooks/honey_vision_lora_colab.ipynb) | LoRA fine-tune on your own videos, with before/after metrics |
| [`notebooks/honey_vision_lora_kaggle.ipynb`](notebooks/honey_vision_lora_kaggle.ipynb) | the same on Kaggle, where the disk is big enough for the weights |

## Video Studio

The Next.js app exposes HONEY Vision on its own tab. The route calls
`python3 -m honey_vision.runner`, which owns the model paths and the licence
reporting; when no local model is installed the tab says so instead of
failing.

```
GET  /api/honey-vision/status   -> {"ready": false, "modelInstalled": false, ...}
POST /api/honey-vision          -> { prompt, steps, guidance, seed } -> video/mp4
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

## Tests

```bash
python3 -m unittest discover -s honey_vision/tests -t .
```

The suite covers the parts that do not need a GPU: the registry and its
licence metadata, the config presets, the LoRA target-module resolution, the
dataset metadata round trip, the training objective maths and the quality
metrics.
