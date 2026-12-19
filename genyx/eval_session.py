"""The held-out evaluation a training run performs at intervals.

Four questions are asked of the model on clips it has never seen, and each
one is a different failure mode:

* **prompt adherence** — does the picture match the words? Measured with
  CLIP: the similarity between the sampled frames and the prompt.
* **temporal consistency** — does the clip move smoothly, or does it
  flicker? Measured from the difference between neighbouring frames.
* **visual quality** — is there any detail in the frames at all?
* **generalisation** — does the model still recognise the action when it
  has never seen this footage? Measured with the retrieval test, which asks
  the model to pick the right caption for a held-out clip.

The retrieval test is the one that decides which checkpoint is kept, because
it is the sharpest of the four: it settles in a few dozen clips whether the
model reads the prompt at all.

Sampling is what makes this expensive: it needs a full diffusion sampling
run per prompt. The number of prompts is therefore small and fixed, and the
same ones are used every time, so two runs are compared on the same ground.
"""

from __future__ import annotations

import torch

from .metrics import ClipAligner, temporal_consistency, visual_quality

#: The prompts the evaluation samples from. They are the held-out classes
#: of the corpus, so the evaluation measures generalisation rather than
#: memorisation. The list is fixed so every evaluation is comparable.
EVAL_PROMPTS = (
    "a person applies eye makeup with a brush",
    "a person shoots an arrow with a bow",
    "a baby crawls across the floor on hands and knees",
    "a person plays a guitar on a stage",
    "a person does a cartwheel on the grass",
    "a person rides a horse at a gallop",
    "a woman applies lipstick to her lips",
    "a person swings a baseball bat at a ball",
)


def build_eval_prompts(count: int = 32, offset: int = 0) -> tuple[str, ...]:
    """A deterministic spread of prompts taken from the wording table.

    The eight fixed prompts above are what the training loop evaluates on,
    because every evaluation is a full sampling run and the loop runs one
    every few hundred steps. A benchmark wants more than eight prompts
    before it treats a number as a score, so this builds a wider set: the
    classes of the corpus are taken in a fixed order and spread evenly
    across it, and every prompt is the first wording of its class.

    The same arguments always give the same prompts, so two runs are
    compared on the same ground.
    """

    from .data.ucf101_paraphrases import UCF101_PARAPHRASES

    classes = sorted(UCF101_PARAPHRASES)
    if not classes or count <= 0:
        return ()
    step = max(len(classes) // max(count, 1), 1)
    picked: list[str] = []
    index = offset % len(classes)
    while len(picked) < count and len(picked) < len(classes):
        wordings = UCF101_PARAPHRASES[classes[index]]
        if wordings:
            picked.append(wordings[0])
        index = (index + step) % len(classes)
    return tuple(picked)


def sample_frames(
    unet,
    vae,
    diffusion,
    text_encoder,
    device,
    prompt: str,
    cfg,
    steps: int = 8,
    guidance_scale: float = 2.0,
    seed: int = 0,
    latent_stats=None,
    denormalize: bool = True,
) -> "torch.Tensor | None":
    """Sample one clip and return its frames as (T, 3, H, W) in [-1, 1].

    The latents are put back into the VAE's own space before the decoder
    sees them, because the sampler works in normalised latent space.
    `denormalize=False` reproduces the pipeline as it was before that
    transform was applied, which is what the before/after comparison in
    the benchmark report measures.
    """

    was_training = unet.training
    unet.eval()
    try:
        # The sampler draws its noise from the global generator, so the seed
        # is set on it. The same prompt therefore samples the same clip
        # every time, which is what makes two evaluations comparable.
        torch.manual_seed(seed)
        context = text_encoder.encode_to_device([prompt], device)
        shape = (
            1,
            vae.latent_channels,
            max(cfg.data.frames // cfg.vae.temporal_downsample, 1),
            max(cfg.data.resolution // cfg.vae.spatial_downsample, 1),
            max(cfg.data.resolution // cfg.vae.spatial_downsample, 1),
        )
        latents = diffusion.ddim_sample(
            unet,
            shape,
            device,
            context=context,
            guidance_scale=guidance_scale,
            steps=steps,
            uncond_context=text_encoder.null_embedding.to(device),
        )
        # The sampler works in normalised latent space, so the latents are
        # put back into the VAE's space before the decoder sees them.
        from .sample import decode_latents

        if latent_stats is None:
            from .evaluate import resolve_latent_stats

            latent_stats = resolve_latent_stats(device)
        if latent_stats is not None and denormalize:
            mean, std = latent_stats
            video = decode_latents(vae, latents, device, mean, std)
        else:
            video = decode_latents(vae, latents, device)
        # The decoder returns (B, C, T, H, W); one clip is (C, T, H, W), and
        # the metrics want the frames first.
        return video[0].permute(1, 0, 2, 3)
    except Exception as error:  # a sample must never kill a training run
        print(f"[genyx] sampling failed: {error}", flush=True)
        return None
    finally:
        unet.train(was_training)


def evaluate(
    unet,
    vae,
    diffusion,
    text_encoder,
    device,
    cfg,
    eval_dataset=None,
    prompts=EVAL_PROMPTS,
    aligner: ClipAligner | None = None,
    steps: int = 8,
    latent_stats=None,
):
    """Measure the model on the prompts and on the held-out clips.

    Returns a dictionary of measurements. A measurement that could not be
    taken is `None` rather than a guess, so a missing number is visible
    instead of quietly wrong.
    """

    results: dict[str, object] = {
        "clip_alignment": None,
        "consistency": None,
        "motion": None,
        "flicker": None,
        "sharpness": None,
        "contrast": None,
        "blank": None,
        "retrieval_top1": None,
        "retrieval_mean_rank": None,
        "text_gap": None,
    }

    aligner = aligner or ClipAligner()
    alignments: list[float] = []
    consistencies: list[float] = []
    motions: list[float] = []
    flickers: list[float] = []
    sharpness: list[float] = []
    contrasts: list[float] = []
    blanks: list[float] = []

    for index, prompt in enumerate(prompts):
        frames = sample_frames(
            unet,
            vae,
            diffusion,
            text_encoder,
            device,
            prompt,
            cfg,
            steps=steps,
            seed=1000 + index,
            latent_stats=latent_stats,
        )
        if frames is None:
            continue
        array = frames.detach().float().cpu().numpy()
        array = (array + 1.0) / 2.0  # [-1, 1] -> [0, 1]
        array = (array * 255.0).clip(0, 255).astype("uint8")
        array = array.transpose(0, 2, 3, 1)  # (T, H, W, 3)

        consistency = temporal_consistency(array)
        quality = visual_quality(array)
        consistencies.append(consistency["consistency"])
        motions.append(consistency["motion"])
        flickers.append(consistency["flicker"])
        sharpness.append(quality["sharpness"])
        contrasts.append(quality["contrast"])
        blanks.append(quality["blank"])

        alignment = aligner.score(array, prompt)
        if alignment is not None:
            alignments.append(alignment)

    def mean(values):
        return float(sum(values) / len(values)) if values else None

    results["clip_alignment"] = mean(alignments)
    results["consistency"] = mean(consistencies)
    results["motion"] = mean(motions)
    results["flicker"] = mean(flickers)
    results["sharpness"] = mean(sharpness)
    results["contrast"] = mean(contrasts)
    results["blank"] = mean(blanks)

    if eval_dataset is not None and hasattr(eval_dataset, "samples"):
        from .evaluate import caption_retrieval, conditional_gap

        try:
            retrieval = caption_retrieval(
                unet,
                vae,
                text_encoder,
                diffusion,
                eval_dataset,
                device,
                count=cfg.train.eval_count,
                latent_stats=latent_stats,
            )
            results["retrieval_top1"] = retrieval["top1_accuracy"]
            results["retrieval_mean_rank"] = retrieval["mean_rank"]
            results["retrieval_clips"] = retrieval["clips"]
            results["retrieval_chance"] = retrieval["chance"]
        except Exception as error:
            print(f"[genyx] retrieval failed: {error}", flush=True)

        try:
            gap = conditional_gap(
                unet,
                vae,
                text_encoder,
                diffusion,
                eval_dataset,
                device,
                count=max(6, cfg.train.eval_count // 4),
                latent_stats=latent_stats,
            )
            results["text_gap"] = gap["gap"]
        except Exception as error:
            print(f"[genyx] text gap failed: {error}", flush=True)

    return results


def score_of(results: dict, metric: str) -> float | None:
    """The value of the metric the best checkpoint is chosen by."""

    value = results.get(metric)
    if value is None:
        return None
    return float(value)
