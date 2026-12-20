"""The temporal-consistency term of the training loss.

The flicker in a generated clip is the model's own: the decoder reproduces
the footage's motion faithfully, and the sampled clip flickers *more* than
the footage does (§2.3.2 of the benchmark). The fix therefore belongs in the
training loss, not in the sampler — a lower guidance scale hides the
flicker by flattening the motion along with it.

Two terms are available, and they answer different questions.

**Structure.** The prediction is asked to reproduce the *temporal
differences* of the real clip. The difference between two neighbouring
frames of the clean latent is what the motion is; if the prediction invents
extra difference that is not in the footage, the term charges it for it.
This is the term to use when the model is inventing movement.

**Smoothness.** The prediction is asked not to *curve* along time. Real
motion is slow — a person turning has a smoothly changing latent — while
flicker is fast, and the second difference separates the two: a linearly
moving clip has a second difference of nearly zero, and a flickering one has
a large one. This is the term to use when the model is oscillating around
the right answer.

**Excess.** Only the difference the prediction *adds* is charged. The
structure term penalises every deviation from the footage's differences,
including the model moving less than the footage does, and the measurement
in §2.3.3 of the benchmark shows what that costs: the structure mode makes
the flicker *worse*. The excess mode asks for the difference to be no
larger than the real one, and leaves a model that moves less alone, which
is the behaviour a flicker fix wants.

Both are computed on the *predicted clean sample*, not on the noise. The
noise is different in every frame by construction — the schedule draws it
that way — so asking the noise prediction to be smooth would ask the model
to learn a schedule that is not the one it is trained against.

The clean-sample estimate is only trustworthy when there is not much noise
in it: recovering x0 from a noisy latent divides by the square root of the
signal, and at a high timestep that division is enormous. The trainer
therefore uses the per-sample values and applies the term only where the
estimate holds together.
"""

from __future__ import annotations

import torch

#: The modes `temporal_consistency_loss` understands.
MODES = ("structure", "smooth", "excess")

#: The largest magnitude a latent is expected to reach. The sampler clamps
#: its clean-sample estimate to the same range before decoding it, so the
#: estimate used by this term lives in the same world.
CLIP_RANGE = 8.0


def temporal_consistency_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mode: str = "structure",
    reduction: str = "mean",
) -> torch.Tensor:
    """The temporal-consistency term for one clip.

    `predicted` and `target` are the predicted and the true clean latents,
    both shaped (batch, channels, frames, height, width). The loss is a
    mean over every element, so it is on the same scale as the diffusion
    loss and can be added to it with a weight.

    With ``reduction="none"`` one value per clip comes back, so the caller
    can use only the clips whose estimate is trustworthy.
    """

    if mode not in MODES:
        raise ValueError(f"unknown temporal mode {mode!r}; use one of {MODES}")
    if reduction not in ("mean", "none"):
        raise ValueError(f"unknown reduction {reduction!r}; use 'mean' or 'none'")

    if predicted.shape[2] < 2:
        # A single frame has no time axis to be smooth along.
        zero = predicted.new_zeros(())
        return zero if reduction == "mean" else predicted.new_zeros(predicted.shape[0])

    if mode == "structure":
        predicted_difference = predicted[:, :, 1:] - predicted[:, :, :-1]
        target_difference = target[:, :, 1:] - target[:, :, :-1]
        per_sample = (predicted_difference - target_difference).pow(2).mean(
            dim=(1, 2, 3, 4)
        )
    elif mode == "excess":
        # Only the difference the prediction *adds* is charged. A model that
        # moves less than the footage does is not penalised, because damping
        # the motion is the trade the sampler-level fixes already make and
        # the one this term exists to avoid.
        predicted_difference = predicted[:, :, 1:] - predicted[:, :, :-1]
        target_difference = target[:, :, 1:] - target[:, :, :-1]
        excess = (
            predicted_difference.abs() - target_difference.abs()
        ).clamp(min=0.0)
        per_sample = excess.pow(2).mean(dim=(1, 2, 3, 4))
    else:
        # The second difference: how much the frame-to-frame change itself
        # changes. Slow movement scores near zero; a flicker does not.
        first = predicted[:, :, 1:] - predicted[:, :, :-1]
        second = first[:, :, 1:] - first[:, :, :-1]
        per_sample = second.pow(2).mean(dim=(1, 2, 3, 4))

    if reduction == "none":
        return per_sample
    return per_sample.mean()
