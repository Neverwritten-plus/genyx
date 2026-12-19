"""A loss that makes the caption matter, not just the picture.

The diffusion loss asks the model to predict the noise in a noisy clip.
That is a good loss for a video model and a weak one for a *text* model:
the cheapest way to reduce it is to ignore the caption entirely and learn
the average clip, and on a small corpus that is exactly what happens. The
measurement shows it — the caption-retrieval accuracy sits at chance
while the loss falls.

This module adds the missing term. For a batch, the model is run twice on
the *same* noisy latent with the *same* noise: once with the caption that
belongs to the clip, and once with a caption that belongs to a different
clip. The loss rewards the model for making the correct caption the
better explanation of the noise, and penalises it for preferring the
wrong one.

That is a ranking loss over the model's own predictions, so it asks for
no labels beyond the pairing the dataset already has. It is the direct
training-time counterpart of the retrieval measurement, which makes the
two comparable: if the retrieval accuracy does not move, the term is not
doing what it claims.

The term costs a second forward and backward pass, so it is applied to a
fraction of the steps rather than to all of them. The fraction is a
config value, and the trainer reports how often the term was applied.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pair_captions(context: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """A permutation of the batch in which no caption keeps its own clip.

    A shift by one is enough as long as the batch is larger than one, and
    it is what makes the wrong caption a caption of a *different* clip
    rather than a random string.
    """

    batch = context.shape[0]
    if batch < 2:
        return context

    shift = int(torch.randint(1, batch, (1,), generator=generator).item())
    return torch.roll(context, shifts=shift, dims=0)


def _paired_predictions(
    unet,
    noisy: torch.Tensor,
    t: torch.Tensor,
    context: torch.Tensor,
    wrong_context: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the model on the correct and wrong captions in one pass.

    The two captions share the same noisy latent, so they can be stacked into
    a single batch of twice the size. On CPU that is noticeably cheaper than
    two separate calls — the same work, but half the kernel launches — and it
    is mathematically identical to running them one after the other.
    """

    batch = noisy.shape[0]
    paired_noisy = torch.cat([noisy, noisy], dim=0)
    paired_t = torch.cat([t, t], dim=0)
    paired_context = torch.cat([context, wrong_context], dim=0)
    output = unet(paired_noisy, paired_t, paired_context)
    return output[:batch], output[batch:]


def caption_binding_loss(
    unet,
    noisy: torch.Tensor,
    t: torch.Tensor,
    context: torch.Tensor,
    target: torch.Tensor,
    margin: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """How much the correct caption beats the wrong one.

    The returned value is the *violation* of the ranking: zero when the
    correct caption already predicts the noise better than the wrong one
    by at least `margin`, and positive when it does not. Lower is better.
    The per-clip losses are compared, not the batch means, because a
    batch mean can hide a clip whose caption was ignored.
    """

    wrong_context = pair_captions(context, generator)

    prediction, wrong_prediction = _paired_predictions(
        unet, noisy, t, context, wrong_context
    )

    per_clip = ((prediction - target) ** 2).flatten(start_dim=1).mean(dim=1)
    wrong_per_clip = ((wrong_prediction - target) ** 2).flatten(start_dim=1).mean(dim=1)

    # softplus keeps the gradient smooth around the point where the two
    # captions are equally good. The sign matters: the term must fall to
    # zero as the correct caption pulls ahead of the wrong one.
    return F.softplus(margin + per_clip - wrong_per_clip).mean()


def binding_accuracy(
    unet,
    noisy: torch.Tensor,
    t: torch.Tensor,
    context: torch.Tensor,
    target: torch.Tensor,
    generator: torch.Generator | None = None,
) -> float:
    """The share of clips whose own caption predicts the noise better.

    This is the same question the retrieval measurement asks, asked on the
    training batch rather than on a held-out one, so the training log can
    show whether the term is working while it is running.
    """

    wrong_context = pair_captions(context, generator)

    with torch.no_grad():
        prediction, wrong_prediction = _paired_predictions(
            unet, noisy, t, context, wrong_context
        )

        per_clip = ((prediction - target) ** 2).flatten(start_dim=1).mean(dim=1)
        wrong_per_clip = ((wrong_prediction - target) ** 2).flatten(start_dim=1).mean(dim=1)

    return float((per_clip < wrong_per_clip).float().mean())
