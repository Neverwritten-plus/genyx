"""Rich captions for the training corpus.

The captions that ship with UCF101 are bare action names ("Basketball dunk").
They are enough to *label* a clip but not enough to *condition* on: every clip
of a class shares one string, so the network can satisfy the loss by learning
the marginal appearance of the class and ignoring the prompt. That is exactly
what the caption-retrieval measurement showed: a top-1 accuracy of one in ten,
which is chance.

What the network needs is a caption that states the things a viewer would
actually notice — who is in frame and what they are doing. This module writes
each action several ways, all of them *true* of every clip of that class:

    "a person applies lipstick to their lips"
    "a woman puts on lipstick"
    "someone applies lip colour to their mouth"

Paraphrasing rather than adding detail matters. Appending random words such as
"wide shot" or "moving quickly" would put a claim in the caption that the
pixels do not support, and the network would learn that half the prompt is
noise. Paraphrases of one fact stay on the fact, so the varied wording
teaches the network that the *meaning* is what matters — which is what lets a
user's own wording work at inference time.

`caption_for` returns one paraphrase per clip, chosen deterministically from
the clip's own path, so a given clip keeps the same caption between epochs. A
caption that changed under the model would teach it that the prompt is noise.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

# Every way of saying what each UCF101 class shows. All of the paraphrases of
# one class describe the same event; they differ only in wording.
ACTION_PARAPHRASES: dict[str, tuple[str, ...]] = {
    "ApplyEyeMakeup": (
        "a person applies eye makeup with a brush",
        "a woman applies eye makeup",
        "someone puts makeup on their eyes",
        "a person applies eyeshadow to their eyelid",
        "a person reapplies their eye makeup",
    ),
    "ApplyLipstick": (
        "a person applies lipstick to their lips",
        "a woman puts on lipstick",
        "someone applies lip colour to their mouth",
        "a person paints their lips with lipstick",
        "a person reapplies lipstick",
    ),
    "Archery": (
        "an archer draws a bowstring and looses an arrow",
        "a person shoots an arrow with a bow",
        "an archer aims at a target and releases the string",
        "a person pulls a bowstring back to shoot",
        "a person fires an arrow at a target",
    ),
    "BabyCrawling": (
        "a baby crawls across the floor on hands and knees",
        "a baby moves forward by crawling",
        "an infant crawls along the ground",
        "a baby pulls itself along the floor",
        "a baby learns to crawl",
    ),
    "BalanceBeam": (
        "a gymnast balances and poses on a balance beam",
        "a person performs a routine on a balance beam",
        "a gymnast walks along a narrow beam",
        "a person holds a pose standing on a beam",
        "a gymnast turns and poses on the beam",
    ),
    "BandMarching": (
        "a marching band plays while the members march in step",
        "musicians in uniform march and play their instruments",
        "a band marches forward playing",
        "a group of players march together in formation",
        "a marching band performs on the move",
    ),
    "BaseballPitch": (
        "a pitcher winds up and throws the baseball",
        "a baseball player pitches the ball to the batter",
        "a pitcher delivers a pitch toward home plate",
        "a player throws a fastball",
        "a pitcher raises his leg and releases the ball",
    ),
    "Basketball": (
        "a player dribbles and passes the basketball on court",
        "a basketball player moves with the ball",
        "a player handles the basketball during a game",
        "a person dribbles the basketball",
        "a basketball player passes the ball to a teammate",
    ),
    "BasketballDunk": (
        "a basketball player leaps up and dunks the ball into the hoop",
        "a player jumps and stuffs the ball through the basket",
        "a basketball player hangs on the rim after a dunk",
        "a player elevates and dunks the ball down into the hoop",
        "a person dunks the basketball",
    ),
    "BenchPress": (
        "a lifter lies on a bench and presses a barbell upward",
        "a person pushes a barbell up while lying on a bench",
        "a weightlifter performs a bench press",
        "a person lifts the barbell above their chest",
        "a bodybuilder presses weights on a bench",
    ),
}


def action_name(path: Path) -> str:
    """The CamelCase action name of a UCF101-style filename.

    `v_BasketballDunk_g14_c06.avi` gives "BasketballDunk".
    """

    stem = path.stem
    stem = re.sub(r"^v_", "", stem)
    stem = re.sub(r"_g\d+_c\d+$", "", stem)
    stem = re.sub(r"\.\w+$", "", stem)
    return stem.replace("_", "")


def _split_words(name: str) -> list[str]:
    parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+|\d+", name)
    return [word.lower() for word in parts]


def _hash_choice(path: Path, salt: str, modulus: int) -> int:
    digest = hashlib.sha256(f"{salt}:{path.name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % modulus


def _fallback_paraphrases(name: str) -> tuple[str, ...]:
    """Paraphrases for a class the table does not know about."""

    words = _split_words(name)
    if not words:
        return ("a person moving",)
    phrase = " ".join(words)
    subject = "a person" if words[0] not in ("a", "the") else phrase
    action = phrase if subject == "a person" else phrase
    return (
        f"a person performs {action}",
        f"someone does {action}",
        f"a person is doing {action}",
        f"{subject} {action}",
        f"a clip of {action}",
    )


def paraphrases_for(name: str) -> tuple[str, ...]:
    """Every paraphrase of one class."""

    return ACTION_PARAPHRASES.get(name) or _fallback_paraphrases(name)


def caption_for(path: Path) -> str:
    """A descriptive caption for one clip, stable across epochs."""

    name = action_name(path)
    options = paraphrases_for(name)
    return options[_hash_choice(path, "caption", len(options))]


def all_caption_variants() -> list[str]:
    """Every caption the corpus can produce.

    The CLIP text statistics are fitted on this set, so it has to cover the
    captions the model actually sees — including the paraphrases.
    """

    variants: list[str] = []
    for name in sorted(ACTION_PARAPHRASES):
        variants.extend(ACTION_PARAPHRASES[name])
    return variants
