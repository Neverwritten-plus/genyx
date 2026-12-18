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
# one class describe the same event; they differ only in wording. The table
# itself lives in its own module because it covers all 101 classes.
from .ucf101_paraphrases import UCF101_PARAPHRASES

ACTION_PARAPHRASES: dict[str, tuple[str, ...]] = dict(UCF101_PARAPHRASES)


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
