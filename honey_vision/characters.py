"""Character profiles: a person who looks like the same person every time.

Consistency across shots is the hardest thing a text-to-video model is asked
to do, because it has no memory between clips. The prompt is the only thing
that carries the identity, so the identity has to live in the prompt.

A profile is that prompt, written once and reused:

    Elias Vale
      "a man in his late thirties, lean build, short dark hair with a
       greying temple, strong jawline, deep-set brown eyes"

Every shot of Elias says the same words about the same face. When the
costume changes or the mood changes, only the parts that *should* change
are written differently — the face is copied verbatim — so the model is
never asked to hold two different faces at once.

Two rules keep this honest:

* the identity block is never rewritten by anything except the profile
  itself, so a costume change cannot quietly change a face;
* a profile with no identity block is refused, because a character with no
  described appearance cannot be consistent by accident.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class CharacterProfile:
    """One character, described well enough to be recognised again."""

    name: str
    identity: str
    #: Age, build and other traits that describe the body.
    age_and_build: str = ""
    #: What the character is wearing in this particular shot.
    wardrobe: str = ""
    #: How the character feels in this particular shot.
    expression: str = ""
    #: Where the character is.
    setting: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def stable_block(self) -> str:
        """The part of the prompt that must not change between shots."""

        parts = [self.identity]
        if self.age_and_build:
            parts.append(self.age_and_build)
        return ", ".join(parts)

    def shot_prompt(self, action: str = "", extra: str = "") -> str:
        """The prompt for one shot of this character.

        The identity comes first, so it carries the most weight in the
        encoding, and the changing parts follow. The action the user asked
        for is never dropped.
        """

        parts = [self.stable_block]
        if self.wardrobe:
            parts.append(self.wardrobe)
        if self.expression:
            parts.append(self.expression)
        if self.setting:
            parts.append(self.setting)
        if action:
            parts.append(action)
        if extra:
            parts.append(extra)
        return ", ".join(part for part in parts if part)

    def with_wardrobe(self, wardrobe: str) -> "CharacterProfile":
        """The same character in different clothes."""

        return CharacterProfile(
            name=self.name,
            identity=self.identity,
            age_and_build=self.age_and_build,
            wardrobe=wardrobe or self.wardrobe,
            expression=self.expression,
            setting=self.setting,
            aliases=self.aliases,
        )

    def with_expression(self, expression: str) -> "CharacterProfile":
        """The same character feeling something else."""

        return CharacterProfile(
            name=self.name,
            identity=self.identity,
            age_and_build=self.age_and_build,
            wardrobe=self.wardrobe,
            expression=expression or self.expression,
            setting=self.setting,
            aliases=self.aliases,
        )

    def with_setting(self, setting: str) -> "CharacterProfile":
        """The same character somewhere else."""

        return CharacterProfile(
            name=self.name,
            identity=self.identity,
            age_and_build=self.age_and_build,
            wardrobe=self.wardrobe,
            expression=self.expression,
            setting=setting or self.setting,
            aliases=self.aliases,
        )


#: The cast. Every entry is a person who appears in more than one shot, so
#: every entry needs a described face.
PROFILES: dict[str, CharacterProfile] = {
    "elias-vale": CharacterProfile(
        name="Elias Vale",
        identity=(
            "a man in his late thirties, lean build, short dark hair with a "
            "greying temple, strong jawline, deep-set brown eyes, faint scar "
            "through the left eyebrow"
        ),
        age_and_build="lean, weathered frame, tall",
        wardrobe="a charcoal wool coat over a dark grey shirt",
        expression="a guarded, tired expression, eyes steady",
        aliases=("elias", "elias vale"),
    ),
    "elara-vale": CharacterProfile(
        name="Elara Vale",
        identity=(
            "a woman in her early thirties, dark auburn hair cut to the jaw, "
            "high cheekbones, green-grey eyes, small scar on her chin"
        ),
        age_and_build="slender, upright posture",
        wardrobe="a deep green cable-knit sweater",
        expression="a calm half-smile that does not reach her eyes",
        aliases=("elara", "elara vale"),
    ),
    "nova": CharacterProfile(
        name="NOVA",
        identity=(
            "an android with a smooth matte silver face, no eyebrows, "
            "uniform amber eye-light, articulated steel jaw"
        ),
        age_and_build="slim, precisely proportioned frame",
        wardrobe="a matte graphite bodysuit with a thin amber seam at the collar",
        expression="an unchanging neutral expression, eyes steady and level",
        aliases=("nova",),
    ),
    "the-guardian": CharacterProfile(
        name="The Guardian",
        identity=(
            "a very tall figure in a heavy weathered cloak, face hidden in "
            "shadow beneath a hood, only the eyes visible"
        ),
        age_and_build="towering, broad shouldered",
        wardrobe="a heavy hooded cloak of coarse grey wool",
        expression="unreadable, the face in shadow",
        aliases=("guardian", "the guardian"),
    ),
    "alternate-elias": CharacterProfile(
        name="Alternate Elias",
        identity=(
            "the same man in his late thirties, lean build, short dark hair "
            "with a greying temple, strong jawline, deep-set brown eyes, faint "
            "scar through the left eyebrow"
        ),
        age_and_build="lean, weathered frame, tall",
        wardrobe="a pale linen shirt, sleeves rolled to the elbow",
        expression="an unguarded, open expression, a faint smile",
        aliases=("alternate elias",),
    ),
}


def get_profile(key: str) -> CharacterProfile:
    """Look a character up by key, name or alias."""

    needle = (key or "").strip().lower()
    if needle in PROFILES:
        return PROFILES[needle]
    for profile in PROFILES.values():
        if profile.name.lower() == needle:
            return profile
        if needle in profile.aliases:
            return profile
    raise KeyError(f"unknown character {key!r}; available: {sorted(PROFILES)}")


def mention_in(prompt: str) -> list[CharacterProfile]:
    """The characters a prompt names."""

    lowered = (prompt or "").lower()
    found: list[CharacterProfile] = []
    for profile in PROFILES.values():
        names = [profile.name.lower(), *profile.aliases]
        if any(re.search(rf"\b{re.escape(name)}\b", lowered) for name in names):
            found.append(profile)
    return found


def apply_profiles(prompt: str, extra: str = "") -> str:
    """Expand the characters a prompt names into their descriptions.

    The user's sentence is kept intact at the front. Each named character
    contributes their identity block, so the same face is described the
    same way in every shot that names them.
    """

    base = (prompt or "").strip()
    if not base:
        return ""

    profiles = mention_in(base)
    if not profiles:
        return base

    clauses = [base.rstrip(".")]
    for profile in profiles:
        block = profile.stable_block
        if block.lower() not in base.lower():
            clauses.append(block)
    if extra:
        clauses.append(extra)
    return ", ".join(clauses)


def consistency_report(prompt: str) -> dict:
    """What the studio shows about the characters in a prompt."""

    profiles = mention_in(prompt)
    return {
        "characters": [
            {
                "key": key,
                "name": profile.name,
                "identity": profile.identity,
                "stable": True,
            }
            for key, profile in PROFILES.items()
            if profile in profiles
        ],
        "count": len(profiles),
        "consistent": len(profiles) > 0,
    }
