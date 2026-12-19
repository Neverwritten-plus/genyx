"""Turning a sentence into a description a video model can render.

A foundation model reads the prompt literally. "a cat" produces a cat on a
blank background, because nothing in the sentence asked for a place, a lens,
light or texture. A photoreal result needs the things a camera operator would
have chosen anyway: where the shot is, what the lens does, how the light falls
and what the surfaces look like.

The expansion here is deterministic and free. It never invents a new subject:
the user's sentence stays first and untouched, and the added clauses only
describe how that subject is seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: The artefacts that make a generated clip read as cheap footage.
REALISM_KILLERS = (
    "blurry",
    "out of focus",
    "low resolution",
    "pixelated",
    "jpeg artifacts",
    "oversaturated",
    "washed out",
    "flat lighting",
    "harsh flash",
    "plastic skin",
    "waxy skin",
    "deformed",
    "distorted face",
    "extra limbs",
    "melted features",
    "text",
    "watermark",
    "logo",
    "subtitle",
    "frame border",
    "duplicate subject",
    "static image",
    "flicker",
)


@dataclass
class StyleProfile:
    """How a particular kind of shot is described."""

    name: str
    shot: str
    lens: str
    lighting: str
    movement: str
    texture: str
    palette: str
    keywords: tuple[str, ...] = field(default_factory=tuple)


PROFILES: dict[str, StyleProfile] = {
    "portrait": StyleProfile(
        name="portrait",
        shot="medium close-up, subject centred, eyes on the lens",
        lens="85mm portrait lens, shallow depth of field",
        lighting="soft key light with gentle rim light, natural skin rendering",
        movement="subtle handheld drift, slight breathing motion",
        texture="real skin texture with pores, fine hair detail, realistic skin subsurface scattering",
        palette="natural skin tones, gentle warm highlights",
        keywords=("face", "portrait", "woman", "man", "person", "girl", "boy", "smile", "close-up"),
    ),
    "sports": StyleProfile(
        name="sports",
        shot="dynamic tracking shot, subject in motion",
        lens="35mm wide lens, fast shutter motion blur on the background",
        lighting="bright directional daylight, crisp shadows",
        movement="smooth tracking camera following the action, natural body motion",
        texture="detailed skin and fabric weave, realistic sweat and dust",
        palette="natural daylight colour, punchy but accurate contrast",
        keywords=("basketball", "football", "soccer", "run", "jump", "drive", "sport", "race", "swim"),
    ),
    "landscape": StyleProfile(
        name="landscape",
        shot="wide establishing shot, deep perspective",
        lens="24mm wide lens, everything sharp from foreground to horizon",
        lighting="golden hour sunlight with long soft shadows",
        movement="slow cinematic dolly, gentle atmospheric movement",
        texture="fine detail in foliage, stone and water, realistic volumetric haze",
        palette="rich natural greens and warm amber light",
        keywords=("mountain", "forest", "city", "street", "landscape", "ocean", "field", "sky"),
    ),
    "product": StyleProfile(
        name="product",
        shot="clean studio shot, object filling the frame",
        lens="100mm macro lens, controlled depth of field",
        lighting="softbox lighting with a defined specular highlight",
        movement="slow turntable rotation, perfectly steady camera",
        texture="crisp material detail, realistic micro-texture and reflections",
        palette="neutral colour with a single warm accent",
        keywords=("bottle", "watch", "phone", "shoe", "product", "gadget", "perfume"),
    ),
    "night": StyleProfile(
        name="night",
        shot="low-key shot, subject lit against a dark background",
        lens="50mm lens, controlled falloff into shadow",
        lighting="motivated practical light, soft bounce, deep but readable shadows",
        movement="slow steady push in, natural motion",
        texture="real material response to low light, fine grain in the shadows",
        palette="cool shadows against warm practical lights",
        keywords=("night", "lighthouse", "neon", "streetlight", "lamp", "moon", "dark", "fog"),
    ),
    "interior": StyleProfile(
        name="interior",
        shot="medium shot inside the room, eye level",
        lens="35mm lens, natural perspective",
        lighting="window light as the key, warm practical fill",
        movement="slow steadicam drift through the space",
        texture="real surfaces: wood grain, fabric weave, ceramic glaze",
        palette="warm neutrals with soft daylight",
        keywords=("room", "kitchen", "office", "cafe", "studio", "house", "hallway"),
    ),
}

#: The fallback when nothing in the prompt suggests a special kind of shot.
DEFAULT_PROFILE = "landscape"

#: Clauses that only help if the user did not already write them.
SHARED_CLAUSES = (
    ("photorealistic", "photorealistic"),
    ("physically based", "physically based rendering"),
    ("4k", "high detail"),
    ("film grain", "subtle film grain"),
    ("natural", "natural motion blur"),
)


def choose_profile(prompt: str) -> StyleProfile:
    """Pick the profile that matches the prompt."""

    text = prompt.lower()
    best = PROFILES[DEFAULT_PROFILE]
    best_score = 0
    for profile in PROFILES.values():
        score = sum(1 for keyword in profile.keywords if keyword in text)
        if score > best_score:
            best = profile
            best_score = score
    return best


def mentions(prompt: str, phrase: str) -> bool:
    """Whether the prompt already says something equivalent to `phrase`."""

    return phrase.lower() in prompt.lower()


def enhance_prompt(prompt: str, profile: str | None = None) -> str:
    """Expand a prompt into a description with camera, light and texture.

    The user's sentence is kept as the first clause, so the subject is never
    changed. Clauses the prompt already contains are not repeated.
    """

    base = (prompt or "").strip()
    if not base:
        return ""

    if profile is not None and profile != "none":
        chosen = PROFILES.get(profile, PROFILES[DEFAULT_PROFILE])
    else:
        chosen = choose_profile(base)

    clauses: list[str] = [base.rstrip(".")]
    for candidate in (
        chosen.shot,
        chosen.lens,
        chosen.lighting,
        chosen.movement,
        chosen.texture,
        chosen.palette,
    ):
        if candidate and not mentions(base, candidate):
            clauses.append(candidate)

    for phrase, clause in SHARED_CLAUSES:
        if not mentions(base, phrase):
            clauses.append(clause)

    return ", ".join(clauses)


def default_negative_prompt(extra: str = "") -> str:
    """The negative prompt that keeps the cheap artefacts out of the clip."""

    parts = list(REALISM_KILLERS)
    for item in (extra or "").split(","):
        cleaned = item.strip().lower()
        if cleaned and cleaned not in parts:
            parts.append(cleaned)
    return ", ".join(parts)


def describe_prompt(prompt: str) -> dict:
    """Report what the expander chose, for the UI and the run reports."""

    profile = choose_profile(prompt)
    enhanced = enhance_prompt(prompt)
    return {
        "profile": profile.name,
        "original": (prompt or "").strip(),
        "enhanced": enhanced,
        "addedCharacters": max(0, len(enhanced) - len((prompt or "").strip())),
    }
