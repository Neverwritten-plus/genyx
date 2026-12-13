"""The cinematic contract: camera direction that a model can be told.

A prompt that says "a woman smiles" describes a subject. It does not
describe a *shot*, and the difference is most of what separates a clip that
looks like a frame from a clip that looks like a scene. Directors have
vocabulary for this — dolly in, rack focus, over the shoulder, handheld —
and so does a video model, but the model's vocabulary has to be spelled out
in words.

This module turns a camera instruction into that vocabulary:

    "dolly in"      -> "slow push in, camera moves forward toward the subject"
    "rack focus"    -> "focus pulls from the foreground to the background"
    "handheld"      -> "handheld camera with slight natural shake"

Every expansion respects three rules:

* the user's subject and action are never touched — only the camera and the
  light around them are described;
* an instruction the prompt already contains is not repeated;
* an instruction the model does not know is left alone and reported, rather
  than being silently dropped.

`CINEMATIC` holds the vocabulary; `expand_cinematic` applies it;
`parse_cinematic` reads a prompt and reports what it found, which is what
the studio shows the user.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Camera moves. Each entry says how the move is described to a model.
CINEMATIC: dict[str, str] = {
    "dolly in": "slow push in, the camera moves forward toward the subject",
    "dolly out": "slow pull back, the camera moves away from the subject",
    "dolly": "smooth dolly move, the camera tracks along a straight line",
    "tracking": "tracking shot, the camera follows the subject from the side",
    "pan": "smooth pan, the camera rotates horizontally to follow the action",
    "tilt": "tilt, the camera rotates vertically",
    "orbit": "orbiting camera move, the camera circles the subject",
    "crane": "crane shot, the camera rises above the subject",
    "handheld": "handheld camera, slight natural shake and imperfect framing",
    "steadicam": "steadicam shot, smooth floating movement with no shake",
    "static": "locked-off static camera, the frame does not move",
    "aerial": "aerial drone shot, high angle looking down",
    "drone": "drone shot, high aerial perspective",
    "zoom": "slow zoom in on the subject",
    "whip pan": "fast whip pan, a blur of motion across the frame",
    "rack focus": "focus pulls from the foreground to the background",
    "shallow focus": "shallow depth of field, the subject sharp and the background soft",
    "deep focus": "deep focus, everything from foreground to horizon is sharp",
    "over the shoulder": "over the shoulder shot, the frame looks past one subject to another",
    "low angle": "low angle shot, the camera looks up at the subject",
    "high angle": "high angle shot, the camera looks down at the subject",
    "dutch angle": "dutch angle, the horizon is tilted",
    "close-up": "close-up, the frame is filled by the subject's face",
    "wide shot": "wide shot, the subject is small in the frame",
    "medium shot": "medium shot, the subject is framed from the waist up",
    "two shot": "two shot, two subjects framed together",
    "point of view": "point of view shot, the camera sees exactly what the subject sees",
    "profile": "profile shot, the subject is seen from the side",
    "backlit": "backlit subject, a rim of light separates them from the background",
    "silhouette": "the subject is a silhouette against a bright background",
    "golden hour": "golden hour light, warm low sun with long soft shadows",
    "blue hour": "blue hour light, cool twilight with soft even illumination",
    "hard light": "hard directional light, sharp defined shadows",
    "soft light": "soft diffused light, no harsh shadow edges",
    "practical light": "motivated practical lighting from a lamp in the scene",
    "neon": "neon lighting, saturated coloured glow",
    "candlelight": "candlelight, warm flickering light from below",
    "moonlight": "moonlight, cool dim blue light",
    "window light": "soft window light as the key",
    "night": "night scene, dark background with the subject lit",
    "daylight": "bright natural daylight",
    "overcast": "overcast daylight, soft even light with no hard shadow",
}

#: The canonical term each phrase maps to. A phrase that is already in the
#: prompt counts as its canonical term, so "a push in" and "a dolly in" are
#: one instruction rather than two.
SYNONYMS: dict[str, str] = {
    "push in": "dolly in",
    "push-in": "dolly in",
    "pull back": "dolly out",
    "pull-back": "dolly out",
    "pull out": "dolly out",
    "zoom in": "zoom",
    "pan left": "pan",
    "pan right": "pan",
    "tilt up": "tilt",
    "tilt down": "tilt",
    "truck": "tracking",
    "dolly shot": "dolly",
    "handheld shot": "handheld",
    "steadicam shot": "steadicam",
    "locked off": "static",
    "locked-off": "static",
    "shallow depth of field": "shallow focus",
    "shallow depth-of-field": "shallow focus",
    "bokeh": "shallow focus",
    "ots": "over the shoulder",
    "over-the-shoulder": "over the shoulder",
    "close up": "close-up",
    "mid shot": "medium shot",
    "pov": "point of view",
    "backlit subject": "backlit",
    "rim light": "backlit",
    "golden-hour": "golden hour",
    "blue-hour": "blue hour",
    "moonlit": "moonlight",
    "night time": "night",
    "at night": "night",
    "in the day": "daylight",
    "sunlight": "daylight",
    "overcast light": "overcast",
    "cloudy": "overcast",
}

#: Instructions that are always worth adding, because they are almost never
#: written by hand and every shot looks better with them.
IMPLICIT: tuple[str, ...] = ("natural motion blur",)

#: The things a camera cannot be asked to do in a text prompt.
UNSUPPORTED: tuple[str, ...] = (
    "camera shake to match footsteps",
    "match the previous shot's camera",
    "continue the previous shot",
)


@dataclass
class CinematicResult:
    """What the contract did to one prompt."""

    original: str
    expanded: str
    applied: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "original": self.original,
            "expanded": self.expanded,
            "applied": list(self.applied),
            "unknown": list(self.unknown),
        }


def _known_terms(text: str) -> list[str]:
    """The camera instructions the prompt contains, in canonical form.

    Each instruction is counted once, however many ways it was phrased: a
    prompt that says "push in" is asking for the dolly in, and describing it
    twice would tell the model the same thing twice.
    """

    lowered = text.lower()
    found: list[str] = []
    for phrase, canonical in SYNONYMS.items():
        if phrase in lowered and canonical in CINEMATIC and canonical not in found:
            found.append(canonical)
    for term in CINEMATIC:
        if term in lowered and term not in found:
            found.append(term)
    return found


def parse_cinematic(prompt: str) -> dict:
    """Report the camera direction a prompt already carries."""

    known = _known_terms(prompt or "")
    return {
        "terms": known,
        "shot_size": next(
            (t for t in ("close-up", "medium shot", "wide shot", "two shot") if t in known),
            None,
        ),
        "movement": next(
            (
                t
                for t in (
                    "dolly in",
                    "dolly out",
                    "dolly",
                    "tracking",
                    "pan",
                    "tilt",
                    "orbit",
                    "crane",
                    "handheld",
                    "steadicam",
                    "static",
                    "aerial",
                    "drone",
                    "zoom",
                )
                if t in known
            ),
            None,
        ),
        "lighting": next(
            (
                t
                for t in (
                    "golden hour",
                    "blue hour",
                    "hard light",
                    "soft light",
                    "practical light",
                    "neon",
                    "candlelight",
                    "moonlight",
                    "window light",
                    "backlit",
                    "silhouette",
                    "daylight",
                    "overcast",
                    "night",
                )
                if t in known
            ),
            None,
        ),
        "focus": next(
            (t for t in ("rack focus", "shallow focus", "deep focus") if t in known),
            None,
        ),
    }


def expand_cinematic(
    prompt: str,
    profile_clauses: tuple[str, ...] = (),
    add_implicit: bool = True,
) -> CinematicResult:
    """Add camera direction to a prompt without touching the subject.

    `profile_clauses` are the clauses the style profile wants to add. They
    are added *after* the camera terms, so the camera direction reads as the
    most important instruction, which is what it is.
    """

    base = (prompt or "").strip()
    if not base:
        return CinematicResult(original="", expanded="")

    lowered = base.lower()
    known = _known_terms(base)
    clauses = [base.rstrip(".")]

    for term in known:
        description = CINEMATIC.get(term)
        if description and description not in base:
            clauses.append(description)

    for clause in profile_clauses:
        if clause and clause.lower() not in lowered:
            clauses.append(clause)

    if add_implicit:
        for clause in IMPLICIT:
            if clause.lower() not in lowered:
                clauses.append(clause)

    # An instruction the model has no word for cannot be written down. It is
    # reported so the user learns it was dropped rather than guessing why
    # the shot did not come out the way they asked.
    unknown = [
        phrase
        for phrase in UNSUPPORTED
        if phrase.split()[0] in lowered and phrase not in lowered
    ]

    return CinematicResult(
        original=base,
        expanded=", ".join(clauses),
        applied=known,
        unknown=unknown,
    )


def camera_only(clauses: tuple[str, ...]) -> tuple[str, ...]:
    """The camera-and-light clauses of a style profile, in order."""

    return tuple(clause for clause in clauses if clause)
