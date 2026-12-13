"""Screenplay to production graph.

A screenplay is a script: scene headings, character names, dialogue and
camera notes. A video model wants something else: a list of shots, each one
a prompt that can be generated on its own, and each one aware of the shot
before it.

This module parses the screenplay and builds that list. The parser is
deliberately simple — a screenplay in the standard format is regular
enough to read with a regular expression, and a complicated parser would
only be harder to trust:

    INT. LIGHTHOUSE — NIGHT
    Elias looks out at the black water.
    ELIAS
        We are not the first.

becomes two shots: one for the establishing view with Elias in it, one for
Elias alone saying the line.

What the parser produces is a *production graph*: the shots in order, the
character each shot needs, the camera direction the script asks for, and
what each shot must match from the one before it. The continuity link is
the part that matters for a video model with no memory: shot 2 is told
what shot 1 looked like, so the model is asked for one scene rather than
two.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .characters import PROFILES, get_profile
from .cinematic import expand_cinematic, parse_cinematic

#: `INT. LIGHTHOUSE — NIGHT` and its variants.
SCENE_HEADING = re.compile(
    r"^\s*(?P<type>INT|EXT|INT/EXT|I/E)\.?\s+(?P<place>.+?)\s*[-\u2013\u2014]\s*(?P<time>.+?)\s*$",
    re.IGNORECASE,
)

#: A character name on its own line, in capitals.
CHARACTER_NAME = re.compile(r"^\s*(?P<name>[A-Z][A-Z0-9 .'\-]{1,30})\s*$")

#: A line of dialogue or a parenthetical.
DIALOGUE = re.compile(r"^\s*(?P<text>[A-Z][^\n]{2,})$")

#: Camera directions, which a screenplay puts in its own line.
CAMERA_NOTE = re.compile(
    r"^\s*(?P<text>(?:CUT TO|CLOSE ON|WIDE|POV|PUSH IN|PULL BACK|PAN|TILT|"
    r"DOLLY|TRACKING|HANDHELD|STATIC|AERIAL|DRONE|RACK FOCUS|ZOOM)[^\n]*)$",
    re.IGNORECASE,
)

#: Parentheticals, which are direction rather than speech.
PARENTHETICAL = re.compile(r"^\s*\((?P<text>[^)]+)\)\s*$")

#: Words that look like a character name but are not.
NOT_CHARACTERS = {
    "CUT TO",
    "FADE IN",
    "FADE OUT",
    "INT",
    "EXT",
    "CONTINUOUS",
    "LATER",
    "THE END",
}


@dataclass
class Shot:
    """One shot of the production."""

    index: int
    scene: str
    heading: str
    action: str = ""
    character: str | None = None
    dialogue: str = ""
    camera: str = ""
    continuity_from: str = ""
    prompt: str = ""

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "scene": self.scene,
            "heading": self.heading,
            "action": self.action,
            "character": self.character,
            "dialogue": self.dialogue,
            "camera": self.camera,
            "continuity_from": self.continuity_from,
            "prompt": self.prompt,
        }


@dataclass
class Production:
    """The whole screenplay, parsed into shots."""

    shots: list[Shot] = field(default_factory=list)
    scenes: list[str] = field(default_factory=list)
    characters: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def duration_estimate(self) -> float:
        """A rough shot count in seconds, at a typical four seconds a shot."""

        return round(len(self.shots) * 4.0, 1)

    def as_dict(self) -> dict:
        return {
            "shots": [shot.as_dict() for shot in self.shots],
            "scenes": list(self.scenes),
            "characters": list(self.characters),
            "warnings": list(self.warnings),
            "shot_count": len(self.shots),
            "duration_estimate": self.duration_estimate,
        }


def _looks_like_name(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 32:
        return False
    if stripped.upper() in NOT_CHARACTERS:
        return False
    if not stripped.isupper():
        return False
    # A name has a capital letter and a space; a shouted sentence has
    # several words and usually a verb.
    words = stripped.split()
    if len(words) > 4:
        return False
    return True


def parse_screenplay(text: str) -> Production:
    """Parse a screenplay into a production graph.

    The parser is a small state machine. Action lines accumulate into the
    shot being built; a character cue starts a new shot and everything that
    follows is that character's dialogue; a camera note starts a new shot as
    well. A blank line ends a run of dialogue, so the next action line is
    treated as action again.
    """

    production = Production()
    lines = (text or "").splitlines()

    scene = ""
    heading = ""
    shot: Shot | None = None
    pending_character: str | None = None
    action_buffer: list[str] = []
    in_dialogue = False

    def flush_action() -> None:
        nonlocal shot, action_buffer
        if shot is not None and action_buffer:
            shot.action = " ".join(action_buffer).strip()
        action_buffer = []

    def new_shot() -> Shot:
        nonlocal shot, action_buffer
        flush_action()
        index = len(production.shots)
        created = Shot(
            index=index,
            scene=scene,
            heading=heading,
            continuity_from=production.shots[-1].heading if production.shots else "",
        )
        production.shots.append(created)
        shot = created
        return created

    for line in lines:
        if not line.strip():
            # A blank line ends a run of dialogue.
            if in_dialogue:
                in_dialogue = False
                pending_character = None
            continue

        heading_match = SCENE_HEADING.match(line)
        if heading_match:
            flush_action()
            place = heading_match.group("place").strip()
            time = heading_match.group("time").strip()
            scene = f"{place} - {time}"
            heading = line.strip()
            if scene not in production.scenes:
                production.scenes.append(scene)
            shot = None
            pending_character = None
            in_dialogue = False
            continue

        camera_match = CAMERA_NOTE.match(line)
        if camera_match:
            current = new_shot()
            current.camera = camera_match.group("text").strip()
            pending_character = None
            in_dialogue = False
            continue

        if PARENTHETICAL.match(line):
            current = shot or new_shot()
            current.action = (current.action + " " + line.strip()).strip()
            continue

        if _looks_like_name(line):
            name = line.strip()
            if name not in production.characters:
                production.characters.append(name)
            pending_character = name
            current = new_shot()
            current.character = name
            in_dialogue = True
            continue

        if in_dialogue and shot is not None:
            shot.dialogue = (shot.dialogue + " " + line.strip()).strip()
            continue

        if shot is None:
            shot = new_shot()
        action_buffer.append(line.strip())

    flush_action()

    known_names = {profile.name.lower() for profile in PROFILES.values()}
    known_aliases = {
        alias.lower() for profile in PROFILES.values() for alias in profile.aliases
    }
    for entry in production.shots:
        entry.prompt = build_shot_prompt(entry)
        if entry.character:
            lowered = entry.character.lower()
            if lowered not in known_names and lowered not in known_aliases:
                production.warnings.append(
                    f"shot {entry.index + 1}: '{entry.character}' has no character "
                    "profile, so their appearance is not held consistent"
                )

    return production


def build_shot_prompt(shot: Shot) -> str:
    """The prompt that generates one shot."""

    parts: list[str] = []

    profile = None
    if shot.character:
        try:
            profile = get_profile(shot.character)
        except KeyError:
            profile = None

    if profile is not None:
        parts.append(profile.stable_block)
    elif shot.action:
        parts.append(shot.action)

    if shot.scene:
        parts.append(shot.scene)

    if shot.camera:
        cinematic = expand_cinematic(shot.camera)
        parts.append(cinematic.expanded)

    if shot.dialogue:
        parts.append(f"speaking: {shot.dialogue}")

    if not parts and shot.heading:
        parts.append(shot.heading)

    return ", ".join(part for part in parts if part)


def shot_camera_profile(shot: Shot) -> dict:
    """The camera direction the script asked for, in parsed form."""

    return parse_cinematic(shot.camera or shot.action)


def continuity_chain(shot: Shot, production: Production) -> list[Shot]:
    """The shots that must match this one, newest first."""

    index = shot.index
    chain: list[Shot] = []
    for step in range(1, 4):
        previous = index - step
        if previous < 0:
            break
        chain.append(production.shots[previous])
    return chain
