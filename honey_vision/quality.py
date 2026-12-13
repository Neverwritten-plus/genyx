"""Quality presets: how hard the engine works and what happens to the frames.

A caller should not have to know that "realism" here means forty sampling
steps, a flicker pass and a two-times upscale. They pick a quality, and the
engine resolves that into concrete sampler settings and a refinement plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .refine import RefinePlan


@dataclass
class QualityPreset:
    """One named level of effort."""

    name: str
    label: str
    description: str
    steps: int
    guidance: float
    plan: RefinePlan = field(default_factory=RefinePlan)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "steps": self.steps,
            "guidance": self.guidance,
            "upscale": self.plan.upscale,
            "refine": self.plan.as_dict(),
        }


QUALITY_PRESETS: dict[str, QualityPreset] = {
    "draft": QualityPreset(
        name="draft",
        label="Draft",
        description="Fastest. Fewer sampling steps and no second pass.",
        steps=16,
        guidance=4.0,
    ),
    "standard": QualityPreset(
        name="standard",
        label="Standard",
        description="The default. Flicker suppression, a light sharpen and a gentle grade.",
        steps=30,
        guidance=5.0,
        plan=RefinePlan(
            temporal=0.30,
            sharpen=0.15,
            contrast=0.04,
            saturation=0.02,
        ),
    ),
    "cinematic": QualityPreset(
        name="cinematic",
        label="Cinematic",
        description="More sampling, a full grade and a two-times upscale.",
        steps=50,
        guidance=5.5,
        plan=RefinePlan(
            temporal=0.45,
            sharpen=0.30,
            contrast=0.07,
            saturation=0.04,
            warmth=0.03,
            vignette=0.12,
            upscale=2,
        ),
    ),
    "ultra": QualityPreset(
        name="ultra",
        label="Ultra",
        description="The heaviest pass: maximum sampling, grain and a two-times upscale.",
        steps=60,
        guidance=6.0,
        plan=RefinePlan(
            temporal=0.50,
            sharpen=0.40,
            contrast=0.09,
            saturation=0.05,
            warmth=0.04,
            vignette=0.15,
            grain=0.05,
            upscale=2,
        ),
    ),
    "custom": QualityPreset(
        name="custom",
        label="Custom",
        description="Whatever the caller asked for, with no second pass.",
        steps=30,
        guidance=5.0,
    ),
}


def get_quality(name: str) -> QualityPreset:
    if name not in QUALITY_PRESETS:
        raise KeyError(f"unknown quality {name!r}; available: {sorted(QUALITY_PRESETS)}")
    return QUALITY_PRESETS[name]


def describe_qualities() -> dict[str, dict]:
    """The quality table the web studio reads to build its selector."""

    return {name: preset.as_dict() for name, preset in QUALITY_PRESETS.items()}
