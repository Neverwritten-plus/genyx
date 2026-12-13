"""HONEY Vision: a practical video generation engine built on an open-weight foundation.

HONEY Vision is **not** a from-scratch model. It loads a pretrained video
diffusion foundation (Wan 2.1 by default), runs it with memory settings that
fit a free GPU, and fine-tunes it with LoRA. The from-scratch architecture
developed in this repository lives in the `honey` package and is untouched.

See `honey_vision/README.md` for the model comparison, the licences and the
attribution that has to travel with any output this engine produces.
"""

from .config import PRESETS, VisionConfig, get_config
from .registry import REGISTRY, ModelFacts, get_facts

__all__ = [
    "PRESETS",
    "VisionConfig",
    "get_config",
    "REGISTRY",
    "ModelFacts",
    "get_facts",
]
