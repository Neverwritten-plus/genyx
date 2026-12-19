"""Environment variables and state directories, old names and new.

The project was renamed from HONEY to GENYX.  The environment variables and
the directories under the user's home that the tools read and write were
renamed with it, but the old names are still in scripts, in Colab notebooks
and in the muscle memory of everyone who set this up.

So the new name wins and the old name is the fallback:

    GENYX_COLAB_URL  ->  HONEY_COLAB_URL
    GENYX_STATE_DIR  ->  HONEY_STATE_DIR

The state directories are read from both places, and written to the new one,
so a machine that already has a saved Colab URL keeps it.
"""

from __future__ import annotations

import os
from pathlib import Path

#: The environment variables the tools read, and the name each one used to
#: have.
ENVIRONMENT_VARIABLES = {
    "GENYX_THREADS": "HONEY_THREADS",
    "GENYX_VISION_MODEL_DIR": "HONEY_VISION_MODEL_DIR",
    "GENYX_COLAB_URL": "HONEY_COLAB_URL",
    "GENYX_STATE_DIR": "HONEY_STATE_DIR",
    "GENYX_RUN_TOKEN": "HONEY_RUN_TOKEN",
    "GENYX_PYTHON": "HONEY_PYTHON",
}


def env_var(name: str, default: str = "") -> str:
    """The value of an environment variable, new name first.

    ``name`` is the new name.  When it is not set the old name is tried, so
    an existing setup keeps working without being changed.
    """

    value = os.environ.get(name)
    if value is not None and value.strip():
        return value.strip()

    legacy = ENVIRONMENT_VARIABLES.get(name)
    if legacy:
        value = os.environ.get(legacy)
        if value is not None and value.strip():
            return value.strip()

    return default


def state_dir() -> Path:
    """The directory the machine's own state is kept in.

    The new location is ``~/.cache/genyx``.  When it is empty the legacy
    directory is used instead, so a machine that already has state in it
    does not start again from nothing.
    """

    configured = env_var("GENYX_STATE_DIR")
    if configured:
        return Path(configured).expanduser()

    home = Path.home()
    new = home / ".cache" / "genyx"
    legacy = home / ".cache" / "honey"
    if not new.exists() and legacy.exists():
        return legacy
    return new


def legacy_state_dir() -> Path:
    """The directory the state used to be kept in."""

    return Path.home() / ".cache" / "honey"
