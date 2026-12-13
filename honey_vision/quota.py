"""Remember whether the shared free GPU quota is spent.

The ZeroGPU Spaces are free to call, but the quota they draw on is shared
per machine, and it runs out. When it runs out the Space answers with a
message saying so, and that message is the whole of the failure: the request
was well formed, the machine simply has no GPU minutes left.

That fact is worth keeping. A status check that only asks the Space whether
it is up will happily say yes while the quota is spent, and a studio that
believes it will offer a backend that cannot produce anything. So the outcome
of a run is written down here, and the status reads it back.

The state lives in the user's cache directory rather than in the repository,
because it describes the machine and not the code, and because it must never
end up in a commit.

Usage:
    from honey_vision.quota import note_exhausted, note_success, quota_state

    quota_state("upsampler/wan-2-2-5b-video")
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

#: Where the state is kept.
STATE_PATH = Path(
    os.environ.get("HONEY_STATE_DIR")
    or (Path.home() / ".cache" / "honey" / "quota.json")
)

#: How long a recorded failure is trusted before it is tried again, in
#: seconds. The quota is refilled over time, so a failure that is a quarter
#: of an hour old is not treated as a statement about the present.
TTL_SECONDS = 900

#: The phrases a Space uses when the quota is spent.
QUOTA_MARKERS = (
    "exceeded your zerogpu runs limit",
    "zerogpu runs limit",
    "you have exceeded your quota",
    "quota exceeded",
)


def is_quota_message(message: str) -> bool:
    """Whether a Space's complaint is about the quota rather than the request."""

    text = (message or "").lower()
    return any(marker in text for marker in QUOTA_MARKERS)


def _read() -> dict:
    try:
        data = json.loads(STATE_PATH.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(state: dict) -> None:
    try:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(json.dumps(state, indent=1))
    except OSError:
        pass


def note_exhausted(space_id: str, message: str = "") -> None:
    """Record that the quota for this Space is spent."""

    state = _read()
    state[space_id] = {
        "exhausted": True,
        "at": time.time(),
        "message": (message or "")[:400],
    }
    _write(state)


def note_success(space_id: str) -> None:
    """Record that the Space answered, so its quota is not spent.

    The entry is kept rather than removed, because "the quota was spent and
    then it was not" is worth saying: it tells the reader that the quota
    moves, and that the path is worth trying again.
    """

    state = _read()
    state[space_id] = {
        "exhausted": False,
        "at": time.time(),
        "message": "",
    }
    _write(state)


def quota_state(space_id: str) -> dict:
    """What is known about the quota for this Space.

    The answer holds ``known`` (whether anything has been recorded),
    ``exhausted`` (whether the quota was spent recently enough to believe)
    and ``message`` (the Space's own words, when it gave any).
    """

    entry = _read().get(space_id)
    if not isinstance(entry, dict):
        return {"known": False, "exhausted": False, "message": ""}

    age = time.time() - float(entry.get("at", 0))
    was_exhausted = bool(entry.get("exhausted"))
    exhausted = was_exhausted and age < TTL_SECONDS

    return {
        "known": True,
        "exhausted": exhausted,
        # A recorded failure that is too old to trust is stale: nothing has
        # proved that the quota came back, and nothing says it is spent.
        "stale": was_exhausted and not exhausted,
        # A recorded success is the only evidence that the quota came back.
        "restored": not was_exhausted,
        "age_seconds": round(age),
        "message": str(entry.get("message", ""))[:400],
    }
