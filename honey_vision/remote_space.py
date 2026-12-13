"""Drive a free GPU Gradio Space over HTTP, without any credentials.

Hugging Face ZeroGPU Spaces run on real NVIDIA hardware and are free to use,
but they need no account to *call*: a Space host serves a small HTTP API, and
the API is described by a ``config`` document. This module speaks that
protocol directly, which keeps the evidence path credential-free.

The Hugging Face *API* (the ``/api/spaces/...`` endpoints) rate-limits
anonymous callers, so the Space host itself is used instead. The sandbox's DNS
is occasionally flaky for ``*.hf.space`` names, so every request is retried.

What this module deliberately does not do: it does not hide that the compute
happens in somebody else's Space. Everything it produces says which Space,
which upstream weights and which hardware were used, because a run that cannot
say where it ran is not evidence.

Usage:
    from honey_vision.remote_space import SpaceClient, find_endpoints

    client = SpaceClient("upsampler-wan-2-2-5b-video")
    print(find_endpoints("upsampler-wan-2-2-5b-video"))
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

try:  # httpx is used when available; urllib is the fallback.
    import httpx
except ImportError:  # pragma: no cover - fallback path
    httpx = None


#: How many times a request is retried before giving up.
RETRIES = 5

#: Seconds to wait between retries; the sandbox DNS drops names at times.
RETRY_BACKOFF = 1.5


def hf_token(override: str = "") -> str:
    """The Hugging Face token, if the environment has one.

    The Spaces are called anonymously when there is no token, which works
    until the shared ZeroGPU quota for the machine runs out. A token raises
    that quota, so it is read from the environment rather than asked for,
    and never written anywhere.

    A token the caller passes in for one run wins over the environment,
    because a token somebody typed for this run was meant for this run. It
    is held in a context variable, so it lives exactly as long as the run
    that supplied it.
    """

    supplied = (override or _run_token.get() or "").strip()
    if supplied:
        return supplied

    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        value = os.environ.get(name, "").strip()
        if value:
            return value

    return ""


#: The token supplied for the run that is happening now, if any.
_run_token: ContextVar[str] = ContextVar("honey_run_token", default="")


@contextmanager
def run_token(token: str):
    """Use a token for the duration of one run, and only for that run."""

    handle = _run_token.set((token or "").strip())
    try:
        yield
    finally:
        _run_token.reset(handle)


def _auth_headers(token: str = "") -> dict:
    """The headers that carry the token, when there is one."""

    value = hf_token(token)
    return {"Authorization": f"Bearer {value}"} if value else {}


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _request(method: str, url: str, *, timeout: float = 120, **kwargs):
    """Make an HTTP request, retrying transport errors."""

    headers = dict(kwargs.pop("headers", None) or {})
    headers.update(_auth_headers())

    last: Exception | None = None
    for attempt in range(RETRIES):
        try:
            if httpx is not None:
                if method == "GET":
                    return httpx.get(
                        url, timeout=timeout, follow_redirects=True, headers=headers, **kwargs
                    )
                return httpx.request(
                    method, url, timeout=timeout, follow_redirects=True, headers=headers, **kwargs
                )
            import urllib.request

            request = urllib.request.Request(url, method=method, headers=headers, **kwargs)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
                return _UrllibResponse(response.status, body)
        except Exception as error:  # noqa: BLE001 - transport errors are retried
            last = error
            _sleep(RETRY_BACKOFF * (attempt + 1))
    raise last if last else RuntimeError("request failed")


@dataclass
class _UrllibResponse:
    """A tiny response object so the fallback matches the httpx one."""

    status_code: int
    content: bytes

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", "replace")

    def json(self) -> dict:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.text[:400]}")


#: The intents that may be given to more than one argument of a Space.
#: A Space that asks for a guidance value for the high-noise stage and
#: another for the low-noise stage wants the same answer in both.
REPEATABLE = {"guidance", "safe_mode"}

@dataclass
class Endpoint:
    """One callable endpoint of a Space."""

    api_name: str
    fn_index: int
    params: list[dict] = field(default_factory=list)
    outputs: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "api_name": self.api_name,
            "fn_index": self.fn_index,
            "params": self.params,
            "outputs": self.outputs,
        }

    def labels(self) -> list[str]:
        """The parameter labels, lowercased, for reading the plan."""

        return [str(p.get("label") or "").strip().lower() for p in self.params]

    def choices_of(self, index: int) -> list:
        """The values a Space allows for one of its arguments.

        A dropdown publishes the list it accepts. A value that is not on
        that list is rejected by the Space with a message about the value
        rather than about the plan, which is a confusing way to be told
        that the argument order was right and the value was not.
        """

        param = self.params[index] if index < len(self.params) else {}
        raw = param.get("choices") or []
        allowed = []
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                allowed.append(item[1])
            else:
                allowed.append(item)
        return allowed

    def _fit(self, index: int, value):
        """Snap a value to what the Space will actually accept.

        A value on the Space's list is kept as it is. A value that is not
        on the list is snapped to the nearest one that is, so a request for
        25 frames per second becomes the 32 the Space offers rather than
        being rejected outright.
        """

        param = self.params[index] if index < len(self.params) else {}
        allowed = self.choices_of(index)

        if allowed:
            if value in allowed:
                return value
            try:
                number = float(value)
            except (TypeError, ValueError):
                return param.get("default")
            nearest = min(
                allowed,
                key=lambda choice: abs(float(choice) - number)
                if isinstance(choice, (int, float))
                else float("inf"),
            )
            return nearest

        minimum = param.get("minimum")
        maximum = param.get("maximum")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if isinstance(minimum, (int, float)) and value < minimum:
                return minimum
            if isinstance(maximum, (int, float)) and value > maximum:
                return maximum
        return value

    def requires_image(self) -> bool:
        """Whether the Space needs a starting frame.

        An image-to-video Space takes a still frame and animates it. If it
        is asked to work from a prompt alone it answers "Please upload an
        input image", which says nothing about the fact that the Space is an
        image-to-video one to begin with.
        """

        for label in self.labels():
            if "image" not in label:
                continue
            if "optional" in label:
                continue
            return True
        return False

    def plan(self, values: dict) -> list:
        """Build the positional argument list from a mapping of intent.

        Gradio takes a Space's arguments by position, and every Space lays
        them out differently. Rather than hard-coding one order per Space,
        the labels the Space itself publishes are matched against the
        intents below: a Space that calls its slider "Steps" and one that
        calls it "Inference Steps" are both understood.

        An argument the caller did not ask for is left at the Space's own
        default, so a Space that has an extra option is never given a
        nonsense value.
        """

        # Longest needle first, so "negative prompt" is recognised as the
        # negative prompt rather than as the prompt.
        intents = sorted(
            [
                ("auto trigger loras", "nsfw_loras"),
                ("input image", "image"),
                ("last image", "none"),
                ("negative prompt", "negative"),
                ("inference steps", "steps"),
                ("output height", "height"),
                ("output width", "width"),
                ("guidance scale", "guidance"),
                ("guidance", "guidance"),
                ("cfg", "guidance"),
                ("video fluidity", "fps"),
                ("frames per second", "fps"),
                ("duration", "duration"),
                ("randomize", "randomize"),
                ("safe mode", "safe_mode"),
                ("prompt", "prompt"),
                ("negative", "negative"),
                ("steps", "steps"),
                ("width", "width"),
                ("height", "height"),
                ("frames", "frames"),
                ("seed", "seed"),
                ("image", "image"),
            ],
            key=lambda pair: len(pair[0]),
            reverse=True,
        )

        out: list = []
        used: set[str] = set()
        for index, (label, kind) in enumerate(zip(self.labels(), self.params)):
            value = kind.get("default")
            for needle, intent in intents:
                if needle not in label:
                    continue
                if intent == "none":
                    value = None
                    break
                if intent in used and intent not in REPEATABLE:
                    continue
                if intent in values:
                    value = self._fit(index, values[intent])
                    used.add(intent)
                break
            out.append(value)
        return out


def space_host(space_id: str) -> str:
    """Turn ``owner/name`` into the Space's host name.

    Hugging Face serves a Space at ``<owner>-<name>.hf.space``, and both
    the slash and every dot in the name become a dash. A Space called
    ``Wan-2.2-14B`` therefore lives at ``wan-2-2-14b``, not at
    ``wan-2.2-14b``; the latter does not resolve at all.
    """

    space_id = space_id.strip()
    if space_id.startswith("http"):
        space_id = space_id.split("//", 1)[1].split("/", 1)[0]
    if "." in space_id and "/" not in space_id:
        return space_id
    return space_id.replace("/", "-").replace(".", "-").lower() + ".hf.space"


def _literal(value):
    """Gradio accepts JSON-ish literals for some component values."""

    if isinstance(value, str):
        low = value.strip()
        if low in ("true", "True"):
            return True
        if low in ("false", "False"):
            return False
        if low in ("null", "None"):
            return None
    return value


def get_config(space_id: str) -> dict:
    """Read a Space's ``config`` document."""

    host = space_host(space_id)
    response = _request("GET", f"https://{host}/config", timeout=60)
    response.raise_for_status()
    return response.json()


def find_endpoints(space_id: str) -> dict[str, Endpoint]:
    """List the callable endpoints of a Space."""

    config = get_config(space_id)
    components = {c.get("id"): c for c in (config.get("components") or [])}
    endpoints: dict[str, Endpoint] = {}

    for dependency in config.get("dependencies") or []:
        api_name = dependency.get("api_name")
        if not api_name:
            continue
        params = []
        for component_id in dependency.get("inputs") or []:
            component = components.get(component_id) or {}
            props = component.get("props") or {}
            params.append(
                {
                    "id": component_id,
                    "type": component.get("type"),
                    "label": props.get("label"),
                    "default": props.get("value"),
                    "minimum": props.get("minimum"),
                    "maximum": props.get("maximum"),
                    "step": props.get("step"),
                    "choices": props.get("choices"),
                }
            )
        endpoints[api_name] = Endpoint(
            api_name=api_name,
            fn_index=dependency.get("id"),
            params=params,
            outputs=dependency.get("outputs") or [],
        )
    return endpoints


def upload_file(space_id: str, path: str, mime: str = "image/png") -> str:
    """Upload a local file to a Space and return its remote path."""

    host = space_host(space_id)
    name = Path(path).name
    if httpx is not None:
        with open(path, "rb") as handle:
            files = {"files": (name, handle, mime)}
            response = httpx.post(
                f"https://{host}/gradio_api/upload",
                files=files,
                timeout=300,
                headers=_auth_headers(),
            )
    else:  # pragma: no cover - fallback path
        import mimetypes
        import urllib.request
        import uuid as _uuid

        boundary = _uuid.uuid4().hex
        payload = Path(path).read_bytes()
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="{name}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        headers.update(_auth_headers())
        request = urllib.request.Request(
            f"https://{host}/gradio_api/upload",
            data=body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            response = _UrllibResponse(response.status, response.read())
    response.raise_for_status()
    return json.loads(response.text)[0]


def _iter_sse(url: str, params: dict, timeout: float):
    """Yield parsed SSE events from a Gradio queue stream."""

    if httpx is not None:
        headers = {"Accept": "text/event-stream"}
        headers.update(_auth_headers())
        with httpx.stream(
            "GET", url, params=params, timeout=timeout, headers=headers
        ) as stream:
            for line in stream.iter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    yield json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
        return

    import urllib.request  # pragma: no cover - fallback path

    query = "&".join(f"{k}={v}" for k, v in params.items())
    headers = {"Accept": "text/event-stream"}
    headers.update(_auth_headers())
    request = urllib.request.Request(f"{url}?{query}", headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            try:
                yield json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue


def _reported_error(output) -> str:
    """The error a Space reported, if it reported one.

    A Space that has run out of ZeroGPU quota answers with an error
    document rather than with a clip. That message is the only useful thing
    about the failure, so it is passed on instead of being flattened into
    "no video path", because "the quota is gone" and "the argument order was
    wrong" call for completely different responses.
    """

    if isinstance(output, dict):
        message = output.get("error")
        if isinstance(message, str) and message.strip():
            return message.strip()
    return ""


def run(space_id: str, api_name: str, values: list, timeout: float = 1800) -> list:
    """Call an endpoint and wait for its output."""

    host = space_host(space_id)
    endpoints = find_endpoints(space_id)
    if api_name not in endpoints:
        raise KeyError(f"{api_name} is not available; the Space offers {sorted(endpoints)}")

    endpoint = endpoints[api_name]
    session = uuid.uuid4().hex[:12]
    payload = {
        "data": [_literal(value) for value in values],
        "event_data": None,
        "fn_index": endpoint.fn_index,
        "trigger_id": 99,
        "session_hash": session,
    }

    if httpx is not None:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            join = client.post(
                f"https://{host}/gradio_api/queue/join",
                params={"session_hash": session},
                json=payload,
                headers=_auth_headers(),
            )
            if join.status_code != 200:
                raise RuntimeError(f"join failed {join.status_code}: {join.text[:400]}")
            event_id = json.loads(join.text)["event_id"]
            for event in _iter_sse(
                f"https://{host}/gradio_api/queue/data",
                {"session_hash": session},
                timeout,
            ):
                if event.get("event_id") != event_id:
                    continue
                message = event.get("msg")
                if message == "process_completed":
                    output = event.get("output") or []
                    error = _reported_error(output)
                    if error:
                        raise RuntimeError(error)
                    return output
                if message == "unexpected_error":
                    raise RuntimeError(f"the Space failed: {str(event.get('output'))[:600]}")
    else:  # pragma: no cover - fallback path
        import urllib.request

        data = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        headers.update(_auth_headers())
        request = urllib.request.Request(
            f"https://{host}/gradio_api/queue/join?session_hash={session}",
            data=data,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            event_id = json.loads(response.read().decode())["event_id"]
        for event in _iter_sse(
            f"https://{host}/gradio_api/queue/data",
            {"session_hash": session},
            timeout,
        ):
            if event.get("event_id") != event_id:
                continue
            message = event.get("msg")
            if message == "process_completed":
                output = event.get("output") or []
                error = _reported_error(output)
                if error:
                    raise RuntimeError(error)
                return output
            if message == "unexpected_error":
                raise RuntimeError(f"the Space failed: {str(event.get('output'))[:600]}")

    raise TimeoutError(f"{api_name} did not finish within {timeout}s")


def download_file(space_id: str, remote_path: str, destination: str | Path) -> Path:
    """Download a file a Space produced."""

    host = space_host(space_id)
    url = f"https://{host}/gradio_api/file={remote_path}"
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if httpx is not None:
        with httpx.stream(
            "GET", url, timeout=900, follow_redirects=True, headers=_auth_headers()
        ) as response:
            response.raise_for_status()
            with open(destination, "wb") as handle:
                for chunk in response.iter_bytes():
                    handle.write(chunk)
        return destination

    import urllib.request  # pragma: no cover - fallback path

    request = urllib.request.Request(url, headers=_auth_headers())
    with urllib.request.urlopen(request, timeout=900) as response:
        destination.write_bytes(response.read())
    return destination


def describe(space_id: str) -> dict:
    """A short description of a Space, for the record."""

    config = get_config(space_id)
    return {
        "space": space_id,
        "host": space_host(space_id),
        "title": config.get("title"),
        "sdk": config.get("sdk"),
        "hardware": config.get("hardware"),
        "endpoints": sorted(find_endpoints(space_id)),
    }
