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
import time
import uuid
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


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _request(method: str, url: str, *, timeout: float = 120, **kwargs):
    """Make an HTTP request, retrying transport errors."""

    last: Exception | None = None
    for attempt in range(RETRIES):
        try:
            if httpx is not None:
                if method == "GET":
                    return httpx.get(url, timeout=timeout, follow_redirects=True, **kwargs)
                return httpx.request(method, url, timeout=timeout, follow_redirects=True, **kwargs)
            import urllib.request

            request = urllib.request.Request(url, method=method, **kwargs)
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


def space_host(space_id: str) -> str:
    """Turn ``owner/name`` into the Space's host name."""

    space_id = space_id.strip()
    if space_id.startswith("http"):
        space_id = space_id.split("//", 1)[1].split("/", 1)[0]
    if "." in space_id:
        return space_id
    return space_id.replace("/", "-").lower() + ".hf.space"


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
                f"https://{host}/gradio_api/upload", files=files, timeout=300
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
        request = urllib.request.Request(
            f"https://{host}/gradio_api/upload",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            response = _UrllibResponse(response.status, response.read())
    response.raise_for_status()
    return json.loads(response.text)[0]


def _iter_sse(url: str, params: dict, timeout: float):
    """Yield parsed SSE events from a Gradio queue stream."""

    if httpx is not None:
        with httpx.stream(
            "GET", url, params=params, timeout=timeout, headers={"Accept": "text/event-stream"}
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
    request = urllib.request.Request(f"{url}?{query}", headers={"Accept": "text/event-stream"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            try:
                yield json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue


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
                    return event.get("output") or []
                if message == "unexpected_error":
                    raise RuntimeError(f"the Space failed: {str(event.get('output'))[:600]}")
    else:  # pragma: no cover - fallback path
        import urllib.request

        data = json.dumps(payload).encode()
        request = urllib.request.Request(
            f"https://{host}/gradio_api/queue/join?session_hash={session}",
            data=data,
            headers={"Content-Type": "application/json"},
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
                return event.get("output") or []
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
        with httpx.stream("GET", url, timeout=900, follow_redirects=True) as response:
            response.raise_for_status()
            with open(destination, "wb") as handle:
                for chunk in response.iter_bytes():
                    handle.write(chunk)
        return destination

    import urllib.request  # pragma: no cover - fallback path

    with urllib.request.urlopen(url, timeout=900) as response:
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
