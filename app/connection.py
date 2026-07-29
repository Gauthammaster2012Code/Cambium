"""Connection-mode configuration and online inference transport."""

import base64
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def connection_mode(mode_override: str | None = None) -> str:
    """Return the configured mode, normalized to ONLINE or OFFLINE."""
    mode = (mode_override or os.getenv("CONNECTION_MODE", "OFFLINE")).strip().upper()
    if mode not in {"ONLINE", "OFFLINE"}:
        raise ValueError("CONNECTION_MODE must be ONLINE or OFFLINE")
    return mode


def send_online(image_path: str | Path, filename: str) -> dict:
    """Send an image to a remote endpoint.

    ``ONLINE_FORMAT=hf`` sends raw image bytes, which is the contract used by
    Hugging Face Inference Endpoints. The default ``json`` format preserves the
    original base64 JSON contract.
    """
    endpoint = os.getenv("ONLINE_ENDPOINT", "").strip()
    if not endpoint:
        raise RuntimeError("ONLINE_ENDPOINT must be set when CONNECTION_MODE=ONLINE")

    image_bytes = Path(image_path).read_bytes()
    online_format = os.getenv("ONLINE_FORMAT", "json").strip().lower()
    if online_format not in {"json", "hf"}:
        raise RuntimeError("ONLINE_FORMAT must be json or hf")
    if online_format == "hf":
        data = image_bytes
        content_type = "image/" + Path(filename).suffix.lower().lstrip(".")
        if content_type == "image/":
            content_type = "application/octet-stream"
    else:
        data = json.dumps({
            "filename": filename,
            "content_type": "image/*",
            "image_base64": base64.b64encode(image_bytes).decode("ascii"),
        }).encode("utf-8")
        content_type = "application/json"
    headers = {"Content-Type": content_type, "Accept": "application/json"}
    token = os.getenv("HF_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(
        endpoint,
        data=data,
        headers=headers,
        method="POST",
    )
    timeout = float(os.getenv("ONLINE_TIMEOUT_SECONDS", "30"))
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Online inference request failed: {exc}") from exc

    if not isinstance(result, dict):
        raise RuntimeError("Online inference endpoint must return a JSON object")
    result["_source"] = "online"
    return result
