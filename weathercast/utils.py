"""Small shared helpers (no heavy dependencies)."""

from __future__ import annotations

import re
import time
import uuid

import numpy as np
import pandas as pd
import requests

_SECRET_PARAM = re.compile(r"(?i)(appid|token|api_key|apikey|key)=([^&\s'\"]+)")
_BEARER = re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+")


def redact(text: object) -> str:
    """Strip credentials from anything that is going to be logged or stored."""
    out = _SECRET_PARAM.sub(r"\1=***", str(text))
    return _BEARER.sub("Bearer ***", out)


def utcnow() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def new_id(prefix: str = "") -> str:
    stamp = utcnow().strftime("%Y%m%dT%H%M%S")
    return f"{prefix}{stamp}-{uuid.uuid4().hex[:8]}"


def epoch_seconds(index) -> np.ndarray:
    values = pd.DatetimeIndex(index).tz_convert("UTC").tz_localize(None)
    return values.values.astype("datetime64[s]").astype("int64")


class SourceError(RuntimeError):
    """A data source could not be read. The message never contains credentials."""


def get_json(url: str, params: dict, *, attempts: int = 3, timeout: float = 60.0) -> dict:
    last = "unknown error"
    for attempt in range(attempts):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            if response.status_code == 200:
                return response.json()
            last = f"HTTP {response.status_code}: {response.text[:200]}"
            # Client errors other than rate limiting will not fix themselves.
            if 400 <= response.status_code < 500 and response.status_code != 429:
                break
        except (requests.RequestException, ValueError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        if attempt < attempts - 1:
            time.sleep(2 ** attempt * 2)
    raise SourceError(redact(f"GET {url} failed: {last}"))
