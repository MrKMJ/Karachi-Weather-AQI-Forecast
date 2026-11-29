"""LLM access with retries, model fallback, output validation and full logging.

Any OpenAI-compatible endpoint works (Groq by default). Callers always supply a
deterministic fallback, so :meth:`LLMClient.complete` returning ``None`` is a
normal, handled outcome rather than an error.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Callable

import requests

from .. import config
from ..utils import new_id, redact, utcnow

log = logging.getLogger(__name__)

RETRYABLE = {408, 409, 429, 500, 502, 503, 504}
MAX_BACKOFF_S = 10.0


class InvalidOutput(ValueError):
    """The model answered, but the answer cannot be used."""


class LLMClient:
    def __init__(self, run_id: str, api_key: str | None = None, models: list | None = None,
                 session=requests, sleep=time.sleep) -> None:
        self.run_id = run_id
        self.api_key = config.GROQ_API_KEY if api_key is None else api_key
        self.models = models or config.LLM_MODELS
        self.session, self.sleep = session, sleep
        self.calls: list[dict] = []
        self.failures: list[dict] = []

    def _record(self, agent, model, status, latency_ms, prompt, response="", error=""):
        error = redact(error)
        self.calls.append({
            "id": new_id("llm-"), "event_time": utcnow(), "run_id": self.run_id, "agent": agent,
            "model": model, "status": status, "latency_ms": latency_ms, "prompt": prompt,
            "response": response, "error": error})
        if status not in ("ok", "skipped_no_key"):
            self.failures.append({
                "id": new_id("fail-"), "event_time": utcnow(), "run_id": self.run_id,
                "component": f"llm.{agent}", "error": f"{model} {status}: {error}"})

    def _request(self, model: str, system: str, user: str) -> str:
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.2,
            "max_completion_tokens": 2500,
        }
        if "gpt-oss" in model:
            body |= {"reasoning_effort": "low", "include_reasoning": False}
        response = self.session.post(
            f"{config.LLM_BASE_URL}/chat/completions", json=body, timeout=config.LLM_TIMEOUT_S,
            headers={"Authorization": f"Bearer {self.api_key}"})
        response.raise_for_status()
        content = response.json()["choices"][0]["message"].get("content") or ""
        if not content.strip():
            raise InvalidOutput("empty completion")
        return content

    def complete(self, agent: str, system: str, user: str,
                 validate: Callable[[str], object]) -> tuple[object, str] | tuple[None, str]:
        """Return ``(validated_value, model)``, or ``(None, reason)`` when every attempt failed."""
        prompt = f"SYSTEM:\n{system}\n\nUSER:\n{user}"
        if not self.api_key:
            self._record(agent, "none", "skipped_no_key", 0.0, prompt,
                         error="GROQ_API_KEY is not set; used the template fallback")
            return None, "no API key"

        reason = "no models configured"
        for model in self.models:
            for attempt in range(2):
                started = time.perf_counter()
                content, wait, retry = "", 1.5, False
                try:
                    content = self._request(model, system, user)
                    value = validate(content)
                    self._record(agent, model, "ok", _since(started), prompt, content)
                    return value, model
                except InvalidOutput as exc:
                    status, reason, retry = "invalid_output", str(exc), True
                except requests.Timeout as exc:
                    status, reason, retry = "timeout", str(exc), True
                except requests.HTTPError as exc:
                    code = exc.response.status_code if exc.response is not None else 0
                    status = "rate_limited" if code == 429 else "http_error"
                    reason = f"HTTP {code}: {getattr(exc.response, 'text', '')[:300]}"
                    retry = code in RETRYABLE
                    if exc.response is not None:
                        wait = _retry_after(exc.response, wait)
                except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
                    status, reason, retry = "error", f"{type(exc).__name__}: {exc}", True
                self._record(agent, model, status, _since(started), prompt, content, reason)
                log.warning("LLM %s via %s failed (%s)", agent, model, status)
                if not retry or attempt == 1:
                    break
                self.sleep(min(wait, MAX_BACKOFF_S))
        return None, redact(reason)


def _since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _retry_after(response, default: float) -> float:
    try:
        return float(response.headers.get("retry-after", default))
    except (TypeError, ValueError, AttributeError):
        return default


# -- validators ----------------------------------------------------------------
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def parse_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise InvalidOutput("no JSON object in the response")
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise InvalidOutput(f"invalid JSON: {exc}") from None
    if not isinstance(value, dict):
        raise InvalidOutput("JSON response is not an object")
    return value


def numbers_in(text: str) -> list[float]:
    # Thousands separators and chemical names such as PM2.5 are not measurements.
    cleaned = re.sub(r"(?i)\b(?:PM ?2\.5|PM ?10|N95|FFP2|SPF ?\d+\+?)", " ", text)
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    return [float(n) for n in _NUMBER.findall(cleaned)]


def check_grounded(text: str, facts: str, tolerance: float = 0.51) -> None:
    """Reject text containing a number that does not come from ``facts``."""
    allowed = numbers_in(facts) + [24.0]
    invented = sorted({n for n in numbers_in(text)
                       if not any(abs(n - a) <= tolerance for a in allowed)})
    if invented:
        raise InvalidOutput(f"numbers not present in the forecast facts: {invented[:8]}")
