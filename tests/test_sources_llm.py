import json

import pytest
import requests

from weathercast.agents.llm import InvalidOutput, LLMClient, check_grounded, parse_json
from weathercast.sources import aqicn, openweather
from weathercast.utils import SourceError, redact, utcnow


def test_secrets_are_redacted():
    text = redact("GET https://x?appid=abc123&lat=1 token=zzz Authorization: Bearer gsk_secret")
    assert "abc123" not in text and "zzz" not in text and "gsk_secret" not in text


def _feed(**changes):
    data = {"aqi": 120, "time": {"iso": utcnow().isoformat()}, "city": {"geo": [24.86, 67.0]}}
    return {"status": "ok", "data": data | changes}


def test_aqicn_accepts_fresh_reading():
    assert aqicn.parse_feed(_feed())["aqi"].iloc[0] == 120


@pytest.mark.parametrize("changes", [
    {"aqi": "-"},
    {"time": {"iso": "2025-03-04T10:00:00+05:00"}},
    {"city": {"geo": [31.5, 74.3]}},
])
def test_aqicn_rejects_unusable_readings(changes):
    with pytest.raises(SourceError):
        aqicn.parse_feed(_feed(**changes))


def test_openweather_dry_hour_means_zero_rain():
    payload = {"dt": int(utcnow().timestamp()), "main": {"temp": 30, "humidity": 50},
               "wind": {"speed": 3, "deg": 200}}
    assert openweather.parse_current(payload)["precipitation"].iloc[0] == 0.0


def test_grounding_rejects_invented_numbers():
    facts = json.dumps({"high": 31, "chance_percent": 20, "at": "Fri 3 PM"})
    check_grounded("A high of 31°C near 3 PM with a 20% chance of rain; PM2.5 matters.", facts)
    with pytest.raises(InvalidOutput):
        check_grounded("A scorching high of 47°C.", facts)


def test_parse_json_with_surrounding_text():
    assert parse_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(InvalidOutput):
        parse_json("no json here")


class FakeResponse:
    def __init__(self, status, content=""):
        self.status_code, self.text, self.headers = status, "server said no", {}
        self._content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


class FakeSession:
    def __init__(self, replies):
        self.replies, self.models = list(replies), []

    def post(self, url, json=None, **kwargs):  # noqa: A002
        self.models.append(json["model"])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def client(replies):
    session = FakeSession(replies)
    return LLMClient("run", api_key="k", models=["a", "b"], session=session,
                     sleep=lambda s: None), session


def test_retries_then_switches_model_and_logs_every_call():
    llm, session = client([FakeResponse(429), requests.Timeout("slow"), FakeResponse(200, "ok")])
    assert llm.complete("report", "s", "u", str.upper) == ("OK", "b")
    assert session.models == ["a", "a", "b"]
    assert [c["status"] for c in llm.calls] == ["rate_limited", "timeout", "ok"]
    assert len(llm.failures) == 2


def test_permanent_error_is_not_retried_and_reports_failure():
    llm, session = client([FakeResponse(401), FakeResponse(401)])
    value, reason = llm.complete("alert", "s", "u", str)
    assert value is None and "401" in reason
    assert session.models == ["a", "b"]
    assert len(llm.failures) == 2


def test_invalid_output_is_logged_as_failure():
    llm, _ = client([FakeResponse(200, "nonsense")] * 4)
    assert llm.complete("report", "s", "u", parse_json)[0] is None
    assert {c["status"] for c in llm.calls} == {"invalid_output"}
    assert llm.calls[0]["response"] == "nonsense"


def test_no_api_key_is_logged_but_not_a_failure():
    llm = LLMClient("run", api_key="")
    assert llm.complete("report", "s", "u", str)[0] is None
    assert llm.calls[0]["status"] == "skipped_no_key" and not llm.failures
