"""The Codex Responses stream retry must wait before it re-opens the stream.

``run_codex_stream`` retries a transport failure once. Nothing paced that retry: a dead endpoint
was re-dialled in the same tick, and every retry after a provider blip cost a fresh connection
attempt with no gap.
"""

from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError

from agent.codex_runtime import run_codex_stream


def _failing_client(error):
    calls = {"create": 0}

    class _Responses:
        def create(self, **_kwargs):
            calls["create"] += 1
            raise error

    return SimpleNamespace(responses=_Responses()), calls


def _agent():
    return SimpleNamespace(
        _interrupt_requested=False,
        _current_api_request_id="request-id",
        _fallback_index=0,
        is_subagent=False,
        model="gpt-5.6-sol",
        provider="openai-codex",
        session_id="",
        _client_log_context=lambda: "",
        _buffer_diagnostic_status=lambda message: None,
    )


def test_stream_retry_pauses_before_re_opening(monkeypatch):
    pauses: list[float] = []
    monkeypatch.setattr("agent.codex_runtime._interruptible_retry_pause",
                        lambda agent, seconds: pauses.append(seconds), raising=False)

    request = httpx.Request("POST", "https://example.invalid/responses")
    error = APIConnectionError(request=request)
    error.__cause__ = httpx.ConnectError("connection refused", request=request)
    client, calls = _failing_client(error)

    with pytest.raises(APIConnectionError):
        run_codex_stream(_agent(), {"model": "gpt-5.6-sol"}, client=client)

    assert calls["create"] == 2          # the one retry still happens
    assert len(pauses) == 1              # ...after a wait
    assert 1.0 <= pauses[0] <= 5.0       # jittered_backoff(1, base 1.0, max 4.0) + jitter


def test_pause_slices_and_returns_after_the_wait(monkeypatch):
    from agent.codex_runtime import _interruptible_retry_pause

    clock = {"now": 1000.0}
    slept: list[float] = []

    def _fake_sleep(seconds):
        slept.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr("agent.codex_runtime.time.time", lambda: clock["now"])
    monkeypatch.setattr("agent.codex_runtime.time.sleep", _fake_sleep)

    _interruptible_retry_pause(_agent(), 0.5)

    assert sum(slept) == pytest.approx(0.5, abs=1e-6)
    assert all(slice_ <= 0.2 for slice_ in slept)
    assert len(slept) >= 3


def test_pause_aborts_promptly_when_interrupted(monkeypatch):
    from agent.codex_runtime import _interruptible_retry_pause

    slept: list[float] = []
    monkeypatch.setattr("agent.codex_runtime.time.sleep", slept.append)

    agent = _agent()
    agent._interrupt_requested = True

    with pytest.raises(InterruptedError):
        _interruptible_retry_pause(agent, 4.0)

    assert slept == []
