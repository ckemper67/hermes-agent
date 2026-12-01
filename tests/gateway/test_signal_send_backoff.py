"""Regression tests: a rate-limited Signal send must wait before it retries.

A text-only Signal send asks the attachment scheduler for zero tokens, so ``acquire(0)``
returns immediately instead of pacing anything. Before this backoff a 429 on such a send was
retried in the same millisecond, hit the same 429, and the whole message was dropped after two
attempts — cron reports (and every other standalone delivery) died that way on a rate-limited
daemon.
"""

import asyncio
import random
import types

import pytest

from plugins.platforms.signal import signal_rate_limit as rl
from plugins.platforms.signal import standalone
from plugins.platforms.signal.adapter import SignalAdapter
from plugins.platforms.signal.signal_rate_limit import SignalRateLimitError

RATE_LIMIT_ERR = {
    "code": rl.SIGNAL_RPC_ERROR_RATELIMIT,
    "message": "Failed to send message due to rate limiting",
}
RETRY_AFTER_ERR = {
    "code": rl.SIGNAL_RPC_ERROR_RATELIMIT,
    "message": "Retry after 4 seconds",
}


class _RecordingScheduler:
    """Stand-in for the attachment scheduler: text-only batches ask for 0 tokens."""

    def __init__(self):
        self.requests = []
        self.feedbacks = []

    async def acquire(self, n):
        self.requests.append(n)
        return 0.0

    async def report_rpc_duration(self, duration, n):
        pass

    def feedback(self, retry_after, n):
        self.feedbacks.append((retry_after, n))


@pytest.fixture
def sleeps(monkeypatch):
    """Capture backoff sleeps instead of waiting them out."""
    captured = []

    async def _fake_sleep(seconds):
        captured.append(seconds)

    monkeypatch.setattr("plugins.platforms.signal.standalone.asyncio.sleep", _fake_sleep)
    return captured


def _post_sequence(errors, succeed_on=None):
    """``post`` double: returns ``errors`` in order, then a success from ``succeed_on`` on."""

    calls = {"n": 0}

    async def _post(attachments, message):
        calls["n"] += 1
        if succeed_on is not None and calls["n"] >= succeed_on:
            return {"result": {"timestamp": 1}}
        return {"error": errors[min(calls["n"] - 1, len(errors) - 1)]}

    return _post, calls


def _send_batch(post, scheduler=None):
    return asyncio.run(standalone._signal_send_batch(
        post, scheduler or _RecordingScheduler(), rl, 0, 1, [], "weekly report",
        "http://127.0.0.1:8080"))


class TestStandaloneSendBackoff:
    def test_text_send_backs_off_between_attempts(self, sleeps):
        """Two 429s then success: every retry waits, and the waits grow."""
        post, calls = _post_sequence([RATE_LIMIT_ERR, RATE_LIMIT_ERR], succeed_on=3)

        assert _send_batch(post) is None  # None == delivered
        assert calls["n"] == 3
        assert len(sleeps) == 2
        assert all(delay >= rl.SIGNAL_SEND_BACKOFF_BASE_SECONDS for delay in sleeps)
        assert sleeps[1] > sleeps[0]

    def test_retry_after_hint_sets_a_floor_on_the_wait(self, sleeps):
        """A server Retry-After larger than the exponential step wins."""
        post, calls = _post_sequence([RETRY_AFTER_ERR], succeed_on=2)

        assert _send_batch(post) is None
        assert calls["n"] == 2
        assert len(sleeps) == 1
        assert sleeps[0] >= 4.0

    def test_exhausted_retries_fail_without_a_hot_loop(self, sleeps):
        """Always-429: bounded attempts, a backoff before each retry, then a clean failure."""
        post, calls = _post_sequence([RATE_LIMIT_ERR])

        assert _send_batch(post) is False
        assert calls["n"] == rl.SIGNAL_RATE_LIMIT_MAX_ATTEMPTS
        assert len(sleeps) == rl.SIGNAL_RATE_LIMIT_MAX_ATTEMPTS - 1
        assert all(delay > 0 for delay in sleeps)

    def test_transport_failure_reports_the_error_not_a_rate_limit(self, sleeps):
        """A dead daemon / unregistered account must not be reported as throttling."""
        async def _post(attachments, message):
            raise ConnectionError("All connection attempts failed")

        outcome = asyncio.run(standalone._signal_send_batch(
            _post, _RecordingScheduler(), rl, 0, 1, [], "weekly report", "http://127.0.0.1:8080"))

        assert isinstance(outcome, dict) and "error" in outcome
        assert "rate limit" not in outcome["error"].lower()
        assert "connection attempts failed" in outcome["error"]
        assert len(sleeps) == rl.SIGNAL_RATE_LIMIT_MAX_ATTEMPTS - 1


class TestLiveAdapterSendBackoff:
    def test_rate_limited_attachment_batch_waits_before_retrying(self, monkeypatch):
        """The gateway's own send path had the same zero-delay branch."""
        captured = []

        async def _fake_sleep(seconds):
            captured.append(seconds)

        monkeypatch.setattr("plugins.platforms.signal.adapter.asyncio.sleep", _fake_sleep)

        calls = {"n": 0}

        async def _rpc(method, params, **kwargs):
            calls["n"] += 1
            if calls["n"] < 2:
                raise SignalRateLimitError("rate limited", retry_after=None)
            return {"timestamp": 1}

        adapter = types.SimpleNamespace(
            _rpc=_rpc,
            _validate_send_result=lambda result: (True, None),
            _track_sent_timestamp=lambda result: None,
        )

        delivered = asyncio.run(SignalAdapter._send_attachment_batch(
            adapter, _RecordingScheduler(), {}, 1, "1/1"))

        assert delivered is True
        assert calls["n"] == 2
        assert len(captured) == 1 and captured[0] >= rl.SIGNAL_SEND_BACKOFF_BASE_SECONDS


class TestSendRetryDelay:
    def test_grows_exponentially_and_is_jittered_upward(self):
        delays = [rl.send_retry_delay(attempt, rng=random.Random(0)) for attempt in range(1, 5)]

        assert delays == sorted(delays)
        for attempt, delay in enumerate(delays, start=1):
            floor = rl.SIGNAL_SEND_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
            assert delay >= floor
            assert delay <= floor * (1 + rl.SIGNAL_SEND_BACKOFF_JITTER)

    def test_never_shorter_than_the_server_hint(self):
        assert rl.send_retry_delay(1, retry_after=30, rng=random.Random(0)) >= 30

    def test_capped_for_absurd_hints(self):
        assert (rl.send_retry_delay(1, retry_after=600, rng=random.Random(0))
                <= rl.SIGNAL_SEND_BACKOFF_CEILING_SECONDS * (1 + rl.SIGNAL_SEND_BACKOFF_JITTER))
