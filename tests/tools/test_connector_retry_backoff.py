"""A connector-gateway retry must wait before it re-requests.

Retrying in the same tick repeats the failure — the gateway is still 503, the socket is still
broken — and turns one blip into two requests back to back. The execute path already waited via
``_retry_wait``; the plain request path went straight back out, and ``_retry_wait`` itself
returns 0 s for a 5xx.
"""

from types import SimpleNamespace

import pytest

from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.errors import ToolGatewayError


def _reply(status, headers=None):
    body = ({"error": {"code": f"HTTP_{status}", "message": "unavailable"}} if status >= 400
            else {"result": {"ok": True}})
    return SimpleNamespace(status_code=status, headers=headers or {}, json=lambda: body)


def _client(sleeps, outcomes):
    pending = list(outcomes)

    class _Transport:
        def request(self, method, url, *, headers=None, json=None, timeout=None):
            item = pending.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    return ConnectorClient(
        transport=_Transport(),
        endpoint_resolver=lambda: "https://gateway.example.invalid",
        header_provider=lambda url: {"Authorization": "Bearer test-token"},
        sleep=sleeps.append,
    )


def test_5xx_retry_waits_before_the_second_request():
    sleeps: list[float] = []
    client = _client(sleeps, [_reply(503), _reply(200)])

    reply = client._request("POST", "/connectors/execute", {"tool": "x"})

    assert reply.status == 200
    assert len(sleeps) == 1
    assert sleeps[0] >= 0.5


def test_transport_failure_retry_waits():
    sleeps: list[float] = []
    client = _client(sleeps, [ConnectionError("socket closed"), _reply(200)])

    reply = client._request("POST", "/connectors/execute", {})

    assert reply.status == 200
    assert len(sleeps) == 1
    assert sleeps[0] >= 0.5


def test_exhausted_retries_wait_once_before_failing():
    sleeps: list[float] = []
    client = _client(sleeps, [_reply(503), _reply(503)])

    with pytest.raises(ToolGatewayError):
        client._request("POST", "/connectors/execute", {})

    assert len(sleeps) == 1
    assert sleeps[0] >= 0.5


def test_retry_delay_floors_a_zero_wait_and_honours_retry_after():
    from tools.connectors.gateway.client import _retry_delay

    assert _retry_delay(503, {}) == 0.5          # _retry_wait said 0 s
    assert _retry_delay(429, {"Retry-After": "3"}) == 3.0
    assert _retry_delay(429, {"Retry-After": "999"}) is None   # too long to hold the turn
    assert _retry_delay(400, {}) is None                       # not retried at all
