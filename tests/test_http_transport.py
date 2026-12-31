"""Tests for the errors of the aiohttp adapter. The router decides by their type."""

import aiohttp
import httpx
import pytest

from cacheflow.http_transport import as_httpx_error


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (aiohttp.ConnectionTimeoutError(), httpx.ConnectTimeout),
        (aiohttp.SocketTimeoutError(), httpx.ReadTimeout),
        (TimeoutError(), httpx.ReadTimeout),
        (aiohttp.ServerDisconnectedError(), httpx.RemoteProtocolError),
        (aiohttp.ClientPayloadError(), httpx.RemoteProtocolError),
        (aiohttp.ClientOSError(), httpx.ReadError),
        (ConnectionResetError(), httpx.ReadError),
    ],
)
def test_errors_keep_their_meaning(
    error: Exception, expected: type[httpx.TransportError]
) -> None:
    assert type(as_httpx_error(error)) is expected


def test_error_text_does_not_repeat_the_request() -> None:
    error = aiohttp.ClientPayloadError("secret prompt")
    assert "secret" not in str(as_httpx_error(error))
