"""Lets httpx send its requests with aiohttp, which needs less computer time.

Measured in docs/tickets/week-05.md, 5.3a. Only the sending is replaced: callers keep
using httpx, with its timeouts and its errors.
"""

from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager

import aiohttp
import httpx

# Shorter than the 5 s after which uvicorn closes an idle connection, so that we do not
# send on one that is just being closed.
KEEPALIVE_S = 2


def as_httpx_error(error: Exception) -> httpx.TransportError:
    """The router decides by the type of error if another worker may be tried."""
    kind: type[httpx.TransportError]
    match error:
        case aiohttp.ConnectionTimeoutError():
            kind = httpx.ConnectTimeout
        case TimeoutError():
            kind = httpx.ReadTimeout
        case aiohttp.ClientConnectorError():
            kind = httpx.ConnectError
        case aiohttp.ServerDisconnectedError() | aiohttp.ClientPayloadError():
            kind = httpx.RemoteProtocolError
        case _:
            kind = httpx.ReadError
    # The type only: the text could hold a part of the request.
    return kind(type(error).__name__)


@contextmanager
def httpx_errors() -> Iterator[None]:
    try:
        yield
    except (aiohttp.ClientError, TimeoutError, OSError) as error:
        raise as_httpx_error(error) from error


class _Reply(httpx.AsyncByteStream):
    def __init__(self, reply: aiohttp.ClientResponse) -> None:
        self._reply = reply

    async def __aiter__(self) -> AsyncIterator[bytes]:
        with httpx_errors():
            async for chunk in self._reply.content.iter_any():
                yield chunk

    async def aclose(self) -> None:
        # A reply that was read to its end has already given its connection back. If
        # not, this closes the connection, so the worker notices and stops.
        self._reply.close()


class AiohttpTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self._session: aiohttp.ClientSession | None = None

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None:  # not in __init__: it needs a running event loop
            self._session = aiohttp.ClientSession(
                # No limit: otherwise requests would queue here, unseen by the policies.
                connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=KEEPALIVE_S),
                cookie_jar=aiohttp.DummyCookieJar(),
                auto_decompress=False,  # httpx does that
            )
        return self._session

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        limits = request.extensions.get("timeout", {})
        with httpx_errors():
            reply = await self._get_session().request(
                request.method,
                str(request.url),
                headers=request.headers.multi_items(),
                data=await request.aread() or None,
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(
                    total=None,
                    sock_connect=limits.get("connect"),
                    sock_read=limits.get("read"),
                ),
            )
        return httpx.Response(
            reply.status, headers=reply.raw_headers, stream=_Reply(reply)
        )

    async def aclose(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None
