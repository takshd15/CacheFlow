"""The router's HTTP side: check a request, pick a worker, pass its reply on."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from importlib.metadata import version as package_version
from typing import Annotated, Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field, ValidationError
from starlette.types import Receive, Scope, Send

from cacheflow.load_poller import LoadPoller
from cacheflow.metrics import Outcome, RouterMetrics
from cacheflow.policies.base import NoWorkersError, RouteRequest, RoutingPolicy, Worker
from cacheflow.registry import WorkerRegistry
from cacheflow.router.config import RouterConfig

WORKER_HEADER = "x-cacheflow-worker"
MAX_TRIES = 2  # the first worker and one other
log = logging.getLogger(__name__)


class CompletionRequest(BaseModel):
    """What the router reads. The worker gets the original body and checks the rest."""

    prompt: Annotated[
        tuple[Annotated[int, Field(ge=0)], ...],
        Field(min_length=1),
    ]


def make_client(config: RouterConfig) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(config.read_s, connect=config.connect_s),
        limits=httpx.Limits(
            # No limit: otherwise requests would queue here, unseen by the policies.
            max_connections=None,
            # Idle ones only. Without a limit, httpcore 1.0.9 recounts all connections
            # for every idle one, which took seconds after a burst of 160 requests.
            max_keepalive_connections=20,
            # Shorter than the 5 s after which uvicorn closes an idle connection,
            # so the router does not send on one that is just being closed.
            keepalive_expiry=2,
        ),
        trust_env=False,  # never send prompts through a proxy
    )


def error_body(status: int, kind: str, message: str) -> dict[str, Any]:
    """Same shape as vLLM's errors."""
    return {"error": {"message": message, "type": kind, "param": None, "code": status}}


@dataclass(frozen=True)
class Failure:
    """A try that failed before the client received anything."""

    body: dict[str, Any]
    try_another: bool


class Forward(Response):
    """Sends one request to a worker and passes the reply on as it arrives.

    If the connection fails before the first piece of the reply, it tries one other
    worker. The client does not notice, apart from the time it takes.

    Everything happens inside __call__, so the in-flight count goes up and down in
    one `with` block and cannot leak, whichever way the request ends.
    """

    def __init__(
        self,
        body: bytes,
        request: RouteRequest,
        registry: WorkerRegistry,
        policy: RoutingPolicy,
        client: httpx.AsyncClient,
        metrics: RouterMetrics,
        arrived: float,
    ) -> None:
        super().__init__()  # FastAPI reads attributes that this sets
        self._body = body
        self._request = request
        self._registry = registry
        self._policy = policy
        self._client = client
        self._metrics = metrics
        self._arrived = arrived

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Watch for the client leaving, also while the worker is still silent.
        forward = asyncio.create_task(self._forward(scope, receive, send))
        gone = asyncio.create_task(self._client_gone(receive))
        try:
            await asyncio.wait({forward, gone}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            gone.cancel()
            forward.cancel()  # does nothing if it has finished
            await asyncio.gather(forward, gone, return_exceptions=True)
        if not forward.cancelled():
            forward.result()  # raise what went wrong, if anything

    @staticmethod
    async def _client_gone(receive: Receive) -> None:
        while (await receive())["type"] != "http.disconnect":
            pass

    async def _forward(self, scope: Scope, receive: Receive, send: Send) -> None:
        failed: list[Worker] = []
        failure: Failure | None = None
        while len(failed) < MAX_TRIES:
            others = [s for s in self._registry.snapshot() if s.worker not in failed]
            try:
                # Nothing waits between choosing and counting (the first thing in
                # _try), so no other request can get in between and see the old count.
                worker = self._policy.choose(self._request, others)
            except NoWorkersError:
                break
            self._metrics.routed(
                worker,
                len(self._request.prompt_token_ids),
                self._policy.expected_cached_tokens,
            )
            if failed:
                self._metrics.retried()
            failure = await self._try(worker, send)
            if failure is None:
                return
            failed.append(worker)
            if not failure.try_another:
                break

        if failure is None:
            self._metrics.no_worker()
            body = error_body(503, "ServiceUnavailable", "no worker is available")
            await JSONResponse(body, 503)(scope, receive, send)
            return
        status = failure.body["error"]["code"]
        headers = {WORKER_HEADER: failed[-1].id}
        await JSONResponse(failure.body, status, headers)(scope, receive, send)

    async def _try(self, worker: Worker, send: Send) -> Failure | None:
        """Send it to one worker. A Failure means the client has received nothing."""
        started = False  # has the client received anything?
        streaming = False
        failure: Failure | None = None
        outcome: Outcome = "left"  # unless we get to know better
        with self._registry.track(worker):
            try:
                async with self._client.stream(
                    "POST",
                    f"{worker.url}/v1/completions",
                    content=self._body,
                    headers={
                        "content-type": "application/json",
                        "accept-encoding": "identity",
                    },
                ) as reply:
                    kind = reply.headers.get("content-type", "application/json")
                    streaming = kind.startswith("text/event-stream")
                    start = {
                        "type": "http.response.start",
                        "status": reply.status_code,
                        "headers": [
                            (b"content-type", kind.encode()),
                            (WORKER_HEADER.encode(), worker.id.encode()),
                        ],
                    }
                    # A worker can send its status long before the first token. Keep it
                    # until then: once the client has it, another worker cannot help.
                    async for chunk in reply.aiter_raw():
                        # Only the first call counts: that was the first token.
                        self._policy.reading_done(self._request, worker)
                        if not started:
                            started = True
                            waited = time.monotonic() - self._arrived
                            self._metrics.first_token(worker, waited)
                            await send(start)
                        await send(
                            {
                                "type": "http.response.body",
                                "body": chunk,
                                "more_body": True,
                            }
                        )
                    if not started:  # an empty reply
                        started = True
                        await send(start)
                    outcome = "failed" if reply.status_code >= 500 else "ok"
            except httpx.TransportError as exc:
                outcome = "failed"
                # The exception type only: never log anything from the request.
                log.warning("worker %s: %s", worker.id, type(exc).__name__)
                if isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout):
                    self._registry.connection_failed(worker)
                if started and not streaming:
                    raise  # breaks the connection: half a JSON reply is no reply
                if isinstance(exc, httpx.TimeoutException):
                    message = f"worker {worker.id} did not answer in time"
                    body = error_body(504, "GatewayTimeout", message)
                    # It may still be busy with it, and a second one would be too.
                    failure = Failure(body, try_another=False)
                else:
                    message = f"lost or no connection to worker {worker.id}"
                    body = error_body(502, "BadGateway", message)
                    failure = Failure(body, try_another=True)
            finally:
                # Also when it failed or the client left before the first token.
                self._policy.reading_done(self._request, worker)
                self._metrics.ended(worker, outcome)

        # The count is down before the client sees the end of the reply.
        if failure is not None and not started:
            return failure
        # Too late for an error status. An error event and no [DONE], so that a
        # broken reply never looks complete.
        end = (
            b""
            if failure is None
            else f"\n\ndata: {json.dumps(failure.body)}\n\n".encode()
        )
        await send({"type": "http.response.body", "body": end, "more_body": False})
        return None


def create_app(
    registry: WorkerRegistry,
    policy: RoutingPolicy,
    client: httpx.AsyncClient,
    poller: LoadPoller | None = None,
    policy_name: str = "",
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with client:
            polling = asyncio.create_task(poller.run()) if poller else None
            yield
            if polling is not None:
                polling.cancel()
                with suppress(asyncio.CancelledError):
                    await polling

    app = FastAPI(title="CacheFlow router", lifespan=lifespan)
    router_metrics = RouterMetrics(registry)

    @app.post("/v1/completions", response_model=None)
    async def completions(http: Request) -> Response:
        arrived = time.monotonic()
        body = await http.body()
        try:
            request = CompletionRequest.model_validate_json(body)
        except ValidationError as exc:
            # Name the field only: the full error would repeat the prompt.
            first = exc.errors(include_input=False, include_url=False)[0]
            field = ".".join(str(part) for part in first["loc"]) or "body"
            message = f"{field}: {first['msg']}"
            return JSONResponse(error_body(400, "BadRequestError", message), 400)
        route = RouteRequest(prompt_token_ids=request.prompt)
        return Forward(body, route, registry, policy, client, router_metrics, arrived)

    @app.get("/health")
    async def health() -> PlainTextResponse:
        return PlainTextResponse("")

    @app.get("/version")
    async def version() -> dict[str, str]:
        name = f"cacheflow router {package_version('cacheflow')}"
        # The load generator writes the policy into its results.
        return {"version": name, "policy": policy_name}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(router_metrics.render(), media_type=CONTENT_TYPE_LATEST)

    return app
