"""The mock worker's HTTP side, shaped like vLLM's OpenAI-compatible server."""

import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Annotated, Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Receive, Scope, Send

from cacheflow.mock_worker.engine import MockEngine

TOKEN_TEXT = " mock"


class StreamOptions(BaseModel):
    include_usage: bool = False


class CompletionRequest(BaseModel):
    """The fields the mock uses. Others, such as temperature, are ignored."""

    model: str | None = None
    prompt: Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=1)]
    max_tokens: Annotated[int, Field(ge=1)] = 16
    stream: bool = False
    stream_options: StreamOptions | None = None


def error(status: int, kind: str, message: str) -> JSONResponse:
    body = {"message": message, "type": kind, "param": None, "code": status}
    return JSONResponse({"error": body}, status_code=status)


def usage(prompt_tokens: int, output_tokens: int, cached: int) -> dict[str, Any]:
    return {
        "prompt_tokens": prompt_tokens,
        "total_tokens": prompt_tokens + output_tokens,
        "completion_tokens": output_tokens,
        "prompt_tokens_details": {"cached_tokens": cached},
    }


def render_metrics(engine: MockEngine) -> str:
    """The metrics a router needs, with names and labels from a real vLLM 0.35.0."""
    stats, config = engine.stats, engine.config
    in_use = min(1.0, stats.tokens_in_use / config.cache_capacity_tokens)
    metrics = [
        ("num_requests_running", "gauge", stats.running),
        ("num_requests_waiting", "gauge", stats.waiting),
        ("kv_cache_usage_perc", "gauge", in_use),
        ("prefix_cache_queries_total", "counter", stats.cache_queries),
        ("prefix_cache_hits_total", "counter", stats.cache_hits),
        ("prompt_tokens_total", "counter", stats.prompt_tokens),
        ("generation_tokens_total", "counter", stats.generation_tokens),
        ("request_success_total", "counter", stats.finished),
    ]
    lines = []
    for name, kind, value in metrics:
        reason = 'finished_reason="length",' if name == "request_success_total" else ""
        labels = f'engine="0",{reason}model_name="{config.model}"'
        lines.append(f"# HELP vllm:{name} Simulated by the CacheFlow mock worker.")
        lines.append(f"# TYPE vllm:{name} {kind}")
        lines.append(f"vllm:{name}{{{labels}}} {float(value)}")
    return "\n".join(lines) + "\n"


class ArrivalTime:
    """Note when a request came in, before its body is read and parsed."""

    def __init__(self, app: ASGIApp, engine: MockEngine) -> None:
        self._app = app
        self._engine = engine

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope["arrived"] = self._engine.now()
        await self._app(scope, receive, send)


def create_app(engine: MockEngine) -> FastAPI:
    app = FastAPI(title="CacheFlow mock worker")
    app.add_middleware(ArrivalTime, engine=engine)
    config = engine.config

    @app.exception_handler(RequestValidationError)
    async def bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Name the field only: the default message would repeat the prompt.
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"])
        return error(400, "BadRequestError", f"{field}: {first['msg']}")

    @app.get("/health")
    async def health() -> PlainTextResponse:
        return PlainTextResponse("")

    @app.get("/version")
    async def version() -> dict[str, str]:
        # Not a vLLM version, so saved results show that a mock made them.
        return {"version": "mock (simulated)"}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        model = {"id": config.model, "object": "model", "owned_by": "cacheflow-mock"}
        return {"object": "list", "data": [model]}

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(render_metrics(engine))

    @app.post("/reset_prefix_cache")
    async def reset_prefix_cache() -> dict[str, bool]:
        return {"success": engine.reset_cache()}

    @app.post("/v1/completions", response_model=None)
    async def completions(
        request: CompletionRequest, http: Request
    ) -> JSONResponse | StreamingResponse:
        if request.model not in (None, config.model):
            message = f"The model `{request.model}` does not exist."
            return error(404, "NotFoundError", message)
        total = len(request.prompt) + request.max_tokens
        if total > config.max_model_len:
            message = f"{total} tokens is over the limit of {config.max_model_len}."
            return error(400, "BadRequestError", message)

        base = {
            "id": f"cmpl-{uuid.uuid4().hex}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": config.model,
        }
        if request.stream:
            return StreamingResponse(
                stream(engine, request, base, http.scope["arrived"]),
                media_type="text/event-stream",
            )
        tokens = engine.generate(
            request.prompt, request.max_tokens, http.scope["arrived"]
        )
        cached = [cached async for cached in tokens][0]
        text = TOKEN_TEXT * request.max_tokens
        return JSONResponse(
            base
            | {
                "choices": [choice(text, "length")],
                "usage": usage(len(request.prompt), request.max_tokens, cached),
            }
        )

    return app


def choice(text: str, finish_reason: str | None) -> dict[str, Any]:
    return {"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason}


async def stream(
    engine: MockEngine, request: CompletionRequest, base: dict[str, Any], arrived: float
) -> AsyncIterator[str]:
    """Server-sent events: one per token, then usage if asked for, then [DONE]."""
    sent = cached = 0
    # aclosing: if the client disconnects, the engine cleans up right away.
    generated = engine.generate(request.prompt, request.max_tokens, arrived)
    async with aclosing(generated) as tokens:
        async for cached_tokens in tokens:
            cached = cached_tokens
            sent += 1
            reason = "length" if sent == request.max_tokens else None
            yield event(base | {"choices": [choice(TOKEN_TEXT, reason)]})
    if request.stream_options and request.stream_options.include_usage:
        counts = usage(len(request.prompt), sent, cached)
        yield event(base | {"choices": [], "usage": counts})
    yield "data: [DONE]\n\n"


def event(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, separators=(',', ':'))}\n\n"
