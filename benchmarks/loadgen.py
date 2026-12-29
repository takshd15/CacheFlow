"""Sends planned requests on time and records what happened to each of them.

Open loop: a request goes out at its planned time, even if earlier ones have not
finished. Waiting for answers first would send less traffic to a slow server and so
hide that it is overloaded.
"""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

import httpx
from workloads import PlannedRequest

WORKER_HEADER = "x-cacheflow-worker"


@dataclass
class Result:
    """One request. Holds token counts only, never the prompt."""

    request: int
    planned_s: float
    sent_late_ms: float  # large values: this computer could not keep up
    prompt_tokens: int
    worker: str = ""
    cached_tokens: int | None = None
    output_tokens: int | None = None
    ttft_ms: float | None = None
    total_ms: float | None = None
    error: str = ""  # empty: the reply was complete


Send = Callable[[bytes, Result], Awaitable[None]]


def make_sender(
    client: httpx.AsyncClient, clock: Callable[[], float] = time.monotonic
) -> Send:
    async def send(body: bytes, result: Result) -> None:
        start = clock()
        try:
            async with client.stream(
                "POST",
                "/v1/completions",
                content=body,
                headers={"content-type": "application/json"},
            ) as reply:
                result.worker = reply.headers.get(WORKER_HEADER, "")
                if reply.status_code != 200:
                    result.error = f"HTTP {reply.status_code}"
                    return
                result.error = "incomplete"  # until [DONE] arrives
                async for line in reply.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line.removeprefix("data:").strip()
                    if data == "[DONE]":
                        result.error = ""
                        break
                    event = json.loads(data)
                    if "error" in event:
                        result.error = f"error event {event['error'].get('code')}"
                        return
                    if event.get("choices"):
                        now = round((clock() - start) * 1000, 3)
                        result.total_ms = now
                        if result.ttft_ms is None:
                            result.ttft_ms = now
                    if usage := event.get("usage"):
                        details = usage.get("prompt_tokens_details") or {}
                        result.cached_tokens = details.get("cached_tokens")
                        result.output_tokens = usage["completion_tokens"]
        except (httpx.HTTPError, ValueError) as exc:
            result.error = type(exc).__name__

    return send


def encode(model: str, request: PlannedRequest) -> bytes:
    body = {
        "model": model,
        "prompt": request.prompt,
        "max_tokens": request.max_tokens,
        "temperature": 0,
        "ignore_eos": True,  # always produce exactly max_tokens
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    return json.dumps(body, separators=(",", ":")).encode()


async def run(
    requests: Sequence[PlannedRequest],
    model: str,
    send: Send,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> list[Result]:
    # Encoded before the start, so that this work does not make requests late.
    bodies = [encode(model, request) for request in requests]
    results = []
    start = clock()
    async with asyncio.TaskGroup() as group:
        for number, (request, body) in enumerate(zip(requests, bodies, strict=True)):
            await sleep(max(0.0, start + request.at_s - clock()))
            late = clock() - start - request.at_s
            result = Result(
                request=number,
                planned_s=round(request.at_s, 6),
                sent_late_ms=round(late * 1000, 3),
                prompt_tokens=len(request.prompt),
            )
            results.append(result)
            group.create_task(send(body, result))  # not awaited: open loop
    return results
