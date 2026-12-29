"""Reads every worker's /metrics in the background and stores it in the registry."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

import httpx

from cacheflow.policies.base import Worker
from cacheflow.registry import WorkerLoad, WorkerRegistry

log = logging.getLogger(__name__)


def read_metric(text: str, name: str) -> int:
    """One vLLM gauge. A server with several engines has a line for each: add them."""
    values = [
        float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith((f"{name}{{", f"{name} "))
    ]
    if not values:
        raise ValueError(f"no {name} in /metrics")
    return int(sum(values))


class LoadPoller:
    def __init__(
        self,
        registry: WorkerRegistry,
        client: httpx.AsyncClient,
        poll_every_s: float,
        timeout_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._registry = registry
        self._client = client
        self._poll_every_s = poll_every_s
        self._timeout_s = timeout_s
        self._clock = clock
        self._sleep = sleep

    async def run(self) -> None:
        """Poll until cancelled. One loop per worker, so none waits for another."""
        async with asyncio.TaskGroup() as group:
            for worker in self._registry.workers:
                group.create_task(self._poll_forever(worker))

    async def _poll_forever(self, worker: Worker) -> None:
        was_ok = True
        while True:
            ok = await self.poll(worker)
            if ok != was_ok:  # once per change, not once per second
                state = "readable again" if ok else "not readable"
                log.warning("worker %s: /metrics %s", worker.id, state)
            was_ok = ok
            await self._sleep(self._poll_every_s)

    async def poll(self, worker: Worker) -> bool:
        """Read one worker once. On failure the old reading stays and grows too old."""
        asked_at = self._clock()
        try:
            # A limit on the whole request; httpx only limits each step of it.
            async with asyncio.timeout(self._timeout_s):
                reply = await self._client.get(f"{worker.url}/metrics")
            reply.raise_for_status()
            load = WorkerLoad(
                running=read_metric(reply.text, "vllm:num_requests_running"),
                waiting=read_metric(reply.text, "vllm:num_requests_waiting"),
                read_at=asked_at,
            )
        except (httpx.HTTPError, TimeoutError, ValueError, OverflowError):
            self._registry.reading_failed(worker)
            return False
        self._registry.record_load(worker, load)
        return True
