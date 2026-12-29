"""Tests for reading the workers' load. No network, no real sleeps."""

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx
import pytest

from cacheflow.load_poller import LoadPoller, read_metric
from cacheflow.metrics import RouterMetrics
from cacheflow.policies.base import Worker
from cacheflow.registry import WorkerLoad, WorkerRegistry

ROOT = Path(__file__).resolve().parents[1]
W0 = Worker(id="w0", url="http://worker-0")
W1 = Worker(id="w1", url="http://worker-1")
GOOD = 'vllm:num_requests_running{engine="0"} 2.0\nvllm:num_requests_waiting 5.0\n'
Handler = Callable[[httpx.Request], Awaitable[httpx.Response]]


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def setup(handler: Handler) -> tuple[WorkerRegistry, LoadPoller, Clock]:
    clock = Clock()

    async def forever(_: float) -> None:
        await asyncio.Event().wait()

    registry = WorkerRegistry([W0, W1], max_load_age_s=3, clock=clock)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    poller = LoadPoller(registry, client, 1, timeout_s=60, clock=clock, sleep=forever)
    return registry, poller, clock


async def good(_: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text=GOOD)


def test_stores_what_the_worker_reports() -> None:
    registry, poller, _ = setup(good)
    assert registry.reported_load(W0) is None  # nothing read yet
    assert asyncio.run(poller.poll(W0))
    assert registry.reported_load(W0) == WorkerLoad(2, 5, read_at=100.0)
    assert registry.reported_load(W1) is None


def test_reading_is_dropped_once_too_old() -> None:
    registry, poller, clock = setup(good)
    asyncio.run(poller.poll(W0))
    clock.now += 3
    assert registry.reported_load(W0) is not None
    clock.now += 0.1
    assert registry.reported_load(W0) is None


async def refused(_: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("x")


async def server_error(_: httpx.Request) -> httpx.Response:
    return httpx.Response(500, text=GOOD)


async def other_page(_: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text="hello")


async def not_a_number(_: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text=GOOD.replace("2.0", "NaN"))


@pytest.mark.parametrize("bad", [refused, server_error, other_page, not_a_number])
def test_failed_reading_keeps_the_last_good_one(bad: Handler) -> None:
    async def go() -> None:
        handlers = [good, bad]

        async def handler(request: httpx.Request) -> httpx.Response:
            return await handlers.pop(0)(request)

        registry, poller, clock = setup(handler)
        assert await poller.poll(W0)
        clock.now += 1
        assert not await poller.poll(W0)
        assert registry.reported_load(W0) == WorkerLoad(2, 5, read_at=100.0)

    asyncio.run(go())


def test_failed_readings_make_it_dead_and_a_good_one_brings_it_back() -> None:
    async def go() -> None:
        handlers = [refused, server_error, other_page, good]

        async def handler(request: httpx.Request) -> httpx.Response:
            return await handlers.pop(0)(request)

        registry, poller, clock = setup(handler)
        alive = []
        for _ in range(4):
            clock.now += 1
            await poller.poll(W0)
            alive.append(registry.is_alive(W0))
        assert alive == [True, True, False, True]

    asyncio.run(go())


def test_a_hanging_worker_does_not_hold_up_the_others() -> None:
    async def go() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "worker-0":
                await asyncio.Event().wait()
            return await good(request)

        registry, poller, _ = setup(handler)
        polling = asyncio.create_task(poller.run())
        for _ in range(50):
            await asyncio.sleep(0)
        assert registry.reported_load(W0) is None
        assert registry.reported_load(W1) is not None
        polling.cancel()
        await asyncio.gather(polling, return_exceptions=True)

    asyncio.run(go())


def test_router_metrics_leave_out_workers_without_a_reading() -> None:
    registry, poller, _ = setup(good)
    asyncio.run(poller.poll(W1))
    text = RouterMetrics(registry).render().decode()
    assert 'cacheflow_in_flight_requests{worker="w0"} 0' in text
    assert 'cacheflow_worker_waiting{worker="w1"} 5' in text
    assert 'cacheflow_worker_waiting{worker="w0"}' not in text
    registry.connection_failed(W0)
    text = RouterMetrics(registry).render().decode()
    assert 'cacheflow_worker_alive{worker="w0"} 0' in text
    assert 'cacheflow_worker_alive{worker="w1"} 1' in text
    assert 'cacheflow_in_flight_requests{worker="w0"} 0' in text


def test_reads_a_real_vllm_page_and_adds_up_engines() -> None:
    path = ROOT / "results/measured/week1_ttft_caching_on.metrics.txt"
    assert (
        read_metric(path.read_text(encoding="utf-8"), "vllm:num_requests_waiting") == 0
    )
    assert read_metric('a{engine="0"} 1.0\na{engine="1"} 2.0\nab 9.0\n', "a") == 3
