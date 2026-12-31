"""Tests for the mock worker. Time is virtual and HTTP stays in memory."""

import asyncio
import heapq
import json
import re
from collections.abc import Awaitable
from contextlib import aclosing
from dataclasses import replace
from itertools import count
from pathlib import Path
from typing import Any

import httpx
import pytest

from cacheflow.mock_worker.engine import MockConfig, MockEngine, PrefixCache, Timing
from cacheflow.mock_worker.server import create_app, render_metrics

ROOT = Path(__file__).resolve().parents[1]
# Easy numbers: a prompt of n uncached tokens takes n ms, a reply token 5 ms.
CONFIG = MockConfig(
    model="fake/model",
    timing=Timing(0, 0, 0, 1, 0, 5),
    block_size=4,
    cache_capacity_tokens=400,
    max_running_requests=8,
    max_model_len=100,
)


class VirtualTime:
    """A clock that jumps to the next deadline as soon as every task is waiting."""

    def __init__(self) -> None:
        self.now = 0.0
        self._waiting: list[tuple[float, int, asyncio.Future[None]]] = []
        self._order = count()

    async def sleep(self, seconds: float) -> None:
        future = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiting, (self.now + seconds, next(self._order), future))
        await future

    async def run(self, *work: Awaitable[Any]) -> list[Any]:
        everything = asyncio.ensure_future(asyncio.gather(*work))
        while not everything.done():
            for _ in range(50):  # let every task run until it waits
                await asyncio.sleep(0)
            if self._waiting:
                self.now, _, future = heapq.heappop(self._waiting)
                if not future.done():
                    future.set_result(None)
        return everything.result()


def engine_with_time(config: MockConfig = CONFIG) -> tuple[MockEngine, VirtualTime]:
    time = VirtualTime()
    return MockEngine(config, clock=lambda: time.now, sleep=time.sleep), time


async def token_times(
    engine: MockEngine, time: VirtualTime, prompt: range, max_tokens: int = 1
) -> list[int]:
    """The time of each output token in ms."""
    tokens = engine.generate(prompt, max_tokens)
    return [round(time.now * 1000) async for _ in tokens]


def test_timing_counts_uncached_and_squared_tokens() -> None:
    timing = Timing(100, 1, 0.5, 2, 0.1, 100)
    # 1 fixed + 0.5*10 per prompt token + 2*6 uncached + 0.1*(100 - 16)
    assert timing.prefill_ms(10, 4) == pytest.approx(1 + 5 + 12 + 8.4)


def test_cache_reuses_full_blocks_of_the_same_start_only() -> None:
    cache = PrefixCache(block_size=4, capacity_tokens=400)
    assert cache.use(range(10)) == 0
    assert cache.use(range(10)) == 8  # two full blocks, not 10 tokens
    assert cache.use([9, *range(1, 10)]) == 0  # a different first token


def test_cache_always_leaves_the_last_token_to_compute() -> None:
    cache = PrefixCache(block_size=4, capacity_tokens=400)
    cache.use(range(8))
    assert cache.use(range(8)) == 4


def test_cache_forgets_the_least_recently_used_prompt() -> None:
    cache = PrefixCache(block_size=4, capacity_tokens=16)
    a, b, c = range(0, 9), range(100, 109), range(200, 209)
    cache.use(a)
    cache.use(b)
    cache.use(a)  # now b is the oldest
    cache.use(c)
    assert cache.use(a) == 8
    assert cache.use(b) == 0


def test_cache_evicts_the_end_of_a_prompt_before_its_start() -> None:
    cache = PrefixCache(block_size=4, capacity_tokens=16)
    cache.use(range(13))  # three blocks
    cache.use(range(100, 109))  # two blocks: one has to go
    assert cache.use(range(13)) == 8


def test_cached_prompt_is_faster_and_reply_tokens_follow_steadily() -> None:
    async def go() -> None:
        engine, time = engine_with_time()
        assert await time.run(token_times(engine, time, range(41), 3)) == [[41, 46, 51]]
        start = round(time.now * 1000)
        [[first]] = await time.run(token_times(engine, time, range(41)))
        assert first - start == 1  # 40 of 41 tokens cached
        assert engine.stats.cache_hits == 40

    asyncio.run(go())


def test_caching_off_never_reuses_anything() -> None:
    async def go() -> None:
        engine, time = engine_with_time(replace(CONFIG, prefix_caching=False))
        await time.run(token_times(engine, time, range(41)))
        assert await time.run(token_times(engine, time, range(41))) == [[82]]
        assert (engine.stats.cache_queries, engine.stats.cache_hits) == (0, 0)

    asyncio.run(go())


def test_prompts_take_turns_on_the_gpu() -> None:
    async def go() -> None:
        engine, time = engine_with_time()
        prompts = [range(start, start + 20) for start in (0, 100, 200)]
        times = await time.run(*(token_times(engine, time, p) for p in prompts))
        assert times == [[20], [40], [60]]

    asyncio.run(go())


def test_time_already_spent_since_arrival_is_not_added_on_top() -> None:
    async def go() -> None:
        engine, time = engine_with_time()
        time.now = 0.015  # reading the request took 15 ms

        async def one() -> int:
            tokens = engine.generate(range(20), 1, arrived=0.0)
            return [round(time.now * 1000) async for _ in tokens][0]

        assert await time.run(one()) == [20]

    asyncio.run(go())


def test_a_late_wake_up_does_not_delay_the_next_prompt() -> None:
    async def go() -> None:
        time = VirtualTime()

        async def oversleep(seconds: float) -> None:
            await time.sleep(seconds + 0.003 if seconds else 0)

        engine = MockEngine(CONFIG, clock=lambda: time.now, sleep=oversleep)
        prompts = [range(start, start + 20) for start in (0, 100, 200)]
        times = await time.run(*(token_times(engine, time, p) for p in prompts))
        assert times == [[23], [43], [63]]  # 3 ms late each, not 3, 6, 9

    asyncio.run(go())


def test_a_cancelled_prompt_frees_the_gpu_at_once() -> None:
    async def go() -> None:
        engine, time = engine_with_time()
        long = asyncio.ensure_future(token_times(engine, time, range(90)))
        for _ in range(50):
            await asyncio.sleep(0)
        long.cancel()
        await asyncio.gather(long, return_exceptions=True)
        assert await time.run(token_times(engine, time, range(100, 120))) == [[20]]

    asyncio.run(go())


def test_running_limit_makes_requests_wait_for_whole_replies() -> None:
    async def go() -> None:
        engine, time = engine_with_time(replace(CONFIG, max_running_requests=1))
        a, b = range(20), range(100, 120)
        times = await time.run(
            token_times(engine, time, a, 3), token_times(engine, time, b)
        )
        assert times == [[20, 25, 30], [50]]

    asyncio.run(go())


def test_counts_return_to_zero_when_clients_leave() -> None:
    async def go() -> None:
        engine, time = engine_with_time()
        prompts = [range(start, start + 20) for start in (0, 100)]
        tasks = [
            asyncio.ensure_future(token_times(engine, time, prompt))
            for prompt in prompts
        ]
        for _ in range(50):
            await asyncio.sleep(0)
        assert (engine.stats.running, engine.stats.waiting) == (1, 1)
        for task in reversed(tasks):  # the waiting one first
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        stats = engine.stats
        assert (stats.running, stats.waiting, stats.tokens_in_use) == (0, 0, 0)

        async def leave_during_reply() -> None:
            async with aclosing(engine.generate(range(20), 5)) as tokens:
                async for _ in tokens:
                    break

        await time.run(leave_during_reply())
        assert (stats.running, stats.waiting, stats.tokens_in_use) == (0, 0, 0)

    asyncio.run(go())


def call(method: str, path: str, body: dict[str, Any] | None = None) -> httpx.Response:
    async def go() -> httpx.Response:
        engine, time = engine_with_time()
        transport = httpx.ASGITransport(app=create_app(engine))
        async with httpx.AsyncClient(transport=transport, base_url="http://x") as c:
            [response] = await time.run(c.request(method, path, json=body))
            return response

    return asyncio.run(go())


def test_stream_has_one_event_per_token_then_usage_then_done() -> None:
    body = {
        "prompt": [1, 2, 3],
        "max_tokens": 2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    response = call("POST", "/v1/completions", body)
    assert response.headers["content-type"].startswith("text/event-stream")
    *events, done, end = response.text.split("\n\n")
    assert (done, end) == ("data: [DONE]", "")
    first, last, usage = (json.loads(e.removeprefix("data: ")) for e in events)
    assert first["choices"][0]["finish_reason"] is None
    assert last["choices"][0]["finish_reason"] == "length"
    assert usage["choices"] == []
    assert usage["usage"] == {
        "prompt_tokens": 3,
        "total_tokens": 5,
        "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 0},
    }


def test_reply_without_streaming() -> None:
    response = call("POST", "/v1/completions", {"prompt": [1, 2, 3], "max_tokens": 2})
    assert response.json()["usage"]["completion_tokens"] == 2
    assert response.json()["choices"][0]["text"] == " mock mock"


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"prompt": "secret text"}, 400),  # the mock has no tokenizer
        ({"prompt": []}, 400),
        ({"prompt": [1], "max_tokens": 0}, 400),
        ({"prompt": [1] * 99, "max_tokens": 2}, 400),  # over max_model_len
        ({"prompt": [1], "model": "other"}, 404),
    ],
)
def test_bad_requests_get_an_error_without_the_prompt(
    body: dict[str, Any], status: int
) -> None:
    response = call("POST", "/v1/completions", body)
    assert response.status_code == status
    assert response.json()["error"]["code"] == status
    assert "secret text" not in response.text


def test_health_and_version_say_it_is_a_mock() -> None:
    assert call("GET", "/health").status_code == 200
    assert "simulated" in call("GET", "/version").json()["version"]


def test_metric_names_types_and_labels_match_the_real_server() -> None:
    real = (ROOT / "results/measured/week1_ttft_caching_on.metrics.txt").read_text()
    engine = MockEngine(replace(CONFIG, model="Qwen/Qwen3-1.7B"))

    def shape(text: str) -> set[str]:
        types = set(re.findall(r"^# TYPE vllm:.*$", text, re.MULTILINE))
        return types | set(re.findall(r"^vllm:\w+\{.*\}", text, re.MULTILINE))

    mock = shape(render_metrics(engine))
    assert len(mock) == 16  # 8 metrics, a type and a value line each
    assert mock <= shape(real)


def test_clearing_the_cache_is_refused_while_a_request_runs() -> None:
    engine, time = engine_with_time()
    prompt = range(20)
    refused: list[bool] = []

    async def clear_during_the_request() -> None:
        await time.sleep(0.001)
        refused.append(engine.reset_cache())

    asyncio.run(time.run(token_times(engine, time, prompt), clear_during_the_request()))
    assert refused == [False]
    hits = engine.stats.cache_hits
    assert engine.reset_cache()
    asyncio.run(time.run(token_times(engine, time, prompt)))
    assert engine.stats.cache_hits == hits  # nothing was cached any more
