"""Tests for the router. The workers are fake and everything stays in memory."""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from cacheflow.mock_worker.engine import load_config as load_mock_config
from cacheflow.policies.base import RoutingPolicy, Worker
from cacheflow.policies.cache_load import CacheLoadPolicy
from cacheflow.policies.cache_only import CacheOnlyPolicy
from cacheflow.policies.round_robin import RoundRobinPolicy
from cacheflow.prefix_tree import PrefixTree
from cacheflow.reading_time import ReadingTime
from cacheflow.registry import WorkerRegistry
from cacheflow.router.app import create_app, make_client
from cacheflow.router.config import load_config

ROOT = Path(__file__).resolve().parents[1]
BODY = b'{"prompt": [1, 2, 3],  "stream": true, "unknown": "kept"}'
SSE = {"content-type": "text/event-stream"}
Handler = Callable[[httpx.Request], Awaitable[httpx.Response]]


class Stream(httpx.AsyncByteStream):
    """A worker's reply: byte strings to send, events to wait for, errors to raise."""

    def __init__(self, *steps: bytes | asyncio.Event | Exception) -> None:
        self._steps = steps
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for step in self._steps:
            if isinstance(step, asyncio.Event):
                await step.wait()
            elif isinstance(step, Exception):
                raise step
            else:
                yield step

    async def aclose(self) -> None:
        self.closed = True


def replies(stream: Stream) -> Handler:
    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers=SSE, stream=stream)

    return handler


class Call:
    """One request to the router, spoken as raw ASGI so a client can leave early."""

    def __init__(
        self, handler: Handler, workers: int = 1, policy: RoutingPolicy | None = None
    ) -> None:
        self.registry = WorkerRegistry(
            Worker(id=f"w{i}", url=f"http://worker-{i}") for i in range(workers)
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self._app = create_app(self.registry, policy or RoundRobinPolicy(), client)
        self.leave = asyncio.Event()
        self.status = 0
        self.headers: dict[str, str] = {}
        self.body = b""
        self.complete = False

    async def run(self, body: bytes = BODY) -> None:
        self.status, self.body, self.complete = 0, b"", False
        incoming = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive() -> dict[str, Any]:
            if incoming:
                return incoming.pop()
            await self.leave.wait()
            return {"type": "http.disconnect"}

        async def send(message: Any) -> None:
            if message["type"] == "http.response.start":
                self.status = message["status"]
                self.headers = {k.decode(): v.decode() for k, v in message["headers"]}
            else:
                self.body += message.get("body", b"")
                self.complete = not message.get("more_body", False)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/completions",
            "raw_path": b"/v1/completions",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("test", 1),
            "server": ("test", 2),
        }
        await self._app(scope, receive, send)

    @property
    def in_flight(self) -> int:
        # Not from the snapshot, which leaves out dead workers.
        return sum(map(self.registry.in_flight, self.registry.workers))

    async def metrics(self) -> dict[str, float]:
        """The router's own /metrics page, as {'name{labels}': value}."""
        transport = httpx.ASGITransport(self._app)
        async with httpx.AsyncClient(transport=transport, base_url="http://r") as http:
            page = (await http.get("/metrics")).text
        lines = [x.rsplit(" ", 1) for x in page.splitlines() if not x.startswith("#")]
        return {name: float(value) for name, value in lines}


async def settle() -> None:
    """Let every task run until it waits for something."""
    for _ in range(50):
        await asyncio.sleep(0)


def test_passes_request_and_reply_on_unchanged() -> None:
    async def go() -> None:
        seen: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            stream = Stream(b"data: a\n\nda", b"ta: [DONE]\n\n")
            return httpx.Response(200, headers=SSE, stream=stream)

        call = Call(handler)
        await call.run()
        assert seen[0].url == "http://worker-0/v1/completions"
        assert seen[0].content == BODY
        assert call.status == 200
        assert call.headers["content-type"] == "text/event-stream"
        assert call.body == b"data: a\n\ndata: [DONE]\n\n"
        assert call.complete
        assert call.in_flight == 0

    asyncio.run(go())


def test_sends_the_first_piece_before_the_worker_is_done() -> None:
    async def go() -> None:
        more = asyncio.Event()
        call = Call(replies(Stream(b"first ", more, b"second")))
        task = asyncio.create_task(call.run())
        await settle()
        assert (call.body, call.complete, call.in_flight) == (b"first ", False, 1)
        more.set()
        await task
        assert (call.body, call.complete, call.in_flight) == (b"first second", True, 0)

    asyncio.run(go())


def test_policy_decides_and_the_header_names_the_worker() -> None:
    async def go() -> list[str]:
        async def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers=SSE, stream=Stream(b"x"))

        call = Call(handler, workers=2)
        names = []
        for _ in range(3):
            await call.run()
            names.append(call.headers["x-cacheflow-worker"])
        return names

    assert asyncio.run(go()) == ["w0", "w1", "w0"]


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (httpx.ConnectError("x"), 502),
        (httpx.RemoteProtocolError("x"), 502),
        (httpx.ConnectTimeout("x"), 504),
        (httpx.ReadTimeout("x"), 504),
    ],
)
def test_failure_before_the_reply_gives_an_error_status(
    error: Exception, status: int
) -> None:
    async def go() -> None:
        async def handler(_: httpx.Request) -> httpx.Response:
            raise error

        call = Call(handler)
        await call.run()
        assert call.status == status
        assert json.loads(call.body)["error"]["code"] == status
        assert call.headers["x-cacheflow-worker"] == "w0"
        assert call.in_flight == 0

    asyncio.run(go())


@pytest.mark.parametrize(
    ("error", "code"), [(httpx.ReadError("x"), 502), (httpx.ReadTimeout("x"), 504)]
)
def test_failure_during_the_reply_never_looks_complete(
    error: Exception, code: int
) -> None:
    async def go() -> None:
        call = Call(replies(Stream(b"data: a\n\n", error)))
        await call.run()
        assert call.status == 200  # already sent
        events = [e for e in call.body.decode().split("\n\n") if e]
        assert events[0] == "data: a"
        assert json.loads(events[1].removeprefix("data: "))["error"]["code"] == code
        assert len(events) == 2  # no [DONE]
        assert call.in_flight == 0

    asyncio.run(go())


class Pool:
    """Fake workers with a reply or an error each. Remembers who was asked."""

    def __init__(self, *replies: Stream | Exception) -> None:
        self._replies = replies
        self.asked: list[str] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        number = int(request.url.host.removeprefix("worker-"))
        self.asked.append(f"w{number}")
        reply = self._replies[number]
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(200, headers=SSE, stream=reply)


@pytest.mark.parametrize(
    "broken",
    [
        httpx.ConnectError("x"),
        httpx.ReadError("x"),
        # The worker's 200 has arrived, but no token yet.
        Stream(httpx.RemoteProtocolError("x")),
    ],
)
def test_another_worker_helps_if_nothing_was_received(
    broken: Stream | Exception,
) -> None:
    async def go() -> None:
        pool, policy = Pool(broken, Stream(b"good")), cache_load()
        call = Call(pool, workers=2, policy=policy)
        await call.run()
        assert pool.asked == ["w0", "w1"]
        assert (call.status, call.body, call.complete) == (200, b"good", True)
        assert call.headers["x-cacheflow-worker"] == "w1"
        assert call.in_flight == 0
        assert (policy.waiting_ms("w0"), policy.waiting_ms("w1")) == (0, 0)

    asyncio.run(go())


@pytest.mark.parametrize(
    "broken",
    [
        Stream(b"data: a\n\n", httpx.ReadError("x")),  # part of it was received
        httpx.ReadTimeout("x"),  # the worker may still be busy with it
        httpx.ConnectTimeout("x"),
    ],
)
def test_no_second_try_when_it_is_not_safe(broken: Stream | Exception) -> None:
    async def go() -> None:
        pool = Pool(broken, Stream(b"good"))
        call = Call(pool, workers=2)
        await call.run()
        assert pool.asked == ["w0"]
        assert b"good" not in call.body

    asyncio.run(go())


def test_tries_only_one_other_worker() -> None:
    async def go() -> None:
        pool = Pool(*[httpx.ReadError("x")] * 3)
        call = Call(pool, workers=3)
        await call.run()
        assert len(set(pool.asked)) == len(pool.asked) == 2
        assert (call.status, call.headers["x-cacheflow-worker"]) == (502, pool.asked[1])

    asyncio.run(go())


def test_dead_workers_get_no_more_requests() -> None:
    async def go() -> None:
        refused = httpx.ConnectError("x")
        pool = Pool(refused, Stream(b"good"))
        call = Call(pool, workers=2)
        for _ in range(4):
            await call.run()
            assert call.status == 200
        assert pool.asked == ["w0", "w1", "w1", "w1", "w1"]

        call = Call(Pool(refused, refused), workers=2)
        await call.run()
        assert call.status == 502
        await call.run()
        assert call.status == 503  # nobody left

    asyncio.run(go())


def test_metrics_count_how_every_try_ended() -> None:
    async def go() -> None:
        broken = httpx.ReadError("x")
        call = Call(Pool(broken, Stream(b"good")), workers=2, policy=cache_load())
        await call.run()
        seen = await call.metrics()
        assert seen['cacheflow_tries_total{outcome="failed",worker="w0"}'] == 1
        assert seen['cacheflow_tries_total{outcome="ok",worker="w1"}'] == 1
        assert seen['cacheflow_tries_total{outcome="failed",worker="w1"}'] == 0
        assert seen["cacheflow_retries_total"] == 1
        # Only for the worker that answered.
        assert seen['cacheflow_ttft_seconds_count{worker="w0"}'] == 0
        assert seen['cacheflow_ttft_seconds_count{worker="w1"}'] == 1

        stream = Stream(b"data: a\n\n", asyncio.Event())
        call = Call(replies(stream))
        task = asyncio.create_task(call.run())
        await settle()
        call.leave.set()
        await task
        seen = await call.metrics()
        assert seen['cacheflow_tries_total{outcome="left",worker="w0"}'] == 1

        call = Call(Pool(), workers=0)
        await call.run()
        assert (await call.metrics())["cacheflow_no_worker_total"] == 1

    asyncio.run(go())


def test_metrics_show_what_the_policy_expected_to_be_cached() -> None:
    async def go() -> None:
        body = json.dumps({"prompt": [7] * 100}).encode()
        call = Call(Pool(Stream(b"x")), policy=cache_load())
        await call.run(body)
        await call.run(body)  # now its first block of 64 tokens should be cached
        seen = await call.metrics()
        assert seen['cacheflow_routed_prompt_tokens_total{worker="w0"}'] == 200
        assert seen['cacheflow_expected_cached_tokens_total{worker="w0"}'] == 64

        call = Call(Pool(Stream(b"x")))  # round-robin does not know
        await call.run(body)
        assert not [name for name in await call.metrics() if "expected" in name]

    asyncio.run(go())


def test_client_leaving_before_the_worker_answers_frees_the_count() -> None:
    async def go() -> None:
        async def handler(_: httpx.Request) -> httpx.Response:
            await asyncio.Event().wait()  # never answers
            raise AssertionError

        call = Call(handler)
        task = asyncio.create_task(call.run())
        await settle()
        assert call.in_flight == 1
        call.leave.set()
        await task
        assert call.in_flight == 0

    asyncio.run(go())


def test_client_leaving_during_the_reply_closes_the_worker_stream() -> None:
    async def go() -> None:
        stream = Stream(b"data: a\n\n", asyncio.Event())
        call = Call(replies(stream))
        task = asyncio.create_task(call.run())
        await settle()
        assert (call.in_flight, stream.closed) == (1, False)
        call.leave.set()
        await task
        assert (call.in_flight, stream.closed) == (0, True)

    asyncio.run(go())


def cache_load() -> CacheLoadPolicy:
    # Every request counts as 1 ms of reading.
    return CacheLoadPolicy(PrefixTree(64, 640), ReadingTime(1, 0, 0, 0))


def test_reading_is_done_at_the_first_token() -> None:
    async def go() -> None:
        first, rest = asyncio.Event(), asyncio.Event()
        policy = cache_load()
        call = Call(replies(Stream(first, b"a", rest, b"b")), policy=policy)
        task = asyncio.create_task(call.run())
        await settle()
        assert (policy.waiting_ms("w0"), call.in_flight) == (1, 1)
        first.set()
        await settle()
        assert (policy.waiting_ms("w0"), call.in_flight) == (0, 1)
        rest.set()
        await task

    asyncio.run(go())


@pytest.mark.parametrize("error", [httpx.ConnectError("x"), httpx.ReadTimeout("x")])
def test_failed_requests_do_not_stay_in_the_queue(error: Exception) -> None:
    async def go() -> None:
        policy = cache_load()
        await Call(replies(Stream(error)), policy=policy).run()
        assert policy.waiting_ms("w0") == 0

    asyncio.run(go())


def test_clients_that_leave_do_not_stay_in_the_queue() -> None:
    async def go() -> None:
        policy = cache_load()
        call = Call(replies(Stream(asyncio.Event())), policy=policy)
        task = asyncio.create_task(call.run())
        await settle()
        assert policy.waiting_ms("w0") == 1
        call.leave.set()
        await task
        assert policy.waiting_ms("w0") == 0

    asyncio.run(go())


def test_worker_errors_are_passed_on() -> None:
    async def go() -> None:
        async def handler(_: httpx.Request) -> httpx.Response:
            stream = Stream(b'{"error": "no such model"}')
            return httpx.Response(404, stream=stream)

        call = Call(handler)
        await call.run()
        assert (call.status, json.loads(call.body)) == (404, {"error": "no such model"})

    asyncio.run(go())


def test_no_workers_gives_503() -> None:
    async def go() -> None:
        call = Call(replies(Stream()), workers=0)
        await call.run()
        assert call.status == 503

    asyncio.run(go())


@pytest.mark.parametrize(
    "body",
    [b'{"prompt": "secret"}', b'{"prompt": []}', b'{"x": "secret"}', b"secret", b""],
)
def test_bad_requests_are_refused_without_repeating_them(body: bytes) -> None:
    async def go() -> None:
        async def handler(_: httpx.Request) -> httpx.Response:
            raise AssertionError("must not reach a worker")

        call = Call(handler)
        await call.run(body)
        assert call.status == 400
        assert b"secret" not in call.body

    asyncio.run(go())


def test_local_config_has_four_workers_and_a_policy() -> None:
    config = load_config(ROOT / "configs/local.toml")
    assert len(WorkerRegistry(config.workers).snapshot()) == 4
    assert isinstance(config.make_policy(), RoundRobinPolicy)
    assert make_client(config).timeout == httpx.Timeout(120, connect=5)


def test_docker_config_differs_only_in_policy_and_addresses() -> None:
    local = load_config(ROOT / "configs/local.toml")
    docker = load_config(ROOT / "configs/docker.toml")
    assert docker.policy == "cache_load"
    assert [w.id for w in docker.workers] == [w.id for w in local.workers]
    assert replace(docker, policy=local.policy, workers=local.workers) == local


def test_gpu_config_is_the_local_one_with_two_workers() -> None:
    local = load_config(ROOT / "configs/local.toml")
    gpu = load_config(ROOT / "configs/gpu.toml")
    assert gpu == replace(local, workers=local.workers[:2])


def test_cache_only_policy_uses_the_config() -> None:
    config = replace(load_config(ROOT / "configs/local.toml"), policy="cache_only")
    assert isinstance(config.make_policy(), CacheOnlyPolicy)
    # The router's guess has the same limits as the workers' real caches.
    mock = load_mock_config(ROOT / "configs/mock_worker.toml")
    assert config.block_size == mock.block_size
    assert config.max_tokens_per_worker == mock.cache_capacity_tokens


def test_reading_time_is_the_formula_fitted_in_week_1() -> None:
    config = replace(load_config(ROOT / "configs/local.toml"), policy="cache_load")
    assert isinstance(config.make_policy(), CacheLoadPolicy)
    timing = load_mock_config(ROOT / "configs/mock_worker.toml").timing
    for prompt, cached in [(2048, 0), (8320, 8192), (16384, 8192)]:
        estimate = config.reading_time.estimate_ms(prompt, cached)
        assert estimate == pytest.approx(timing.prefill_ms(prompt, cached))


def test_unknown_policy_is_refused(tmp_path: Path) -> None:
    text = (ROOT / "configs/local.toml").read_text(encoding="utf-8")
    path = tmp_path / "bad.toml"
    path.write_text(text.replace('"round_robin"', '"fastest"'), encoding="utf-8")
    with pytest.raises(ValueError, match="round_robin, least_load"):
        load_config(path)
