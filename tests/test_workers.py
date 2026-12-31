"""Tests for what the benchmark asks the workers. No network and no real waiting."""

from collections.abc import Callable

import httpx
import pytest
import workers

URLS = ["http://w0", "http://w1"]
Handler = Callable[[httpx.Request], httpx.Response]


def metrics(running: int = 0, waiting: int = 0) -> str:
    return (
        "# TYPE vllm:num_requests_running gauge\n"
        f'vllm:num_requests_running{{engine="0"}} {running}.0\n'
        f'vllm:num_requests_waiting{{engine="0"}} {waiting}.0\n'
        f'vllm:num_requests_waiting_by_reason{{reason="capacity"}} 9.0\n'
        'vllm:request_success_total{finished_reason="length"} 5.0\n'
        'vllm:request_success_total{finished_reason="abort"} 2.0\n'
    )


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[[Handler], list[float]]:
    """Answer all requests with a function. Returns the list of waits."""

    def start(handler: Handler) -> list[float]:
        client = httpx.Client(transport=httpx.MockTransport(handler))

        def send(method: str) -> Callable[..., httpx.Response]:
            return lambda url, **_: client.request(method, url)

        waits: list[float] = []
        monkeypatch.setattr(workers.httpx, "get", send("GET"))
        monkeypatch.setattr(workers.httpx, "post", send("POST"))
        monkeypatch.setattr(workers.time, "sleep", waits.append)
        monkeypatch.setattr(workers.time, "monotonic", lambda: sum(waits))
        return waits

    return start


def test_adds_up_all_labels_of_exactly_this_metric() -> None:
    text = metrics(waiting=3)
    assert workers.metric(text, "request_success_total") == 7
    assert workers.metric(text, "num_requests_waiting") == 3
    with pytest.raises(SystemExit):
        workers.metric(text, "no_such_metric")


def test_waits_for_running_requests_before_clearing(serve) -> None:
    seen: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.method == "POST":
            return httpx.Response(200, json={"success": True})
        return httpx.Response(200, text=metrics(running=len(seen) < 3))

    waits = serve(answer)
    workers.clear_caches(["http://w0"])
    assert seen == ["/metrics", "/metrics", "/metrics", "/reset_prefix_cache"]
    assert len(waits) == 2


def test_stops_if_a_cache_is_not_cleared(serve) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"success": False})
        return httpx.Response(200, text=metrics())

    serve(refuse)
    with pytest.raises(SystemExit, match="did not clear"):
        workers.clear_caches(URLS)


def test_explains_a_missing_endpoint(serve) -> None:
    def missing(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(404)
        return httpx.Response(200, text=metrics())

    serve(missing)
    with pytest.raises(SystemExit, match="VLLM_SERVER_DEV_MODE"):
        workers.clear_caches(URLS)


def test_a_worker_that_stays_busy_is_an_error(serve) -> None:
    serve(lambda _: httpx.Response(200, text=metrics(running=1)))
    with pytest.raises(SystemExit, match="still busy"):
        workers.wait_until_idle(URLS)


def test_workers_must_run_the_same_version(serve) -> None:
    serve(lambda r: httpx.Response(200, json={"version": r.url.host}))
    with pytest.raises(SystemExit, match="different versions"):
        workers.engine(URLS)
