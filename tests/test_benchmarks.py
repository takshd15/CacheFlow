"""Tests for the load generator. Fake clock, no network."""

import asyncio
import csv
import json
from pathlib import Path

import httpx
import pytest
from loadgen import Result, make_sender, run
from run import percentile, save, summarize
from workloads import WORKLOADS, PlannedRequest, plan

BLOCK = 64


def test_same_seed_gives_the_same_traffic() -> None:
    for name in WORKLOADS:
        assert plan(name, 42, 5, 20) == plan(name, 42, 5, 20)
        assert plan(name, 42, 5, 20) != plan(name, 43, 5, 20)


def test_another_rate_changes_the_times_but_not_the_prompts() -> None:
    slow, fast = plan("chat", 42, 1, 50), plan("chat", 42, 10, 50)
    assert [r.prompt for r in slow] == [r.prompt for r in fast]
    assert [r.at_s for r in fast] == pytest.approx([r.at_s / 10 for r in slow])


def test_requests_come_in_order_at_about_the_asked_rate() -> None:
    times = [r.at_s for r in plan("shared_prefix", 42, 10, 2000)]
    assert times == sorted(times)
    assert times[-1] == pytest.approx(200, rel=0.1)


def starts(name: str, count: int) -> list[tuple[int, ...]]:
    return [r.prompt[:BLOCK] for r in plan(name, 42, 5, count)]


def test_workloads_share_as_much_as_they_say() -> None:
    assert len(set(starts("shared_prefix", 100))) == 8
    assert len(set(starts("documents", 400))) <= 40
    assert len(set(starts("documents_24", 400))) <= 24
    assert len(set(starts("unique", 100))) == 100
    assert len(set(starts("one_app", 100))) == 1


def test_four_in_five_viral_questions_are_about_one_document() -> None:
    documents = starts("viral", 1000)
    most_popular = max(map(documents.count, set(documents)))
    assert most_popular / len(documents) == pytest.approx(0.8, abs=0.04)
    assert len(set(documents)) == 20


def test_every_chat_turn_repeats_the_one_before() -> None:
    last: dict[tuple[int, ...], tuple[int, ...]] = {}
    longer = 0
    for request in plan("chat", 42, 5, 300):
        start = request.prompt[:BLOCK]
        if start in last:
            before = last[start]
            assert request.prompt[: len(before)] == before
            assert len(request.prompt) > len(before)
            longer += 1
        last[start] = request.prompt
    assert longer > 100


def test_slow_server_does_not_delay_the_next_send() -> None:
    now = 0.0
    sent: list[float] = []

    async def sleep(seconds: float) -> None:
        nonlocal now
        await asyncio.sleep(0)  # what was just sent starts before time moves
        now += seconds

    async def go() -> list[Result]:
        finish = asyncio.Event()

        async def never_done(_: bytes, __: Result) -> None:
            sent.append(now)
            if len(sent) == 3:  # only now may any reply finish
                finish.set()
            await finish.wait()

        requests = [PlannedRequest(at, (1,)) for at in (1.0, 1.5, 4.0)]
        return await run(requests, "m", never_done, clock=lambda: now, sleep=sleep)

    results = asyncio.run(asyncio.wait_for(go(), timeout=10))
    assert sent == [1.0, 1.5, 4.0]
    assert [r.sent_late_ms for r in results] == [0, 0, 0]


def sse(*events: dict[str, object] | str) -> bytes:
    lines = [e if isinstance(e, str) else json.dumps(e) for e in events]
    return "".join(f"data: {line}\n\n" for line in lines).encode()


TOKEN: dict[str, object] = {"choices": [{"text": ""}]}
USAGE: dict[str, object] = {
    "choices": [],
    "usage": {"completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 64}},
}


def send_one(handler: httpx.MockTransport) -> Result:
    async def go() -> Result:
        ticks = iter(range(100))
        result = Result(0, 0, 0, prompt_tokens=3)
        async with httpx.AsyncClient(transport=handler, base_url="http://x") as client:
            await make_sender(client, clock=lambda: next(ticks))(b"{}", result)
        return result

    return asyncio.run(go())


def answer(content: bytes, status: int = 200) -> httpx.MockTransport:
    headers = {"x-cacheflow-worker": "w1"}
    return httpx.MockTransport(
        lambda _: httpx.Response(status, headers=headers, content=content)
    )


def test_records_times_tokens_and_worker() -> None:
    result = send_one(answer(sse(TOKEN, TOKEN, USAGE, "[DONE]")))
    assert (result.worker, result.error) == ("w1", "")
    assert (result.ttft_ms, result.total_ms) == (1000, 2000)
    assert (result.cached_tokens, result.output_tokens) == (64, 2)


@pytest.mark.parametrize(
    ("content", "status", "error"),
    [
        (b"", 503, "HTTP 503"),
        (sse(TOKEN), 200, "incomplete"),
        (sse(TOKEN, {"error": {"code": 502}}), 200, "error event 502"),
        (sse("not json"), 200, "JSONDecodeError"),
    ],
)
def test_failures_are_recorded_not_raised(
    content: bytes, status: int, error: str
) -> None:
    assert send_one(answer(content, status)).error == error


def test_lost_connection_is_recorded() -> None:
    def refuse(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("x")

    assert send_one(httpx.MockTransport(refuse)).error == "ConnectError"


def test_percentile_is_a_value_that_occurred() -> None:
    values = [float(n) for n in range(1, 201)]
    assert percentile(values, 99) == 198
    assert percentile([5.0], 99) == 5


def test_saves_one_row_per_request_and_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "new" / "r.csv"
    results = [
        Result(0, 0.5, 0.1, 3, worker="w0", ttft_ms=10.0),
        Result(1, 0.9, 0.2, 3, error="HTTP 503"),
    ]
    save(path, {"workload": "unique", "policy": "least_load"}, results)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[:2] == ["# workload: unique", "# policy: least_load"]
    rows = list(csv.DictReader(lines[2:]))
    assert [(r["policy"], r["worker"], r["error"]) for r in rows] == [
        ("least_load", "w0", ""),
        ("least_load", "", "HTTP 503"),
    ]
    with pytest.raises(FileExistsError):
        save(path, {"workload": "unique", "policy": "x"}, results)


def test_summary_counts_failures_and_leaves_them_out_of_ttft() -> None:
    ok = Result(0, 0, 0, 3, ttft_ms=10.0)
    broken = Result(1, 0, 7, 3, ttft_ms=900.0, error="incomplete")
    text = summarize([ok, broken])
    assert "1 failed" in text
    assert "median 10 ms, p99 10 ms" in text
    assert "7 ms after" in text
