"""Tests for the Week 1 measurement script. No network: httpx.MockTransport."""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/week1/measure_ttft.py"
_spec = importlib.util.spec_from_file_location("measure_ttft", SCRIPT)
assert _spec and _spec.loader
mt = importlib.util.module_from_spec(_spec)
sys.modules["measure_ttft"] = mt  # dataclasses look their module up here
_spec.loader.exec_module(mt)


def common_prefix(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), len(a)
    )


def test_plan_is_the_same_for_the_same_seed() -> None:
    assert mt.build_plan(42, runs=2) == mt.build_plan(42, runs=2)
    assert mt.build_plan(42, runs=1) != mt.build_plan(43, runs=1)


def test_plan_has_every_setting_in_every_run() -> None:
    plan = mt.build_plan(42, runs=5)
    ttft = [g for g in plan if g.test == "ttft"]
    assert len(ttft) == 4 * 3 * 5
    settings = {(len(g.prompts[0]), g.shared_tokens, g.run) for g in ttft}
    assert len(settings) == len(ttft)
    assert sum(g.test == "decode" for g in plan) == 5
    bursts = [len(g.prompts) for g in plan if g.test == "burst"]
    assert sorted(bursts) == sorted([1, 2, 4, 8, 16] * 5)


def test_prime_shares_exactly_the_planned_full_blocks() -> None:
    for group in mt.build_plan(42, runs=1):
        if group.test == "ttft":
            assert group.prime is not None
            assert len(group.prime) == len(group.prompts[0])
            assert common_prefix(group.prime, group.prompts[0]) == group.shared_tokens
            assert group.shared_tokens % mt.BLOCK == 0


def sse(*events: dict | str) -> bytes:
    lines = [e if isinstance(e, str) else json.dumps(e) for e in events]
    return "".join(f"data: {line}\n\n" for line in lines).encode()


TOKEN = {"choices": [{"text": ""}]}  # a token can decode to empty text
USAGE = {
    "choices": [],
    "usage": {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 0},
    },
}


def send(content: bytes, status: int = 200) -> "mt.Reply":
    async def go() -> "mt.Reply":
        transport = httpx.MockTransport(
            lambda request: httpx.Response(status, content=content)
        )
        ticks = iter(range(100))
        async with httpx.AsyncClient(transport=transport, base_url="http://x") as c:
            return await mt.send(c, "m", (1, 2, 3), 2, clock=lambda: next(ticks))

    return asyncio.run(go())


def test_send_times_first_and_last_token() -> None:
    # Clock: start 0, first token 1, second token 2, usage 3, [DONE] 4.
    reply = send(sse(TOKEN, TOKEN, USAGE, "[DONE]"))
    assert (reply.ttft_ms, reply.total_ms) == (1000, 2000)
    assert reply.cached_tokens == 0


@pytest.mark.parametrize(
    "content",
    [
        sse(TOKEN, TOKEN, USAGE),  # cut off before [DONE]
        sse(TOKEN, TOKEN, "[DONE]"),  # no usage
        sse(USAGE, "[DONE]"),  # no tokens
        sse(TOKEN, {"error": {"message": "boom"}}),
        sse(TOKEN, {"usage": {"prompt_tokens": 9, "completion_tokens": 2}}, "[DONE]"),
    ],
)
def test_send_rejects_bad_streams(content: bytes) -> None:
    with pytest.raises(RuntimeError):
        send(content)


def test_send_rejects_http_errors() -> None:
    with pytest.raises(httpx.HTTPStatusError):
        send(b"", status=500)


def row(caching: str, shared: int, cached: int | None) -> "mt.Row":
    return mt.Row("ttft", caching, 1, 1, 512, shared, cached, 1, 1.0, 1.0)


@pytest.mark.parametrize(
    ("caching", "cached"), [("on", 256), ("off", 0), ("off", None)]
)
def test_check_cache_accepts_expected(caching: str, cached: int | None) -> None:
    mt.check_cache(row(caching, 256, cached))


@pytest.mark.parametrize(
    ("caching", "cached"), [("on", 0), ("on", None), ("on", 192), ("off", 256)]
)
def test_check_cache_stops_on_mismatch(caching: str, cached: int | None) -> None:
    with pytest.raises(RuntimeError):
        mt.check_cache(row(caching, 256, cached))


def test_refuses_to_overwrite_results(tmp_path: Path) -> None:
    out = tmp_path / "results.csv"
    out.write_text("evidence")
    with pytest.raises(SystemExit):
        mt.parse_args(["--caching", "on", "--gpu", "x", "--out", str(out)])
