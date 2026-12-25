"""Measure time to first token (TTFT) on one vLLM server. Plan: docs/tickets/week-01.md.

Run it ON the GPU machine, once with the server's prefix caching on and once with
it off, so network delay to your laptop is not part of the numbers:

    uv run python experiments/week1/measure_ttft.py --caching on \
        --gpu "RTX A5000" --out results/measured/week1_ttft_caching_on.csv

Prompts are random token IDs, so no text is sent or logged. The same seed gives the
same prompts in the same order for both runs.
"""

import argparse
import asyncio
import csv
import json
import random
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

import httpx

BLOCK = 64  # vLLM v0.35.0 default block size: only full blocks are reused
PROMPT_LENGTHS = (512, 2048, 8192, 16384)
DECODE_PROMPT, DECODE_OUTPUT = 512, 128
BURST_PROMPT, BURST_SIZES = 2048, (1, 2, 4, 8, 16)
WARMUP_PAIRS = 3
# Ordinary tokens in Qwen3's vocabulary (its special tokens start at 151643).
TOKEN_RANGE = (1000, 100_000)


@dataclass(frozen=True)
class Group:
    """Requests sent at the same moment, after `prime` (sent first, not recorded)."""

    test: str  # "ttft", "decode" or "burst"
    run: int
    shared_tokens: int
    max_tokens: int
    prompts: tuple[tuple[int, ...], ...]
    prime: tuple[int, ...] | None = None


@dataclass(frozen=True)
class Reply:
    prompt_tokens: int
    cached_tokens: int | None  # None: the server did not report it
    output_tokens: int
    ttft_ms: float
    total_ms: float


@dataclass(frozen=True)
class Row:
    """One measured request: one line in the CSV."""

    test: str
    caching: str
    run: int
    concurrency: int
    prompt_tokens: int
    shared_prefix_tokens: int
    cached_prefix_tokens: int | None
    output_tokens: int
    ttft_ms: float
    total_ms: float


def random_tokens(rng: random.Random, count: int) -> tuple[int, ...]:
    return tuple(rng.randrange(*TOKEN_RANGE) for _ in range(count))


def ttft_group(rng: random.Random, length: int, shared: int, run: int) -> Group:
    """A prime and a measured prompt that share exactly their first `shared` tokens."""
    prefix = random_tokens(rng, shared)
    prime = prefix + random_tokens(rng, length - shared)
    prompt = prefix + random_tokens(rng, length - shared)
    return Group("ttft", run, shared, 1, (prompt,), prime)


def build_warmup(seed: int) -> list[Group]:
    rng = random.Random(f"warmup-{seed}")
    return [ttft_group(rng, 2048, 1024, run=0) for _ in range(WARMUP_PAIRS)]


def build_plan(seed: int, runs: int) -> list[Group]:
    """Every group, shuffled within each run so slow drift does not favour a setting."""
    rng = random.Random(seed)
    plan: list[Group] = []
    for run in range(1, runs + 1):
        groups = [
            ttft_group(rng, length, shared, run)
            for length in PROMPT_LENGTHS
            for shared in (0, length // 2, length - BLOCK)
        ]
        prompt = random_tokens(rng, DECODE_PROMPT)
        groups.append(Group("decode", run, 0, DECODE_OUTPUT, (prompt,)))
        for size in BURST_SIZES:
            prompts = tuple(random_tokens(rng, BURST_PROMPT) for _ in range(size))
            groups.append(Group("burst", run, 0, 1, prompts))
        rng.shuffle(groups)
        plan.extend(groups)
    return plan


async def send(
    client: httpx.AsyncClient,
    model: str,
    prompt: tuple[int, ...],
    max_tokens: int,
    clock: Callable[[], float] = time.monotonic,
) -> Reply:
    """Send one streaming request and time its first and last token."""
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,  # always produce exactly max_tokens
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    first = last = None
    usage = None
    done = False
    start = clock()
    async with client.stream("POST", "/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            now = clock()
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(f"server error: {event['error']}")
            if event.get("choices"):
                first = now if first is None else first
                last = now
            usage = event.get("usage") or usage
    if first is None or last is None or usage is None or not done:
        raise RuntimeError("the stream ended without tokens, usage or [DONE]")
    if (usage["prompt_tokens"], usage["completion_tokens"]) != (
        len(prompt),
        max_tokens,
    ):
        raise RuntimeError(f"unexpected token counts: {usage}")
    details = usage.get("prompt_tokens_details") or {}
    return Reply(
        prompt_tokens=usage["prompt_tokens"],
        cached_tokens=details.get("cached_tokens"),
        output_tokens=usage["completion_tokens"],
        ttft_ms=(first - start) * 1000,
        total_ms=(last - start) * 1000,
    )


async def run_group(
    client: httpx.AsyncClient, model: str, group: Group, caching: str
) -> list[Row]:
    if group.prime is not None:
        await send(client, model, group.prime, max_tokens=1)
    replies = await asyncio.gather(
        *(send(client, model, prompt, group.max_tokens) for prompt in group.prompts)
    )
    return [
        Row(
            test=group.test,
            caching=caching,
            run=group.run,
            concurrency=len(group.prompts),
            prompt_tokens=reply.prompt_tokens,
            shared_prefix_tokens=group.shared_tokens,
            cached_prefix_tokens=reply.cached_tokens,
            output_tokens=reply.output_tokens,
            ttft_ms=round(reply.ttft_ms, 3),
            total_ms=round(reply.total_ms, 3),
        )
        for reply in replies
    ]


def check_cache(row: Row) -> None:
    """Stop if the server's cache does not behave as --caching says."""
    expected = row.shared_prefix_tokens if row.caching == "on" else 0
    actual = row.cached_prefix_tokens
    if actual is None and row.caching == "off":
        return
    if actual != expected:
        raise RuntimeError(
            f"caching={row.caching}: expected {expected} cached tokens, server "
            f"reported {actual}. Check the caching flag, "
            "--enable-prompt-tokens-details and the block size."
        )


def git_commit() -> str:
    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", *args],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip()

    dirty = git("status", "--porcelain", "--untracked-files=no")
    return git("rev-parse", "HEAD") + (" (with local changes)" if dirty else "")


def header_lines(setup: dict[str, str]) -> Iterator[str]:
    for key, value in setup.items():
        yield f"# {key}: {value}\n"


async def measure(args: argparse.Namespace, client: httpx.AsyncClient) -> None:
    version = (await client.get("/version")).raise_for_status().json()["version"]
    setup = {
        "model": args.model,
        "gpu": args.gpu,
        "vllm": version,
        "prefix caching": args.caching,
        "seed": str(args.seed),
        "runs": str(args.runs),
        "commit": git_commit(),
        # Linux: about 1 ns. Windows with Python 3.12: about 16 ms, too coarse.
        "clock resolution (s)": str(time.get_clock_info("monotonic").resolution),
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    for group in build_warmup(args.seed):
        for row in await run_group(client, args.model, group, args.caching):
            check_cache(row)

    plan = build_plan(args.seed, args.runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # "x" refuses to overwrite: measured results are evidence.
    with args.out.open("x", newline="", encoding="utf-8") as file:
        file.writelines(header_lines(setup))
        writer = csv.DictWriter(file, [field.name for field in fields(Row)])
        writer.writeheader()
        for number, group in enumerate(plan, start=1):
            rows = await run_group(client, args.model, group, args.caching)
            writer.writerows(asdict(row) for row in rows)
            file.flush()  # keep what was measured if a later request fails
            for row in rows:
                check_cache(row)
            print(f"{number}/{len(plan)} {group.test} run {group.run}")

    metrics = (await client.get("/metrics")).raise_for_status().text
    with args.out.with_suffix(".metrics.txt").open("x", encoding="utf-8") as file:
        file.write(metrics)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure TTFT on one vLLM server.")
    parser.add_argument("--caching", choices=["on", "off"], required=True)
    parser.add_argument("--gpu", required=True, help='for example "RTX A5000"')
    parser.add_argument("--out", type=Path, required=True, help="CSV; must not exist")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args(argv)
    for path in (args.out, args.out.with_suffix(".metrics.txt")):
        if path.exists():
            parser.error(f"{path} already exists")
    return args


async def main() -> None:
    args = parse_args()
    # trust_env=False: never send the requests through a proxy.
    async with httpx.AsyncClient(
        base_url=args.base_url, timeout=120, trust_env=False
    ) as client:
        await measure(args, client)
    print(f"saved {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
