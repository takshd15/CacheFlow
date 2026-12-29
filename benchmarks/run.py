"""Send one workload to a running router and save one CSV row per request.

    uv run python benchmarks/run.py --workload shared_prefix --rate 5 --count 200 \
        --workers "4 mock workers (simulated)" --out results/simulated/NAME.csv

Start the workers and the router first. The policy is read from the router, so the
file cannot name the wrong one. Restart the workers before every run: otherwise
they still have the previous run's prompts in their caches.
"""

import argparse
import asyncio
import csv
import math
import subprocess
from collections import Counter
from dataclasses import asdict, fields
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

import httpx
from loadgen import Result, make_sender, run
from workloads import WORKLOADS, plan


def make_client(base_url: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=base_url,
        # Longer than the router's own limit, so its error arrives, not ours.
        timeout=httpx.Timeout(150, connect=10),
        # The limit on idle connections keeps httpx fast; see router/app.py.
        limits=httpx.Limits(
            max_connections=None, max_keepalive_connections=20, keepalive_expiry=2
        ),
        trust_env=False,
    )


def git_commit() -> str:
    def git(*args: str) -> str:
        command = ["git", *args]
        folder = Path(__file__).parent
        done = subprocess.run(
            command, cwd=folder, capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    dirty = git("status", "--porcelain", "--untracked-files=no")
    return git("rev-parse", "HEAD") + (" (with local changes)" if dirty else "")


def percentile(values: list[float], percent: float) -> float:
    """Nearest rank: the smallest value that `percent` % of all values do not pass."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * percent / 100) - 1)]


def save(path: Path, setup: dict[str, object], results: list[Result]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    same = {"workload": setup["workload"], "policy": setup["policy"]}
    names = [*same, *(field.name for field in fields(Result))]
    # "x" refuses to overwrite an earlier result.
    with path.open("x", newline="", encoding="utf-8") as file:
        file.writelines(f"# {key}: {value}\n" for key, value in setup.items())
        writer = csv.DictWriter(file, names)
        writer.writeheader()
        writer.writerows(same | asdict(result) for result in results)


def summarize(results: list[Result]) -> str:
    ttft = [r.ttft_ms for r in results if not r.error and r.ttft_ms is not None]
    errors = Counter(r.error for r in results if r.error)
    lines = [f"{len(results)} requests, {errors.total()} failed {dict(errors) or ''}"]
    if ttft:
        p99 = percentile(ttft, 99)
        lines.append(f"TTFT: median {median(ttft):.0f} ms, p99 {p99:.0f} ms")
    late = max(result.sent_late_ms for result in results)
    lines.append(f"latest send: {late:.0f} ms after its planned time")
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Send one workload to the router.")
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument("--rate", type=float, required=True, help="requests/s, average")
    parser.add_argument("--count", type=int, required=True, help="number of requests")
    parser.add_argument("--workers", required=True, help="what the workers are")
    parser.add_argument("--out", type=Path, required=True, help="CSV; must not exist")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if args.rate <= 0 or args.count <= 0:
        parser.error("--rate and --count must be above 0")
    if args.out.exists():
        parser.error(f"{args.out} already exists")

    requests = plan(args.workload, args.seed, args.rate, args.count)
    async with make_client(args.base_url) as client:
        router = (await client.get("/version")).raise_for_status().json()
        setup = {
            "workload": args.workload,
            "policy": router["policy"],
            "workers": args.workers,
            "rate per s": args.rate,
            "requests": args.count,
            "seed": args.seed,
            "model": args.model,
            "router": router["version"],
            "commit": git_commit(),
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        results = await run(requests, args.model, make_sender(client))
    save(args.out, setup, results)
    print(f"{args.workload}, {setup['policy']}, {args.rate:g} requests/s")
    print(summarize(results))
    print(f"saved {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
