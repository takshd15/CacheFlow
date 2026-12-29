"""Compare policies on the same traffic. The results are SIMULATED.

    uv run python benchmarks/baseline.py

Without options this is the Week 2 baseline. The plans are in docs/tickets/.

Starts fresh mock workers and a fresh router for every run. Runs that already have
a file are skipped, so it can be stopped with Ctrl+C and started again.
"""

import argparse
import asyncio
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import httpx
from loadgen import Result, make_sender, run
from run import git_commit, make_client, save, summarize
from workloads import WORKLOADS, plan

from cacheflow.mock_worker.engine import load_config as load_mock_config
from cacheflow.router.config import POLICIES, RouterConfig, load_config

ROUTER_CONFIG = Path("configs/local.toml")
MOCK_CONFIG = Path("configs/mock_worker.toml")
WEEK_2_WORKLOADS = ("shared_prefix", "chat", "documents", "unique")
LOADS = {"light": 0.4, "busy": 0.8, "overloaded": 1.2}
SEEDS = (42, 43, 44)
DIRECT = "direct"  # the control: straight to the workers, without the router
WEEK_2 = ("round_robin", "least_load", DIRECT)


def full_rate(workload: str, workers: int) -> float:
    """Requests per second that the workers can prefill without any cache hits."""
    timing = load_mock_config(MOCK_CONFIG).timing
    lengths = [len(r.prompt) for r in plan(workload, seed=0, rate=1, count=2000)]
    mean_ms = sum(timing.prefill_ms(n, 0) for n in lengths) / len(lengths)
    return workers * 1000 / mean_ms


@contextmanager
def servers(
    config: RouterConfig, policy: str, new_text_cost: float = 1
) -> Iterator[list[subprocess.Popen[bytes]]]:
    """Fresh workers, so with empty caches, and a fresh router.

    Gives the processes, workers first. Whatever is in the list is stopped at the end.
    """
    ports = [worker.url.rsplit(":", 1)[1] for worker in config.workers]
    commands = [["cacheflow.mock_worker", "--port", port] for port in ports]
    urls = [worker.url for worker in config.workers]
    if policy != DIRECT:
        router = ["cacheflow.router", "--config", str(ROUTER_CONFIG)]
        router += ["--policy", policy, "--new-text-cost", str(new_text_cost)]
        commands.append(router)
        urls.append(f"http://127.0.0.1:{config.port}")
    for url in urls:  # an old server would quietly spoil the results
        if is_up(url):
            raise SystemExit(f"{url} is already in use: stop that server first")
    started: list[subprocess.Popen[bytes]] = []
    try:
        for command in commands:
            started.append(subprocess.Popen([sys.executable, "-m", *command]))
        deadline = time.monotonic() + 60
        while not all(is_up(url) for url in urls):
            if time.monotonic() > deadline or any(
                p.poll() is not None for p in started
            ):
                raise SystemExit("a worker or the router did not start")
            time.sleep(0.2)
        yield started
    finally:
        for process in started:
            process.terminate()
        for process in started:
            process.wait()


def is_up(url: str) -> bool:
    try:
        return httpx.get(f"{url}/health", trust_env=False, timeout=2).is_success
    except httpx.HTTPError:
        return False


async def send_all(
    config: RouterConfig, policy: str, workload: str, seed: int, rate: float, count: int
) -> list[Result]:
    requests = plan(workload, seed, rate, count)
    model = load_mock_config(MOCK_CONFIG).model
    if policy != DIRECT:
        async with make_client(f"http://127.0.0.1:{config.port}") as client:
            return await run(requests, model, make_sender(client))

    clients = [make_client(worker.url) for worker in config.workers]
    senders = [make_sender(client) for client in clients]

    async def in_turn(body: bytes, result: Result) -> None:
        turn = result.request % len(senders)
        await senders[turn](body, result)
        result.worker = config.workers[turn].id

    try:
        return await run(requests, model, in_turn)
    finally:
        for client in clients:
            await client.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare policies, simulated.")
    parser.add_argument(
        "--out", type=Path, default=Path("results/simulated/week2_baseline")
    )
    parser.add_argument("--seconds", type=float, default=45, help="length of a run")
    parser.add_argument("--warmup", type=float, default=15, help="part of --seconds")
    parser.add_argument(
        "--workloads", nargs="+", choices=WORKLOADS, default=WEEK_2_WORKLOADS
    )
    traffic = parser.add_mutually_exclusive_group()
    traffic.add_argument("--loads", nargs="+", choices=LOADS, default=LOADS)
    traffic.add_argument("--rate", type=float, help="requests/s, instead of --loads")
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=(*POLICIES, DIRECT),
        default=WEEK_2,
        help=f"{DIRECT} only runs with the workload unique",
    )
    parser.add_argument("--runs", type=int, choices=(1, 2, 3), default=len(SEEDS))
    parser.add_argument(
        "--new-text-cost",
        type=float,
        help="wrong estimates for cache_load: 0.5 = thinks new text costs half",
    )
    args = parser.parse_args()
    if not 0 <= args.warmup < args.seconds:
        parser.error("--warmup must be shorter than --seconds")
    if args.rate is not None and args.rate <= 0:
        parser.error("--rate must be above 0")
    if args.new_text_cost is not None:
        if args.new_text_cost <= 0:
            parser.error("--new-text-cost must be above 0")
        if args.policies != ["cache_load"]:
            parser.error("--new-text-cost needs --policies cache_load")

    config = load_config(ROUTER_CONFIG)
    commit = git_commit()
    todo = [
        (run_number, workload, load, policy)
        for run_number in range(1, args.runs + 1)
        for workload in args.workloads
        for load in ([f"{args.rate:g}rps"] if args.rate else args.loads)
        for policy in args.policies
        if policy != DIRECT or workload == "unique"
    ]
    for number, (run_number, workload, load, policy) in enumerate(todo, start=1):
        # Wrong estimates get their own name, so they are never mixed with right ones.
        name = f"{policy}_x{args.new_text_cost:g}" if args.new_text_cost else policy
        path = args.out / f"{workload}_{load}_{name}_run{run_number}.csv"
        if path.exists():
            continue
        rate = args.rate or round(
            LOADS[load] * full_rate(workload, len(config.workers)), 1
        )
        count = max(1, round(rate * args.seconds))
        seed = SEEDS[run_number - 1]
        with servers(config, policy, args.new_text_cost or 1):
            results = asyncio.run(send_all(config, policy, workload, seed, rate, count))
        setup: dict[str, object] = {
            "workload": workload,
            "policy": name,
            "workers": f"{len(config.workers)} mock workers (simulated)",
            "load": load,
            "rate per s": rate,
            "requests": count,
            "warm-up s": args.warmup,
            "run": run_number,
            "seed": seed,
            "commit": commit,
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        save(path, setup, results)
        print(f"[{number}/{len(todo)}] {path.stem}\n{summarize(results)}", flush=True)


if __name__ == "__main__":
    main()
