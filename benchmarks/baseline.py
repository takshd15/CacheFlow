"""Compare policies on the same traffic.

    uv run python benchmarks/baseline.py

Without options this is the Week 2 baseline. The plans are in docs/tickets/.

Starts fresh mock workers and a fresh router for every run: SIMULATED results. With
--external it uses the workers that are already running at the URLs in the config,
such as real vLLM servers, and clears their caches before every run.

Whether results are simulated or measured is asked from the workers, not from you.
Runs that already have a file are skipped, so it can be stopped with Ctrl+C and
started again.
"""

import argparse
import asyncio
import shlex
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import httpx
from loadgen import Result, make_sender, run
from run import git_commit, make_client, save, summarize
from workers import (
    MOCK_VERSION,
    clear_caches,
    engine,
    finished,
    is_up,
    model,
    wait_until_idle,
)
from workloads import OUTPUT_TOKENS, WORKLOADS, plan

from cacheflow.mock_worker.engine import load_config as load_mock_config
from cacheflow.router.config import POLICIES, RouterConfig, load_config

ROUTER_CONFIG = Path("configs/local.toml")
MOCK_CONFIG = Path("configs/mock_worker.toml")
WEEK_2_WORKLOADS = ("shared_prefix", "chat", "documents", "unique")
LOADS = {"light": 0.4, "busy": 0.8, "overloaded": 1.2}
SEEDS = (42, 43, 44)
DIRECT = "direct"  # the control: straight to the workers, without the router
WEEK_2 = ("round_robin", "least_load", DIRECT)
# The router to compare with: the vLLM project's fork of SGLang's router. SGLang's own
# does not work with vLLM (docs/tickets/week-05.md, 5.1). Not one of our dependencies.
VLLM_ROUTER = "vllm_router"


def full_rate(workload: str, workers: int) -> float:
    """Requests per second that the workers can prefill without any cache hits."""
    timing = load_mock_config(MOCK_CONFIG).timing
    lengths = [len(r.prompt) for r in plan(workload, seed=0, rate=1, count=2000)]
    mean_ms = sum(timing.prefill_ms(n, 0) for n in lengths) / len(lengths)
    return workers * 1000 / mean_ms


@contextmanager
def servers(
    config: RouterConfig,
    policy: str,
    new_text_cost: float = 1,
    *,
    reading_weight: float | None = None,
    config_path: Path = ROUTER_CONFIG,
    external: bool = False,
    vllm_router: Sequence[str] = (),
) -> Iterator[list[subprocess.Popen[bytes]]]:
    """Fresh workers, so with empty caches, and a fresh router.

    With `external` the workers are left running, and only their caches are cleared.
    Gives the processes, workers first. Whatever is in the list is stopped at the end.
    """
    workers = [worker.url for worker in config.workers]
    python = [sys.executable, "-m"]
    commands: list[list[str]] = []
    urls: list[str] = []
    if not external:
        ports = [url.rsplit(":", 1)[1] for url in workers]
        commands += [[*python, "cacheflow.mock_worker", "--port", p] for p in ports]
        urls += workers
    if policy == VLLM_ROUTER:
        address = ["--host", "127.0.0.1", "--port", str(config.port)]
        commands.append([*vllm_router, *address, "--worker-urls", *workers])
    elif policy != DIRECT:
        router = [*python, "cacheflow.router", "--config", str(config_path)]
        router += ["--policy", policy, "--new-text-cost", str(new_text_cost)]
        if reading_weight is not None:
            router += ["--reading-weight", str(reading_weight)]
        commands.append(router)
    if policy != DIRECT:
        urls.append(f"http://127.0.0.1:{config.port}")
    for url in urls:  # an old server would quietly spoil the results
        if is_up(url):
            raise SystemExit(f"{url} is already in use: stop that server first")
    started: list[subprocess.Popen[bytes]] = []
    try:
        for command in commands:
            started.append(subprocess.Popen(command))
        deadline = time.monotonic() + 60
        while not all(is_up(url) for url in urls):
            if time.monotonic() > deadline or any(
                p.poll() is not None for p in started
            ):
                raise SystemExit("a worker or the router did not start")
            time.sleep(0.2)
        if policy == VLLM_ROUTER:
            wait_until_routing(config, deadline)
        if external:
            clear_caches(workers)
        yield started
    finally:
        for process in started:
            process.terminate()
        for process in started:
            process.wait()


def wait_until_routing(config: RouterConfig, deadline: float) -> None:
    """It can be healthy before it knows its workers: wait for a first reply.

    One token is less than a cache block, so this leaves nothing in the caches.
    """
    body = {"model": model([w.url for w in config.workers]), "prompt": [1000]}
    url = f"http://127.0.0.1:{config.port}/v1/completions"
    while not httpx.post(
        url, json=body | {"max_tokens": 1}, trust_env=False, timeout=30
    ).is_success:
        if time.monotonic() > deadline:
            raise SystemExit("the router does not pass requests on")
        time.sleep(0.2)


async def send_all(
    config: RouterConfig,
    policy: str,
    workload: str,
    seed: int,
    rate: float,
    count: int,
    model: str | None = None,
    output_tokens: int = OUTPUT_TOKENS,
) -> list[Result]:
    requests = [
        replace(request, max_tokens=output_tokens)
        for request in plan(workload, seed, rate, count)
    ]
    model = model or load_mock_config(MOCK_CONFIG).model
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


def in_rotated_order(policies: Sequence[str], run_number: int) -> list[str]:
    """Another policy goes first in every run, so that none always has that place."""
    first = (run_number - 1) % len(policies)
    return [*policies[first:], *policies[:first]]


def check_folder(out: Path, kind: str) -> None:
    """Simulated and measured results never share a folder."""
    other = "measured" if kind == "simulated" else "simulated"
    if other in out.parts or kind not in out.parts:
        raise SystemExit(f"these results are {kind}: --out must be in results/{kind}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare policies.")
    parser.add_argument(
        "--out", type=Path, default=Path("results/simulated/week2_baseline")
    )
    parser.add_argument("--config", type=Path, default=ROUTER_CONFIG)
    parser.add_argument(
        "--external",
        action="store_true",
        help="use the workers that already run at the URLs in the config",
    )
    parser.add_argument("--gpu", help="what the workers run on, for real workers")
    parser.add_argument(
        "--vllm-router",
        default="vllm-router --policy cache_aware",
        help=f"command and settings for the policy {VLLM_ROUTER}",
    )
    parser.add_argument(
        "--vllm-router-version", help="see 'uv tool list': it does not tell itself"
    )
    parser.add_argument("--output-tokens", type=int, default=OUTPUT_TOKENS)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=SEEDS, help="one run per seed"
    )
    parser.add_argument("--seconds", type=float, default=45, help="length of a run")
    parser.add_argument("--warmup", type=float, default=15, help="part of --seconds")
    parser.add_argument(
        "--workloads", nargs="+", choices=WORKLOADS, default=WEEK_2_WORKLOADS
    )
    traffic = parser.add_mutually_exclusive_group()
    traffic.add_argument("--loads", nargs="+", choices=LOADS, default=LOADS)
    traffic.add_argument(
        "--rate", nargs="+", type=float, help="requests/s, instead of --loads"
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=(*POLICIES, VLLM_ROUTER, DIRECT),
        default=WEEK_2,
        help=f"{DIRECT} only runs with the workload unique",
    )
    parser.add_argument("--runs", type=int, help="only the first so many seeds")
    parser.add_argument(
        "--new-text-cost",
        type=float,
        help="wrong estimates for cache_load: 0.5 = thinks new text costs half",
    )
    parser.add_argument(
        "--reading-weight", type=float, help="for cache_load, instead of the config's"
    )
    args = parser.parse_args()
    if not 0 <= args.warmup < args.seconds:
        parser.error("--warmup must be shorter than --seconds")
    if args.output_tokens < 1:
        parser.error("--output-tokens must be at least 1")
    if args.runs is not None and not 1 <= args.runs <= len(args.seeds):
        parser.error("--runs must be from 1 to the number of --seeds")
    if args.rate is not None and min(args.rate) <= 0:
        parser.error("--rate must be above 0")
    if args.new_text_cost is not None:
        if args.new_text_cost <= 0:
            parser.error("--new-text-cost must be above 0")
        if args.policies != ["cache_load"]:
            parser.error("--new-text-cost needs --policies cache_load")

    if args.reading_weight is not None:
        if args.reading_weight <= 0:
            parser.error("--reading-weight must be above 0")
        if args.policies != ["cache_load"]:
            parser.error("--reading-weight needs --policies cache_load")

    config = load_config(args.config)
    urls = [worker.url for worker in config.workers]
    version = engine(urls) if args.external else MOCK_VERSION
    kind = "simulated" if version == MOCK_VERSION else "measured"
    check_folder(args.out, kind)
    if kind == "measured":
        if not args.gpu:
            parser.error("real workers need --gpu, such as '4x RTX A5000'")
        if args.rate is None:
            parser.error("real workers need --rate: --loads come from the mock")
    model_name = model(urls) if args.external else load_mock_config(MOCK_CONFIG).model
    vllm_router = shlex.split(args.vllm_router)
    routers = {}
    if VLLM_ROUTER in args.policies:
        if not args.vllm_router_version:
            parser.error(f"{VLLM_ROUTER} needs --vllm-router-version")
        routers[VLLM_ROUTER] = f"{args.vllm_router_version}: {args.vllm_router}"
    commit = git_commit()
    seeds = args.seeds[: args.runs]
    todo = [
        (run_number, workload, load, policy)
        for run_number in range(1, len(seeds) + 1)
        for workload in args.workloads
        for load in ([f"{r:g}rps" for r in args.rate] if args.rate else args.loads)
        for policy in in_rotated_order(args.policies, run_number)
        if policy != DIRECT or workload == "unique"
    ]
    for number, (run_number, workload, load, policy) in enumerate(todo, start=1):
        # Wrong estimates get their own name, so they are never mixed with right ones.
        name = f"{policy}_x{args.new_text_cost:g}" if args.new_text_cost else policy
        if args.reading_weight is not None:
            name += f"_w{args.reading_weight:g}"
        path = args.out / f"{workload}_{load}_{name}_run{run_number}.csv"
        if path.exists():
            continue
        if args.rate:
            rate = float(load.removesuffix("rps"))
        else:
            rate = round(LOADS[load] * full_rate(workload, len(config.workers)), 1)
        count = max(1, round(rate * args.seconds))
        seed = seeds[run_number - 1]
        with servers(
            config,
            policy,
            args.new_text_cost or 1,
            reading_weight=args.reading_weight,
            config_path=args.config,
            external=args.external,
            vllm_router=vllm_router,
        ):
            before = finished(urls)
            traffic_plan = (workload, seed, rate, count, model_name, args.output_tokens)
            results = asyncio.run(send_all(config, policy, *traffic_plan))
            wait_until_idle(urls)
            split = [b - a for a, b in zip(before, finished(urls), strict=True)]
        setup: dict[str, object] = {
            "workload": workload,
            "policy": name,
            "results": kind,
            "workers": f"{len(urls)} mock workers (simulated)"
            if kind == "simulated"
            else f"{len(urls)} vLLM servers, {args.gpu}",
            "engine": version,
            "model": model_name,
            "router": routers.get(policy, "none" if policy == DIRECT else "cacheflow"),
            "requests per worker": " ".join(map(str, split)),
            "output tokens": args.output_tokens,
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
