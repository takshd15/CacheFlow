"""Kill one mock worker in the middle of a run and start it again. SIMULATED.

    uv run python benchmarks/failover.py --workload chat --rate 62

Shows what the clients notice: failed requests, and who answers in each part.
"""

import argparse
import asyncio
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from baseline import ROUTER_CONFIG, SEEDS, send_all, servers
from loadgen import Result
from run import git_commit, percentile, save, summarize
from workloads import WORKLOADS

from cacheflow.router.config import POLICIES, load_config

VICTIM = 1  # w1


def report(results: list[Result], kill_s: float, restart_s: float) -> str:
    """Per part of the run: failed requests, and requests answered per worker."""
    parts = {
        f"before {kill_s:g} s": (0.0, kill_s),
        f"dead, {kill_s:g}-{restart_s:g} s": (kill_s, restart_s),
        f"started again at {restart_s:g} s": (restart_s, float("inf")),
    }
    lines = []
    for name, (start, end) in parts.items():
        part = [r for r in results if start <= r.planned_s < end]
        good = [r for r in part if not r.error]
        split = sorted(Counter(r.worker for r in good).items())
        ttft = [r.ttft_ms for r in good if r.ttft_ms is not None]
        lines.append(
            f"{name}: {len(part)} requests, {len(part) - len(good)} failed, "
            f"p99 TTFT {percentile(ttft, 99) if ttft else float('nan'):.0f} ms, "
            + " ".join(f"{worker}={count}" for worker, count in split)
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kill a worker during a run.")
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument("--rate", type=float, required=True, help="requests/s")
    parser.add_argument("--policy", choices=POLICIES, default="cache_load")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--kill-at", type=float, default=10)
    parser.add_argument("--restart-at", type=float, default=20)
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument(
        "--out", type=Path, default=Path("results/simulated/week4_failover")
    )
    args = parser.parse_args()
    if not 0 < args.kill_at < args.restart_at < args.seconds:
        parser.error("needs 0 < --kill-at < --restart-at < --seconds")
    name = f"{args.workload}_{args.rate:g}rps_{args.policy}_seed{args.seed}"
    path = args.out / f"{name}.csv"
    if path.exists():
        parser.error(f"{path} already exists")

    config = load_config(ROUTER_CONFIG)
    victim = config.workers[VICTIM]
    port = victim.url.rsplit(":", 1)[1]
    count = max(1, round(args.rate * args.seconds))
    commit = git_commit()

    async def go(processes: list[subprocess.Popen[bytes]]) -> list[Result]:
        async def kill_and_restart() -> None:
            await asyncio.sleep(args.kill_at)
            processes[VICTIM].kill()  # no goodbye, like a crash
            await asyncio.sleep(args.restart_at - args.kill_at)
            processes[VICTIM].wait()
            command = [sys.executable, "-m", "cacheflow.mock_worker", "--port", port]
            processes[VICTIM] = subprocess.Popen(command)

        async with asyncio.TaskGroup() as group:
            group.create_task(kill_and_restart())
            sending = group.create_task(
                send_all(
                    config, args.policy, args.workload, args.seed, args.rate, count
                )
            )
        return sending.result()

    with servers(config, args.policy) as processes:
        results = asyncio.run(go(processes))
    setup: dict[str, object] = {
        "workload": args.workload,
        "policy": args.policy,
        "workers": f"{len(config.workers)} mock workers (simulated)",
        "rate per s": args.rate,
        "requests": count,
        "killed": f"{victim.id} at {args.kill_at:g} s",
        "started again": f"at {args.restart_at:g} s",
        "seed": args.seed,
        "commit": commit,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    save(path, setup, results)
    print(f"{name}\n{summarize(results)}")
    print(report(results, args.kill_at, args.restart_at), flush=True)


if __name__ == "__main__":
    main()
