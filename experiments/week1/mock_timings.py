"""Turn the Week 1 measurements into mock worker timings, and check the mock.

Print the config (configs/mock_worker.toml is this output, saved):

    uv run python experiments/week1/mock_timings.py derive ON.csv OFF.csv

Compare a measured pair with a mock pair made by measure_ttft.py:

    uv run python experiments/week1/mock_timings.py compare ON.csv OFF.csv \
        MOCK_ON.csv MOCK_OFF.csv

It only reads the CSV files and the .metrics.txt file next to ON.csv.
"""

import argparse
import csv
import re
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median

import numpy as np  # installed with matplotlib

# vLLM v0.35.0 default for `vllm serve` on GPUs under 70 GB (engine/arg_utils.py).
MAX_RUNNING_REQUESTS = 256
MAX_MODEL_LEN = 20480  # --max-model-len in the measured server command

Row = dict[str, str]


def read_rows(path: Path) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(line for line in file if not line.startswith("#")))


def read_setup(path: Path) -> Row:
    lines = path.read_text(encoding="utf-8").splitlines()
    return dict(
        line.removeprefix("# ").split(": ", 1) for line in lines if line.startswith("#")
    )


def ttft_medians(rows: list[Row]) -> dict[tuple[str, int, int], float]:
    """Median TTFT per (caching, prompt tokens, shared tokens)."""
    groups = defaultdict(list)
    for row in rows:
        if row["test"] == "ttft":
            key = row["caching"], int(row["prompt_tokens"]), shared(row)
            groups[key].append(float(row["ttft_ms"]))
    return {key: median(values) for key, values in groups.items()}


def shared(row: Row) -> int:
    return int(row["shared_prefix_tokens"])


def bursts(rows: list[Row]) -> dict[int, list[list[float]]]:
    """For each burst size, the TTFTs of every burst, fastest first."""
    groups = defaultdict(list)
    for row in rows:
        if row["test"] == "burst":
            key = row["caching"], row["run"], int(row["concurrency"])
            groups[key].append(float(row["ttft_ms"]))
    sizes = defaultdict(list)
    for (_, _, size), values in groups.items():
        sizes[size].append(sorted(values))
    return dict(sizes)


def decode_cost(rows: list[Row]) -> float:
    """Median ms per output token after the first."""
    return median(
        (float(row["total_ms"]) - float(row["ttft_ms"]))
        / (int(row["output_tokens"]) - 1)
        for row in rows
        if row["test"] == "decode"
    )


def derive(rows: list[Row]) -> dict[str, float]:
    """Fit the timing model documented in cacheflow/mock_worker/engine.py."""
    medians = ttft_medians(rows)
    prompt = np.array([n for _, n, _ in medians], dtype=float)
    cached = np.array([s if c == "on" else 0 for c, _, s in medians], dtype=float)
    ttft = np.array(list(medians.values()))
    terms = np.column_stack(
        [np.ones_like(prompt), prompt, prompt - cached, prompt**2 - cached**2]
    )
    # Divide by TTFT: a 10% error counts the same for short and long prompts.
    fit, *_ = np.linalg.lstsq(terms / ttft[:, None], np.ones_like(ttft), rcond=None)
    fixed, per_prompt, per_uncached, squared = (float(value) for value in fit)

    # In a burst, each request waits one GPU step longer than the one before.
    # What a lone request takes beyond that step does not hold up the others.
    by_size = bursts(rows)
    step = median(
        b - a for runs in by_size.values() for r in runs for a, b in pairwise(r)
    )
    overhead = median(run[0] for run in by_size[1]) - step
    return {
        "request_overhead_ms": round(overhead, 3),
        "prefill_fixed_ms": round(fixed - overhead, 3),
        "prefill_ms_per_prompt_token": round(per_prompt, 7),
        "prefill_ms_per_uncached_token": round(per_uncached, 7),
        "prefill_ms_per_squared_token": round(squared, 11),
        "decode_ms_per_token": round(decode_cost(rows), 3),
    }


def cache_config(metrics: str) -> tuple[int, int]:
    """Block size and cache size in tokens, as the real server reported them."""
    found = [
        re.search(rf'[{{,]{name}="(\d+)"', metrics)
        for name in ("block_size", "kv_cache_size_tokens")
    ]
    if not all(found):
        raise ValueError("no vllm:cache_config_info in the metrics file")
    return int(found[0][1]), int(found[1][1])


def render(on: Path, off: Path) -> str:
    setup = read_setup(on)
    timing = derive(read_rows(on) + read_rows(off))
    block, capacity = cache_config(
        on.with_suffix(".metrics.txt").read_text(encoding="utf-8")
    )
    t = {key: f"{value:.11f}".rstrip("0") for key, value in timing.items()}
    return f"""\
# Mock worker settings, calculated from the Week 1 measurements. Do not edit by hand:
#   uv run python experiments/week1/mock_timings.py derive ON.csv OFF.csv
#
# Source: results/measured/{on.name} and {off.name}
# Setup:  {setup["model"]}, one {setup["gpu"]}, vLLM {setup["vllm"]}, \
seed {setup["seed"]}, {setup["runs"]} runs, commit {setup["commit"][:7]}
# How each value was found, and what the model leaves out: experiments/week1/notes.md

model = "{setup["model"]}"

[timing]
# Time a lone request spends outside the GPU queue: median TTFT of a single
# 2,048-token request, minus the median gap between requests in a burst.
request_overhead_ms = {t["request_overhead_ms"]}
# The next four come from one least-squares fit to the 24 median TTFTs.
prefill_fixed_ms = {t["prefill_fixed_ms"]}
prefill_ms_per_prompt_token = {t["prefill_ms_per_prompt_token"]}
prefill_ms_per_uncached_token = {t["prefill_ms_per_uncached_token"]}
# Multiplied by (prompt_tokens^2 - cached_tokens^2): later tokens cost more.
prefill_ms_per_squared_token = {t["prefill_ms_per_squared_token"]}
# Median of (total - TTFT) / 127 over the 128-token replies.
decode_ms_per_token = {t["decode_ms_per_token"]}

[server]
# From vllm:cache_config_info in the measured /metrics output.
block_size = {block}
cache_capacity_tokens = {capacity}
# vLLM 0.35.0 default for this GPU size (not measured).
max_running_requests = {MAX_RUNNING_REQUESTS}
# --max-model-len in the measured server command.
max_model_len = {MAX_MODEL_LEN}
"""


def compare(measured: list[Row], mock: list[Row]) -> list[tuple[str, float, float]]:
    """(setting, measured ms, mock ms) for every test."""
    real, fake = ttft_medians(measured), ttft_medians(mock)
    if real.keys() != fake.keys():
        raise ValueError("the measured and mock files have different settings")
    result = [
        (f"ttft caching {c}, {n} tokens, {s} shared", real[c, n, s], fake[c, n, s])
        for c, n, s in sorted(real)
    ]
    real_bursts, fake_bursts = bursts(measured), bursts(mock)
    for size in sorted(real_bursts):
        for name, place in (("first", 0), ("last", -1)):
            result.append(
                (
                    f"burst of {size}, {name} reply",
                    median(run[place] for run in real_bursts[size]),
                    median(run[place] for run in fake_bursts[size]),
                )
            )
    result.append(("decode per token", decode_cost(measured), decode_cost(mock)))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, files in (
        ("derive", ("on", "off")),
        ("compare", ("on", "off", "mock_on", "mock_off")),
    ):
        command = commands.add_parser(name)
        for file in files:
            command.add_argument(file, type=Path)
    args = parser.parse_args()
    if args.command == "derive":
        print(render(args.on, args.off), end="")
        return
    rows = compare(
        read_rows(args.on) + read_rows(args.off),
        read_rows(args.mock_on) + read_rows(args.mock_off),
    )
    print("| Setting | Measured (ms) | Mock, simulated (ms) | Difference |")
    print("|---|---|---|---|")
    for name, real, fake in rows:
        print(f"| {name} | {real:,.1f} | {fake:,.1f} | {fake / real - 1:+.1%} |")


if __name__ == "__main__":
    main()
