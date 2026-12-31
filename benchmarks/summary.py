"""Turn the CSVs of baseline.py into a table and a chart.

    uv run python benchmarks/summary.py results/simulated/week2_baseline

Prints a Markdown table and saves chart.png in the same folder. Both say whether the
results are simulated or measured. That comes from the files.
"""

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from run import percentile

MAX_LATE_MS = 50  # later than this: the computer could not keep up
# Colour and marker, so that they can be told apart without colour too.
STYLES = {
    "round_robin": ("#257de0", "o"),
    "least_load": ("#f47230", "s"),
    "cache_only": ("#00b894", "^"),
    "cache_load": ("#f2a600", "D"),
    "vllm_router": ("#8e5bd0", "v"),
}
Key = tuple[str, float, str]  # workload, rate, policy


@dataclass(frozen=True)
class RunSummary:
    """One run, without its warm-up except for `cold_ms`."""

    mean_ms: float
    median_ms: float
    p99_ms: float
    cold_ms: float  # median TTFT during the warm-up
    tokens_per_s: float
    hit_rate: float
    busiest_share: float  # part of the requests that went to the busiest worker
    error_rate: float
    late_ms: float


def read(path: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = [line for line in lines if line.startswith("#")]
    setup = dict(line[1:].strip().split(": ", 1) for line in header)
    return setup, list(csv.DictReader(lines[len(header) :]))


def busiest(rows: list[dict[str, str]], per_worker: str) -> float:
    """Part of the requests that went to the busiest worker.

    Other routers do not say which worker answered. Then it comes from the workers'
    own counts (`per_worker`), which include the warm-up.
    """
    split = Counter(r["worker"] for r in rows)
    if "" in split:
        split = Counter(dict(enumerate(map(int, per_worker.split()))))
    return max(split.values()) / split.total() if split.total() else float("nan")


def summarize_run(
    rows: list[dict[str, str]], warmup_s: float, per_worker: str = ""
) -> RunSummary:
    cold = [r for r in rows if float(r["planned_s"]) < warmup_s]
    warm = [r for r in rows if float(r["planned_s"]) >= warmup_s]
    good = [r for r in warm if not r["error"]]
    ttft = [float(r["ttft_ms"]) for r in good]
    # From the first send to the last token, so a backlog lowers the throughput.
    start = min(float(r["planned_s"]) for r in warm)
    end = max(
        (float(r["planned_s"]) + float(r["total_ms"]) / 1000 for r in good),
        default=start,
    )
    tokens = sum(int(r["output_tokens"]) for r in good)
    nan = float("nan")
    return RunSummary(
        mean_ms=mean(ttft) if ttft else nan,
        median_ms=median(ttft) if ttft else nan,
        p99_ms=percentile(ttft, 99) if ttft else nan,
        cold_ms=median([float(r["ttft_ms"]) for r in cold if not r["error"]] or [nan]),
        tokens_per_s=tokens / (end - start) if end > start else nan,
        hit_rate=sum(int(r["cached_tokens"] or 0) for r in good)
        / max(1, sum(int(r["prompt_tokens"]) for r in good)),
        busiest_share=busiest(good, per_worker),
        error_rate=1 - len(good) / len(warm),
        late_ms=max(float(r["sent_late_ms"]) for r in rows),
    )


@dataclass(frozen=True)
class About:
    """What all files in a folder have in common. Files that differ are not mixed."""

    commit: str
    workers: str
    measured: bool
    output_tokens: str

    @classmethod
    def of(cls, setup: dict[str, str]) -> "About":
        workers = setup["workers"]
        # Files from before Week 5 have no "results" line, and are all simulated.
        measured = setup.get("results", "simulated") == "measured"
        if measured == ("(simulated)" in workers):
            raise SystemExit(f"unclear if simulated or measured: {workers}")
        return cls(setup["commit"], workers, measured, setup.get("output tokens", "16"))


def load(folder: Path) -> tuple[dict[Key, list[RunSummary]], About]:
    groups: dict[Key, list[RunSummary]] = defaultdict(list)
    abouts = set()
    for path in sorted(folder.glob("*.csv")):
        setup, rows = read(path)
        key = setup["workload"], float(setup["rate per s"]), setup["policy"]
        per_worker = setup.get("requests per worker", "")
        groups[key].append(summarize_run(rows, float(setup["warm-up s"]), per_worker))
        abouts.add(About.of(setup))
    if not groups:
        raise SystemExit(f"no CSV files in {folder}")
    if len(abouts) > 1:
        raise SystemExit(f"these files do not belong together: {abouts}")
    return dict(sorted(groups.items())), abouts.pop()


def spread(values: list[float]) -> str:
    """Median of the runs, with the lowest and highest run."""
    return f"{median(values):,.0f} ({min(values):,.0f}–{max(values):,.0f})"


def table(groups: dict[Key, list[RunSummary]], about: About) -> str:
    kind = (
        f"**Measured** with {about.workers}."
        if about.measured
        else "**Simulated** with mock workers."
    )
    lines = [
        f"{kind} TTFT in ms: median of the runs (lowest–highest run).",
        "",
        "| Workload | Rate/s | Policy | Runs | Mean TTFT | Median TTFT | p99 TTFT "
        "| Cold start | Tokens/s | Cache hits | Busiest worker gets | Errors "
        "| Sent late (max ms) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (workload, rate, policy), runs in groups.items():
        late = max(r.late_ms for r in runs)
        hits = [r.hit_rate for r in runs]
        cells = [
            workload,
            f"{rate:g}",
            policy,
            str(len(runs)),
            spread([r.mean_ms for r in runs]),
            spread([r.median_ms for r in runs]),
            spread([r.p99_ms for r in runs]),
            spread([r.cold_ms for r in runs]),
            f"{median(r.tokens_per_s for r in runs):,.0f}",
            f"{median(hits):.0%} ({min(hits):.0%}–{max(hits):.0%})",
            f"{median(r.busiest_share for r in runs):.0%}",
            f"{max(r.error_rate for r in runs):.1%}",
            f"{late:.0f}" + (" **does not count**" if late > MAX_LATE_MS else ""),
        ]
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def draw(groups: dict[Key, list[RunSummary]], about: About, out: Path) -> None:
    # Imported here so the functions above can be tested without matplotlib.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter

    workloads = sorted({workload for workload, _, _ in groups})
    charts = (
        ("mean_ms", "Mean TTFT (ms), log scale"),
        ("p99_ms", "p99 TTFT (ms), log scale"),
        ("hit_rate", "Cache hits"),
    )
    figure, grid = plt.subplots(
        len(charts),
        len(workloads),
        figsize=(3.4 * len(workloads), 3.1 * len(charts)),
        sharex="col",
        sharey="row",
        squeeze=False,
        layout="constrained",
    )
    shown = [p for p in STYLES if any(p == policy for _, _, policy in groups)]
    for column, workload in enumerate(workloads):
        rates = {rate for w, rate, _ in groups if w == workload}
        fastest = max(rates)
        one_rate = len(rates) == 1  # then the policies stand side by side
        for row, (field, name) in enumerate(charts):
            axes = grid[row][column]
            for number, policy in enumerate(shown):
                color, marker = STYLES[policy]
                points = [
                    (rate, [getattr(r, field) for r in runs])
                    for (w, rate, p), runs in groups.items()
                    if (w, p) == (workload, policy)
                ]
                # Slightly apart, so that equal results do not hide each other.
                shift = (number - (len(shown) - 1) / 2) * 0.03 * fastest
                middle = [median(values) for _, values in points]
                axes.errorbar(
                    [number if one_rate else rate + shift for rate, _ in points],
                    middle,
                    yerr=[
                        [m - min(v) for m, (_, v) in zip(middle, points, strict=True)],
                        [max(v) - m for m, (_, v) in zip(middle, points, strict=True)],
                    ],
                    color=color,
                    linewidth=2,
                    marker=marker,
                    markersize=8,
                    markeredgecolor="white",
                    capsize=3,
                    label=policy,
                )
            if field == "hit_rate":
                axes.set_ylim(-0.05, 1.05)
                axes.yaxis.set_major_formatter("{x:.0%}")
            else:
                axes.set_yscale("log")
                axes.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                axes.yaxis.set_minor_formatter(NullFormatter())
                axes.yaxis.set_major_formatter("{x:,.0f}")
            if one_rate:
                axes.set_xlim(-0.5, len(shown) - 0.5)
                axes.set_xticks(range(len(shown)), shown, rotation=30, ha="right")
            else:
                axes.set_xlim(0, fastest * 1.1)
            axes.grid(axis="y", color="#e5e5e5", linewidth=0.8)
            axes.set_axisbelow(True)
            axes.spines[["top", "right"]].set_visible(False)
            axes.tick_params(colors="#666666")
            if column == 0:
                axes.set_ylabel(name, color="#666666")
            if row == 0:
                title = f"{workload}, {fastest:g}/s" if one_rate else workload
                axes.set_title(title, color="#191919")
            if row == len(charts) - 1 and not one_rate:
                axes.set_xlabel("Requests per second", color="#666666")
    kind = "Measured" if about.measured else "Simulated"
    workers = about.workers.removesuffix(" (simulated)")
    figure.suptitle(f"{kind} TTFT with {workers}, by policy", color="#191919")
    handles, labels = grid[0][0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside lower center", ncols=len(shown), frameon=False
    )
    figure.savefig(out, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize the simulated baseline.")
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    groups, about = load(folder)
    print(table(groups, about))
    draw(groups, about, folder / "chart.png")


if __name__ == "__main__":
    main()
