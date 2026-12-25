"""Draw the Week 1 chart: measured TTFT against prompt length, caching on vs off.

    uv run python experiments/week1/plot_ttft.py \
        --on results/measured/week1_ttft_caching_on.csv \
        --off results/measured/week1_ttft_caching_off.csv \
        --out experiments/week1/ttft_measured.png

It only reads the CSV files. The setup under the chart comes from their headers.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt

BLOCK = 64  # the "almost all shared" prompts leave one block uncached
SAME_SETUP = ("model", "gpu", "vllm", "seed", "runs", "commit")
PANELS = ("Nothing shared", "Half shared", f"All but the last {BLOCK} tokens shared")

COLORS = {"on": "#257de0", "off": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

Setup = dict[str, str]
# (panel, prompt tokens) -> TTFT in ms, one value per run
Times = dict[tuple[str, int], list[float]]


def panel_for(prompt: int, shared: int) -> str:
    settings = {0: 0, prompt // 2: 1, prompt - BLOCK: 2}
    if shared not in settings:
        raise ValueError(f"unplanned setting: {shared} of {prompt} tokens shared")
    return PANELS[settings[shared]]


def load(path: Path) -> tuple[Setup, Times]:
    """Read the setup header and the single-request TTFT rows of one CSV."""
    lines = path.read_text(encoding="utf-8").splitlines()
    setup = dict(
        line.removeprefix("# ").split(": ", 1) for line in lines if line.startswith("#")
    )
    times: Times = defaultdict(list)
    for row in csv.DictReader(line for line in lines if not line.startswith("#")):
        if row["test"] == "ttft":
            prompt = int(row["prompt_tokens"])
            panel = panel_for(prompt, int(row["shared_prefix_tokens"]))
            times[panel, prompt].append(float(row["ttft_ms"]))
    return setup, dict(times)


def check_comparable(on: tuple[Setup, Times], off: tuple[Setup, Times]) -> None:
    """Stop unless the two files differ only in the caching setting."""
    if (on[0]["prefix caching"], off[0]["prefix caching"]) != ("on", "off"):
        raise ValueError("--on and --off must be a caching-on and a caching-off file")
    different = [key for key in SAME_SETUP if on[0][key] != off[0][key]]
    if different:
        raise ValueError(f"the two files have a different {', '.join(different)}")
    runs = int(on[0]["runs"])
    if on[1].keys() != off[1].keys() or any(
        len(values) != runs for times in (on[1], off[1]) for values in times.values()
    ):
        raise ValueError("a setting or a run is missing from one of the files")


def draw(on: tuple[Setup, Times], off: tuple[Setup, Times], out: Path) -> None:
    check_comparable(on, off)
    setup = on[0]
    lengths = sorted({prompt for _, prompt in on[1]})
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    figure, axes = plt.subplots(1, 3, figsize=(12, 5.6), sharey=True, dpi=160)
    figure.subplots_adjust(left=0.07, right=0.96, top=0.74, bottom=0.23, wspace=0.12)

    for axis, panel in zip(axes, PANELS, strict=True):
        for caching, times in (("off", off[1]), ("on", on[1])):
            color = COLORS[caching]
            medians = [median(times[panel, length]) for length in lengths]
            label = f"Caching {caching}"
            axis.plot(lengths, medians, color=color, linewidth=2, label=label)
            for length in lengths:
                runs = times[panel, length]
                axis.scatter(
                    [length] * len(runs),
                    runs,
                    s=44,
                    color=color,
                    edgecolors="white",
                    linewidths=0.8,
                    zorder=3,
                )
            if panel != PANELS[0]:  # there the two lines lie on top of each other
                axis.annotate(
                    f"{medians[-1]:,.0f} ms",
                    (lengths[-1], medians[-1]),
                    xytext=(-8, 9),
                    textcoords="offset points",
                    ha="right",
                    color=INK,
                    fontsize=10,
                )
        axis.set_title(panel, loc="left", fontsize=11, color=INK, pad=10)
        axis.set_xticks(lengths, [f"{length:,}" for length in lengths])
        axis.tick_params(colors=MUTED, length=0, labelsize=9)
        axis.get_xticklabels()[0].set_ha("right")  # 512 and 2,048 sit close
        axis.get_xticklabels()[1].set_ha("left")
        axis.set_xlabel("Prompt length (tokens)", color=MUTED, fontsize=10)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.spines[:].set_visible(False)
        axis.set_ylim(0, 1400)
        axis.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    axes[0].set_ylabel("Time to first token (ms)", color=MUTED, fontsize=10)

    figure.text(
        0.07,
        0.93,
        "Measured: time to first token, prefix caching on vs off",
        fontsize=15,
        fontweight="bold",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.063, 0.91),
        ncols=2,
        frameon=False,
        fontsize=10,
    )
    figure.text(
        0.07,
        0.035,
        f"{setup['model']} on one {setup['gpu']}, vLLM {setup['vllm']}, "
        f"seed {setup['seed']}, commit {setup['commit'][:7]}. One request at a time, "
        "1 output token.\n"
        f"Lines: median of {setup['runs']} runs. Dots: each run. "
        "Shared = the start of the prompt was sent to the server just before.",
        fontsize=9,
        color=MUTED,
        linespacing=1.5,
    )
    figure.savefig(out)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the measured TTFT chart.")
    parser.add_argument("--on", type=Path, required=True, help="caching-on CSV")
    parser.add_argument("--off", type=Path, required=True, help="caching-off CSV")
    parser.add_argument("--out", type=Path, required=True, help="PNG to write")
    args = parser.parse_args()
    draw(load(args.on), load(args.off), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
