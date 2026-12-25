"""Tests for the Week 1 chart script. The numbers here are made up for the tests."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/week1/plot_ttft.py"
_spec = importlib.util.spec_from_file_location("plot_ttft", SCRIPT)
assert _spec and _spec.loader
pt = importlib.util.module_from_spec(_spec)
sys.modules["plot_ttft"] = pt
_spec.loader.exec_module(pt)


def write_csv(path: Path, caching: str, gpu: str = "FAKE", runs: int = 2) -> Path:
    header = {
        "model": "fake/model",
        "gpu": gpu,
        "vllm": "0",
        "prefix caching": caching,
        "seed": "42",
        "runs": "2",
        "commit": "0" * 40,
    }
    lines = [f"# {key}: {value}" for key, value in header.items()]
    lines.append("test,prompt_tokens,shared_prefix_tokens,ttft_ms")
    for length in (512, 2048):
        for shared in (0, length // 2, length - 64):
            lines += [f"ttft,{length},{shared},{10 + run}" for run in range(runs)]
    lines.append("burst,2048,0,999")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_keeps_only_ttft_rows(tmp_path: Path) -> None:
    setup, times = pt.load(write_csv(tmp_path / "on.csv", "on"))
    assert setup["model"] == "fake/model"
    assert len(times) == 6
    assert times["Nothing shared", 2048] == [10, 11]  # no burst row


def test_draw_writes_a_png(tmp_path: Path) -> None:
    on = pt.load(write_csv(tmp_path / "on.csv", "on"))
    off = pt.load(write_csv(tmp_path / "off.csv", "off"))
    pt.draw(on, off, tmp_path / "chart.png")
    assert (tmp_path / "chart.png").read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize(
    ("caching", "gpu", "runs"),
    [("on", "FAKE", 2), ("off", "OTHER", 2), ("off", "FAKE", 1)],
)
def test_refuses_files_that_cannot_be_compared(
    tmp_path: Path, caching: str, gpu: str, runs: int
) -> None:
    on = pt.load(write_csv(tmp_path / "a.csv", "on"))
    other = pt.load(write_csv(tmp_path / "b.csv", caching, gpu, runs))
    with pytest.raises(ValueError):
        pt.check_comparable(on, other)


def test_rejects_an_unplanned_shared_length() -> None:
    with pytest.raises(ValueError):
        pt.panel_for(2048, 100)
