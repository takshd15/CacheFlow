"""Tests for the baseline's plan and its summary: the numbers, not the drawing."""

import math
from pathlib import Path

import pytest
from baseline import check_folder, full_rate, in_rotated_order
from loadgen import Result
from run import save
from summary import load, summarize_run, table


def row(
    at: float, ttft: float, cached: int = 0, error: str = "", worker: str = "w0"
) -> dict[str, str]:
    return {
        "worker": worker,
        "planned_s": str(at),
        "ttft_ms": "" if error else str(ttft),
        "total_ms": "" if error else str(ttft + 100),
        "cached_tokens": "" if error else str(cached),
        "output_tokens": "" if error else "16",
        "prompt_tokens": "100",
        "sent_late_ms": "1.5",
        "error": error,
    }


def test_warm_up_is_kept_apart() -> None:
    rows = [row(1, 900), row(10, 100, 50), row(11, 300, 100), row(12, 200, 0)]
    result = summarize_run(rows, warmup_s=10)
    assert result.cold_ms == 900
    assert (result.median_ms, result.p99_ms) == (200, 300)
    assert result.hit_rate == pytest.approx(0.5)
    # Three replies of 16 tokens, from 10 s until 12.3 s.
    assert result.tokens_per_s == pytest.approx(48 / 2.3)


def test_failed_requests_count_as_errors_only() -> None:
    result = summarize_run([row(1, 100, 100), row(2, 0, error="HTTP 502")], 0)
    assert result.error_rate == 0.5
    assert result.median_ms == 100
    assert result.hit_rate == 1


def test_mean_and_the_share_of_the_busiest_worker() -> None:
    rows = [row(1, 100), row(2, 100), row(3, 400), row(4, 200, worker="w1")]
    result = summarize_run(rows, 0)
    assert result.mean_ms == 200
    assert result.busiest_share == 0.75


def test_busiest_worker_comes_from_the_workers_if_the_router_does_not_say() -> None:
    rows = [row(1, 100, worker=""), row(2, 100, worker="")]
    assert summarize_run(rows, 0, per_worker="1 3 0 0").busiest_share == 0.75
    assert math.isnan(summarize_run(rows, 0).busiest_share)


def write(
    folder: Path,
    name: str,
    late_ms: float = 0,
    commit: str = "abc",
    workers: str = "4 mock workers (simulated)",
    **more: str,
) -> None:
    setup = {
        "workload": "unique",
        "policy": "round_robin",
        "rate per s": 5.0,
        "warm-up s": 0.0,
        "commit": commit,
        "workers": workers,
        **more,
    }
    result = Result(0, 0.5, late_ms, 100, "w0", 0, 16, 90.0, 200.0)
    save(folder / name, setup, [result])


def test_table_says_simulated_and_marks_runs_that_do_not_count(tmp_path: Path) -> None:
    write(tmp_path, "a.csv")
    assert "does not count" not in table(*load(tmp_path))
    write(tmp_path, "b.csv", late_ms=80)
    text = table(*load(tmp_path))
    assert "**Simulated**" in text
    assert "| unique | 5 | round_robin | 2 | 90 (90–90) | 90 (90–90) |" in text
    assert "80 **does not count**" in text


def test_results_of_different_versions_are_not_mixed(tmp_path: Path) -> None:
    write(tmp_path, "a.csv")
    write(tmp_path, "b.csv", commit="def")
    with pytest.raises(SystemExit):
        load(tmp_path)


def test_table_of_real_workers_says_measured(tmp_path: Path) -> None:
    write(tmp_path, "a.csv", workers="4 vLLM servers, 4x X", results="measured")
    text = table(*load(tmp_path))
    assert "**Measured** with 4 vLLM servers, 4x X." in text
    assert "Simulated" not in text


@pytest.mark.parametrize(
    ("workers", "results"),
    [("4 mock workers (simulated)", "measured"), ("4 vLLM servers, X", "simulated")],
)
def test_contradicting_labels_are_refused(
    tmp_path: Path, workers: str, results: str
) -> None:
    write(tmp_path, "a.csv", workers=workers, results=results)
    with pytest.raises(SystemExit):
        load(tmp_path)


def test_simulated_and_measured_results_are_not_mixed(tmp_path: Path) -> None:
    write(tmp_path, "a.csv")
    write(tmp_path, "b.csv", workers="4 vLLM servers, X", results="measured")
    with pytest.raises(SystemExit):
        load(tmp_path)


def test_results_go_in_the_folder_of_their_kind() -> None:
    check_folder(Path("results/simulated/x"), "simulated")
    check_folder(Path("results/measured/x"), "measured")
    for folder, kind in (("measured", "simulated"), ("simulated", "measured")):
        with pytest.raises(SystemExit):
            check_folder(Path("results") / folder / "x", kind)


def test_every_policy_gets_to_go_first() -> None:
    orders = [in_rotated_order(["a", "b", "c"], run) for run in (1, 2, 3)]
    assert orders == [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]]


def test_full_rate_follows_from_the_mock_timings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    # One 2,048-token prompt takes about 91 ms to prefill.
    assert full_rate("unique", 4) == pytest.approx(4 / 0.0914, rel=0.01)
