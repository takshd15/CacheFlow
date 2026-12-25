"""The mock's config must follow from the measured CSVs and stay close to them."""

import importlib.util
import sys
from pathlib import Path

import pytest

from cacheflow.mock_worker.engine import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/mock_worker.toml"
ON = ROOT / "results/measured/week1_ttft_caching_on.csv"
OFF = ROOT / "results/measured/week1_ttft_caching_off.csv"

_spec = importlib.util.spec_from_file_location(
    "mock_timings", ROOT / "experiments/week1/mock_timings.py"
)
assert _spec and _spec.loader
mt = importlib.util.module_from_spec(_spec)
sys.modules["mock_timings"] = mt
_spec.loader.exec_module(mt)


def test_config_is_what_the_measurements_give() -> None:
    """Fails if someone edits a timing by hand."""
    committed, derived = load_config(CONFIG).timing, mt.derive(rows())
    assert vars(committed) == pytest.approx(derived, rel=1e-4)
    assert mt.cache_config(ON.with_suffix(".metrics.txt").read_text()) == (64, 165888)


def rows() -> list[dict[str, str]]:
    return mt.read_rows(ON) + mt.read_rows(OFF)


def test_formula_is_within_10_percent_of_every_measured_median() -> None:
    timing = load_config(CONFIG).timing
    medians = mt.ttft_medians(rows())
    assert len(medians) == 24
    for (caching, prompt, shared), real in medians.items():
        cached = shared if caching == "on" else 0
        ttft = timing.prefill_ms(prompt, cached) + timing.request_overhead_ms
        assert ttft == pytest.approx(real, rel=0.10), (caching, prompt, shared)


def test_compare_of_a_file_with_itself_shows_no_difference() -> None:
    result = mt.compare(rows(), rows())
    assert len(result) == 24 + 10 + 1
    assert all(real == mock for _, real, mock in result)
