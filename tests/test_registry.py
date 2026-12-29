import asyncio

import pytest

from cacheflow.policies.base import Worker
from cacheflow.registry import WorkerLoad, WorkerRegistry

W0 = Worker(id="w0", url="http://worker-0")
W1 = Worker(id="w1", url="http://worker-1")


def loads(registry: WorkerRegistry) -> dict[str, int]:
    return {s.worker.id: s.in_flight for s in registry.snapshot()}


def test_counts_overlapping_requests_per_worker() -> None:
    registry = WorkerRegistry([W0, W1])
    assert loads(registry) == {"w0": 0, "w1": 0}
    with registry.track(W0):
        with registry.track(W0), registry.track(W1):
            assert loads(registry) == {"w0": 2, "w1": 1}
        assert loads(registry) == {"w0": 1, "w1": 0}
    assert loads(registry) == {"w0": 0, "w1": 0}


@pytest.mark.parametrize("error", [RuntimeError, TimeoutError, asyncio.CancelledError])
def test_count_goes_back_down_after_failure(error: type[BaseException]) -> None:
    registry = WorkerRegistry([W0])
    with pytest.raises(error), registry.track(W0):
        raise error
    assert loads(registry) == {"w0": 0}


def test_snapshot_does_not_change_later() -> None:
    registry = WorkerRegistry([W0])
    before = registry.snapshot()
    with registry.track(W0):
        assert before[0].in_flight == 0


def test_failed_connection_means_dead_at_once() -> None:
    registry = WorkerRegistry([W0, W1])
    with registry.track(W0):
        registry.connection_failed(W0)
        assert loads(registry) == {"w1": 0}
        assert registry.in_flight(W0) == 1  # still counted, only not offered


def test_dead_after_three_failed_readings_in_a_row() -> None:
    registry = WorkerRegistry([W0])
    for _ in range(2):
        registry.reading_failed(W0)
        registry.reading_failed(W0)
        assert registry.is_alive(W0)
        registry.record_load(W0, WorkerLoad(0, 0, read_at=0))  # starts counting again
    for _ in range(3):
        registry.reading_failed(W0)
    assert not registry.is_alive(W0)


def test_one_good_reading_brings_it_back() -> None:
    now = 10.0
    back: list[Worker] = []
    registry = WorkerRegistry([W0, W1], clock=lambda: now, on_back=back.append)
    registry.record_load(W0, WorkerLoad(0, 0, read_at=9))
    assert back == []  # it was never away
    registry.connection_failed(W0)
    # Asked for before it died, but the answer came in later.
    registry.record_load(W0, WorkerLoad(0, 0, read_at=9.9))
    assert not registry.is_alive(W0)
    registry.record_load(W0, WorkerLoad(0, 0, read_at=11))
    registry.record_load(W0, WorkerLoad(0, 0, read_at=12))
    assert loads(registry) == {"w0": 0, "w1": 0}
    assert back == [W0]


def test_duplicate_worker_ids_are_rejected() -> None:
    with pytest.raises(ValueError):
        WorkerRegistry([W0, W0])
