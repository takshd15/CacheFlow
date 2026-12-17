import asyncio

import pytest

from cacheflow.policies.base import Worker
from cacheflow.registry import WorkerRegistry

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


def test_duplicate_worker_ids_are_rejected() -> None:
    with pytest.raises(ValueError):
        WorkerRegistry([W0, W0])
