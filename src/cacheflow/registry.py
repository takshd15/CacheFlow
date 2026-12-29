"""Tracks the workers, their requests in flight and the load they report."""

import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from cacheflow.policies.base import Worker, WorkerSnapshot


@dataclass(frozen=True)
class WorkerLoad:
    """What a worker said about itself in /metrics."""

    running: int
    waiting: int
    read_at: float  # clock time at which the reading was asked for


class WorkerRegistry:
    def __init__(
        self,
        workers: Iterable[Worker],
        max_load_age_s: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._workers = tuple(workers)
        self._in_flight = {worker.id: 0 for worker in self._workers}
        if len(self._in_flight) != len(self._workers):
            raise ValueError("worker ids must be unique")
        self._loads: dict[str, WorkerLoad] = {}
        self._max_load_age_s = max_load_age_s
        self._clock = clock

    @property
    def workers(self) -> tuple[Worker, ...]:
        return self._workers

    def snapshot(self) -> list[WorkerSnapshot]:
        """Every worker with its current load, always in the same order."""
        return [
            WorkerSnapshot(worker, self._in_flight[worker.id])
            for worker in self._workers
        ]

    @contextmanager
    def track(self, worker: Worker) -> Iterator[None]:
        """Count one request as in flight on `worker` until the block exits."""
        self._in_flight[worker.id] += 1
        try:
            yield
        finally:
            # Runs on errors and cancellation too, so the count cannot leak.
            self._in_flight[worker.id] -= 1

    def record_load(self, worker: Worker, load: WorkerLoad) -> None:
        self._loads[worker.id] = load

    def reported_load(self, worker: Worker) -> WorkerLoad | None:
        """The worker's last reading, or None if there is none or it is too old."""
        load = self._loads.get(worker.id)
        if load is None or self._clock() - load.read_at > self._max_load_age_s:
            return None
        return load
