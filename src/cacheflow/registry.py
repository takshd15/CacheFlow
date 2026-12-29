"""Tracks the workers: requests in flight, the load they report, dead or alive."""

import logging
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from cacheflow.policies.base import Worker, WorkerSnapshot

log = logging.getLogger(__name__)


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
        max_failed_readings: int = 3,
        on_back: Callable[[Worker], None] = lambda _: None,
    ) -> None:
        self._workers = tuple(workers)
        self._in_flight = {worker.id: 0 for worker in self._workers}
        if len(self._in_flight) != len(self._workers):
            raise ValueError("worker ids must be unique")
        self._loads: dict[str, WorkerLoad] = {}
        self._max_load_age_s = max_load_age_s
        self._clock = clock
        self._max_failed_readings = max_failed_readings
        self._on_back = on_back  # called when a dead worker is back
        self._failed_readings = {worker.id: 0 for worker in self._workers}  # in a row
        self._dead_since: dict[str, float] = {}  # only the dead ones

    @property
    def workers(self) -> tuple[Worker, ...]:
        return self._workers

    def snapshot(self) -> list[WorkerSnapshot]:
        """Every living worker with its current load, always in the same order."""
        return [
            WorkerSnapshot(worker, self._in_flight[worker.id])
            for worker in self._workers
            if self.is_alive(worker)
        ]

    def in_flight(self, worker: Worker) -> int:
        """Also for a dead worker, whose last requests may still be ending."""
        return self._in_flight[worker.id]

    def is_alive(self, worker: Worker) -> bool:
        return worker.id not in self._dead_since

    def connection_failed(self, worker: Worker) -> None:
        """A request could not connect to it: dead at once."""
        self._mark_dead(worker)

    def reading_failed(self, worker: Worker) -> None:
        """Its /metrics could not be read. One miss is normal, several are not."""
        self._failed_readings[worker.id] += 1
        if self._failed_readings[worker.id] >= self._max_failed_readings:
            self._mark_dead(worker)

    def _mark_dead(self, worker: Worker) -> None:
        if self.is_alive(worker):
            log.warning("worker %s is dead", worker.id)
        self._dead_since[worker.id] = self._clock()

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
        """A good reading. It also brings a dead worker back."""
        self._loads[worker.id] = load
        self._failed_readings[worker.id] = 0
        # A reading asked for before it died says nothing about now.
        if load.read_at > self._dead_since.get(worker.id, float("inf")):
            del self._dead_since[worker.id]
            log.warning("worker %s is back", worker.id)
            self._on_back(worker)

    def reported_load(self, worker: Worker) -> WorkerLoad | None:
        """The worker's last reading, or None if there is none or it is too old."""
        load = self._loads.get(worker.id)
        if load is None or self._clock() - load.read_at > self._max_load_age_s:
            return None
        return load
