"""Tracks the workers and how many requests each one is handling."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from cacheflow.policies.base import Worker, WorkerSnapshot


class WorkerRegistry:
    def __init__(self, workers: Iterable[Worker]) -> None:
        self._workers = tuple(workers)
        self._in_flight = {worker.id: 0 for worker in self._workers}
        if len(self._in_flight) != len(self._workers):
            raise ValueError("worker ids must be unique")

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
