"""Round-robin: send each request to the next worker in turn."""

from collections.abc import Sequence

from cacheflow.policies.base import (
    NoWorkersError,
    RouteRequest,
    RoutingPolicy,
    Worker,
    WorkerSnapshot,
)


class RoundRobinPolicy(RoutingPolicy):
    def __init__(self) -> None:
        self._next_index = 0

    def choose(
        self, request: RouteRequest, workers: Sequence[WorkerSnapshot]
    ) -> Worker:
        if not workers:
            raise NoWorkersError("no healthy workers")

        # Wrap on read: the list may have shrunk since the last call.
        index = self._next_index % len(workers)
        self._next_index = index + 1
        return workers[index].worker
