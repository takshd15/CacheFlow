"""Least load: send each request to the worker with the fewest in progress."""

from collections.abc import Sequence

from cacheflow.policies.base import (
    NoWorkersError,
    RouteRequest,
    RoutingPolicy,
    Worker,
    WorkerSnapshot,
)


class LeastLoadPolicy(RoutingPolicy):
    def choose(
        self, request: RouteRequest, workers: Sequence[WorkerSnapshot]
    ) -> Worker:
        if not workers:
            raise NoWorkersError("no healthy workers")

        # min() returns the first of equals, so ties go to the earliest worker.
        return min(workers, key=lambda snapshot: snapshot.in_flight).worker
