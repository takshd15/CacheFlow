"""The interface shared by every routing policy."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Worker:
    """One inference server the router can send requests to."""

    id: str
    url: str


@dataclass(frozen=True)
class WorkerSnapshot:
    """A worker and how busy it was at the moment of a routing decision."""

    worker: Worker
    in_flight: int


@dataclass(frozen=True)
class RouteRequest:
    """The parts of a request that a policy may look at."""

    prompt_token_ids: tuple[int, ...]


class NoWorkersError(Exception):
    """There is no worker to choose from. The router turns this into HTTP 503."""


class RoutingPolicy(Protocol):
    def choose(
        self, request: RouteRequest, workers: Sequence[WorkerSnapshot]
    ) -> Worker:
        """Pick one of `workers`, which holds only healthy workers.

        The list can differ between calls as workers fail and recover.
        Raises NoWorkersError if it is empty.
        """
        ...
