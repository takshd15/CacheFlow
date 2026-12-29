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


@dataclass(frozen=True, eq=False)  # two requests with the same prompt are not equal
class RouteRequest:
    """The parts of a request that a policy may look at."""

    prompt_token_ids: tuple[int, ...]


class NoWorkersError(Exception):
    """There is no worker to choose from. The router turns this into HTTP 503."""


class RoutingPolicy(Protocol):
    # For the metrics: how much of the last request the policy expected to be cached on
    # the worker it chose. None for policies that do not know.
    expected_cached_tokens: int | None = None

    def choose(
        self, request: RouteRequest, workers: Sequence[WorkerSnapshot]
    ) -> Worker:
        """Pick one of `workers`, which holds only healthy workers.

        The list can differ between calls as workers fail and recover.
        Raises NoWorkersError if it is empty.
        """
        ...

    def reading_done(self, request: RouteRequest, worker: Worker) -> None:
        """The worker sent its first token for this request, or the request ended.

        Can be called more than once. Policies that do not care can leave it out.
        """

    def forget(self, worker: Worker) -> None:
        """The worker was dead and is back, so its cache is probably empty.

        Policies that do not remember what is cached can leave it out.
        """
