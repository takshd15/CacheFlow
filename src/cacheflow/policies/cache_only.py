"""Cache-only: send each request to the worker that has read most of it already.

It ignores load unless workers tie, so popular prompts can overload one worker.
"""

from collections.abc import Sequence

from cacheflow.policies.base import (
    NoWorkersError,
    RouteRequest,
    RoutingPolicy,
    Worker,
    WorkerSnapshot,
)
from cacheflow.prefix_tree import PrefixTree


class CacheOnlyPolicy(RoutingPolicy):
    def __init__(self, tree: PrefixTree) -> None:
        self._tree = tree
        self._picks = 0
        self._last_pick: dict[str, int] = {}  # worker id -> number of its last pick

    def choose(
        self, request: RouteRequest, workers: Sequence[WorkerSnapshot]
    ) -> Worker:
        if not workers:
            raise NoWorkersError("no healthy workers")

        cached = self._tree.match(request.prompt_token_ids)

        def rank(snapshot: WorkerSnapshot) -> tuple[int, int, int, int]:
            """Lowest wins. Each number only matters if all before it are equal."""
            worker_id = snapshot.worker.id
            return (
                -cached.get(worker_id, 0),  # most cached tokens
                snapshot.in_flight,  # least busy
                self._tree.size(worker_id),  # emptiest
                # Picked longest ago. Without this, the first worker would win every
                # tie once all workers are full.
                self._last_pick.get(worker_id, 0),
            )

        worker = min(workers, key=rank).worker
        self._picks += 1
        self._last_pick[worker.id] = self._picks
        self.expected_cached_tokens = cached.get(worker.id, 0)
        # Now, not after the reply: the same prompt right behind this one should go
        # to the same worker.
        self._tree.insert(request.prompt_token_ids, worker.id)
        return worker

    def forget(self, worker: Worker) -> None:
        self._tree.clear(worker.id)
