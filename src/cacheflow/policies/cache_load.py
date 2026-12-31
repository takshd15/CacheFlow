"""Cache + load, the CacheFlow policy: the worker that should start answering first.

    score = work still waiting on the worker
            + reading_weight * time to read the new part of the prompt

So a request goes where its text is cached, unless the queue there takes longer than
reading the text again on another worker.

With weight 1 the score is the time until this request is answered. But reading text
again also delays everybody who comes after it on that worker. A higher weight counts
that too: with 2, the queue has to be twice as long before a request moves away.
"""

from collections import defaultdict
from collections.abc import Sequence

from cacheflow.policies.base import (
    NoWorkersError,
    RouteRequest,
    RoutingPolicy,
    Worker,
    WorkerSnapshot,
)
from cacheflow.prefix_tree import PrefixTree
from cacheflow.reading_time import ReadingTime


class CacheLoadPolicy(RoutingPolicy):
    def __init__(
        self, tree: PrefixTree, reading_time: ReadingTime, reading_weight: float = 1
    ) -> None:
        if reading_weight <= 0:
            raise ValueError("reading_weight must be above 0")
        self._tree = tree
        self._reading_time = reading_time
        self._reading_weight = reading_weight
        # For each worker: the requests it has not read yet, with the estimated time.
        self._waiting: defaultdict[str, dict[RouteRequest, float]] = defaultdict(dict)
        self._picks = 0
        self._last_pick: dict[str, int] = {}  # worker id -> number of its last pick

    def choose(
        self, request: RouteRequest, workers: Sequence[WorkerSnapshot]
    ) -> Worker:
        if not workers:
            raise NoWorkersError("no healthy workers")

        prompt = request.prompt_token_ids
        cached = self._tree.match(prompt)
        reading_ms = {
            s.worker.id: self._reading_time.estimate_ms(
                len(prompt), cached.get(s.worker.id, 0)
            )
            for s in workers
        }

        def rank(snapshot: WorkerSnapshot) -> tuple[float, int, int, int]:
            """Lowest wins. Each number only matters if all before it are equal."""
            worker_id = snapshot.worker.id
            return (
                self.waiting_ms(worker_id)
                + self._reading_weight * reading_ms[worker_id],
                snapshot.in_flight,  # least busy
                self._tree.size(worker_id),  # emptiest
                self._last_pick.get(worker_id, 0),  # picked longest ago
            )

        worker = min(workers, key=rank).worker
        self._picks += 1
        self._last_pick[worker.id] = self._picks
        self.expected_cached_tokens = cached.get(worker.id, 0)
        self._waiting[worker.id][request] = reading_ms[worker.id]
        self._tree.insert(prompt, worker.id)
        return worker

    def reading_done(self, request: RouteRequest, worker: Worker) -> None:
        self._waiting[worker.id].pop(request, None)

    def forget(self, worker: Worker) -> None:
        # Not the waiting work: every request takes its own away when it ends.
        self._tree.clear(worker.id)

    def waiting_ms(self, worker_id: str) -> float:
        """Estimated time to read everything that this worker has not read yet.

        A bit too high: a prompt that is half read still counts in full.
        """
        return sum(self._waiting[worker_id].values())
