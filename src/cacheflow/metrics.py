"""What the router tells Prometheus. Holds counts and times only, never prompts."""

from collections.abc import Iterator
from typing import Literal

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.registry import Collector

from cacheflow.policies.base import Worker
from cacheflow.registry import WorkerRegistry

# ok: a complete reply. failed: lost, too slow, or a 5xx. left: the client went away.
Outcome = Literal["ok", "failed", "left"]
OUTCOMES: tuple[Outcome, ...] = ("ok", "failed", "left")
TTFT_BUCKETS_S = (
    *(0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75),
    *(1, 2, 5, 10, 30, 120),
)


class WorkerStates(Collector):
    """Asks the registry when Prometheus asks us, so these cannot be out of date."""

    def __init__(self, workers: WorkerRegistry) -> None:
        self._workers = workers

    def collect(self) -> Iterator[Metric]:
        known = self._workers.workers
        # Workers without a recent reading are left out instead of shown as 0.
        loads = {w.id: x for w in known if (x := self._workers.reported_load(w))}
        gauges = {
            "cacheflow_in_flight_requests": (
                "Requests sent to the worker that have not ended.",
                {w.id: self._workers.in_flight(w) for w in known},
            ),
            "cacheflow_worker_alive": (
                "1 if the worker gets requests, 0 if the router thinks it is dead.",
                {w.id: int(self._workers.is_alive(w)) for w in known},
            ),
            "cacheflow_worker_running": (
                "Requests the worker says it is working on.",
                {i: x.running for i, x in loads.items()},
            ),
            "cacheflow_worker_waiting": (
                "Requests the worker says are in its queue.",
                {i: x.waiting for i, x in loads.items()},
            ),
        }
        for name, (text, values) in gauges.items():
            gauge = GaugeMetricFamily(name, text, labels=["worker"])
            for worker_id, value in values.items():
                gauge.add_metric([worker_id], value)
            yield gauge


class RouterMetrics:
    def __init__(self, workers: WorkerRegistry) -> None:
        # Not the library's global registry: every router in the tests needs its own.
        self._registry = CollectorRegistry()
        self._registry.register(WorkerStates(workers))
        self._tries = Counter(
            "cacheflow_tries",
            "Requests sent to a worker, by how they ended. A retry counts again.",
            ["worker", "outcome"],
            registry=self._registry,
        )
        self._retries = Counter(
            "cacheflow_retries",
            "Requests that were sent to a second worker.",
            registry=self._registry,
        )
        self._no_worker = Counter(
            "cacheflow_no_worker",
            "Requests refused because every worker was dead.",
            registry=self._registry,
        )
        self._ttft = Histogram(
            "cacheflow_ttft_seconds",
            "From the request to the first piece of the reply, a failed try included.",
            ["worker"],
            buckets=TTFT_BUCKETS_S,
            registry=self._registry,
        )
        self._prompt_tokens = Counter(
            "cacheflow_routed_prompt_tokens",
            "Prompt tokens, for policies that know what is cached.",
            ["worker"],
            registry=self._registry,
        )
        self._expected_cached = Counter(
            "cacheflow_expected_cached_tokens",
            "How many of those the router expected to be cached.",
            ["worker"],
            registry=self._registry,
        )
        # Start at 0 instead of missing, or the first failure would not show as a rise.
        for worker in workers.workers:
            self._ttft.labels(worker.id)
            for outcome in OUTCOMES:
                self._tries.labels(worker.id, outcome)

    def routed(self, worker: Worker, tokens: int, expected_cached: int | None) -> None:
        if expected_cached is not None:
            self._prompt_tokens.labels(worker.id).inc(tokens)
            self._expected_cached.labels(worker.id).inc(expected_cached)

    def retried(self) -> None:
        self._retries.inc()

    def no_worker(self) -> None:
        self._no_worker.inc()

    def first_token(self, worker: Worker, seconds: float) -> None:
        self._ttft.labels(worker.id).observe(seconds)

    def ended(self, worker: Worker, outcome: Outcome) -> None:
        self._tries.labels(worker.id, outcome).inc()

    def render(self) -> bytes:
        return generate_latest(self._registry)
