import pytest

from cacheflow.policies.base import (
    NoWorkersError,
    RouteRequest,
    Worker,
    WorkerSnapshot,
)
from cacheflow.policies.round_robin import RoundRobinPolicy

REQUEST = RouteRequest(prompt_token_ids=(1, 2, 3))


def make_workers(count: int) -> list[WorkerSnapshot]:
    return [
        WorkerSnapshot(Worker(id=f"w{i}", url=f"http://worker-{i}"), in_flight=0)
        for i in range(count)
    ]


def choose_ids(
    policy: RoundRobinPolicy, workers: list[WorkerSnapshot], times: int
) -> list[str]:
    return [policy.choose(REQUEST, workers).id for _ in range(times)]


def test_visits_workers_in_order_and_wraps_around() -> None:
    ids = choose_ids(RoundRobinPolicy(), make_workers(3), times=7)
    assert ids == ["w0", "w1", "w2", "w0", "w1", "w2", "w0"]


def test_single_worker_is_always_chosen() -> None:
    assert choose_ids(RoundRobinPolicy(), make_workers(1), times=3) == ["w0"] * 3


def test_empty_worker_list_raises() -> None:
    with pytest.raises(NoWorkersError):
        RoundRobinPolicy().choose(REQUEST, [])


def test_works_again_after_empty_worker_list() -> None:
    policy = RoundRobinPolicy()
    with pytest.raises(NoWorkersError):
        policy.choose(REQUEST, [])
    assert choose_ids(policy, make_workers(2), times=2) == ["w0", "w1"]


def test_each_policy_keeps_its_own_position() -> None:
    workers = make_workers(2)
    first, second = RoundRobinPolicy(), RoundRobinPolicy()
    assert first.choose(REQUEST, workers).id == "w0"
    assert second.choose(REQUEST, workers).id == "w0"


def test_survives_workers_disappearing() -> None:
    policy = RoundRobinPolicy()
    workers = make_workers(4)
    choose_ids(policy, workers, times=3)  # the next turn would be w3
    remaining = workers[:2]
    # Which worker comes first is a design choice; both must get a turn.
    assert set(choose_ids(policy, remaining, times=2)) == {"w0", "w1"}
