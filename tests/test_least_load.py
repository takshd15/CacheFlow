import pytest

from cacheflow.policies.base import (
    NoWorkersError,
    RouteRequest,
    Worker,
    WorkerSnapshot,
)
from cacheflow.policies.least_load import LeastLoadPolicy

REQUEST = RouteRequest(prompt_token_ids=(1, 2, 3))


def choose_id(*loads: int) -> str:
    """Route one request, where loads[i] is the in-flight count of worker wi."""
    workers = [
        WorkerSnapshot(Worker(id=f"w{i}", url=f"http://worker-{i}"), in_flight=load)
        for i, load in enumerate(loads)
    ]
    return LeastLoadPolicy().choose(REQUEST, workers).id


@pytest.mark.parametrize(
    ("loads", "expected"),
    [((5, 2, 7), "w1"), ((0, 3, 4), "w0"), ((9, 8, 1), "w2"), ((6,), "w0")],
)
def test_picks_least_busy_worker(loads: tuple[int, ...], expected: str) -> None:
    assert choose_id(*loads) == expected


def test_tie_goes_to_first_in_list() -> None:
    assert choose_id(4, 1, 1) == "w1"


def test_empty_worker_list_raises() -> None:
    with pytest.raises(NoWorkersError):
        choose_id()
