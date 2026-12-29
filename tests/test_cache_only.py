import pytest

from cacheflow.policies.base import (
    NoWorkersError,
    RouteRequest,
    Worker,
    WorkerSnapshot,
)
from cacheflow.policies.cache_only import CacheOnlyPolicy
from cacheflow.prefix_tree import PrefixTree


def new_tree(limit: int = 100) -> PrefixTree:
    return PrefixTree(block_size=2, max_tokens_per_worker=limit)


def choose_id(policy: CacheOnlyPolicy, prompt: list[int], **loads: int) -> str:
    """Route one prompt, where w1=3 means that worker w1 has 3 requests in flight."""
    workers = [
        WorkerSnapshot(Worker(id=worker_id, url=f"http://{worker_id}"), in_flight=load)
        for worker_id, load in loads.items()
    ]
    return policy.choose(RouteRequest(tuple(prompt)), workers).id


def test_longest_match_wins_even_if_that_worker_is_busy() -> None:
    tree = new_tree()
    tree.insert([1, 1], "w0")
    tree.insert([1, 1, 2, 2], "w1")
    policy = CacheOnlyPolicy(tree)
    assert choose_id(policy, [1, 1, 2, 2, 0], w0=0, w1=50, w2=0) == "w1"


def test_new_prompt_goes_to_the_least_busy_worker() -> None:
    policy = CacheOnlyPolicy(new_tree())
    assert choose_id(policy, [1, 1, 0], w0=2, w1=1, w2=3) == "w1"


def test_equally_busy_workers_the_emptiest_wins() -> None:
    tree = new_tree()
    tree.insert([5, 5, 6, 6], "w0")
    tree.insert([7, 7], "w1")
    assert choose_id(CacheOnlyPolicy(tree), [1, 1, 0], w0=1, w1=1) == "w1"


def test_workers_with_the_same_match_the_least_busy_wins() -> None:
    tree = new_tree()
    tree.insert([1, 1], "w0")
    tree.insert([1, 1], "w1")
    policy = CacheOnlyPolicy(tree)
    assert choose_id(policy, [1, 1, 0], w0=4, w1=2, w2=0) == "w1"


def test_new_prompts_are_spread_evenly_once_all_workers_are_full() -> None:
    policy = CacheOnlyPolicy(new_tree(limit=2))  # full after one block
    picked = [choose_id(policy, [n, n, 0], w0=0, w1=0, w2=0) for n in range(1, 10)]
    assert picked == ["w0", "w1", "w2"] * 3


def test_second_question_about_a_document_goes_to_the_same_worker() -> None:
    policy = CacheOnlyPolicy(new_tree())
    first = choose_id(policy, [1, 1, 2, 2, 8, 8], w0=0, w1=0)
    # The first request is still running, so the other worker is less busy.
    loads = {"w0": 0, "w1": 0} | {first: 1}
    assert choose_id(policy, [1, 1, 2, 2, 9, 9], **loads) == first


def test_only_picks_from_the_workers_it_is_given() -> None:
    tree = new_tree()
    tree.insert([1, 1], "w0")
    assert choose_id(CacheOnlyPolicy(tree), [1, 1, 0], w1=5, w2=6) == "w1"


def test_empty_worker_list_raises_and_remembers_nothing() -> None:
    tree = new_tree()
    with pytest.raises(NoWorkersError):
        choose_id(CacheOnlyPolicy(tree), [1, 1, 0])
    assert tree.match([1, 1, 0]) == {}
