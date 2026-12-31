import pytest

from cacheflow.policies.base import (
    NoWorkersError,
    RouteRequest,
    Worker,
    WorkerSnapshot,
)
from cacheflow.policies.cache_load import CacheLoadPolicy
from cacheflow.prefix_tree import PrefixTree
from cacheflow.reading_time import ReadingTime

# Easy to check by hand: 10 ms for every uncached token, nothing else.
TEN_PER_TOKEN = ReadingTime(0, 0, 10, 0)
DOCUMENT = (1, 1, 2, 2, 3, 3, 4, 4)
QUESTION = (*DOCUMENT, 0, 0)  # 20 ms where the document is cached, 100 ms elsewhere


def new_policy(document_on: str | None = None) -> CacheLoadPolicy:
    tree = PrefixTree(block_size=2, max_tokens_per_worker=100)
    if document_on:
        tree.insert(DOCUMENT, document_on)
    return CacheLoadPolicy(tree, TEN_PER_TOKEN)


def send(
    policy: CacheLoadPolicy, prompt: tuple[int, ...], *workers: str, in_flight: int = 0
) -> tuple[RouteRequest, Worker]:
    request = RouteRequest(prompt)
    snapshots = [WorkerSnapshot(Worker(w, f"http://{w}"), in_flight) for w in workers]
    return request, policy.choose(request, snapshots)


def keep_busy(policy: CacheLoadPolicy, worker: str, tokens: int) -> None:
    """Give this worker something new to read, which takes 10 ms per token."""
    send(policy, tuple(range(1000, 1000 + tokens)), worker)


def test_quiet_worker_with_the_text_wins() -> None:
    assert send(new_policy("w1"), QUESTION, "w0", "w1", "w2")[1].id == "w1"


@pytest.mark.parametrize(
    ("waiting_tokens", "expected"),
    [(7, "w1"), (9, "w0")],  # 70 + 20 < 100, but 90 + 20 > 100
)
def test_leaves_the_cache_once_waiting_costs_more_than_reading(
    waiting_tokens: int, expected: str
) -> None:
    policy = new_policy("w1")
    keep_busy(policy, "w1", waiting_tokens)
    assert send(policy, QUESTION, "w0", "w1")[1].id == expected


def test_wrong_cost_of_new_text_changes_when_it_leaves_the_cache() -> None:
    def pick(reading_time: ReadingTime) -> str:
        tree = PrefixTree(block_size=2, max_tokens_per_worker=100)
        tree.insert(DOCUMENT, "w1")
        policy = CacheLoadPolicy(tree, reading_time)
        keep_busy(policy, "w1", 1)
        return send(policy, QUESTION, "w0", "w1")[1].id

    # Waiting on w1 costs 50 + 10 ms, and reading there 50 + 20 ms: together 130.
    # Reading everything on w0 costs 50 + 100 = 150, so w1 wins.
    right = ReadingTime(50, 0, 10, 0)
    assert pick(right) == "w1"
    # At half the cost: 55 + 60 = 115 on w1, but 50 + 50 = 100 on w0.
    assert pick(right.with_new_text_cost(0.5)) == "w0"
    # Everything wrong by the same factor changes nothing.
    assert pick(ReadingTime(25, 0, 5, 0)) == "w1"


def test_without_cached_text_the_shortest_wait_wins() -> None:
    policy = new_policy()
    keep_busy(policy, "w0", 5)
    keep_busy(policy, "w1", 3)
    keep_busy(policy, "w2", 8)
    assert send(policy, QUESTION, "w0", "w1", "w2")[1].id == "w1"


def test_one_long_prompt_weighs_more_than_three_short_ones() -> None:
    policy = new_policy()
    keep_busy(policy, "w0", 50)
    for _ in range(3):
        keep_busy(policy, "w1", 1)
    assert send(policy, QUESTION, "w0", "w1")[1].id == "w1"


def test_popular_text_spreads_to_more_workers_when_the_queue_grows() -> None:
    policy = new_policy("w0")
    picked = [send(policy, QUESTION, "w0", "w1")[1].id for _ in range(6)]
    # 20 ms each on w0, until w1 is as fast although it must read the document.
    assert picked == ["w0", "w0", "w0", "w0", "w1", "w0"]


def test_waiting_work_goes_away_when_the_reading_is_done() -> None:
    policy = new_policy("w0")
    first, worker = send(policy, QUESTION, "w0")
    second, _ = send(policy, QUESTION, "w0")  # the same prompt, another request
    assert policy.waiting_ms("w0") == 40
    policy.reading_done(first, worker)
    policy.reading_done(first, worker)  # a second time changes nothing
    assert policy.waiting_ms("w0") == 20
    policy.reading_done(second, worker)
    assert policy.waiting_ms("w0") == 0


def test_idle_workers_take_turns_with_new_prompts() -> None:
    policy = new_policy()
    picked = []
    for n in range(10, 16):
        request, worker = send(policy, (n, n), "w0", "w1", "w2")
        policy.reading_done(request, worker)
        picked.append(worker.id)
    assert picked == ["w0", "w1", "w2"] * 2


def test_forgets_what_a_restarted_worker_had_cached() -> None:
    policy = new_policy("w1")
    keep_busy(policy, "w1", 1)
    policy.forget(Worker("w1", "http://w1"))
    assert policy.waiting_ms("w1") == 10  # its requests end by themselves
    assert send(policy, QUESTION, "w0", "w1")[1].id == "w0"


def test_only_picks_from_the_workers_it_is_given() -> None:
    assert send(new_policy("w0"), QUESTION, "w1", "w2")[1].id == "w1"


def test_empty_worker_list_raises() -> None:
    with pytest.raises(NoWorkersError):
        send(new_policy(), QUESTION)


@pytest.mark.parametrize(("weight", "expected"), [(1, "w0"), (2, "w1")])
def test_higher_weight_keeps_a_request_longer_where_its_text_is(
    weight: float, expected: str
) -> None:
    tree = PrefixTree(block_size=2, max_tokens_per_worker=1000)
    tree.insert(DOCUMENT, "w1")
    policy = CacheLoadPolicy(tree, TEN_PER_TOKEN, weight)
    keep_busy(policy, "w1", 9)
    # Weight 1: 90 + 20 against 100. Weight 2: 90 + 2 * 20 against 2 * 100.
    assert send(policy, QUESTION, "w0", "w1")[1].id == expected


def test_weight_does_not_change_the_estimate_of_the_waiting_work() -> None:
    policy = CacheLoadPolicy(PrefixTree(2, 1000), TEN_PER_TOKEN, reading_weight=3)
    keep_busy(policy, "w0", 5)
    assert policy.waiting_ms("w0") == 50


def test_weight_must_be_above_zero() -> None:
    with pytest.raises(ValueError, match="reading_weight"):
        CacheLoadPolicy(PrefixTree(2, 1000), TEN_PER_TOKEN, reading_weight=0)
