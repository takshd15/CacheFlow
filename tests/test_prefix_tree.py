import random

import pytest

from cacheflow.mock_worker.engine import PrefixCache
from cacheflow.prefix_tree import PrefixTree


def tree_with(*prompts: tuple[str, list[int]], limit: int = 100) -> PrefixTree:
    tree = PrefixTree(block_size=2, max_tokens_per_worker=limit)
    for worker_id, tokens in prompts:
        tree.insert(tokens, worker_id)
    return tree


def test_empty_tree_matches_nothing() -> None:
    assert tree_with().match([1, 2, 3, 4, 5]) == {}


def test_finds_what_a_worker_has_read() -> None:
    assert tree_with(("w2", [1, 2, 3, 4])).match([1, 2, 3, 4, 5]) == {"w2": 4}


def test_last_token_never_counts_as_cached() -> None:
    assert tree_with(("w2", [1, 2, 3, 4])).match([1, 2, 3, 4]) == {"w2": 2}


def test_different_start_matches_nothing() -> None:
    assert tree_with(("w2", [1, 2, 3, 4])).match([9, 9, 3, 4, 5]) == {}


def test_same_blocks_in_another_order_match_nothing() -> None:
    # [3 4] is in the tree, but only after [1 2].
    assert tree_with(("w2", [1, 2, 3, 4])).match([3, 4, 1, 2, 5]) == {}


def test_each_worker_gets_its_own_length() -> None:
    tree = tree_with(("w2", [1, 2, 3, 4]), ("w3", [1, 2, 9, 9]))
    assert tree.match([1, 2, 3, 4, 5]) == {"w2": 4, "w3": 2}


def test_half_blocks_do_not_count() -> None:
    assert tree_with(("w2", [1, 2, 3])).match([1, 2, 3, 4, 5]) == {"w2": 2}


def test_shorter_prompt_does_not_erase_a_longer_one() -> None:
    tree = tree_with(("w2", [1, 2, 3, 4]), ("w2", [1, 2]))
    assert tree.match([1, 2, 3, 4, 5]) == {"w2": 4}


def test_looking_up_does_not_change_the_tree() -> None:
    tree = tree_with(("w2", [1, 2]))
    tree.match([1, 2, 3, 4, 5])
    tree.insert([1, 2, 3, 4], "w3")
    assert tree.match([1, 2, 3, 4, 5]) == {"w2": 2, "w3": 4}


def test_empty_prompt_matches_nothing() -> None:
    assert tree_with(("w2", [])).match([]) == {}


@pytest.mark.parametrize(("block_size", "limit"), [(0, 100), (64, 63)])
def test_settings_that_cannot_work_are_refused(block_size: int, limit: int) -> None:
    with pytest.raises(ValueError):
        PrefixTree(block_size, limit)


# Forgetting. A limit of 4 tokens is 2 blocks per worker.


def test_over_the_limit_the_oldest_is_forgotten() -> None:
    tree = tree_with(("w2", [1, 1]), ("w2", [2, 2]), ("w2", [3, 3]), limit=4)
    assert tree.match([1, 1, 0]) == {}
    assert tree.match([2, 2, 0]) == {"w2": 2}
    assert tree.match([3, 3, 0]) == {"w2": 2}


def test_reading_something_again_keeps_it() -> None:
    tree = tree_with(("w2", [1, 1]), ("w2", [2, 2]), ("w2", [1, 1]), limit=4)
    tree.insert([3, 3], "w2")
    assert tree.match([1, 1, 0]) == {"w2": 2}
    assert tree.match([2, 2, 0]) == {}


def test_looking_something_up_does_not_keep_it() -> None:
    tree = tree_with(("w2", [1, 1]), ("w2", [2, 2]), limit=4)
    tree.match([1, 1, 0])
    tree.insert([3, 3], "w2")
    assert tree.match([1, 1, 0]) == {}


def test_the_start_of_a_prompt_outlives_its_end() -> None:
    tree = tree_with(("w2", [1, 1, 2, 2]), ("w2", [3, 3]), limit=4)
    assert tree.match([1, 1, 2, 2, 0]) == {"w2": 2}


def test_a_prompt_over_the_limit_keeps_only_its_start() -> None:
    tree = tree_with(("w2", [1, 1, 2, 2, 3, 3]), limit=4)
    assert tree.match([1, 1, 2, 2, 3, 3, 0]) == {"w2": 4}


def test_one_workers_limit_does_not_affect_another() -> None:
    tree = tree_with(("w3", [1, 1]), ("w2", [1, 1]), limit=4)
    tree.insert([2, 2, 3, 3], "w2")
    assert tree.match([1, 1, 0]) == {"w3": 2}


def test_size_counts_each_block_once_per_worker() -> None:
    tree = tree_with(("w2", [1, 1, 2, 2]), ("w2", [1, 1, 3, 3]), ("w3", [1, 1]))
    assert (tree.size("w2"), tree.size("w3"), tree.size("w0")) == (6, 2, 0)


def test_clear_forgets_one_worker_only() -> None:
    tree = tree_with(("w2", [1, 1, 2, 2]), ("w3", [1, 1]))
    tree.clear("w2")
    tree.clear("w0")  # never seen: nothing to do
    assert tree.match([1, 1, 2, 2, 0]) == {"w3": 2}
    assert tree.size("w2") == 0


def count_nodes(tree: PrefixTree) -> int:
    nodes = list(tree._root.children.values())
    for node in nodes:  # the list grows while we go through it
        nodes += node.children.values()
    return len(nodes)


def test_memory_stays_limited_and_clear_empties_the_tree() -> None:
    rng = random.Random(42)
    tree = PrefixTree(block_size=2, max_tokens_per_worker=200)
    workers = ["w0", "w1", "w2"]
    for _ in range(10_000):  # 10 blocks each: 100,000 in total
        tree.insert(rng.choices(range(3), k=20), rng.choice(workers))
    assert [tree.size(w) for w in workers] == [200, 200, 200]
    assert count_nodes(tree) <= 300
    for worker_id in workers:
        tree.clear(worker_id)
    assert count_nodes(tree) == 0


def test_remembers_the_same_as_the_mock_workers_cache() -> None:
    rng = random.Random(42)
    tree = PrefixTree(block_size=2, max_tokens_per_worker=40)
    cache = PrefixCache(block_size=2, capacity_tokens=40)
    hits = 0
    for _ in range(5_000):
        prompt = rng.choices(range(2), k=rng.randrange(1, 50))
        cached = cache.use(prompt)
        assert tree.match(prompt).get("w0", 0) == cached
        tree.insert(prompt, "w0")
        hits += cached > 0
    assert hits > 1_000  # otherwise this test would prove little
