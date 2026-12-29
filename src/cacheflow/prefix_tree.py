"""Remembers which worker has read which prompt beginnings, and forgets the oldest.

This is a guess of what each worker has cached. A wrong guess costs time, but never
gives a wrong answer.
"""

from collections import OrderedDict
from collections.abc import Iterator, Sequence

Block = tuple[int, ...]


class _Node:
    """One block of tokens, in one place: after all the blocks above it."""

    def __init__(self, block: Block = (), parent: "_Node | None" = None) -> None:
        self.block = block
        self.parent = parent  # None for the start of the tree
        self.children: dict[Block, _Node] = {}
        self.workers: set[str] = set()


class PrefixTree:
    def __init__(self, block_size: int, max_tokens_per_worker: int) -> None:
        if block_size < 1:
            raise ValueError("block_size must be at least 1")
        if max_tokens_per_worker < block_size:
            raise ValueError("max_tokens_per_worker must fit at least one block")
        self._block_size = block_size
        self._max_blocks = max_tokens_per_worker // block_size
        self._root = _Node()
        # For each worker: its nodes, the one it used longest ago first.
        self._used: dict[str, OrderedDict[_Node, None]] = {}

    def insert(self, tokens: Sequence[int], worker_id: str) -> None:
        """Remember that this worker has read these tokens. May forget older ones."""
        used = self._used.setdefault(worker_id, OrderedDict())
        path: list[_Node] = []
        node = self._root
        for block in self._blocks(tokens):
            if len(path) == self._max_blocks:
                break  # longer than the limit: keep only the start
            if block not in node.children:
                node.children[block] = _Node(block, parent=node)
            node = node.children[block]
            node.workers.add(worker_id)
            path.append(node)
        # Last block first, so the start of a prompt is the last to be forgotten.
        for node in reversed(path):
            used[node] = None
            used.move_to_end(node)
        while len(used) > self._max_blocks:
            self._forget_oldest(worker_id)

    def match(self, tokens: Sequence[int]) -> dict[str, int]:
        """How many leading tokens each worker has read. Workers with 0 are left out."""
        matched: dict[str, int] = {}
        node = self._root
        depth = 0
        # Like vLLM, never count the last token: a worker always computes that one.
        for block in self._blocks(tokens[:-1]):
            child = node.children.get(block)
            if child is None:
                break
            node = child
            depth += self._block_size
            for worker_id in node.workers:
                matched[worker_id] = depth  # replaces the smaller depth from above
        return matched

    def size(self, worker_id: str) -> int:
        """How many tokens the tree remembers for this worker."""
        return len(self._used.get(worker_id, ())) * self._block_size

    def clear(self, worker_id: str) -> None:
        """Forget everything about this worker, for example because it restarted."""
        while self._used.get(worker_id):
            self._forget_oldest(worker_id)
        self._used.pop(worker_id, None)

    def _forget_oldest(self, worker_id: str) -> None:
        node, _ = self._used[worker_id].popitem(last=False)
        node.workers.remove(worker_id)
        # Whoever has a block also has every block above it. So a node without
        # workers has no children left either, and can be removed.
        if not node.workers and node.parent is not None:
            del node.parent.children[node.block]

    def _blocks(self, tokens: Sequence[int]) -> Iterator[Block]:
        """Cut into full blocks. Left-over tokens at the end are ignored."""
        for end in range(self._block_size, len(tokens) + 1, self._block_size):
            yield tuple(tokens[end - self._block_size : end])
