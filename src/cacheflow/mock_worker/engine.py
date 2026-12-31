"""The simulated GPU: a prefix cache, a queue and waiting instead of computing.

Timing model, with n prompt tokens of which c are cached:

    GPU step = fixed + per_prompt * n + per_uncached * (n - c) + squared * (n² - c²)
    TTFT     = wait for earlier GPU steps + GPU step + request overhead
    then one decode_ms_per_token for each further output token

The constants come from configs/mock_worker.toml. experiments/week1/notes.md
says how they were measured and what this model leaves out.
"""

import asyncio
import time
import tomllib
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Timing:
    request_overhead_ms: float
    prefill_fixed_ms: float
    prefill_ms_per_prompt_token: float
    prefill_ms_per_uncached_token: float
    prefill_ms_per_squared_token: float
    decode_ms_per_token: float

    def prefill_ms(self, prompt_tokens: int, cached_tokens: int) -> float:
        """How long the GPU is busy with one prompt."""
        return (
            self.prefill_fixed_ms
            + self.prefill_ms_per_prompt_token * prompt_tokens
            + self.prefill_ms_per_uncached_token * (prompt_tokens - cached_tokens)
            + self.prefill_ms_per_squared_token * (prompt_tokens**2 - cached_tokens**2)
        )


@dataclass(frozen=True)
class MockConfig:
    model: str
    timing: Timing
    block_size: int
    cache_capacity_tokens: int
    max_running_requests: int
    max_model_len: int
    prefix_caching: bool = True


def load_config(path: Path, prefix_caching: bool = True) -> MockConfig:
    with path.open("rb") as file:
        data = tomllib.load(file)
    return MockConfig(
        model=data["model"],
        timing=Timing(**data["timing"]),
        prefix_caching=prefix_caching,
        **data["server"],
    )


class PrefixCache:
    """Which full token blocks are cached, least recently used first.

    A block's key includes the key of the block before it, so a block only
    matches when everything before it matches too.
    """

    def __init__(self, block_size: int, capacity_tokens: int) -> None:
        self._block_size = block_size
        self._capacity = capacity_tokens // block_size
        self._blocks: OrderedDict[int, None] = OrderedDict()

    def clear(self) -> None:
        self._blocks.clear()

    def _keys(self, prompt: Sequence[int]) -> list[int]:
        keys: list[int] = []
        parent = 0
        for end in range(self._block_size, len(prompt) + 1, self._block_size):
            parent = hash((parent, tuple(prompt[end - self._block_size : end])))
            keys.append(parent)
        return keys

    def use(self, prompt: Sequence[int]) -> int:
        """Return how many leading tokens were cached, then cache the prompt."""
        keys = self._keys(prompt)
        # Like vLLM, always leave at least the last token to compute.
        usable = (len(prompt) - 1) // self._block_size
        hits = 0
        for key in keys[:usable]:
            if key not in self._blocks:
                break
            hits += 1
        # Last block first: the start of a prompt is then evicted last.
        for key in reversed(keys[: self._capacity]):
            self._blocks[key] = None
            self._blocks.move_to_end(key)
        while len(self._blocks) > self._capacity:
            self._blocks.popitem(last=False)
        return hits * self._block_size


@dataclass
class Stats:
    """Counters behind /metrics."""

    running: int = 0
    waiting: int = 0
    tokens_in_use: int = 0
    prompt_tokens: int = 0
    generation_tokens: int = 0
    cache_queries: int = 0
    cache_hits: int = 0
    finished: int = 0


class MockEngine:
    def __init__(
        self,
        config: MockConfig,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.config = config
        self.stats = Stats()
        self._clock = clock
        self._sleep = sleep
        self._cache = PrefixCache(config.block_size, config.cache_capacity_tokens)
        self._slots = asyncio.Semaphore(config.max_running_requests)
        self._gpu = asyncio.Lock()  # one prompt at a time, first come first served
        self._gpu_free_at = 0.0  # planned end of the latest GPU step

    def now(self) -> float:
        return self._clock()

    def reset_cache(self) -> bool:
        """Forget all prompts. Like vLLM, refuse while requests are running."""
        if self.stats.running or self.stats.waiting:
            return False
        self._cache.clear()
        return True

    async def _sleep_until(self, deadline: float) -> None:
        """Wait for a moment, not a duration, so small delays do not add up."""
        await self._sleep(max(0.0, deadline - self._clock()))

    async def generate(
        self, prompt: Sequence[int], max_tokens: int, arrived: float | None = None
    ) -> AsyncIterator[int]:
        """Yield once per output token. The value is the number of cached tokens.

        `arrived` is the clock time at which the request came in. Work done since
        then, such as reading the request, counts as part of the simulated time.
        """
        stats, timing = self.stats, self.config.timing
        ready = self._clock() if arrived is None else arrived
        no_free_slot = self._slots.locked()
        waiting = True
        stats.waiting += 1
        try:
            async with self._slots:
                if no_free_slot:
                    ready = self._clock()
                async with self._gpu:
                    stats.waiting -= 1
                    waiting = False
                    stats.running += 1
                    stats.tokens_in_use += len(prompt)
                    try:
                        # Planned times, so a late wake-up delays nobody else.
                        started = max(ready, self._gpu_free_at)
                        cached = self._look_up(prompt)
                        step = timing.prefill_ms(len(prompt), cached) / 1000
                        self._gpu_free_at = started + step
                        await self._sleep_until(self._gpu_free_at)
                    except BaseException:
                        self._gpu_free_at = min(self._gpu_free_at, self._clock())
                        self._leave(prompt)
                        raise
                # The GPU is free for the next prompt from here on.
                try:
                    first = started + step + timing.request_overhead_ms / 1000
                    for index in range(max_tokens):
                        await self._sleep_until(
                            first + index * timing.decode_ms_per_token / 1000
                        )
                        stats.generation_tokens += 1
                        if index == max_tokens - 1:
                            stats.finished += 1
                        yield cached
                finally:
                    self._leave(prompt)
        finally:
            # Also runs when a client disconnects, so the counts cannot leak.
            if waiting:
                stats.waiting -= 1

    def _look_up(self, prompt: Sequence[int]) -> int:
        self.stats.prompt_tokens += len(prompt)
        if not self.config.prefix_caching:
            return 0
        cached = self._cache.use(prompt)
        self.stats.cache_queries += len(prompt)
        self.stats.cache_hits += cached
        return cached

    def _leave(self, prompt: Sequence[int]) -> None:
        self.stats.running -= 1
        self.stats.tokens_in_use -= len(prompt)
