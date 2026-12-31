"""Reads the router's TOML config."""

import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cacheflow.policies.base import RoutingPolicy, Worker
from cacheflow.policies.cache_load import CacheLoadPolicy
from cacheflow.policies.cache_only import CacheOnlyPolicy
from cacheflow.policies.least_load import LeastLoadPolicy
from cacheflow.policies.round_robin import RoundRobinPolicy
from cacheflow.prefix_tree import PrefixTree
from cacheflow.reading_time import ReadingTime


@dataclass(frozen=True)
class RouterConfig:
    policy: str
    port: int
    connect_s: float
    read_s: float
    poll_every_s: float
    max_age_s: float
    max_failed_readings: int
    block_size: int
    max_tokens_per_worker: int
    reading_time: ReadingTime
    reading_weight: float
    workers: tuple[Worker, ...]

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            known = ", ".join(POLICIES)
            raise ValueError(f"unknown policy {self.policy!r}, use one of: {known}")

    def make_policy(self) -> RoutingPolicy:
        return POLICIES[self.policy](self)

    def make_tree(self) -> PrefixTree:
        return PrefixTree(self.block_size, self.max_tokens_per_worker)


POLICIES: dict[str, Callable[[RouterConfig], RoutingPolicy]] = {
    "round_robin": lambda _: RoundRobinPolicy(),
    "least_load": lambda _: LeastLoadPolicy(),
    "cache_only": lambda config: CacheOnlyPolicy(config.make_tree()),
    "cache_load": lambda config: CacheLoadPolicy(
        config.make_tree(), config.reading_time, config.reading_weight
    ),
}


def load_config(path: Path) -> RouterConfig:
    with path.open("rb") as file:
        data = tomllib.load(file)
    return RouterConfig(
        policy=data["policy"],
        port=data["port"],
        workers=tuple(Worker(**worker) for worker in data["workers"]),
        **data["timeouts"],
        **data["worker_metrics"],
        **data["prefix_tree"],
        **data["cache_load"],
        reading_time=ReadingTime(**data["reading_time"]),
    )
