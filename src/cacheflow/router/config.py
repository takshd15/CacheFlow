"""Reads the router's TOML config."""

import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cacheflow.policies.base import RoutingPolicy, Worker
from cacheflow.policies.least_load import LeastLoadPolicy
from cacheflow.policies.round_robin import RoundRobinPolicy

POLICIES: dict[str, Callable[[], RoutingPolicy]] = {
    "round_robin": RoundRobinPolicy,
    "least_load": LeastLoadPolicy,
}


@dataclass(frozen=True)
class RouterConfig:
    policy: str
    port: int
    connect_s: float
    read_s: float
    poll_every_s: float
    max_age_s: float
    workers: tuple[Worker, ...]

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            known = ", ".join(POLICIES)
            raise ValueError(f"unknown policy {self.policy!r}, use one of: {known}")

    def make_policy(self) -> RoutingPolicy:
        return POLICIES[self.policy]()


def load_config(path: Path) -> RouterConfig:
    with path.open("rb") as file:
        data = tomllib.load(file)
    return RouterConfig(
        policy=data["policy"],
        port=data["port"],
        workers=tuple(Worker(**worker) for worker in data["workers"]),
        **data["timeouts"],
        **data["worker_metrics"],
    )
