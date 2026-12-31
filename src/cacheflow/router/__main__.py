"""Start the router: uv run python -m cacheflow.router --config configs/local.toml"""

import argparse
from dataclasses import replace
from pathlib import Path

import uvicorn

from cacheflow.load_poller import LoadPoller
from cacheflow.registry import WorkerRegistry
from cacheflow.router.app import create_app, make_client
from cacheflow.router.config import POLICIES, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="The CacheFlow router.")
    parser.add_argument("--config", type=Path, required=True)
    # The router has no authentication, so by default only this computer can reach it.
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--policy", choices=POLICIES, help="instead of the config's")
    parser.add_argument(
        "--new-text-cost",
        type=float,
        default=1,
        help="for tests: 0.5 makes cache_load think new text is read twice as fast",
    )
    parser.add_argument(
        "--reading-weight", type=float, help="for cache_load, instead of the config's"
    )
    args = parser.parse_args()
    if args.new_text_cost <= 0:
        parser.error("--new-text-cost must be above 0")
    config = load_config(args.config)
    if args.policy:
        config = replace(config, policy=args.policy)
    reading_time = config.reading_time.with_new_text_cost(args.new_text_cost)
    config = replace(config, reading_time=reading_time)
    if args.reading_weight is not None:
        config = replace(config, reading_weight=args.reading_weight)
    policy = config.make_policy()
    registry = WorkerRegistry(
        config.workers,
        config.max_age_s,
        max_failed_readings=config.max_failed_readings,
        on_back=policy.forget,
    )
    client = make_client(config)
    # A reading that takes longer than max_age_s would be too old on arrival.
    poller = LoadPoller(registry, client, config.poll_every_s, config.max_age_s)
    app = create_app(registry, policy, client, poller, config.policy)
    uvicorn.run(app, host=args.host, port=config.port, log_level="warning")


if __name__ == "__main__":
    main()
