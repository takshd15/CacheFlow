"""Start the router: uv run python -m cacheflow.router --config configs/local.toml"""

import argparse
from pathlib import Path

import uvicorn

from cacheflow.load_poller import LoadPoller
from cacheflow.registry import WorkerRegistry
from cacheflow.router.app import create_app, make_client
from cacheflow.router.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="The CacheFlow router.")
    parser.add_argument("--config", type=Path, required=True)
    config = load_config(parser.parse_args().config)
    registry = WorkerRegistry(config.workers, config.max_age_s)
    client = make_client(config)
    # A reading that takes longer than max_age_s would be too old on arrival.
    poller = LoadPoller(registry, client, config.poll_every_s, config.max_age_s)
    policy = config.make_policy()
    app = create_app(registry, policy, client, poller, config.policy)
    # Only reachable from this machine: the router has no authentication.
    uvicorn.run(app, host="127.0.0.1", port=config.port, log_level="warning")


if __name__ == "__main__":
    main()
