"""Start the router: uv run python -m cacheflow.router --config configs/local.toml"""

import argparse
from pathlib import Path

import uvicorn

from cacheflow.registry import WorkerRegistry
from cacheflow.router.app import create_app, make_client
from cacheflow.router.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="The CacheFlow router.")
    parser.add_argument("--config", type=Path, required=True)
    config = load_config(parser.parse_args().config)
    app = create_app(
        WorkerRegistry(config.workers), config.make_policy(), make_client(config)
    )
    # Only reachable from this machine: the router has no authentication.
    uvicorn.run(app, host="127.0.0.1", port=config.port, log_level="warning")


if __name__ == "__main__":
    main()
