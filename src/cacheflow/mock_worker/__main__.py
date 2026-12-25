"""Start one mock worker: uv run python -m cacheflow.mock_worker --port 8001"""

import argparse
from pathlib import Path

import uvicorn

from cacheflow.mock_worker.engine import MockEngine, load_config
from cacheflow.mock_worker.server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="A fake vLLM server (simulated).")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--config", type=Path, default=Path("configs/mock_worker.toml"))
    parser.add_argument(
        "--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    config = load_config(args.config, args.enable_prefix_caching)
    app = create_app(MockEngine(config))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
