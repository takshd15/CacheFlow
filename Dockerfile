# One image for the router and the mock workers. compose.yaml says which one to start.
FROM ghcr.io/astral-sh/uv:0.13.16-python3.12-trixie-slim
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PATH="/app/.venv/bin:$PATH"

# The libraries first: they are only installed again when uv.lock changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md ./
COPY src src
COPY configs configs
RUN uv sync --locked --no-dev --compile-bytecode

RUN useradd --create-home cacheflow
USER cacheflow
