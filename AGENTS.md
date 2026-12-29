# AGENTS.md — CacheFlow

Instructions for AI coding agents working in this repository. Read this file, `docs/architecture.md` and the current tests before changing code. `docs/tools.md` is a reference to consult when needed, not a list of things to install.

## Project facts

| Key | Value |
|---|---|
| Name | CacheFlow |
| What it is | A cache-aware load balancer (router) for LLM inference servers |
| Version | 0.1.0 |
| Language | Python 3.12+ |
| Current week | 1 (see roadmap in `docs/architecture.md`) |
| Workers in simulation | 4 mock workers |
| Real engine | vLLM (one engine only until Week 5 is done) |
| Random seed | 42 |

## Who writes what

This is a learning and portfolio project. The human must be able to explain every core design decision in a job interview.

- **The human writes:** the prefix tree (`prefix_tree.py`), the routing policies (`policies/`), and the scoring formula.
- **The agent may write:** boilerplate, FastAPI wiring, the mock worker, the load generator, tests, Docker files, plotting scripts, docs.
- **For core files,** the agent explains concepts, reviews code, points out bugs and suggests tests. It does not write the implementation unless the human explicitly asks for it in that message.
- Explain new concepts simply, with a small example.

## Hard rules

1. **Never invent results.** No made-up benchmark numbers, speed-ups or percentages anywhere: code, README, comments or commit messages.
2. **Simulated and measured results stay separate.** Mock results go in `results/simulated/`, real GPU results go in `results/measured/`, and every chart title says which one it is.
3. **Never invent APIs.** Before using a vLLM, SGLang or other library feature (flags, metric names, endpoints), check the official docs or the installed version. If unsure, say so.
4. **Ask before:** spending money (renting GPUs, paid APIs), adding a new dependency, deploying anything publicly, or deleting files.
5. **No secrets in git.** No API keys, tokens or `.env` files. Do not log raw prompts.
6. **Small steps.** Make the smallest change that can be tested, run the tests, then report what changed, what passed and what is still unknown.

## Commands

```bash
uv sync                          # install dependencies
git config core.hooksPath .githooks   # once per clone: lint, format and tests before each commit
uv run pytest -q                 # run tests
uv run ruff check .              # lint
uv run python -m cacheflow.mock_worker --port 8001   # start one mock worker
uv run python -m cacheflow.router --config configs/local.toml
uv run python benchmarks/run.py --help   # send one workload to a running router
```

Only run commands whose files already exist. If a command fails because something is not built yet, say so rather than working around it.

## Code style

- Type hints everywhere; `ruff` must pass.
- Every routing policy implements the same interface (`choose(request, workers) -> worker`).
- Deterministic tests: fixed seeds, no real sleeps, no real network in unit tests.
- Use `time.monotonic()` for durations.
- Prefer the standard library. Add a dependency only when it clearly saves work.

## When you finish a task

Report in this order: what you changed (files), how you tested it, results (only real ones), open questions or blockers.
