# Week 2: router, load generator and first simulated baseline

**Status:** to do · **Owner:** Taksh · **Roadmap:** `docs/architecture.md`, section 9

## Goal

Send the same traffic through a real router to 4 mock workers, once with round-robin and once with least load, and save the results. This is the baseline that the cache-aware policies (Weeks 3 and 4) are compared with.

Everything measured this week is **simulated**. It shows that the code works, not that one policy is faster on real GPUs.

## Where we are

- Done: `registry.py` (in-flight counts), round-robin and least load, with tests.
- Done: Week 1 measurements and the mock worker (`src/cacheflow/mock_worker/`). Setup, accuracy and limits: `experiments/week1/notes.md`.
- Not built: router, load generator, reading `/metrics`.

## Before you start

- [ ] The Week 1 branch, which includes the mock worker, is merged.
- [ ] The scoring formula is chosen. Week 1 showed that one constant cost per uncached token does not fit: 8,192 uncached tokens took 485 ms alone, but 741 ms after 8,192 cached ones. Taksh writes the formula. It is needed for Week 4, not for this week's policies.
- [x] `configs/mock_worker.toml` holds the mock timings, with a note on how each was derived (`experiments/week1/mock_timings.py`).

## Decide first (write the answer here)

- [x] New dependencies: FastAPI and Uvicorn.
- [x] Prompt format: `/v1/completions` with token IDs only this week, as in Week 1. Text and chat prompts need the model's tokenizer (one more dependency), and no policy reads the tokens until Week 3.
- [x] What least load counts: the router's own in-flight requests, as now. That is always up to date, and all traffic goes through this router. `vllm:num_requests_waiting` would be as old as the last poll.
- [x] Read `/metrics` every second; ignore readings older than 3 seconds. Starting guesses, not measured.

## Tickets (one PR each, in this order)

### 2.1 Mock worker (built in Week 1, waiting for review)

- `uv run python -m cacheflow.mock_worker --port 8001` starts one.
- Streams in vLLM's format, keeps its own prefix cache, queues prompts, and uses vLLM's names in `/metrics`.
- How close it is to the real GPU is in `experiments/week1/notes.md`. In short: requests over 100 ms are within 10%, and those under 60 ms are 4 to 12 ms too slow.

**Done when:** it is reviewed and merged with the Week 1 branch.

### 2.2 Router (built, waiting for review)

- `uv run python -m cacheflow.router --config configs/local.toml` starts it with 4 workers and one policy from the config.
- Passes the stream on as it arrives; it does not collect the whole answer first.
- The in-flight count goes back down after success, error, timeout and client disconnect.
- No worker available: HTTP 503. Every call to a worker has a timeout.
- Listens on 127.0.0.1 only, and never logs prompts.

**Done when:** tests cover each case above, and a streamed request works through the router to a mock worker.

### 2.3 Registry reads worker load (built, waiting for review)

- Polls each worker's `/metrics` in the background and keeps the last values with the time they were read.
- A slow or dead worker does not delay routing or the other polls.
- Marking workers unhealthy and failover are Week 4. This ticket only makes the numbers available.

**Done when:** tests cover a normal reading, a failed one and one that is too old. If the decision above changes least load, Taksh writes that change.

### 2.4 Load generator (built, waiting for review)

- Three workloads, seed 42: shared system prompt, multi-turn chat, repeated documents.
- One more as a control: unique prompts, where caching should not help.
- **Open loop:** requests go out on a schedule, even if earlier ones have not finished. Waiting for answers would hide overload.
- Saves one row per request: workload, policy, worker, send time, prompt tokens, cached tokens, TTFT, total time, error. No prompts.
- Also saves how late each request was sent. If that grows, this computer cannot keep up and the run does not count.
- The sizes are choices (`benchmarks/workloads.py`), not real traffic. The documents were sized to need more than one worker's cache but less than four, which is where cache-aware routing can help most. Say so next to the results.

**Done when:** tests show that the same seed gives the same requests at the same times, and that a slow server does not delay the next send.

### 2.5 Baseline run

**The plan** (`benchmarks/baseline.py`), written before running:

| Workload | Light (40%) | Busy (80%) | Overloaded (120%) |
|---|---|---|---|
| `shared_prefix` | 16/s | 33/s | 49/s |
| `chat` | 31/s | 62/s | 93/s |
| `documents` | 3.4/s | 6.8/s | 10/s |
| `unique` | 17.5/s | 35/s | 52.5/s |

- 100% is what 4 workers can prefill **without any cache hits**, calculated from `configs/mock_worker.toml`. With cache hits they can do more, so 120% need not be an overload for the first three workloads.
- Each run sends requests for 45 s. The first 15 s are warm-up, reported separately as cold start.
- 3 runs per setting, with seeds 42, 43 and 44. Both policies get the same traffic in each run. The mock has no randomness of its own, so repeating one seed would hide the spread.
- Workers and router are restarted before every run. The two policies run right after each other, so a slow moment on the computer is less likely to hit only one.
- Control: `unique` is also sent straight to the workers in turn, without the router. Round-robin makes the same choices, so the difference is the router's own added delay.
- A run does not count if requests were sent more than 50 ms late: then this computer could not keep up.
- 81 runs, a bit over an hour. Close other programs first.

- Round-robin and least load, every workload and rate, 3 runs each. Restart the workers between runs so each starts with an empty cache.
- Raw rows in `results/simulated/`, with a header: config, seed, commit, date.
- Summary: median and p99 TTFT, throughput, cache hit rate, error rate, and the router's own added delay (through the router compared with direct to a worker).

**Done when:** the results and a chart titled "simulated" are in the repo, with a few lines on what they show and where each policy is worse.

## Out of scope (ask first)

- Prefix tree and any cache-aware policy: Week 3 and 4.
- Health checks, failover, Prometheus and Grafana, Docker: Week 4.
- Renting a GPU: not needed this week.

## Known limits

- What the mock leaves out: `experiments/week1/notes.md`. It matters most for multi-turn chat, because replies do not enter its cache, and for short prompts that arrive together.
- If the router's scoring formula copies the mock's own delay formula, simulated results will flatter it. Only Week 5 can test the formula.
- Until health checks exist (Week 4), least load prefers a dead worker: its requests fail at once, so its in-flight count stays low and it gets even more of them.
- All 4 mock workers run on one computer. If the computer itself is overloaded, the timings are wrong: check CPU use during the runs.

## Done when

- [ ] All five tickets are merged with green checks.
- [ ] A load test through the router against 4 mock workers gives baseline results in `results/simulated/`.
- [ ] Taksh can explain, without notes: why the load generator is open loop, why the in-flight count is released in `finally`, and why these results prove nothing about real GPUs.
