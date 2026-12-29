# CacheFlow — Architecture

**Status:** design, nothing implemented yet · **Version:** 0.1.0 · **Language:** Python

## 1. What CacheFlow is

CacheFlow sits between applications and several GPU servers running the same LLM (vLLM). For each request it picks the server that will answer fastest, taking into account:

- **Cache:** which server has already processed the beginning of this prompt (its KV cache), so it can skip that work
- **Load:** how busy each server is right now

It does not train models and does not cache full answers. Cache-aware routing already exists (SGLang router, llm-d, NVIDIA Dynamo, the Preble paper). The goal is to build one, understand it deeply, and measure honestly how much it helps.

## 2. System diagram

```mermaid
flowchart LR
    C[Client / load generator] --> R[Router API<br/>FastAPI, streaming]
    R --> P[Routing policy]
    P --> T[Prefix tree<br/>which worker saw which prefix]
    P --> W[Worker registry<br/>health + load]
    R --> G1[Worker 1<br/>vLLM or mock]
    R --> G2[Worker 2]
    R --> G3[Worker N]
    G1 & G2 & G3 -. /metrics .-> W
    R --> M[Router metrics<br/>Prometheus]
    M --> D[Grafana dashboard]
```

Each worker keeps its own KV cache on its GPU. The router never holds GPU memory; it only keeps a guess (the prefix tree) of what each worker probably has cached.

## 3. Components

| Component | File | Job |
|---|---|---|
| Router API | `router/app.py` | OpenAI-compatible endpoint, validates requests, streams responses back |
| Routing policies | `policies/` | Pick a worker. All share one interface |
| Prefix tree | `prefix_tree.py` | Maps token prefixes to the workers that probably have them cached; forgets old entries |
| Worker registry | `registry.py` | Worker list, health checks, live load from each worker's `/metrics` |
| Mock worker | `mock_worker/server.py` | Fake GPU server for free local development (see section 6) |
| Load generator | `benchmarks/` | Replays the same traffic against every policy and saves raw results |
| Metrics | `metrics.py` | Router-side Prometheus metrics |

## 4. Request flow

1. Request arrives. Validate it and tokenize the prompt with the model's tokenizer.
2. Get the healthy workers serving that model.
3. For each worker: look up the cached prefix length in the prefix tree and read its current load.
4. The active policy picks a worker. Increase that worker's in-flight count.
5. Insert the prompt's prefix into the tree for that worker, before forwarding, so that a similar request right behind it goes to the same worker.
6. Forward the request and stream tokens back as they arrive. Record TTFT when the first token comes through.
7. On finish, error, timeout or client disconnect, always decrease the in-flight count and record metrics.

If no worker is healthy, return HTTP 503. Retry once, on another worker, only if the connection failed and nothing has been sent to the client yet; never after a timeout. The worker's status line is held back until its first token, because after that a retry is no longer possible.

## 5. Routing policies (built in this order)

| Policy | How it chooses | Known weakness |
|---|---|---|
| Round-robin | Next worker in turn | Ignores cache and load |
| Least load | Fewest in-flight requests or queued tokens | Ignores cache |
| Prefix hash | Hash of the first N tokens → always the same worker | Popular prefixes overload one worker |
| Cache-only | Worker with the longest cached prefix | Creates hotspots |
| **Cache + load (CacheFlow)** | Lowest estimated TTFT (below) | Needs calibration |

Estimated TTFT for worker *i*:

```
uncached_i     = input_tokens - cached_prefix_i
est_ttft_i     = queue_wait_i + uncached_i * prefill_time_per_token
```

`prefill_time_per_token` and `queue_wait_i` start as constants measured in Week 1 and are refined later from real observations. This formula is a starting heuristic, not a proven optimum.

## 6. Mock worker (the fake GPU)

Lets Weeks 2–4 run on a laptop for free. It must behave like vLLM where the router can see it:

- Same request and streaming response format as vLLM's OpenAI-compatible server
- Keeps its own prefix cache with a capacity limit (in tokens) and LRU eviction
- Delay = queue wait + uncached tokens × prefill cost + output tokens × decode cost
- A concurrency limit, so overload produces queueing
- A `/metrics` endpoint shaped like vLLM's. Copy the real metric names from a real vLLM `/metrics` output in Week 1; do not guess them
- All timing constants come from Week 1 measurements and live in a config file

## 7. Prefix tree design

- Keys are **token IDs, never raw text**, grouped in fixed-size blocks (match vLLM's block size; check the docs).
- Each node stores which workers have that prefix. How recently each worker used it is also tracked, for forgetting.
- Lookup returns, for each worker, how many tokens of the request's prefix match.
- **Forgetting:** cap the tree per worker, least recently used first (LRU). No time limit: workers do not forget because time has passed. The tree is a guess; a wrong guess only costs speed, never correctness.
- When a worker restarts, clear all of its entries.

## 8. Repository layout

```text
CacheFlow/
  README.md
  AGENTS.md
  pyproject.toml
  configs/              # local.toml, docker.toml, gpu.toml, mock worker timings
  src/cacheflow/
    router/app.py
    policies/           # base.py, round_robin.py, least_load.py, prefix_hash.py, cache_load.py
    prefix_tree.py
    registry.py
    metrics.py
    mock_worker/server.py
  benchmarks/           # workloads.py, loadgen.py, run.py, plot.py
  experiments/week1/    # vLLM TTFT measurement script + notes
  results/
    simulated/          # mock worker results
    measured/           # real GPU results
  compose.yaml          # the whole demo with one command
  Dockerfile            # one image for the router and the mock workers
  deploy/               # prometheus.yml, grafana/
  tests/
  docs/                 # architecture.md, tools.md, research_notes.md
```

Create files only when the week that needs them starts.

## 9. Roadmap

| Week | Build | Done when |
|---|---|---|
| 1 | Learn the concepts. Run vLLM on 1 rented GPU with prefix caching; measure TTFT for repeated long prompts with caching on and off. Build the mock worker using those numbers. | CSV of real TTFT numbers, a chart, and a mock worker whose cached vs uncached timings roughly match it |
| 2 | Router with OpenAI-compatible API and streaming. Round-robin and least-load policies. Registry reading worker `/metrics`. Load generator with 3 workloads (shared system prompt, multi-turn chat, repeated documents). | Load test through the router against 4 mock workers produces baseline results in `results/simulated/` |
| 3 | Prefix tree with forgetting. Cache-only policy. Unit tests. | Tests pass. Cache-only has a higher cache hit rate than round-robin on the `documents` workload (simulated) |
| 4 | Cache + load policy. Health checks and failover. Prometheus metrics and Grafana dashboard. Docker Compose. | Killing one worker mid-test causes no failed requests after the first error; dashboard shows per-worker load and cache hits |
| 5 | Real benchmarks on 2–4 rented GPUs, every test planned in advance. All policies × all workloads × rising user counts. Required: compare with the SGLang router. Goal, chosen in advance: lower p99 TTFT than SGLang on `documents`. | Raw results in `results/measured/`, at least 3 runs per setup |
| 6 | Charts, README, architecture diagram, demo video, write-up including what didn't work. Optional Kubernetes. | Someone can clone the repo and run the local demo with one command |

## 10. How to benchmark fairly

- Same model, tokenizer, hardware, traffic trace and random seed for every policy.
- Warm up before measuring; also report cold-start runs separately.
- Report median and p99 TTFT, throughput (tokens/sec), cache hit rate, error rate and the router's own added latency.
- Repeat each run at least 3 times and show the spread.
- Show where CacheFlow is worse too (for example, unique prompts with no shared prefixes).
- SGLang comparison: same vLLM servers and traffic for both, and tune both. Choose the settings before the final runs. Report every workload and metric, including where SGLang wins. Check first that its router works with our vLLM version.

## 11. Reliability and security basics

Timeouts on every upstream call, always release in-flight counts, bounded queues, health checks. Never log raw prompts. Never share cache routing between different tenants' private prompts. Keep the router private (no public unauthenticated endpoint).

## 12. Open decisions

- Model to use (small, 1–3B, with an open license)
- GPU provider and budget for Weeks 1 and 5
- vLLM block size and exact metric names (check in Week 1)
