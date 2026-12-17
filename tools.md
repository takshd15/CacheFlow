# CacheFlow — Tools and research reference

A reference to consult when a week needs it, not a list to install up front. Links and APIs change: check the official docs and the installed version before relying on anything here.

## 1. Stack by week

| Week | Tools | Why |
|---|---|---|
| 1 | vLLM, a small open model (1–3B), Python `httpx`, `csv`, matplotlib | Measure real TTFT with and without prefix caching |
| 1–2 | FastAPI, Uvicorn, HTTPX (async), Pydantic | Mock worker and router, streaming responses |
| 2 | `transformers` tokenizer (same as the model) | Router must tokenize exactly like the worker |
| 2–4 | pytest, ruff, uv | Tests, linting, environment |
| 4 | `prometheus-client`, Prometheus, Grafana, Docker Compose | Metrics, dashboard, one-command local setup |
| 5 | Rented GPUs, vLLM, optionally SGLang | Real benchmarks |
| 6 (optional) | Kubernetes | Production-style deployment |

Not needed unless a real problem appears: Redis, Go/Rust, Ray, CUDA kernels, machine-learned routing.

Docs: [vLLM](https://docs.vllm.ai/) · [SGLang](https://docs.sglang.ai/) · [FastAPI](https://fastapi.tiangolo.com/) · [HTTPX](https://www.python-httpx.org/) · [uv](https://docs.astral.sh/uv/) · [pytest](https://docs.pytest.org/) · [Ruff](https://docs.astral.sh/ruff/) · [Prometheus](https://prometheus.io/docs/) · [Grafana](https://grafana.com/docs/) · [Docker](https://docs.docker.com/)

## 2. Papers (read in this order)

| # | Paper | Why it matters here |
|---|---|---|
| 1 | [Preble: Efficient Distributed Prompt Scheduling for LLM Serving](https://arxiv.org/abs/2407.00023) | Almost exactly this project: prefix-aware routing across GPUs. Read first |
| 2 | [SGLang (RadixAttention)](https://arxiv.org/abs/2312.07104) | The prefix tree idea, inside one server |
| 3 | [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180) | How vLLM stores the KV cache in blocks |
| 4 | [DistServe](https://arxiv.org/abs/2401.09670) | Why TTFT (prefill) and token speed (decode) behave differently |
| 5 | [Sarathi-Serve](https://arxiv.org/abs/2403.02310) | How long prefills slow down other requests |
| 6 | [Llumnix](https://arxiv.org/abs/2406.03243) | Load balancing across LLM instances |
| — | [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/) | Why p99 latency matters |

For each paper, write 5 lines in `docs/research_notes.md`: problem, idea, how they measured, results, what's different in CacheFlow.

## 3. Existing systems to study

| System | Look at |
|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | Automatic prefix caching, block size, `/metrics` names |
| [SGLang router](https://github.com/sgl-project/sglang) | Its cache-aware routing; a good comparison target in Week 5 |
| [llm-d](https://github.com/llm-d/llm-d) | Prefix-aware scoring on Kubernetes |
| [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) | KV-aware routing at large scale |
| [vLLM Production Stack](https://github.com/vllm-project/production-stack) | A simpler router to compare against |

Read how they score workers, then explain in your write-up how yours compares.

## 4. Algorithms

| Algorithm | Use it for | Watch out for |
|---|---|---|
| Round-robin | Baseline | Ignores everything |
| Least load | Baseline | In-flight count ≠ actual work; queued tokens is better |
| Power of two choices | Cheap load balancing: sample 2 workers, pick the less busy | Useful later with many workers |
| Consistent / rendezvous hashing | Prefix-hash baseline | Hot prefixes overload one worker |
| Radix (prefix) tree | Core of CacheFlow | Must forget old entries; keys are token blocks |
| LRU / TTL eviction | Forgetting in the tree and mock cache | Tune the time limit with experiments |
| EWMA (moving average) | Smoothing measured latency for the TTFT estimate | Too smooth reacts slowly to bursts |

## 5. Key concepts to understand

- **Prefill vs decode:** prefill processes the whole prompt at once (sets TTFT); decode generates one token at a time.
- **KV cache:** stored attention data for tokens already processed. Prefix caching reuses it when a new prompt starts the same way.
- **Prefix caching saves prefill time only.** It doesn't speed up generating the answer.
- **Rough KV size per token** = 2 × layers × KV heads × head dimension × bytes per value. Use the model's real config.
- **Metrics:** TTFT, TPOT (time per output token), throughput, p50/p99, cache hit rate.

## 6. Benchmarking checklist

- Workloads: shared system prompt, multi-turn chat, repeated documents (RAG-style), unique prompts (where CacheFlow should not help).
- Load levels: from light to overloaded.
- Same trace and seed for every policy; warm-up runs; 3+ repeats.
- Use an open-loop load generator (send requests on a schedule, not only when the previous one finishes) so overload shows up honestly.
- Save raw per-request data, not just averages.
- Tools: your own `benchmarks/loadgen.py` first; [GuideLLM](https://github.com/vllm-project/guidellm) or vLLM's benchmark scripts to cross-check.

## 7. Tests to have

- Policies: round-robin wraps around, empty worker list, ties broken the same way every time.
- Prefix tree: exact prefix match, no match, partial match, eviction, worker removal.
- Router: in-flight count always goes back down (success, error, timeout, client disconnect); dead worker gets no traffic.
- Mock worker: cached request is faster than uncached.

## 8. Learning resources (only as needed)

[Hugging Face LLM Course](https://huggingface.co/learn/llm-course/) · [Stanford CS336](https://stanford-cs336.github.io/) · [MIT 6.5840 Distributed Systems](https://pdos.csail.mit.edu/6.824/) · [Google SRE books](https://sre.google/books/)
