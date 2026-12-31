# Week 5: real GPUs, and a comparison with another router

**Status:** 5.1 and 5.2 built, 5.3: planned for 2 GPUs, Taksh checks it and writes the prediction · **Owner:** Taksh · **Roadmap:** `docs/architecture.md`, section 9

## Goal

Find out on real GPUs if cache + load is better than the simpler policies, and how it compares with an existing cache-aware router. Everything that can be tested for free is done before renting.

## Decide first (Taksh; write the answer here)

- [x] **Which router do we compare with?** `vllm-router`, the vLLM project's fork of SGLang's router. SGLang's own did not work with our setup (5.1). In the write-up, call it "the vLLM project's router", not "SGLang".
- [x] **The main goal.** Lower p99 TTFT on `documents`. Second: mean TTFT. With 2 GPUs that is `documents_24` at 20/s and 40/s. At 10/s and below p99 cannot be won: over 1% of the requests are the first about their document, so p99 is the time to read a new document with any router.
- [x] **GPU provider and budget.** One machine with 2x RTX A5000 (first planned: 4), on RunPod or Vast.ai, whichever has it. Hard limit **$15**.
- [x] **How do we reach the rates?** 2 GPUs instead of 4, so that half the requests give the same pressure (5.3a).

## Tickets

### 5.1 Which router can we compare with? (done)

Tested on 2026-12-31 with 4 mock workers, on Linux in Docker, with our own requests: `/v1/completions`, token IDs, streaming.

| Package | Result |
|---|---|
| `sgl-router` 0.1.0, SGLang's current router | **Does not work.** It asks workers for their model name at `/server_info` and `/model_info`, gets 404, and then answers every request with 503 |
| `sglang-router` 0.3.2, its archived predecessor | **Does not work.** Answers 422: `prompt` must be text, not token IDs |
| `vllm-router` 0.1.18.1 | **Works.** 36 of 36 repeated prompts went back to the worker that had them, and cached-token counts come through |

- The [`vllm-router` README](https://github.com/vllm-project/router) calls it a fork of SGLang Model Gateway with changes for vLLM.
- The mock has no `/server_info`. vLLM 0.35.0 has one among its development endpoints. Not checked: whether its answer is enough for `sgl-router`. Try it once in the pilot.
- `vllm-router` does not say which worker answered. The benchmark takes the split from the workers' own `/metrics`.
- Its settings to tune: `--cache-threshold`, `--balance-abs-threshold`, `--balance-rel-threshold`. The defaults of the installed version (0.3, 64, 1.5) differ from its online docs (0.5, 32, 1.1), so always write them out.

### 5.2 Benchmark script for real workers (built)

- `baseline.py --external` uses workers that already run, and clears their caches before every run. If a cache cannot be cleared, it stops.
- The policy `vllm_router` starts the other router. Its command is saved with the results, and its version, which you have to give (`--vllm-router-version`).
- The workers say themselves if they are mocks. So results cannot be labelled "measured" by accident, or saved in the wrong folder.
- Another policy goes first in every run. `--seeds` allows tuning on other traffic than the final runs. `--output-tokens` allows longer replies.

On the GPU machine, for example:

```bash
# One per GPU, ports 8001 and 8002. VLLM_SERVER_DEV_MODE=1 should allow clearing the
# cache (not checked yet on a real server).
CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 VLLM_NO_USAGE_STATS=1 \
    vllm serve Qwen/Qwen3-1.7B --host 127.0.0.1 --port 8001 \
    --max-model-len 20480 --enable-prompt-tokens-details --enable-prefix-caching
# In an environment of its own, not in this project's dependencies:
uv tool install vllm-router==0.1.18.1
uv run python benchmarks/baseline.py --external --config configs/gpu.toml \
    --gpu "2x RTX A5000" \
    --policies round_robin least_load cache_only cache_load vllm_router \
    --vllm-router-version 0.1.18.1 \
    --workloads documents_24 --rate 5 20 40 --out results/measured/week5
```

### 5.3 The written plan (draft: Taksh decides, before renting)

**What we compare:** `round_robin`, `least_load`, `cache_only`, `cache_load` and `vllm_router`, on the same servers and the same traffic.

**Rates in requests per second, for 2 GPUs.** Heavy is at most about two thirds of what our router can do on the laptop (5.3a).

| Workload | Light | Busy | Heavy | GPUs busy with cache + load |
|---|---|---|---|---|
| `documents_24` | 5 | 20 | 40 | 11%, 26%, 51% |
| `viral` | 20 | 30 | 40 | 28%, 39%, 51% |
| `chat` | 30 | 55 | 80 | 29%, 57%, 84% |
| `one_app` | 30 | 55 | 80 | 21%, 39%, 57% |
| `shared_prefix` | 30 | 55 | 80 | 21%, 39%, 57% |
| `unique` | 9 | 15 | 19 | 40%, 67%, 86% |

`documents_24` is `documents` with 24 texts instead of 40: again more than one cache holds, but less than all of them together. It is a different workload, so do not compare it with the results of Weeks 2 to 4.

**Estimates, not test results:** our real policies and the mock's timing formula, calculated without servers, and without the time the routers themselves need. Real vLLM can read several prompts at once, so the pilot may change the rates. They are fixed before tuning starts.

TTFT in ms at the heavy rate, mean / p99, median of seeds 42, 43 and 44. "Rival's rule" is what `vllm-router --help` describes, with its defaults, written by us. It is not its real code.

| | Round-robin | Cache-only | Cache + load, weight 1 | Weight 2 | Rival's rule |
|---|---|---|---|---|---|
| `documents_24` 40/s | 14,563 / 22,118 | 48 / 112 | 43 / 101 | 46 / 121 | 48 / 123 |
| `viral` 40/s | 645 / 2,553 | 101 / 335 | 39 / 78 | 39 / 83 | 101 / 335 |
| `chat` 80/s | 2,922 / 4,508 | 52 / 152 | 66 / 196 | 50 / 145 | 50 / 154 |
| `one_app` 80/s | 25 / 48 | 4,282 / 6,416 | 25 / 48 | 25 / 48 | 707 / 888 |
| `shared_prefix` 80/s | 25 / 48 | 32 / 99 | 27 / 60 | 32 / 96 | 31 / 86 |
| `unique` 19/s | 212 / 492 | 212 / 492 | 212 / 492 | 212 / 492 | 220 / 511 |

**The main goal is a close call.** On `documents_24` the estimates are about 20 ms apart, and one of our three seeds had a p99 of 709 ms. Our router is also slower than the other one, and needs about 15 ms of CPU time for such a request. "No clear difference" is a likely result. The large differences are on `viral` and `one_app`.

**Taksh's prediction, written before the pilot:** where does cache + load win, where does it lose, and against `vllm_router`? _To be written by Taksh._

**When may we say "better"?** Chosen in advance:

- **Main goal:** lower p99 TTFT than `vllm_router` on `documents_24`, at both 20/s and 40/s, with every one of the 3 seeds. If only some seeds are lower, we say "no clear difference".
- **Second goal:** mean TTFT at most 10% above the best other policy, on every workload and rate. By the estimates, weight 1 fails this on heavy `chat` and weight 2 on `shared_prefix`.
- All results are reported, whatever they show.

**Which runs count?**

- Length 45 s, the first 15 s are warm-up. Seeds 42, 43 and 44.
- A run with requests sent more than 50 ms late does not count. Repeat it once; if it happens again, lower the rate for all policies.
- Failed requests are not a reason to repeat: they are a result. The router gives up after 120 s of silence, so overloaded policies will have some.

**Order**

| Step | What | Hours |
|---|---|---|
| Set up | Install, download the model, start the servers | 1 |
| 5.4 Pilot | The checks below | 1.5 |
| 5.5 Tuning | 8 settings per router, on `documents_24` 40/s, `one_app` 80/s and `chat` 80/s, seeds 7 and 8 | 2 |
| 5.6 Final runs | 270 runs of about 55 s | 4.2 |
| 5.6 Longer replies | `documents_24` 20/s and `chat` 30/s with 128 tokens; `round_robin`, `cache_load`, `vllm_router`; 3 seeds | 0.4 |
| **Total** | about 9 hours x 2 GPUs = **18 GPU-hours** | **9** |

**Budget:** at $0.27 per A5000 per hour, seen on 2026-12-31 on price-comparison sites, that is about $5. Check the provider's own page first. The hard limit stays $15. If it is reached, stop, also if not everything is done. So the order is `documents_24`, `chat`, `viral`, `one_app`, `unique`, `shared_prefix`.

### 5.3a Found before renting (2026-12-31)

**1. Our own programs were too slow for the first plan,** which had 4 GPUs and up to 240 requests per second. CPU time per request, simulated workers, Linux in Docker on the laptop, seed 7, 12 s per row, one run:

| Traffic | Load generator | Router, cache + load | Most that one core can do |
|---|---|---|---|
| `chat` 50/s | 8.1 ms | 9.0 ms | about 110/s |
| `one_app` 50/s | 8.3 ms | 8.8 ms | about 110/s |
| `documents` 20/s | 12.3 ms | 14.6 ms | about 70/s |

- Both are a single Python process, so more cores do not help. A rented CPU can be faster or slower. Requests start to wait well before the maximum.
- A run of `chat` at 120/s on the laptop sent requests 20 s late, so it does not count.
- **Done: requests are now sent with `aiohttp`** (new dependency, agreed by Taksh), under `httpx` in `src/cacheflow/http_transport.py`. CPU ms per request on the laptop:

  | | Router: `chat` | `documents` | Load generator: `chat` | `documents` |
  |---|---|---|---|---|
  | Before (mean of 3 runs) | 9.8 | 19.6 | 9.9 | 17.6 |
  | With `aiohttp` (mean of 2 runs) | 7.9 | 14.6 | 6.0 | 9.1 |

- So the router can do at most about 125/s on `chat` and 70/s on `documents`. The first plan was still out of reach, so it is now 2 GPUs.
- Not done: `uvloop` and `httptools` (two more dependencies) save roughly another 15 to 20% in the router.
- `vllm-router` is written in Rust. Near our maximum we would compare Python with Rust, not one policy with another.

**2. Why cache + load is weak on heavy `chat`.** It compares when *this* request would be answered, but not what moving it costs the others: the new worker has to read the whole conversation again, and everybody behind it waits for that. At 180/s it moves 23% of the requests, and the GPUs get more work than they can do.

The fix is one number: `score = waiting + weight x reading time`. Taksh asked the agent to write it: `reading_weight` in the config, or `--reading-weight`. It is still 1, which changes nothing. **Estimates, not test results,** for the first plan with 4 GPUs, mean TTFT in ms for seeds 7 and 8:

| | 1 | 1.5 | 2 | 3 |
|---|---|---|---|---|
| `chat` 180/s | 2378, 3286 | 99, 157 | 68, 78 | 59, 60 |
| `chat` 120/s | 42, 41 | 36, 35 | 35, 35 | 36, 35 |
| `viral` 130/s | 85, 192 | 57, 130 | 58, 113 | 58, 113 |
| `documents` 80/s | 38, 39 | 40, 41 | 46, 43 | 51, 44 |
| `shared_prefix` 240/s | 37, 35 | 41, 39 | 51, 39 | 68, 44 |
| `one_app` 240/s, `unique` 38/s | no change | | | |

So it is a trade: a higher weight saves `chat` and costs a little on `documents` and `shared_prefix`. The value is chosen in 5.5, on real GPUs. Taksh should be able to explain why a weight above 1 helps.

### 5.4 Pilot

Go on only if all of these are true. Otherwise stop the GPUs, fix it for free, and come back.

- [ ] Clearing the cache works, and cached-token counts come through.
- [ ] The cache size in `vllm:cache_config_info` is in `configs/gpu.toml`.
- [ ] `measure_ttft.py` gives the Week 1 medians within 10%. Otherwise fit the reading-time formula again.
- [ ] At the highest rates, requests go out less than 50 ms late, with every policy.
- [ ] `direct` against `round_robin` on `unique`: how much time does our router add? Report this next to every comparison with `vllm_router`: it is a difference between programs, not between policies.

### 5.5 Tuning

- Both routers get the same number of settings and runs, on seeds that the final runs do not use.
- `vllm_router`: `--cache-threshold`, `--balance-abs-threshold`, `--balance-rel-threshold`. Its defaults are one of the 8.
- `cache_load`: `--reading-weight` (1, 1.5, 2, 3) and the cost of new text. The current values are one of the 8.
- For each workload, divide the mean TTFT by the best one that router reached. The setting with the lowest average wins. Commit both before the final runs.

### 5.6 Final runs, 5.7 write-up

- Copy the raw files off the machine before stopping it, then stop it and check that billing has ended.
- Write-up: also where CacheFlow loses.

## Known limits

- Replies are 16 tokens, except in the small test with longer ones. How running replies slow down new prompts was never measured before.
- One model, one GPU type and made-up traffic: the results say nothing about others.
- The mock uses the same formula as cache + load. This week is the first real test of it.
