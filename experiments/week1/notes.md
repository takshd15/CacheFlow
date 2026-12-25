# Week 1 notes: what prefix caching saves

**Question:** how much does vLLM's prefix cache cut time to first token (TTFT)?

**Answer, for this setup:** with half of a 16,384-token prompt cached, median TTFT fell from 1,235 to 741 ms. With all but the last 64 tokens cached, it fell from 1,232 to 40 ms.

![Measured TTFT, caching on vs off](ttft_measured.png)

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen3-1.7B`, bfloat16 |
| GPU | one RTX A5000 (24 GB), rented on Vast.ai, on-demand |
| Driver / CUDA | 595.91.07 / 13.2 |
| vLLM | 0.35.0, installed with `uv pip install vllm==0.35.0` on Python 3.12 |
| Cache | 64-token blocks, 165,888 tokens in total (166,912 with caching off) |
| Date, commit | 2026-12-25, `55c0b05` |
| Seed, runs | 42, 5 runs per setting, 3 warm-up pairs thrown away |

The script ran on the GPU machine, so network delay is not in the numbers.

```bash
# Server. Second round: --no-enable-prefix-caching
VLLM_NO_USAGE_STATS=1 vllm serve Qwen/Qwen3-1.7B --host 127.0.0.1 --port 8000 \
    --max-model-len 20480 --enable-prompt-tokens-details --enable-prefix-caching
# Measurement. Second round: --caching off, ..._off.csv
uv run python experiments/week1/measure_ttft.py --caching on \
    --gpu "RTX A5000" --out results/measured/week1_ttft_caching_on.csv
# Chart
uv run python experiments/week1/plot_ttft.py \
    --on results/measured/week1_ttft_caching_on.csv \
    --off results/measured/week1_ttft_caching_off.csv \
    --out experiments/week1/ttft_measured.png
```

## Measured results

Median TTFT in ms, caching off → on:

| Prompt tokens | Nothing shared | Half shared | All but the last 64 shared |
|---|---|---|---|
| 512 | 30.3 → 31.7 | 30.0 → 22.9 | 30.9 → 16.7 |
| 2,048 | 103.1 → 100.8 | 101.3 → 56.6 | 101.3 → 19.4 |
| 8,192 | 492.7 → 485.2 | 491.9 → 276.9 | 491.4 → 28.7 |
| 16,384 | 1,240.5 → 1,208.7 | 1,234.8 → 740.8 | 1,232.1 → 40.3 |

- **Caching half the prompt saves less than half the time.** The second half of a prompt costs more than the first.
- **The cost per uncached token is not constant.** 8,192 uncached tokens took 485 ms on their own, but 741 ms after 8,192 cached ones.
- **A full cache hit is not free.** With 64 tokens left to compute, TTFT still grew from 17 ms (512 tokens) to 40 ms (16,384 tokens).
- **2,048-token prompts that arrive together are handled one after another,** about 94 ms apart. In a burst of 16, the last reply started after about 1.56 s.
- **Decoding** took about 6.7 ms per token for a single request.

## From measurements to mock timings

`configs/mock_worker.toml` is the output of `mock_timings.py derive`. A test fails if the file and the CSVs stop agreeing. With *n* prompt tokens, of which *c* are cached:

```
GPU step = fixed + per_prompt·n + per_uncached·(n − c) + squared·(n² − c²)
TTFT     = wait for earlier GPU steps + GPU step + request overhead
```

| Value | How it was found |
|---|---|
| The four GPU step values | One least-squares fit to the 24 median TTFTs (4 lengths × 3 shares × caching on/off), using relative error |
| `request_overhead_ms` | Median TTFT of a single 2,048-token request, minus the median gap between replies in a burst. Taken out of the fit's fixed cost |
| `decode_ms_per_token` | Median of (total − TTFT) / 127 over the 128-token replies |
| `block_size`, `cache_capacity_tokens` | `vllm:cache_config_info` in the saved `/metrics` output |
| `max_running_requests` | vLLM 0.35.0 default for this GPU size, from its source. Not measured |

**Why not the simpler formula?** `docs/architecture.md` uses a constant cost per uncached token. Fitted to the same 24 medians, that is off by up to 61% (23% on average). The formula above is off by up to 8% (3% on average). The scoring formula has the same choice to make: stay simple and accept the error, or add a term for prompt length.

## How close is the mock?

**Simulated, not evidence of speed.** The same `measure_ttft.py` was run against two mock workers on a laptop (CSVs in `results/simulated/`), then compared with `mock_timings.py compare`:

| Setting | Difference from the measured median |
|---|---|
| Single requests that really take over 100 ms | −3% to +10% |
| Single requests that really take under 60 ms | +15% to +31%, which is 4 to 12 ms too slow |
| Last reply in a burst of 2 to 16 | −3% to +1% |
| First reply in a burst of 8 and 16 | +16% and +24% |
| Decode per token | under 1% |

Cached and uncached prompts keep the right order and roughly the right ratio: the best case at 16,384 tokens is 1,243 → 53 ms in the mock, against 1,232 → 40 ms measured. Fast replies come out slow because sending and reading the request takes real time on the laptop, which had other programs running.

## What the mock leaves out

- **Short prompts that arrive together.** The mock always handles one prompt at a time. Only bursts of 2,048 tokens were measured, and that is also vLLM's default token limit per step here, so vLLM may handle several short prompts at once.
- **Prefill and decode slowing each other down.** This was not measured. In the mock they do not affect each other.
- **Replies in the cache.** The mock caches prompts only, so a chat's next turn does not get a hit on the previous reply.
- **A full cache holding up requests.** The mock evicts old blocks but never makes a request wait for cache space.
- **Text prompts and chat.** The mock takes token IDs on `/v1/completions` only. It has no tokenizer.

## What went wrong

- vLLM was first installed on the laptop, which has no NVIDIA GPU, instead of on the rented machine.
- The first mock run was 8 to 26 ms too slow on every short request. The mock added its own processing time on top of the simulated delay. It now counts from the moment a request arrives.

## What surprised me

_To be written by Taksh._
