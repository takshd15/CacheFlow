# Week 1: measure real TTFT with and without prefix caching

**Status:** built, waiting for review · **Owner:** Taksh · **Roadmap:** `docs/architecture.md`, section 9

## Goal

Get real numbers for how much vLLM's prefix cache cuts time to first token (TTFT). Every timing constant in the mock worker (section 6) and the first version of the scoring formula (section 5) comes from these numbers, so nothing later is built on guesses.

## Where we are

- Measured on 2026-12-25. Results, setup and limits: `experiments/week1/notes.md`.
- The mock worker runs with timings taken from those results.
- Week 2 code has started: `registry.py`, round-robin and least-load policies.

## Decide first (write the answer here)

- [x] Model (small, 1–3B, open license): `Qwen/Qwen3-1.7B` (Apache-2.0, 40,960-token context)
- [x] GPU provider, GPU type and **budget limit** for this week: one RTX A5000 (24 GB), on-demand, **$5 hard limit**. Planned on RunPod, rented on Vast.ai.
- [x] vLLM version, and from its source: `v0.35.0`; `--enable-prefix-caching` / `--no-enable-prefix-caching`; block size 64 tokens by default, and only full blocks are reused. `--enable-prompt-tokens-details` reports cached tokens per request.

## Step 1: plan the test before renting anything

Write down, here, before the GPU starts:
- Prompt lengths (for example 4 lengths from short to long), the shared-prefix share, output length (keep it small: TTFT is about the prompt).
- Runs per setting (at least 3) and the warm-up runs that are thrown away.
- Caching on vs off: the same prompts, the same order, the same seed (42).

**The plan** (`experiments/week1/measure_ttft.py`), 5 runs per setting:

| Test | Prompt tokens | Shared prefix | Output tokens | At once | Requests per run |
|---|---|---|---|---|---|
| `ttft` | 512, 2,048, 8,192, 16,384 | 0, half, all but the last 64 | 1 | 1 | 12 |
| `decode` | 512 | 0 | 128 | 1 | 1 |
| `burst` | 2,048 | 0 | 1 | 1, 2, 4, 8, 16 | 31 |

- That is 220 recorded requests with caching on and 220 with it off.
- Before each `ttft` request, an unrecorded one with the same shared prefix fills the cache. It is also sent with caching off, so both sides do the same work.
- Three warm-up pairs are thrown away. The order is shuffled within each run.
- `decode` gives the decode cost per token, `burst` the queue model. Known limit: `burst` does not show how running decodes slow down a new prompt.
- Prompts are random token IDs, not text.

## Step 2: measure (one GPU, caching on and off)

- Start vLLM with prefix caching on, then off. Record the exact command lines.

  ```bash
  # Terminal 1, on the GPU machine. Second round: --no-enable-prefix-caching
  VLLM_NO_USAGE_STATS=1 vllm serve Qwen/Qwen3-1.7B --host 127.0.0.1 --port 8000 \
      --max-model-len 20480 --enable-prompt-tokens-details --enable-prefix-caching
  # Terminal 2, on the same machine. Second round: --caching off, ..._off.csv
  uv run python experiments/week1/measure_ttft.py --caching on \
      --gpu "RTX A5000" --out results/measured/week1_ttft_caching_on.csv
  ```

- Send the planned prompts; record TTFT per request with `time.monotonic()` (first streamed token).
- Save the raw output of the server's `/metrics` once (the script does this, next to the CSV). The mock worker copies these metric names (section 6: "do not guess them").
- Stop the GPU as soon as the runs are done.

## Step 3: write it down

- `results/measured/week1_ttft_caching_on.csv` and `..._off.csv`, one row per request: `prompt_tokens, cached_prefix_tokens, caching, run, ttft_ms` and a few more columns, plus a header comment with model, GPU, vLLM version, commit and date.
- `experiments/week1/notes.md`: setup, commands, what surprised you, what went wrong.
- A chart: TTFT against prompt length, caching on vs off, titled "measured".

## Out of scope (ask first)

- More than one GPU, any router code against the GPU, other engines (SGLang): Week 5.
- Anything that costs more than the budget written above.

## Done when

- [x] The CSV and the chart exist, with the setup written next to them.
- [x] `configs/` holds the mock timings (prefill cost per token, decode cost per token, queue model) taken from the CSV, with a note on how each was derived.
- [x] The mock worker, once built, gives cached vs uncached timings that roughly match the CSV (state how close). Single requests over 100 ms are within 10%; those under 60 ms are 4 to 12 ms too slow. Full table in the notes.
