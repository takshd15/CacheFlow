# Week 1: measure real TTFT with and without prefix caching

**Status:** to do · **Owner:** Taksh · **Roadmap:** `docs/architecture.md`, section 9

## Goal

Get real numbers for how much vLLM's prefix cache cuts time to first token (TTFT). Every timing constant in the mock worker (section 6) and the first version of the scoring formula (section 5) comes from these numbers, so nothing later is built on guesses.

## Where we are

- Week 2 code has started: `registry.py`, round-robin and least-load policies, 18 tests. That is fine, but the mock worker must wait for this week's numbers.
- No measurement yet. No numbers in this file until they are measured.

## Decide first (write the answer here)

- [ ] Model (small, 1–3B, open license): ...
- [ ] GPU provider, GPU type and **budget limit** for this week: ...
- [ ] vLLM version, and from its docs: the prefix-caching flag and the KV block size: ...

## Step 1: plan the test before renting anything

Write down, here, before the GPU starts:
- Prompt lengths (for example 4 lengths from short to long), the shared-prefix share, output length (keep it small: TTFT is about the prompt).
- Runs per setting (at least 3) and the warm-up runs that are thrown away.
- Caching on vs off: the same prompts, the same order, the same seed (42).

## Step 2: measure (one GPU, caching on and off)

- Start vLLM with prefix caching on, then off. Record the exact command lines.
- Send the planned prompts; record TTFT per request with `time.monotonic()` (first streamed token).
- Save the raw output of the server's `/metrics` once. The mock worker copies these metric names (section 6: "do not guess them").
- Stop the GPU as soon as the runs are done.

## Step 3: write it down

- `results/measured/week1_ttft.csv`, one row per request: `prompt_tokens, cached_prefix_tokens, caching, run, ttft_ms`, plus a header comment with model, GPU, vLLM version, commit and date.
- `experiments/week1/notes.md`: setup, commands, what surprised you, what went wrong.
- A chart: TTFT against prompt length, caching on vs off, titled "measured".

## Out of scope (ask first)

- More than one GPU, any router code against the GPU, other engines (SGLang): Week 5.
- Anything that costs more than the budget written above.

## Done when

- [ ] The CSV and the chart exist, with the setup written next to them.
- [ ] `configs/` holds the mock timings (prefill cost per token, decode cost per token, queue model) taken from the CSV, with a note on how each was derived.
- [ ] The mock worker, once built, gives cached vs uncached timings that roughly match the CSV (state how close).
