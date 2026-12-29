# Week 4: cache + load, and surviving a dead worker

**Status:** started · **Owner:** Taksh · **Roadmap:** `docs/architecture.md`, section 9

## Goal

1. The CacheFlow policy: go where the text is cached, unless waiting there takes longer than reading it again somewhere else.
2. A worker can die in the middle of a test without the users noticing much.
3. One command starts everything, with a live dashboard.

Everything measured this week is **simulated**.

## Why load matters: one example

A question arrives about a document that only w2 has read. Reading it takes 500 ms, or 40 ms if cached.

| | Wait in the queue | Read | Total |
|---|---|---|---|
| w2 is quiet | 0 ms | 40 ms | **40 ms**, so choose w2 |
| w2 is busy | 900 ms | 40 ms | 940 ms |
| w3 is free | 0 ms | 500 ms | **500 ms**, so now choose w3 |

After that w3 has the document too, so there are two workers for the popular text.

## Which traffic shows it

On the Week 3 traffic cache-only never overloads a worker, not even at 75 `documents` requests per second. It breaks when nearly everybody sends the same text. **Estimates, not test results:** calculated with the mock's timing numbers, without running any servers. Median of seeds 42, 43 and 44.

| New workload | Rate | Mean TTFT: round-robin | Least load | Cache-only | Busiest worker, cache-only |
|---|---|---|---|---|---|
| `one_app`: everybody has the same system prompt | 80/s | 21 ms | 22 ms | **4,282 ms** | gets 100% of the requests |
| `viral`: 80% of the questions are about one document | 50/s | 98 ms | 83 ms | **1,794 ms** | gets 80% |

Cache-only wins on `documents` and `chat`, and loses badly here. A good policy has to do well on all four.

## Before you start

- [ ] Week 3 is on `main`, with `notes.md` for Weeks 2 and 3.

## Decide first (Taksh; write the answer here)

- [x] **How long is the queue on a worker?** The router adds up the estimated reading time of its own requests that have not produced a first token yet. That is always up to date. `/metrics` is up to a second old, and counts requests, not work.
- [x] **How long does reading take?** The curve fitted to the Week 1 GPU measurements, because one constant per token did not fit (485 ms against 741 ms for the same 8,192 uncached tokens). Warning: the mock uses the same curve, so the policy gets perfect estimates here. Ticket 4.3 tests it with wrong ones.
- [x] **When is a worker dead, and when is it back?** Dead after one failed connection or 3 failed `/metrics` reads in a row; back after one good read. Its part of the tree is cleared, because a restarted worker has an empty cache.
- [x] **Try again on another worker?** Yes, once, and only if the client has not received anything yet. Not after a timeout: the first worker may still be busy with it.
- [x] **New dependency** `prometheus-client`, plus the Docker images of Prometheus and Grafana. The router's small `/metrics` page now is written by hand, but histograms by hand are easy to get wrong.

## Tickets (one branch each, in this order)

### 4.1 Traffic that overloads one worker (agent)

- Add `one_app` and `viral` to `benchmarks/workloads.py`, and let `baseline.py` take a rate in requests per second.
- One run per policy, to check the estimates above and that the laptop can send this fast.

**Done when:** cache-only is clearly slower than round-robin on both, in a real run with the mock workers. If not, stop and rethink before writing the policy.

### 4.2 Cache + load policy (agent, at Taksh's request; Taksh explains it back)

- The policy keeps the estimated work waiting on each worker itself, because only it knows how much was cached when it picked. The router tells it when the first token arrives, and on error, timeout and disconnect.
- The formula, in `src/cacheflow/policies/cache_load.py`: for each worker, estimated wait + estimated reading time; lowest wins. Ties as in Week 3.
- The constants are in the config, not in the code.

Tests: a quiet worker with the text wins; a busy one loses to a free one once waiting costs more than reading; without any cached text it picks the shortest wait; an empty list raises `NoWorkersError`; the count of waiting work returns to 0 after every kind of ending.

**Done when:** these pass, and Taksh can work out one decision by hand.

### 4.3 Measure (agent)

- 60 runs, about 45 minutes: 4 policies, 3 seeds; `documents` 10.2/s, `chat` 62/s, `unique` 35/s, `one_app` 80/s, `viral` 50/s.
- 12 more runs with **wrong** estimates (the cost of reading new text 50% too low and 50% too high), on `documents` and `viral`. On a real GPU the estimates will be wrong too. Changed before the runs: making *all* estimates wrong by the same factor would test nothing, because every score changes by that factor and the same worker still wins.
- Taksh writes down what they expect **before** the runs.

**Done when:** results, chart and notes are in the repo, better or worse. What we hope for, chosen in advance: mean TTFT at most 10% above the best other policy on every workload.

### 4.4 Health checks and failover (agent)

- Dead workers are not in the list that policies choose from. With no worker left: HTTP 503.
- Retry as decided above.
- Test with a real process: stop one of 4 mock workers in the middle of a run, start it again later.

**Done when:** new requests stop going to the dead worker, requests that had not started are answered by another one, and the restarted worker gets traffic again. Replies that were already streaming do break; count and report them.

### 4.5 Dashboard and one-command start (agent)

- Router metrics: requests and errors per worker, TTFT, requests in flight, expected cache hits, dead or alive.
- `docker compose up` starts 4 mock workers, the router, Prometheus and Grafana. All ports only on this computer (`127.0.0.1`).
- Dashboard: load, cache hits and TTFT per worker.

**Done when:** it works from a fresh clone, and the dashboard shows a worker dying and coming back.

## If time runs short

4.1 to 4.4 come first. 4.5 can move to Week 6, next to the demo video.

## Out of scope (ask first)

- Renting GPUs and the SGLang comparison: Week 5.
- Copying popular text to more workers in advance. The policy does it by itself when a queue gets long.
- More than one router: each would only see its own requests.

## Known limits

- The router does not know about work it did not send, and only guesses how long reading takes.
- The mock reads one prompt at a time. vLLM can mix several prompts and running answers, so real queues behave differently.
- A restarted worker can stay without requests. On `one_app` it got none in the last 10 seconds of all 3 simulated runs (`results/simulated/week4_failover/`): its cache is empty and the others have the text, so by the formula they are always faster while their queues are short. On `unique` it got its share again. Decided: leave it like this. It joins in once the queues of the others get long.

## Done when

- [ ] All tickets are on `main` with green checks (4.5 may move).
- [ ] The policy is compared with the other three on all five workloads, also with wrong estimates.
- [ ] Stopping a worker during a test does what 4.4 describes.
- [ ] Taksh can explain, without notes: the formula, why cache-only breaks on `one_app`, and when a retry is not safe.
