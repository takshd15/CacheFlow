# Week 3: prefix tree and cache-only routing

**Status:** to do · **Owner:** Taksh · **Roadmap:** `docs/architecture.md`, section 9

## Goal

The router remembers which worker has read which text, and sends a request to the worker that has already read most of it. This policy ignores load on purpose. Week 4 adds load.

Everything measured this week is **simulated**.

## The idea in one example

Blocks of 2 tokens here, 64 in reality. Worker w2 has read `[1 2 3 4]`, and w3 has read `[1 2 9 9]`:

```text
start
 └── [1 2]          w2, w3
      ├── [3 4]     w2
      └── [9 9]     w3
```

New prompt `[1 2 3 4 5 6]`: w2 has 4 tokens of it, w3 has 2, w0 and w1 have 0. Cache-only picks w2.

## How much there is to win

Highest possible hit rate: calculated from the Week 2 traffic, as if one worker with endless memory saw every request. After warm-up, median of seeds 42, 43 and 44.

| Workload | Round-robin (simulated) | Highest possible |
|---|---|---|
| `documents`, 3.4/s | 57% | 86% |
| `documents`, 6.8/s | 74% | 94% |
| `documents`, 10.2/s | 77% | 96% |
| `chat`, all loads | 33–35% | 74% |
| `shared_prefix`, all loads | 94% | 94% |
| `unique` | 0% | 0% |

- `shared_prefix` has nothing left to win, so the goal is now `documents` instead.
- p99 TTFT can hardly improve on `documents`: 2–12% of its requests are the first about their document, and those miss with any router. So look at the hit rate and the **mean** TTFT, and still report p99.

## Before you start

- [ ] `results/simulated/week2_baseline/notes.md` is written (left over from ticket 2.5).

## Decided by Taksh

- [x] **How is it stored?** A real tree: each block is a node that points to the blocks after it. Easier to picture and explain than a flat dictionary of hashes.
- [x] **How does it forget?** A size limit per worker, least recently used first, like vLLM. No time limit: a worker does not forget because time has passed.
- [x] **What counts as used?** Only being sent to that worker. Looking a prompt up does not refresh it: the other workers never saw the request.
- [x] **How big is the limit?** The same as the measured cache, 165,888 tokens. The real cache also holds the replies, which the tree does not see, so check this in Week 5.
- [x] **No worker knows the prompt, or several know equally much: who gets it?** The one with the fewest requests in flight, then the one with the fewest tokens in the tree, then the one picked longest ago. If ties always went to the first worker, w0 would get too many of the new documents. The last rule was added while building 3.3: once every worker is at its limit they all have the same number of tokens, and in a dry run with idle workers w0 then got 600 of 600 `unique` requests.
- [x] **When does the tree learn about a request?** Inside `choose`, right after picking. Two questions about a new document that arrive together then go to the same worker. The price: the tree is wrong if that request fails.

## Tickets (one branch each, in this order)

Taksh made the design decisions. At Taksh's request, the agent wrote the code for 3.1 to 3.3; Taksh reviews it and explains it back.

### 3.1 Prefix tree: remember and look up

- New file `src/cacheflow/prefix_tree.py`. Suggested methods: `insert(tokens, worker_id)` and `match(tokens)`, which returns the number of cached tokens per worker.
- The block size is a setting (64, as measured in Week 1). Only full blocks count.
- Like vLLM, never count the last token as cached: a prompt of exactly 128 tokens can match at most 64.

Tests to pass (block size 2):

| Tree has seen | Look up | Expected |
|---|---|---|
| nothing | `[1 2 3 4 5]` | no matches |
| w2: `[1 2 3 4]` | `[1 2 3 4 5]` | w2: 4 |
| w2: `[1 2 3 4]` | `[1 2 3 4]` | w2: 2 (last token) |
| w2: `[1 2 3 4]` | `[9 9 3 4 5]` | no matches: the start differs |
| w2: `[1 2 3 4]`, w3: `[1 2 9 9]` | `[1 2 3 4 5]` | w2: 4, w3: 2 |
| w2: `[1 2 3]` | `[1 2 3 4 5]` | w2: 2 (half blocks do not count) |

**Done when:** these pass, and Taksh can explain why the same block in a different place is a different node.

### 3.2 Prefix tree: forget

- A limit in tokens per worker, 165,888 as on the measured GPU. Over the limit, remove what that worker used least recently.
- Remove the end of a prompt before its start: without its start, the rest can never match.
- `clear(worker_id)` forgets everything about one worker. Week 4 calls it when a worker restarts.
- Nodes that no worker has are deleted, so memory use stays limited.

Tests: over the limit, the oldest goes; a prompt used again stays; one worker's limit does not affect another; the start of a prompt outlives its end; after `clear` on every worker, the tree is empty.

**Done when:** these pass, and after 100,000 random blocks the tree is still within its limit.

### 3.3 Cache-only policy

- New file `src/cacheflow/policies/cache_only.py`, same `choose` interface as the others.
- Picks the worker with the longest match. Ties: as decided above.
- Only picks from the workers it is given, even if the tree knows a better one.

Tests: longest match wins, even if that worker is busy; ties follow the rule; a worker missing from the list is never picked; an empty list raises `NoWorkersError`; the second question about a document goes to the same worker.

**Done when:** these pass.

### 3.4 Connect and measure (the agent may write this)

- `--policy cache_only` works. Block size and limit are in `configs/local.toml`.
- `baseline.py` can run chosen policies, workloads and loads; `summary.py` also shows the mean TTFT and how requests were split over the workers.
- Time `choose` with an 8,192-token prompt and a full tree. The router handles every request in one thread, so a slow `choose` delays them all.
- 54 runs, about 40 minutes: round-robin, least load and cache-only, 3 seeds each; `documents` at all three loads, the other workloads at the busy load. The two old policies run again, so that everything comes from one version of the code.
- The commands. Commit the code first: the summary refuses results from different versions. A stopped run continues where it left off.

  ```bash
  OUT=results/simulated/week3_cache_only
  POLICIES="round_robin least_load cache_only"
  uv run python benchmarks/baseline.py --out $OUT --policies $POLICIES --workloads documents
  uv run python benchmarks/baseline.py --out $OUT --policies $POLICIES --workloads shared_prefix chat unique --loads busy
  uv run python benchmarks/summary.py $OUT
  ```

- **Before running,** Taksh writes down: where will cache-only win, where will it lose, and which worker gets too much?

**Done when:** the results, a chart titled "simulated" and a few lines of notes are in the repo.

## Out of scope (ask first)

- The scoring formula, load in the decision, health checks: Week 4.
- The prefix-hash policy from `docs/architecture.md`, section 5: not needed for the goal.
- Text prompts: still token IDs only.

## Known limits

- The tree is a guess. It does not see what a worker really evicted, and a wrong guess costs time, never a wrong answer.
- The mock forgets the same way as our tree, so the guess will look better here than on a real GPU.
- Until health checks exist, a dead worker keeps getting the requests for everything the tree thinks it has.

## Done when

- [ ] All four tickets are on `main` with green checks.
- [ ] On `documents` (simulated), cache-only has a higher cache hit rate than round-robin at every load, with no overlap between the runs. TTFT is reported, better or worse.
- [ ] Taksh can explain, without notes: how a lookup walks the tree, why it must forget, and why cache-only alone can overload one worker.
