## What and why

<!-- What changes, and which week or ticket it belongs to (docs/tickets/). -->

## How it is verified

<!-- The exact commands and their result lines. Tick only what actually ran. -->

- [ ] `uv run ruff check .` and `uv run ruff format --check .`
- [ ] `uv run pytest`
- [ ] Ran it for real (which command, against mock or GPU?)

## Evidence

<!-- Results: the file under results/simulated/ or results/measured/, with model, hardware,
     seed, commit and number of runs. Simulated results show the code works, not that it is faster.
     No results changed: say "none". Never a number that was not measured. -->

## Merge danger

- **Blast radius:** <!-- what breaks if this is wrong: routing, benchmarks, only docs? -->
- **Rollback:** <!-- revert the PR, or what else -->
- **Cost:** <!-- any GPU or paid API time this needs, or "none" -->

## Still unknown

<!-- Open questions, things not tested, assumptions to check later. -->
