@AGENTS.md

## Claude Code in this repo

Tests, ruff, CI and the hook in `.claude/hooks/guard_bash.py` enforce most rules above and say what to do when they block something. This file adds only what they cannot check.

- **A blocked or "ask" command is a rule, not an obstacle.** Do not get the same result another way (a script, a different tool). Tell the human what is blocked and why.
- **Verify before you claim.** Never say something works, is unchanged or is faster without showing the command and its output. Otherwise write "not verified".
- **Simulated is not evidence.** A mock-worker result shows the code works, not that CacheFlow is faster. Only `results/measured/` can back a claim about speed, and only with the setup written next to it (model, GPU, seed, commit, runs).
- **Plan before code** for anything beyond one file: write the steps, wait for the human's OK, then build in small slices.
- **Core files** (`prefix_tree.py`, `policies/`, the scoring formula): explain, review and suggest tests; write the implementation only when asked in that message (AGENTS.md, "Who writes what").
