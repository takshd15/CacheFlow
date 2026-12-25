#!/usr/bin/env python3
"""PreToolUse hook for Claude Code: checks every shell command before it runs.

Claude Code sends the tool call as JSON on stdin. This hook answers with a
decision on stdout:
  - deny: never allowed (secrets printed, measured results deleted)
  - ask:  allowed only after the human confirms (costs money, adds a
          dependency, publishes, or cannot be checked)
Anything else passes without output.

The rules mirror AGENTS.md "Hard rules". A rule there is a request; this hook
turns the important ones into a check. Tests: tests/test_guard_bash.py.

Limit: this matches command TEXT. It catches mistakes, not someone set on
getting around it (a script file that reads .env looks harmless here). The
patterns therefore err toward asking, and the strongest protections live
outside the hook: settings.json denies reading .env and editing
results/measured/, and secrets should not be in the agent's environment at all.
"""

from __future__ import annotations

import json
import re
import sys

# Rule 5: never print secrets.
SECRET_PRINT = [
    # Any mention of a .env file after any character (cat, sort, curl -F f=@.env,
    # prod.env ...). Exceptions: .env.example, .envrc, and code such as
    # process.env / import.meta.env, which name a variable, not a file.
    (
        r"(?<!process)(?<!meta)\.env(?!\.example\b)(\.[\w-]+)?(?!\w)",
        "mentions a .env file",
    ),
    # Dumping the whole environment: bare `env`, `/usr/bin/env`, `$(env)`,
    # `env -0`, `env 2>/dev/null`. `env FOO=1 cmd` sets a variable and passes.
    (
        r"(^|[\s;&|(`'\"/])(env|export\s+-p|declare\s+-\w*p\w*|set|compgen\s+-v)"
        r"(\s+(-0|--null))*\s*($|[;&|)`'\"]|\d*>)",
        "dumps all environment variables",
    ),
    (r"\bprintenv\b", "prints environment variables"),
    (r"/proc/\S*environ", "reads a process environment"),
    (
        r"\b(echo|printf)\b[^;&|]*\$\{?\w*(KEY|TOKEN|SECRET|PASSWORD)\w*",
        "prints a secret variable",
    ),
]

# Rule 2: measured results are evidence. Simulated ones can be regenerated.
# Git subcommands that throw away work, also after global options (git -C . clean).
GIT_DISCARD = [
    (r"\bgit\b[^;&|]*\s(clean|restore)\b", "can discard files"),
    (r"\bgit\b[^;&|]*\sreset\b[^;&|]*--hard", "can discard local work"),
    (r"\bgit\b[^;&|]*\scheckout\b[^;&|]*\s--(\s|$)", "can discard file changes"),
]
# Commands that can change or remove files, other than by plain `>` redirection.
WRITES = re.compile(
    r"\b(rm|rmdir|mv|cp|tee|truncate|shred|unlink|dd|install|rsync|ln|chmod|touch)\b"
    r"|\s-delete\b|\bsed\b[^;&|]*\s-i"
)
# A `results` path as a word: results, results/, results/*, results/measured/x.csv.
# Not benchmarks/results.py or results.py.
RESULTS_PATH = re.compile(
    r"(?<![\w/.-])results(?=$|[/\s;&|'\")*])[^\s;&|'\"<>()]*", re.MULTILINE
)
REDIRECT_TARGET = re.compile(r">{1,2}\s*['\"]?([^\s;&|'\"]+)")
# Commands that only read, allowed even next to measured results.
READ_ONLY = re.compile(
    r"^\s*(cd|ls|cat|head|tail|wc|less|du|stat|file|"
    r"git\s+(status|log|diff|show|add|commit))\b"
)


def _is_simulated(path: str) -> bool:
    return path.startswith("results/simulated/") or path == "results/simulated"


def decide_results(command: str) -> tuple[str, str] | None:
    """Rules for results/. Safe direction: unclear means measured."""
    paths = RESULTS_PATH.findall(command)
    mentions_measured = "measured" in command
    if not paths and not mentions_measured:
        return None
    # `results`, `results/*` or `../measured` may cover measured results.
    risky = mentions_measured or any(not _is_simulated(p) for p in paths)
    if WRITES.search(command):
        if risky:
            return "deny", "can change or delete measured results"
        return "ask", "changes simulated results"
    targets = REDIRECT_TARGET.findall(command)
    if any(t.startswith("results") or "measured" in t for t in targets) and not all(
        _is_simulated(t) for t in targets if t.startswith("results")
    ):
        return "ask", "writes into results/ outside simulated"
    if risky:
        segments = [s for s in re.split(r"&&|\|\||[;|\n]", command) if s.strip()]
        if not all(READ_ONLY.match(s) for s in segments):
            return "ask", "runs a command next to measured results"
    return None


# Rule 4: spending money. GPU and cloud CLIs that can start paid machines,
# matched as a word anywhere (also behind uv run, uvx, sudo, bash -c ...).
COST = [
    (
        r"(^|[\s;&|(/'\"])(runpodctl|runpod|vastai|sky|skypilot|modal)(\s|$)",
        "GPU provider CLI (can cost money)",
    ),
    (
        r"\baws\b[^;&|]*\bec2\b[^;&|]*\b(run-instances|start-instances)\b",
        "starts paid AWS machines",
    ),
    (
        r"\bgcloud\b[^;&|]*\bcompute\b[^;&|]*\binstances\b[^;&|]*\b(create|start)\b",
        "starts paid Google Cloud machines",
    ),
    (r"\baz\b[^;&|]*\bvm\b[^;&|]*\b(create|start)\b", "starts paid Azure machines"),
]

# Rule 4: new dependencies and publishing need the human's OK.
ASK_OTHER = [
    (r"\buv\b[^;&|]*\s(add|pip\s+install)\b", "adds a dependency"),
    (r"\bpip3?\b[^;&|]*\sinstall\b", "adds a dependency"),
    (r"\bgit\b[^;&|]*\spush\b", "publishes commits"),
    (
        r"\bgh\b[^;&|]*\s(pr\s+(create|merge)|repo\s+(create|edit|delete)|release\s+create)\b",
        "publishes on GitHub",
    ),
    (r"\bdocker\b[^;&|]*\spush\b", "publishes an image"),
    # Commands built at run time cannot be checked from their text.
    (
        r"\beval\b|\bbase64\s+(-d|--decode)\b|\bxxd\s+-r\b",
        "built at run time, so the hook cannot check it",
    ),
]


def decide(command: str) -> tuple[str, str] | None:
    """Return ("deny" | "ask", reason) for a command, or None to let it pass."""
    for pattern, reason in SECRET_PRINT + GIT_DISCARD:
        if re.search(pattern, command, re.MULTILINE):
            return "deny", reason
    results = decide_results(command)
    if results is not None:
        return results
    for pattern, reason in COST + ASK_OTHER:
        if re.search(pattern, command, re.MULTILINE):
            return "ask", reason
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        # Fail closed: an unreadable call is not let through silently.
        print("guard_bash: could not read the tool call", file=sys.stderr)
        return 2
    if payload.get("tool_name") != "Bash":
        return 0
    command = str(payload.get("tool_input", {}).get("command", ""))
    result = decide(command)
    if result is None:
        return 0
    decision, reason = result
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": decision,
                    "permissionDecisionReason": f"guard_bash: {reason} (AGENTS.md, Hard rules)",
                }
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
