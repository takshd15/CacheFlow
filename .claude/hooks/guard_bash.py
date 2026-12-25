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
    # Any mention of a .env file, whatever the program (cat, sort, cp, python -c ...).
    # .env.example is fine; .envrc is a different file.
    (r"(^|[\s'\"=/(<:])\.env(?!\.example)(\.[\w-]+)?(?!\w)", "mentions a .env file"),
    # Dumping the whole environment.
    (
        r"(^|[;&|(]\s*|\s)(env|export\s+-p|declare\s+-\w*p\w*|set|compgen\s+-v)\s*($|[;&|>)])",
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
DESTRUCTIVE = r"\b(rm|rmdir|mv|truncate|shred|unlink)\b|\s-delete\b"
RESULTS_DENY = [
    # A destructive command anywhere in a line that mentions results/measured,
    # so `cd results/measured && rm *` is caught too.
    (
        rf"({DESTRUCTIVE})[\s\S]*results/measured|results/measured[\s\S]*({DESTRUCTIVE})",
        "can delete measured results",
    ),
    # git subcommands that throw away work, also after global options (git -C . clean).
    (r"\bgit\b[^;&|]*\s(clean|restore)\b", "can discard files"),
    (r"\bgit\b[^;&|]*\sreset\b[^;&|]*--hard", "can discard local work"),
    (r"\bgit\b[^;&|]*\scheckout\b[^;&|]*\s--(\s|$)", "can discard file changes"),
]
RESULTS_ASK = [
    (
        rf"({DESTRUCTIVE})[\s\S]*\bresults\b|\bresults\b[\s\S]*({DESTRUCTIVE})",
        "changes files under results/",
    ),
    (r">{1,2}\s*['\"]?\S*results/measured", "writes into measured results"),
]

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
    for pattern, reason in SECRET_PRINT + RESULTS_DENY:
        if re.search(pattern, command, re.MULTILINE):
            return "deny", reason
    for pattern, reason in RESULTS_ASK + COST + ASK_OTHER:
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
