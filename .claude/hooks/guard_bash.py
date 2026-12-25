#!/usr/bin/env python3
"""PreToolUse hook for Claude Code: checks every shell command before it runs.

Claude Code sends the tool call as JSON on stdin. This hook answers with a
decision on stdout:
  - deny: never allowed (secrets printed, results deleted)
  - ask:  allowed only after the human confirms (costs money, adds a dependency)
Anything else passes without output.

The rules mirror AGENTS.md "Hard rules". A rule there is a request; this hook
makes the important ones a guarantee. Tests: tests/test_guard_bash.py.
"""

from __future__ import annotations

import json
import re
import sys

# Rule 5: never print secrets. Matches commands that would show a secret value.
SECRET_PRINT = [
    (
        r"(^|[;&|]\s*)(env|printenv|export\s+-p|set)\s*($|[;&|>])",
        "dumps all environment variables",
    ),
    (
        r"\b(cat|less|more|head|tail|bat|grep|sed|awk)\b[^;&|]*\.env(?!\.example)(\.[\w-]+)?\b",
        "reads a .env file",
    ),
    (
        r"\becho\b[^;&|]*\$\{?\w*(KEY|TOKEN|SECRET|PASSWORD)\w*",
        "prints a secret variable",
    ),
]

# Rule 2: measured results are evidence; never delete or overwrite them by command.
RESULTS_DELETE = [
    (r"\brm\b[^;&|]*\bresults(/|\b)", "deletes files under results/"),
    (
        r"\bgit\s+(clean|reset\s+--hard|checkout\s+--\s+results|restore\s+[^;&|]*results)",
        "can discard results or local work",
    ),
]

# Rule 4: spending money. GPU and cloud CLIs that can start paid machines.
COST = [
    # Only as the command itself (start of line or after ; & |), so a Python
    # `lambda` or a grep for "modal" does not trigger it.
    (
        r"(^|[;&|]\s*)(uv\s+run\s+)?(runpodctl|runpod|vastai|lambda|modal|sky)\s",
        "GPU provider CLI (can cost money)",
    ),
    (r"\baws\s+ec2\s+(run-instances|start-instances)", "starts paid AWS machines"),
    (
        r"\bgcloud\s+compute\s+instances\s+(create|start)",
        "starts paid Google Cloud machines",
    ),
    (r"\baz\s+vm\s+(create|start)", "starts paid Azure machines"),
]

# Rule 4: new dependencies and publishing need the human's OK.
ASK_OTHER = [
    (r"\buv\s+(add|pip\s+install)\b", "adds a dependency"),
    (r"\bpip3?\s+install\b", "adds a dependency"),
    (r"\bgit\s+push\b", "publishes commits"),
    (r"\bgh\s+(pr\s+(create|merge)|repo\s+(create|edit))\b", "publishes on GitHub"),
    (r"\bdocker\s+push\b", "publishes an image"),
]


def decide(command: str) -> tuple[str, str] | None:
    """Return ("deny" | "ask", reason) for a command, or None to let it pass."""
    for pattern, reason in SECRET_PRINT + RESULTS_DELETE:
        if re.search(pattern, command, re.MULTILINE):
            return "deny", reason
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
