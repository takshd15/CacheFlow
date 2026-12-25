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
import shlex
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
# A word that names the results directory or something in it, with any prefix:
# results, ./results, /abs/results/x, $PWD/results, --out=results/x.
# Not results.py or benchmarks/results.py (files, not the directory).
RESULTS_WORD = re.compile(r"(^|[/=])results(/|$)")
# The only paths that count as safe: strictly under results/simulated/.
SIMULATED = re.compile(r"^(\./)?results/simulated(/[^/]+)*/?$")
SEPARATORS = {";", "&&", "||", "|", "&", "|&", "(", ")"}
REDIRECTS = {">", ">>", ">&", "&>", ">|", "&>>"}
READ_ONLY_PROGRAMS = {
    "cd",
    "ls",
    "cat",
    "head",
    "tail",
    "wc",
    "less",
    "du",
    "stat",
    "file",
}
READ_ONLY_GIT = {"status", "log", "diff", "show", "add", "commit"}


def _value(word: str) -> str:
    """The path part of a word: `--out=results/x` -> `results/x`."""
    return word.split("=", 1)[1] if word.startswith("-") and "=" in word else word


def _names_results(word: str) -> bool:
    return bool(RESULTS_WORD.search(word)) or "measured" in word


def _is_simulated(word: str) -> bool:
    path = _value(word)
    return ".." not in path and "measured" not in path and bool(SIMULATED.match(path))


def _split(command: str) -> list[list[str]] | None:
    """Split into simple commands, shell-style. None if it cannot be parsed."""
    segments: list[list[str]] = []
    for line in command.splitlines():
        lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        try:
            words = list(lexer)
        except ValueError:
            return None
        current: list[str] = []
        for word in words:
            if word in SEPARATORS:
                if current:
                    segments.append(current)
                current = []
            else:
                current.append(word)
        if current:
            segments.append(current)
    return segments


def _read_only(segment: list[str]) -> bool:
    if not segment or any(w in REDIRECTS for w in segment):
        return False
    if any(w.startswith("--output") for w in segment):
        return False
    if segment[0] in READ_ONLY_PROGRAMS:
        return True
    return segment[0] == "git" and len(segment) > 1 and segment[1] in READ_ONLY_GIT


def decide_results(command: str) -> tuple[str, str] | None:
    """Rules for results/. Safe direction: anything unclear counts as measured."""
    if "results" not in command and "measured" not in command:
        return None
    segments = _split(command)
    if segments is None:
        return "ask", "mentions results/ but cannot be parsed"
    words = [w for segment in segments for w in segment]
    named = [w for w in words if _names_results(w)]
    if not named:
        return None  # only something like results.py
    risky = any(not _is_simulated(w) for w in named)
    # Substitutions can produce any path; the text does not show which.
    if any(s in command for s in ("$(", "`", "<(", ">(")):
        risky = True
    if WRITES.search(command):
        if risky:
            return "deny", "can change or delete measured results"
        return "ask", "changes simulated results"
    for segment in segments:
        for i, word in enumerate(segment):
            target = segment[i + 1] if i + 1 < len(segment) else ""
            if (
                word in REDIRECTS
                and _names_results(target)
                and not _is_simulated(target)
            ):
                return "ask", "writes into results/ outside simulated"
    if risky and not all(_read_only(s) for s in segments):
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
