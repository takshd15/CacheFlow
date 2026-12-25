"""Tests for the Claude Code safety hook (.claude/hooks/guard_bash.py)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".claude" / "hooks" / "guard_bash.py"
_spec = importlib.util.spec_from_file_location("guard_bash", HOOK)
assert _spec and _spec.loader
guard_bash = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard_bash)


@pytest.mark.parametrize(
    "command",
    [
        "env",
        "printenv",
        "ls && env",
        "cat .env",
        "grep TOKEN .env.local",
        "echo $HF_TOKEN",
        "echo ${RUNPOD_API_KEY}",
        "rm -rf results/measured",
        "rm results/simulated/run1.csv",
        "git clean -fd",
        "git reset --hard HEAD",
    ],
)
def test_denies(command: str) -> None:
    result = guard_bash.decide(command)
    assert result is not None and result[0] == "deny", command


@pytest.mark.parametrize(
    "command",
    [
        "runpodctl create pod --gpu A100",
        "vastai create instance 123",
        "uv run sky launch task.yaml",
        "cd infra && modal deploy app.py",
        "aws ec2 run-instances --instance-type g5.xlarge",
        "gcloud compute instances create gpu-1",
        "uv add httpx",
        "pip install vllm",
        "git push origin main",
        "gh pr create --fill",
        "docker push me/cacheflow",
    ],
)
def test_asks(command: str) -> None:
    result = guard_bash.decide(command)
    assert result is not None and result[0] == "ask", command


@pytest.mark.parametrize(
    "command",
    [
        "uv run pytest -q",
        "uv run ruff check .",
        "set -euo pipefail",
        "cat .env.example",
        "cat .envrc.md",
        "python -c 'f = lambda x: x'",
        "grep -rn modal docs/",
        "git status",
        "git commit -m 'add registry'",
        "ls results/",
    ],
)
def test_allows(command: str) -> None:
    assert guard_bash.decide(command) is None, command


def _run_hook(payload: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(payload) if not isinstance(payload, str) else payload,
        capture_output=True,
        text=True,
        check=False,
    )


def test_hook_answers_in_claude_code_format() -> None:
    proc = _run_hook({"tool_name": "Bash", "tool_input": {"command": "cat .env"}})
    assert proc.returncode == 0
    out = json.loads(proc.stdout)["hookSpecificOutput"]
    assert out["hookEventName"] == "PreToolUse"
    assert out["permissionDecision"] == "deny"


def test_hook_is_silent_for_allowed_commands() -> None:
    proc = _run_hook({"tool_name": "Bash", "tool_input": {"command": "uv run pytest"}})
    assert proc.returncode == 0
    assert proc.stdout == ""


def test_hook_ignores_other_tools() -> None:
    proc = _run_hook({"tool_name": "Read", "tool_input": {"file_path": "x.py"}})
    assert proc.returncode == 0
    assert proc.stdout == ""


def test_hook_fails_closed_on_bad_input() -> None:
    proc = _run_hook("not json")
    assert proc.returncode == 2
