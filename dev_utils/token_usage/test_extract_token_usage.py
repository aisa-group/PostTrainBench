#!/usr/bin/env python3
"""Offline tests of the token counts that scripts/extract_token_usage.py reads from codex's solve_out.txt.

Run: python dev_utils/token_usage/test_extract_token_usage.py
"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from extract_token_usage import extract_tokens_from_file  # noqa: E402

FAILURES: list[str] = []


def check(name: str, lines: list[str], want: int | None, timestamps: bool = True) -> None:
    prefix = "[2026-04-28T00:57:47Z] " if timestamps else ""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "solve_out.txt"
        path.write_text("".join(f"{prefix}{line}\n" for line in lines))
        try:
            got = extract_tokens_from_file(path)
        except Exception as err:  # report it as this test's result
            got = type(err).__name__
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": got {got!r}, want {want!r}"))
    if not ok:
        FAILURES.append(name)


def started(thread_id: str) -> str:
    return json.dumps({"type": "thread.started", "thread_id": thread_id}, separators=(",", ":"))


def completed(input_tokens: int, cached: int, output: int) -> str:
    usage = {"input_tokens": input_tokens, "cached_input_tokens": cached, "output_tokens": output}
    return json.dumps({"type": "turn.completed", "usage": usage}, separators=(",", ":"))


MESSAGE = '{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"tokens used\\n5"}}'

# The usage numbers are from PostTrainBench-Trajectories, aime2025 on SmolLM3-3B-Base:
# codex_non_api_gpt-5.3-codex_10h_run1 and codex_non_api_xhigh_reprompt_gpt-5.5_10h.
check("--json, one session", [started("a"), MESSAGE, completed(7060270, 6804096, 21974)], 278148)
check("--json, no timestamps", [started("a"), completed(7060270, 6804096, 21974)], 278148, timestamps=False)
check("--json, a resumed session counts once",
      [started("a"), completed(38525441, 36537088, 81585), started("a"), completed(43339084, 41158656, 86387)], 2266815)
check("--json, separate threads add up", [started("a"), completed(100, 40, 5), started("b"), completed(30, 10, 2)], 87)
check("--json, stopped before the first session ended", [started("a"), MESSAGE], None)
check("text", ["codex", "tokens used", "1,234,567"], 1234567)
check("text, no timestamps", ["codex", "tokens used", "1,234,567"], 1234567, timestamps=False)
check("text, stopped", ["codex"], None)

print(f"{len(FAILURES)} failed" if FAILURES else "all passed")
sys.exit(1 if FAILURES else 0)
