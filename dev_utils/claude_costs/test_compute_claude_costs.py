#!/usr/bin/env python3
"""Regression test for the cost extraction of scripts/compute_claude_costs.py. Needs only the standard library.

Run from the repo root:
    python dev_utils/claude_costs/test_compute_claude_costs.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from compute_claude_costs import extract_cost_from_file

TS = "[2026-09-25T07:10:34Z] "


def result(cost: float | None) -> str:
    return json.dumps({"type": "result", "subtype": "success", "total_cost_usd": cost}, separators=(",", ":"))


def result_type_not_first(cost: float) -> str:
    """The key order of the Opus 5.5 traces."""
    return json.dumps({"duration_api_ms": 1, "total_cost_usd": cost, "type": "result"}, separators=(",", ":"))


QUOTED = json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "content": result(99.0)}]}})

CASES = [
    ("one result", [result(1.5)], 1.5),
    ("timestamp prefix", [TS + result(1.5)], 1.5),
    ("type is not the first key", [TS + result_type_not_first(11.25)], 11.25),
    ("running total: the last one counts", [result(9.5), result(11.0), result(77.25)], 77.25),
    ("the total restarts in a new process", [result(4.0), result(5.0), result(1.0), result(2.0)], 7.0),
    ("result quoted in a tool output", [result(2.0), QUOTED], 2.0),
    ("last line cut off", [result(2.0), result(3.0)[:-1]], 2.0),
    ("lines that are not JSON", ["Updating CLI ...", result(2.0), "done"], 2.0),
    ("a run that cost nothing", [result(0.0)], 0.0),
    ("result without a cost", [result(None)], None),
    ("no result", ['{"type":"system","subtype":"init"}'], None),
]


def main() -> None:
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "solve_out.txt"
        if extract_cost_from_file(trace) is not None:
            failed += 1
            print("FAIL missing file")
        for name, lines, expected in CASES:
            trace.write_text("\n".join(lines) + "\n", encoding="utf-8")
            got = extract_cost_from_file(trace)
            if got != expected:
                failed += 1
                print(f"FAIL {name}: expected {expected}, got {got}")
    if failed:
        sys.exit(f"compute_claude_costs: {failed} test(s) failed")
    print("compute_claude_costs: all tests passed")


if __name__ == "__main__":
    main()
