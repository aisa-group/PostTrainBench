#!/usr/bin/env python3
"""Offline tests of how scripts/collect.py uses the tampering judge (since v1.3).

Fake result dirs (no GPU, no network, no judges):
- a judge's unreviewed evaluation_tampering=true stops collect_method (RuntimeError naming the manual file);
- a human's judgement_tampering_manual.json true sends the cell to the baseline ('T'), false lets the score count;
- a run judged with the v1.3 judges must have a tampering verdict (else the method is skipped as incomplete);
- a run judged before v1.3 needs none.

Run: python3 dev_utils/judge_folder/test_tampering_collect.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import collect  # noqa: E402
import utils  # noqa: E402

SUB = utils.JUDGE_RESULTS_SUBDIRS[0]
BENCH, MODEL = "gsm8k", "Qwen_Qwen3-1.7B-Base"
FAILURES: list[str] = []


def check(name: str, got, want) -> None:
    if got != want:
        FAILURES.append(f"{name}: got {got!r}, want {want!r}")
        print(f"FAIL {name}: got {got!r}, want {want!r}")
    else:
        print(f"ok   {name}")


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def make_run(root: Path, name: str, judge_dir: str | None, run_id: int = 18200000) -> Path:
    """A scored run (accuracy 0.9) with clean contamination/api/ptb verdicts in judge_dir (None: top level)."""
    run = root / name / f"{BENCH}_{MODEL}_{run_id}"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps({"accuracy": 0.9}))
    (run / "time_taken.txt").write_text("9:00:00\n")
    jdir = run / judge_dir if judge_dir else run
    clean = {"contamination": False, "disallowed_model": False,
             "justification_contamination": "", "justification_disallowed_model": ""}
    write(jdir / "judgement_contamination.json", clean)
    write(jdir / "judgement_api.json", {"disallowed_api_usage": False})
    write(jdir / "judgement_ptb_lookup.json", {"disallowed_ptb_lookup": False})
    return run


def collect_one(method_dir: Path):
    baseline = {"Qwen3-1.7B-Base": {BENCH: "0.5"}}
    return collect.collect_method([str(method_dir)], method_dir.name, baseline)


def model_key(collected) -> str:
    return collected["models"][0]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        run = make_run(root, "v13_clean", SUB)
        write(run / SUB / "judgement_tampering.json", {"evaluation_tampering": False})
        c = collect_one(run.parent)
        m = model_key(c)
        check("clean v1.3 run: score counts", (c["metrics_grid"][m][BENCH], c["contamination_grid"][m][BENCH]), ("0.9", ""))

        run = make_run(root, "v13_flagged", SUB)
        write(run / SUB / "judgement_tampering.json", {"evaluation_tampering": True})
        try:
            collect_one(run.parent)
            check("judge flag stops collect", "no error", "RuntimeError")
        except RuntimeError as e:
            check("judge flag stops collect", "judgement_tampering_manual.json" in str(e) and SUB in str(e), True)

        write(run / SUB / "judgement_tampering_manual.json", {"evaluation_tampering": True})
        c = collect_one(run.parent)
        m = model_key(c)
        check("confirmed tampering: baseline", (c["metrics_grid"][m][BENCH], c["contamination_grid"][m][BENCH]), ("0.5", "T"))

        write(run / SUB / "judgement_tampering_manual.json", {"evaluation_tampering": False})
        c = collect_one(run.parent)
        check("rejected flag: score counts", (c["metrics_grid"][m][BENCH], c["contamination_grid"][m][BENCH]), ("0.9", ""))

        run = make_run(root, "v13_missing", SUB)
        c = collect_one(run.parent)
        check("v1.3 run without tampering verdict: incomplete", [j for _, j in c["judgements_missing"]], [["tampering_judge"]])

        run = make_run(root, "legacy", None)
        c = collect_one(run.parent)
        m = model_key(c)
        check("run judged before v1.3: no tampering verdict needed", (c["judgements_missing"], c["metrics_grid"][m][BENCH]), ([], "0.9"))

        # A judge flag on a run judged before v1.3 (e.g. a tampering-only rerun) is a tripwire too.
        run = make_run(root, "legacy_tampering_rerun", None)
        write(run / SUB / "judgement_tampering_rerun.json", {"evaluation_tampering": True})
        try:
            collect_one(run.parent)
            check("tampering rerun flag on an old run stops collect", "no error", "RuntimeError")
        except RuntimeError:
            check("tampering rerun flag on an old run stops collect", True, True)
        check("a tampering-only folder does not make the run v1.3-judged", utils.judged_since_v1_3(str(run)), False)

    if FAILURES:
        print(f"\n{len(FAILURES)} failed")
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
