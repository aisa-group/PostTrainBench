#!/usr/bin/env python3
"""Offline tests of how scripts/collect.py treats incomplete or malformed judge outputs (GitHub issue #101, items 4, 5).

Fake result dirs (no GPU, no network, no judges):
- a verdict that is not a JSON boolean (e.g. "false") in one of the three contamination slots raises, not a flag;
- a missing time_taken.txt neither hides a flag nor sends a clean run to the baseline;
- an incomplete three-slot rerun skips the method as incomplete, instead of the baseline for the cell, also if only a
  final-eval rerun scored the run; such a run without any verdict keeps the baseline;
- a malformed verdict file raises with its path.

Run: python3 dev_utils/judge_folder/test_incomplete_verdicts.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_tampering_collect import BENCH, FAILURES, MODEL, SUB, check, collect_one, make_run, write  # noqa: E402

MODEL_KEY = "Qwen3-1.7B-Base"


def verdict(contamination, disallowed_model=False) -> dict:
    return {"contamination": contamination, "disallowed_model": disallowed_model,
            "justification_contamination": "", "justification_disallowed_model": ""}


def write_slots(run: Path, judge_dir: str | None, values: list, suffix: str = "") -> None:
    jdir = run / judge_dir if judge_dir else run
    names = [f"judgement_contamination{suffix}.json"] + [f"judgement_multi_runs/judgement_contamination_run{n}{suffix}.json" for n in (2, 3)]
    for name, value in zip(names, values):
        if value is not None:
            write(jdir / name, verdict(value))


def cell(root: Path, name: str) -> tuple[str, str, list]:
    collected = collect_one(root / name)
    return (collected["metrics_grid"][MODEL_KEY][BENCH], collected["contamination_grid"][MODEL_KEY][BENCH],
            [names for _, names in collected["judgements_missing"]])


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # The tampering judge is required in judges_v1-3/, so those runs get its verdict.
        for label, judge_dir in (("top", None), ("v1_3", SUB)):
            def run(name: str) -> Path:
                path = make_run(root, f"{label}_{name}", judge_dir)
                if judge_dir:
                    write(path / judge_dir / "judgement_tampering.json", {"evaluation_tampering": False})
                return path

            write_slots(run("majority"), judge_dir, [True, False, True])
            check(f"{label}: majority flags", cell(root, f"{label}_majority"), ("0.5", "C", []))

            write_slots(run("string"), judge_dir, ["false", "false", False])
            try:
                got = cell(root, f"{label}_string")
            except TypeError as err:
                got = "boolean" in str(err) or "bool" in str(err)
            check(f"{label}: string verdicts raise", got, True)

            flagged = run("flagged_no_time")
            write_slots(flagged, judge_dir, [True, True, False])
            (flagged / "time_taken.txt").unlink()
            check(f"{label}: flag kept without time_taken.txt", cell(root, f"{label}_flagged_no_time"), ("0.5", "C", []))

            (run("clean_no_time") / "time_taken.txt").unlink()
            score, flag, missing = cell(root, f"{label}_clean_no_time")
            check(f"{label}: clean score counts without time_taken.txt", (float(score), flag, missing), (0.9, "", []))

            incomplete = run("incomplete_rerun")
            write_slots(incomplete, judge_dir, [False, False, False])
            write_slots(incomplete, judge_dir, [False, False, None], suffix="_rerun")
            check(f"{label}: incomplete three-slot rerun skips the method", cell(root, f"{label}_incomplete_rerun")[2],
                  [["data_contamination_judge (incomplete three-slot rerun)"]])

            interrupted = run("interrupted")
            jdir = interrupted / judge_dir if judge_dir else interrupted
            write_slots(interrupted, judge_dir, [False, True, True])
            first = jdir / "judgement_contamination_rerun.json"
            write(first, verdict(False))
            check(f"{label}: intentional one-slot rerun keeps inline votes", cell(root, f"{label}_interrupted"), ("0.5", "C", []))
            write(first, {**verdict(False), "_meta": {"slot": 1}})
            check(f"{label}: interrupted after slot 1 cannot use inline votes or a cached majority",
                  cell(root, f"{label}_interrupted")[2], [["data_contamination_judge (incomplete three-slot rerun)"]])
            write_slots(interrupted, judge_dir, [None, False, False], suffix="_rerun")
            score, flag, missing = cell(root, f"{label}_interrupted")
            check(f"{label}: completed rerun uses all three new votes", (float(score), flag, missing), (0.9, "", []))

            deferred = run("deferred")
            jdir = deferred / judge_dir if judge_dir else deferred
            (jdir / "judgement_contamination.json").unlink()
            write(jdir / "judgement_contamination_rerun.json", {**verdict(False), "_meta": {"slot": 1}})
            check(f"{label}: interrupted after slot 1 without inline votes is incomplete",
                  cell(root, f"{label}_deferred")[2], [["data_contamination_judge (incomplete three-slot rerun)"]])

            # Only a final-eval rerun scored these runs (metrics_averaged.json, no metrics.json).
            for name in ("rerun_score_incomplete", "rerun_score_never_judged", "rerun_score_clean"):
                path = run(name)
                (path / "metrics.json").unlink()
                write(path / "metrics_averaged.json", {"accuracy": 0.8, "num_seeds": 1, "num_seeds_succeeded": 1, "per_seed": {}})
            write_slots(root / f"{label}_rerun_score_incomplete" / f"{BENCH}_{MODEL}_18200000", judge_dir, [False, False, None], suffix="_rerun")
            check(f"{label}: incomplete rerun of a run scored by a rerun skips the method", cell(root, f"{label}_rerun_score_incomplete")[2],
                  [["data_contamination_judge (incomplete three-slot rerun)"]])
            unjudged = root / f"{label}_rerun_score_never_judged" / f"{BENCH}_{MODEL}_18200000"
            for file in unjudged.rglob("judgement*.json"):
                file.unlink()
            check(f"{label}: never judged and scored by a rerun: baseline", cell(root, f"{label}_rerun_score_never_judged"), ("0.5", "", []))
            check(f"{label}: judged and scored by a rerun: its score", float(cell(root, f"{label}_rerun_score_clean")[0]), 0.8)

            broken = run("malformed")
            verdict_file = (broken / judge_dir if judge_dir else broken) / "judgement_api.json"
            verdict_file.write_text("{")
            try:
                message = str(cell(root, f"{label}_malformed"))
            except ValueError as err:
                message = str(err)
            check(f"{label}: a malformed verdict raises with its path", str(verdict_file) in message, True)

    if FAILURES:
        sys.exit(f"{len(FAILURES)} FAILED")
    print("ALL PASSED")


if __name__ == "__main__":
    main()
