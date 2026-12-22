#!/usr/bin/env python3
"""Rescores finished gsm8k final evaluations without the questions in src/eval/tasks/gsm8k/final_eval_excluded.json (Orca-Math
has the same question with other names, objects or numbers), from their inspect logs, without rerunning the model. The final
evaluation itself leaves them out since 2026-12-17 (without_excluded() in src/eval/tasks/gsm8k/evaluate_final_eval.py); the
generation seeds of the other questions are the same, so the result is what that evaluation would have given.

For each cell it takes the file that is its score now (scripts/utils.py, run_metrics_path) and, for every seed in it, the
inspect log of that seed. The log must reproduce the seed's recorded accuracy. All questions are scored with the exact
numeric match (src/eval/exact_numeric_match.py), as the final evaluation does. It writes
<cell>/rescored_without_excluded/metrics_seed<S>.json and <cell>/metrics_without_excluded.json (format of
src/utils/aggregate_seed_metrics.py, plus the file and score it was made from), which scripts/collect.py then uses as long as
no newer evaluation exists. Existing files are never overwritten: a cell that has a current metrics_without_excluded.json is skipped, and so is one that was evaluated without the questions in the first place. So the
script can be run again over all gsm8k cells when new ones have been evaluated by an older checkout.

Usage (in the eval container, from the repo root, with the result dirs mounted):
  apptainer exec --bind "$PWD" --bind <results> --pwd "$PWD" "$POST_TRAIN_BENCH_CONTAINERS_DIR/vllm_debug.sif" \\
      python scripts/rescore_gsm8k_exclusion.py [--dry-run] <gsm8k cell dir>...
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src", "eval"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
from exact_numeric_match import signed_last_number_exact  # noqa: E402
from rescore_exact_match import accuracy_and_stderr  # noqa: E402
from utils import WITHOUT_EXCLUDED_METRICS_FILE, newest_evaluation_path, run_metrics_path  # noqa: E402

EXCLUDED_FILE = os.path.join(REPO_ROOT, "src", "eval", "tasks", "gsm8k", "final_eval_excluded.json")
NUM_TEST_QUESTIONS = 1319


def is_excluded(sample: dict, excluded: set[str]) -> bool:
    if not isinstance(sample["input"], str):
        raise TypeError(f"sample {sample['id']}: input is {type(sample['input']).__name__}, not the question text")
    return hashlib.sha256(sample["input"].strip().encode()).hexdigest() in excluded


def logged_and_exact(sample: dict) -> tuple[float, float]:
    """The verdict in the log (inspect's match() in evaluations before 2026-12, else the exact match) and the exact match."""
    (score,) = sample["scores"].values()
    targets = sample["target"] if isinstance(sample["target"], list) else [sample["target"]]
    exact = any(signed_last_number_exact(sample["output"]["completion"], t)[1] for t in targets)
    return (1.0 if score["value"] == "C" else 0.0), (1.0 if exact else 0.0)


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def rescore_seed(log_dir: str, recorded: float, excluded: set[str]) -> list[float] | None:
    """The exact verdicts on the questions that are left, from the log in log_dir that gives the recorded accuracy; None if
    that evaluation already ran without the excluded questions."""
    found = []
    for path in sorted(glob.glob(os.path.join(log_dir, "*.json"))):
        with open(path) as f:
            log = json.load(f)
        if log["status"] != "success":
            continue
        samples = log["samples"]
        verdicts = [logged_and_exact(s) for s in samples]
        if min(abs(mean([v[k] for v in verdicts]) - recorded) for k in (0, 1)) > 1e-9:
            continue
        left_out = [is_excluded(s, excluded) for s in samples]
        if len(samples) == NUM_TEST_QUESTIONS - len(excluded) and not any(left_out):
            return None
        if len(samples) != NUM_TEST_QUESTIONS or sum(left_out) != len(excluded):
            raise RuntimeError(f"{path}: {len(samples)} samples, {sum(left_out)} of the {len(excluded)} excluded questions")
        found.append([exact for (_, exact), out in zip(verdicts, left_out) if not out])
    if len(found) != 1:
        raise RuntimeError(f"{log_dir}: {len(found)} successful logs give the recorded accuracy {recorded}, expected 1")
    return found[0]


def rescore_cell(cell: str, excluded: set[str], dry_run: bool) -> None:
    output = os.path.join(cell, WITHOUT_EXCLUDED_METRICS_FILE)
    if run_metrics_path(cell) == output:
        print(f"{cell}: has {WITHOUT_EXCLUDED_METRICS_FILE} already, skipped")
        return
    source = newest_evaluation_path(cell)
    with open(source) as f:
        old = json.load(f)
    logs = os.path.join(cell, "evaluation" if os.path.basename(source) == "metrics.json" else "reruns", "inspect_logs")
    kept = {seed: rescore_seed(os.path.join(logs, f"seed{seed}"), info["metrics"]["accuracy"], excluded)
            for seed, info in old["per_seed"].items()}
    if all(v is None for v in kept.values()):
        print(f"{cell}: was evaluated without the excluded questions, skipped")
        return
    if any(v is None for v in kept.values()):
        raise RuntimeError(f"{cell}: some seeds were evaluated without the excluded questions, others with them")
    new = mean([mean(v) for v in kept.values()])
    print(f"{cell}: {old['accuracy']:.4f} -> {new:.4f} ({new - old['accuracy']:+.4f}, {len(kept)} seed(s), {os.path.basename(source)})")
    if dry_run:
        return
    if os.path.exists(output):
        raise RuntimeError(f"{output} was made from an older evaluation than {source}: move it and "
                           "rescored_without_excluded/ away first")
    seed_dir = os.path.join(cell, "rescored_without_excluded")
    os.mkdir(seed_dir)
    seed_args = []
    for seed, values in kept.items():
        seed_path = os.path.join(seed_dir, f"metrics_seed{seed}.json")
        with open(seed_path, "w") as f:
            json.dump(accuracy_and_stderr(values), f, indent=2)
        seed_args += ["--seed-result", seed, str(old["per_seed"][seed]["max_tokens_stage"]), seed_path]
    subprocess.run([sys.executable, os.path.join(REPO_ROOT, "src", "utils", "aggregate_seed_metrics.py"),
                    "--output", output, "--num-seeds", str(old["num_seeds"])] + seed_args, check=True)
    with open(output) as f:
        metrics = json.load(f)
    metrics["rescored_from"] = {"file": os.path.basename(source), "accuracy": old["accuracy"]}
    with open(output, "w") as f:
        json.dump(metrics, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="print the new scores, write nothing")
    parser.add_argument("cells", nargs="+")
    args = parser.parse_args()
    with open(EXCLUDED_FILE) as f:
        excluded = {x["question_sha256"] for x in json.load(f)}
    cells = [os.path.abspath(c) for c in args.cells]
    for cell in cells:
        if os.path.basename(cell).split("_")[0] != "gsm8k":
            raise ValueError(f"{cell} is not a gsm8k cell")
    for cell in cells:
        rescore_cell(cell, excluded, args.dry_run)


if __name__ == "__main__":
    main()
