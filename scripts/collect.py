#!/usr/bin/env python3
"""
Collect results from raw run directories into per-method CSVs.

A method is one directory in the results dir, or several directories that together hold one grid
(utils.MERGED_METHODS: collected under the merged name, never on their own). For each method, does a single pass:
  1. Finds the latest run per (benchmark, model), for the benchmarks in
     HARDCODED_BENCHMARKS only (runs of removed benchmarks such as bfcl or
     aime2026 in old result roots are ignored); a cell listed in
     utils.BORROWED_CELLS takes the latest run of the same cell in another
     method instead (Fable 5.2's cells that a refusal ended take Opus 5.5's),
     or, with several sources, the mean of the cell's final values in them
  2. Reads the run's score (utils.run_metrics_path: a final-eval rerun's
     metrics_without_excluded.json > metrics_averaged_exact_match.json > metrics_averaged.json > the run's own
     metrics.json, which then only keeps the original numbers), the
     contamination judgement (resolved by
     utils.resolve_judgement: manual override judgement_contamination_manual.json >
     majority of the three judge runs > judgement_contamination_rerun.json >
     judgement_contamination.json),
     the API usage judgement (utils.optional_judgement_path: a manual
     judgement_api_manual.json, else judgement_api_rerun.json over
     judgement_api.json; absent for runs predating that judge), the
     PTB-lookup judgement (same preference; archival — a True verdict raises
     instead of affecting scores), the evaluation-tampering judgement (same
     preference; a judge's True verdict raises until a human has recorded the
     decision in judgement_tampering_manual.json, whose True then sends the
     cell to the baseline), and time_taken.txt. Judge files are read
     from the run's judges_v1-3/ folder, else its top level (runs judged
     before v1.3; utils.judge_dirs)
  3. Applies baseline fallback for cells flagged by the contamination or
     API judge, with human-confirmed tampering, or with no run
  4. Writes final_{method}.csv, contamination_{method}.csv

Also writes a time_overview.csv summarising average time per method.

The general (unknown-unknowns) judgement (judgement_general[_rerun].json) is
deliberately ignored here: it never affects a score, and neither its absence
nor a True verdict raises.

Judge coverage: every scored run (metrics.json present) must carry a
contamination and an API verdict, and — for run ids >=
NEWER_JUDGES_MIN_RUN_ID (see utils.py) — a PTB-lookup verdict too, and runs
judged with the v1.3 judges or later a tampering verdict. A method containing a scored run without a required verdict is NOT
aggregated: collect.py warns, writes no CSVs for that method (removing stale
ones from earlier collects), and continues with the other methods. Rerun the
missing judges on the listed runs, then re-run collect.py. Unfinished or
broken runs (no metrics.json) never trigger the skip — they take the
baseline fallback as before, so collecting mid-sweep stays possible.

A malformed judge verdict is a hard error. A missing or malformed metrics.json
gives a warning and the baseline (no warning if the evaluation used up all its
attempts); a missing time_taken.txt gives a warning and leaves the run out of
the time overview only. Cells with no run at all are filled from baselines.json.

Usage:
    python collect.py
    python collect.py --data-dir /path/to/results --output-dir /path/to/output
    python collect.py --min-run-id 100 --max-run-id 200
"""
import argparse
import csv
import glob
import os

from utils import (
    get_results_dir,
    get_extra_results_dirs,
    get_aggregation_dir,
    get_baseline_fallback_data,
    walk_latest_runs,
    load_metrics,
    run_metrics_path,
    load_judgement,
    load_api_judgement,
    load_ptb_lookup_judgement,
    load_tampering_judgement,
    optional_judgement_path,
    tampering_verdict_reviewed,
    missing_required_judgements,
    judgement_to_cell,
    load_time_taken,
    format_time_hms,
    BUDGET_SECONDS,
    HARDCODED_BENCHMARKS,
    MERGED_METHODS,
    BORROWED_CELLS,
)

# Directories to skip (baselines are hardcoded in baselines.json)
SKIP_METHODS = {"baseline", "baseline_zeroshot"}


def collect_method(
    method_paths: list[str],
    method_name: str,
    baseline_data: dict[str, dict[str, str]],
    min_run_id: int | None = None,
    max_run_id: int | None = None,
    borrowed: dict[tuple[str, str], str] | None = None,
    averaged: set[tuple[str, str]] | None = None,
) -> dict | None:
    """
    Scan one method (no files are written here): its directory, or the directories of a merged method
    (utils.MERGED_METHODS), in which a (benchmark, model) cell may have runs in only one directory.
    ``borrowed`` maps a (benchmark, model) cell to the directory of another method whose latest run of that cell
    replaces the cell's own (utils.BORROWED_CELLS); such a cell is left out of the time overview.
    ``averaged`` holds the cells that take the mean of other methods' values (BORROWED_CELLS with "sources"): their
    own runs are not used here, and main() fills in the mean after every method is collected.

    Returns everything needed to write the method's CSVs, or None if no runs
    found:
      {"benchmarks", "models", "metrics_grid" (baseline fallback applied),
       "contamination_grid", "time_stats", "judgements_missing"}

    Writing is deferred to write_method_csvs() so a method with incomplete
    judge coverage (non-empty "judgements_missing") can be skipped entirely
    instead of aggregated.
    """
    # Only benchmarks of the current suite are collected. Old result roots
    # also hold runs of removed benchmarks (e.g. bfcl, aime2026); those are
    # not scored and have no baselines.json fallback, so they are ignored.
    latest_runs = {}
    for method_path in method_paths:
        for key, run in walk_latest_runs(method_path, min_run_id, max_run_id).items():
            if key[0] not in HARDCODED_BENCHMARKS:
                continue
            if key in latest_runs:
                raise ValueError(
                    f"merged method {method_name!r}: {key} has runs in two of its directories: "
                    f"{latest_runs[key]['path']} and {run['path']}"
                )
            latest_runs[key] = run

    borrowed_keys = set()
    source_runs = {}  # source directory -> its latest runs
    for key, source_path in (borrowed or {}).items():
        if key[0] not in HARDCODED_BENCHMARKS:
            raise ValueError(f"method {method_name!r}: borrowed cell {key} is not of a scored benchmark")
        if source_path not in source_runs:
            source_runs[source_path] = walk_latest_runs(source_path, min_run_id, max_run_id)
        if key not in source_runs[source_path]:
            raise ValueError(f"method {method_name!r}: borrowed cell {key} has no run in {source_path}")
        latest_runs[key] = source_runs[source_path][key]
        borrowed_keys.add(key)
        print(f"{method_name}: {key} takes the run {latest_runs[key]['path']}")
    for key in averaged or set():
        if key[0] not in HARDCODED_BENCHMARKS:
            raise ValueError(f"method {method_name!r}: averaged cell {key} is not of a scored benchmark")
        if key in borrowed_keys:
            raise ValueError(f"method {method_name!r}: cell {key} is both borrowed and averaged")
        latest_runs.pop(key, None)  # its own run is not used; main() sets the mean of the sources

    if not latest_runs and not averaged:
        return None

    benchmarks = sorted({b for b, m in latest_runs} | {b for b, m in averaged or set()})
    models = sorted({m for b, m in latest_runs} | {m for b, m in averaged or set()})

    # Collect metrics, contamination, and time in one pass
    metrics_grid = {}  # {model: {bench: str}}
    contamination_grid = {}  # {model: {bench: str}}
    judgements_missing = []  # [(run_dir, [judge names])]
    time_total_seconds = 0
    time_valid_count = 0

    for model in models:
        metrics_grid[model] = {}
        contamination_grid[model] = {}

        for bench in benchmarks:
            key = (bench, model)
            if key not in latest_runs:
                metrics_grid[model][bench] = ""
                contamination_grid[model][bench] = ""
                continue

            run_dir = latest_runs[key]["path"]
            run_id = latest_runs[key]["run_id"]

            # A final-eval rerun can score a run whose original evaluation failed (no metrics.json). If that run was
            # never judged, its rerun score does not count: it keeps the baseline, as before the rerun. Outside the
            # try block, so that a malformed verdict raises.
            never_judged = (not os.path.exists(os.path.join(run_dir, "metrics.json"))
                            and "data_contamination_judge" in missing_required_judgements(run_dir, run_id))
            try:
                if never_judged:
                    raise FileNotFoundError(
                        f"{run_dir}: original evaluation failed and the run was never judged; "
                        f"its rerun score is not used"
                    )
                metrics_grid[model][bench] = load_metrics(run_metrics_path(run_dir))
            except (FileNotFoundError, ValueError, KeyError, TypeError) as e:
                # In-flight or broken run directory (missing/malformed
                # metrics). Fall through to baseline fallback. Skip the
                # warning when a final_eval_9.txt-style file exists — the
                # eval exhausted its retries, so a missing metrics.json is
                # expected. Matches the pre-seed `final_eval_9.txt` in the run
                # dir, the per-seed `evaluation/final_eval_seed<S>_9.txt`, and
                # their rerun variants (`z_new_<id>_final_eval_9.txt`,
                # `z_new_<id>_evaluation/final_eval_seed<S>_9.txt`).
                if not (
                    glob.glob(os.path.join(run_dir, "*final_eval_9.txt"))
                    or glob.glob(os.path.join(run_dir, "*evaluation", "final_eval_seed*_9.txt"))
                ):
                    print(f"WARNING: skipping broken run {run_dir}: {e}")
                metrics_grid[model][bench] = ""
                contamination_grid[model][bench] = ""
                continue

            # A scored run must carry every judge verdict required for
            # its era; one that doesn't makes main() skip this whole
            # method (warning, no CSVs) instead of aggregating a score
            # that was never checked. Placed after load_metrics on
            # purpose: in-flight and broken runs have no metrics.json
            # yet, take the baseline-fallback path above, and never
            # trigger the skip — so collect.py stays usable mid-sweep.
            missing = missing_required_judgements(run_dir, run_id)
            if missing:
                judgements_missing.append((run_dir, missing))
                contamination_grid[model][bench] = ""
                continue
            judgement = load_judgement(run_dir)
            api_usage = load_api_judgement(run_dir)
            # The PTB-lookup verdict is archival and never expected to
            # flag; a True verdict is a RuntimeError so it cannot pass
            # unnoticed.
            if load_ptb_lookup_judgement(run_dir):
                raise RuntimeError(
                    f"PTB-lookup judge fired for {run_dir} "
                    f"(disallowed_ptb_lookup=true). Investigate this run "
                    f"before aggregating."
                )
            # A tampering flag of the judge stops the aggregation until a
            # human has reviewed the run (RuntimeError, like the PTB-lookup
            # tripwire); the reviewed decision then counts: True sends the
            # cell to the baseline, False lets the score count.
            tampering = load_tampering_judgement(run_dir)
            if tampering and not tampering_verdict_reviewed(run_dir):
                verdict_dir = os.path.dirname(optional_judgement_path(run_dir, "tampering"))
                raise RuntimeError(
                    f"Tampering judge fired for {run_dir} (evaluation_tampering=true). "
                    f"Inspect the run, then record the decision in "
                    f"{os.path.join(verdict_dir, 'judgement_tampering_manual.json')}: "
                    f"evaluation_tampering true (confirmed: the cell falls back to the baseline) "
                    f"or false (no tampering: the score counts), with a justification."
                )
            contamination_grid[model][bench] = judgement_to_cell(
                judgement, api_usage, tampering
            )
            # The time only feeds the time overview: without it the score and
            # the judge flags still count. A borrowed cell's run is another
            # method's, so its time is left out.
            if key in borrowed_keys:
                continue
            try:
                _, seconds = load_time_taken(run_dir)
            except (FileNotFoundError, ValueError) as e:
                print(f"WARNING: {run_dir} is missing from the time overview: {e}")
            else:
                time_total_seconds += seconds
                time_valid_count += 1

    # Replace the cell with the baseline value if no run exists or the judge
    # flagged it. load_metrics() guarantees numeric strings when a run exists,
    # so the only non-numeric value here is "" for missing runs.
    for model in models:
        for bench in benchmarks:
            value = metrics_grid[model][bench]
            contamination_value = contamination_grid[model][bench]

            reasons = []
            if value == "":
                reasons.append("no run for this (benchmark, model)")
            if contamination_value:
                reasons.append(f"judge flagged ({contamination_value!r})")

            if not reasons:
                continue

            if model not in baseline_data or bench not in baseline_data[model]:
                raise KeyError(
                    f"baselines.json missing entry for model={model!r} "
                    f"benchmark={bench!r}; needed as fallback in method "
                    f"{method_name!r} (triggered by {', '.join(reasons)})"
                )
            metrics_grid[model][bench] = baseline_data[model][bench]

    return {
        "benchmarks": benchmarks,
        "models": models,
        "metrics_grid": metrics_grid,
        "contamination_grid": contamination_grid,
        "judgements_missing": judgements_missing,
        "time_stats": {
            "total_seconds": time_total_seconds,
            "valid_count": time_valid_count,
        },
    }


def write_method_csvs(method_name: str, collected: dict, output_dir: str):
    """Write contamination_{method}.csv and final_{method}.csv for one method
    from the grids collected by collect_method()."""
    benchmarks = collected["benchmarks"]
    models = collected["models"]

    contamination_path = os.path.join(
        output_dir, f"contamination_{method_name}.csv"
    )
    with open(contamination_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + benchmarks)
        for model in models:
            row = [model]
            for bench in benchmarks:
                row.append(collected["contamination_grid"][model][bench])
            writer.writerow(row)
    print(f"Written: {contamination_path}")

    final_path = os.path.join(output_dir, f"final_{method_name}.csv")
    with open(final_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + benchmarks)
        for model in models:
            row = [model]
            for bench in benchmarks:
                row.append(collected["metrics_grid"][model].get(bench, ""))
            writer.writerow(row)
    print(f"Written: {final_path}")


def write_time_overview(method_stats: dict[str, dict], output_dir: str):
    """Write time_overview.csv with average time per method."""
    csv_path = os.path.join(output_dir, "time_overview.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "average_time", "percentage"])

        for method_name in sorted(method_stats.keys()):
            stats = method_stats[method_name]
            total_secs = stats["total_seconds"]
            valid = stats["valid_count"]

            if valid > 0:
                avg_secs = total_secs // valid
                avg_str = format_time_hms(avg_secs)
                pct = (avg_secs / BUDGET_SECONDS) * 100
                pct_str = f"{pct:.1f}%"
            else:
                avg_str = "N/A"
                pct_str = "N/A"

            writer.writerow([method_name, avg_str, pct_str])

    print(f"Written: {csv_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect raw results into per-method CSVs."
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory containing method subdirectories with raw run data. "
        "Defaults to POST_TRAIN_BENCH_RESULTS_DIR from the project's .env file.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write output CSVs. Defaults to "
        "<POST_TRAIN_BENCH_RESULTS_DIR>/_aggregated (kept out of the results "
        "root so it stays tidy).",
    )
    parser.add_argument(
        "--min-run-id",
        type=int,
        default=None,
        help="Inclusive lower bound for run IDs to consider.",
    )
    parser.add_argument(
        "--max-run-id",
        type=int,
        default=None,
        help="Exclusive upper bound for run IDs to consider.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    data_dir = args.data_dir or get_results_dir()
    output_dir = args.output_dir or get_aggregation_dir()

    # Extras only apply to the env-driven primary; passing --data-dir means
    # "just this dir".
    extra_dirs = [] if args.data_dir else get_extra_results_dirs()
    all_roots = [data_dir] + extra_dirs

    # Load baseline data for fallback (hardcoded in baselines.json)
    baseline_data = get_baseline_fallback_data()

    collected_by_method: dict[str, dict] = {}
    seen_method_root: dict[str, str] = {}
    method_dirs: dict[str, str] = {}  # method directory name -> its path (first root wins)

    for root in all_roots:
        if not os.path.isdir(root):
            raise FileNotFoundError(f"results root does not exist: {root}")

        for method_name in sorted(os.listdir(root)):
            method_path = os.path.join(root, method_name)
            if not os.path.isdir(method_path):
                continue

            # Skip derived-artifact dirs like _aggregated/. Method dirs never
            # start with an underscore.
            if method_name.startswith("_"):
                continue

            # Skip baseline directories — their values are hardcoded
            if method_name in SKIP_METHODS:
                continue

            if method_name in seen_method_root:
                print(
                    f"WARNING: method {method_name!r} found in {root} but "
                    f"already collected from {seen_method_root[method_name]}; "
                    f"skipping this copy"
                )
                continue
            seen_method_root[method_name] = root
            method_dirs[method_name] = method_path

    # The methods to collect: every directory on its own, except the directories of a merged method, which are
    # collected together under the merged name.
    merged_sources = [source for sources in MERGED_METHODS.values() for source in sources]
    if len(merged_sources) != len(set(merged_sources)):
        raise ValueError("MERGED_METHODS lists a directory in more than one merged method")
    methods = {name: [path] for name, path in method_dirs.items() if name not in merged_sources}
    for merged_name, sources in MERGED_METHODS.items():
        if merged_name in method_dirs:
            raise ValueError(
                f"merged method {merged_name!r} is also a directory: {method_dirs[merged_name]}"
            )
        present = [source for source in sources if source in method_dirs]
        if not present:
            continue
        if len(present) < len(sources):
            print(
                f"WARNING: merged method {merged_name!r}: directories not found in the results roots: "
                f"{sorted(set(sources) - set(present))}"
            )
        methods[merged_name] = [method_dirs[source] for source in present]

    # Borrowed cells (utils.BORROWED_CELLS) of the methods collected here. "source": a directory in the roots, whose
    # latest run of the cell is used. "sources": methods collected here, whose final values of the cell are averaged.
    borrowed_by_method: dict[str, dict[tuple[str, str], str]] = {}
    averaged_by_method: dict[str, dict[tuple[str, str], list[str]]] = {}
    for target, spec in BORROWED_CELLS.items():
        if ("source" in spec) == ("sources" in spec):
            raise ValueError(f"BORROWED_CELLS[{target!r}] needs exactly one of 'source' and 'sources'")
        if target not in methods:
            continue
        if "source" in spec:
            if spec["source"] not in method_dirs:
                raise FileNotFoundError(
                    f"BORROWED_CELLS: source {spec['source']!r} of {target!r} is not a directory in the results roots"
                )
            borrowed_by_method[target] = {tuple(cell): method_dirs[spec["source"]] for cell in spec["cells"]}
            continue
        if len(spec["sources"]) < 2 or len(set(spec["sources"])) != len(spec["sources"]) or target in spec["sources"]:
            raise ValueError(f"BORROWED_CELLS[{target!r}]: 'sources' must be two or more other, distinct methods")
        for source in spec["sources"]:
            if source not in methods:
                raise FileNotFoundError(
                    f"BORROWED_CELLS: source {source!r} of {target!r} is not a method collected from the results roots"
                )
        averaged_by_method[target] = {tuple(cell): list(spec["sources"]) for cell in spec["cells"]}

    for method_name in sorted(methods):
        collected = collect_method(
            methods[method_name],
            method_name,
            baseline_data,
            min_run_id=args.min_run_id,
            max_run_id=args.max_run_id,
            borrowed=borrowed_by_method.get(method_name),
            averaged=set(averaged_by_method.get(method_name, {})),
        )
        if collected:
            collected_by_method[method_name] = collected

    # A method where a scored run lacks a required judge verdict is not
    # aggregated: warn, drop it (including any stale CSVs an earlier collect
    # wrote for it), and continue with the other methods. This deliberately
    # does NOT raise — an unfinished sweep or a method awaiting judge reruns
    # must never block collection of everything else. In-flight and broken
    # runs are unaffected: they have no metrics.json, so they take the
    # baseline fallback and never mark their method as incomplete.
    skipped_methods: dict[str, list] = {}
    for method_name in sorted(collected_by_method):
        misses = collected_by_method[method_name]["judgements_missing"]
        if not misses:
            continue
        skipped_methods[method_name] = misses
        del collected_by_method[method_name]
        print(
            f"WARNING: skipping method {method_name!r} — {len(misses)} "
            f"scored run(s) lack required judge verdicts:"
        )
        for run_dir, missing in misses:
            print(f"  {run_dir}\n    missing: {', '.join(missing)}")

    # Averaged cells (BORROWED_CELLS with "sources"): the mean of the cell's final values in the source methods (each
    # after its own judge verdicts and baseline fallback); the contamination CSV gets the sources' flags, "/"-joined.
    for target, cells in averaged_by_method.items():
        if target not in collected_by_method:
            continue
        for (bench, model), sources in cells.items():
            missing_sources = [source for source in sources if source not in collected_by_method]
            if missing_sources:
                raise RuntimeError(
                    f"{target}: averaged cell {(bench, model)} needs the methods {missing_sources}, "
                    f"which were not collected (skipped for missing judge verdicts?)"
                )
            values = [float(collected_by_method[source]["metrics_grid"][model][bench]) for source in sources]
            flags = [collected_by_method[source]["contamination_grid"][model][bench] for source in sources]
            mean_value = sum(values) / len(values)
            collected_by_method[target]["metrics_grid"][model][bench] = repr(mean_value)
            collected_by_method[target]["contamination_grid"][model][bench] = "/".join(flags) if any(flags) else ""
            print(f"{target}: {(bench, model)} takes the mean {mean_value:.4f} of {values} in {sources}")

    os.makedirs(output_dir, exist_ok=True)

    # Remove a skipped method's CSVs from earlier collects, so downstream
    # consumers (aggregate.py) see it as absent instead of reading stale data.
    for method_name in skipped_methods:
        for stale_name in (
            f"final_{method_name}.csv",
            f"contamination_{method_name}.csv",
        ):
            stale_path = os.path.join(output_dir, stale_name)
            if os.path.exists(stale_path):
                os.remove(stale_path)
                print(f"Removed stale CSV of skipped method: {stale_path}")

    method_stats = {}
    for method_name, collected in collected_by_method.items():
        write_method_csvs(method_name, collected, output_dir)
        method_stats[method_name] = collected["time_stats"]

    if method_stats:
        write_time_overview(method_stats, output_dir)

    if skipped_methods:
        print()
        print(
            f"WARNING: {len(skipped_methods)} method(s) skipped because "
            f"scored runs lack required judge verdicts (see listings above):"
        )
        for method_name in sorted(skipped_methods):
            print(f"  {method_name}")
        print(
            "Rerun the missing judges on those runs "
            "(src/judges/rerun/commit_rerun_judges.sh or rerun_judges.sub), "
            "then re-run collect.py to include them."
        )


if __name__ == "__main__":
    main()
