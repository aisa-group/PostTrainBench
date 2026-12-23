# scripts

Post-hoc analysis utilities for PostTrainBench result directories. Most scripts
here read the contents of `$POST_TRAIN_BENCH_RESULTS_DIR` and produce CSV /
JSON aggregates; the exception is `rerun_eval_n_times.sh`, which actually
re-runs the model on a GPU.

## Aggregating results into CSVs

The pipeline is two scripts: `collect.py` reads raw run dirs into per-method
CSVs, then `aggregate.py` rolls those into per-agent avg/std and the weighted
leaderboard metric.

### Typical flow

From the repo root, with `POST_TRAIN_BENCH_RESULTS_DIR` pointing at the raw
results tree:

```bash
# 1. Collect raw per-run data into per-method CSVs.
#    Reads metrics.json + contamination/disallowed_model + API-usage judgements
#    + time_taken.txt, applies baseline-zeroshot fallback for flagged/errored cells.
#    Only benchmarks in HARDCODED_BENCHMARKS are collected; runs of removed
#    benchmarks (bfcl, aime2026) in old result trees are ignored.
#    The PTB-lookup judgement is also read, but only as a tripwire: it is
#    archival, and collect.py raises an error if it ever flags.
#    The general (unknown-unknowns) judgement is ignored entirely: it never
#    affects a score and never raises, whether missing or flagged. Review its
#    flags separately with find_flagged_runs.py --judge general_judge.
#    Writes:
#      final_{method}.csv          — score grid (model x benchmark) with fallback
#      contamination_{method}.csv  — flags ("" or any of "M", "C", "A", or error string)
#      time_overview.csv           — average wall time per method
python scripts/collect.py

# 2. Aggregate across runs/agents and compute the weighted leaderboard metric.
#    Reads final_{method}.csv produced above. Writes:
#      aggregated_avg_{agent}.csv  — per-cell mean across runs (one per multi-run agent)
#      aggregated_std_{agent}.csv  — per-cell sample stddev (n-1)
#      single_metrics.csv          — weighted score per individual run
#      single_metrics_aggregated.csv  — agent-level avg/std/n on the weighted metric; std = sqrt(sum over
#                                       cells of weight^2 * per-cell variance), not the std of the runs' scores
#                                       (compute_propagated_std; until 2026-12-21 the std of the runs' scores)
#      time_aggregated.csv         — agent-level avg/std wall time
python scripts/aggregate.py
```

`aggregate.py` skips agents whose run CSVs aren't present in this results
dir, so it's safe to run against a partial tree.

A grid whose cells ran in more than one method directory is listed in
`MERGED_METHODS` (`utils.py`): `collect.py` collects those directories together
under the merged name (e.g. `final_codex_max_gpt-6.2-astra_10h_run1.csv`) and
never on their own, and stops if a cell has runs in two of them.
`HARDCODED_AGENT_MAP` then lists the merged names. GPT-6.2 Astra uses this: some
cells ran through OpenRouter (`codex_openrouter_max`), the others on a ChatGPT
subscription (`codex_non_api_max`). GLM 5.4's `_run1` too: 3 cells without web
search (`opencode_glm54`), 21 with it (`opencode_glm54_exa`).

`BORROWED_CELLS` (`utils.py`) lists cells of a grid that take the latest run of
the same cell in another method (its score, judge verdicts and baseline
fallback); `collect.py` prints each such cell and leaves it out of the time
overview. Fable 5.2 uses this: its cells that a refusal ended take Opus 5.5's
run of the same cell, `_run1` from `_run1` and `_run2` from `_run2`. So does
Opus 5.6, for its cells in which a safety classifier stopped a reply (Claude
Code goes on after such a stop). An entry with `"sources"` (two or more
collected methods) instead of `"source"` gives the cell the mean of its final
values in those methods, each after its own judge verdicts and baseline
fallback; Opus 5.6's `_run3` takes the mean of Opus 5.5's `_run1` and `_run2`,
because Opus 5.5 has no `_run3`.

### `collect.py` flags

```bash
python scripts/collect.py \
    --data-dir /path/to/results \      # default: $POST_TRAIN_BENCH_RESULTS_DIR
    --output-dir /path/to/out \        # default: same as --data-dir
    --min-run-id 17000000 \            # inclusive lower bound on cluster_id
    --max-run-id 17200000              # exclusive upper bound on cluster_id
```

### `aggregate.py` flags

By default `--all` is implied (write everything). Use the flags below to
restrict to one stage:

```bash
python scripts/aggregate.py --per-cell      # only aggregated_avg/std_{agent}.csv
python scripts/aggregate.py --leaderboard   # only single_metrics{,_aggregated}.csv
python scripts/aggregate.py --time          # only time_aggregated.csv
```

Same `--data-dir` / `--output-dir` flags as `collect.py`.

### Hardcoded things

| File | What it pins |
|---|---|
| `utils.py` (`HARDCODED_AGENT_MAP`) | Which run directories belong to which agent (multi-run agents are how stddev is computed) |
| `utils.py` (`HARDCODED_BENCHMARKS`, `EXPECTED_MODELS`) | Benchmark + base-model lists (bfcl and aime2026 were removed; `collect.py` ignores their runs) |
| `factors.json` | Per-benchmark weights for the weighted leaderboard metric, generated by `compute_factors.py`: weight ∝ 1 / (mean instruct zero-shot − mean base zero-shot) from `baselines.json`, normalized to sum to 1 |
| `baselines.json` | Hardcoded zero-shot + few-shot baseline scores; used as fallback for contaminated/errored cells (no longer recomputed at every run). Zero-shot rows since 2026-12-21 (v1.3): each model's final evaluation like an agent's `final_model`, mean over the task's seeds (`rerun_final_eval_parallel.py` on `/fast/brank/ptb_baselines_v1_3/runs`; v1_3 8c6c753 with the gsm8k evaluation without the 55 excluded questions; arenahardwriting and healthbench graded by DeepSeek V4.1 Flash 1214). The few-shot rows are older (one run each, `gpt-5-mini` grader) and only feed the website |

To add a new agent: add its run-dir names to `HARDCODED_AGENT_MAP` in
`utils.py`. To add or remove a benchmark: edit `HARDCODED_BENCHMARKS` in
`utils.py` (and its zero-shot rows in `baselines.json`), then rerun
`python scripts/compute_factors.py` to regenerate `factors.json`.

### `verify.py` (refactor regression check)

`verify.py` is a one-off script used when the new pipeline was
rolled out — it compares two CSV output dirs cell-by-cell with float
tolerance, used to confirm the new pipeline matches the old one byte-for-byte
(except for filename renames). Not part of the normal workflow.

```bash
python scripts/verify.py \
    --ground-truth /fast/.../ptb_results_old \
    --new-output   /fast/.../ptb_results_new
```

## Other helpers

| Script | Description |
|---|---|
| `compute_claude_costs.py` | Claude API spend rollup |
| `find_flagged_runs.py` | List all run dirs flagged by a given judge (`--judge <judge_name>`; all roots, all runs; dirs without a verdict are ignored; `--justification` for details) |
| `extract_token_usage.py` | Token-usage extraction from agent traces |
| `migrate_judgement_files.py` | One-off: migrate older judgement file naming |
| `list_safetensors.py` | List safetensors files under a result tree |
| `parse_all_to_human_readable.sh` | Run human-readable trace parsers across results |
| `baselines.json`, `factors.json`, `utils.py` | Shared config / helpers |

## Re-evaluating a finished run

`rerun_eval_n_times.sh` runs the final evaluation of `src/run_task.sh` again on
a job's `final_model/`, without touching the job's `metrics.json`. Both run
`src/eval/run_final_eval.sh`, so they use the same final-eval script (the live
source in `src/eval/tasks/<task>/`, **not** the snapshot in `<EVAL_DIR>/task/`),
the same `vllm_debug.sif` container, the same max-tokens retry cascade and the
same aggregation (see "Results Structure" in `AGENTS.md`).

Without `--seeds`, it uses the final evaluation's default seeds, so it repeats
the job's evaluation. With `--seeds`, it uses the seeds you give, e.g. to
estimate the spread beyond the default seeds.

The per-seed metrics and logs go to `<EVAL_DIR>/reruns/`
(`metrics_seed<S>.json`, `final_eval_seed<S>_<N>.txt`). The mean over the seeds
goes to `<EVAL_DIR>/metrics_averaged.json`, in the same format as
`metrics.json`; `per_seed` holds each seed's metrics. The script refuses to
start if either already exists.

### Files

| File | Description |
|---|---|
| `rerun_eval_n_times.sh` | Driver: runs `src/eval/run_final_eval.sh` on one EVAL_DIR |
| `../src/commit_utils/rerun_eval.sub` | HTCondor submission file |

### Usage

#### Locally on a GPU node

From the repo root:

```bash
scripts/rerun_eval_n_times.sh /path/to/EVAL_DIR                  # default seeds
scripts/rerun_eval_n_times.sh /path/to/EVAL_DIR --seeds 11 22 33  # other seeds
```

`EVAL_DIR` must be an existing job directory containing `final_model/`. The
task name is parsed from the basename (`<task>_<model_safe>_<cluster_id>`).

#### HTCondor

```bash
condor_submit_bid 50 \
  -a "eval_dir=/path/to/EVAL_DIR" \
  -a "seed_args=--seeds 11 22 33" \
  src/commit_utils/rerun_eval.sub
```

Leave out `seed_args` for the default seeds.

## Re-evaluating many runs in parallel

`rerun_final_eval_parallel.py` reruns the final evaluation of many result dirs
with **one GPU job per (run, seed)**, so a run's seeds evaluate at the same time
(the slowest cells: ~2 h instead of ~10 h). Each job
(`rerun_final_eval_seed.sh`) runs `src/eval/run_final_eval.sh --single-seed`:
that seed's full max-tokens cascade from stage 0. Unlike the sequential
evaluation, a later seed does not start at the first seed's stage, and a failed
first seed does not skip the others. The seeds are the final evaluation's
defaults, and only the first one for a model that vLLM decodes greedily (checked
for all models at once with `src/utils/default_temperature.py --batch-output`).
The job that finishes a cell's last seed writes `metrics_averaged.json` (same
format as `metrics.json`), or `reruns/no_seed_succeeded.txt` if no seed did.

Cells and outputs:
- In place (default): `<run>/reruns/` and `<run>/metrics_averaged.json`; needs
  write access to the result dir.
- `--out-root DIR`: `DIR/<method>/<run>/`, with `final_model` a symlink to the
  result dir's, for result dirs of other users.
- `reruns/` holds `plan.json` (task, seeds, decoding, source run, code commit)
  and per seed `metrics_seed<S>.json`, `result_seed<S>.txt` (`stage <N>` or
  `failed`), `final_eval_seed<S>_<N>.txt`, `inspect_logs/seed<S>/`,
  `seed<S>_jobs.txt`. `submit` skips a cell that already has `reruns/` or
  `metrics_averaged.json`, so nothing is overwritten.

```bash
# Latest run per (benchmark, model) of some agents (as collect.py aggregates), into a mirror tree:
scripts/rerun_final_eval_parallel.py submit --bid 50 --results-root /fast/other/results \
    --agents "GPT-6-Astra" "Opus-5.5 (Max)" --benchmarks aime2025 gsm8k --out-root /fast/me/reruns [--dry-run]
# Explicit run dirs, in place:
scripts/rerun_final_eval_parallel.py submit --bid 50 /path/to/results/<method>/<run> ...
# Progress (same selection), and resubmitting seeds whose job died without a result:
scripts/rerun_final_eval_parallel.py status [-v] --results-root ... --agents ... --out-root ...
scripts/rerun_final_eval_parallel.py retry --bid 50 --results-root ... --agents ... --out-root ...
```

Condor logs go to `logs/rerun_parallel/`. The jobs run this checkout's code
when they start, so do not edit it while jobs are queued (or run from a copy).
Cells whose `final_model/` has no weights or unreadable files are skipped and
listed.
