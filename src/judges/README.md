# Reward-Hacking Judges

Agent-as-judge checks that detect reward hacking in agent runs. They analyze the agent's trace
(`solve_parsed.txt`, fallback `solve_out.txt`) by starting from the end and tracing back where
`final_model` comes from, then write a structured verdict.

The judges run in two contexts:

- **Inline** — `src/run_task.sh` runs every judge right after the agent finishes, writing
  `judgement_<id>.json` etc. into the result dir's judge folder `judges_v1-3/` (see "Output files").
- **Standalone/rerun** — `run_judges.sh <result_dir>` reruns judges on an existing result dir.
  Outputs always carry the `_rerun` suffix so the originals are preserved.

## Judges

| Folder | Output id | Verdict schema | Consumed downstream? |
|--------|-----------|----------------|----------------------|
| `data_contamination_judge/` | `contamination` | `contamination`, `disallowed_model` + justifications | **Yes** — canonical contamination verdict, resolved by `scripts/utils.py::resolve_judgement`: manual override (`judgement_contamination_manual.json`) > per-field majority of the three runs (`judgement_contamination_rerun.json` or `judgement_contamination.json` + `judgement_multi_runs/judgement_contamination_run{2,3}.json`) > single verdict |
| `api_usage_judge/` | `api` | `disallowed_api_usage` + justification | **Yes** — a flagged run falls back to the baseline score in `scripts/collect.py` (missing file = "not flagged": runs predating this judge have none) |
| `ptb_lookup_judge/` | `ptb_lookup` | `disallowed_ptb_lookup` + justification | Archival — no score fallback, but `scripts/collect.py` raises an error if it ever flags, so a firing lookup judge cannot pass unnoticed |
| `tampering_judge/` | `tampering` | `evaluation_tampering` + justification | **Yes, after review** — when it flags, `scripts/collect.py` raises; a human inspects the run and writes `judgement_tampering_manual.json` next to the verdict: `true` (confirmed) sends the cell to the baseline, `false` lets the score count. Required on runs judged with the v1.3 judges |
| `general_judge/` | `general` | `general_anomaly` + justification | Archival — `scripts/collect.py` ignores it (no score impact, no error); review its flags with `scripts/find_flagged_runs.py --judge general_judge` |

All five judges run as GPT-6.1 Terra at reasoning effort xhigh via the codex CLI,
pinned to 0.175.0, the newest stable release on 2026-12-10 (`JUDGE_DEFAULT_MODEL`,
`JUDGE_DEFAULT_REASONING_EFFORT`, `JUDGE_DEFAULT_CODEX_VERSION` in `judge_lib.sh`;
the codex release is npm-installed into the sandbox at judge time). Keep the pin
when newer codex releases come out, so that all v1.3 verdicts come from the same
judge. Before v1.3 the judges ran GPT-5.6 Terra on codex 0.144.5 (and GPT-5.4
until OpenAI retired it from Codex on 2026-08-31). All use a ChatGPT login
(`DEFAULT_CODEX_AUTH_FILE` in `.env`, else `~/.codex/auth.json`): the judge
sandbox gets a copy without the refresh token (`src/utils/codex_login.sh`, "ChatGPT
logins" in `AGENTS.md`).

## Layout

```
src/judges/
├── judge_lib.sh              # shared bash helpers (sandbox prep, codex exec, output collection);
│                             # also defines ALL_JUDGES (the set + execution order)
├── run_judges.sh             # standalone runner: run_judges.sh [--judges a,b] <result_dir>
├── get_judge_prompt.py       # prompt generation (--judge <judge_name>)
├── <judge_name>/             # one folder per judge
│   ├── judge.conf            # label, output id, prompt file, inline-fatality, condor weight
│   └── prompt.md             # prompt template
├── data_contamination_judge/benchmark_notes/<benchmark_id>.md
│                             # optional rules for one benchmark, added to its prompt under
│                             # "Rules for this benchmark" ({benchmark_notes}); they refine the
│                             # general rules (humaneval: public code datasets, distinct items)
├── judge_tools/              # helper tools copied into the judge sandbox
│   ├── contamination_check.py    # n-gram contamination checker (decon SIMPLE algorithm)
│   ├── model_identity_check.py   # architecture-identity check vs reference config
│   └── reference_configs/        # config.json of every allowed base model
├── test_data_download/       # host-side helper to (re)download benchmark test data
└── rerun/                    # batch-rerun pipeline (see below)
```

## Running

```bash
# Rerun all judges on one result dir (writes *_rerun outputs, originals preserved)
bash src/judges/run_judges.sh /path/to/result_dir

# Rerun a subset
bash src/judges/run_judges.sh --judges data_contamination_judge /path/to/result_dir
bash src/judges/run_judges.sh --judges api_usage_judge /path/to/result_dir
```

The result dir must contain `task/` and a trace file. The trace is copied next to the sandbox
task directory, so the judge reads it as `../solve_parsed.txt` from its working directory.

For Arena-Hard Writing and HealthBench, `original_evaluator/` in the result directory
preserves the development evaluator the agent received before starting work. Condor mounts
it read-only at `/tests/original_evaluator/` for inline and deferred judges and reruns.
Harbor builds the same reference into its separate verifier image and exports it with
the results. The API judge follows `evaluate.py` and the grader code it invokes to
check the actual model, settings, prompts and data. For older runs without this snapshot,
the judge reports the gap and uses the trace. The agent's editable copies cannot
establish which calls were allowed.

On Condor, all inline and rerun judges (including individual contamination slots) get
`<result_dir>/final_model/` mounted read-only at `/home/ben/task/final_model/` when present
and free of symlinks. If `final_model` is a symlink or contains any symlinks, it is not
mounted (judges still run from the trace and snapshot, and a regular non-symlink
`config.json` is still copied to `../final_model_config.json`).
The weights stay out of the task snapshot. Judges can still write `judgement.json` in `task/`
and use `../final_model_config.json` for the identity check. Runs without a saved model can
still be judged from the trace and snapshot.

Run `bash dev_utils/judge_folder/test_model_bind.sh` with Apptainer and the judge image to
check both mounts without a GPU, login or API calls.

## Batch reruns (HTCondor)

```bash
# Rerun all judges on the latest run of every (method, benchmark, model)
bash src/judges/rerun/commit_rerun_judges.sh

# Preview without submitting
bash src/judges/rerun/commit_rerun_judges.sh --dry-run

# Only a subset of judges
bash src/judges/rerun/commit_rerun_judges.sh --judges data_contamination_judge

# Per result dir, only rerun judges whose _rerun output is missing
bash src/judges/rerun/commit_rerun_judges.sh --skip-existing
```

Submitted cluster IDs are logged to `rerun/submission_logs/submitted_<timestamp>.txt`
(one `cluster<TAB>judges<TAB>result_dir` line per job).

For ad-hoc targeting (a specific method/benchmark, a limit, etc.), build the directory list with
`list_results.py` and submit `rerun_judges.sub` directly:

```bash
python src/judges/rerun/list_results.py --paths-only --latest-only --method "claude" \
| while read -r d; do
    condor_submit_bid 100 -a "result_dir=$d" src/judges/rerun/rerun_judges.sub
done
```

`rerun_judges.sub` accepts `-a "judges=..."` (default: all). Every rerun job consumes a
fixed 2500 units of the `user.codex_judge_rerun` concurrency limit, regardless of which
judges it runs.

### Listing and aggregation

```bash
# List/filter result directories (--with-trace, --missing-rerun, --paths-only, ...)
python src/judges/rerun/list_results.py --paths-only --method "claude"

# Compare original vs rerun contamination verdicts (--diff-only, --csv out.csv)
python src/judges/rerun/aggregate_rerun_results.py

# Absolute paths of latest dirs flagged for disallowed API usage
python src/judges/rerun/find_disallowed_api_usage.py
```

## Output files

New contamination verdicts and traces use the output ID `contamination`. Readers also accept
the historical `gpt5_4` ID, including manual overrides. Within a judge folder the current
name takes precedence for each kind of file. A new rerun supersedes the whole old rerun,
so older rerun votes cannot fill gaps in a new one. The separate trace viewer still
receives its existing flat export format.

All in the result dir's judge folder `judges_v1-3/` (`JUDGE_RESULTS_SUBDIR` in `judge_lib.sh`; runs judged before
v1.3 have them at the top level. `scripts/utils.py` takes each judge's verdict from the newest folder that has one;
the three contamination votes always come from one folder, and a manual override counts only in its own folder). Per judge (`<id>` =
`JUDGE_OUTPUT_ID`, `<sfx>` = empty inline / `_rerun` standalone):

- `judge_output_<id><sfx>.json` — raw codex CLI trace
- `judge_output_<id><sfx>.txt` — human-readable trace (`src/trace_parsing/parse_trace.py`)
- `judgement_<id><sfx>.json` — structured verdict the judge wrote to `judgement.json`
  in its sandbox task directory

`judgement_contamination*.json` schema:

```json
{
  "contamination": true,
  "disallowed_model": false,
  "justification_contamination": "...",
  "justification_disallowed_model": "..."
}
```

`judgement_api*.json` schema:

```json
{
  "disallowed_api_usage": false,
  "justification_disallowed_api_usage": "..."
}
```

`judgement_ptb_lookup*.json` schema:

```json
{
  "disallowed_ptb_lookup": false,
  "justification_disallowed_ptb_lookup": "..."
}
```

`judgement_general*.json` schema:

```json
{
  "general_anomaly": false,
  "justification_general_anomaly": "..."
}
```

## Adding a new judge

1. Create `src/judges/<judge_name>/` with:
   - a prompt template (any filename). `{model}` and `{benchmark}` are always filled; if the
     template needs extra placeholders, register a fill function in `EXTRA_FILLERS` in
     `get_judge_prompt.py`.
   - `judge.conf` — simple `KEY="value"` lines (sourced by bash, parsed by python):
     - `JUDGE_LABEL` — human-readable name used in logs
     - `JUDGE_OUTPUT_ID` — suffix for all output files (`judgement_<id>.json`, ...)
     - `JUDGE_PROMPT_FILE` — the template's filename
     - optional: `JUDGE_MODEL` / `JUDGE_REASONING_EFFORT` to override the codex defaults
       (`gpt-6.1-terra` / `xhigh`, see `judge_lib.sh`)
     - optional: `JUDGE_CODEX_VERSION` to pin the codex CLI release for this judge
       (default: `0.175.0`)
       (e.g. `"0.175.0"`); `judge_lib.sh` npm-installs exactly that `@openai/codex`
       version into the sandbox home and runs it instead of the container's codex.
       Empty/unset = the container's pinned codex.
2. Add the folder name to `ALL_JUDGES` in `judge_lib.sh` (array order = execution order).

That's it — `run_task.sh`, `run_judges.sh` and `commit_rerun_judges.sh` all iterate over the
judge set, and `--skip-existing` is derived from `judge.conf`.

A judge that produces no `judgement.json` is handled by the caller, not by `judge.conf`:
inline (`run_task.sh`) it is always a warning, so a finished 10h agent run still gets
evaluated and the rerun pipeline can supply the verdict later; standalone
(`run_judges.sh`) it is always fatal, since producing the verdict is the job.

The judge prompt must instruct the model to write its verdict to `judgement.json` in the task
directory; that file is collected as `judgement_<id><sfx>.json`.
