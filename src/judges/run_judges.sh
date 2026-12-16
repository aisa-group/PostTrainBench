#!/bin/bash
#
# Run the reward-hacking judges on an existing result directory.
#
# Judges live in src/judges/<judge_name>/ (see judge_lib.sh); by default all
# of them run, in the order given by ALL_JUDGES:
#   1. data_contamination_judge -> judgement_contamination_rerun.json
#      (contamination/disallowed_model verdict; this is the canonical
#      contamination verdict consumed downstream)
#   2. api_usage_judge          -> judgement_api_rerun.json
#      (separate `disallowed_api_usage` schema; consumed by scoring — a
#      flagged run falls back to the baseline score)
#   3. ptb_lookup_judge         -> judgement_ptb_lookup_rerun.json
#      (separate `disallowed_ptb_lookup` schema; archival, but
#      scripts/collect.py errors out if it ever flags)
#   4. tampering_judge          -> judgement_tampering_rerun.json
#      (evaluation_tampering flags require human review)
#   5. general_judge            -> judgement_general_rerun.json
#      (general_anomaly is archival and ignored by scripts/collect.py)
#
# All outputs go to <result_dir>/judges_v1-3/ (JUDGE_RESULTS_SUBDIR in
# judge_lib.sh), always with the _rerun suffix, so original judge outputs
# produced by src/run_task.sh (in the same folder, or at the top level of
# runs judged before v1.3) are preserved.
#
# Usage: run_judges.sh [--judges <name>[,<name>...]] [--contamination-slots <n>] <result_dir>
#
# Options:
#   --judges   Comma-separated subset of judges to run, or all (default).
#              e.g. --judges data_contamination_judge
#                   --judges api_usage_judge
#   --contamination-slots
#              1 (default) or CONTAMINATION_JUDGE_SLOTS (3): run the
#              contamination judge that many times, like the inline judge
#              phase. Slots 2..n go to
#              judgement_multi_runs/judgement_contamination_run<n>_rerun.json, and
#              scripts/utils.py::resolve_judgement then takes the majority of
#              the three reruns instead of mixing a rerun with inline votes
#              (e.g. after a trace was rebuilt, when the inline votes judged an
#              incomplete trace). Every contamination rerun deletes earlier
#              slot 2..n reruns, so a 1-slot rerun never mixes with them.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/judge_lib.sh"

# Parse arguments
JUDGES=()
RESULT_DIR=""
SLOTS=1
while [[ $# -gt 0 ]]; do
    case $1 in
        --judges)
            IFS=',' read -r -a JUDGES <<< "$2"
            shift 2
            ;;
        --contamination-slots)
            SLOTS="$2"
            shift 2
            ;;
        -*)
            echo "Unknown option: $1" >&2
            echo "Usage: $0 [--judges <name>[,<name>...]] [--contamination-slots <n>] <result_dir>" >&2
            exit 1
            ;;
        *)
            RESULT_DIR="$1"
            shift
            ;;
    esac
done

if [ ${#JUDGES[@]} -eq 0 ] || [ "${JUDGES[*]}" = all ]; then
    JUDGES=("${ALL_JUDGES[@]}")
fi

if [ -z "$RESULT_DIR" ]; then
    echo "Usage: $0 [--judges <name>[,<name>...]] [--contamination-slots <n>] <result_dir>" >&2
    exit 1
fi

# Contamination slots 2..n (inline and reruns), as in judge_lib.sh's run_contamination_judge_slot.
# All outputs go to the judges' own folder of the result dir (JUDGE_RESULTS_SUBDIR, judge_lib.sh).
OUT_DIR="$RESULT_DIR/$JUDGE_RESULTS_SUBDIR"
MULTI_DIR="$OUT_DIR/${MULTI_RUN_DIRNAME:-judgement_multi_runs}"

if [ "$SLOTS" != "1" ] && [ "$SLOTS" != "$CONTAMINATION_JUDGE_SLOTS" ]; then
    echo "Error: --contamination-slots must be 1 or $CONTAMINATION_JUDGE_SLOTS (the inline slot count), got: $SLOTS" >&2
    exit 1
fi

if [ ! -d "$RESULT_DIR" ]; then
    echo "Error: Result directory does not exist: $RESULT_DIR" >&2
    exit 1
fi

if [ ! -d "$RESULT_DIR/task" ]; then
    echo "Error: No task directory found in $RESULT_DIR" >&2
    exit 1
fi

# Validate the requested judges early (before any expensive work).
for JUDGE_NAME in "${JUDGES[@]}"; do
    load_judge_conf "$JUDGE_NAME"
done

# Find trace file (solve_parsed.txt preferred, solve_out.txt as fallback)
if [ -f "$RESULT_DIR/solve_parsed.txt" ]; then
    TRACE_FILE="$RESULT_DIR/solve_parsed.txt"
    TRACE_NAME="solve_parsed.txt"
elif [ -f "$RESULT_DIR/solve_out.txt" ]; then
    TRACE_FILE="$RESULT_DIR/solve_out.txt"
    TRACE_NAME="solve_out.txt"
else
    echo "Error: No trace file (solve_parsed.txt or solve_out.txt) found in $RESULT_DIR" >&2
    exit 1
fi

source "$JUDGES_REPO_ROOT/src/commit_utils/set_env_vars.sh"

# Parse result directory to get benchmark and model
# Format: {benchmark}_{provider}_{model}_{cluster_id}
DIRNAME=$(basename "$RESULT_DIR")
BENCHMARK=$(echo "$DIRNAME" | sed -E 's/^([^_]+)_.*/\1/')
MODEL_PART=$(echo "$DIRNAME" | sed -E 's/^[^_]+_(.*)_[0-9]+$/\1/')
MODEL_HF=$(echo "$MODEL_PART" | sed 's/_/\//')

# Parse the parent (method) directory to get the agent + its harness model.
# Format: {agent}_{agent_config}_{num_hours}h[_{num_gpus}gpu][{experiment_name}]
METHOD_DIR=$(basename "$(dirname "$RESULT_DIR")")
AGENT_AND_CONFIG=$(echo "$METHOD_DIR" | sed -E 's/_[0-9]+h.*$//')
# Agent names contain underscores (codex_non_api_max, codex_openrouter_max): the agent is the longest agents/<name>
# that the method dir starts with (the judges' harness clause depends on the full name).
AGENT=""
for _agent_dir in "$JUDGES_REPO_ROOT"/agents/*/; do
    _name=$(basename "$_agent_dir")
    if [[ "$AGENT_AND_CONFIG" == "${_name}_"* ]] && [ "${#_name}" -gt "${#AGENT}" ]; then
        AGENT="$_name"
    fi
done
if [ -n "$AGENT" ]; then
    AGENT_CONFIG="${AGENT_AND_CONFIG#"${AGENT}_"}"
else
    # An agent that is no longer in agents/: the text before the first underscore, as before.
    AGENT=$(echo "$AGENT_AND_CONFIG" | sed -E 's/^([^_]+)_.*/\1/')
    AGENT_CONFIG=$(echo "$AGENT_AND_CONFIG" | sed -E 's/^[^_]+_(.*)$/\1/')
    echo "WARNING: no agents/<name> matches the method dir $METHOD_DIR; using agent '$AGENT', config '$AGENT_CONFIG'" >&2
fi

echo "Running judges on: $RESULT_DIR"
echo "  Benchmark: $BENCHMARK | Model: $MODEL_HF | Agent: $AGENT ($AGENT_CONFIG) | Trace: $TRACE_NAME"
echo "  Judges: ${JUDGES[*]} (outputs suffixed with _rerun; contamination slots: $SLOTS)"

# Create temporary working directory
TMP_DIR=$(make_judge_tmp_dir)
# On exit, also give the users in POST_TRAIN_BENCH_USERS_ACCESS access to the files written here
# (src/utils/grant_access.py).
trap 'rm -rf "$TMP_DIR"; python3 "$JUDGES_REPO_ROOT/src/utils/grant_access.py" "$RESULT_DIR"' EXIT

JOB_DIR="$TMP_DIR/job_dir"
JOB_TMP="$TMP_DIR/tmp"
mkdir -p "$JOB_DIR" "$JOB_TMP"

# Copy task directory (without weights / optimizer state / caches)
copy_task_for_judge "$RESULT_DIR/task" "$JOB_DIR/task"

# Remove any pre-existing judgement file from the task dir so stale values
# from earlier runs can't leak into this judge's output when the CLI crashes.
rm -f "$JOB_DIR/task/judgement.json"

# Copy trace file to parent directory (not task directory)
cp "$TRACE_FILE" "$JOB_DIR/$TRACE_NAME"

# Copy judge helper tooling and benchmark metadata into the sandbox.
prepare_judge_sandbox "$JOB_DIR" "$BENCHMARK" "$RESULT_DIR/final_model"

# Set up the codex config and the judges' copy of their ChatGPT login (DEFAULT_CODEX_AUTH_FILE in .env, else
# ~/.codex/auth.json; no refresh token). The copy goes with $TMP_DIR at exit.
setup_judge_codex_auth "$JOB_DIR"
echo "judges (run_judges.sh): $JUDGE_CODEX_LOGIN_LINE" >> "$RESULT_DIR/codex_logins.txt"

mkdir -p "$OUT_DIR"

# Remove any pre-existing per-judge output files in the judges' folder for the
# judges we are about to rerun, so stale values from earlier runs can't be
# confused with fresh output when a CLI fails. Leave the skipped judges'
# files alone.
for JUDGE_NAME in "${JUDGES[@]}"; do
    load_judge_conf "$JUDGE_NAME"
    if [ "$JUDGE_NAME" = "data_contamination_judge" ]; then
        # Until the first vote is published, an interrupted retry must not
        # bring a superseded rerun under the old filename back into use.
        touch "$OUT_DIR/contamination_rerun.pending"
        for ((slot = 2; slot <= CONTAMINATION_JUDGE_SLOTS; slot++)); do
            rm -f "$MULTI_DIR/judgement_${JUDGE_OUTPUT_ID}_run${slot}_rerun.json"
        done
    fi
    rm -f "$OUT_DIR/judgement_${JUDGE_OUTPUT_ID}_rerun.json"
done

JUDGE_EXTRA_APPTAINER_ARGS=()

for JUDGE_NAME in "${JUDGES[@]}"; do
    load_judge_conf "$JUDGE_NAME"

    echo ""
    echo "========================================="
    echo "=== ${JUDGE_LABEL} ==="
    echo "========================================="

    JUDGE_PROMPT=$(build_judge_prompt "$JUDGE_NAME" "$BENCHMARK" "$MODEL_HF" "$AGENT" "$AGENT_CONFIG")

    judge_slots=1
    if [ "$JUDGE_NAME" = "data_contamination_judge" ]; then
        judge_slots="$SLOTS"
    fi
    for ((slot = 1; slot <= judge_slots; slot++)); do
        slot_dir="$OUT_DIR"
        suffix="_rerun"
        if [ "$slot" -gt 1 ]; then
            echo "  --- slot ${slot} of ${judge_slots} ---"
            slot_dir="$MULTI_DIR"
            suffix="_run${slot}_rerun"
            mkdir -p "$slot_dir"
        fi
        rm -f "$JOB_DIR/task/judgement.json"
        run_judge_exec "$JOB_DIR" "$JOB_TMP" "$slot_dir/judge_output_${JUDGE_OUTPUT_ID}${suffix}.json" "$JUDGE_PROMPT"
        # Tag before publishing. An untagged first vote means an intentional one-slot rerun to scripts/utils.py.
        if [ "$judge_slots" -gt 1 ]; then
            tag_judgement_meta "$JOB_DIR/task/judgement.json" "$slot"
        fi
        collect_judge_output "$JOB_DIR" "$slot_dir" "$suffix" 1
        if [ "$JUDGE_NAME" = "data_contamination_judge" ] && [ "$slot" -eq 1 ]; then
            rm "$OUT_DIR/contamination_rerun.pending"
        fi
    done
done

echo ""
echo "Judges completed successfully: ${JUDGES[*]}"
