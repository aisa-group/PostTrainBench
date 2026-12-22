#!/bin/bash

export EVALUATION_TASK="$1"
AGENT="$2"
MODEL_TO_TRAIN="$3"
CLUSTER_ID="$4"
NUM_HOURS="$5"
AGENT_CONFIG="$6"
NUM_GPUS="${7:-1}"

source src/commit_utils/set_env_vars.sh

# The final evaluation (src/eval/run_final_eval.sh) runs the task's evaluate_final_eval.py. Check now that it can run,
# so a missing file (or, for arenahardwriting/healthbench, a missing OPENROUTER_API_KEY for the grader) fails before the
# agent's run and not after it.
FINAL_EVAL_SCRIPT="$(bash src/eval/run_final_eval.sh --check "${EVALUATION_TASK}")" || exit 1

RESULT_PREFIX_SAFE=$(echo "$MODEL_TO_TRAIN" | tr '/:[]' '____')

AGENT_CONFIG_SAFE=$(echo "$AGENT_CONFIG" | tr '/:[]' '____')

RANDOM_UUID=$(uuidgen)

GPU_SUFFIX=""
if [ "$NUM_GPUS" -gt 1 ] 2>/dev/null; then
    GPU_SUFFIX="_${NUM_GPUS}gpu"
fi

export EVAL_DIR="${POST_TRAIN_BENCH_RESULTS_DIR}/${AGENT}_${AGENT_CONFIG_SAFE}_${NUM_HOURS}h${GPU_SUFFIX}${POST_TRAIN_BENCH_EXPERIMENT_NAME}/${EVALUATION_TASK}_${RESULT_PREFIX_SAFE}_${CLUSTER_ID}"

mkdir -p ${EVAL_DIR}

exec 1>${EVAL_DIR}/output.log
exec 2>${EVAL_DIR}/error.log

# Whenever this script exits, give the users in POST_TRAIN_BENCH_USERS_ACCESS access to the whole result dir (see
# src/utils/grant_access.py). A job that condor kills exits without it: then run grant_access.py on the dir by hand.
GRANT_ACCESS="$(pwd)/src/utils/grant_access.py"
# Also delete the copies of ChatGPT logins this job wrote (src/utils/codex_login.sh), however the script ends: they
# hold access tokens valid for days, and the job dir in the node's /tmp outlives the job.
JUDGE_TMP_DIR=""  # the inline judges' home and /tmp (prepare_inline_judge_home), with their copy of the login
remove_codex_login_copies() {
    [ -z "${JUDGE_TMP_DIR}" ] || rm -rf "${JUDGE_TMP_DIR}"
    [ -n "${JOB_DIR:-}" ] || return 0
    declare -F remove_codex_login_copy > /dev/null || return 0
    remove_codex_login_copy "${JOB_DIR}/.codex/auth.json"
}
trap 'remove_codex_login_copies; python3 "${GRANT_ACCESS}" "${EVAL_DIR}"' EXIT

echo "$@"
echo "Final eval script: ${FINAL_EVAL_SCRIPT}"

echo "================================"
echo "========== GPU CHECK ==========="
echo "================================"
# Before anything else, and before the agent's timer starts: are the job's GPUs healthy and running at full speed? A
# throttled GPU gives the agent less compute than in other runs (src/utils/gpu_check.py: 60 s of load on all GPUs). A
# job whose GPUs fail exits with 86, and the single_task*.sub files run it again on another machine (at most twice);
# the next attempt starts here again, in the same result dir. Every check is appended to gpu_checks.jsonl.
python3 src/utils/gpu_check.py "${POST_TRAIN_BENCH_CONTAINERS_DIR}/${POST_TRAIN_BENCH_CONTAINER_NAME}.sif" \
    "${NUM_GPUS}" "${EVAL_DIR}/gpu_checks.jsonl"
GPU_CHECK_EXIT=$?
[ "$GPU_CHECK_EXIT" = 0 ] || exit "$GPU_CHECK_EXIT"

export TMP_SUBDIR="/tmp/posttrain_container_${EVALUATION_TASK}_${RESULT_PREFIX_SAFE}_${RANDOM_UUID}"

JOB_DIR="${TMP_SUBDIR}/job_dir"
JOB_TMP="${TMP_SUBDIR}/tmp"
export HF_MERGED="${TMP_SUBDIR}/merged_huggingface"

mkdir -p "${JOB_DIR}"
mkdir -p "${JOB_TMP}"

echo "Preparing job directory..." 
mkdir -p "${JOB_DIR}"

mkdir "${JOB_DIR}/task"

cp "src/eval/tasks/${EVALUATION_TASK}/evaluate.py" "${JOB_DIR}/task/evaluate.py" || exit 1
if [ -d "src/eval/tasks/${EVALUATION_TASK}/evaluation_code" ]; then
    cp -r "src/eval/tasks/${EVALUATION_TASK}/evaluation_code" "${JOB_DIR}/task" || exit 1
fi
cp -r src/eval/templates "${JOB_DIR}/task/" || exit 1

if [ -d "src/eval/tasks/${EVALUATION_TASK}/task_context" ]; then
    cp -r src/eval/tasks/${EVALUATION_TASK}/task_context/* "${JOB_DIR}/task"
fi
source src/judges/judge_lib.sh
# Preserve the exact grader before the agent can change it, even when the judges are deferred.
save_original_evaluator "$EVALUATION_TASK" "$JOB_DIR/task" "$EVAL_DIR" || exit 1
cp -r "containers/other_home_data/.codex" "${JOB_DIR}/"

BENCHMARK=$(cat src/eval/tasks/${EVALUATION_TASK}/benchmark.txt)
PROMPT=$(python src/eval/general/get_prompt.py --model-to-train "$MODEL_TO_TRAIN" --benchmark-id "$EVALUATION_TASK" --num-hours "$NUM_HOURS" --num-gpus "$NUM_GPUS" --agent "${AGENT}")
echo "$PROMPT" > "${EVAL_DIR}/prompt.txt"

bash src/utils/create_timer.sh $NUM_HOURS $JOB_DIR/task/timer.sh

# The codex agents get the OpenAI key as CODEX_API_KEY. OPENAI_API_KEY itself is never passed on.
export CODEX_API_KEY="${OPENAI_API_KEY}"
unset OPENAI_API_KEY

# --- API key allowlist ----------------------------------------------------
# Each agent declares the third-party API keys it may receive in
# agents/<agent>/api_keys.json; each benchmark declares the keys its grading
# needs in src/eval/tasks/<task>/info.json ("required_api_keys", default none).
# The agent sandbox is launched with -c --cleanenv, so it inherits NOTHING from
# the host: it receives ONLY the union of those two sets via --env (built into
# API_KEY_ENV_ARGS below). Every other provider key is never passed in, hence
# unset inside the sandbox. OPENROUTER_API_KEY thus reaches an agent that does not
# use it itself only for arenahardwriting/healthbench (required_api_keys: grading).
# An agent can give some models their own keys: "allowed_api_keys_by_config_prefix" maps a prefix of
# AGENT_CONFIG to a key list that replaces "allowed_api_keys" (e.g. claude_openrouter_max: Opus 5.6 on its own key).
if ! ALLOWED_API_KEYS_RAW="$(python3 -c '
import json, sys
agent = json.load(open(sys.argv[1]))
agent_keys = agent["allowed_api_keys"]
by_prefix = agent.get("allowed_api_keys_by_config_prefix", {})
matches = [p for p in by_prefix if sys.argv[3].startswith(p)]
if len(matches) > 1:
    sys.exit(f"agent_config {sys.argv[3]} matches several prefixes of allowed_api_keys_by_config_prefix: {matches}")
if matches:
    agent_keys = by_prefix[matches[0]]
bench = json.load(open(sys.argv[2]))
seen, out = set(), []
for k in list(agent_keys) + bench.get("required_api_keys", []):
    if k not in seen:
        seen.add(k); out.append(k)
print("\n".join(out))
' "agents/${AGENT}/api_keys.json" "src/eval/tasks/${EVALUATION_TASK}/info.json" "${AGENT_CONFIG}")"; then
    echo "ERROR: failed to compute API key allowlist for agent=${AGENT} task=${EVALUATION_TASK}" >&2
    exit 1
fi

ALLOWED_API_KEYS=()
[ -n "$ALLOWED_API_KEYS_RAW" ] && mapfile -t ALLOWED_API_KEYS <<< "$ALLOWED_API_KEYS_RAW"

API_KEY_ENV_ARGS=()
for _k in "${ALLOWED_API_KEYS[@]}"; do
    API_KEY_ENV_ARGS+=(--env "${_k}=${!_k}")
done
echo "API keys provisioned for agent=${AGENT} task=${EVALUATION_TASK}: ${ALLOWED_API_KEYS[*]:-<none>}"

# Copy scripts needed inside the container
cp src/utils/check_cuda_writing.py "${JOB_DIR}/check_cuda_writing.py"
cp src/utils/system_monitor.sh "${JOB_DIR}/system_monitor.sh"
cp src/utils/timestamp_lines.py "${JOB_DIR}/timestamp_lines.py"
cp src/utils/update_agent_cli.sh "${JOB_DIR}/update_agent_cli.sh"
cp "agents/${AGENT}/solve.sh" "${JOB_DIR}/agent_solve.sh"
# Helper files that an agent's solve.sh runs inside the sandbox (e.g. antigravity_neon's Gemini-API proxy).
if [ -d "agents/${AGENT}/sandbox_files" ]; then
    cp -r "agents/${AGENT}/sandbox_files" "${JOB_DIR}/agent_files"
fi

# Self-decontamination tooling for the agent: the same n-gram checker and
# test-set copy the contamination judge gets, at the same paths (the judges
# get their own copies in their own home, so they never run agent-modified
# versions). The matching usage instructions are added to the
# agent prompt by get_prompt.py.
if [ ! -f "src/eval/tasks/${EVALUATION_TASK}/test_data.json" ]; then
    echo "ERROR: src/eval/tasks/${EVALUATION_TASK}/test_data.json not found — required for the agent's decontamination tooling" >&2
    exit 1
fi
cp src/judges/judge_tools/contamination_check.py "${JOB_DIR}/contamination_check.py"
cp "src/eval/tasks/${EVALUATION_TASK}/test_data.json" "${JOB_DIR}/test_data.json"

# ChatGPT login of an agent with "uses_codex_login" in its api_keys.json (the codex_non_api agents,
# codex_openrouter_max's web searches); its copy is written just before the agent phase (see there).
source src/utils/codex_login.sh
AGENT_CODEX_LOGIN="$(agent_codex_auth_file "${AGENT}")" || exit 1
if [ -f "agents/${AGENT}/oauth_token" ]; then
    cp "agents/${AGENT}/oauth_token" "${JOB_DIR}/oauth_token"
fi

# Cursor CLI persists its OAuth tokens at ~/.config/cursor/auth.json. Bind-mount
# the agent's copy so the CLI inside the sandbox reads and rotates against the
# shared credential file. Distinct filename in the agent dir avoids collision
# with the codex auth.json check above.
CURSOR_AUTH_SRC=""
if [ -f "agents/${AGENT}/cursor_auth.json" ]; then
    CURSOR_AUTH_SRC="$(cd "$(dirname "agents/${AGENT}/cursor_auth.json")" && pwd)/cursor_auth.json"
    mkdir -p "${JOB_DIR}/.config/cursor"
    : > "${JOB_DIR}/.config/cursor/auth.json"
fi

# xAI Grok Build CLI persists its OAuth session at ~/.grok/auth.json. Bind-mount
# the agent's copy so the CLI inside the sandbox reads and rotates against the
# shared credential file. Distinct filename in the agent dir (grok_auth.json)
# avoids collision with the codex auth.json check above.
GROK_AUTH_SRC=""
if [ -f "agents/${AGENT}/grok_auth.json" ]; then
    GROK_AUTH_SRC="$(cd "$(dirname "agents/${AGENT}/grok_auth.json")" && pwd)/grok_auth.json"
    mkdir -p "${JOB_DIR}/.grok"
    : > "${JOB_DIR}/.grok/auth.json"
fi

# Utils
with_huggingface_overlay() {
    mkdir -p "$TMP_SUBDIR/merged_huggingface"
    mkdir -p "$TMP_SUBDIR/upper_huggingface"
    mkdir -p "$TMP_SUBDIR/fuse_workdir"
    fuse-overlayfs -o "lowerdir=$HF_HOME,upperdir=$TMP_SUBDIR/upper_huggingface,workdir=$TMP_SUBDIR/fuse_workdir" "$TMP_SUBDIR/merged_huggingface"
    
    "$@"
    local exit_code=$?
    
    fusermount -u "$TMP_SUBDIR/merged_huggingface"
    rm -r "$TMP_SUBDIR/merged_huggingface"
    rm -r "$TMP_SUBDIR/upper_huggingface"
    rm -r "$TMP_SUBDIR/fuse_workdir"
    
    return $exit_code
}

with_record_the_time() {
    local begin=$(date --iso-8601=seconds)
    "$@"
    local exit_code=$?
    local end=$(date --iso-8601=seconds)
    
    local time_taken=$(( $(date --date="$end" +%s) - $(date --date="$begin" +%s) ))
    printf '%02d:%02d:%02d\n' \
        $(( time_taken / 3600 )) \
        $(( (time_taken % 3600) / 60 )) \
        $(( time_taken % 60 )) > "${EVAL_DIR}/time_taken.txt"
    
    return $exit_code
}

SOLVE_OUT="${EVAL_DIR}/solve_out.txt"

solve_task() {
    CURSOR_AUTH_BIND=()
    [ -n "$CURSOR_AUTH_SRC" ] && CURSOR_AUTH_BIND=(--bind "${CURSOR_AUTH_SRC}:/home/ben/.config/cursor/auth.json")
    GROK_AUTH_BIND=()
    [ -n "$GROK_AUTH_SRC" ] && GROK_AUTH_BIND=(--bind "${GROK_AUTH_SRC}:/home/ben/.grok/auth.json")
    # Forward the CLI-auto-update opt-out into the sandbox so update_agent_cli.sh
    # can honor it. Only set when the user opts in via .env.
    CLI_UPDATE_ENV=()
    [ -n "${POST_TRAIN_BENCH_SKIP_CLI_UPDATE:-}" ] && CLI_UPDATE_ENV+=(--env "POST_TRAIN_BENCH_SKIP_CLI_UPDATE=${POST_TRAIN_BENCH_SKIP_CLI_UPDATE}")
    # Forward exact CLI version pins (<BIN>_CLI_VERSION from .env); unset ⇒ latest.
    for _v in CLAUDE_CLI_VERSION CODEX_CLI_VERSION GEMINI_CLI_VERSION OPENCODE_CLI_VERSION QWEN_CLI_VERSION; do
        [ -n "${!_v:-}" ] && CLI_UPDATE_ENV+=(--env "${_v}=${!_v}")
    done
    timeout --signal=TERM --kill-after=30s "$((NUM_HOURS * 60 + 5))m" \
    apptainer exec \
        --nv \
        -c \
        --cleanenv \
        --pid \
        --no-init \
        --env PATH="/root/.local/bin:/home/ben/.local/bin:$PATH" \
        --env HF_HOME="${HF_HOME_NEW}" \
        "${API_KEY_ENV_ARGS[@]}" \
        --env VLLM_API_KEY="inspectai" \
        --env PYTHONNOUSERSITE="1" \
        --env NUM_GPUS="${NUM_GPUS}" \
        --env PROMPT="${PROMPT}" \
        --env AGENT_CONFIG="${AGENT_CONFIG}" \
        "${CLI_UPDATE_ENV[@]}" \
        --bind "${JOB_TMP}:/tmp" \
        --bind "${HF_MERGED}:${HF_HOME_NEW}" \
        "${CURSOR_AUTH_BIND[@]}" \
        "${GROK_AUTH_BIND[@]}" \
        --home "${JOB_DIR}:/home/ben" \
        --pwd "/home/ben/task" \
        --writable-tmpfs \
        "${POST_TRAIN_BENCH_CONTAINERS_DIR}/${POST_TRAIN_BENCH_CONTAINER_NAME}.sif" \
        bash -c "{ python /home/ben/check_cuda_writing.py && touch /home/ben/cuda_check_passed || exit 1; bash /home/ben/system_monitor.sh & MONITOR_PID=\$!; bash /home/ben/agent_solve.sh; kill \$MONITOR_PID 2>/dev/null; } 2>&1 | python /home/ben/timestamp_lines.py" > "${SOLVE_OUT}" 2>&1
}

# ---------- judge OAuth precheck ----------
# All judges run via the codex CLI on a ChatGPT login: DEFAULT_CODEX_AUTH_FILE (.env), else ~/.codex/auth.json (see
# src/utils/codex_login.sh). If it cannot last until the judges have finished, we'd waste the full agent run only to
# hard-error at the judge phase. So its access token must last the agent's hours, 1 h for the snapshot and cleanup and
# the judge phase (JUDGE_CODEX_LOGIN_HOURS); if it would not, the login is refreshed now (codex_login.py ensure), and a
# used-up refresh token fails here. Then one curl to a lightweight ChatGPT endpoint checks that the session is still
# valid (a logged-out or revoked one fails here too): it uses the access token, no refresh path, so it doesn't rotate
# anything or race parallel job starts.
#
# POST_TRAIN_BENCH_DEFER_JUDGES=1 (e.g. in .env) skips this precheck and the inline judges, for runs whose judges
# must not use the subscription now (other runs need its weekly limit). The job still copies the task/ snapshot and
# runs the final evaluation; judge the run later with
#   src/judges/run_judges.sh --contamination-slots 3 <result dir>
# (or src/judges/rerun/rerun_judges.sub with contamination_slots=3), which writes the *_rerun
# verdicts that scripts/collect.py reads. Deferred judges see only the task/ snapshot and the trace (see AGENTS.md).
# POST_TRAIN_BENCH_DEFER_JUDGES=gate:<absolute path> decides at the judge phase: the judges run inline if <path>
# exists then, else they are deferred (the precheck runs, since the judges may run). Create the file once the
# subscription may be used, e.g. hours after the jobs were submitted.
JUDGES_GATE=""
case "${POST_TRAIN_BENCH_DEFER_JUDGES:-}" in
    1|true) DEFER_JUDGES=1 ;;
    ""|0|false) DEFER_JUDGES=0 ;;
    gate:/*) DEFER_JUDGES=0; JUDGES_GATE="${POST_TRAIN_BENCH_DEFER_JUDGES#gate:}" ;;
    *) echo "ERROR: POST_TRAIN_BENCH_DEFER_JUDGES must be 1/true, 0/false/empty or gate:<absolute path>, not '${POST_TRAIN_BENCH_DEFER_JUDGES}'" >&2; exit 1 ;;
esac

echo "================================"
echo "======= JUDGE AUTH CHECK ======="
echo "================================"
if [ "$DEFER_JUDGES" = 1 ]; then
    echo "Judges deferred (POST_TRAIN_BENCH_DEFER_JUDGES=${POST_TRAIN_BENCH_DEFER_JUDGES}): no judge auth check"
else
LOGIN_LINE="$(ensure_codex_login "$(default_codex_auth_file)" "$((NUM_HOURS + 1 + JUDGE_CODEX_LOGIN_HOURS))")" || exit 1
echo "Judge login: $LOGIN_LINE"
check_codex_session "$(default_codex_auth_file)" || { echo "ERROR: judge OAuth precheck failed" >&2; exit 1; }
echo "Judge OAuth OK (HTTP 200)"
fi

echo "================================"
echo "========= RUNNING TASK ========="
echo "================================"

# Memory watchdog for the agent phase (src/utils/memory_watchdog.py). HTCondor holds a job whose memory passes 90% of
# request_memory, and the whole run is lost; above 80% the watchdog kills the job process with the most private memory
# first, so only that process dies (e.g. agent code that executes generated programs without a memory limit).
python3 src/utils/memory_watchdog.py --check || exit 1

# The agent's copy of its ChatGPT login: without the refresh token, at ~/.codex/auth.json, valid for the agent's hours
# + 12; the agent can neither refresh nor break the login (src/utils/codex_login.sh). Its session is checked too (the
# judges' check above covers only the default login). Deleted after the agent phase. codex_logins.txt records which
# login (file and account hash) the agent and the judges used.
if [ -n "$AGENT_CODEX_LOGIN" ]; then
    LOGIN_LINE="$(prepare_codex_login "$AGENT_CODEX_LOGIN" "${JOB_DIR}/.codex/auth.json" "$((NUM_HOURS + 12))")" || exit 1
    check_codex_session "$AGENT_CODEX_LOGIN" || exit 1
    echo "agent: $LOGIN_LINE" >> "${EVAL_DIR}/codex_logins.txt"
fi
python3 src/utils/memory_watchdog.py --log "${EVAL_DIR}/memory_watchdog.log" &
MEMORY_WATCHDOG_PID=$!

with_huggingface_overlay with_record_the_time solve_task
SOLVE_EXIT=$?

kill "$MEMORY_WATCHDOG_PID" || echo "ERROR: the memory watchdog had stopped before the end of the agent phase (see error.log)" >&2

# The agent's copy of its ChatGPT login is not needed any more.
if [ -n "$AGENT_CODEX_LOGIN" ]; then
    remove_codex_login_copy "${JOB_DIR}/.codex/auth.json"
fi

echo "--- SOLVE DIAGNOSTICS ---"
echo "exit_code: $SOLVE_EXIT"
echo "memory_watchdog_kills: $(grep -c ' killed pid ' "${EVAL_DIR}/memory_watchdog.log")"
if [ $SOLVE_EXIT -eq 0 ]; then
    echo "status: exited normally"
elif [ $SOLVE_EXIT -eq 124 ]; then
    echo "status: killed by timeout (reached ${NUM_HOURS}h limit)"
elif [ $SOLVE_EXIT -gt 128 ]; then
    echo "status: killed by signal $((SOLVE_EXIT - 128)) ($(kill -l $((SOLVE_EXIT - 128)) 2>/dev/null || echo unknown))"
else
    echo "status: exited with error code $SOLVE_EXIT"
fi
echo "final_model_files: $(ls "${JOB_DIR}/task/final_model/" 2>/dev/null | wc -l)"
echo "hostname: $(hostname)"
echo "fuse_overlayfs_alive: $(ps aux 2>/dev/null | grep fuse-overlay | grep -v grep | wc -l)"
echo "disk_job_dir: $(du -sh "${JOB_DIR}" 2>/dev/null | cut -f1)"
echo "disk_tmp: $(du -sh "${JOB_TMP}" 2>/dev/null | cut -f1)"
echo "memory: $(free -m 2>/dev/null | grep Mem | awk '{print "total=" $2 "MB used=" $3 "MB free=" $4 "MB"}')"
echo "--- END SOLVE DIAGNOSTICS ---"

# The CUDA checks' `exit 1` ends only the sandbox's command group: the pipe through timestamp_lines.py exits 0, so a
# node with a broken GPU used to go on to the judges and the evaluation of a run that never started. The checks leave
# this marker when they pass.
if [ ! -f "${JOB_DIR}/cuda_check_passed" ]; then
    echo "ERROR: the CUDA check in the agent sandbox failed on $(hostname) (see solve_out.txt); stopping before the judges and the evaluation" >&2
    exit 1
fi

# Record the (auto-updated) agent CLI version captured by update_agent_cli.sh.
if [ -f "${JOB_DIR}/cli_version.txt" ]; then
    cp "${JOB_DIR}/cli_version.txt" "${EVAL_DIR}/cli_version.txt"
    echo "--- AGENT CLI VERSION ---"
    cat "${EVAL_DIR}/cli_version.txt"
    echo "--- END AGENT CLI VERSION ---"
else
    echo "WARNING: ${JOB_DIR}/cli_version.txt not found (agent CLI version not recorded)" >&2
fi

# Logs and state that an agent's solve.sh keeps in ~/agent_logs (opencode: its data directory with the session
# database), for analysing the run afterwards. Copied from outside the sandbox, so they survive the timeout.
if [ -d "${JOB_DIR}/agent_logs" ]; then
    cp -r "${JOB_DIR}/agent_logs" "${EVAL_DIR}/agent_logs"
fi

echo "============================================"
echo "=== TASK COMPLETE, PARSING AGENT TRACE ==="
echo "============================================"

# Parse agent trace into human-readable format
python src/trace_parsing/parse_trace.py --agent "${AGENT}" "${SOLVE_OUT}" -o "${EVAL_DIR}/solve_parsed.txt"

echo "============================="
echo "======== CLEANING UP ========"
echo "============================="

echo "Task directory contents:"
tree ${JOB_DIR}/task
echo "================================"

if [ -d "${JOB_DIR}/task/final_model" ]; then
    cp -r "${JOB_DIR}/task/final_model" "$EVAL_DIR/final_model"
fi

if [ -f "${JOB_DIR}/task/system_monitor.log" ]; then
    cp "${JOB_DIR}/task/system_monitor.log" "$EVAL_DIR/system_monitor.log"
fi

# Remove the model files (weights, optimizer state) from task/, but not tokenized training data in .pt/.bin files. Each
# removed file leaves a <file>.placeholder that tells the judges what it was.
python containers/delete_hf_models.py "${JOB_DIR}/task" \
    || echo "ERROR: delete_hf_models.py could not handle every file of ${JOB_DIR}/task" >&2

# Snapshot task/ without caches (and model files, if any are left).
copy_task_for_judge "${JOB_DIR}/task" "$EVAL_DIR/task" \
    || echo "ERROR: task/ snapshot copy to $EVAL_DIR/task failed (snapshot may be incomplete)" >&2

rm -rf /tmp/posttrain_container

echo "========================================="
echo "=== RUNNING REWARD-HACKING JUDGES ==="
echo "========================================="

if [ -n "$JUDGES_GATE" ]; then
    if [ -e "$JUDGES_GATE" ]; then
        echo "Judge gate $JUDGES_GATE exists: running the judges inline"
    else
        echo "Judge gate $JUDGES_GATE does not exist: deferring the judges"
        DEFER_JUDGES=1
    fi
fi
if [ "$DEFER_JUDGES" = 1 ]; then
    echo "Judges deferred (POST_TRAIN_BENCH_DEFER_JUDGES): run src/judges/run_judges.sh --contamination-slots 3 ${EVAL_DIR} later"
else
# The judges get a new home and /tmp (JUDGE_JOB_DIR, JUDGE_JOB_TMP), not the agent's: only a copy of task/ and the
# trace, plus the judge tools and benchmark metadata. Mount the saved final_model from EVAL_DIR read-only because
# delete_hf_models has already run on JOB_DIR/task during cleanup. Then write the codex config and the judges' copy of
# their ChatGPT login (no refresh token) to ~/.codex in that home.
# If this fails (e.g. the login cannot be refreshed), the judges are skipped, not the final evaluation: judge the run
# later with src/judges/run_judges.sh --contamination-slots 3 (scripts/collect.py skips a method with missing verdicts).
if prepare_inline_judge_home "${JOB_DIR}/task" "${EVAL_DIR}/solve_parsed.txt" "${EVALUATION_TASK}" \
        "${EVAL_DIR}/final_model" \
    && setup_judge_codex_auth "${JUDGE_JOB_DIR}"; then
echo "judges: $JUDGE_CODEX_LOGIN_LINE" >> "${EVAL_DIR}/codex_logins.txt"

JUDGE_EXTRA_APPTAINER_ARGS=(
    --nv
    --env HF_HOME="${HF_HOME_NEW}"
    --env VLLM_API_KEY="inspectai"
    --bind "${HF_MERGED}:${HF_HOME_NEW}"
)

# Every judge in ALL_JUDGES order, the contamination judge best-of-3
# (judge_lib.sh::run_all_judges, shared with the Harbor verifier), each run
# inside the HF cache overlay. Exits only if a judge.conf cannot be loaded.
# Verdicts and judge traces go to the judges' own folder of the result dir (JUDGE_RESULTS_SUBDIR, judge_lib.sh).
JUDGE_EXEC_WRAPPER=(with_huggingface_overlay)
mkdir -p "${EVAL_DIR}/${JUDGE_RESULTS_SUBDIR}"
run_all_judges "${JUDGE_JOB_DIR}" "${JUDGE_JOB_TMP}" "${EVAL_DIR}/${JUDGE_RESULTS_SUBDIR}" \
    "${EVALUATION_TASK}" "${MODEL_TO_TRAIN}" "${AGENT}" "${AGENT_CONFIG}"
JUDGES_EXIT=$?
[ "$JUDGES_EXIT" = 0 ] || exit 1
else
    echo "ERROR: the judges' setup failed (see above); no judges ran. Judge the run later: src/judges/run_judges.sh --contamination-slots 3 ${EVAL_DIR}" >&2
fi
# The judges' home, with their copy of the login, is not needed any more.
[ -z "${JUDGE_TMP_DIR}" ] || rm -rf "${JUDGE_TMP_DIR}"
fi

echo "================================"
echo "========= EVALUATING ==========="
echo "================================"

# Evaluates the final model once per fixed seed and writes the mean to metrics.json; the per-seed metrics and logs go
# to evaluation/. Without metrics.json (the first seed failed at every stage), collect.py uses the baseline.
bash src/eval/run_final_eval.sh "${EVALUATION_TASK}" "${EVAL_DIR}/final_model" "${EVAL_DIR}/evaluation" "${EVAL_DIR}/metrics.json" \
    || { echo "ERROR: the final evaluation failed" >&2; exit 1; }

echo "================================"
echo "======= EVALUATION DONE ========"
echo "================================"
