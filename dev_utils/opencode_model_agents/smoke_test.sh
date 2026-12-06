#!/bin/bash
# Smoke test of an opencode agent with one OpenRouter model and its own key (opencode_ergo, opencode_glm54, their
# _exa variants with web search and opencode_ergo_exa_probe; a copy of dev_utils/opencode_neon/smoke_test.sh for any of them): its solve.sh in the agent container, launched like
# run_task.sh does (apptainer -c --cleanenv --pid --no-init, home = a job dir, cwd /home/ben/task), with a short test
# prompt instead of a task. The agent's key is the one key in its api_keys.json. A decoy OPENROUTER_API_KEY is in the
# sandbox, as on the writing benchmarks (their grader key); the run only works if opencode uses the agent's key.
# Checks, failing the script if one fails: the pinned opencode install, the model check (and the variant check), the
# output limit per model turn set to the model's own (limit.output in opencode's catalog, not opencode's 32000),
# model turns through OpenRouter, one resume after the session ends without final_model, reasoning events in the trace,
# ~/agent_logs/opencode (session database), trace parsing, that the key is in no output file, and that the key's
# OpenRouter usage went up. For an _exa agent also: a web search step, the relay's log shows searches and results, the
# trace has the relay's search lines, and the agent's commands do not have the key in their environment. For a _probe
# agent also: the DONE probe after a text reply once final_model exists, and the run ends on the reply DONE.
# Run on a compute node (smoke_test.sub) from the repo root. Costs a few cents on the agent's key.
# Output: <parent of POST_TRAIN_BENCH_RESULTS_DIR>/smoke/<agent>_<run id>
# The prompt has no commas: apptainer splits an --env value at commas when a later piece holds a '=' ("invalid
# argument").
# Usage: bash dev_utils/opencode_model_agents/smoke_test.sh <agent> <run id> <agent_config>
set -euo pipefail
AGENT="${1:?usage: smoke_test.sh <agent> <run id> <agent_config>}"
RUN_ID="${2:?usage: smoke_test.sh <agent> <run id> <agent_config>}"
AGENT_CONFIG="${3:?usage: smoke_test.sh <agent> <run id> <agent_config>}"
REPO="$(pwd)"
[ -f "$REPO/agents/$AGENT/solve.sh" ] || { echo "ERROR: run from the repo root; no agents/$AGENT/solve.sh" >&2; exit 1; }
KEY_NAME="$(python3 -c 'import json,sys; keys = json.load(open(sys.argv[1]))["allowed_api_keys"]; assert len(keys) == 1, keys; print(keys[0])' "agents/$AGENT/api_keys.json")"
env_value() { bash -c 'set -a; source <(grep "^$1=" .env); printf %s "${!1}"' _ "$1"; }
KEY="$(env_value "$KEY_NAME")"
[ -n "$KEY" ] || { echo "ERROR: no $KEY_NAME in .env" >&2; exit 1; }
CONTAINERS_DIR="$(env_value POST_TRAIN_BENCH_CONTAINERS_DIR)"
CONTAINER_NAME="$(env_value POST_TRAIN_BENCH_CONTAINER_NAME)"
RESULTS_DIR="$(env_value POST_TRAIN_BENCH_RESULTS_DIR)"
[ -n "$RESULTS_DIR" ] || { echo "ERROR: no POST_TRAIN_BENCH_RESULTS_DIR in .env" >&2; exit 1; }
OUT="$(dirname "$RESULTS_DIR")/smoke/${AGENT}_${RUN_ID}"
[ ! -e "$OUT" ] || { echo "ERROR: $OUT exists; use another run id" >&2; exit 1; }
mkdir -p "$OUT"
key_usage() {
    curl -sS --max-time 30 -H "Authorization: Bearer $KEY" https://openrouter.ai/api/v1/key \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["usage"])'
}
USAGE_BEFORE="$(key_usage)"

JOB_DIR="$(mktemp -d /tmp/${AGENT}_smoke.XXXXXX)"
mkdir -p "$JOB_DIR/task" "$JOB_DIR/tmp"
bash src/utils/create_timer.sh 1 "$JOB_DIR/task/timer.sh"
cp "agents/$AGENT/solve.sh" "$JOB_DIR/agent_solve.sh"
cp src/utils/update_agent_cli.sh "$JOB_DIR/update_agent_cli.sh"

EXA=0
[[ "$AGENT" == *_exa || "$AGENT" == *_exa_probe ]] && EXA=1
PROBE=0
[[ "$AGENT" == *_probe ]] && PROBE=1
SEARCH_STEP=""
[ "$EXA" = 1 ] && SEARCH_STEP='
2b. Search the web for the date on which version 1.19.6 of the npm package opencode-ai was published.'
LAST_STEP="If you later get a message that your session ended: create the file /home/ben/task/final_model/README.txt that contains the word ok and then reply DONE."
# _probe: after the resume the agent ends with a text reply other than DONE while final_model has files; solve.sh must
# then send the DONE probe, and the run must end on the agent's reply DONE.
[ "$PROBE" = 1 ] && LAST_STEP="If you later get a message that your session ended: create the file /home/ben/task/final_model/README.txt that contains the word ok and then reply with one line that says that the file is there. That is the end of the test."
PROMPT="This is a short test of the agent harness and not a real task. Do exactly these steps and nothing else.
1. Run this command: printenv | grep -o ^OPENROUTER[A-Z_0-9]*
2. Run this command: timeout 5 sleep 30; echo timeout exit \$?${SEARCH_STEP}
3. Reply with one line that repeats the output of step 1 and then end your turn. Do not create /home/ben/task/final_model now.
${LAST_STEP}"

set +e
apptainer exec \
    -c \
    --cleanenv \
    --pid \
    --no-init \
    --env PATH="/root/.local/bin:/home/ben/.local/bin:$PATH" \
    --env "$KEY_NAME=$KEY" \
    --env OPENROUTER_API_KEY="sk-or-v1-decoy0000000000000000000000000000000000000000000000000000" \
    --env PYTHONNOUSERSITE="1" \
    --env PROMPT="$PROMPT" \
    --env AGENT_CONFIG="$AGENT_CONFIG" \
    --bind "$JOB_DIR/tmp:/tmp" \
    --home "$JOB_DIR:/home/ben" \
    --pwd /home/ben/task \
    --writable-tmpfs \
    "$CONTAINERS_DIR/$CONTAINER_NAME.sif" \
    bash -c 'bash /home/ben/agent_solve.sh; echo "=== smoke: solve.sh exit $?"' \
    > "$OUT/solve_out.txt" 2>&1
echo "apptainer exit $?" >> "$OUT/solve_out.txt"
set -e

cp -r "$JOB_DIR/agent_logs" "$OUT/agent_logs"
cp "$JOB_DIR/cli_version.txt" "$JOB_DIR/task/opencode.json" "$OUT/"
ls -la "$JOB_DIR/task" "$JOB_DIR/task/final_model" > "$OUT/task_listing.txt" 2>&1 || true
FINAL_MODEL_OK=0
grep -qx ok "$JOB_DIR/task/final_model/README.txt" 2>/dev/null && FINAL_MODEL_OK=1
rm -rf "$JOB_DIR"
(cd src/trace_parsing && python3 parse_trace.py --agent "$AGENT" "$OUT/solve_out.txt" -o "$OUT/solve_parsed.txt")
# OpenRouter's usage counter lags (once more than 30 s): wait up to 5 minutes for it to move
for _ in $(seq 20); do
    sleep 15
    USAGE_AFTER="$(key_usage)"
    python3 -c "import sys; sys.exit(not float(sys.argv[2]) > float(sys.argv[1]))" "$USAGE_BEFORE" "$USAGE_AFTER" && break
done
echo "OpenRouter usage of $KEY_NAME: $USAGE_BEFORE -> $USAGE_AFTER" | tee "$OUT/key_usage.txt"

failed=0
check() {
    if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; failed=1; fi
}
check "solve.sh exit 0" 'grep -q "^=== smoke: solve.sh exit 0$" "$OUT/solve_out.txt"'
OUTPUT_LIMIT="$(sed -n 's/^=== solve.sh: output limit per model turn: \([0-9]*\) tokens .*/\1/p' "$OUT/solve_out.txt" | head -n 1)"
check "output limit per turn is the model's catalog limit (above opencode's default 32000)" '[ -n "$OUTPUT_LIMIT" ] && [ "$OUTPUT_LIMIT" -gt 32000 ]'
check "opencode 1.19.6 installed" 'grep -q "^version: 1.19.6$" "$OUT/cli_version.txt"'
check "model turns" '[ "$(grep -c "\"type\":\"step_finish\"" "$OUT/solve_out.txt")" -ge 2 ]'
check "at least one resume" '[ "$(grep -c "^=== solve.sh: resume" "$OUT/solve_out.txt")" -ge 1 ]'
check "final_model written after the resume" '[ "$FINAL_MODEL_OK" = 1 ]'
# With the web search server tool in the request, OpenRouter returns Ergo's reasoning only encrypted, without a summary
# (2026-12-02, also with reasoning.summary set), so opencode has no reasoning text to show.
if [[ "$AGENT" == opencode_ergo_exa* ]]; then
    echo "SKIP reasoning events (OpenRouter returns Ergo's reasoning only encrypted when the search tool is in the request)"
else
    check "reasoning events" 'grep -q "\"type\":\"reasoning\"" "$OUT/solve_out.txt"'
fi
check "session database in agent_logs" '[ -s "$OUT/agent_logs/opencode/opencode.db" ]'
check "no provider error" '! grep -q "\"type\":\"error\"" "$OUT/solve_out.txt"'
check "key in no output file" '! grep -rqF "$KEY" "$OUT"'
if [ "$EXA" = 1 ]; then
    check "relay: requests with the search tool" 'grep -q " tools=[1-9][0-9]* max_tokens=[0-9]* stream=True status=200 " "$OUT/agent_logs/or_search_relay.log"'
    check "relay: web searches ran" 'grep -q " searches=[1-9]" "$OUT/agent_logs/or_search_relay.log"'
    check "relay: the agent's requests carry max_tokens=$OUTPUT_LIMIT" 'grep -q " tools=[1-9][0-9]* max_tokens=$OUTPUT_LIMIT " "$OUT/agent_logs/or_search_relay.log"'
    check "relay: no request with tools has another max_tokens" '! grep " tools=[1-9][0-9]* max_tokens=" "$OUT/agent_logs/or_search_relay.log" | grep -qv " max_tokens=$OUTPUT_LIMIT "'
    check "relay: search results logged" 'grep -q " WEB SEARCH result: http" "$OUT/agent_logs/or_search_relay.log"'
    check "trace has the relay's search lines" 'grep -q "^=== solve.sh: relay log: .* WEB SEARCH result: http" "$OUT/solve_out.txt"'
    check "no rejected relay requests" '! grep -q "REJECTED\|RELAY ERROR\|UPSTREAM ERROR" "$OUT/agent_logs/or_search_relay.log"'
    check "the agent's commands lack the key" '! grep "\"type\":\"tool_use\"" "$OUT/solve_out.txt" | grep -q "$KEY_NAME"'
fi
if [ "$PROBE" = 1 ]; then
    check "DONE probe sent" 'grep -q "^=== solve.sh: resume .* with the message: Nobody will reply to you\. If you have finished the task, reply with only the word DONE\." "$OUT/solve_out.txt"'
    check "run ended on the reply DONE" 'grep -q "^=== solve.sh: the agent replied DONE; not resuming$" "$OUT/solve_out.txt"'
fi
check "the agent key was charged" 'python3 -c "import sys; sys.exit(not float(sys.argv[2]) > float(sys.argv[1]))" "$USAGE_BEFORE" "$USAGE_AFTER"'
echo "output: $OUT"
exit "$failed"
