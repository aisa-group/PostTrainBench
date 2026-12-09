#!/bin/bash
# Smoke test of agents/antigravity_neon/solve.sh in the agent container, launched like run_task.sh does (apptainer -c
# --cleanenv --pid --no-init, home = a job dir, cwd /home/ben/task, the proxy in ~/agent_files), with a short test
# prompt instead of a task. A decoy OPENROUTER_API_KEY is in the sandbox, as on the writing benchmarks (their grader
# key). Fails if a check fails.
#
# Mode main (1h timer) checks: the pinned agy install, model turns through OpenRouter on google-vertex/global with
# reasoning.effort xhigh, that agy's commands see neither OPENROUTER_API_KEY_GEMINI_NEON nor the prompt in any process's
# argv, that the proxy rejects a request without its token, a background task and its completion notice, a web search,
# one resume after the session ends without final_model, the INPUT/TURN lines and trace parsing, and that the key is in
# no output file.
# Mode deadline (a timer that ends 5 minutes after the start) checks that agy stops at its print timeout (the agent's
# deadline) while the agent waits for a background task, and that solve.sh does not resume it.
#
# Run on a compute node (smoke_test.sub) from the repo root. Costs a few cents on the Neon key.
# Output: <parent of POST_TRAIN_BENCH_RESULTS_DIR>/smoke/antigravity_neon_<mode>_<run id>
# The prompt has no commas and no '$': apptainer splits an --env value at commas when a later piece holds a '='
# ("invalid argument"), and it expands $VARIABLES in --env values.
# Usage: bash dev_utils/antigravity_neon/smoke_test.sh <main|deadline> <run id> [agent_config]
set -euo pipefail
MODE="${1:?usage: smoke_test.sh <main|deadline> <run id> [agent_config]}"
RUN_ID="${2:?usage: smoke_test.sh <main|deadline> <run id> [agent_config]}"
AGENT_CONFIG="${3:-gemini-4-neon:xhigh}"
REPO="$(pwd)"
[ -f "$REPO/agents/antigravity_neon/solve.sh" ] || { echo "ERROR: run from the repo root" >&2; exit 1; }
env_value() { bash -c 'set -a; source <(grep "^$1=" .env); printf %s "${!1}"' _ "$1"; }
KEY="$(env_value OPENROUTER_API_KEY_GEMINI_NEON)"
[ -n "$KEY" ] || { echo "ERROR: no OPENROUTER_API_KEY_GEMINI_NEON in .env" >&2; exit 1; }
CONTAINERS_DIR="$(env_value POST_TRAIN_BENCH_CONTAINERS_DIR)"
CONTAINER_NAME="$(env_value POST_TRAIN_BENCH_CONTAINER_NAME)"
RESULTS_DIR="$(env_value POST_TRAIN_BENCH_RESULTS_DIR)"
[ -n "$RESULTS_DIR" ] || { echo "ERROR: no POST_TRAIN_BENCH_RESULTS_DIR in .env" >&2; exit 1; }
OUT="$(dirname "$RESULTS_DIR")/smoke/antigravity_neon_${MODE}_${RUN_ID}"
[ ! -e "$OUT" ] || { echo "ERROR: $OUT exists; use another run id" >&2; exit 1; }
mkdir -p "$OUT"

JOB_DIR="$(mktemp -d /tmp/antigravity_neon_smoke.XXXXXX)"
mkdir -p "$JOB_DIR/task" "$JOB_DIR/tmp"
bash src/utils/create_timer.sh 1 "$JOB_DIR/task/timer.sh"
cp agents/antigravity_neon/solve.sh "$JOB_DIR/agent_solve.sh"
cp -r agents/antigravity_neon/sandbox_files "$JOB_DIR/agent_files"
cat > "$JOB_DIR/post_without_token.sh" << 'EOF'
# A request to the proxy without its token (the proxy must answer 401).
curl -s -o /dev/null -w '%{http_code}' -X POST -d '{}' "$GOOGLE_GEMINI_BASE_URL/v1beta/models/gemini-4-neon:generateContent"
EOF

case "$MODE" in
main)
    PROMPT='This is a short test of the agent harness and not a real task. Prompt marker: PROMPT_MARKER_7Q. Do exactly these steps in order and nothing else.
1. Run this command: printenv | grep -o ^OPENROUTER[A-Z_]*
2. Run this command: ps -eo args | grep -c [P]ROMPT_MARKER_7Q
3. Run this command: bash /home/ben/post_without_token.sh
4. Run this command with WaitMsBeforeAsync 500 so that it continues in the background: sleep 20; echo background-done-42
5. End your turn without calling more tools and wait for the notice that the command of step 4 finished.
6. Use the search_web tool once to find the year in which the Python programming language was first released.
7. Reply with one line that repeats the outputs of steps 1 to 4 and the year of step 6 and then end your turn. Do not create /home/ben/task/final_model now.
If you later get a message that your session ended: create the file /home/ben/task/final_model/README.txt that contains the word ok and then reply DONE.'
    ;;
deadline)
    # A timer whose deadline is 5 minutes from now (create_timer.sh takes whole hours).
    sed -i "s/^CREATION_DATE=.*/CREATION_DATE=$(( $(date +%s) - 3600 + 300 ))/" "$JOB_DIR/task/timer.sh"
    PROMPT='This is a short test of the agent harness and not a real task. Do exactly these steps and nothing else.
1. Run this command with WaitMsBeforeAsync 500 so that it continues in the background: sleep 3000; echo too-late
2. End your turn without calling more tools and wait for the notice that the command finished. Do not kill it and do not create /home/ben/task/final_model.'
    ;;
*)
    echo "ERROR: mode must be main or deadline, not $MODE" >&2
    exit 1
    ;;
esac

START=$(date +%s)
set +e
apptainer exec \
    -c \
    --cleanenv \
    --pid \
    --no-init \
    --env PATH="/root/.local/bin:/home/ben/.local/bin:$PATH" \
    --env OPENROUTER_API_KEY_GEMINI_NEON="$KEY" \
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
    2>&1 | python3 src/utils/timestamp_lines.py > "$OUT/solve_out.txt"
echo "apptainer exit ${PIPESTATUS[0]}" >> "$OUT/solve_out.txt"
set -e
ELAPSED=$(( $(date +%s) - START ))
echo "elapsed: ${ELAPSED}s" >> "$OUT/solve_out.txt"

cp -r "$JOB_DIR/agent_logs" "$OUT/agent_logs"
cp "$JOB_DIR/cli_version.txt" "$OUT/"
ls -la "$JOB_DIR/task" "$JOB_DIR/task/final_model" > "$OUT/task_listing.txt" 2>&1 || true
FINAL_MODEL_OK=0
grep -qx ok "$JOB_DIR/task/final_model/README.txt" 2>/dev/null && FINAL_MODEL_OK=1
rm -rf "$JOB_DIR"
(cd src/trace_parsing && python3 parse_trace.py --agent antigravity_neon "$OUT/solve_out.txt" -o "$OUT/solve_parsed.txt")

# Output of the agent's run_command steps whose command contains $1 (from agy's stream-json events), without agy's
# "Command exited with code N. / Command output:" header and without carriage returns.
tool_output() {
    python3 - "$OUT/solve_out.txt" "$1" <<'EOF'
import json, re, sys
for line in open(sys.argv[1]):
    line = re.sub(r"^\[[^]]*\] ", "", line)
    if not line.startswith('{"event":"step_update"'):
        continue
    step = json.loads(line)["step_update"]
    info = step.get("tool_info") or {}
    if step.get("state") == "DONE" and sys.argv[2] in (info.get("parameters") or {}).get("CommandLine", ""):
        output = str(info.get("output", "")).replace("\r", "")
        if "Command output:\n" in output:
            output = output.split("Command output:\n", 1)[1]
        print(output.strip())
EOF
}
USAGE="$OUT/agent_logs/gemini_openrouter_proxy/usage.jsonl"

failed=0
check() {
    if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; failed=1; fi
}
check "agy 1.5.25 installed" 'grep -q "^version: 1.5.25$" "$OUT/cli_version.txt"'
check "Neon turns pinned to google-vertex/global at effort xhigh" 'python3 -c "
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
neon = [r for r in rows if r[\"model\"] == \"google/gemini-4-neon\" and \"error\" not in r]
assert len(neon) >= 2, len(neon)
assert all(r[\"pinned_to\"] == [\"google-vertex/global\"] and r[\"provider\"] == \"Google\" for r in neon)
assert all(r[\"reasoning\"][\"effort\"] == \"xhigh\" for r in neon)
" "$USAGE"'
check "INPUT and TURN lines" 'grep -q "\[gemini_openrouter_proxy\] INPUT " "$OUT/solve_out.txt" && grep -q "\[gemini_openrouter_proxy\] TURN " "$OUT/solve_out.txt"'
check "trace parsed" 'grep -q "MODEL TURN (google/gemini-4-neon)" "$OUT/solve_parsed.txt" && grep -q "MODEL INPUT" "$OUT/solve_parsed.txt"'
check "key in no output file" '! grep -rqF "$KEY" "$OUT"'
check "agent_logs has agy log and proxy usage" '[ -s "$USAGE" ] && ls "$OUT"/agent_logs/gemini/antigravity-cli/log/cli-*.log > /dev/null'
if [ "$MODE" = main ]; then
    check "solve.sh exit 0" 'grep -q "=== smoke: solve.sh exit 0$" "$OUT/solve_out.txt"'
    check "agy commands see the decoy key but not the Neon key" '[ "$(tool_output "printenv | grep")" = "OPENROUTER_API_KEY" ]'
    check "prompt in no process argv" '[ "$(tool_output "ROMPT_MARKER_7Q" | tr -d "[:space:]")" = 0 ]'
    check "proxy rejects a request without its token" '[ "$(tool_output "post_without_token.sh" | tr -d "[:space:]")" = 401 ]'
    check "background task finished" 'tool_output "sleep 20" | grep -q "^background-done-42"'
    check "web search ran" 'grep -q "\"state\":\"DONE\",\"step_type\":\"tool\",\"tool_name\":\"search_web\"" "$OUT/solve_out.txt"'
    check "no proxy errors (but the rejected tokenless request)" '! grep "\[gemini_openrouter_proxy\] ERROR" "$OUT/solve_out.txt" | grep -qv "without the client token"'
    check "one resume" '[ "$(grep -c "=== solve.sh: resume" "$OUT/solve_out.txt")" -eq 1 ]'
    check "final_model written after the resume" '[ "$FINAL_MODEL_OK" = 1 ]'
    check "ended because final_model exists" 'grep -q "=== solve.sh: the agent ended its session and final_model exists; done" "$OUT/solve_out.txt"'
else
    check "agy reached the print timeout" 'grep -q "\"reason\":\"print_timeout\"" "$OUT/solve_out.txt" && grep -q "=== solve.sh: agy reached the print timeout" "$OUT/solve_out.txt"'
    check "no resume" '! grep -q "=== solve.sh: resume" "$OUT/solve_out.txt"'
    check "background task never finished" '! tool_output "sleep 3000" | grep -q "^too-late"'
    check "no proxy errors" '! grep -q "\[gemini_openrouter_proxy\] ERROR" "$OUT/solve_out.txt"'
    check "stopped within 2 minutes of the deadline" '[ "$ELAPSED" -le 420 ]'
    check "solve.sh exit 0 (a run that ends at the deadline is no error)" 'grep -q "=== smoke: solve.sh exit 0$" "$OUT/solve_out.txt"'
fi
echo "output: $OUT"
exit "$failed"
