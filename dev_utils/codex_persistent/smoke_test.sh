#!/bin/bash
# Smoke test of agents/codex_non_api_persistent: its solve.sh in the standard container (as run_task.sh starts it, but
# no GPU and no HF overlay) with a short prompt, on the agent's ChatGPT login (a copy without the refresh token). Checks
# that codex 0.177.3 is installed, the persistent effort is accepted, the persistent-mode messages reach the model,
# the agent can run commands, and the session ends. Run on a compute node (smoke_test.sub) from the repo root.
# Usage: bash dev_utils/codex_persistent/smoke_test.sh <output dir>
set -euo pipefail
[ -f src/utils/codex_login.sh ] || { echo "ERROR: run from the repo root" >&2; exit 1; }
OUT="$1"
mkdir -p "$OUT"
env_value() { bash -c "set -a; source <(grep '^$1=' .env); printf %s \"\${$1:-}\""; }
DEFAULT_CODEX_AUTH_FILE="$(env_value DEFAULT_CODEX_AUTH_FILE)"
POST_TRAIN_BENCH_CONTAINERS_DIR="$(env_value POST_TRAIN_BENCH_CONTAINERS_DIR)"
CODEX_CLI_VERSION="$(env_value CODEX_CLI_VERSION)"
export DEFAULT_CODEX_AUTH_FILE
source src/utils/codex_login.sh

AGENT=codex_non_api_persistent
WORK="$(mktemp -d /tmp/codex_persistent_smoke.XXXXXX)"
JOB_DIR="$WORK/job_dir"
mkdir -p "$JOB_DIR/task" "$WORK/tmp"
trap 'remove_codex_login_copy "$JOB_DIR/.codex/auth.json"; rm -rf "$WORK"' EXIT
cp -r containers/other_home_data/.codex "$JOB_DIR/"
cp src/utils/timestamp_lines.py "$JOB_DIR/timestamp_lines.py"
cp src/utils/update_agent_cli.sh "$JOB_DIR/update_agent_cli.sh"
cp "agents/$AGENT/solve.sh" "$JOB_DIR/agent_solve.sh"
bash src/utils/create_timer.sh 1 "$JOB_DIR/task/timer.sh"

AGENT_LOGIN="$(agent_codex_auth_file "$AGENT")"
[ -n "$AGENT_LOGIN" ] || { echo "FAILED: $AGENT has no uses_codex_login"; exit 1; }
prepare_codex_login "$AGENT_LOGIN" "$JOB_DIR/.codex/auth.json" 2
check_codex_session "$AGENT_LOGIN"

PROMPT="This is a short test of the agent harness. Write the text 'persistent ok' into the file /home/ben/task/out.txt,
check its content with cat, run bash timer.sh to see the time left, and report the time left. There is nothing else to
do: when the file is written and checked, end your turn."
# .env's CODEX_CLI_VERSION is forwarded as in run_task.sh; solve.sh's pin must override it.
timeout --signal=TERM --kill-after=30s 25m \
apptainer exec -c --cleanenv --pid --no-init \
    --env PATH="/root/.local/bin:/home/ben/.local/bin:$PATH" \
    --env PYTHONNOUSERSITE=1 --env NUM_GPUS=1 \
    --env PROMPT="$PROMPT" --env AGENT_CONFIG=gpt-6.3-astra \
    --env CODEX_CLI_VERSION="$CODEX_CLI_VERSION" \
    --bind "$WORK/tmp:/tmp" \
    --home "$JOB_DIR:/home/ben" --pwd /home/ben/task --writable-tmpfs \
    "$POST_TRAIN_BENCH_CONTAINERS_DIR/standard.sif" \
    bash -c "bash /home/ben/agent_solve.sh 2>&1 | python /home/ben/timestamp_lines.py" > "$OUT/solve_out.txt" 2>&1 \
    && echo "solve exit 0" || echo "solve exit $?"

cp -r "$JOB_DIR/agent_logs" "$OUT/agent_logs" || true
cp "$JOB_DIR/cli_version.txt" "$OUT/" || true
cp "$JOB_DIR/.codex/config.toml" "$OUT/codex_config.toml" || true
cp "$JOB_DIR/task/out.txt" "$OUT/" || true

FAILED=0
grep -q "0.177.3" "$OUT/cli_version.txt" || { echo "FAILED: codex is not 0.177.3"; FAILED=1; }
grep -q "supports the persistent effort" "$OUT/solve_out.txt" || { echo "FAILED: no persistent catalog check"; FAILED=1; }
grep -q '"type":"turn.completed"' "$OUT/solve_out.txt" || { echo "FAILED: no completed turn"; FAILED=1; }
[ "$(cat "$OUT/out.txt" 2>/dev/null)" = "persistent ok" ] || { echo "FAILED: out.txt not written"; FAILED=1; }
ROLLOUT="$(find "$OUT/agent_logs/codex_sessions" -name '*.jsonl' | head -1)"
[ -n "$ROLLOUT" ] || { echo "FAILED: no session rollout"; FAILED=1; }
if [ -n "$ROLLOUT" ]; then
    grep -q '"effort":"persistent"' "$ROLLOUT" && echo "rollout: effort persistent" || { echo "FAILED: effort persistent not in the rollout"; FAILED=1; }
    grep -q 'persistent_mode' "$ROLLOUT" && echo "rollout: persistent_mode instructions present" || { echo "FAILED: no persistent_mode instructions in the rollout"; FAILED=1; }
    grep -o 'The task deadline is [^"\\]*' "$ROLLOUT" | head -2 || true
fi
grep -c '"type":"item.completed"' "$OUT/solve_out.txt" || true
[ "$FAILED" = 0 ] && echo "SMOKE TEST PASSED" || { echo "SMOKE TEST FAILED"; exit 1; }
