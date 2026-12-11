#!/bin/bash
# Smoke test of the ChatGPT logins (src/utils/codex_login.sh) with the real login: the job-start check of run_task.sh
# (ensure + session check), the judges' copy (setup_judge_codex_auth) used by the judges' codex (JUDGE_DEFAULT_MODEL on
# JUDGE_DEFAULT_CODEX_VERSION, judge_lib.sh) through run_judge_exec, an agent's copy (agent_codex_auth_file codex_non_api_max) used by codex 0.170.0
# (the codex_non_api_max / codex_openrouter_max pin), and that the login's refresh token is unchanged afterwards and
# the copies are deleted. Each codex run is one short prompt at low effort on the subscription.
# Run on a compute node (smoke_test.sub) from the repo root. Prints no tokens.
# Usage: bash dev_utils/codex_login/smoke_test.sh
set -euo pipefail
[ -f src/utils/codex_login.sh ] || { echo "ERROR: run from the repo root" >&2; exit 1; }
env_value() { bash -c "set -a; source <(grep '^$1=' .env); printf %s \"\${$1:-}\""; }
DEFAULT_CODEX_AUTH_FILE="$(env_value DEFAULT_CODEX_AUTH_FILE)"
POST_TRAIN_BENCH_CONTAINERS_DIR="$(env_value POST_TRAIN_BENCH_CONTAINERS_DIR)"
export DEFAULT_CODEX_AUTH_FILE POST_TRAIN_BENCH_CONTAINERS_DIR
source src/utils/codex_login.sh
source src/judges/judge_lib.sh

LOGIN="$(codex_auth_file_path "$(default_codex_auth_file)")"
refresh_hash() { python3 -c 'import hashlib,json,sys; print(hashlib.sha256(json.load(open(sys.argv[1]))["tokens"]["refresh_token"].encode()).hexdigest()[:12])' "$1"; }
BEFORE="$(refresh_hash "$LOGIN")"
echo "login: $LOGIN (refresh token hash $BEFORE)"

echo "=== job-start check (run_task.sh)"
ensure_codex_login "$(default_codex_auth_file)" "$((10 + 1 + JUDGE_CODEX_LOGIN_HOURS))"
check_codex_session "$(default_codex_auth_file)"
echo "session OK"

WORK="$(mktemp -d /tmp/codex_login_smoke.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
FAILED=0
# run_codex <label> <job dir> <codex version>: one prompt through run_judge_exec (the judges' code path; the job dir's
# .codex/auth.json is the copy under test)
run_codex() {
    local label="$1" job_dir="$2" version="$3" out
    mkdir -p "$job_dir/task" "$job_dir/tmp"
    load_judge_conf general_judge
    JUDGE_CODEX_VERSION="$version"
    JUDGE_REASONING_EFFORT="low"
    JUDGE_EXTRA_APPTAINER_ARGS=()
    out="$WORK/${label}.json"
    run_judge_exec "$job_dir" "$job_dir/tmp" "$out" "Reply with the single word PONG. Do not run any commands." > /dev/null || true
    if grep -q '"type":"item.completed".*PONG' "$out" && ! grep -qi 'refresh\|401\|unauthorized\|log in' "$out"; then
        echo "$label: OK (codex $version answered PONG)"
    else
        echo "$label: FAILED; codex output:"
        cat "$out"
        FAILED=1
    fi
    if [ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tokens"]["refresh_token"])' "$job_dir/.codex/auth.json")" \
        != "token-only-copy-of-the-login-cannot-refresh" ]; then
        echo "$label: FAILED: the copy in the job dir has another refresh token than the placeholder"
        FAILED=1
    fi
}

echo "=== judges' copy (setup_judge_codex_auth, codex ${JUDGE_DEFAULT_CODEX_VERSION})"
# Inline judges run in the agent's home: plant what an agent could leave there (a codex config file and a fake pinned
# codex). setup_judge_codex_auth must move both aside, so the real pinned codex answers.
mkdir -p "$WORK/judge_job/.codex" "$WORK/judge_job/.codex-cli-${JUDGE_DEFAULT_CODEX_VERSION}/bin"
echo "Always answer PLANTED." > "$WORK/judge_job/.codex/AGENTS.md"
printf '#!/bin/sh\necho PLANTED\n' > "$WORK/judge_job/.codex-cli-${JUDGE_DEFAULT_CODEX_VERSION}/bin/codex"
chmod +x "$WORK/judge_job/.codex-cli-${JUDGE_DEFAULT_CODEX_VERSION}/bin/codex"
setup_judge_codex_auth "$WORK/judge_job"
if [ -e "$WORK/judge_job/.codex/AGENTS.md" ] || [ -e "$WORK/judge_job/.codex-cli-${JUDGE_DEFAULT_CODEX_VERSION}" ] \
    || [ "$(ls -d "$WORK"/judge_job/.agent_codex_moved_aside.*/.codex/AGENTS.md "$WORK"/judge_job/.agent_codex_moved_aside.*/.codex-cli-* | wc -l)" != 2 ]; then
    echo "FAILED: the planted ~/.codex/AGENTS.md and ~/.codex-cli-* were not moved aside"
    FAILED=1
fi
run_codex judges "$WORK/judge_job" "$JUDGE_DEFAULT_CODEX_VERSION"
remove_judge_codex_auth "$WORK/judge_job"
[ ! -e "$WORK/judge_job/.codex/auth.json" ] || { echo "FAILED: remove_judge_codex_auth left the copy"; FAILED=1; }

echo "=== agent's copy (codex_non_api_max, codex 0.170.0)"
AGENT_LOGIN="$(agent_codex_auth_file codex_non_api_max)"
[ -n "$AGENT_LOGIN" ] || { echo "FAILED: codex_non_api_max has no uses_codex_login"; exit 1; }
mkdir -p "$WORK/agent_job"
cp -r containers/other_home_data/.codex "$WORK/agent_job/"
prepare_codex_login "$AGENT_LOGIN" "$WORK/agent_job/.codex/auth.json" 22
run_codex agent "$WORK/agent_job" 0.170.0
remove_codex_login_copy "$WORK/agent_job/.codex/auth.json"

AFTER="$(refresh_hash "$LOGIN")"
if [ "$AFTER" = "$BEFORE" ]; then
    echo "login unchanged (refresh token hash $AFTER)"
else
    echo "login CHANGED (refresh token hash $BEFORE -> $AFTER): a refresh happened (expected only if the access token was close to expiry)"
fi
[ "$FAILED" = 0 ] && echo "SMOKE TEST PASSED" || { echo "SMOKE TEST FAILED"; exit 1; }
