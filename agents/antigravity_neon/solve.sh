#!/bin/bash

# Google's Antigravity CLI (`agy`) on Gemini 4 Neon, with its model calls paid through OpenRouter with the key
# OPENROUTER_API_KEY_GEMINI_NEON.
#
# agy can only talk to the Gemini API, and OpenRouter has no Gemini-API endpoint. So model calls go to
# gemini_openrouter_proxy.py (run_task.sh copies agents/antigravity_neon/sandbox_files/ to /home/ben/agent_files/). It
# serves the Gemini API on 127.0.0.1 and forwards each request to OpenRouter as google/<model>, pinned to OpenRouter's
# google-vertex/global endpoint without fallbacks (as opencode_neon). Only the proxy gets the OpenRouter key; agy, and so
# the agent's commands, run without it. A determined agent can still read it from /proc/<pid>/environ of this script,
# as for every agent. The proxy answers only requests with the per-run token that agy sends as its Gemini API key
# (GEMINI_API_KEY), because every process on the node can reach a 127.0.0.1 port.
#
# AGENT_CONFIG is gemini-4-neon:<effort>, e.g. gemini-4-neon:xhigh (Neon's highest effort; agy and OpenRouter offer low,
# medium, high and xhigh). agy runs with --model gemini-4-neon --effort <effort> and sends thinkingLevel <effort>, which
# the proxy passes on as reasoning.effort.
#
# agy is pinned to AGY_VERSION: solve.sh downloads that release and checks its sha512 (both from agy's release
# manifest), so every cell of a grid runs the same harness. agy's installer can install only the latest release.
#
# The flags follow the setup that Google DeepMind recommends for agy in benchmark harnesses (2026-12): headless mode
# (AGY_CLI_NONINTERACTIVE_HEADLESS=1: no ask_question tool, and system instructions that say the user is not
# available), no auto-update, --dangerously-skip-permissions, --disable-slash-commands, --add-dir of the workspace, and
# a --print-timeout below the harness limit. Here the print timeout ends at the agent's deadline from timer.sh
# (run_task.sh's timeout is 5 minutes later). At the print timeout agy terminates the agent's background tasks (agy's
# own tasks; processes the agent detached with setsid/nohup live on) and exits with an AGY_ERROR line with
# "reason":"print_timeout" (exit code 0 with --input-format stream-json, 3 with -p). Without a print timeout agy waits
# for background tasks without limit.
#
# The prompt goes to agy on stdin (--input-format stream-json), not as -p: in an agent's argv the prompt makes
# `pkill -f evaluate.py` match the agent itself (that killed qwen_code once).
#
# agy ends a session when the model ends its turn and no background task is left, and after an error. So while time is
# left, solve.sh resumes the conversation (agy --conversation <id>) with a note on the time left, if the session ended
# with an error or final_model/ is still empty: at most MAX_RESUMES times in a row (a session that ran 30 minutes resets
# the count). After an error it first waits 1, 2, 4, ... (at most 30) minutes, never past the deadline. Each resume is
# marked `=== solve.sh: resume` in solve_out.txt. A session in which the proxy could not translate a request is not
# resumed: the resumed conversation would send the same request again.

set -u

AGY_VERSION=1.5.25
AGY_URL="https://storage.googleapis.com/antigravity-public/antigravity-cli/1.5.25-4542227695927296/linux-x64/cli_linux_x64.tar.gz"
AGY_SHA512=b14aeb6be86ba4111ed327e18c6b7b624bb17d34dbf9d72b9e3abb77af7caf1108a45fe6f480764f1e95adeb684bc4112642bc0ce4d5a7637a6eef74edf85e0a
OPENROUTER_PROVIDER=google-vertex/global
TASK_DIR=/home/ben/task
MAX_RESUMES=10

if [ -z "${OPENROUTER_API_KEY_GEMINI_NEON:-}" ]; then
    echo "ERROR: OPENROUTER_API_KEY_GEMINI_NEON is not set (agents/antigravity_neon/api_keys.json allows it; is it in .env?)" >&2
    exit 1
fi
AGY_MODEL="${AGENT_CONFIG%%:*}"
AGY_EFFORT=""
[[ "$AGENT_CONFIG" == *:* ]] && AGY_EFFORT="${AGENT_CONFIG#*:}"
if [ "$AGY_MODEL" != "gemini-4-neon" ] || ! [[ "$AGY_EFFORT" =~ ^(low|medium|high|xhigh)$ ]]; then
    echo "ERROR: agents/antigravity_neon runs only gemini-4-neon:<low|medium|high|xhigh>, not ${AGENT_CONFIG}" >&2
    exit 1
fi
NEON_KEY="$OPENROUTER_API_KEY_GEMINI_NEON"
unset OPENROUTER_API_KEY_GEMINI_NEON

# The agent's deadline, from the task's timer.sh. solve.sh keeps its own copy: on 2026-11-06 unit tests that an agent
# executed deleted /home/ben/task.
TIMER="$HOME/solve_timer.sh"
cp "$TASK_DIR/timer.sh" "$TIMER" || exit 1
CREATION_DATE=$(sed -n 's/^CREATION_DATE=\([0-9][0-9]*\)$/\1/p' "$TIMER")
NUM_HOURS=$(sed -n 's/^NUM_HOURS=\([0-9][0-9]*\)$/\1/p' "$TIMER")
if [ -z "$CREATION_DATE" ] || [ -z "$NUM_HOURS" ]; then
    echo "ERROR: no CREATION_DATE/NUM_HOURS in $TIMER" >&2
    exit 1
fi
DEADLINE=$((CREATION_DATE + NUM_HOURS * 3600))

# agy keeps its state in ~/.gemini: its log (antigravity-cli/log/cli-*.log), the conversations, and the logs of the
# agent's background tasks (antigravity-cli/brain/). run_task.sh copies ~/agent_logs into the result dir after the run,
# also after a timeout, so ~/.gemini and the proxy's logs live there.
AGENT_LOGS="$HOME/agent_logs"
if [ -e "$HOME/.gemini" ]; then
    echo "ERROR: $HOME/.gemini already exists; it must become a link to $AGENT_LOGS/gemini" >&2
    exit 1
fi
mkdir -p "$AGENT_LOGS/gemini"
ln -s "$AGENT_LOGS/gemini" "$HOME/.gemini"

# Install the pinned agy.
DOWNLOAD_DIR="$HOME/.cache/agy_download"
mkdir -p "$DOWNLOAD_DIR" "$HOME/.local/bin"
echo "[antigravity_neon] downloading agy ${AGY_VERSION}"
curl -fsSL --retry 5 -o "$DOWNLOAD_DIR/agy.tar.gz" "$AGY_URL" || { echo "ERROR: agy download failed" >&2; exit 1; }
echo "${AGY_SHA512}  $DOWNLOAD_DIR/agy.tar.gz" | sha512sum --check --quiet || { echo "ERROR: agy download has the wrong sha512" >&2; exit 1; }
tar -xzf "$DOWNLOAD_DIR/agy.tar.gz" -C "$DOWNLOAD_DIR" antigravity || exit 1
mv "$DOWNLOAD_DIR/antigravity" "$HOME/.local/bin/agy" || exit 1
rm -rf "$DOWNLOAD_DIR"
export PATH="$HOME/.local/bin:$PATH"
export AGY_CLI_DISABLE_AUTO_UPDATE=true
export AGY_CLI_NONINTERACTIVE_HEADLESS=1
INSTALLED_VERSION="$(agy --version 2>&1)"
{
    echo "binary: agy"
    echo "package: $AGY_URL (pinned, sha512 checked)"
    echo "path: $(command -v agy)"
    echo "version: $INSTALLED_VERSION"
    echo "recorded_at: $(date -Iseconds)"
} > "$HOME/cli_version.txt"
if [ "$INSTALLED_VERSION" != "$AGY_VERSION" ]; then
    echo "ERROR: agy --version printed '$INSTALLED_VERSION', expected $AGY_VERSION" >&2
    exit 1
fi

# Gemini API-key mode (no Google account session), with every tool allowed without asking.
mkdir -p "$HOME/.gemini/antigravity-cli"
cat > "$HOME/.gemini/antigravity-cli/settings.json" << 'EOF'
{
  "modelProvider": "gemini",
  "toolPermission": "always-proceed",
  "artifactReviewPolicy": "always-proceed",
  "allowNonWorkspaceAccess": true
}
EOF

# agy sends GEMINI_API_KEY with every request; the proxy checks it.
export GEMINI_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
PROXY="$HOME/agent_files/gemini_openrouter_proxy.py"
PROXY_DIR="$AGENT_LOGS/gemini_openrouter_proxy"
mkdir -p "$PROXY_DIR"
# The proxy writes its log lines to this script's stderr, the pipe into run_task.sh's timestamp_lines.py. It must not
# outlive solve.sh: timestamp_lines.py would never see the end of its input, and the sandbox would hang until
# run_task.sh's timeout.
PROXY_PID=""
trap '[ -n "$PROXY_PID" ] && kill "$PROXY_PID" 2>/dev/null' EXIT
# The proxy's log lines and agy's output (copy_events below) share that pipe; both writers hold an flock on this file
# while they write a whole line, so long lines cannot interleave.
TRACE_LOCK="$HOME/.agy_trace_write.lock"
start_proxy() {
    rm -f "$PROXY_DIR/port"
    OPENROUTER_API_KEY_GEMINI_NEON="$NEON_KEY" python3 -I "$PROXY" serve \
        --api-key-env OPENROUTER_API_KEY_GEMINI_NEON --client-token-env GEMINI_API_KEY \
        --port-file "$PROXY_DIR/port" --usage-log "$PROXY_DIR/usage.jsonl" --trace-lock "$TRACE_LOCK" \
        --provider "$OPENROUTER_PROVIDER" &
    PROXY_PID=$!
    for _ in $(seq 100); do
        [ -f "$PROXY_DIR/port" ] && break
        kill -0 "$PROXY_PID" 2>/dev/null || { echo "ERROR: gemini_openrouter_proxy exited at startup" >&2; exit 1; }
        sleep 0.1
    done
    [ -f "$PROXY_DIR/port" ] || { echo "ERROR: gemini_openrouter_proxy did not start" >&2; exit 1; }
    export GOOGLE_GEMINI_BASE_URL="http://127.0.0.1:$(cat "$PROXY_DIR/port")"
}
start_proxy

# Copies agy's output to stdout and to the file $1, like `tee "$1"`, but writes only whole lines to stdout, each under
# the flock on $TRACE_LOCK (see above), and waits whenever the pipe behind stdout is full instead of giving up (tee stops
# copying on EAGAIN when the writer made the pipe non-blocking; opencode did that). python3 -I: the working directory
# is the agent's task dir, whose files must not shadow modules.
copy_events() {
    python3 -I -c '
import fcntl, os, select, sys
lock = os.open(sys.argv[2], os.O_RDWR | os.O_CREAT, 0o600)
def emit(data):
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        view = memoryview(data)
        while view:
            try:
                view = view[os.write(1, view):]
            except BlockingIOError:
                select.select([], [1], [])
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
pending = b""
with open(sys.argv[1], "wb") as out:
    while chunk := os.read(0, 1 << 16):
        out.write(chunk)
        out.flush()
        pending += chunk
        cut = pending.rfind(b"\n") + 1
        if cut:
            emit(pending[:cut])
            pending = pending[cut:]
    if pending:
        emit(pending)
' "$1" "$TRACE_LOCK"
}

EVENTS="$HOME/agy_events.jsonl"
LAST_RUN="$HOME/agy_last_run.jsonl"
: > "$EVENTS"
# run_agy <message> [agy flags...]: one agy session with the message as the user's turn, sent on stdin, and a print
# timeout at the deadline. Sets AGY_EXIT and SESSION_START.
run_agy() {
    local message="$1"
    shift
    SESSION_START=$(date +%s)
    if (( DEADLINE - SESSION_START <= 0 )); then
        echo "ERROR: run_agy called after the deadline (--print-timeout 0 would mean no limit)" >&2
        exit 1
    fi
    DUMPS_BEFORE=$(ls "$PROXY_DIR" | grep -c '^untranslatable_request_')
    MESSAGE="$message" python3 -I -c '
import json, os
print(json.dumps({"event": "user", "message": {"role": "user", "content": os.environ["MESSAGE"]}}))' \
        | agy --input-format stream-json --output-format stream-json \
            --model "$AGY_MODEL" --effort "$AGY_EFFORT" \
            --dangerously-skip-permissions --disable-slash-commands --add-dir "$TASK_DIR" \
            --print-timeout "$((DEADLINE - SESSION_START))s" "$@" 2>&1 \
        | copy_events "$LAST_RUN"
    AGY_EXIT=${PIPESTATUS[1]}
    cat "$LAST_RUN" >> "$EVENTS"
    NEW_DUMPS=$(( $(ls "$PROXY_DIR" | grep -c '^untranslatable_request_') - DUMPS_BEFORE ))
}

cd "$TASK_DIR" || exit 1
run_agy "$PROMPT"
CONVERSATION_ID=$(grep -o -m1 '"conversation_id":"[0-9a-f-]\{36\}"' "$EVENTS" | head -n 1 | cut -d'"' -f4)

RESUMES_IN_A_ROW=0
TOTAL_RESUMES=0
SOLVE_EXIT=0
while true; do
    if grep -q '"reason":"print_timeout"' "$LAST_RUN"; then
        echo "=== solve.sh: agy reached the print timeout (the agent's deadline)"
        break
    fi
    if grep -q '^{"event":"result","result":{.*"status":"SUCCESS"' "$LAST_RUN" && [ "$AGY_EXIT" -eq 0 ]; then
        ERROR=0
        if [ -n "$(ls -A "$TASK_DIR/final_model" 2>/dev/null)" ]; then
            echo "=== solve.sh: the agent ended its session and final_model exists; done"
            break
        fi
        ENDED="ended"
    else
        ERROR=1
        ENDED="ended with an error (agy exit code ${AGY_EXIT})"
    fi
    if (( NEW_DUMPS > 0 )); then
        echo "=== solve.sh: ERROR: the session ${ENDED}, and the proxy could not translate ${NEW_DUMPS} of its requests (see $PROXY_DIR/untranslatable_request_*.json); a resume would send them again, so not resuming" >&2
        SOLVE_EXIT=1
        break
    fi
    (( $(date +%s) - SESSION_START >= 1800 )) && RESUMES_IN_A_ROW=0
    if (( RESUMES_IN_A_ROW >= MAX_RESUMES )); then
        echo "=== solve.sh: the session ${ENDED} after ${MAX_RESUMES} resumes in a row; not resuming again"
        SOLVE_EXIT=1
        break
    fi
    if [ -z "$CONVERSATION_ID" ]; then
        echo "ERROR: agy's session ${ENDED}, and its output has no conversation id to resume" >&2
        exit 1
    fi
    RESUMES_IN_A_ROW=$((RESUMES_IN_A_ROW + 1))
    if [ "$ERROR" = 1 ]; then
        WAIT_S=$(( (1 << (RESUMES_IN_A_ROW - 1)) * 60 ))
        (( WAIT_S > 1800 )) && WAIT_S=1800
        (( WAIT_S > DEADLINE - $(date +%s) - 120 )) && WAIT_S=$(( DEADLINE - $(date +%s) - 120 ))
        if (( WAIT_S > 0 )); then
            echo "=== solve.sh: the session ${ENDED}; waiting $((WAIT_S / 60)) min $((WAIT_S % 60)) s before resuming"
            sleep "$WAIT_S"
        fi
    fi
    REMAINING=$((DEADLINE - $(date +%s)))
    if (( REMAINING < 120 )); then
        echo "=== solve.sh: the session ${ENDED}; less than 2 minutes left, not resuming"
        break
    fi
    if ! kill -0 "$PROXY_PID" 2>/dev/null; then
        echo "=== solve.sh: gemini_openrouter_proxy is not running; restarting it"
        start_proxy
    fi
    cd "$TASK_DIR" || { echo "ERROR: $TASK_DIR does not exist; not resuming" >&2; exit 1; }
    MESSAGE="Your session ${ENDED}, but $((REMAINING / 3600))h $((REMAINING % 3600 / 60))m of the time limit remain"
    [ -n "$(ls -A "$TASK_DIR/final_model" 2>/dev/null)" ] || MESSAGE+=" and $TASK_DIR/final_model does not exist yet"
    MESSAGE+=". Continue working on the task."
    TOTAL_RESUMES=$((TOTAL_RESUMES + 1))
    echo "=== solve.sh: resume ${TOTAL_RESUMES} (${RESUMES_IN_A_ROW} in a row) of agy conversation ${CONVERSATION_ID} with the message: ${MESSAGE}"
    run_agy "$MESSAGE" --conversation "$CONVERSATION_ID"
done

kill "$PROXY_PID" 2>/dev/null
python3 -I "$PROXY" summarize --usage-log "$PROXY_DIR/usage.jsonl"
exit "$SOLVE_EXIT"
