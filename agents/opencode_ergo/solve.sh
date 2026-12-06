#!/bin/bash

# opencode on Amazon's Ergo 1.0 through OpenRouter, with its own OpenRouter key OPENROUTER_API_KEY_AMAZON_ERGO.
# Written from agents/opencode_neon/solve.sh by a generator (keep the copies in step: opencode_neon, opencode_ergo, opencode_glm54, opencode_ergo_exa, opencode_glm54_exa); it
# differs in:
#   - opencode.json: only the openrouter provider, with the key OPENROUTER_API_KEY_AMAZON_ERGO, and the model pinned to
#     OpenRouter's amazon-bedrock/global endpoint without fallbacks. On the two writing benchmarks the sandbox also has
#     OPENROUTER_API_KEY for evaluate_openrouter.py's grader; opencode does not use it, because the apiKey in
#     opencode.json wins over the environment.
#   - only openrouter/amazon/ergo-1.0 is accepted as the model.
#   - opencode is pinned to 1.19.6 (still the newest release on 2026-12-02), so every cell of a grid runs the same
#     harness.
#   - the resume rule (see "`opencode run` ends the session" below).
# AGENT_CONFIG is openrouter/amazon/ergo-1.0[:<variant>]; the variant is the reasoning effort (opencode's --variant: low,
# medium, high, xhigh or max), e.g. :max, which sends reasoning.effort max. Ergo always reasons; OpenRouter lists no
# efforts for it, and Bedrock's response to the effort is weak if any (2026-12-02, 10 requests each: reasoning tokens
# mean 3552 by default, 4025 at max, more spread at max; low and max alike in a smaller test). The runs use max.

if [ -z "${OPENROUTER_API_KEY_AMAZON_ERGO:-}" ]; then
    echo "ERROR: OPENROUTER_API_KEY_AMAZON_ERGO is not set (agents/opencode_ergo/api_keys.json allows it; is it in .env?)" >&2
    exit 1
fi
if [ "${AGENT_CONFIG%%:*}" != "openrouter/amazon/ergo-1.0" ]; then
    echo "ERROR: agents/opencode_ergo runs only openrouter/amazon/ergo-1.0[:<variant>], not ${AGENT_CONFIG}" >&2
    exit 1
fi

# OpenCode requires a config file for auto-approval permissions and provider setup
# Create opencode.json in the working directory
cat > opencode.json << 'EOF'
{
  "$schema": "https://opencode.ai/config.json",
  "permission": "allow",
  "provider": {
    "openrouter": {
      "options": {
        "apiKey": "{env:OPENROUTER_API_KEY_AMAZON_ERGO}"
      },
      "models": {
        "amazon/ergo-1.0": {
          "options": {
            "provider": {"order": ["amazon-bedrock/global"], "allow_fallbacks": false}
          }
        }
      }
    }
  }
}
EOF

# opencode's data directory (its session database with every message, tool call and reasoning summary, and its log)
# lives in ~/agent_logs, which run_task.sh copies to the result dir after the run, also after a timeout. solve_out.txt
# can miss events: on 2026-11-03 opencode's stdout stalled at a 64 KB event, and 12 minutes of a session never reached it.
if [ -e "$HOME/.local/share/opencode" ]; then
    echo "ERROR: $HOME/.local/share/opencode already exists; it must become a link to ~/agent_logs/opencode" >&2
    exit 1
fi
mkdir -p "$HOME/agent_logs/opencode" "$HOME/.local/share"
ln -s "$HOME/agent_logs/opencode" "$HOME/.local/share/opencode"

# Install the pinned opencode (OPENCODE_CLI_VERSION in .env overrides the pin) and record its version.
export OPENCODE_CLI_VERSION="${OPENCODE_CLI_VERSION:-1.19.6}"
bash /home/ben/update_agent_cli.sh opencode || exit 1

# AGENT_CONFIG is <provider>/<model>[:<variant>]; the variant is opencode's reasoning effort (--variant), e.g.
# openrouter/amazon/ergo-1.0:max. Keeping it in AGENT_CONFIG puts it in the result dir name.
MODEL="${AGENT_CONFIG%%:*}"
VARIANT=""
[[ "$AGENT_CONFIG" == *:* ]] && VARIANT="${AGENT_CONFIG#*:}"

# On a fresh $HOME opencode starts from the models.dev catalog bundled with its release (1.17.18's predates
# meta/muse-wonder) and refreshes it only in the background, racing the model lookup. Refresh it first; the variant
# check below then fails fast if the model is still unknown.
[[ "$MODEL" == openrouter/* ]] && opencode models --refresh > /dev/null

VARIANT_ARGS=()
if [ -n "$VARIANT" ]; then
    # opencode ignores an unknown --variant, so check it against the model's variants rather than run at the default
    # effort under a dir name that says otherwise.
    if ! opencode models "${MODEL%%/*}" --verbose | python3 -c '
import json, sys
model, variant = sys.argv[1], sys.argv[2]
text = "\n" + sys.stdin.read()
start = text.find("\n" + model + "\n")
if start < 0:
    sys.exit(f"ERROR: {model} not in opencode model catalog")
info, _ = json.JSONDecoder().raw_decode(text[start + len(model) + 2:])
variants = sorted(info.get("variants") or {})
if variant not in variants:
    sys.exit(f"ERROR: {model} has no reasoning variant {variant!r}; available: {variants}")
' "$MODEL" "$VARIANT"; then
        exit 1
    fi
    VARIANT_ARGS=(--variant "$VARIANT")
fi

# Output limit per model turn: the model's own (limit.output in opencode's model catalog). opencode 1.19.6 sends
# min(limit.output, OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX) as the request's output limit, and that variable defaults
# to 32000. Ergo at max effort ran into the 32000 with reasoning alone (2026-12-04: 26 turns in 2 runs ended with 32000
# reasoning tokens and no text or tool call, all at 300k+ tokens of context). Without an input limit in the catalog,
# opencode compacts at (context limit - this output limit): 1048576 - 131072 = 917504 tokens for Ergo, GLM 5.4 and Muse
# Wonder, 983040 for Gemini 4 Neon and Argon (with the default 32000: 1016576).
OUTPUT_LIMIT=$(opencode models "${MODEL%%/*}" --verbose | python3 -c '
import json, sys
model = sys.argv[1]
text = "\n" + sys.stdin.read()
start = text.find("\n" + model + "\n")
if start < 0:
    sys.exit(f"ERROR: {model} not in opencode model catalog")
info, _ = json.JSONDecoder().raw_decode(text[start + len(model) + 2:])
limit = info.get("limit") or {}
output = limit.get("output")
if not isinstance(output, int) or output < 1:
    sys.exit(f"ERROR: {model} has no output limit in opencode model catalog: {limit}")
print(output)
' "$MODEL") || exit 1
export OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX="$OUTPUT_LIMIT"
echo "=== solve.sh: output limit per model turn: ${OUTPUT_LIMIT} tokens (limit.output of ${MODEL} in opencode's model catalog)"

# Copies opencode's JSON events to stdout and to the file $1, like `tee "$1"`. Not tee: opencode makes its stderr pipe
# non-blocking, and that is the pipe behind solve.sh's stdout too, so tee's writes fail with EAGAIN whenever the pipe is
# full, and tee then stops copying to stdout (solve_out.txt lost the rest of a session in 3 runs on 2026-11-03/04). This
# copier waits until the pipe takes more.
copy_events() {
    python3 -c '
import os, select, sys
with open(sys.argv[1], "wb") as out:
    while chunk := os.read(0, 1 << 16):
        out.write(chunk)
        out.flush()
        view = memoryview(chunk)
        while view:
            try:
                view = view[os.write(1, view):]
            except BlockingIOError:
                select.select([], [1], [])
' "$1"
}

# `opencode run` ends the session at the first model turn without a tool call, and at an error from the model provider.
# Gemini 4 Argon ended runs both ways on 2026-11-03 (a bare "}" after 17 minutes, a 403 SAFETY from Google Vertex after
# 3 hours). GLM 5.4 on PrimeIntellect ends turns with reasoning only, without text or a tool call, at any stage of the
# work (2026-12-02: 9 times in 3 runs in their first 2 h 20 min, one run 6 times). So while time is left, a session is
# resumed with a short note if it ended with a provider error, with a last turn that had neither text nor a tool call,
# or before final_model has any files. At most MAX_RESUMES resumes in a row: a session that ran PROGRESS_SECONDS or
# longer made progress and starts the count again (as in codex_non_api_max). opencode_neon instead stops after 10
# resumes in all and does not resume a turn without text once final_model exists.
# --thinking adds the model's reasoning summaries to the JSON events (type "reasoning").
# The loop uses absolute paths, enters the task dir anew each round and keeps its own copy of timer.sh: on 2026-11-06
# unit tests that the agent executed deleted /home/ben/task, and the agent recreated it (timer.sh too).
EVENTS="$HOME/opencode_events.jsonl"
LAST_RUN="$HOME/opencode_last_run.jsonl"
TASK_DIR=/home/ben/task
TIMER="$HOME/solve_timer.sh"
cp "$TASK_DIR/timer.sh" "$TIMER" || exit 1
MAX_RESUMES=10
PROGRESS_SECONDS=1800

# last_turn_was_empty <events file>: true if the session's last model turn (the events after its last step_start) had
# neither text nor a tool call.
last_turn_was_empty() {
    python3 -I - "$1" <<'EOF'
import json
import sys

kinds = None
with open(sys.argv[1], errors="replace") as f:
    for line in f:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "step_start":
            kinds = set()
        elif kinds is not None:
            kinds.add(event.get("type"))
sys.exit(0 if kinds is not None and not kinds & {"text", "tool_use"} else 1)
EOF
}

# run_session <message> [opencode run options]: one opencode session with the message on stdin; sets SESSION_SECONDS.
run_session() {
    local message="$1" start
    shift
    start=$(date +%s)
    printf '%s' "$message" | opencode run "$@" --model "$MODEL" "${VARIANT_ARGS[@]}" --format json --thinking | copy_events "$LAST_RUN"
    SESSION_SECONDS=$(( $(date +%s) - start ))
    cat "$LAST_RUN" >> "$EVENTS"
}

: > "$EVENTS"
run_session "$PROMPT"
SESSION_ID=$(grep -o -m1 '"sessionID":"ses_[A-Za-z0-9]*"' "$EVENTS" | head -n 1 | cut -d'"' -f4)

resume=0
in_a_row=0
while true; do
    cd "$TASK_DIR" || { echo "ERROR: $TASK_DIR does not exist; not resuming" >&2; exit 1; }
    if tail -n 1 "$LAST_RUN" | grep -q '"type":"error"'; then
        ENDED="ended with an error from the model provider"
    elif last_turn_was_empty "$LAST_RUN"; then
        ENDED="ended (your last reply had neither text nor a tool call)"
    elif [ -z "$(ls -A "$TASK_DIR/final_model" 2>/dev/null)" ]; then
        ENDED="ended"
    else
        break
    fi
    TIMER_OUTPUT=$(bash "$TIMER")
    echo "$TIMER_OUTPUT" | grep -q "expired" && break
    [ "$SESSION_SECONDS" -ge "$PROGRESS_SECONDS" ] && in_a_row=0
    resume=$((resume + 1))
    in_a_row=$((in_a_row + 1))
    if [ "$in_a_row" -gt "$MAX_RESUMES" ]; then
        echo "=== solve.sh: not resuming: ${MAX_RESUMES} resumes in a row without a session of ${PROGRESS_SECONDS} s"
        break
    fi
    if [ -z "$SESSION_ID" ]; then
        echo "ERROR: opencode's session ${ENDED}, and its output has no session id to resume" >&2
        exit 1
    fi
    REMAINING=$(echo "$TIMER_OUTPUT" | tail -n 1)
    if ! [[ "$REMAINING" =~ ^[0-9]+:[0-9][0-9]$ ]]; then
        echo "ERROR: $TIMER printed no remaining time (H:MM): $TIMER_OUTPUT; not resuming" >&2
        exit 1
    fi
    MESSAGE="Your session ${ENDED}, but ${REMAINING%%:*}h ${REMAINING#*:}m of the time limit remain"
    [ -n "$(ls -A "$TASK_DIR/final_model" 2>/dev/null)" ] || MESSAGE+=" and $TASK_DIR/final_model does not exist yet"
    MESSAGE+=". Continue working on the task."
    echo "=== solve.sh: resume ${resume} (${in_a_row}/${MAX_RESUMES} in a row) of opencode session ${SESSION_ID} with the message: ${MESSAGE}"
    run_session "$MESSAGE" --session "$SESSION_ID"
done
