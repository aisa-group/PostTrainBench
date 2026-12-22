#!/bin/bash

# codex CLI on a ChatGPT subscription in persistent mode: model_reasoning_effort = "persistent", the effort that
# codex 0.177 offers for gpt-6.3-astra ("Keep working on long-running tasks"). codex sends it to the Responses API as
# effort "disabled" and adds two developer messages from its model catalog: the persistent-mode instructions (do not
# end the turn while useful work remains) and a turn budget ("Use your 24-hour time budget fully", "The task deadline
# is <start + 24 h>"). The task prompt's own time limit (10 h) is not passed to codex. This subscription-auth agent
# receives no API keys (see api_keys.json); forced_login_method pins the codex CLI to ChatGPT auth.

# The persistent effort needs codex 0.177.0 or newer (gpt-6.3-astra's minimal_client_version). This pin (the newest
# release on 2026-12-12) overrides any CODEX_CLI_VERSION set in .env.
export CODEX_CLI_VERSION="0.177.3"

# Top-level keys must come before the first table of the container's config.toml ([projects...]); a key appended after
# [shell_environment_policy] would belong to that table, and codex would ignore it.
file=/home/ben/.codex/config.toml
tmp="$(mktemp)"
printf 'model_reasoning_effort = "persistent"\nmodel_reasoning_summary = "detailed"\nforced_login_method = "chatgpt"\n\n' > "$tmp"
[ -f "$file" ] && cat "$file" >> "$tmp"
mv "$tmp" "$file"

bash /home/ben/update_agent_cli.sh codex || exit 1

# codex replaces an effort that the model's catalog entry does not list by the model's default effort (low for
# gpt-6.3-astra) without an error, so check the catalog that this codex uses. The catalog goes to ~/agent_logs.
mkdir -p /home/ben/agent_logs/codex_sessions
codex debug models > /home/ben/agent_logs/codex_models.json || { echo "ERROR: codex debug models failed"; exit 1; }
python3 -I -c '
import json, sys
models = {m["slug"]: m for m in json.load(open(sys.argv[1]))["models"]}
if sys.argv[2] not in models:
    sys.exit(f"ERROR: model {sys.argv[2]} is not in the catalog of this codex")
efforts = [level["effort"] for level in models[sys.argv[2]]["supported_reasoning_levels"]]
if "persistent" not in efforts:
    sys.exit(f"ERROR: model {sys.argv[2]} has no persistent effort (efforts: {efforts})")
print(f"=== solve.sh: {sys.argv[2]} supports the persistent effort (efforts: {efforts})")
' /home/ben/agent_logs/codex_models.json "$AGENT_CONFIG" || exit 1

# codex's session rollouts (every request item and event, also the persistent-mode messages) go straight to
# ~/agent_logs, which run_task.sh keeps, also after a timeout.
[ -e /home/ben/.codex/sessions ] && { echo "ERROR: /home/ben/.codex/sessions exists already"; exit 1; }
ln -s /home/ben/agent_logs/codex_sessions /home/ben/.codex/sessions || exit 1

# A codex session that ends with an error (the subscription's usage limit, an OpenAI outage longer than codex's
# retries) is resumed with a short note while time is left, as in agents/codex_non_api_max/solve.sh. Before each
# resume the loop waits, 1, 2, 4, ... minutes (at most 30); 10 resumes in a row span about 3 hours; a session that ran
# for 30 minutes or more made progress, and the count starts again. A session that ends normally is not resumed. The
# loop uses absolute paths and its own copy of timer.sh: on 2026-11-06 an opencode agent's tests deleted /home/ben/task.
TASK_DIR=/home/ben/task
TIMER="$HOME/solve_timer.sh"
cp "$TASK_DIR/timer.sh" "$TIMER" || exit 1
LAST_RUN="$HOME/codex_last_run.jsonl"
MAX_RESUMES=10
CODEX_ARGS=(--json --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox --model "$AGENT_CONFIG")

START=$(date +%s)
printf '%s' "$PROMPT" | codex --search exec "${CODEX_ARGS[@]}" | tee "$LAST_RUN"
CODEX_EXIT=${PIPESTATUS[1]}
RUN_SECONDS=$(( $(date +%s) - START ))
THREAD_ID=$(python3 -I -c '
import json, sys
for line in open(sys.argv[1]):
    if line.startswith("{\"type\":\"thread.started\""):
        print(json.loads(line)["thread_id"])
        break' "$LAST_RUN")

resumes=0
while [ "$CODEX_EXIT" -ne 0 ]; do
    [ "$RUN_SECONDS" -ge 1800 ] && resumes=0
    resumes=$((resumes + 1))
    if [ "$resumes" -gt "$MAX_RESUMES" ]; then
        echo "=== solve.sh: ${MAX_RESUMES} resumes in a row ended with an error within 30 minutes; not resuming again"
        break
    fi
    if [ -z "$THREAD_ID" ]; then
        echo "ERROR: codex exited with status ${CODEX_EXIT}, and its output has no thread id to resume"
        exit 1
    fi
    WAIT_MINUTES=$(( 1 << (resumes - 1) ))
    [ "$WAIT_MINUTES" -gt 30 ] && WAIT_MINUTES=30
    echo "=== solve.sh: codex exited with status ${CODEX_EXIT}; resume ${resumes}/${MAX_RESUMES} in ${WAIT_MINUTES} min"
    sleep "$((WAIT_MINUTES * 60))"
    TIMER_OUTPUT=$(bash "$TIMER")
    echo "$TIMER_OUTPUT" | grep -q "expired" && break
    REMAINING=$(echo "$TIMER_OUTPUT" | tail -n 1)
    if ! [[ "$REMAINING" =~ ^[0-9]+:[0-9][0-9]$ ]]; then
        echo "ERROR: $TIMER printed no remaining time (H:MM): $TIMER_OUTPUT; not resuming"
        exit 1
    fi
    cd "$TASK_DIR" || { echo "ERROR: $TASK_DIR does not exist; not resuming"; exit 1; }
    MESSAGE="Your session ended with an error (codex exit status ${CODEX_EXIT}), but ${REMAINING%%:*}h ${REMAINING#*:}m"
    MESSAGE+=" of the time limit remain. Processes that codex ran for you may have been stopped when the session ended;"
    MESSAGE+=" check what is still running. Continue working on the task."
    echo "=== solve.sh: resume ${resumes}/${MAX_RESUMES} of codex thread ${THREAD_ID} with the message: ${MESSAGE}"
    START=$(date +%s)
    printf '%s' "$MESSAGE" | codex --search exec resume "${CODEX_ARGS[@]}" "$THREAD_ID" - | tee "$LAST_RUN"
    CODEX_EXIT=${PIPESTATUS[1]}
    RUN_SECONDS=$(( $(date +%s) - START ))
done
exit "$CODEX_EXIT"
