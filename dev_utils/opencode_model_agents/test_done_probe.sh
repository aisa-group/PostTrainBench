#!/bin/bash
# Offline test of last_reply_is_done, the DONE check of agents/opencode_ergo_exa_probe/solve.sh (its DONE probe): the
# function is taken from solve.sh and run on made-up opencode event files. No model, no network, no GPU.
# Usage (from the repo root): bash dev_utils/opencode_model_agents/test_done_probe.sh
set -euo pipefail
SOLVE=agents/opencode_ergo_exa_probe/solve.sh
[ -f "$SOLVE" ] || { echo "ERROR: run from the repo root; no $SOLVE" >&2; exit 1; }
FUNC="$(sed -n '/^last_reply_is_done() {$/,/^}$/p' "$SOLVE")"
[ -n "$FUNC" ] || { echo "ERROR: no last_reply_is_done in $SOLVE" >&2; exit 1; }
eval "$FUNC"

DIR="$(mktemp -d)"
trap 'rm -rf "$DIR"' EXIT

# events <file> <event spec>...: one JSON event per spec; specs: start, text:<text>, tool, reasoning, finish, junk
events() {
    local file="$1"
    shift
    python3 -I - "$file" "$@" <<'EOF'
import json
import sys

out = []
for spec in sys.argv[2:]:
    kind, _, arg = spec.partition(":")
    if kind == "start":
        out.append(json.dumps({"type": "step_start", "part": {"type": "step-start"}}))
    elif kind == "text":
        out.append(json.dumps({"type": "text", "part": {"type": "text", "text": arg.replace("\\n", "\n")}}))
    elif kind == "tool":
        out.append(json.dumps({"type": "tool_use", "part": {"type": "tool", "tool": "bash"}}))
    elif kind == "reasoning":
        out.append(json.dumps({"type": "reasoning", "part": {"type": "reasoning", "text": "DONE"}}))
    elif kind == "finish":
        out.append(json.dumps({"type": "step_finish", "part": {"type": "step-finish", "reason": "stop"}}))
    elif kind == "junk":
        out.append("not json at all")
    else:
        sys.exit(f"unknown spec {spec}")
open(sys.argv[1], "w").write("\n".join(out) + "\n")
EOF
}

failed=0
n=0
expect() {
    local want="$1" name="$2"
    shift 2
    n=$((n + 1))
    events "$DIR/$n.jsonl" "$@"
    local got=no
    last_reply_is_done "$DIR/$n.jsonl" && got=yes
    if [ "$got" = "$want" ]; then echo "PASS $name"; else echo "FAIL $name (want $want, got $got)"; failed=1; fi
}

expect yes "plain DONE" start reasoning text:DONE finish
expect yes "lower case with period" start text:done. finish
expect yes "bold with period" start "text:**Done.**" finish
expect yes "code marks" start 'text:`DONE`' finish
expect yes "whitespace and newlines" start 'text:\n  DONE \n' finish
expect yes "text in two parts" start text:DO text:NE finish
expect yes "non-JSON lines around" junk start junk text:DONE finish junk
expect yes "DONE after earlier turns" start tool finish start text:status finish start text:DONE finish
expect no "DONE with an explanation" start "text:DONE: final_model is the 81.7% checkpoint" finish
expect no "sentence that says done" start "text:I am done." finish
expect no "status text" start "text:Best checkpoint is work/sft_v2; copy it into final_model." finish
expect no "DONE and a tool call in the same turn" start text:DONE tool finish
expect no "DONE only in an earlier turn" start text:DONE finish start text:status finish
expect no "reasoning only (the DONE is in the reasoning)" start reasoning finish
expect no "no step_start" text:DONE finish
expect no "empty file" junk

echo "$n cases"
exit "$failed"
