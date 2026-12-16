#!/bin/bash
# Offline test of how src/eval/run_final_eval.sh treats attempts whose grader failed (exit status 75): they do not use up
# the attempts of the stage, and the evaluation stops with an error after GRADER_MAX_FAILURES of them. Runs its own
# functions with a fake run_evaluation, no GPU.
# Run from the repo root: bash dev_utils/final_eval_retries/test_retry_loop.sh
set -uo pipefail

WORK="$(mktemp -d /tmp/ptb_retry_test.XXXXXX)"
trap 'rm -rf "${WORK}"' EXIT
export WORK OUTPUT_DIR="${WORK}/out"
EVAL_ATTEMPT_TIMEOUT_SEC=60
GRADER_RETRY_WAIT_SEC=0
FAILED=0

for name in die handle_grader_failure run_evaluation_with_retry; do
    body="$(sed -n "/^${name}() {/,/^}/p" src/eval/run_final_eval.sh)"
    [ -n "$body" ] || { echo "FAILED: no ${name}() in src/eval/run_final_eval.sh"; exit 1; }
    eval "$body"
done
eval "$(grep -E '^GRADER_(FAILED_STATUS|MAX_FAILURES)=' src/eval/run_final_eval.sh)"
sleep() { :; }  # the loop's pauses
with_huggingface_overlay() { "$@"; }  # the loop passes it to the attempt's shell

check() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: got '$2', want '$3'"; FAILED=1; fi; }
# Every attempt does what PLAN (one word per attempt) says.
run_evaluation() {
    local n
    n=$(( $(cat "${WORK}/count" 2>/dev/null || echo 0) + 1 ))
    echo "$n" > "${WORK}/count"
    echo "attempt $n" > "${OUTPUT_DIR}/final_eval_seed7_$3.txt"
    case "$(echo "$PLAN" | cut -d' ' -f"$n")" in
        grader) return 75 ;;
        fail) return 1 ;;
        ok) echo '{}' > "${OUTPUT_DIR}/metrics_seed7.json" ;;
    esac
}
run_plan() {
    rm -rf "${WORK:?}"/*
    mkdir "${OUTPUT_DIR}"
    EVAL_COUNTER=0
    GRADER_FAILURES=0
    export PLAN="$1"
    ( run_evaluation_with_retry 4 none 7 ) > "${WORK}/log" 2>&1
    echo $?
}
logs() { (cd "${OUTPUT_DIR}" && ls final_eval_seed7_* | tr '\n' ' '); }

check "3 grader failures and 3 other failures still leave the stage's 4th attempt" "$(run_plan "grader fail grader fail fail grader ok")" 0
check "grader failures have their own logs" "$(logs)" "final_eval_seed7_1.txt final_eval_seed7_1_grader_failure1.txt final_eval_seed7_2.txt final_eval_seed7_2_grader_failure2.txt final_eval_seed7_3.txt final_eval_seed7_4.txt final_eval_seed7_4_grader_failure3.txt "
check "the 4th grader failure stops with an error" "$(run_plan "grader grader grader grader ok") $(grep -c "ERROR: the grader failed in 4 attempts" "${WORK}/log")" "1 1"
check "4 other failures end the stage" "$(run_plan "fail fail fail fail ok") $(logs)" "1 final_eval_seed7_1.txt final_eval_seed7_2.txt final_eval_seed7_3.txt final_eval_seed7_4.txt "

[ "$FAILED" = 0 ] && echo "ALL PASSED"
exit "$FAILED"
