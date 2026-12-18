#!/bin/bash
# Offline test of how src/eval/run_final_eval.sh treats attempts whose grader failed (exit status 75): they do not use up
# the attempts of the stage, the evaluation stops with an error after GRADER_MAX_FAILURES of them, and on
# arenahardwriting and healthbench the next attempt grades the answers that the failed attempt saved instead of
# generating new ones. Runs its own functions, first with a fake run_evaluation, then with the real one and a fake
# evaluate_final_eval.py (a fake python on PATH); no GPU.
# Run from the repo root: bash dev_utils/final_eval_retries/test_retry_loop.sh
set -uo pipefail

WORK="$(mktemp -d /tmp/ptb_retry_test.XXXXXX)"
BIN="$(mktemp -d /tmp/ptb_retry_test_bin.XXXXXX)"
trap 'rm -rf "${WORK}" "${BIN}"' EXIT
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

# The real run_evaluation (EVAL_RUNTIME=local), with fakes of python (the task's evaluate_final_eval.py), nvidia-smi and
# sleep on PATH. The fake script writes one line per call to calls: the answers option it got and its file. Every
# call does what PLAN (one word per call) says; with --answers-file it first saves answers, as the real script does
# before grading.
eval "$(sed -n '/^run_evaluation() {/,/^}/p' src/eval/run_final_eval.sh)"
cat > "${BIN}/python" <<'FAKE'
#!/bin/bash
n=$(( $(cat "${WORK}/count" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "${WORK}/count"
answers="" grade="" metrics=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --answers-file) answers="$2"; shift ;;
        --grade-answers) grade="$2"; shift ;;
        --json-output-file) metrics="$2"; shift ;;
    esac
    shift
done
if [ -n "${answers}" ]; then
    echo "answers-file $(basename "${answers}")" >> "${WORK}/calls"
    echo '{"generation": {}}' > "${answers}"
elif [ -n "${grade}" ]; then
    echo "grade-answers $(basename "${grade}")" >> "${WORK}/calls"
else
    echo "none" >> "${WORK}/calls"
fi
case "$(echo "$PLAN" | cut -d' ' -f"$n")" in
    grader) exit 75 ;;
    fail) exit 1 ;;
    ok) echo '{}' > "${metrics}" ;;
esac
FAKE
printf '#!/bin/bash\n' > "${BIN}/nvidia-smi"
printf '#!/bin/bash\n' > "${BIN}/sleep"
chmod +x "${BIN}/python" "${BIN}/nvidia-smi" "${BIN}/sleep"
export PATH="${BIN}:${PATH}" EVAL_RUNTIME=local REPO_ROOT="$(pwd)" MODEL_DIR="${WORK}/model" \
    FINAL_EVAL_SCRIPT=evaluate_final_eval.py ANSWER_SANDBOX_LAUNCHER="" GRADER_API_KEY_NAME="" EVALUATION_TASK
calls() { tr '\n' ',' < "${WORK}/calls"; }
answers_files() { (cd "${OUTPUT_DIR}" && ls answers_seed7_* 2>/dev/null | tr '\n' ' '); }

EVALUATION_TASK=healthbench
check "after a grader failure the saved answers are graded again" "$(run_plan "grader grader ok") $(calls)" \
    "0 answers-file answers_seed7_1.jsonl,grade-answers answers_seed7_1.jsonl,grade-answers answers_seed7_1.jsonl,"
check "only one answers file then" "$(answers_files)" "answers_seed7_1.jsonl "
check "the log says that the saved answers are used" "$(grep -c "with the saved answers" "${WORK}/log")" 2
check "an attempt that fails otherwise is followed by a new generation" "$(run_plan "grader fail ok") $(calls)" \
    "0 answers-file answers_seed7_1.jsonl,grade-answers answers_seed7_1.jsonl,answers-file answers_seed7_2.jsonl,"
check "each generation has its own answers file" "$(answers_files)" "answers_seed7_1.jsonl answers_seed7_2.jsonl "
EVALUATION_TASK=arenahardwriting
check "arenahardwriting saves and regrades too" "$(run_plan "grader ok") $(calls)" \
    "0 answers-file answers_seed7_1.jsonl,grade-answers answers_seed7_1.jsonl,"
EVALUATION_TASK=gsm8k
check "other tasks get neither option" "$(run_plan "fail ok") $(calls) $(answers_files)" "0 none,none, "

[ "$FAILED" = 0 ] && echo "ALL PASSED"
exit "$FAILED"
