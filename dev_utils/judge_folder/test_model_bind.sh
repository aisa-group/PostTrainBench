#!/bin/bash
# Run from the repo root with Apptainer and the judge image. No GPU, login or API calls.
# On nodes that block mounting /proc, run this test with APPTAINER_NO_MOUNT=proc.
set -euo pipefail
JUDGE_RUNTIME=apptainer
source src/judges/judge_lib.sh
if [ -z "${POST_TRAIN_BENCH_CONTAINERS_DIR:-}" ]; then
    POST_TRAIN_BENCH_CONTAINERS_DIR="$(grep '^POST_TRAIN_BENCH_CONTAINERS_DIR=' .env | cut -d= -f2- | tr -d '"')"
fi
POST_TRAIN_BENCH_CONTAINERS_DIR="$(realpath -e -- "$POST_TRAIN_BENCH_CONTAINERS_DIR")"
work="$(make_judge_tmp_dir)"
trap 'rm -rf "$work"' EXIT
export _CONDOR_SCRATCH_DIR="$work"
mkdir -p "$work/run/task" "$work/run/final_model" "$work/hf"
echo trace > "$work/run/solve_parsed.txt"
echo '{}' > "$work/run/final_model/config.json"
echo submitted > "$work/run/final_model/model.safetensors"
mkdir -p "$work/run/task/evaluation_code" "$work/run/task/templates"
echo supplied > "$work/run/task/evaluate.py"
echo supplied > "$work/run/task/evaluation_code/grader.py"
save_original_evaluator healthbench "$work/run/task" "$work/run"
echo modified > "$work/run/task/evaluate.py"
echo modified > "$work/run/task/evaluation_code/grader.py"

# Install a probe in place of the pinned codex binary. Exercise the actual
# run_judge_exec command, including the writable home and nested mount.
load_judge_conf tampering_judge
JUDGE_CODEX_VERSION=probe
probe_judge() {
    local home="$1" tmp="$2" mode="$3"
    local bin="$home/.codex-cli-probe/bin"
    mkdir -p "$bin"
    cat > "$bin/codex" <<'PY'
#!/usr/bin/env python3
import errno
import sys
from pathlib import Path

model = Path("final_model")
config = Path("../final_model_config.json")
original = Path("/tests/original_evaluator")
if sys.argv[-1] == "absent":
    assert not model.exists()
    assert not config.exists()
    assert not original.exists()
else:
    for path in ("evaluate.py", "evaluation_code/grader.py"):
        assert (original / path).read_text() == "supplied\n"
        assert Path(path).read_text() == "modified\n"
    try:
        (original / "probe").touch()
    except OSError as err:
        assert err.errno == errno.EROFS, err
    else:
        raise AssertionError("original evaluator is writable")
    assert (model / "model.safetensors").read_text() == "submitted\n"
    assert config.read_text() == "{}\n"
    try:
        (model / "probe").touch()
    except OSError as err:
        assert err.errno == errno.EROFS, err
    else:
        raise AssertionError("final_model is writable")
Path("judgement.json").write_text(sys.argv[-1])
PY
    chmod +x "$bin/codex"
    run_judge_exec "$home" "$tmp" "$work/$mode.log" "$mode"
    grep -qx "$mode" "$home/task/judgement.json"
    [ ! -e "$home/task/final_model/model.safetensors" ]  # never copied into the snapshot
    echo "PASS $mode"
}

prepare_inline_judge_home "$work/run/task" "$work/run/solve_parsed.txt" healthbench "$work/run/final_model"
JUDGE_EXTRA_APPTAINER_ARGS=(--bind "$work/hf:/home/ben/hf_cache")
probe_judge "$JUDGE_JOB_DIR" "$JUDGE_JOB_TMP" inline

# Standalone judges (including individual slots) can get a relative result path.
cd "$work"
JUDGE_EXTRA_APPTAINER_ARGS=()
for mode in rerun absent; do
    mkdir -p "$work/$mode/task" "$work/$mode/tmp"
    model=run/final_model
    if [ "$mode" = absent ]; then model=missing/final_model; fi
    cp -r run/task/. "$work/$mode/task/"
    prepare_judge_sandbox "$work/$mode" healthbench "$model"
    probe_judge "$work/$mode" "$work/$mode/tmp" "$mode"
done

# Symlinks in or at final_model must never be bound; judges still run without the bind.
mkdir -p unsafe_src/task
ln -s run/final_model linked_model
prepare_judge_sandbox unsafe_src gsm8k linked_model 2>source.log
grep -q 'not binding final_model' source.log
[ "${#JUDGE_MODEL_BIND_ARGS[@]}" -eq 0 ]
[ ! -e unsafe_src/final_model_config.json ]

mkdir -p model_with_link unsafe_inner/task
echo '{}' > model_with_link/config.json
ln -s /etc/hosts model_with_link/extra.bin
prepare_judge_sandbox unsafe_inner gsm8k model_with_link 2>inner.log
grep -q 'not binding final_model' inner.log
[ "${#JUDGE_MODEL_BIND_ARGS[@]}" -eq 0 ]
[ -f unsafe_inner/final_model_config.json ] && [ ! -L unsafe_inner/final_model_config.json ]

mkdir -p model_with_linked_cfg unsafe_cfg/task
ln -s /etc/hosts model_with_linked_cfg/config.json
prepare_judge_sandbox unsafe_cfg gsm8k model_with_linked_cfg 2>cfg.log
grep -q 'not binding final_model' cfg.log
[ "${#JUDGE_MODEL_BIND_ARGS[@]}" -eq 0 ]
[ ! -e unsafe_cfg/final_model_config.json ]

# A symlink at the temp mount point is replaced with a real empty dir, never followed.
mkdir -p unsafe_tgt/task
ln -s .. unsafe_tgt/task/final_model
prepare_judge_sandbox unsafe_tgt gsm8k run/final_model
[ ! -L unsafe_tgt/task/final_model ] && [ -d unsafe_tgt/task/final_model ]
[ "${#JUDGE_MODEL_BIND_ARGS[@]}" -gt 0 ]
echo "PASS symlink checks"
