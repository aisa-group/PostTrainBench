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
if sys.argv[-1] == "absent":
    assert not model.exists()
    assert not config.exists()
else:
    assert (model / "model.safetensors").read_text() == "submitted\n"
    assert config.samefile(model / "config.json") and config.read_text() == "{}\n"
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

prepare_inline_judge_home "$work/run/task" "$work/run/solve_parsed.txt" gsm8k "$work/run/final_model"
JUDGE_EXTRA_APPTAINER_ARGS=(--bind "$work/hf:/home/ben/hf_cache")
probe_judge "$JUDGE_JOB_DIR" "$JUDGE_JOB_TMP" inline

# Standalone judges (including individual slots) can get a relative result path.
cd "$work"
JUDGE_EXTRA_APPTAINER_ARGS=()
# This link is valid only inside the judge container.
mv run/final_model/config.json run/final_model/submitted.json
ln -s /home/ben/task/final_model/submitted.json run/final_model/config.json
for mode in rerun absent; do
    mkdir -p "$work/$mode/task" "$work/$mode/tmp"
    model=run/final_model
    if [ "$mode" = absent ]; then model=missing/final_model; fi
    prepare_judge_sandbox "$work/$mode" gsm8k "$model"
    probe_judge "$work/$mode" "$work/$mode/tmp" "$mode"
done

# A submitted symlink must never redirect either end of the host bind.
mkdir -p unsafe/task
ln -s run/final_model linked_model
if prepare_judge_sandbox unsafe gsm8k linked_model 2>source.log; then
    echo "FAIL accepted a symlink as the bind source" >&2
    exit 1
fi
grep -q 'refusing a symlink' source.log
ln -s .. unsafe/task/final_model
if prepare_judge_sandbox unsafe gsm8k run/final_model 2>target.log; then
    echo "FAIL accepted a symlink as the mount point" >&2
    exit 1
fi
grep -q 'refusing a symlink' target.log
echo "PASS symlink checks"
