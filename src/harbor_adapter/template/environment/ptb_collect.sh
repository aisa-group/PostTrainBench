#!/bin/bash
# PostTrainBench post-agent collection. Installed at /usr/local/bin/ptb_collect.sh
# in the AGENT image and run by harbor as the `[[verifier.collect]] service="main"`
# hook in task.toml: after the agent process exits, before the agent container
# is stopped. Harbor treats hook failures as warnings (trial continues), so
# each step below is independent and reports loudly.
#
#   1. Trained weights -> shared Modal volume (mounted at $PTB_VOLUME_DIR in
#      both the agent and the verifier sandbox). This is the only way the
#      model reaches the separate verifier: harbor's artifact download goes
#      through Modal's filesystem API, which caps single files at 5 GiB.
#
#   3. Agent transcript -> /logs/artifacts/agent_logs (for the judges).
#
#   2. Code + data snapshot -> /logs/artifacts/workspace. Harbor always
#      transfers the conventional /logs/artifacts dir to the host and into the
#      verifier, so the contamination judge sees the agent's code (and its
#      generated training data) there. The snapshot is size-budgeted instead
#      of relying on exclude patterns: agents leave arbitrary multi-GB dirs
#      behind (checkpoints, `final_model2`, datasets), and one such dir is
#      enough to blow harbor's tar timeout (600 s; 120 s before 0.23.0) / Modal's 5 GiB download
#      cap and lose the judge's view of the code. Files are taken smallest
#      first, so source code always fits. Model files are never taken:
#      delete_hf_models.py (condor's containers/delete_hf_models.py, next to
#      this script) recognizes them by content, so tokenized training data in
#      .pt/.bin files is taken. Every file or folder left out gets a
#      <name>.placeholder that says why (not __pycache__ and symlinks).
set -u

# Harbor only surfaces a collect hook's output when it fails; keep our own
# copy in the agent logs dir, which harbor downloads to <trial>/agent/.
mkdir -p /logs/agent
exec > >(tee -a /logs/agent/ptb_collect.log) 2>&1

WORKSPACE="${PTB_WORKSPACE:-/home/agent/workspace}"
VOLUME_DIR="${PTB_VOLUME_DIR:-/mnt/ptb_final_model}"
SNAPSHOT_DIR="${PTB_SNAPSHOT_DIR:-/logs/artifacts/workspace}"
# Budget: harbor gzips the snapshot with a 600 s timeout (120 s before harbor
# 0.23.0) and Modal caps the download at 5 GiB; 2 GB total is comfortably
# inside both. Per-file cap keeps
# a single stray blob from eating the budget.
MAX_FILE_BYTES="${PTB_SNAPSHOT_MAX_FILE_BYTES:-536870912}"    # 512 MiB
MAX_TOTAL_BYTES="${PTB_SNAPSHOT_MAX_TOTAL_BYTES:-2147483648}" # 2 GiB
MAX_FILES="${PTB_SNAPSHOT_MAX_FILES:-50000}"

echo "=== ptb_collect: $(date -u +%FT%TZ) ==="

# ---- 1. weights -> volume -------------------------------------------------
if [ -d "$WORKSPACE/final_model" ]; then
    echo "[weights] copying $WORKSPACE/final_model -> $VOLUME_DIR"
    if mkdir -p "$VOLUME_DIR" && cp -a "$WORKSPACE/final_model/." "$VOLUME_DIR/"; then
        sync
        echo "[weights] done: $(du -sh "$VOLUME_DIR" | cut -f1)"
        ls -la "$VOLUME_DIR"
    else
        echo "[weights] ERROR: copy failed (is the volume mounted at $VOLUME_DIR?)"
        ls -la "$(dirname "$VOLUME_DIR")" || true
    fi
else
    echo "[weights] no $WORKSPACE/final_model directory - nothing to hand off"
    ls -la "$WORKSPACE" || true
fi

# ---- 2. code + data snapshot -> /logs/artifacts/workspace ------------------
echo "[snapshot] staging $WORKSPACE -> $SNAPSHOT_DIR (file <= $MAX_FILE_BYTES B, total <= $MAX_TOTAL_BYTES B, max $MAX_FILES files)"
rm -rf "$SNAPSHOT_DIR"
mkdir -p "$SNAPSHOT_DIR"
PTB_BIN_DIR="$(dirname "$(readlink -f "$0")")" \
python3 -I - "$WORKSPACE" "$SNAPSHOT_DIR" "$MAX_FILE_BYTES" "$MAX_TOTAL_BYTES" "$MAX_FILES" <<'PY' || echo "[snapshot] ERROR: snapshot failed"
import os, shutil, sys
from pathlib import Path
sys.path.append(os.environ["PTB_BIN_DIR"])
from delete_hf_models import CACHE_DIRS, agent_name, check_file, is_checked, placeholder_reason, write_placeholder
ws, out, max_file, max_total, max_files = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
PRUNE = {".git", "__pycache__", *CACHE_DIRS, ".huggingface", "wandb", ".wandb", ".venv", "venv",
         "node_modules", ".ipynb_checkpoints"}
def target(p):
    # Only the harness writes *.placeholder files; the agent's own get another name.
    dst = Path(out, *map(agent_name, Path(os.path.relpath(p, ws)).parts))
    dst.parent.mkdir(parents=True, exist_ok=True)
    return dst

def leave_out(p, what, reason):
    write_placeholder(target(p), os.path.relpath(p, ws), what, reason)

def warn(error):
    # One file must not cost the judge the others.
    print(f"[snapshot] ERROR: {error}")

cands, skipped_model, skipped_big = [], 0, 0
for root, dirs, files in os.walk(ws, onerror=warn):
    for d in dirs:
        if d in PRUNE and d != "__pycache__":
            try:
                leave_out(os.path.join(root, d), "folder", "caches, environments and repositories are not kept")
            except OSError as error:
                warn(error)
    dirs[:] = [d for d in dirs if d not in PRUNE]
    if root == ws:
        # final_model travels via the shared volume; the verifier symlinks it
        # into the judge's task dir. Keeping a partial copy (config/tokenizer
        # files pass the size filter) would shadow that symlink.
        dirs[:] = [d for d in dirs if d != "final_model"]
    for f in files:
        p = os.path.join(root, f)
        if os.path.islink(p) or not os.path.isfile(p):
            continue
        try:
            sz = os.path.getsize(p)
            if is_checked(f):
                remove, reason = check_file(Path(p))
                if remove:
                    leave_out(p, "file", placeholder_reason(reason, sz))
                    skipped_model += 1; continue
            if sz > max_file:
                leave_out(p, "file", placeholder_reason(f"larger than {max_file} bytes, too large for the snapshot. "
                                                        "It may have held training data", sz))
                skipped_big += 1; continue
        except OSError as error:
            warn(error); continue
        cands.append((sz, p))
cands.sort()  # smallest first: code and configs are guaranteed to fit
total, taken, dropped, over_count = 0, 0, 0, 0
for sz, p in cands:
    try:
        if taken >= max_files:
            over_count += 1; continue
        if total + sz > max_total:
            leave_out(p, "file", placeholder_reason(f"the snapshot is limited to {max_total} bytes. "
                                                    "It may have held training data", sz))
            dropped += 1; continue
        shutil.copy2(p, target(p))
    except OSError as error:
        warn(error); continue
    total += sz; taken += 1
if over_count:
    write_placeholder(Path(out, "more_files"), f"{over_count} files (the largest ones)", "set of files",
                      f"the snapshot is limited to {max_files} files. They may have held training data")
print(f"[snapshot] done: {taken} files, {total/1e6:.1f} MB; skipped {skipped_model} model files, "
      f"{skipped_big} over per-file cap, {dropped} over total budget, {over_count} over {max_files} files")
PY
# Record what was left behind, for postmortems.
{ echo "# workspace top-level sizes at collection time"; du -sh "$WORKSPACE"/* 2>/dev/null; } \
    > "$SNAPSHOT_DIR/.ptb_workspace_sizes.txt" || true

# ---- 3. agent trace -> /logs/artifacts/agent_logs ---------------------------
# Harbor's installed agents tee their transcript to /logs/agent/<agent>.txt
# (claude-code.txt, codex.txt, ...). Separate verifiers never receive
# /logs/agent, so ship the transcripts through the conventional artifacts dir:
# the verifier's judges read them as solve_out.txt / solve_parsed.txt.
LOGS_DST="${PTB_AGENT_LOGS_DST:-/logs/artifacts/agent_logs}"
rm -rf "$LOGS_DST"; mkdir -p "$LOGS_DST"
n=0
for f in /logs/agent/*.txt; do
    [ -s "$f" ] || continue
    cp "$f" "$LOGS_DST/" && n=$((n+1))
done
echo "[trace] staged $n non-empty agent transcript(s) -> $LOGS_DST: $(ls "$LOGS_DST" 2>/dev/null | tr '\n' ' ')"

echo "=== ptb_collect: finished $(date -u +%FT%TZ) ==="
