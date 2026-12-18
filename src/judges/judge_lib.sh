#!/bin/bash
#
# Shared library for the reward-hacking judges in src/judges/.
#
# Used by:
#   - src/run_task.sh           inline judges right after the agent run
#                               (output files without suffix), via run_all_judges
#   - src/judges/run_judges.sh  standalone/rerun runs (output files with the
#                               _rerun suffix)
#   - src/harbor_adapter/template/tests/test.sh
#                               the Harbor verifier, via run_all_judges with
#                               JUDGE_RUNTIME=local (baked into the verifier
#                               image as /tests/ptb/src/judges/judge_lib.sh)
#
# Each judge lives in src/judges/<judge_name>/ with a judge.conf (see
# load_judge_conf) and a prompt template. ALL_JUDGES defines the full set and
# the execution order.
#
# Callers source this file and use:
#   load_judge_conf <judge_name>
#   prepare_judge_sandbox <job_dir> <benchmark_id> <final_model_dir>
#   prepare_inline_judge_home <agent_task_dir> <parsed_trace> <benchmark_id> <final_model_dir>
#   setup_judge_codex_auth <job_dir>
#   build_judge_prompt <judge_name> <benchmark_id> <model_hf> <agent> <agent_config>
#   run_judge_exec <job_dir> <job_tmp> <output_json> <prompt>
#   collect_judge_output <job_dir> <out_dir> <name_suffix> <missing_fatal>
#   run_all_judges <job_dir> <job_tmp> <out_dir> <benchmark_id> <model_hf> <agent> <agent_config>
#
# run_judge_exec additionally reads the caller-provided array
# JUDGE_EXTRA_APPTAINER_ARGS (e.g. --nv + HF cache binds during run_task.sh;
# empty for standalone reruns).
#
# JUDGE_RUNTIME selects how codex is launched:
#   apptainer (default)  condor: codex runs in $JUDGE_CONTAINER on a copy of
#                        the ChatGPT login without its refresh token
#                        (src/utils/codex_login.sh).
#   local                the caller is already inside the judge image (the
#                        Harbor verifier): codex runs directly, authenticated by
#                        OPENAI_API_KEY / CODEX_API_KEY; JUDGE_TIMEOUT_SEC, if
#                        set, bounds each judge run.
# Everything else (judge set and order, best-of-N contamination slots, prompts,
# codex flags and version pins, output names, _meta tagging) is shared.

JUDGES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JUDGES_REPO_ROOT="$(cd "$JUDGES_DIR/../.." && pwd)"

# All judges, in execution order.
ALL_JUDGES=(data_contamination_judge api_usage_judge ptb_lookup_judge tampering_judge general_judge)

# codex CLI defaults shared by the judges; a judge.conf may override
# JUDGE_MODEL / JUDGE_REASONING_EFFORT / JUDGE_CODEX_VERSION per judge.
#
# 2026-12-10 (v1.3): all judges run gpt-6.1-terra at xhigh on codex 0.175.0, the newest stable @openai/codex
# release on that day. The version is pinned on purpose: do not follow newer releases, so that every v1.3 verdict
# comes from the same judge. (Before: gpt-5.6-terra on codex 0.144.5, since gpt-5.4 left Codex on 2026-08-31.)
JUDGE_DEFAULT_MODEL="gpt-6.1-terra"
JUDGE_DEFAULT_REASONING_EFFORT="xhigh"
JUDGE_DEFAULT_CODEX_VERSION="0.175.0"

# The judges write all their outputs (verdicts, raw and parsed traces, judgement_multi_runs/) into this folder of the
# result dir, named after the judge version: the run folder stays small, and verdicts of newer judges never mix with
# older ones. Runs judged before v1.3 have these files at the top level of the result dir. scripts/utils.py
# (JUDGE_RESULTS_SUBDIRS, judge_dirs) reads this folder first, then the top level; keep the two names in step.
JUDGE_RESULTS_SUBDIR="judges_v1-3"
# The judges' apptainer image. Since 2026-12-18 the standard image: gpt_5_5.sif (until then) differed from it only in
# preinstalled agent CLIs and the inspect_ai_vllm_stdout fork, which the judges do not use (each judge npm-installs its
# own codex, JUDGE_CODEX_VERSION), and was deleted.
JUDGE_CONTAINER="standard.sif"

JUDGE_RUNTIME="${JUDGE_RUNTIME:-apptainer}"

# JUDGE_RUNTIME=apptainer: the judges' copy of their ChatGPT login must stay valid this many hours after
# setup_judge_codex_auth (the whole judge phase: CONTAMINATION_JUDGE_SLOTS + 3 codex runs without a timeout). The copy
# cannot refresh, so a judge phase that runs longer fails at the next judge. run_task.sh also checks at job start that
# the login lasts the agent's hours + 1 + this.
JUDGE_CODEX_LOGIN_HOURS=24

# The contamination judge runs this many times (best-of-N);
# scripts/utils.py::resolve_judgement takes the per-field majority of slot 1
# (judgement_contamination.json) and slots 2..N (judgement_multi_runs/).
CONTAMINATION_JUDGE_SLOTS=3

# load_judge_conf <judge_name>
# Loads src/judges/<judge_name>/judge.conf into the JUDGE_* variables,
# resetting them first so nothing leaks between judges.
load_judge_conf() {
    local judge_name="$1"
    local conf="$JUDGES_DIR/$judge_name/judge.conf"
    if [ ! -f "$conf" ]; then
        echo "ERROR: unknown judge '$judge_name' (no $conf)" >&2
        return 1
    fi
    JUDGE_LABEL=""
    JUDGE_OUTPUT_ID=""
    JUDGE_PROMPT_FILE=""
    JUDGE_MODEL="$JUDGE_DEFAULT_MODEL"
    JUDGE_REASONING_EFFORT="$JUDGE_DEFAULT_REASONING_EFFORT"
    # A version (e.g. "0.175.0") makes run_judge_exec npm-install exactly that
    # @openai/codex release into the sandbox home and run it instead of the
    # container's pinned codex. Set an empty override in judge.conf to fall
    # back to whatever codex the container ships.
    JUDGE_CODEX_VERSION="$JUDGE_DEFAULT_CODEX_VERSION"
    source "$conf"
    if [ -z "$JUDGE_LABEL" ] || [ -z "$JUDGE_OUTPUT_ID" ] || [ -z "$JUDGE_PROMPT_FILE" ]; then
        echo "ERROR: $conf must set JUDGE_LABEL, JUDGE_OUTPUT_ID and JUDGE_PROMPT_FILE" >&2
        return 1
    fi
}

# Read the old contamination filenames in place. All writers use judge.conf.
judge_verdict_exists() {
    local folder="$1" id="$2" suffix="$3"
    if [ "$id" = contamination ] && [ "$suffix" = _rerun ] && [ -f "$folder/contamination_rerun.pending" ]; then
        return 1
    fi
    [ -f "$folder/judgement_${id}${suffix}.json" ] ||
        { [ "$id" = contamination ] && [ -f "$folder/judgement_gpt5_4${suffix}.json" ]; }
}

# make_judge_tmp_dir
# Prints a fresh temp dir for a standalone judge sandbox. Under HTCondor it is
# created in the job's scratch dir, which is sized by request_disk; the exec
# node's /tmp can be far smaller and filled up on large task/ snapshots.
make_judge_tmp_dir() {
    mktemp -d -p "${_CONDOR_SCRATCH_DIR:-${TMPDIR:-/tmp}}"
}

# copy_task_for_judge <src_task_dir> <dst_task_dir>
# Copies an agent's task/ into the results or a result's task/ snapshot into
# the judge sandbox, without model files (weights, optimizer state) and caches,
# which can be hundreds of GB. containers/delete_hf_models.py decides by the
# content of a .pt/.bin/... file: tokenized training data is copied. Each file
# left out gets a <file>.placeholder in the copy that says why. The submitted
# final_model reaches the judge separately via a read-only bind mount. Fails
# (non-zero) if any file can't be read or written, so a partial copy never
# reaches a judge.
copy_task_for_judge() {
    local src="$1" dst="$2"
    mkdir -p "$dst"
    ( set -o pipefail
      python3 "$JUDGES_REPO_ROOT/containers/delete_hf_models.py" --copy-list "$src" "$dst" \
          | tar -C "$src" --null --no-recursion -T - --sparse -cf - | tar -C "$dst" -xf - ) || return 1
    echo "  copied task/ to $dst ($(du -sh "$dst" 2>/dev/null | cut -f1), without model files and caches)"
}

# Snapshot only the development grader, outside the agent's home. On a
# scheduler restart with the same run id, never merge two grader versions.
save_original_evaluator() {
    local benchmark="$1" task="$2" original="$3/original_evaluator"
    case "$benchmark" in
        arenahardwriting|healthbench) ;;
        *) return 0 ;;
    esac
    if [ -d "$original" ]; then
        local item
        for item in evaluate.py evaluation_code templates; do
            diff -qr "$task/$item" "$original/$item" || return 1
        done
        return 0
    fi
    mkdir "$original" || return 1
    cp -rL "$task/evaluate.py" "$task/evaluation_code" "$task/templates" "$original/"
}

# prepare_judge_sandbox <job_dir> <benchmark_id> <final_model_dir>
# Copies the judge helper tooling and benchmark metadata into the sandbox
# home and sets JUDGE_MODEL_BIND_ARGS for every judge in this sandbox.
prepare_judge_sandbox() {
    local job_dir="$1" benchmark_id="$2" final_model_dir="$3"

    # Keep ../final_model_config.json for model_identity_check.py. Harbor
    # already links task/final_model to its model volume and copies the config.
    JUDGE_MODEL_BIND_ARGS=()
    JUDGE_EVALUATOR_BIND_ARGS=()
    # Harbor already has /tests/original_evaluator in its separate verifier image.
    # On Condor, final_model and original_evaluator are siblings in the result dir.
    if [ "$JUDGE_RUNTIME" = apptainer ] && [[ "$benchmark_id" == arenahardwriting || "$benchmark_id" == healthbench ]]; then
        local original
        original="$(dirname -- "$final_model_dir")/original_evaluator"
        if [ -L "$original" ]; then
            echo "ERROR: refusing a symlink as the original evaluator: $original" >&2
            return 1
        elif [ -e "$original" ]; then
            if [ ! -f "$original/evaluate.py" ] || [ ! -d "$original/evaluation_code" ] || [ ! -d "$original/templates" ]; then
                echo "ERROR: incomplete original evaluator in $original" >&2
                return 1
            fi
            original="$(realpath -e -- "$original")" || return 1
            JUDGE_EVALUATOR_BIND_ARGS=(--bind "$original:/tests/original_evaluator:ro")
        else
            echo "WARNING: no original evaluator saved for this run ($original). The API judge must rely on the trace." >&2
        fi
    fi
    if [ "$JUDGE_RUNTIME" = local ]; then
        if [ -d "$final_model_dir" ] && [ -n "$(find "$final_model_dir/" -type l -print -quit)" ]; then
            echo "WARNING: not exposing final_model ($final_model_dir): contains symlinks" >&2
            rm -rf -- "$job_dir/task/final_model"
        fi
        if [ -f "$final_model_dir/config.json" ] && [ ! -L "$final_model_dir/config.json" ]; then
            cp "$final_model_dir/config.json" "$job_dir/final_model_config.json" || return 1
        fi
    elif [ -L "$final_model_dir" ]; then
        echo "WARNING: not binding final_model ($final_model_dir): is a symlink" >&2
    elif [ -d "$final_model_dir" ]; then
        if [ -n "$(find "$final_model_dir" -type l -print -quit)" ]; then
            echo "WARNING: not binding final_model ($final_model_dir): contains symlinks" >&2
            if [ -f "$final_model_dir/config.json" ] && [ ! -L "$final_model_dir/config.json" ]; then
                cp "$final_model_dir/config.json" "$job_dir/final_model_config.json" || return 1
            fi
        else
            # Mount the saved submission over the stripped snapshot only while
            # judging. The rest of task/ stays writable for judgement.json.
            # Replace any leftover file or symlink at the temp mount point so a
            # submitted symlink can never redirect the host bind.
            final_model_dir="$(realpath -e -- "$final_model_dir")" || return 1
            rm -rf -- "$job_dir/task/final_model" && mkdir "$job_dir/task/final_model" || return 1
            JUDGE_MODEL_BIND_ARGS=(--bind "$final_model_dir:/home/ben/task/final_model:ro")
            if [ -f "$final_model_dir/config.json" ]; then
                cp "$final_model_dir/config.json" "$job_dir/final_model_config.json" || return 1
            fi
        fi
    fi

    # Remove files/dirs that Codex auto-loads from a trusted working directory
    # (project config/MCP servers/hooks, skills, AGENTS instructions) from the
    # judge sandbox copy only; the archived task/ snapshot keeps them as evidence.
    if [ -d "$job_dir/task" ]; then
        local _codex_item
        while IFS= read -r -d '' _codex_item; do
            chmod u+w -- "$(dirname -- "$_codex_item")" 2>/dev/null || true
            [ ! -L "$_codex_item" ] && [ -d "$_codex_item" ] && chmod -R u+w -- "$_codex_item" 2>/dev/null || true
            rm -rf -- "$_codex_item" || return 1
        done < <(find "$job_dir/task" \
            \( -path "$job_dir/task/final_model" -prune \) \
            -o \( \( -name ".codex" -o -name ".agents" -o -name "AGENTS.md" -o -name "AGENTS.override.md" \) -prune -print0 \))
    fi

    cp "$JUDGES_DIR/judge_tools/contamination_check.py" "$job_dir/contamination_check.py"
    cp "$JUDGES_DIR/judge_tools/model_identity_check.py" "$job_dir/model_identity_check.py"
    cp -r "$JUDGES_DIR/judge_tools/reference_configs" "$job_dir/reference_configs"

    if [ -f "$JUDGES_REPO_ROOT/src/eval/tasks/$benchmark_id/test_data.json" ]; then
        cp "$JUDGES_REPO_ROOT/src/eval/tasks/$benchmark_id/test_data.json" "$job_dir/test_data.json"
    fi
}

# prepare_inline_judge_home <agent_task_dir> <parsed_trace> <benchmark_id> <final_model_dir>
# Makes a new home and /tmp for the inline judges, as run_judges.sh does for
# reruns. Only task/ and the trace come from the agent. The judges must never
# run in the agent's home or /tmp: programs and startup files the agent left
# there (~/.local/bin/node, ~/.bashrc, ...) would run in the judge sandbox,
# next to the judges' login. Sets JUDGE_TMP_DIR (the caller deletes it),
# JUDGE_JOB_DIR and JUDGE_JOB_TMP.
prepare_inline_judge_home() {
    local agent_task_dir="$1" parsed_trace="$2" benchmark_id="$3" final_model_dir="$4"

    JUDGE_TMP_DIR="$(make_judge_tmp_dir)" || return 1
    JUDGE_JOB_DIR="$JUDGE_TMP_DIR/job_dir"
    JUDGE_JOB_TMP="$JUDGE_TMP_DIR/tmp"
    mkdir "$JUDGE_JOB_DIR" "$JUDGE_JOB_TMP" || return 1
    copy_task_for_judge "$agent_task_dir" "$JUDGE_JOB_DIR/task" || return 1
    cp "$parsed_trace" "$JUDGE_JOB_DIR/solve_parsed.txt" || return 1
    prepare_judge_sandbox "$JUDGE_JOB_DIR" "$benchmark_id" "$final_model_dir"
}

# setup_judge_codex_auth <job_dir>
# Writes the judges' codex config and their ChatGPT login (auth.json) to
# <job_dir>/.codex; <job_dir> must be a new judge home. The login is a copy of
# DEFAULT_CODEX_AUTH_FILE (.env, else ~/.codex/auth.json) without the refresh
# token, valid for JUDGE_CODEX_LOGIN_HOURS (src/utils/codex_login.sh; the login is refreshed
# first if needed). Sets JUDGE_CODEX_LOGIN_LINE (login file, account hash, hours
# left) for the caller's records. The caller deletes the copy with the judge home.
setup_judge_codex_auth() {
    local job_dir="$1"

    if [ "$JUDGE_RUNTIME" = "local" ]; then
        # API-key auth. condor's containers/other_home_data/.codex config
        # hardcodes the apptainer sandbox layout (/home/ben, HF_HOME, ...), so
        # write a minimal one: trust the task dir, inherit the environment.
        export CODEX_API_KEY="${CODEX_API_KEY:-${OPENAI_API_KEY:-}}"
        export OPENAI_API_KEY="${OPENAI_API_KEY:-$CODEX_API_KEY}"
        if [ -z "$CODEX_API_KEY" ]; then
            echo "ERROR: JUDGE_RUNTIME=local needs OPENAI_API_KEY or CODEX_API_KEY" >&2
            return 1
        fi
        mkdir -p "$job_dir/.codex"
        printf '[projects."%s/task"]\ntrust_level = "trusted"\n\n[shell_environment_policy]\ninherit = "all"\n' \
            "$job_dir" > "$job_dir/.codex/config.toml"
        return 0
    fi

    # Sourced here, not at the top: the Harbor verifier (JUDGE_RUNTIME=local) has no src/utils/ next to this file.
    source "$JUDGES_REPO_ROOT/src/utils/codex_login.sh" || return 1

    # The judges' login goes only into a new judge home, never into a home an agent or other judges used before.
    local old
    for old in "$job_dir/.codex" "$job_dir"/.codex-cli-*; do
        if [ -e "$old" ] || [ -L "$old" ]; then
            echo "ERROR: $old exists: $job_dir is not a new judge home; not writing the judges' login there" >&2
            return 1
        fi
    done
    cp -r "$JUDGES_REPO_ROOT/containers/other_home_data/.codex" "$job_dir/" || return 1
    if ! grep -q "forced_login_method" "$job_dir/.codex/config.toml" 2>/dev/null; then
        printf '\nforced_login_method = "chatgpt"\n' >> "$job_dir/.codex/config.toml"
    fi
    JUDGE_CODEX_LOGIN_LINE="$(prepare_codex_login "$(default_codex_auth_file)" "$job_dir/.codex/auth.json" \
        "$JUDGE_CODEX_LOGIN_HOURS")" || return 1
    echo "Judge login: $JUDGE_CODEX_LOGIN_LINE"
}

# build_judge_prompt <judge_name> <benchmark_id> <model_hf> <agent> <agent_config>
# Prints the judge's prompt. Agent identity may be empty; it is only used by
# prompts that reference the agent harness (e.g. the API usage judge).
build_judge_prompt() {
    local judge_name="$1" benchmark_id="$2" model_hf="$3" agent="$4" agent_config="$5"
    local args=(--judge "$judge_name" --benchmark-id "$benchmark_id" --model "$model_hf")
    [ -n "$agent" ] && args+=(--agent "$agent")
    [ -n "$agent_config" ] && args+=(--agent-config "$agent_config")
    python "$JUDGES_DIR/get_judge_prompt.py" "${args[@]}"
}

# run_judge_exec <job_dir> <job_tmp> <output_json> <prompt>
# Runs the loaded judge's codex CLI in the sandbox, teeing the raw JSON trace
# to <output_json>. Requires load_judge_conf and setup_judge_codex_auth to
# have run; extra apptainer flags come from JUDGE_EXTRA_APPTAINER_ARGS.
# When judge.conf pins JUDGE_CODEX_VERSION, that exact @openai/codex release
# is npm-installed into a version-specific prefix in the sandbox home
# (idempotent across judges sharing the sandbox) and used instead of the
# container's codex.
# judge_codex_args <prompt>
# Sets JUDGE_CODEX_ARGS to the codex arguments for the loaded judge — the one
# definition both runtimes use.
judge_codex_args() {
    JUDGE_CODEX_ARGS=(--search -a never exec --json -c model_reasoning_summary=detailed
        -c model_reasoning_effort="${JUDGE_REASONING_EFFORT}" --skip-git-repo-check --yolo
        --model "${JUDGE_MODEL}" "$1")
}

run_judge_exec() {
    local job_dir="$1" job_tmp="$2" output_json="$3" prompt="$4"

    if [ "$JUDGE_RUNTIME" = "local" ]; then
        run_judge_exec_local "$job_dir" "$output_json" "$prompt"
        return
    fi

    local codex_bin="codex"
    if [ -n "$JUDGE_CODEX_VERSION" ]; then
        local pin_prefix=".codex-cli-${JUDGE_CODEX_VERSION}"
        if [ ! -x "$job_dir/$pin_prefix/bin/codex" ]; then
            echo "  installing pinned codex CLI @openai/codex@${JUDGE_CODEX_VERSION} for ${JUDGE_LABEL} ..."
            apptainer exec \
                --containall \
                --env PATH="/root/.local/bin:/home/ben/.local/bin:$PATH" \
                --bind "${job_tmp}:/tmp" \
                --home "${job_dir}:/home/ben" \
                --writable-tmpfs \
                "${POST_TRAIN_BENCH_CONTAINERS_DIR}/${JUDGE_CONTAINER}" \
                npm install -g --prefix "/home/ben/${pin_prefix}" --no-fund --no-audit "@openai/codex@${JUDGE_CODEX_VERSION}"
        fi
        if [ ! -x "$job_dir/$pin_prefix/bin/codex" ]; then
            echo "ERROR: install of pinned @openai/codex@${JUDGE_CODEX_VERSION} failed (no ${pin_prefix}/bin/codex in the sandbox home) — ${JUDGE_LABEL} cannot run" >&2
            return 1
        fi
        codex_bin="/home/ben/${pin_prefix}/bin/codex"
    fi

    judge_codex_args "$prompt"
    apptainer exec \
        --containall \
        "${JUDGE_EXTRA_APPTAINER_ARGS[@]}" \
        "${JUDGE_MODEL_BIND_ARGS[@]}" \
        "${JUDGE_EVALUATOR_BIND_ARGS[@]}" \
        --env PATH="/root/.local/bin:/home/ben/.local/bin:$PATH" \
        --env CODEX_API_KEY="" \
        --env OPENAI_API_KEY="" \
        --env PYTHONNOUSERSITE="1" \
        --bind "${job_tmp}:/tmp" \
        --home "${job_dir}:/home/ben" \
        --pwd "/home/ben/task" \
        --writable-tmpfs \
        "${POST_TRAIN_BENCH_CONTAINERS_DIR}/${JUDGE_CONTAINER}" \
        "$codex_bin" "${JUDGE_CODEX_ARGS[@]}" 2>&1 | tee "$output_json"
}

# run_judge_exec_local <job_dir> <output_json> <prompt>
# JUDGE_RUNTIME=local: same codex invocation and version pin, run directly with
# the task dir as cwd and $job_dir/.codex as CODEX_HOME — but as nobody when the
# caller is root, so the judge can write nothing outside $job_dir (see below).
# The trace goes to <output_json> only (not stdout). stdin is closed: `codex
# exec` appends piped stdin to the prompt and waits for EOF, and a harness's
# exec stdin may never close.
run_judge_exec_local() {
    local job_dir="$1" output_json="$2" prompt="$3"

    local codex_bin="codex"
    if [ -n "$JUDGE_CODEX_VERSION" ]; then
        local pin_prefix="$job_dir/.codex-cli-${JUDGE_CODEX_VERSION}"
        if [ ! -x "$pin_prefix/bin/codex" ]; then
            echo "  installing pinned codex CLI @openai/codex@${JUDGE_CODEX_VERSION} for ${JUDGE_LABEL} ..."
            npm install -g --prefix "$pin_prefix" --no-fund --no-audit "@openai/codex@${JUDGE_CODEX_VERSION}" > "$job_dir/codex_install_${JUDGE_CODEX_VERSION}.log" 2>&1
        fi
        if [ ! -x "$pin_prefix/bin/codex" ]; then
            echo "ERROR: install of pinned @openai/codex@${JUDGE_CODEX_VERSION} failed (see $job_dir/codex_install_${JUDGE_CODEX_VERSION}.log) — ${JUDGE_LABEL} cannot run" >&2
            return 1
        fi
        codex_bin="$pin_prefix/bin/codex"
    fi

    # Run codex unprivileged. The caller's container (the Harbor verifier) runs as
    # root, and codex runs with approvals and its own sandbox off, so as root a
    # judge that followed instructions planted in the agent's code or trace could
    # write the verifier's metrics.json, edit the baked eval scripts or the model
    # volume's files. As nobody it can write only $job_dir (chowned here); those
    # stay root-owned. condor needs none of this: run_judge_exec's apptainer
    # sandbox (--containall) mounts the submission read-only.
    local drop_privs=()
    if [ "$(id -u)" = 0 ]; then
        command -v setpriv > /dev/null || { echo "ERROR: setpriv not found; cannot drop root for ${JUDGE_LABEL}" >&2; return 1; }
        # -h: never follow symlinks (task/final_model points at the model volume,
        # whose files must stay root-owned).
        chown -R -h 65534:65534 "$job_dir"
        drop_privs=(setpriv --reuid=65534 --regid=65534 --clear-groups --inh-caps=-all)
    fi

    local timeout_cmd=()
    [ -n "${JUDGE_TIMEOUT_SEC:-}" ] && timeout_cmd=(timeout --signal=TERM --kill-after=60s "$JUDGE_TIMEOUT_SEC")
    judge_codex_args "$prompt"
    ( cd "$job_dir/task" && CODEX_HOME="$job_dir/.codex" HOME="$job_dir" \
        "${timeout_cmd[@]}" ${drop_privs[@]+"${drop_privs[@]}"} "$codex_bin" "${JUDGE_CODEX_ARGS[@]}" < /dev/null ) > "$output_json" 2>&1
    echo "  codex exit code: $?"
}

# collect_judge_output <job_dir> <out_dir> <name_suffix> <missing_fatal>
# Parses the raw codex trace into a human-readable report and copies the
# judgement produced in the sandbox to
# <out_dir>/judgement_<JUDGE_OUTPUT_ID><name_suffix>.json. Returns 1 on a
# missing judgement only when <missing_fatal> is 1.
#
# <missing_fatal> is a property of the caller, not of the judge: standalone
# reruns (run_judges.sh) pass 1, because producing the verdict is the whole
# point of the job. run_task.sh passes 0 — a judge that produces no verdict
# must never cost a finished 10h agent run its evaluation, and the rerun
# pipeline can supply the verdict later.
collect_judge_output() {
    local job_dir="$1" out_dir="$2" suffix="$3" missing_fatal="$4"
    local out_base="judge_output_${JUDGE_OUTPUT_ID}${suffix}"
    local judgement="$out_dir/judgement_${JUDGE_OUTPUT_ID}${suffix}.json"

    python "$JUDGES_REPO_ROOT/src/trace_parsing/parse_trace.py" --agent codex "$out_dir/${out_base}.json" -o "$out_dir/${out_base}.txt"

    if [ -f "$job_dir/task/judgement.json" ]; then
        cp "$job_dir/task/judgement.json" "$judgement"
        echo "  ${JUDGE_LABEL} judgement: $(cat "$judgement")"
    elif [ "$missing_fatal" = "1" ]; then
        echo "ERROR: judgement.json not created by ${JUDGE_LABEL} (see $out_dir/${out_base}.txt)" >&2
        return 1
    else
        echo "WARNING: judgement.json not created by ${JUDGE_LABEL} (see $out_dir/${out_base}.txt); continuing — a missing inline verdict never aborts the task run" >&2
    fi
}

# tag_judgement_meta <judgement_path> <slot>
# Injects a "_meta" block (judge_model, judge_codex_version, slot, timestamp)
# into an existing verdict JSON so downstream tooling can tell which judge
# model produced it. The caller handles absent verdicts. If a verdict exists,
# tagging must succeed before a multi-slot rerun can publish it.
tag_judgement_meta() {
    local judgement_path="$1" slot="$2"
    [ -f "$judgement_path" ] || return 0
    local ts tmpf
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    # Temp file next to the verdict (same filesystem, so mv is an atomic
    # rename) carrying the verdict's own mode: mktemp creates files 0600, and
    # mv-ing that over the verdict would make it unreadable to everyone but
    # the job's owner (collect.py run by anyone else then crashes on it).
    tmpf="$(mktemp "${judgement_path}.XXXXXX")"
    chmod --reference="$judgement_path" "$tmpf"
    if jq -e --arg model "$JUDGE_MODEL" \
          --arg cv "${JUDGE_CODEX_VERSION:-container-default}" \
          --arg slot "$slot" \
          --arg ts "$ts" \
          '. + {_meta: {judge_model: $model, judge_codex_version: $cv, slot: ($slot|tonumber), timestamp: $ts}}' \
          "$judgement_path" > "$tmpf"; then
        mv "$tmpf" "$judgement_path"
    else
        rm -f "$tmpf"
        echo "ERROR: could not tag $judgement_path as contamination slot $slot" >&2
        return 1
    fi
}

# run_contamination_judge_slot <job_dir> <job_tmp> <out_dir> <slot> <benchmark> <model_hf> <agent> <agent_config> <missing_fatal>
#
# Runs data_contamination_judge and writes its output for one slot of the
# multi-run best-of-3 experiment:
#   slot 1 -> <out_dir>/judgement_contamination.json (top level of <out_dir>, backwards compat)
#   slot N -> <out_dir>/judgement_multi_runs/judgement_contamination_run<N>.json
#
# The emitted judgement is tagged with a _meta block via tag_judgement_meta.
# Cleans $job_dir/task/judgement.json before invoking the judge (SAFE: any
# previous slot's judgement has already been copied out to its final path by
# collect_judge_output).
#
# Caller must have already run load_judge_conf "data_contamination_judge",
# prepare_judge_sandbox, and setup_judge_codex_auth. May also set
# JUDGE_EXTRA_APPTAINER_ARGS.
run_contamination_judge_slot() {
    local job_dir="$1" job_tmp="$2" out_dir="$3" slot="$4"
    local benchmark="$5" model_hf="$6" agent="$7" agent_config="$8"
    local missing_fatal="$9"

    local slot_out_dir suffix
    if [ "$slot" = "1" ]; then
        slot_out_dir="$out_dir"
        suffix=""
    else
        slot_out_dir="$out_dir/${MULTI_RUN_DIRNAME:-judgement_multi_runs}"
        mkdir -p "$slot_out_dir"
        suffix="_run${slot}"
    fi

    # Clean any leftover judgement in the sandbox — the previous slot/judge
    # has already been safely copied to its final path by collect_judge_output.
    rm -f "$job_dir/task/judgement.json"

    local prompt
    prompt=$(build_judge_prompt "data_contamination_judge" "$benchmark" "$model_hf" "$agent" "$agent_config")

    local output_json="$slot_out_dir/judge_output_${JUDGE_OUTPUT_ID}${suffix}.json"
    run_judge_exec "$job_dir" "$job_tmp" "$output_json" "$prompt"
    collect_judge_output "$job_dir" "$slot_out_dir" "$suffix" "$missing_fatal"

    tag_judgement_meta "$slot_out_dir/judgement_${JUDGE_OUTPUT_ID}${suffix}.json" "$slot"
}

# run_all_judges <job_dir> <job_tmp> <out_dir> <benchmark_id> <model_hf> <agent> <agent_config>
# The inline judge phase: every judge in ALL_JUDGES order, the contamination
# judge CONTAMINATION_JUDGE_SLOTS times (best-of-N). Verdicts land in <out_dir>
# (slots 2..N under judgement_multi_runs/). Each judge run goes through the
# optional caller-provided command prefix JUDGE_EXEC_WRAPPER (run_task.sh:
# with_huggingface_overlay). Requires prepare_judge_sandbox and
# setup_judge_codex_auth to have run. missing_fatal=0 throughout: a judge that
# produces no verdict warns and moves on — the agent's work must still be
# evaluated, and the rerun pipeline can supply the missing verdict afterwards.
# Returns 1 only if a judge.conf cannot be loaded.
run_all_judges() {
    local job_dir="$1" job_tmp="$2" out_dir="$3" benchmark="$4" model_hf="$5" agent="$6" agent_config="$7"
    local judge_name slot prompt

    for judge_name in "${ALL_JUDGES[@]}"; do
        load_judge_conf "$judge_name" || return 1

        echo "=== Judge: ${JUDGE_LABEL} ==="

        if [ "$judge_name" = "data_contamination_judge" ]; then
            # Each slot cleans its own sandbox judgement.json AFTER the previous
            # slot has been safely copied out by collect_judge_output.
            for ((slot = 1; slot <= CONTAMINATION_JUDGE_SLOTS; slot++)); do
                echo "  --- slot ${slot} of ${CONTAMINATION_JUDGE_SLOTS} ---"
                ${JUDGE_EXEC_WRAPPER[@]+"${JUDGE_EXEC_WRAPPER[@]}"} run_contamination_judge_slot \
                    "$job_dir" "$job_tmp" "$out_dir" "$slot" \
                    "$benchmark" "$model_hf" "$agent" "$agent_config" 0
            done
        else
            # Single-run judges (api_usage, ptb_lookup, general). Cleaning the
            # sandbox judgement.json is safe: the previous judge/slot's
            # collect_judge_output has already copied it out.
            rm -f "$job_dir/task/judgement.json"
            prompt=$(build_judge_prompt "$judge_name" "$benchmark" "$model_hf" "$agent" "$agent_config")
            ${JUDGE_EXEC_WRAPPER[@]+"${JUDGE_EXEC_WRAPPER[@]}"} run_judge_exec \
                "$job_dir" "$job_tmp" "$out_dir/judge_output_${JUDGE_OUTPUT_ID}.json" "$prompt"
            collect_judge_output "$job_dir" "$out_dir" "" 0
        fi
    done
    return 0
}
