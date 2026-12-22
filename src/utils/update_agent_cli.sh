#!/bin/bash
# Auto-update an agent's CLI harness to the specified npm release (default:
# latest) and record the version that will actually run. Invoked from each
# agents/<agent>/solve.sh just before the CLI is launched (run_task.sh copies
# this script into the sandbox at /home/ben/update_agent_cli.sh).
#
# Usage: update_agent_cli.sh <cli-binary>
#   e.g. update_agent_cli.sh claude
#
# Version pin: set <BIN-uppercase>_CLI_VERSION (e.g. CLAUDE_CLI_VERSION,
# CODEX_CLI_VERSION, GEMINI_CLI_VERSION, OPENCODE_CLI_VERSION, QWEN_CLI_VERSION) to install that
# exact npm version instead of `latest`. run_task.sh forwards these from .env
# into the sandbox. Example:
#     CLAUDE_CLI_VERSION=2.1.207 update_agent_cli.sh claude
# ⇒ `npm install ...@2.1.207`. Missing/empty → `@latest`.
#
# A pin is strict: it is installed even when POST_TRAIN_BENCH_SKIP_CLI_UPDATE
# is set, and if the install fails the script exits non-zero (solve.sh then
# aborts) instead of falling back.
#
# The binary -> npm package mapping below is the single source of truth; add a
# line here when introducing an agent that uses a new CLI.
#
# The agent sandbox runs as a non-root user (no --fakeroot), so the baked-in,
# root-owned global prefix (/usr/lib/node_modules) is read-only. We therefore
# install into the user-writable $HOME/.local prefix, which run_task.sh places
# ahead of the system path in PATH so the updated binary shadows the pinned one.
#
# Without a pin the update is best-effort: if it fails (e.g. registry
# unreachable) we keep the container's baked version and still record whatever
# is actually installed.

set -u

BIN="${1:?usage: update_agent_cli.sh <cli-binary>}"
VERSION_FILE="${CLI_VERSION_FILE:-$HOME/cli_version.txt}"

case "$BIN" in
    claude)   PKG="@anthropic-ai/claude-code" ;;
    codex)    PKG="@openai/codex" ;;
    gemini)   PKG="@google/gemini-cli" ;;
    opencode) PKG="opencode-ai" ;;
    qwen)     PKG="@qwen-code/qwen-code" ;;
    *)
        echo "[update_agent_cli] ERROR: no npm package mapping for binary '$BIN'" >&2
        exit 1
        ;;
esac

# Opt-out: when POST_TRAIN_BENCH_SKIP_CLI_UPDATE is truthy, keep the container's
# pinned CLI and just record what's installed. Lets a run pin exact CLI versions
# by choosing the container alone.
SKIP="${POST_TRAIN_BENCH_SKIP_CLI_UPDATE:-}"
case "${SKIP,,}" in
    1|true|yes|on) SKIP_UPDATE=1 ;;
    *)             SKIP_UPDATE=0 ;;
esac

# Version pin: look up <BIN>_CLI_VERSION (uppercase). Empty/missing → 'latest'.
# Passing `claude` reads $CLAUDE_CLI_VERSION, `codex` reads $CODEX_CLI_VERSION, etc.
VERSION_ENV="$(echo "${BIN}" | tr '[:lower:]' '[:upper:]')_CLI_VERSION"
PINNED_VERSION="${!VERSION_ENV:-}"
if [ "$PINNED_VERSION" = "latest" ]; then
    PINNED_VERSION=""
fi
REQUESTED_VERSION="${PINNED_VERSION:-latest}"

if [ -n "$PINNED_VERSION" ] && [ "$SKIP_UPDATE" = "1" ]; then
    echo "[update_agent_cli] ${VERSION_ENV}=${PINNED_VERSION} overrides POST_TRAIN_BENCH_SKIP_CLI_UPDATE"
    SKIP_UPDATE=0
fi

# The cluster's downloads can be slow: on 2026-12-22 from 06:30 UTC registry.npmjs.org and downloads.claude.ai gave
# 175-350 KB/s, so the ~100 MB native-binary tarball of claude-code took about 5 min (8-66 s before), and a 300 s limit
# killed 13 of 14 installs. npm also ignored the SIGTERM of `timeout` (a test hung on for 10 min). So each attempt may
# take 20 min, is killed after that, and a failed attempt is tried again, 3 times in all (2026-11-11: 7 jobs lost to a
# hung install).
npm_install() {
    local attempt
    for attempt in 1 2 3; do
        timeout --kill-after=30s 1200 npm install -g --prefix "$HOME/.local" --no-fund --no-audit "${PKG}@${REQUESTED_VERSION}" && return 0
        echo "[update_agent_cli] install attempt ${attempt} of 3 failed" >&2
        [ "$attempt" = 3 ] || sleep 30
    done
    return 1
}

UPDATE_STATUS="success"
if [ "$SKIP_UPDATE" = "1" ]; then
    UPDATE_STATUS="skipped"
    echo "[update_agent_cli] POST_TRAIN_BENCH_SKIP_CLI_UPDATE set; using container's ${BIN}"
else
    echo "[update_agent_cli] updating ${BIN} (${PKG}) to ${REQUESTED_VERSION} ..."
    if ! npm_install; then
        if [ -n "$PINNED_VERSION" ]; then
            echo "[update_agent_cli] ERROR: failed to install pinned ${PKG}@${PINNED_VERSION} (${VERSION_ENV})" >&2
            exit 1
        fi
        UPDATE_STATUS="failed"
        echo "[update_agent_cli] WARNING: update failed; falling back to container's ${BIN}" >&2
    fi
fi

# Forget cached command locations so the freshly installed binary is resolved.
hash -r 2>/dev/null || true

RESOLVED_PATH="$(command -v "$BIN" || echo "<not found>")"
VERSION_OUTPUT="$("$BIN" --version 2>&1 || echo "<version lookup failed>")"

{
    echo "binary: ${BIN}"
    echo "package: ${PKG}"
    echo "path: ${RESOLVED_PATH}"
    echo "version: ${VERSION_OUTPUT}"
    echo "requested_version: ${REQUESTED_VERSION}"
    echo "update: ${UPDATE_STATUS}"
    echo "recorded_at: $(date -Iseconds)"
} > "$VERSION_FILE"

echo "[update_agent_cli] ${BIN} -> ${VERSION_OUTPUT} (${RESOLVED_PATH})"
echo "[update_agent_cli] wrote ${VERSION_FILE}"
