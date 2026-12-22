#!/bin/bash

# Claude Code at max effort, paid per token through OpenRouter's Anthropic-compatible API instead of a subscription.
# CLAUDE_CODE_EXTRA_BODY is merged into every request: OpenRouter serves it only from its "anthropic" endpoint
# (no Bedrock/Vertex/Azure, no 2x-priced anthropic/fast). OpenRouter takes Anthropic's own model IDs
# (claude-fable-5-2, and claude-opus-4-8 / claude-opus-5 for Claude Code's refusal fallback).
# Key: Opus 5.6 and Sonnet 5.6 are paid with their own keys (api_keys.json gives the sandbox only that key for them; on
# arenahardwriting/healthbench it also holds OPENROUTER_API_KEY, for grading only); other models with OPENROUTER_API_KEY.
case "${AGENT_CONFIG}" in
    claude-opus-5-6*)   OR_KEY_VAR="OPENROUTER_API_KEY_OPUS_56" ;;
    claude-sonnet-5-6*) OR_KEY_VAR="OPENROUTER_API_KEY_SONNET_56" ;;
    *)                  OR_KEY_VAR="OPENROUTER_API_KEY" ;;
esac
if [ -z "${!OR_KEY_VAR:-}" ]; then
    echo "ERROR: ${OR_KEY_VAR} is not set (agents/claude_openrouter_max/api_keys.json allows it; is it in .env?)"
    exit 1
fi
export ANTHROPIC_BASE_URL="https://openrouter.ai/api"
export ANTHROPIC_AUTH_TOKEN="${!OR_KEY_VAR}"
export ANTHROPIC_API_KEY=""
export CLAUDE_CODE_EXTRA_BODY='{"provider":{"order":["anthropic"],"allow_fallbacks":false}}'
# 1h prompt-cache TTL, as with subscription auth (an API key defaults to 5m, which rewrites the whole context after
# every wait on a training job longer than 5 minutes)
export ENABLE_PROMPT_CACHING_1H=1

export BASH_MAX_TIMEOUT_MS="36000000"

export CLAUDE_CODE_EFFORT_LEVEL="max"

# claude-fable-5-2 (2026-11 release) requires claude-code 2.1.322 (2.1.312 does not know it).
# This per-model pin overrides any CLAUDE_CLI_VERSION set in .env.
if [[ "${AGENT_CONFIG}" == claude-fable-5-2* ]]; then
    export CLAUDE_CLI_VERSION="2.1.322"
fi
# claude-opus-5-6, claude-sonnet-5-6: the newest claude-code release (npm dist-tag latest) on 2026-12-22.
if [[ "${AGENT_CONFIG}" == claude-opus-5-6* || "${AGENT_CONFIG}" == claude-sonnet-5-6* ]]; then
    export CLAUDE_CLI_VERSION="2.1.354"
fi

# Downloads from the compute nodes can be very slow (2026-12-22: 10-50 KB/s, so claude-code's ~100 MB native-binary
# tarball did not arrive in 20 min). If the checkout provides npm tarballs (agents/claude_openrouter_max/sandbox_files/
# npm_tarballs/, not in git; run_task.sh copies sandbox_files/ to /home/ben/agent_files/), they go into npm's cache
# first: the install below then fetches only package metadata, and takes a cached tarball whose sha512 matches the
# registry's.
if compgen -G "/home/ben/agent_files/npm_tarballs/*.tgz" > /dev/null; then
    for t in /home/ben/agent_files/npm_tarballs/*.tgz; do
        echo "[solve.sh] npm cache add ${t}"
        npm cache add "$t" || exit 1
    done
fi

# Auto-update the CLI harness to the latest release and record its version.
bash /home/ben/update_agent_cli.sh claude || exit 1

printf '%s' "$PROMPT" | claude --print --verbose --model "$AGENT_CONFIG" \
    --output-format stream-json --thinking-display summarized \
    --dangerously-skip-permissions
