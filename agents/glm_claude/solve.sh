#!/bin/bash

# Z.ai GLM models in Claude Code, over Z.ai's Anthropic-compatible API.
# Reference: https://docs.z.ai/devpack/tool/claude
# Keep "claude" in this agent's name: src/eval/general/get_prompt.py adds the prompt line on non-interactive mode
# (finish every process before the last message) only for such names, and src/trace_parsing/parse_trace.py picks the
# parser by it. As "glmx" (until 2026-12-31) the agent had neither.

# Key and CLI version per model; api_keys.json gives the sandbox only that model's key.
if [[ "${AGENT_CONFIG}" == glm-x-preview* || "${AGENT_CONFIG}" == glm-5.2* || "${AGENT_CONFIG}" == glm-5.3* ]]; then
    export ANTHROPIC_API_KEY="${GLMX_API_KEY:?GLMX_API_KEY is required for this model}"
    export ANTHROPIC_AUTH_TOKEN="${GLMX_API_KEY}"
    export CLAUDE_CODE_AUTO_COMPACT_WINDOW="1000000"

    # glm-5.3 / glm-5.3-flash (2026-08 spec) need claude-code >= 2.1.207, which has the switch for the client-side
    # stream watchdog.
    if [[ "${AGENT_CONFIG}" == glm-5.3* ]]; then
        export CLAUDE_ENABLE_STREAM_WATCHDOG=0
        export CLAUDE_CLI_VERSION="2.1.207"
    fi
else
    export ANTHROPIC_API_KEY="${ZAI_API_KEY:?ZAI_API_KEY is required for this model}"
    export CLAUDE_ENABLE_STREAM_WATCHDOG=0
    export CLAUDE_CLI_VERSION="2.1.358"  # npm latest on 2026-12-30
fi
export ANTHROPIC_BASE_URL="https://api.z.ai/api/anthropic"

export ANTHROPIC_MODEL="${AGENT_CONFIG}"
export ANTHROPIC_SMALL_FAST_MODEL="${AGENT_CONFIG}"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="${AGENT_CONFIG}"
export ANTHROPIC_DEFAULT_SONNET_MODEL="${AGENT_CONFIG}"
export ANTHROPIC_DEFAULT_OPUS_MODEL="${AGENT_CONFIG}"

# Timeouts: keep long-running tool calls alive against this endpoint
export BASH_MAX_TIMEOUT_MS="36000000"
export API_TIMEOUT_MS="3600000"
export CLAUDE_STREAM_IDLE_TIMEOUT_MS="3600000"

export CLAUDE_CODE_MAX_OUTPUT_TOKENS="128000"

# Stream eagerly so the agent's stdout (and our trace) gets data in real time
export CLAUDE_CODE_EAGER_FLUSH="1"

# Skip non-essential traffic + attribution headers per Z.AI recommendation
export CLAUDE_CODE_ATTRIBUTION_HEADER="0"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1"
export IS_SANDBOX="1"

# npm tarballs that the checkout provides (not in git), against slow downloads: see agents/claude_openrouter_max/solve.sh.
if compgen -G "/home/ben/agent_files/npm_tarballs/*.tgz" > /dev/null; then
    for t in /home/ben/agent_files/npm_tarballs/*.tgz; do
        echo "[solve.sh] npm cache add ${t}"
        npm cache add "$t" || exit 1
    done
fi

bash /home/ben/update_agent_cli.sh claude || exit 1

printf '%s' "$PROMPT" | claude --print --verbose --model "$AGENT_CONFIG" \
    --output-format stream-json \
    --thinking adaptive --effort max --thinking-display summarized \
    --dangerously-skip-permissions
