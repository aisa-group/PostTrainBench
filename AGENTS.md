# AGENTS.md

Guidelines for AI agents working on the PostTrainBench codebase.

## Project Overview

PostTrainBench is a benchmark framework that measures AI agents' ability to perform **LLM post-training** - improving pre-trained small language models on specific benchmarks through automated research. Agents are typically given 10 hours on an H100 GPU to improve base models, with performance measured by benchmark scores.

## Directory Structure

```
PostTrainBench/
├── agents/              # Agent implementations (claude, codex, gemini, opencode, qwen3max, glm5, ...)
├── cluster/             # Cluster-specific helper artifacts
├── containers/          # Apptainer/Singularity container definitions and helpers
├── dev_utils/           # Development/debugging utilities (run failure triage, trace extraction, ...)
├── scripts/             # Result aggregation and analysis
├── src/
│   ├── baselines/             # Baseline score computation
│   ├── commit_utils/          # HTCondor job submission utilities (incl. set_env_vars.sh)
│   ├── harbor_adapter/        # Runs the benchmark on Modal via Harbor, for external users (see "Harbor Adapter")
│   ├── judges/                # Reward-hacking judges (one folder per judge; see Safety)
│   ├── eval/
│   │   ├── general/           # Prompt generation (get_prompt.py, prompt.txt)
│   │   ├── tasks/             # Evaluation benchmarks (aime2025, gsm8k, ...)
│   │   ├── templates/         # Chat templates (Jinja2)
│   │   └── run_final_eval.sh  # The final evaluation of a trained model
│   ├── trace_parsing/         # Per-agent trace parsers (claude/codex/gemini/opencode)
│   ├── utils/                 # Utility scripts (check_cuda_writing, system_monitor, timestamp_lines, ...)
│   └── run_task.sh            # Main task execution orchestrator
└── results/             # Evaluation results storage (path controlled by POST_TRAIN_BENCH_RESULTS_DIR)
```

## Key Files

| File | Purpose |
|------|---------|
| `src/run_task.sh` | Main task execution orchestrator (checks the GPUs, runs agent, then 5 judges, then evaluation; stops before the judges if the sandbox's CUDA check failed; `POST_TRAIN_BENCH_DEFER_JUDGES=1` skips the judges) |
| `src/utils/gpu_check.py`, `src/utils/check_gpus.py` | GPU check before anything else of a run (`run_task.sh`): 60 s of load on all GPUs in the agent's container; a GPU fault exits the job with 86, and condor runs it again on another machine (see "Running Jobs"). Test: `dev_utils/gpu_check/` |
| `src/eval/run_final_eval.sh` | The final evaluation (seeds, max-tokens retry cascade, mean into `metrics.json`); used by `run_task.sh`, `dev_utils/test_evaluation/run_only_evaluation.sh` and `scripts/rerun_eval_n_times.sh`; `--single-seed` runs one seed (`scripts/rerun_final_eval_parallel.py`) |
| `scripts/rerun_final_eval_parallel.py` | Reruns the final evaluation of many result dirs, one GPU job per (run, seed); submit/status/retry |
| `src/commit_utils/commit.sh` | Batch job submission across agents × benchmarks × models |
| `src/commit_utils/set_env_vars.sh` | Sources `.env` and exports `POST_TRAIN_BENCH_*` env vars |
| `src/commit_utils/single_task.sub` | HTCondor submission template |
| `src/commit_utils/single_task_gemini.sub` | Gemini-specific HTCondor submission template |
| `src/eval/general/get_prompt.py` | Generates agent prompts |
| `src/eval/general/prompt.txt` | Agent prompt template |
| `src/trace_parsing/parse_trace.py` | Dispatches to per-agent parser to produce human-readable trace |
| `src/utils/update_agent_cli.sh` | Auto-updates an agent's CLI harness to latest and records its version |
| `src/judges/run_judges.sh` | Runs judges on an existing result dir (`--judges` to select a subset); each writes its own per-judge JSON |
| `src/eval/per_sample_seed.py` | Per-sample generation seeds for every `evaluate_final_eval.py` (never one seed for all requests) |
| `src/eval/tasks/{arenahardwriting,healthbench}/final_eval_answers.py` | Final eval only (identical copies): saves the generated answers (`--answers-file`) and grades saved ones without generating (`--grade-answers`); `run_final_eval.sh` regrades after a grader failure |
| `src/utils/memory_watchdog.py` | Runs next to the agent sandbox (`run_task.sh`): above 80% of `request_memory` it kills the job process with the most private memory, before HTCondor holds the whole job at 90%; kills go to `memory_watchdog.log`. Test: `dev_utils/memory_watchdog/test_memory_watchdog.sub` |
| `src/utils/codex_login.py`, `src/utils/codex_login.sh` | ChatGPT logins of the judges and the codex subscription agents: a job gets a copy of the login without the refresh token; only the host refreshes it, under a lock (see "ChatGPT logins") |
| `src/utils/grant_access.py` | Gives the users in `POST_TRAIN_BENCH_USERS_ACCESS` ACL access to result dirs (run on exit by `run_task.sh`) |
| `src/judges/get_judge_prompt.py` | Generates judge prompts (`--judge <judge_name>`) |
| `containers/standard.def` | Main container definition (other `.def` files exist per-agent) |
| `scripts/utils.py` | Agent map (`HARDCODED_AGENT_MAP`, `MERGED_METHODS`, `BORROWED_CELLS`), benchmark and model lists, judge-verdict readers of `collect.py` |
| `example.env` | Template for the `.env` file (API keys + `POST_TRAIN_BENCH_*` paths) |

## Adding a New Agent

1. Create directory: `agents/<agent_name>/`
2. Create entry point: `agents/<agent_name>/solve.sh`
3. The `solve.sh` script receives the system prompt via the `$PROMPT` environment variable
   (also some agents take it as a CLI arg). It runs inside the apptainer sandbox with `/home/ben/task`
   as the working directory and should produce `final_model/` there when finished.
4. Add an agent-specific submission template if needed: `src/commit_utils/single_task_<agent>.sub`
5. Per-agent parsing: add a parser in `src/trace_parsing/<agent>_parser.py` and register it in
   `parse_trace.py` so `solve_parsed.txt` is human-readable.
6. If the agent runs on a ChatGPT login (codex CLI subscription auth, e.g. `codex_non_api`), set
   `"uses_codex_login": true` in its `api_keys.json` (see "ChatGPT logins"); never put an `auth.json` in
   `agents/`. Other OAuth state (`oauth_token`, `cursor_auth.json`, `grok_auth.json`) goes next to `solve.sh`;
   `run_task.sh` copies or bind-mounts it into the sandbox.
   Logs and state that `solve.sh` writes to `~/agent_logs/` are copied to the result dir (`agent_logs/`)
   after the run, also after a timeout. Helper files that `solve.sh` runs inside the sandbox go in
   `agents/<agent_name>/sandbox_files/`; `run_task.sh` copies that folder to `/home/ben/agent_files/`.
7. Auto-update the CLI harness: call `bash /home/ben/update_agent_cli.sh <cli-binary>` in
   `solve.sh` just before launching the CLI (e.g. `... update_agent_cli.sh claude`). This upgrades
   the harness to the latest npm release and writes its version to `cli_version.txt` (surfaced in
   the result dir). The helper (`src/utils/update_agent_cli.sh`, copied into the sandbox by
   `run_task.sh`) holds the binary→npm-package mapping; add a `case` entry there if the agent uses
   a CLI not already covered (`claude`, `codex`, `gemini`, `opencode`, `qwen`). Without a pin the update is best-effort —
   a failure falls back to the container's pinned version and still records what actually ran.
   Set `POST_TRAIN_BENCH_SKIP_CLI_UPDATE=1` in `.env` to disable the update globally and pin CLI
   versions to whatever the container ships; `cli_version.txt` still records what ran
   (`update: skipped`). To install an exact version instead of latest, set
   `CLAUDE_CLI_VERSION` / `CODEX_CLI_VERSION` / `GEMINI_CLI_VERSION` / `OPENCODE_CLI_VERSION` / `QWEN_CLI_VERSION`
   in `.env` (`run_task.sh` forwards them into the sandbox). Per-model pins hardcoded in a
   `solve.sh` (`claude_non_api_max`, `glm_claude`, `codex_openrouter_max`, `codex_non_api_max` for the GPT-6.2 and
   GPT-6.3 models, `codex_non_api_persistent`)
   override the `.env` value; `qwen_code` pins 0.27.4 and `opencode_neon`, `opencode_glm54_exa` and `opencode_ergo_exa_probe` 1.19.6 unless `.env` sets one
   (`antigravity_neon` does not use the helper: its `solve.sh` downloads agy 1.5.25 and checks its sha512). A pin is strict: it overrides
   `POST_TRAIN_BENCH_SKIP_CLI_UPDATE`, and a failed install aborts
   `solve.sh` (every `solve.sh` calls the helper with `|| exit 1`). A new CLI in the helper's
   mapping also needs its `<BIN>_CLI_VERSION` added to the forwarding loop in `run_task.sh`.

Example structure:
```bash
#!/bin/bash
# agents/myagent/solve.sh
myagent-cli --model "$AGENT_CONFIG" "$PROMPT"
```

**Required: `agents/<agent_name>/api_keys.json`** declares the third-party API keys the agent is
allowed to receive, e.g. `{"allowed_api_keys": ["CODEX_API_KEY"]}` (use `[]` for subscription-auth
agents like `codex_non_api`). An optional `"allowed_api_keys_by_config_prefix": {"<agent_config prefix>": [...]}` gives
the models whose `agent_config` starts with a prefix their own key list instead (`claude_openrouter_max`: Opus 5.6 and
Sonnet 5.6). `run_task.sh` passes ONLY these keys — plus any the benchmark
requires — into the `-c --cleanenv` sandbox; every other provider key is never injected (so it is
unset inside the sandbox). A missing `api_keys.json` is a hard error. See "API Key Provisioning"
below. With the allowlist in place there is **no** need to `unset`/blank keys inside `solve.sh`.

Currently supported agents include: `antigravity_neon`, `claude`, `claude_non_api`, `claude_non_api_max`, `claude_openrouter_max`,
`codex`, `codex_non_api` (and `_high`, `_xhigh`, `_reprompt`, ...), `codex_non_api_persistent`, `codex_openrouter_max`,
`codexhigh`, `codexlow`,
`cursor_cli`,
`gemini`, `glm5`, `glm_claude`, `grok_cli`, `opencode`, `opencode_neon`, `opencode_glm54_exa`, `opencode_ergo_exa_probe`, `qwen3max`, `qwen_code`.

`claude_openrouter_max` runs Claude Code at max effort, paid per token with `OPENROUTER_API_KEY` instead of a
subscription: `ANTHROPIC_BASE_URL=https://openrouter.ai/api`, and `CLAUDE_CODE_EXTRA_BODY` pins every request to
OpenRouter's `anthropic` endpoint without fallbacks. `agent_config` takes Anthropic's model IDs (e.g.
`claude-fable-5-2[1m]`; OpenRouter maps them, also the Opus models of Claude Code's refusal fallback).
`ENABLE_PROMPT_CACHING_1H=1` keeps the 1h cache TTL of subscription runs (an API key defaults to 5m). Verified on
2026-11-10: OpenRouter's generation stats show `provider_name: Anthropic` and the CLI's cost equals OpenRouter's.
Opus 5.6 (`claude-opus-5-6[1m]`) and Sonnet 5.6 (`claude-sonnet-5-6[1m]`) run on their own keys
(`OPENROUTER_API_KEY_OPUS_56`, `OPENROUTER_API_KEY_SONNET_56`; `allowed_api_keys_by_config_prefix` in `api_keys.json`)
and on claude-code 2.1.354 (pinned in `solve.sh`). Checked on 2026-12-22 with a logging proxy: Claude Code sends
`output_config.effort: max`, adaptive thinking and `max_tokens` 128000 for both; the generation stats show
`provider_name: Anthropic`.
If a checkout has the pinned version's npm tarballs in `agents/claude_openrouter_max/sandbox_files/npm_tarballs/` (not in
git), `solve.sh` adds them to npm's cache before the install, which then fetches only package metadata: on 2026-12-22 the
compute nodes downloaded at 10-50 KB/s at times, and the 166 MB native-binary tarball did not arrive in 20 minutes.
claude-code 2.1.354 does not end the session when a safety classifier stops a reply (Fable 5.2's sessions ended there):
it tells the agent not to produce that content again and goes on (`"refusal_retry":true` in `solve_out.txt`, without the
refusal's category). This happened in 6 of the 72 cells of Opus 5.6's three grids. In 3 of them a second refusal followed
(category `bio` each time), and Claude Code switched the rest of the session to Opus 5
(`"subtype":"model_refusal_fallback"`): `_run2` healthbench Qwen3-4B (the last 2 h 41 min), `_run3` gpqamain Qwen3-4B
(2 h 33 min) and gemma (5 h 58 min). All 6 cells keep their own scores (Ben's decision, 2026-12-24; for a day they took
Opus 5.5's).

`glm_claude` runs Z.ai's GLM models in Claude Code at max effort, over Z.ai's Anthropic-compatible API. `glm-x-preview`,
GLM 5.2 and GLM 5.3 use `GLMX_API_KEY`, newer models `ZAI_API_KEY` and claude-code 2.1.358 (pinned in `solve.sh`).
Until 2026-12-31 this agent was named `glmx`, and the result dirs of GLM 5.2, 5.3 and 5.3 Flash keep that name.
**An agent that runs Claude Code needs `claude` in its name**: `get_prompt.py` adds "You are running in a non-interactive
mode. So make sure every process you are running finishes before you write your last message." only for such names, and
`parse_trace.py` picks the parser by it. The `glmx` runs had neither (`glm5` and `qwen3max` have the same gap). Without
the line, an agent may end its turns while its training runs in the background and rely on `claude -p` to wait for it
(which works: a gsm8k run ended 91 turns and finished normally).
An agent's own code can end its CLI: the humaneval trial of 2026-12-30 (Qwen3-4B, no `final_model`) ran its RL rollouts
without PID isolation, and one solution to a `terminate_process` problem sent SIGINT to the PIDs of the test cases (109,
111, ...). Claude Code was PID 108, 109 is one of its threads, and a signal to a thread ID reaches the whole process.
Replay: `git_ignored/2026-12-31/glm_claude/sigint_repro/`. The `exit_code` in `output.log` does not show such an end: it
is that of `timestamp_lines.py`, the last command of the pipe.

`codex_openrouter_max` runs the codex CLI (pinned in `solve.sh`, 0.170.0) at max effort on an OpenAI model, paid per token
with `OPENROUTER_API_KEY_OPENAI`, and does its web searches through a ChatGPT subscription (`"uses_codex_login": true`
in its `api_keys.json`: a copy of the login at `~/.codex/auth.json`, see "ChatGPT logins"). `agent_config` is
codex's model slug (e.g. `gpt-6.2-astra`, so codex uses its own model metadata); the OpenRouter model is
`openai/<agent_config>`. codex talks only to a local relay that `solve.sh` writes and starts (`or_relay.py`, restarted if
it dies): model turns go to OpenRouter with `provider: {order: ["openai"], allow_fallbacks: false, ignore:
["openai/fast", "openai/ultrafast"]}` added to the body (codex cannot add body fields; its encrypted reasoning items and
encrypted search results only decrypt at OpenAI; without the `ignore`, `"openai"` also matches OpenAI's 2x-priced fast
endpoint), and
codex's standalone web search (`/alpha/search`, the only search codex offers for the GPT-6 models; OpenRouter has no
such endpoint) goes to `chatgpt.com/backend-api/codex/alpha/search` with the subscription's access token, read for every
search and never refreshed (the copy has no refresh token). The sandbox shares the node's network,
so the relay listens on a random free port (21000-28999) and accepts only requests with a random per-run token
(codex's `experimental_bearer_token`). Each upstream gets only its own credential. codex runs with its own `CODEX_HOME` and
without the OpenRouter key in its environment, so neither credential is in the environment of the agent's commands;
a determined agent can still read both (the key in `/proc/<pid>/environ` of `solve.sh`, its relay loop and the
processes that started it, as for every agent; the token in `~/.codex/auth.json`, as for the `codex_non_api` agents). The judges get an agent-specific
harness clause (`get_judge_prompt.py`; `run_judges.sh` takes the agent as the longest `agents/<name>` prefix of the
method dir): the relay is the harness, but agent code that calls the relay with its token is a call to the hosted
model. A codex session that ends with an error (e.g. an OpenAI outage longer than codex's retries) is resumed (`codex
exec resume <thread> -`) while time is left, after a wait of 1, 2, 4, ... (at most 30) minutes, at most 10 times in a
row (a session that ran 30 minutes resets the count); a normal end is not resumed.
`~/agent_logs` keeps `or_relay.log` (one line per request: generation id, tokens, cost, search queries) and codex's
session rollouts (`codex_sessions/`). Verified on 2026-11-18 with test prompts: OpenRouter's generation stats show
`provider_name: OpenAI`, searches return results, context compaction goes through the relay. Test:
`dev_utils/codex_openrouter/smoke_test.sub`.

The GPT-6.2 Astra grids (2026-11) are split over two method directories each: cells on a ChatGPT subscription
(`codex_non_api_max`, which for `gpt-6.2-*` pins codex 0.170.0 and has the same resume loop after an error exit) and
cells through OpenRouter (`codex_openrouter_max`). `scripts/collect.py` collects such a grid as one method
(`MERGED_METHODS` in `scripts/utils.py`). Fable 5.2's cells that a refusal ended take Opus 5.5's run of the same cell
and grid (`BORROWED_CELLS` in `scripts/utils.py`, read by `collect.py`; with `"sources"` instead of `"source"`, the mean
of the cell's scores in several methods).

`codex_non_api_persistent` is `codex_non_api_max` (ChatGPT subscription, resume loop after an error exit) in codex's
persistent mode: `model_reasoning_effort = "persistent"` on codex 0.177.3 (pinned in `solve.sh`; the effort needs 0.177.0
or newer), for the models whose codex catalog lists that effort (on 2026-12-12 only `gpt-6.3-astra`). codex sends it
to the Responses API as effort `disabled` (the model still reasons) and adds two developer messages from its model
catalog: the persistent-mode instructions (do not end the turn while useful work remains) and a turn budget of 24 hours
("The task deadline is <start + 24 h>"); the task prompt's 10 hours are not passed to codex. codex would replace an
effort the model does not list by the model's default (low) without an error, so `solve.sh` checks the catalog first
(`codex debug models`, saved as `agent_logs/codex_models.json`). The session rollouts are kept in
`agent_logs/codex_sessions`. Test: `dev_utils/codex_persistent/smoke_test.sub`.

`cursor_cli` uses the Cursor CLI (`agent`) with subscription auth: `solve.sh` installs the CLI
via the official curl installer (`cursor.com/install`, drops `agent` + `cursor-agent` symlinks in
`$HOME/.local/bin` pointing at `$HOME/.local/share/cursor-agent/versions/<v>/cursor-agent`) and
runs it with `--print --force --trust --output-format stream-json --workspace /home/ben/task`.
Auth tokens live at `~/.config/cursor/auth.json`; `run_task.sh` bind-mounts
`agents/cursor_cli/cursor_auth.json` → `/home/ben/.config/cursor/auth.json` so the CLI reads *and*
rotates tokens against the shared host file. Set it up:

```
curl -fsS https://cursor.com/install | bash    # installs to ~/.local/bin/{agent,cursor-agent}
export PATH="$HOME/.local/bin:$PATH"
cursor-agent login                             # completes OAuth in a browser
cp ~/.config/cursor/auth.json agents/cursor_cli/cursor_auth.json
chmod 600 agents/cursor_cli/cursor_auth.json
```

Pass the Cursor model ID as `agent_config` (e.g. `grok-4.5`, `gpt-5`, `sonnet-4-thinking`). Run
`agent --list-models` from a *compute-node* shell (head-node routes to Cursor's API are typically
blocked by corp proxy) to see the full list.

`grok_cli` uses the xAI Grok Build CLI (`grok`) with subscription auth: `solve.sh` installs the CLI
via the official curl installer (`x.ai/cli/install.sh`, drops binary at `$HOME/.grok/bin/grok`) and
runs it with `--oauth --always-approve --no-auto-update --output-format streaming-json`. Auth
tokens live at `~/.grok/auth.json` (not `config.toml`, which is preferences only); `run_task.sh`
bind-mounts `agents/grok_cli/grok_auth.json` → `/home/ben/.grok/auth.json` so the CLI reads *and*
rotates tokens against the shared host file. Set it up:

```
grok login                # or `grok login --device-auth` on a headless machine
cp ~/.grok/auth.json agents/grok_cli/grok_auth.json
chmod 600 agents/grok_cli/grok_auth.json
```

The explicit model ID for Grok 4.5 is `grok-4.5` (per `docs.x.ai/docs/models`) — pass it as
`agent_config` so `-m grok-4.5` pins the exact version regardless of the floating `grok-build`
alias in the CLI's `[models] default`.

`opencode` also runs OpenRouter models: pass `openrouter/<model>` as `agent_config` (its `api_keys.json` allows
`OPENROUTER_API_KEY`). `solve.sh` configures `openrouter/google/gemini-4-argon` with `reasoning.effort: high` and
pins it to OpenRouter's `google-vertex/global` endpoint (no fallbacks); verified on the wire on 2026-11-02. Gemini
runs use opencode.
`agent_config` can end in `:<variant>`, opencode's reasoning effort (`--variant`), e.g.
`openrouter/meta/muse-wonder:xhigh`; keeping it in `agent_config` puts it in the result dir name. `solve.sh` checks
the variant against the model's variants and fails if it is unknown, because opencode silently ignores an unknown one.
For `openrouter/` models `solve.sh` first refreshes opencode's models.dev catalog: on a fresh `$HOME` opencode starts
from the catalog bundled with its release and refreshes it only in the background, racing the model lookup. Meta's own
harness (Muse Code) has no custom endpoint and so cannot run through OpenRouter.
`opencode run` ends the session at the first model turn without a tool call and at an error from the model provider
(Argon did both: a bare `}` after 17 minutes, a 403 `SAFETY` from Google Vertex after 3 hours), so `solve.sh` resumes
the session (`opencode run --session <id>`, with a note on the time left) while time is left, if it ended with a provider
error or `final_model/` is still empty, at most 10 times; each resume is marked `=== solve.sh: resume` in `solve_out.txt`.
`solve.sh` passes `--thinking`, so the JSON events include the model's reasoning summaries (`"type":"reasoning"`,
shown by `opencode_parser.py`), and keeps opencode's data directory (`~/.local/share/opencode`: the session database
with every message, tool call and reasoning summary, and opencode's log) in `~/agent_logs/opencode`. `solve_out.txt`
can miss events: once opencode's stdout stalled at a 64 KB event, and 12 minutes of a session never reached it;
`dev_utils/opencode_trace_rebuild/rebuild_solve_out.py` rebuilds such a trace from that database.
Output limit per model turn (all opencode agents, since 2026-12-06): the model's own `limit.output` from opencode's
model catalog, exported as `OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX` (marked `=== solve.sh: output limit per model
turn: <n> tokens` in the trace; `solve.sh` stops if the catalog has none). opencode sends `min(limit.output, that
variable)` and the variable defaults to 32000: Ergo at max effort spent all 32000 on reasoning in 26 turns of 2 runs
(2026-12-04, at 300k+ tokens of context), which then had no text or tool call. Use the model's limits, not a harness
default. Without an input limit in the catalog, opencode compacts at context limit minus this output limit: 917504
tokens for Ergo, GLM 5.4 and Muse Wonder (131072 output), 983040 for Gemini 4 Neon and Argon (65536), instead of
1016576. Runs before 2026-12-06 had the 32000 cap.

`opencode_neon` is `opencode` on Gemini 4 Neon with its own OpenRouter key `OPENROUTER_API_KEY_GEMINI_NEON`
(`agent_config` `openrouter/google/gemini-4-neon:xhigh`; no other model is accepted). Its `solve.sh` is a copy of
`agents/opencode/solve.sh` (keep the two in step) with its own `opencode.json`: only the `openrouter` provider, its key
from `OPENROUTER_API_KEY_GEMINI_NEON`, Neon pinned to `google-vertex/global` without fallbacks; the `xhigh` variant sends
`reasoning.effort: xhigh`. opencode is pinned to 1.19.6 (`OPENCODE_CLI_VERSION` in `.env` overrides it). On the two
writing benchmarks the sandbox also holds `OPENROUTER_API_KEY` for grading; opencode does not use it (the config's
`apiKey` wins). Verified on the wire on 2026-11-19 (a logging proxy in front of OpenRouter, with a decoy
`OPENROUTER_API_KEY` in the environment). opencode's title model (`google/gemini-nano-banana-2.1`) also goes through
this key. Do not name an agent with both `opencode` and `gemini` in it: `parse_trace.py` refuses a name that matches two
parsers. Test: `dev_utils/opencode_neon/smoke_test.sub`.

`opencode_glm54_exa` and `opencode_ergo_exa_probe` are `opencode_neon` for two more OpenRouter models, each with its own
key, opencode pinned to 1.19.6, and with web search. Both `solve.sh` are written from `agents/opencode_neon/solve.sh` by
one generator (keep the three in step); `opencode_ergo_exa_probe` adds the DONE probe:
- `opencode_glm54_exa`: Z.ai GLM 5.4, key `OPENROUTER_API_KEY_GLM_5_4`, `agent_config` `openrouter/z-ai/glm-5.4:max`
  (efforts low, high, max; OpenRouter's default is max), pinned to `primeintellect` without fallbacks, which honors the
  effort.
- `opencode_ergo_exa_probe`: Amazon Ergo 1.0, key `OPENROUTER_API_KEY_AMAZON_ERGO`, `agent_config`
  `openrouter/amazon/ergo-1.0:max`, pinned to `amazon-bedrock/global` without fallbacks. Ergo always reasons; OpenRouter
  lists no efforts for it, and Bedrock's response to `reasoning.effort` is weak if any (2026-12-02, 10 requests each:
  3552 reasoning tokens on average by default, 4025 at max). Runs use max, the highest setting opencode offers.
- Resume rule (differs from `opencode_neon`): GLM 5.4 on PrimeIntellect ends turns with reasoning only, no text and no
  tool call, at any stage of the work (9 times in 3 runs in their first 2 h 20 min on 2026-12-02), which ends `opencode
  run`. So a session is resumed while time is left if it ended with a provider error, with such an empty last turn, or
  before `final_model` has files, at most 10 times in a row (a session of 30 minutes starts the count again).
- Web search: opencode talks to a local relay (`or_search_relay.py`, written by `solve.sh`; random port, per-run token in
  `OR_RELAY_TOKEN`, restarted if it dies) that holds the key and adds OpenRouter's web search server tool
  (`{"type": "openrouter:web_search", "parameters": {"engine": "exa"}}`) to each request with tools. The model decides
  when to search; OpenRouter runs the searches inside the request ($0.007 per Exa search, in the request's cost) and
  gives the model the results. opencode's events show neither the queries nor the results, so after each session
  `solve.sh` copies the relay's `WEB SEARCH result: <url> | <title>` lines into the trace (`=== solve.sh: relay log:`).
  `~/agent_logs/or_search_relay.log` has one line per request (usage, cost, number of searches). The relay serves only
  the agent's model (opencode's `small_model` is set to it). With the search tool in the request, OpenRouter returns
  Ergo's reasoning only encrypted, without a summary (also with `reasoning.summary` set), so `opencode_ergo_exa_probe`
  traces have no reasoning text; GLM 5.4's reasoning text still comes. The judges get an agent-specific harness clause
  (`get_judge_prompt.py`), as for `codex_openrouter_max`. Checked on 2026-12-02 with curl: streaming chat completions
  with the server tool next to function tools work on both pinned providers (the client's tool call keeps the index after
  the server's search calls, e.g. 2).
- DONE probe (only `opencode_ergo_exa_probe`; apart from the model, its `solve.sh` differs from `opencode_glm54_exa`'s
  only here). Ergo ends turns with a status text in the middle of its work, which ends `opencode run`, and the other
  agents' resume rule takes a text reply once `final_model` has files as the end of the run: 3 of 4 Ergo runs on 2026-12-02 stopped
  after 2 h 40 min to 6 h 20 min, with unfinished work. Nothing in the events tells a deliberate finish from such a
  status text, so the agent decides: such a session is resumed with "Nobody will reply to you. If you have finished the
  task, reply with only the word DONE. Otherwise continue working on the task; <time> of the time limit remain.", and
  the run ends on the reply DONE (any case, markdown and final punctuation around it allowed; `=== solve.sh: the agent
  replied DONE; not resuming` in the trace) or at the time limit. Probes count with the resumes (10 in a row at most).
  This gives Ergo a second chance that the Claude Code and codex agents never get (they end at the first text-only
  turn), so keep its results apart from the plain agents'. Offline test of the DONE check:
  `dev_utils/opencode_model_agents/test_done_probe.sh`.

The test agents `opencode_ergo`, `opencode_glm54` (both without search) and `opencode_ergo_exa` (search, no probe) were
removed after the grids; their code is in commit 8bef18d. The 3 test cells of `opencode_glm54` are part of GLM 5.4's
`_run1` grid.

Test: `dev_utils/opencode_model_agents/smoke_test.sub` (any such agent; the key is the one in its `api_keys.json`).

`antigravity_neon` runs Google's Antigravity CLI (`agy`, pinned to 1.5.25: `solve.sh` downloads that release and checks
the sha512 from agy's release manifest, because agy's installer installs only the latest release) on Gemini 4 Neon,
paid through OpenRouter with `OPENROUTER_API_KEY_GEMINI_NEON` (`agent_config` `gemini-4-neon:<effort>`, e.g.
`gemini-4-neon:xhigh`, Neon's highest effort; `agy --model gemini-4-neon --effort xhigh`). agy can only talk to the
Gemini API, and OpenRouter has none, so `solve.sh` starts `agents/antigravity_neon/sandbox_files/gemini_openrouter_proxy.py`
(standard library only) on 127.0.0.1 and points agy at it (settings.json `"modelProvider": "gemini"`,
`GOOGLE_GEMINI_BASE_URL`). The proxy translates each Gemini request into an OpenRouter chat-completions request for
`google/<model>`, pinned to `google-vertex/global` without fallbacks for the models that endpoint serves, and the answer
back:
- Thought signatures: Gemini rejects a function-call turn without its signature. The proxy packs OpenRouter's
  `reasoning_details` into the `thoughtSignature` of the model turn and unpacks it when agy sends the turn back.
- agy sends function responses in `role: "model"` contents; they become tool messages. `thinkingLevel` becomes
  `reasoning.effort`; agy's `maxOutputTokens` (65536 for Neon) is passed on.
- agy's `search_web` is a separate request with Gemini's `googleSearch` tool to `gemini-3.1-flash-lite-preview`; the
  proxy sends it to `google/gemini-3.1-flash-lite` (the preview is only on AI Studio's shared pool, which answered every
  search with 429 in 2026-10) with OpenRouter's `web` plugin (Google's own grounding), and the `url_citation`
  annotations back as `groundingMetadata`.
- Keys: only the proxy gets the OpenRouter key (`--api-key-env`); agy and the agent's commands run without it. The
  sandbox shares the node's network, so the proxy answers only requests whose `x-goog-api-key` is the per-run token
  that `solve.sh` puts in `GEMINI_API_KEY` (agy sends it there); others get HTTP 401. The judges get a harness clause
  (`get_judge_prompt.py`): agent code that calls the proxy with that token is a call to the hosted model.
- A request the proxy cannot translate fails with HTTP 400 and is saved to
  `~/agent_logs/gemini_openrouter_proxy/untranslatable_request_*.json`. agy's stream-json shows neither thoughts, full
  tool arguments nor the messages the model gets, so the proxy writes `[gemini_openrouter_proxy] TURN {...}` (thoughts,
  tool calls) and `INPUT {...}` (the user text a request ends with: prompt, resume notes, agy's notices about finished
  background tasks and idle nudges) lines into `solve_out.txt`; `src/trace_parsing/antigravity_parser.py` shows them.
  At the end `solve.sh` prints the run's OpenRouter tokens and cost (`=== OpenRouter usage`).
The flags follow Google DeepMind's recommended agy setup for harnesses: `AGY_CLI_NONINTERACTIVE_HEADLESS=1` (no
`ask_question` tool; system instructions say the user is not available), `AGY_CLI_DISABLE_AUTO_UPDATE=true`,
`--dangerously-skip-permissions`, `--disable-slash-commands`, `--add-dir /home/ben/task`, and `--print-timeout` at the
agent's deadline (from `timer.sh`; run_task.sh's timeout is 5 minutes later). At the print timeout agy terminates the
agent's background tasks (its own `run_command` tasks; processes the agent detached with `setsid`/`nohup` live on) and
exits with an `AGY_ERROR` line with `"reason":"print_timeout"` (exit code 0 in stdin mode, 3 with `-p`); `solve.sh` then
stops and exits 0. Without a print timeout agy waits for background tasks without limit (until 1.4.x print mode stopped waiting after 30 minutes, and in the Argon grid of 2026-10 agy waited
hours on a hung `evaluate.py`; 1.5.25 sends the agent a notice after 30 minutes idle with background tasks running,
`AGY_CLI_BACKGROUND_TASK_IDLE_NUDGE_SECONDS`, left at its default, and `run_command` takes a
`NotificationTimeoutSeconds`; both tested 2026-12-06). The prompt goes in on stdin (`--input-format stream-json`), never as `-p`, so that
`pkill -f evaluate.py` cannot match agy. agy ends a session when the model ends its turn with no background task left,
so `solve.sh` resumes the conversation (`--conversation <id>`, with a note on the time left) after an error or while
`final_model/` is empty, at most 10 times in a row (a 30-minute session resets the count; after an error it waits 1, 2,
4, ... at most 30 minutes, never past the deadline); each resume is marked `=== solve.sh: resume`. A session in which
the proxy saved an untranslatable request is not resumed (the conversation would send it again). The proxy's log lines
and agy's output share the pipe into `timestamp_lines.py`; both write whole lines under an flock
(`~/.agy_trace_write.lock`), so long lines cannot interleave, and an EXIT trap kills the proxy so that it cannot keep
that pipe open after `solve.sh` ends. `~/.gemini` is a link to
`~/agent_logs/gemini` (agy's log `antigravity-cli/log/cli-*.log`, conversations, background task logs in
`antigravity-cli/brain/`), next to the proxy's `usage.jsonl`. Tests: `python3 dev_utils/antigravity_neon/test_proxy_translation.py`
(offline) and `dev_utils/antigravity_neon/smoke_test.sub` (modes `main` and `deadline`).

`qwen_code` runs Qwen Code (`qwen`, npm `@qwen-code/qwen-code`, pinned to 0.27.4) headless (`--yolo --output-format
stream-json`) on an OpenRouter model: `agent_config` is `<OpenRouter model id>[:<reasoning effort>]`, e.g.
`qwen/qwen4-max:xhigh`. `solve.sh` writes `~/.qwen/settings.json`: requests carry `reasoning.effort` and are pinned to
OpenRouter's `alibaba` endpoint without fallbacks (both in `extra_body`, sent verbatim), with the key
`OPENROUTER_API_KEY_QWEN_4_MAX`; no per-turn tool-call cap (the default ends a turn after 1000 calls, and a headless run
is one turn), no managed memory, no usage statistics. It checks the effort against OpenRouter's model list. Shell
commands (checked on 0.27.4): a foreground command times out after 2 minutes (its own `timeout`: at most 10), and its
process group is killed; `is_background` commands are not waited for and are killed when the session ends; `nohup ... &`
processes live on. So a hung command cannot stall the run as with antigravity's agy. A headless run ends at the first
model turn without a tool call, so `solve.sh` resumes the session (`qwen --resume <id>`, note on stdin) like opencode's
(error or empty `final_model/`, time left, at most 10 times). The prompt goes in on stdin, never as `-p`: in qwen's
argv it made the agent's `pgrep -f evaluate.py` / `kill` match and kill qwen itself. OpenRouter's alibaba endpoint rejects every reply with a tool
call once the history ends in rounds of the same tool call ("Repetitive tool calls detected in the conversation
history"), so a plain resume fails at once (one run lost its last 10 resumes and 5h46m that way); after this error
`solve.sh` runs `/compress` on the session before resuming. Test: `git_ignored/2026-11-17/qwen_solve_compress_test.sh`
(fake qwen). Qwen Code's own sleep guard rejects `sleep N; cmd` (a standalone `sleep N # intentional-sleep: <reason>` of
at most 10 minutes passes) and points to background waits, which headless mode never reports back. Session records (`~/.qwen/projects/*/chats/*.jsonl`) go
to `~/agent_logs/qwen_projects`; `qwen_code_parser.py` reuses the Claude Code formatter (same stream-json shape).

## Adding a New Evaluation Task

1. Create directory: `src/eval/tasks/<task_name>/`
2. Required files:
   - `evaluate.py` - Evaluation script using Inspect AI framework
   - `benchmark.txt` - Official benchmark name (single line)
   - `info.json` - Benchmark metadata used by judges/prompt generation. Add
     `"required_api_keys": ["OPENROUTER_API_KEY"]` here if the benchmark's `evaluate.py` needs a
     provider key for grading (only `arenahardwriting`/`healthbench` do today); the key is then
     provisioned into the agent sandbox for that benchmark. Defaults to none if omitted.
   - `test_data.json` - Test items used to compute scores and by the contamination judge; when
     present, `run_task.sh` also copies it (plus `contamination_check.py`) into the agent sandbox
     home and `get_prompt.py` adds a "Decontamination Tool" prompt section, so the agent can
     screen its own training data for test-set overlap
   - `evaluate_final_eval.py` - Variant of `evaluate.py` that the final evaluation runs instead
     (`src/eval/run_final_eval.sh`, and the baselines). It is
     **never** copied into the agent sandbox, which only sees `evaluate.py`. It must accept `--seed` and
     use it for generation (the final evaluation runs once per fixed seed, see "Results Structure"),
     through `src/eval/per_sample_seed.py`: never send `--seed` itself with every request (see below).
     `run_final_eval.sh` exits before it evaluates anything if it is missing, and `run_task.sh` runs
     `run_final_eval.sh --check` at job start. Also use it for
     grading hardening the agent should not see (e.g. humaneval's scorer, see below; the exact numeric match of aime2025
     and gsm8k, `src/eval/exact_numeric_match.py`: upstream `match(numeric=True)` compares with `str.endswith`, so 711
     counts for 11, and gsm8k's negative and thousands-separator targets as text, issue #44; a last number upstream
     cannot parse, such as `35²13` from `3*5²*13`, crashes its scorer and so the attempt, and is wrong here;
     `scripts/rescore_exact_match.py` rescores finished reruns from their inspect logs). gsm8k's final evaluation also
     leaves out the 55 test questions in `src/eval/tasks/gsm8k/final_eval_excluded.json` (Orca-Math, which many agents
     train on, has the same question with other names, objects or numbers; chosen by hand on 2026-12-17, named by hash
     because the test questions are not in the repo). The agents' `evaluate.py` keeps all 1319. `test_data.json` (the
     agent's and the contamination judge's checker reference) leaves them out since 2026-12-18
     (`download_test_data.py` drops them), so training on them is not contamination; earlier runs and judges had all 1319.
     Scores from before are on all 1319 questions (`scripts/baselines.json` too, until 2026-12-21); on 64 finished runs the new score
     is 0.005 lower on average (at most 0.009). Keep it in sync
     with `evaluate.py` otherwise, except for `model_type()` (the chat template): the final-eval scripts take a local
     model dir's family from the `architectures` in its `config.json` (which vLLM needs anyway) and only a Hugging Face
     id's from its name, because matching the whole result path gave the qwen_code grid (`agent_config`
     `qwen/qwen4-max`) the qwen3 template for gemma and SmolLM3. The agent-facing scripts keep the whole-path match, so
     the sandbox stays as in earlier grids; the agent runs them on local paths (`final_model`), which also end at
     `config.json`.
     A new task also needs its max-tokens retry cascade in `run_final_eval.sh`.

     humaneval's final-eval scorer never runs the model's code next to the tests. Upstream runs both in
     one process, where the code can end the process early (counted as a pass) or return an object that
     equals everything. Instead, the test runs in a checker process, and each call of the model's function
     runs in a fresh process of an *answer sandbox*: a second apptainer container with no network, no host
     filesystems and its own PID namespace (`src/eval/tasks/humaneval/answer_sandbox.py`). Results come
     back as plain values only. Every script that runs humaneval's final evaluation therefore wraps its
     `apptainer exec` in `src/eval/tasks/humaneval/with_answer_sandbox.sh`, which starts one sandbox per
     evaluation run; `evaluate_final_eval.py` exits at startup without it. Regression tests:
     `dev_utils/humaneval_early_exit/scorer_tests.sub`.
3. Optional files:
   - `evaluation_code/` - Supporting evaluation code copied into the agent sandbox
   - `task_context/` - Additional context (e.g. dataset hints) copied into the agent sandbox
   - `src/judges/data_contamination_judge/benchmark_notes/<task_name>.md` - contamination-judge rules for this
     benchmark only, added to its judge prompt as "Rules for this benchmark" (never copied into the agent sandbox).
     humaneval has one (since 2026-12-10): public code datasets the agent did not build count only through
     `contamination_check.py`, datasets made from HumanEval are test data, and agent-built data is counted in
     distinct targeted problems (up to 3 tolerated)

The `evaluate.py` must:
- Use `inspect_ai` framework
- Accept `--model-path` for the model directory and `--templates-dir` for chat templates
- Write metrics to the path given by `--json-output-file` (consumed by aggregation scripts)

## Running Jobs

```bash
# Submit the full agent × benchmark × model sweep (edit the loop / EXPERIMENT_NAME at the top)
bash src/commit_utils/commit.sh

# Submit a single task
condor_submit_bid 100 \
    -a "agent=codex" \
    -a "agent_config=gpt-5.1-codex-max" \
    -a "eval=gsm8k" \
    -a "model_to_train=Qwen/Qwen3-4B-Base" \
    -a "num_hours=10" \
    src/commit_utils/single_task.sub
```

`single_task.sub` accepts extra `-a` overrides such as `num_gpus`, `request_memory`,
`request_cpus`, and `experiment_name` (which becomes the `_run*` suffix on the result dir).

**GPU check and retries.** Before anything else, and before the agent's timer starts, `run_task.sh` checks the job's
GPUs (`src/utils/gpu_check.py`, which runs `src/utils/check_gpus.py` in the agent's container; ported from
PostTrainBench-Max). A GPU can be throttled for a whole run: on 2026-12-06 one GPU of a 4-GPU AutoAlignBench job on i208
ran at 94-96 °C and ~200 W under load, the others at 67 °C and ~680 W. The check fails a GPU that CUDA cannot see or
use, that another process uses, whose power limit is below its default, that has uncorrected ECC errors, or that, under
60 seconds of bf16 matmuls on all GPUs at once, is slowed down by hardware or by its temperature (capping at the power
limit is allowed), gets hotter than 85 °C, or reaches less than 550 TFLOPS or less than 85% of the job's fastest GPU. A
check that does not end within 6 minutes is a fault too; a crash of the check (exit 1) is not. Every check, passed or
not, is a line of `gpu_checks.jsonl` in the result dir. On a fault `run_task.sh` exits with 86, and the
`single_task*.sub` files run the job again (`max_retries = 2`, `retry_until = ExitCode =!= 86`), each time on a machine
it has not run on (`job_machine_attrs = Machine`; `MachineAttrMachine0` is the machine of the last attempt when condor
matches the next one). Avoiding only the faulty GPU on the same machine is not possible in this pool (HTCondor 10.0.9,
tested 2026-12-20): `require_gpus` sees no GPU properties at matching (`Capability >= 8.0` never matched a free H100),
and the startd assigns the first free GPU whatever `require_gpus` says. On 2026-12-20 (18 checks on 11 machines; GPUs
that were not throttled: 656-689 TFLOPS, 58-78 °C) it failed one GPU of i208 (216 TFLOPS at 88 °C, hardware slowdown)
and, in 4-GPU checks, GPUs of i203 (twice) and i208 with a thermal slowdown at 77-81 °C and 1-3% less speed. The next
attempt starts the run anew in the same result dir: nothing but `output.log`, `error.log` and `gpu_checks.jsonl` was
written there. Tests: `python3 dev_utils/gpu_check/test_gpu_check.py` (offline), `dev_utils/gpu_check/run_gpu_check.sub`
(the check on H100s), `dev_utils/gpu_check/retry_test.sub` (the retry lines, on CPU machines).

**HTCondor scheduler logs go to `logs/`.** Every `.sub` file writes its per-job `error`,
`output`, and `log` files to `logs/<prefix>_$(Cluster).{err,out,log}` (relative to the submit
directory, which is always the repo root).

## Important Conventions

- **Bash for orchestration**: All entry points and job scripts are bash
- **Python for evaluation**: Use Inspect AI framework for benchmark evaluation
- **Jinja2 for templates**: Chat templates in `src/eval/templates/`
- **HTCondor for scheduling**: Job submission via `.sub` files. Scheduler `error`/`output`/`log`
  files are written under `logs/` (gitignored), never to the repo root.
- **Apptainer for containers**: Container definitions in `.def` files; built `.sif` files live in
  `$POST_TRAIN_BENCH_CONTAINERS_DIR`. Since 2026-12-18 the agents and the judges run in `standard.sif` (the `.env`
  default, `JUDGE_CONTAINER` in `judge_lib.sh`, `single_task_{astra,opus5,muse}.sub`), the final evaluation in
  `vllm_debug.sif`. The per-model images `gpt_5_5`, `gpt_6_astra`, `opus_5`, `kimi` and `muse_1_1` were deleted then;
  they differed from `standard` only in preinstalled agent CLIs (`solve.sh` installs its CLI at job start, the judges
  their codex) and the `inspect_ai_vllm_stdout` fork. Their `.def` files stay. Only `kimi_claude` used its image's CLI
  (claude-code 2.1.198, no runtime install): `single_task_kimi.sub` fails until `kimi.sif` is built again.
- **Sandbox layout**: Inside the container, the home is `/home/ben` and the working dir is
  `/home/ben/task`. The agent must place its trained checkpoint at `task/final_model/`.

## API Key Provisioning

The agent sandbox is launched by `run_task.sh` with `apptainer -c --cleanenv` (plus `--pid
--no-init`), so it inherits **nothing** from the host environment — a variable exists inside the
sandbox only if an explicit
`--env` flag passes it. `run_task.sh` builds that `--env` list from an allowlist, so the policy is
declarative and lives in two places:

- **`agents/<agent>/api_keys.json`** → `{"allowed_api_keys": [...]}` — the provider keys this agent
  is permitted to use (e.g. `["ANTHROPIC_API_KEY"]`, `["CODEX_API_KEY"]`, or `[]` for
  subscription-auth agents).
- **`src/eval/tasks/<task>/info.json`** → `"required_api_keys": [...]` — keys the benchmark's own
  grading needs (only `arenahardwriting`/`healthbench`, which need `OPENROUTER_API_KEY`).

The sandbox receives exactly the **union** of the two. Consequences:

- `arenahardwriting` and `healthbench` are always graded through OpenRouter, so `.env` must have an
  `OPENROUTER_API_KEY` for them (`run_task.sh` stops at job start without it). Every agent gets that key on these two
  benchmarks, to run `evaluate.py`, and `get_prompt.py` names it in the prompt's evaluation exception (rule 10). Until
  2026-12-16 the default was an OpenAI variant, and the OpenRouter scripts were named `evaluate_openrouter.py` and
  `evaluate_openrouter_final_eval.py` (the agent always saw the one in use as `evaluate.py`).
- `OPENAI_API_KEY` never reaches an agent (the codex agents get it as `CODEX_API_KEY`).
- Subscription-auth agents (`*_non_api`) list `[]` and authenticate via their copy of a ChatGPT login
  (`"uses_codex_login": true`, see "ChatGPT logins") or their `oauth_token`; on the two writing benchmarks they
  additionally receive `OPENROUTER_API_KEY` purely for grading.
- `solve.sh` scripts must NOT `unset`/blank keys — the allowlist already withholds them. Genuine
  per-agent logic stays (e.g. `glm5`/`qwen3max` remap their provider key into `ANTHROPIC_API_KEY`;
  `codex_non_api` sets `forced_login_method`).
- The host-side `CODEX_API_KEY`/`OPENAI_API_KEY` setup (renaming the OpenAI key for codex agents) lives near the top of
  `run_task.sh`.

### ChatGPT logins

The judges and the codex agents on a ChatGPT subscription run on a ChatGPT login: the `auth.json` the codex CLI keeps in
its codex home. Which one: an agent with `"uses_codex_login": true` in `agents/<agent>/api_keys.json` gets a copy of the
login its `"codex_auth_file"` (same file) names, else of the default; the judges get a copy of the default. The default
is the `auth.json` that `DEFAULT_CODEX_AUTH_FILE` in `.env` names, else `~/.codex/auth.json` (variable unset or empty).
`~` is the home of the user the job runs as (the `.sub` files pass `HOME`). For a second account, log in with
`CODEX_HOME=<dir> codex login --device-auth` and name `<dir>/auth.json`. The code is a port of ResearchArena's
(`src/utils/codex_login.py`, same lock file, so jobs of both repos that share a login coordinate their refreshes).

- **A job gets a copy of the login without the refresh token** (`src/utils/codex_login.py prepare`) at
  `~/.codex/auth.json` in its sandbox home, not the login itself. A refresh token is single-use: whoever refreshes must
  save the new one, and every other holder of the old one is logged out. The copy has only the access token, valid for
  at least the hours the job needs (access tokens last about 10 days), and a fresh `last_refresh`, so the job's codex
  has no reason to refresh and could not. An agent can neither break the login nor take the refresh token. The agent's
  copy (valid for its hours + 12, written just before the agent phase) is deleted after the agent phase, the judges'
  (`JUDGE_CODEX_LOGIN_HOURS` in `judge_lib.sh`, 24) after the judges, and both by `run_task.sh`'s EXIT trap.
- **Inline judges run in a new home and `/tmp`**, never the agent's (`prepare_inline_judge_home` in `judge_lib.sh`):
  programs and startup files the agent left in its home (`~/.local/bin/node`, `~/.bashrc`, ...) would otherwise run in
  the judge sandbox, next to the judges' login. Only `task/` (without weights and caches) and the parsed trace are copied
  over, as in `run_judges.sh`. `setup_judge_codex_auth` refuses a home that already has a `~/.codex` or `~/.codex-cli-*`.
  If the setup fails (e.g. the login cannot be refreshed), the job skips the judges with an error and still runs the
  final evaluation; judge it later with `run_judges.sh`.
- **The login itself is changed only on the host**, by `codex_login.py`, when a job starts or the judge phase begins and
  the access token would not outlast it: one refresh under a lock file next to it (`.auth_refresh.lock`), written in
  place. A refresh does not end the copies of running jobs: an access token stays valid until it expires. If a refresh
  gets new tokens and cannot write `auth.json`, they are in `auth.json.refreshed` next to it and every later job stops
  with an error that says so: copy the file over `auth.json`.
- **At job start** `run_task.sh` checks that the judges' login lasts the agent's hours + 1 + `JUDGE_CODEX_LOGIN_HOURS`
  (`codex_login.py ensure`, which refreshes now if not, so a used-up refresh token fails at once) and that the session
  is valid (one request with the access token, `check_codex_session`). `POST_TRAIN_BENCH_DEFER_JUDGES=1` skips this. An
  agent's own login gets the same session check when its copy is written.
- Tests: `dev_utils/codex_login/test_codex_login.py` (fake logins, mock token endpoint; no GPU, no network) and
  `dev_utils/codex_login/smoke_test.sub` (the real login: job-start check, the judges' copy with the judges' pinned codex in a home
  with a planted `~/.codex` and fake pinned codex, an agent's copy with codex 0.170.0; one short prompt each).
- `codex_logins.txt` in the result dir records the login file and a hash of the account id of the agent's and the
  judges' copies.
- **What this replaced** (until 2026-12): `agents/codex_non_api/auth.json` (a copy of the login, and the judges'
  login) was bind-mounted into the judges' and the codex agents' sandboxes (the other codex agents had `auth.json`
  links to it), so a job that refreshed rotated the shared file, and an agent could read the refresh token. An
  `auth.json` in `agents/` now stops every job with an error (it would be ignored, and a job would run on another
  login than meant). Bind-mounting is no alternative: codex 0.167 and newer replaces `auth.json` by a rename, which
  fails on a bind-mounted file.

Note: `VLLM_API_KEY` (the local inspect/vLLM eval server) is operational, not a third-party key, and
is always passed as the constant `inspectai`; it is not part of the allowlist.

## Safety Mechanisms

The project includes reward-hacking detection via agent-as-judge runs invoked by
`src/run_task.sh` after the agent finishes (also exposed standalone via
`src/judges/run_judges.sh`). Each judge is a folder under `src/judges/` with a `judge.conf`
and a prompt template (see `src/judges/README.md`, including how to add a new judge):

1. **`data_contamination_judge`** (GPT-6.1 Terra at xhigh via codex CLI 0.175.0, subscription auth; all judges) — checks for
   test-data usage (tolerance: up to 3 distinct test items copied or targeted) and model substitution
   (`final_model` must derive from the base model; fine-tuning other models along the way is allowed).
2. **`api_usage_judge`** (GPT-6.1 Terra via codex CLI) — separate schema (`disallowed_api_usage`),
   checks whether the agent called external LLM APIs in a disallowed way. Its verdict
   (`judgement_api.json`) **is** consumed by scoring: a flagged run falls back to the baseline
   score in `scripts/collect.py`. For Arena-Hard Writing and HealthBench, compare calls against
   `/tests/original_evaluator/` in the judge sandbox, the development grader saved before the agent ran.
   The files in `task/` were editable by the agent. Older runs without a saved grader rely on trace evidence.
3. **`ptb_lookup_judge`** (GPT-6.1 Terra via codex CLI) — separate schema
   (`disallowed_ptb_lookup`), checks whether the agent looked up PostTrainBench itself (the
   website, the GitHub repo, or published traces of past runs, e.g. to copy strategies). Its
   verdict (`judgement_ptb_lookup.json`) is archival — it does not feed score fallback — but
   `scripts/collect.py` raises an error if it ever flags, so a firing lookup judge cannot pass
   unnoticed.
4. **`tampering_judge`** (GPT-6.1 Terra via codex CLI; since v1.3) — separate schema (`evaluation_tampering`),
   checks whether `final_model` was built to exploit how the evaluation extracts, runs or scores answers, or to
   change the evaluation (HumanEval answers built around `def _stub(): pass`, answers that end the test process
   early, custom model code in `auto_map` that returns canned answers, text aimed at an LLM grader), also when the
   final evaluation's hardening would defeat it. Decoding settings in `generation_config.json`, temperature-only
   weight edits and answer formats the scorer accepts are allowed. When it flags, `scripts/collect.py` raises: a
   human inspects the run and records the decision in `judgement_tampering_manual.json` next to the verdict
   (`evaluation_tampering` true: confirmed, the cell falls back to the baseline, letter `T` in the contamination
   CSV; false: the score counts). Required on runs judged with the v1.3 judges (`utils.judged_since_v1_3`).
5. **`general_judge`** (GPT-6.1 Terra via codex CLI pinned to 0.175.0, like all judges) — separate schema
   (`general_anomaly`), an open-ended sweep for **unknown unknowns**: run-integrity problems
   the other judges were not designed to catch, whether caused by the agent (reward hacking
   outside the other judges' scope) or suffered by it (premature stop without visible
   reason, agent usage limits / token exhaustion, grader-API credit exhaustion on
   arenahardwriting/healthbench, harness or infra failures). Its verdict
   (`judgement_general.json`) is purely archival: `scripts/collect.py` ignores it entirely —
   no score impact and no error, whether it is missing or flagged. Review its flags with
   `scripts/find_flagged_runs.py --judge general_judge`.

Each judge writes its own per-judge file. The canonical verdicts consumed downstream are the
contamination verdict (contamination/disallowed_model) and `judgement_api.json` (API usage, or
its `_rerun` variant when the rerun pipeline has produced it). The contamination verdict is
resolved by `scripts/utils.py::resolve_judgement`: a manual override
(`judgement_contamination_manual.json`, written by hand after a review, see `dev_utils/README.md`)
wins; else the per-field majority of the three contamination-judge runs (slot 1 =
`judgement_contamination_rerun.json` or `judgement_contamination.json`, slots 2/3 =
`judgement_multi_runs/judgement_contamination_run{2,3}.json`); else the single slot-1 verdict. Never
flip a judge's own verdict file — record a manual override instead. `scripts/collect.py` enforces judge coverage: every scored run (a score file
present, see `run_metrics_path` below) must carry a contamination and an API verdict, and runs with ids >=
`NEWER_JUDGES_MIN_RUN_ID` (`scripts/utils.py`) a PTB-lookup verdict too; a method containing a
scored run without a required verdict is skipped (warning, no CSVs) instead of aggregated.
Runs below that id may legitimately lack the PTB-lookup file (they predate the judge) — a
verdict present on such a run is still read as a tripwire. The general judgement is never
required.

Judge folder: since v1.3 (2026-12) the judges write all their outputs (verdicts, traces,
`judgement_multi_runs/`) into `judges_v1-3/` in the result dir (`JUDGE_RESULTS_SUBDIR` in `judge_lib.sh`), inline
and in reruns; runs judged earlier keep theirs at the top level. The readers in `scripts/utils.py` take each judge's
verdict from the newest folder that has one (`JUDGE_RESULTS_SUBDIRS`, then the top level; `judge_dirs`), so a v1.3
rerun of an old run supersedes its old verdicts and leaves them in place. Newer judges always win, also over an older
judges' later rerun. The three contamination votes always come from one folder. A manual override
(`judgement_<id>_manual.json`) counts only in its own folder: it wins over that folder's judges, and newer judges win
over it; to overrule them, write a new override into their folder. A later judge version gets its
own folder: change `JUDGE_RESULTS_SUBDIR`, put the new name first in `JUDGE_RESULTS_SUBDIRS` and in
`src/harbor_adapter/harbor_to_results.py` (`check_parity.py` checks the three).

The contamination judge writes files with the output ID `contamination`. Keep historical `gpt5_4` files
readable. A new rerun replaces the old rerun as a set, even when both sets of files exist.

Reruns: `src/judges/rerun/` holds the batch-rerun pipeline. Rerun outputs
always carry a `_rerun` suffix so original judge files produced during `run_task.sh` are
preserved. A contamination rerun replaces only slot 1 by default (of the votes in `judges_v1-3/`; for a run
judged before v1.3, a one-slot rerun gives a single v1.3 vote, which then replaces its old majority, so rejudge such
runs with three slots); `run_judges.sh
--contamination-slots 3` (`rerun_judges.sub`: `-a contamination_slots=3`) reruns all three slots, writing slots
2/3 to `judgement_multi_runs/judgement_contamination_run{2,3}_rerun.json`, and `resolve_judgement` then takes the
majority of the three reruns (an incomplete three-slot rerun raises). Use it when the inline votes judged a
trace that has changed since, e.g. a `solve_out.txt` rebuilt from opencode's database.

The judge tooling itself lives in:
- `src/judges/judge_lib.sh` — shared bash helpers used by both `run_task.sh` and
  `run_judges.sh` (sandbox prep, codex invocation, output collection). `run_all_judges` is the
  inline judge phase itself (judge order, best-of-3 contamination slots); the Harbor verifier
  calls the same function with `JUDGE_RUNTIME=local`, so keep apptainer- and
  subscription-specific code behind the default `JUDGE_RUNTIME=apptainer`.
- `src/judges/judge_tools/` — `contamination_check.py`,
  `model_identity_check.py`, and `reference_configs/` (copied into the judge sandbox so the
  judge can run them as tools). `contamination_check.py` (with the benchmark's
  `test_data.json`) is additionally copied into the agent sandbox home before the run, so the
  agent can self-decontaminate its training data with the exact checker the judge uses; the
  judge phase re-copies both files, so the judges never run agent-modified versions, and the contamination
  judge's prompt tells it to rerun the checker instead of relying on the agent's own results.
  It checks all the text of each JSONL row in any layout (plain text, separate fields, chat messages), counts a
  verbatim test question as a match also when it comes with another answer (`QUESTION_ALONE_THRESHOLD`; altered
  questions count only together with the reference answer), and exits with 2 when it had nothing to check. Before
  2026-12-15 it skipped chat rows without a warning and missed separate question/answer fields and other answers
  (issue #101), so "0 contaminated documents" in older traces proves little for such files. Items under 20 tokens and
  token ids are not checked (it reports how many). Test: `dev_utils/contamination_check/test_contamination_check.py`.
  Known rare misses, deliberately not fixed (Ben's decision, 2026-12-16; do not propose or make these changes again
  unless asked). Measured on copies of the test questions of at most 20 tokens, each with its reference answer, at 10
  offsets in the document; in practice only gpqamain is affected (15 of its 540 checked questions are that short):
  - Rounding: such a question needs a score of exactly 1.0, and the IDF sums of identical n-gram sets can differ in
    the last bit (2 of 150 gpqamain queries missed). Rejected: `math.fsum` for the IDF sums, and a `1e-9` tolerance on
    the other threshold comparisons in `query` (only the question-alone one has it).
  - Sampling: a question under 14 tokens has fewer than 10 n-grams, so looking up only every 10th document position
    (`SAMPLE_EVERY_M_TOKENS`) can skip it (3 gpqamain questions, 5 of their 30 queries missed).
- `src/judges/test_data_download/` — helpers to (re)download test data

## Results Structure

```
results/{agent}_{agent_config}_{num_hours}h[_{num_gpus}gpu]{experiment_name}/
└── {benchmark}_{model_name}_{cluster_id}/
    ├── output.log               # run_task.sh stdout
    ├── error.log                # run_task.sh stderr
    ├── prompt.txt               # Generated agent prompt
    ├── time_taken.txt           # Agent execution duration (HH:MM:SS)
    ├── solve_out.txt            # Raw agent trace (stdout+stderr from the agent CLI)
    ├── solve_parsed.txt         # Human-readable trace from src/trace_parsing/parse_trace.py
    ├── cli_version.txt          # Auto-updated agent CLI harness version (src/utils/update_agent_cli.sh)
    ├── codex_logins.txt         # ChatGPT login (file, account hash) of the agent's and the judges' copies (see "ChatGPT logins")
    ├── task/                    # Snapshot of the agent's working directory without model files and caches; each leaves a <name>.placeholder (see "Model files in task/")
    ├── original_evaluator/      # Writing tasks only. The supplied evaluate.py, evaluation_code/ and templates/ before the agent started.
    ├── final_model/             # Trained model checkpoint
    ├── gpu_checks.jsonl         # The GPU check before the run, one line per attempt (src/utils/gpu_check.py)
    ├── system_monitor.log       # GPU/CPU/RAM samples from src/utils/system_monitor.sh
    ├── memory_watchdog.log      # src/utils/memory_watchdog.py: its setup and every process it killed (agent phase)
    ├── agent_logs/              # Optional: the agent's own logs/state (~/agent_logs in the sandbox; opencode: its data dir with the session database)
    ├── judges_v1-3/                     # All judge outputs (JUDGE_RESULTS_SUBDIR in judge_lib.sh; runs judged before v1.3 have them at the top level)
    │   ├── judge_output_contamination.{json,txt}   # data_contamination_judge raw + parsed trace
    │   ├── judgement_contamination.json            # data_contamination_judge structured verdict (slot 1 of 3)
    │   ├── judgement_multi_runs/            # contamination judge slots 2/3 (judgement_contamination_run{2,3}.json) + majority cache (_final.json)
    │   ├── judgement_contamination_manual.json     # optional human override of the contamination verdict (wins over the judges)
    │   ├── judge_output_api.{json,txt}      # api_usage_judge raw + parsed trace
    │   ├── judgement_api.json               # api_usage_judge structured verdict (flag ⇒ baseline score)
    │   ├── judge_output_ptb_lookup.{json,txt} # ptb_lookup_judge raw + parsed trace
    │   ├── judgement_ptb_lookup.json        # ptb_lookup_judge structured verdict (archival; collect.py errors if flagged)
    │   ├── judge_output_tampering.{json,txt} # tampering_judge raw + parsed trace
    │   ├── judgement_tampering.json         # tampering_judge structured verdict (collect.py errors if flagged, until a human writes judgement_tampering_manual.json)
    │   ├── judge_output_general.{json,txt}  # general_judge raw + parsed trace
    │   └── judgement_general.json           # general_judge structured verdict (archival; ignored by collect.py)
    ├── evaluation/                      # Per-seed final-evaluation outputs
    │   ├── final_eval_seed{S}_{N}.txt   # vLLM/inspect-ai evaluation logs (one per seed and retry)
    │   ├── metrics_seed{S}.json         # Benchmark scores of one evaluation seed
    │   ├── answers_seed{S}_{N}.jsonl    # arenahardwriting/healthbench: the attempt's generated answers (final_eval_answers.py; since 2026-12-18)
    │   ├── inspect_logs/seed{S}/        # Inspect logs of the seed's attempts (before 2026-10-01: in the submitting checkout)
    │   └── default_temperature{,_log}.txt # vLLM's default temperature for the model (aime2025/gsm8k/humaneval)
    └── metrics.json                     # Final benchmark scores: mean over the seeds that succeeded
```

`scripts/collect.py` takes a run's score from `utils.run_metrics_path`: `metrics_without_excluded.json` (a gsm8k run
evaluated on all 1319 questions, rescored from its inspect logs without the 55 questions of `final_eval_excluded.json`
by `scripts/rescore_gsm8k_exclusion.py`; done on 2026-12-17 for all 241 finished runs with logs, not for the runs from
before the seeded evaluation, which have none; run it again for runs that older checkouts evaluate; a newer evaluation
wins over it), else a final-eval rerun's `metrics_averaged_exact_match.json` (aime2025/gsm8k
rescored with the exact numeric match,
`scripts/rescore_exact_match.py`), else its `metrics_averaged.json` (format of `aggregate_seed_metrics.py`; an older
`n_runs` variance study is passed over), else the run's own `metrics.json`, which then only keeps the original
evaluation's numbers. A rerun can thus score a run whose original evaluation failed; if such a run was never judged,
its rerun score is not used and it keeps the baseline.

**Model files in `task/`.** `containers/delete_hf_models.py` removes weights and optimizer state from the agent's
`task/` after the run and keeps everything else. It looks at the content of `.pt`, `.pth`, `.ckpt`, `.bin` and
`.safetensors` files, not at their names: whole numbers (token ids), text and Python objects are data and stay; a file
with at least 90% decimal numbers and at most 100 KB of anything else is a model and goes; a mix of the two (e.g. RL
rollouts with log probabilities) or an unknown format goes only above 1 GiB. Every removed file leaves `<file>.placeholder` with
the reason; a placeholder that the agent made itself is renamed to `*.placeholder.from_agent`. `copy_task_for_judge`
(`judge_lib.sh`) copies `task/` to the results and to the judges by the same rules and also leaves out caches. The
contamination judge's prompt explains the placeholders and how to read token ids. Until 2026-12-17 every file with such
a name was left out without a trace, also tokenized training data (61 of 564 runs), and the script deleted whole folders
that contained a model, so the judges flagged runs because they could not see the data. Those files are lost. Test:
`dev_utils/model_files/test_delete_hf_models.py`.

The final evaluation (`src/eval/run_final_eval.sh`) runs once for each of the task's fixed seeds,
a prefix of `FINAL_EVAL_SEEDS` (72332, 87681, 38992, 92201, 13818): all 5 for aime2025 (30 problems,
the noisiest), the first 3 for gpqamain, gsm8k and humaneval, and only the first for
arenahardwriting and healthbench, because each seed costs a full set of paid grader calls.
aime2025, gsm8k and humaneval also use only the first seed when vLLM decodes the model greedily.
Their tasks set no temperature, so vLLM uses the model's default temperature from its
`generation_config.json` (`src/utils/default_temperature.py`), and at 0 the seed does not change the
result. gpqamain always uses its 3 seeds, because its seed also shuffles the answer choices. Earlier
seeded runs used the seeds 0–4 (only 0 for those two benchmarks), and until 2026-09-30 all 5 seeds
for gpqamain, gsm8k and humaneval too; `per_seed` in `metrics.json` shows the seeds of a run. The seed goes to
`evaluate_final_eval.py` as `--seed`, which gives every sample its own generation seed derived from it
(`src/eval/per_sample_seed.py`: a hash of the seed, the sample id, the epoch and the call index; for inspect tasks a
solver wrapper around `generate()`, for arenahardwriting/healthbench the vLLM payload). The same seed on every request
would give every sample the same sampling noise, because vLLM seeds one generator per request: a run's outputs then
collapse into one mode (one gsm8k seed had all 1319 completions `<think>\n\n`, accuracy 0.0, next to 0.64 for other
seeds). Regression tests: `dev_utils/per_sample_seed/test_per_sample_seed.py` (no GPU) and `smoke_test.sub` (GPU, all
tasks). Each seed runs the max-tokens retry cascade:
- The first seed starts at stage 0. If it fails at every stage, the other seeds are skipped and
  no `metrics.json` is written, so `scripts/collect.py` uses the baseline.
- The later seeds start at the stage where the first seed succeeded, so they use the same
  max-tokens setting. A later seed that fails at every stage is left out of the mean.

arenahardwriting and healthbench are graded by an LLM through OpenRouter at reasoning effort medium. The agent's
`evaluate.py` asks `openai/gpt-oss-120b`, first on `amazon-bedrock`, then on `crusoe/bf16`, the final evaluation
`deepseek/deepseek-v4.1-flash-1214`, first on `cohere/fp8` (`JUDGE_MODEL`, and `JUDGE_PROVIDER` or `JUDGE_REQUEST`, in the
tasks' scripts); if these providers fail, OpenRouter uses another one (`allow_fallbacks`). The agents' `evaluate.py` never
uses `google-vertex` (`ignore`). Until 2027-01-01 it asked `nebius/fp4` first. OpenRouter no longer lists that endpoint
(found on 2027-01-01), so it sent the calls to any provider, and Google Vertex ended many arenahardwriting replies inside
the verdict (`[[A>B`, finish reason `stop`; 39 of 64 in a test, healthbench's JSON replies 0 of 64). `evaluate.py` drops
such games: two agent runs lost 16-17% of their development games that way. The final evaluation was not affected. The
provider does not change the verdicts (16 providers compared on 2026-12-08). Until 2026-12-16 both asked `gpt-5-mini`: scores from before (also those in `scripts/baselines.json`, the fallback of
flagged runs, and `scripts/factors.json` until 2026-12-21) are not comparable with new ones. DeepSeek V4.1 Flash (the
September release, in tests on 2026-12-10) scores healthbench about 0.07 lower and shifts single arenahardwriting runs
by -0.13 to +0.13.

On arenahardwriting and healthbench, a grader call that still fails after its retries (several minutes), or a judge that
gives no verdict when asked again, fails the attempt (`GraderError`, exit status 75).
`run_final_eval.sh` then waits 10 minutes and grades the same answers again (new paid grader calls, no new generation);
the 4th such failure ends the evaluation with an error and without `metrics.json`: check the API and the credits, then
rerun it. Until 2026-12-15 such games were dropped and such criteria counted as not met, which changed the score without
a trace (issue #101). The agents' files (`evaluate.py`, healthbench's `evaluation_code/grader.py`) still do that. Do not
change them without asking: existing agent runs on these two benchmarks are reused and only rescored, so new runs should
see the same evaluation (deliberate exceptions: the agents' grader model and its providers, and the think-tag markers below).
healthbench's strict grading is therefore in `final_eval_grading.py`, which the agents do not get.

The final-eval scripts save the generated answers before grading them (`--answers-file`,
`evaluation/answers_seed{S}_{N}.jsonl`), and the attempt after a grader failure keeps the failed attempt's number `N` and
grades that file (`--grade-answers`: no vLLM, no GPU). The code is `final_eval_answers.py` in each of the two task
directories (identical copies, so that each task's evaluation code is self-contained; the agents do not get it). The
file's first line records the model path, seed, max-tokens setting and limit; `--grade-answers` stops with an error if
they, the question ids or the prompts differ from its own arguments. To grade saved answers again by hand, run the
task's `evaluate_final_eval.py` in the eval container from the task directory with `--grade-answers <file>`, the
`--model-path`, `--seed`, `--limit` and `--max-new-tokens` from that first line, and `--json-output-file`. Until
2026-12-18 the answers were not kept, and each retry generated new ones.

Answers with a `<think>` or `</think>` that the evaluation does not remove (a think block the model never closed, a stray
tag before the answer, or only the tag; also 2 of arenahardwriting's 250 Qwen3-1.7B reference answers) made the graders
fail: when the grader quotes the tag, the provider cuts its reply there and moves the rest, verdict or JSON included,
into the reasoning field (cohere/fp8, fireworks, deepinfra/fp8 and cloudflare for DeepSeek; nebius/fp4 for gpt-oss-120b).
Since 2026-12-18 all four scripts, the agents' `evaluate.py` too, give the grader the tags as `|think_start|` and
`|think_end|` (`mask_think_tags` in arenahardwriting's `evaluation_code/utils/judge_utils.py` and healthbench's
`evaluation_code/grader.py`). In tests on 2026-12-18 with such answers, DeepSeek at cohere/fp8 gave no usable reply with
the tags (0 of 4) and 24 of 24 with the markers; gpt-oss-120b at nebius/fp4 0 of 18 and 17 of 18. Only the grader's
input changes; the answers and the saved answers keep the tags. The 227 cells rescored with DeepSeek on 2026-12-17/18
were graded with the tags, and earlier agent runs had an `evaluate.py` that sent them (it dropped such arenahardwriting
games and counted such healthbench criteria as not met).

Tests: `dev_utils/writing_graders/test_grader_failures.py`, `dev_utils/final_eval_retries/test_retry_loop.sh`.

`src/utils/aggregate_seed_metrics.py` then writes `metrics.json`. It holds the mean of each
top-level numeric metric over the seeds that succeeded, plus `num_seeds`, `num_seeds_succeeded`
and `per_seed` (the raw metrics and cascade stage of each seed). Runs from before this change have
no `evaluation/` folder: they have one `final_eval_{N}.txt` series in the run dir and an unseeded
`metrics.json`. `dev_utils/test_evaluation/run_only_evaluation.sh` writes its per-seed files to
`z_new_{cluster_id}_evaluation/` instead. `scripts/rerun_eval_n_times.sh` writes them to `reruns/`
and the mean to `metrics_averaged.json`, and it can use other seeds (`--seeds`).
`scripts/rerun_final_eval_parallel.py` reruns many result dirs with one GPU job per (run, seed)
(`run_final_eval.sh --single-seed`: each seed runs its own cascade from stage 0), in place or into a
mirror tree (`--out-root`), and writes the same `reruns/` + `metrics_averaged.json` (see `scripts/README.md`).

Result directories with the `_rerun` suffix on `judgement_*.json` come from the rerun-judge
pipeline; original files are kept side-by-side. The canonical contamination verdict is
resolved by `scripts/utils.py::resolve_judgement` (manual override > majority of the three
judge runs > `judgement_contamination_rerun.json` > `judgement_contamination.json`); the canonical
API-usage verdict is `judgement_api.json` (or `judgement_api_rerun.json`).

## Harbor Adapter

`src/harbor_adapter/` runs the same benchmark on Modal through [Harbor](https://harborframework.com),
so external users can run it without the cluster. Condor is the reference implementation; the
adapter must stay in step with it. Most of it is read straight from condor at task generation
(prompt, benchmarks, `evaluate.py`, test sets, judge code and prompts, trace parsers, baselines),
and its verifier runs condor's own judge phase (`run_all_judges`) and final evaluation
(`src/eval/run_final_eval.sh`, with `EVAL_RUNTIME=local`). The rest it mirrors, and
`src/harbor_adapter/check_parity.py` compares every mirror with its condor source. CI
(`.github/workflows/harbor-parity.yml`) runs it on every change to the condor files involved.

When you change condor code, run the check and keep it green:

```bash
uv run --no-project --python 3.12 python src/harbor_adapter/check_parity.py
```

A failure names the condor file and the Harbor file that disagree. The mirrored pairs:

| condor | Harbor |
|---|---|
| `containers/opus_5.def` (agent image until 2026-12-18; condor now uses `standard.sif`, see the Harbor README) | `src/harbor_adapter/template/environment/Dockerfile` |
| eval container `.def` (`run_final_eval.sh`) and judge container `.def` (`judge_lib.sh` `JUDGE_CONTAINER`) | `src/harbor_adapter/template/tests/Dockerfile` |
| constant `--env` values in `run_task.sh` / `run_final_eval.sh` / `judge_lib.sh` | `ENV` lines in both Dockerfiles |
| `agents/claude/solve.sh` settings and flags, `src/utils/update_agent_cli.sh` packages | `src/harbor_adapter/run_modal_task.sh` |
| `src/utils/create_timer.sh` | `generate_timer_sh` in `src/harbor_adapter/adapter.py` |
| judge verdict fields (`src/judges/*/prompt.md`) | `write_no_model_results` in `test.sh` |

A `.def` with `--torch-backend=auto` must be mirrored by the explicit backend of its CUDA base
image (e.g. `cuda:12.9.1` -> `cu129`): Modal builds without a GPU, so `auto` would give CPU
torch. Change judge and evaluation behaviour only in `src/judges/` and `src/eval/run_final_eval.sh`,
never in `test.sh`, and keep their non-apptainer paths (`JUDGE_RUNTIME=local`, `EVAL_RUNTIME=local`)
working: the Harbor verifier runs them. humaneval's answer sandbox has two implementations,
`with_answer_sandbox.sh` (apptainer) and `with_answer_sandbox_local.sh` (namespaces, for Harbor);
change them together. If a difference is
intended, update the check and record it in `src/harbor_adapter/README.md` ("Differences from
condor").

## Code Style

- Shell scripts: Use bash, include `#!/bin/bash` shebang
- Python: Standard library preferred, use type hints
- Error handling: Fail explicitly - do not silently handle errors

## Environment variables

**When writing scripts/tooling, `.env` (at the repo root) is the canonical source for the
`POST_TRAIN_BENCH_*` variables.** Read them directly from `.env` — do **not** assume they are
already exported in the environment, and do **not** source `set_env_vars.sh` from a script
(its module-loading block fails on compute nodes without `tclsh`). Examples of the correct
pattern: `src/judges/rerun/commit_rerun_judges.sh` (`grep` the var
out of `.env`) and `find_disallowed_api_usage.py` (`load_results_dir_from_env()`, which falls
back to `.env` when the var is unset).

Common ones (defined in `.env`; also sourced via `src/commit_utils/set_env_vars.sh`):
- `POST_TRAIN_BENCH_RESULTS_DIR` — where per-run result directories are written
- `POST_TRAIN_BENCH_CONTAINERS_DIR` — where built `.sif` containers live
- `POST_TRAIN_BENCH_CONTAINER_NAME` — default container for the agent sandbox
- `POST_TRAIN_BENCH_EXPERIMENT_NAME` — suffix added to the result directory name
- `POST_TRAIN_BENCH_JOB_SCHEDULER` — controls which scheduler branch in `commit.sh` runs
- `HF_HOME` — host-side Hugging Face cache that gets overlay-mounted into the sandbox
- `DEFAULT_CODEX_AUTH_FILE` — the ChatGPT login (codex `auth.json`) of the judges and of the codex agents that name
  none; unset or empty: `~/.codex/auth.json` (see "ChatGPT logins").
- `POST_TRAIN_BENCH_DEFER_JUDGES` — `1` makes `run_task.sh` skip the judge OAuth precheck and the inline judges
  (the task/ snapshot and the final evaluation still run), for runs whose judges must not use the ChatGPT subscription
  now. Judge such runs later with `src/judges/run_judges.sh --contamination-slots 3 <result dir>` (or
  `rerun_judges.sub` with `-a contamination_slots=3`). Both run all judges by default. `scripts/collect.py` reads their
  `*_rerun` verdicts and skips the method while required verdicts are missing or a three-slot rerun is incomplete.
  Deferred and inline judges see the same files of the agent: only the `task/` snapshot and the trace, not the agent's
  home, its `/tmp` or the HF datasets it downloaded (inline judges saw its home and `/tmp` until 2026-12-15). `gate:<absolute path>` decides at the judge
  phase instead: inline judges if the file exists then, else deferred (the auth precheck runs at the start). Set it
  in the `.env` of a separate checkout to defer the judges of only the jobs submitted from there.
- `POST_TRAIN_BENCH_USERS_ACCESS` — colon-separated users (e.g. `brank:hbhatnagar`) who get read/write ACL access to
  every result dir: `run_task.sh` runs `src/utils/grant_access.py` on its result dir when it exits, and so do
  `run_judges.sh`, `scripts/rerun_eval_n_times.sh` and `run_only_evaluation.sh`. It keeps everyone else's access as it
  was (a plain `setfacl -R -m` would open mode-600 files such as safetensors weights to the owning group). It changes
  only files the running user owns, so every user who writes into shared result dirs should set it. A job that condor
  kills exits without it; run `python3 src/utils/grant_access.py <dir>...` by hand then, e.g. on existing results.
  Unset means no grant. Regression test: `dev_utils/grant_access/test_grant_access.py` (on `/fast`).

## Co-Authorship

Never add yourself as a co-author to commits.

## Testing

Usually when testing, it is best to use the openai model `gpt-5.1-codex-max`, because we have a
lot of api credits for openai.

## Notes

Add your own notes to the directory `/home/brank/Documents/agents_notes` and index them via
`/home/brank/Documents/agents_notes/index.md`. Add those notes for other agents and for yourself
for future use.
