#!/bin/bash
# Sourced by the scripts that give a container a ChatGPT (codex) login: src/run_task.sh (the agents with
# "uses_codex_login" in their api_keys.json, and the judge auth check at job start) and src/judges/judge_lib.sh (the
# judges, JUDGE_RUNTIME=apptainer).
#
# A login is the auth.json the codex CLI keeps in its codex home (~/.codex/auth.json, or in what CODEX_HOME named at
# `codex login`). A job never gets the login itself, only a copy without the refresh token whose access token
# outlasts the job (src/utils/codex_login.py explains why and does the work). Nothing of the rest of a codex home
# (config.toml, AGENTS.md, sessions, history) reaches a job.
#
# Which auth.json: for an agent, the "codex_auth_file" in its agents/<agent>/api_keys.json, else the default; for the
# judges, the default. The default is DEFAULT_CODEX_AUTH_FILE (.env), else ~/.codex/auth.json. ~ is the home of the
# user the job runs as (the .sub files pass HOME).

_CODEX_LOGIN_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# codex_auth_file_path <auth.json>
# Prints the path with a leading ~ expanded and links resolved (the refresh lock is next to the real file, so two
# names of one login must not give two locks). Fails unless that is an absolute path to an auth.json, and if an
# auth.json of the old setup is still in agents/ (it would be ignored, and a job would run on another login than meant).
codex_auth_file_path() {
    local old="" file
    for file in "${_CODEX_LOGIN_REPO_ROOT}"/agents/*/auth.json; do
        { [ -e "$file" ] || [ -L "$file" ]; } && old+=" ${file#"${_CODEX_LOGIN_REPO_ROOT}"/}"
    done
    if [ -n "$old" ]; then
        echo "ERROR: found${old}: the codex logins are not set this way any more, but by DEFAULT_CODEX_AUTH_FILE in" \
            ".env (default ~/.codex/auth.json) and \"codex_auth_file\" in agents/<agent>/api_keys.json (\"ChatGPT" \
            "logins\" in AGENTS.md). Point those at the login (the auth.json in a codex home, not a copy of it) and" \
            "remove the old files." >&2
        return 1
    fi
    local path="${1/#\~/${HOME}}"
    if [[ "$path" != /* ]]; then
        echo "ERROR: codex auth file '$1' is not an absolute path or one that starts with ~" >&2
        return 1
    fi
    path="$(realpath -m -- "$path")" || return 1
    if [ "$(basename "$path")" != "auth.json" ]; then
        echo "ERROR: codex auth file '$1' is not a codex CLI login (an auth.json in a codex home; copies of a login" \
            "must not be used, their refresh tokens die with the original's)" >&2
        return 1
    fi
    echo "$path"
}

# default_codex_auth_file
# The login of the judges and of the agents that name none: DEFAULT_CODEX_AUTH_FILE, else ~/.codex/auth.json.
default_codex_auth_file() {
    if [ -n "${DEFAULT_CODEX_AUTH_FILE:-}" ]; then
        echo "$DEFAULT_CODEX_AUTH_FILE"
    else
        echo "~/.codex/auth.json"
    fi
}

# agent_codex_auth_file <agent>
# The login of an agent with "uses_codex_login": true in agents/<agent>/api_keys.json: its "codex_auth_file", else the
# default. Prints nothing for an agent without "uses_codex_login".
agent_codex_auth_file() {
    local own
    own="$(python3 - "${_CODEX_LOGIN_REPO_ROOT}/agents/$1/api_keys.json" <<'EOF'
import json, sys
path = sys.argv[1]
config = json.load(open(path))
uses = config.get("uses_codex_login", False)
if not isinstance(uses, bool):
    sys.exit(f"ERROR: {path}: uses_codex_login must be true or false, not {uses!r}")
own = config.get("codex_auth_file")
if own is not None and (not uses or not isinstance(own, str) or not own):
    sys.exit(f"ERROR: {path}: codex_auth_file must be a path, and only with \"uses_codex_login\": true")
if uses:
    print(own or "-")
EOF
)" || return 1
    case "$own" in
        "") ;;
        -) default_codex_auth_file ;;
        *) echo "$own" ;;
    esac
}

# prepare_codex_login <login auth.json> <output auth.json> <hours>
# Writes the job's copy of the login (no refresh token) to <output auth.json>, refreshing the login first if its
# access token expires within <hours>. Prints a line for the run's records: login file, account hash, hours left.
prepare_codex_login() {
    local login
    login="$(codex_auth_file_path "$1")" || return 1
    python3 "${_CODEX_LOGIN_REPO_ROOT}/src/utils/codex_login.py" prepare "$login" "$2" "$3"
}

# ensure_codex_login <login auth.json> <hours>
# Only the refresh, if needed, and the line.
ensure_codex_login() {
    local login
    login="$(codex_auth_file_path "$1")" || return 1
    python3 "${_CODEX_LOGIN_REPO_ROOT}/src/utils/codex_login.py" ensure "$login" "$2"
}

# check_codex_session <login auth.json>
# One request with the login's access token to a lightweight ChatGPT endpoint: fails unless the session is valid (a
# logged-out or revoked login fails here, an expired access token too). No refresh, so nothing rotates.
check_codex_session() {
    local login access http
    login="$(codex_auth_file_path "$1")" || return 1
    access=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tokens"]["access_token"])' "$login") \
        || { echo "ERROR: could not extract tokens.access_token from $login" >&2; return 1; }
    http=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 15 -H "Authorization: Bearer $access" \
        "https://chatgpt.com/backend-api/codex/models?client_version=0.124.0")
    if [ "$http" != "200" ]; then
        echo "ERROR: the ChatGPT session in $login is not valid (HTTP ${http}). Log in again on the head node:" \
            "CODEX_HOME=$(dirname "$login") codex login --device-auth" >&2
        return 1
    fi
}

# remove_codex_login_copy <auth.json>
# Deletes a job's copy. Never through a link: the directory is in a home an agent used, and a `.codex` linked to the
# login's own codex home would send the `rm` to the login itself.
remove_codex_login_copy() {
    local dir
    dir="$(dirname "$1")"
    if [ -L "$dir" ]; then
        rm -f "$dir"
    else
        rm -f "$1"
    fi
}
