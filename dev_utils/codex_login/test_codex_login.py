#!/usr/bin/env python3
"""Tests of src/utils/codex_login.sh and codex_login.py without a real login: fake logins and a mock token endpoint
(CODEX_LOGIN_TOKEN_URL). No GPU, no network. Run from the repo root: python3 dev_utils/codex_login/test_codex_login.py

Covers: which login an agent and the judges get (api_keys.json, DEFAULT_CODEX_AUTH_FILE, ~), the error for an auth.json
left in agents/, the copy (no refresh token, fresh last_refresh, mode 600, not written through a linked .codex), no
refresh while the access token lasts, one refresh under the lock when it does not (new tokens saved in place), and a
refused refresh.
"""
from __future__ import annotations

import base64
import http.server
import json
import os
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NO_REFRESH_TOKEN = "token-only-copy-of-the-login-cannot-refresh"


def jwt(hours: float) -> str:
    def part(obj: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")
    return f"{part({'alg': 'none'})}.{part({'exp': int(time.time() + hours * 3600)})}.sig"


def write_login(path: Path, hours: float, refresh_token: str = "rt-1") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"OPENAI_API_KEY": None, "last_refresh": "2026-01-01T00:00:00Z", "tokens": {
        "access_token": jwt(hours), "refresh_token": refresh_token, "id_token": "id-1", "account_id": "acct-1"}}))
    path.chmod(0o600)


class TokenEndpoint(http.server.BaseHTTPRequestHandler):
    requests: list[dict] = []
    status = 200

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        TokenEndpoint.requests.append(body)
        if TokenEndpoint.status != 200:
            self.send_response(TokenEndpoint.status)
            self.end_headers()
            self.wfile.write(b'{"error": "refresh_token_reused"}')
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"access_token": jwt(240), "refresh_token": f"rt-{len(TokenEndpoint.requests) + 1}",
                                     "id_token": "id-2"}).encode())

    def log_message(self, *args) -> None:
        pass


class Env:
    """A copy of the two scripts in a fake repo, with a fake home."""

    def __init__(self, root: Path, port: int) -> None:
        self.repo = root / "repo"
        self.home = root / "home"
        (self.repo / "src/utils").mkdir(parents=True)
        for name in ("codex_login.sh", "codex_login.py"):
            shutil.copy(REPO / "src/utils" / name, self.repo / "src/utils" / name)
        self.home.mkdir()
        self.port = port

    def agent(self, name: str, config: dict) -> None:
        (self.repo / "agents" / name).mkdir(parents=True, exist_ok=True)
        (self.repo / "agents" / name / "api_keys.json").write_text(json.dumps(config))

    def bash(self, script: str, default: str | None = None) -> subprocess.CompletedProcess:
        env = {"PATH": os.environ["PATH"], "HOME": str(self.home),
               "CODEX_LOGIN_TOKEN_URL": f"http://127.0.0.1:{self.port}/oauth/token"}
        if default is not None:
            env["DEFAULT_CODEX_AUTH_FILE"] = default
        return subprocess.run(["bash", "-c", f"source {self.repo}/src/utils/codex_login.sh\n{script}"],
                              env=env, capture_output=True, text=True)


def check(condition: bool, message: str, result: subprocess.CompletedProcess | None = None) -> None:
    if not condition:
        detail = f"\nstdout: {result.stdout}\nstderr: {result.stderr}" if result else ""
        raise AssertionError(message + detail)
    print(f"ok: {message}")


def main() -> None:
    server = http.server.HTTPServer(("127.0.0.1", 0), TokenEndpoint)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp), server.server_address[1])
        login = env.home / ".codex/auth.json"
        second = env.home / ".codex_second/auth.json"
        write_login(login, hours=200)
        write_login(second, hours=200, refresh_token="rt-second")
        env.agent("plain", {"allowed_api_keys": ["X_KEY"]})
        env.agent("sub", {"allowed_api_keys": [], "uses_codex_login": True})
        env.agent("own", {"allowed_api_keys": [], "uses_codex_login": True, "codex_auth_file": "~/.codex_second/auth.json"})
        env.agent("bad_flag", {"allowed_api_keys": [], "uses_codex_login": "yes"})
        env.agent("bad_file", {"allowed_api_keys": [], "codex_auth_file": "~/.codex_second/auth.json"})

        # Which login
        r = env.bash("agent_codex_auth_file plain")
        check(r.returncode == 0 and r.stdout == "", "an agent without uses_codex_login gets no login", r)
        r = env.bash("agent_codex_auth_file sub")
        check(r.stdout.strip() == "~/.codex/auth.json", "uses_codex_login without codex_auth_file: ~/.codex/auth.json", r)
        r = env.bash("agent_codex_auth_file sub", default="~/.codex_second/auth.json")
        check(r.stdout.strip() == "~/.codex_second/auth.json", "... or DEFAULT_CODEX_AUTH_FILE", r)
        r = env.bash("agent_codex_auth_file sub", default="")
        check(r.stdout.strip() == "~/.codex/auth.json", "an empty DEFAULT_CODEX_AUTH_FILE means ~/.codex/auth.json", r)
        r = env.bash("agent_codex_auth_file own")
        check(r.stdout.strip() == "~/.codex_second/auth.json", "an agent's codex_auth_file wins", r)
        for name in ("bad_flag", "bad_file"):
            r = env.bash(f"agent_codex_auth_file {name}")
            check(r.returncode != 0 and "ERROR" in r.stderr, f"invalid api_keys.json ({name}) fails", r)
        r = env.bash("codex_auth_file_path '~/.codex/auth.json'")
        check(r.stdout.strip() == str(login), "~ is the job's HOME", r)
        for bad in ("relative/auth.json", "~/.codex/auth_copy.json"):
            r = env.bash(f"codex_auth_file_path '{bad}'")
            check(r.returncode != 0, f"{bad} is refused", r)

        # The copy
        job = Path(tmp) / "job"
        r = env.bash(f"prepare_codex_login \"$(agent_codex_auth_file sub)\" {job}/.codex/auth.json 22")
        check(r.returncode == 0, "prepare writes the agent's copy", r)
        copy = json.loads((job / ".codex/auth.json").read_text())
        original = json.loads(login.read_text())
        check(copy["tokens"]["refresh_token"] == NO_REFRESH_TOKEN, "the copy has no refresh token")
        check(copy["tokens"]["access_token"] == original["tokens"]["access_token"], "the copy has the access token")
        check(copy["last_refresh"] != original["last_refresh"], "the copy's last_refresh is now")
        check(stat.S_IMODE((job / ".codex/auth.json").stat().st_mode) == 0o600, "the copy is mode 600")
        check("access token valid for 200 h" in r.stdout and "account " in r.stdout, "prepare prints the record line", r)
        check(original["tokens"]["refresh_token"] == "rt-1" and not TokenEndpoint.requests,
              "no refresh while the access token lasts")
        r = env.bash(f"remove_codex_login_copy {job}/.codex/auth.json")
        check(not (job / ".codex/auth.json").exists() and login.exists(), "remove_codex_login_copy deletes only the copy", r)

        linked = Path(tmp) / "linked"
        linked.mkdir()
        (linked / ".codex").symlink_to(login.parent)
        r = env.bash(f"prepare_codex_login '~/.codex/auth.json' {linked}/.codex/auth.json 22")
        check(r.returncode != 0 and json.loads(login.read_text())["tokens"]["refresh_token"] == "rt-1",
              "no copy is written through a linked .codex (the login stays)", r)
        r = env.bash(f"remove_codex_login_copy {linked}/.codex/auth.json")
        check(not (linked / ".codex").exists() and login.exists(), "remove_codex_login_copy removes the link, not the login", r)

        # A refresh when the access token would not last
        write_login(login, hours=5)
        r = env.bash("ensure_codex_login '~/.codex/auth.json' 35")
        refreshed = json.loads(login.read_text())
        check(r.returncode == 0 and len(TokenEndpoint.requests) == 1, "ensure refreshes once when the token would expire", r)
        check(TokenEndpoint.requests[0]["refresh_token"] == "rt-1" and refreshed["tokens"]["refresh_token"] == "rt-2",
              "the new refresh token is saved in the login")
        check(not (login.parent / "auth.json.refreshed").exists() and not (login.parent / ".auth_refresh.lock").exists(),
              "no spare file and no lock left")
        r = env.bash("ensure_codex_login '~/.codex/auth.json' 35")
        check(r.returncode == 0 and len(TokenEndpoint.requests) == 1, "a second ensure does not refresh again", r)

        # A refused refresh
        write_login(login, hours=5)
        TokenEndpoint.status = 401
        r = env.bash("ensure_codex_login '~/.codex/auth.json' 35")
        check(r.returncode != 0 and "could not be refreshed" in r.stderr, "a refused refresh fails loudly", r)
        TokenEndpoint.status = 200

        # An auth.json of the old setup in agents/
        (env.repo / "agents/sub/auth.json").symlink_to(login)
        r = env.bash("prepare_codex_login '~/.codex/auth.json' " + f"{job}/.codex/auth.json 22")
        check(r.returncode != 0 and "agents/sub/auth.json" in r.stderr, "an auth.json in agents/ stops the job", r)
    server.shutdown()
    print("ALL PASSED")


if __name__ == "__main__":
    main()
