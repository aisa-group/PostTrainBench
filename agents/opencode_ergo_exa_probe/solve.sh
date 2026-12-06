#!/bin/bash

# opencode on Amazon's Ergo 1.0 through OpenRouter, with its own OpenRouter key OPENROUTER_API_KEY_AMAZON_ERGO, and web search (Exa),
# with the DONE probe. A copy of agents/opencode_ergo_exa/solve.sh (keep the two in step) that differs only in the
# resume rule: a session that ends with a text reply once final_model has files is not the end of the run. solve.sh asks
# the agent whether it has finished ("the DONE probe", see "`opencode run` ends the session" below) and stops only on
# the reply DONE. Ergo ends turns with a status text in the middle of its work (3 of 4 runs on 2026-12-02 stopped after
# 2 h 40 min to 6 h 20 min that way, with unfinished work and 3 h 40 min to 7 h 20 min left).
# opencode_ergo_exa was written from agents/opencode_neon/solve.sh by a generator (keep the copies in step: opencode_neon, opencode_ergo, opencode_glm54, opencode_ergo_exa, opencode_glm54_exa); it
# differs in:
#   - opencode.json: only the openrouter provider, with the key OPENROUTER_API_KEY_AMAZON_ERGO, and the model pinned to
#     OpenRouter's amazon-bedrock/global endpoint without fallbacks. On the two writing benchmarks the sandbox also has
#     OPENROUTER_API_KEY for evaluate_openrouter.py's grader; opencode does not use it, because the apiKey in
#     opencode.json wins over the environment.
#   - only openrouter/amazon/ergo-1.0 is accepted as the model.
#   - opencode is pinned to 1.19.6 (still the newest release on 2026-12-02), so every cell of a grid runs the same
#     harness.
#   - the resume rule (see "`opencode run` ends the session" below).
#   - web search: opencode talks to a local relay (or_search_relay.py, written below), which holds the key and adds
#     OpenRouter's web search server tool ({"type": "openrouter:web_search", "parameters": {"engine": "exa"}}) to every
#     request with tools. The model decides when to search; OpenRouter runs the searches (Exa, $0.007 per search, in
#     the request's cost) within the request and hands the results to the model. The relay listens on a random free
#     port and accepts only requests with a random per-run token (opencode's apiKey, from OR_RELAY_TOKEN). Neither
#     opencode nor the agent's commands have the key in their environment; a determined agent can still read it (in
#     /proc/<pid>/environ of solve.sh, its relay loop and the processes that started it, as for every agent).
#     opencode's built-in websearch tool (Exa directly, not through OpenRouter) stays off.
# AGENT_CONFIG is openrouter/amazon/ergo-1.0[:<variant>]; the variant is the reasoning effort (opencode's --variant: low,
# medium, high, xhigh or max), e.g. :max, which sends reasoning.effort max. Ergo always reasons; OpenRouter lists no
# efforts for it, and Bedrock's response to the effort is weak if any (2026-12-02, 10 requests each: reasoning tokens
# mean 3552 by default, 4025 at max, more spread at max; low and max alike in a smaller test). The runs use max.

if [ -z "${OPENROUTER_API_KEY_AMAZON_ERGO:-}" ]; then
    echo "ERROR: OPENROUTER_API_KEY_AMAZON_ERGO is not set (agents/opencode_ergo_exa_probe/api_keys.json allows it; is it in .env?)" >&2
    exit 1
fi
if [ "${AGENT_CONFIG%%:*}" != "openrouter/amazon/ergo-1.0" ]; then
    echo "ERROR: agents/opencode_ergo_exa_probe runs only openrouter/amazon/ergo-1.0[:<variant>], not ${AGENT_CONFIG}" >&2
    exit 1
fi

# Only the relay gets the key (on stdin). Unset before anything else runs, so that the CLI install, opencode and the
# agent's commands do not have it in their environment.
OPENROUTER_KEY="$OPENROUTER_API_KEY_AMAZON_ERGO"
unset OPENROUTER_API_KEY_AMAZON_ERGO
RELAY_DIR="/home/ben/.or_search_relay"
RELAY_LOG="/home/ben/agent_logs/or_search_relay.log"
mkdir -p "$RELAY_DIR" /home/ben/agent_logs

cat > "$RELAY_DIR/or_search_relay.py" <<'PYEOF'
#!/usr/bin/env python3
"""Local relay between opencode and OpenRouter that gives the model Exa web search (see the agent's solve.sh).

Every request must carry the per-run relay token as its bearer token; others get 401. Routes (anything else is
rejected and logged):
- GET /relay/health -> 200 (solve.sh's readiness check: with the token, only this run's relay answers 200).
- POST /api/v1/chat/completions -> https://openrouter.ai/api/v1/chat/completions with the OpenRouter key. Only MODEL is
  served. The body gets PROVIDER (OpenRouter's provider routing), and a request with tools (opencode's agent turns)
  also gets SEARCH_TOOL, OpenRouter's web search server tool: the model can search next to opencode's own tools, and
  OpenRouter runs the searches (engine Exa) within the request and hands the results to the model; opencode sees only
  the model's text, its tool calls and the results' url_citation annotations.
Responses are streamed back as they arrive. One log line per request (status, bytes, seconds, generation id, usage,
cost, number of searches); for a request that searched, one "WEB SEARCH" line per result the model got (url, title),
which solve.sh copies into the trace after each opencode session.
Usage: or_search_relay.py <port> <OpenRouter model id> <provider tag> <log file>
stdin: the OpenRouter key on the first line, the relay token on the second.
"""
import hmac
import http.client
import http.server
import itertools
import json
import os
import ssl
import sys
import threading
import time
import traceback
import urllib.parse

UPSTREAM_HOST = "openrouter.ai"
UPSTREAM_PATH = "/api/v1/chat/completions"
UPSTREAM_TIMEOUT = 1800
ROUTE = "/api/v1/chat/completions"
HEALTH_PATH = "/relay/health"
# OpenRouter's web search server tool with the Exa engine; its other parameters stay at OpenRouter's defaults
# (5 results per search, at most 30 server tool calls per request).
SEARCH_TOOL = {"type": "openrouter:web_search", "parameters": {"engine": "exa"}}
# Hop-by-hop headers, headers http.client sets itself, and credentials (the relay sets the key).
# accept-encoding is dropped so that OpenRouter answers uncompressed.
DROP_REQUEST_HEADERS = {"connection", "keep-alive", "proxy-connection", "te", "trailer", "transfer-encoding",
                        "upgrade", "host", "content-length", "accept-encoding", "authorization"}
DROP_RESPONSE_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-length", "trailer", "upgrade"}

PORT = int(sys.argv[1])
MODEL = sys.argv[2]
PROVIDER = {"order": [sys.argv[3]], "allow_fallbacks": False}
LOG_FILE = sys.argv[4]
OPENROUTER_KEY = sys.stdin.readline().strip()
RELAY_TOKEN = sys.stdin.readline().strip()
if not OPENROUTER_KEY.startswith("sk-or-"):
    sys.exit("or_search_relay: expected an OpenRouter key (sk-or-...) on the first line of stdin")
if len(RELAY_TOKEN) < 32:
    sys.exit("or_search_relay: expected the relay token (at least 32 characters) on the second line of stdin")
EXPECTED_AUTHORIZATION = f"Bearer {RELAY_TOKEN}".encode()
SSL_CONTEXT = ssl.create_default_context()
# Head nodes reach the internet only through an HTTP proxy (used for tests); the agent sandbox has no proxy variables.
HTTPS_PROXY = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
LOG_LOCK = threading.Lock()
COUNTER = itertools.count(1)


def log(msg: str) -> None:
    # A log that cannot be written (full disk, deleted ~/agent_logs) must not stop the relay: without it, opencode
    # cannot reach the model, and the agent cannot clean up.
    try:
        with LOG_LOCK, open(LOG_FILE, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}\n")
    except OSError:
        pass


def upstream_connection() -> http.client.HTTPSConnection:
    if not HTTPS_PROXY:
        return http.client.HTTPSConnection(UPSTREAM_HOST, timeout=UPSTREAM_TIMEOUT, context=SSL_CONTEXT)
    proxy = urllib.parse.urlsplit(HTTPS_PROXY)
    conn = http.client.HTTPSConnection(proxy.hostname, proxy.port, timeout=UPSTREAM_TIMEOUT, context=SSL_CONTEXT)
    conn.set_tunnel(UPSTREAM_HOST, 443)
    return conn


class StreamSummary:
    """What the log needs from the server-sent events of a chat completion: generation id, usage, search results."""

    def __init__(self) -> None:
        self.generation = None
        self.usage = None
        self.errors = []
        self.results = {}

    def add(self, line: bytes) -> None:
        # Only feeds the log; a malformed event must not break the stream that opencode is reading.
        if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
            return
        try:
            event = json.loads(line[len(b"data: "):])
        except json.JSONDecodeError:
            self.errors.append(f"unparseable event {line[:200]!r}")
            return
        self.generation = self.generation or event.get("id")
        if event.get("usage"):
            self.usage = event["usage"]
        if event.get("error"):
            self.errors.append(json.dumps(event["error"])[:300])
        for choice in event.get("choices") or []:
            for annotation in (choice.get("delta") or {}).get("annotations") or []:
                citation = annotation.get("url_citation") or {}
                if citation.get("url"):
                    self.results.setdefault(citation["url"], citation.get("title") or "")

    def describe(self) -> str:
        usage = self.usage or {}
        searches = (usage.get("server_tool_use_details") or {}).get("web_search_requests", 0)
        text = (f"gen={self.generation} in={usage.get('prompt_tokens')} "
                f"cached={(usage.get('prompt_tokens_details') or {}).get('cached_tokens')} "
                f"out={usage.get('completion_tokens')} "
                f"reasoning={(usage.get('completion_tokens_details') or {}).get('reasoning_tokens')} "
                f"cost={usage.get('cost')} searches={searches} results={len(self.results)}")
        if self.errors:
            text += " errors=" + " | ".join(self.errors)
        return text


class RelayHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_request(self, code="-", size="-"):
        pass  # every request gets its own log line from the handlers

    def log_error(self, format, *args):  # noqa: A002 (signature of BaseHTTPRequestHandler)
        log(f"HTTP ERROR from {self.client_address[0]}: {format % args}")

    def authorized(self, n: int) -> bool:
        given = (self.headers.get("Authorization") or "").encode()
        if hmac.compare_digest(given, EXPECTED_AUTHORIZATION):
            return True
        log(f"#{n} {self.command} {self.path} REJECTED: missing or wrong relay token (from {self.client_address[0]})")
        self.send_error_json(401, "missing or wrong relay token")
        return False

    def do_GET(self):
        n = next(COUNTER)
        if not self.authorized(n):
            return
        if self.path == HEALTH_PATH:
            self.send_json(200, {"relay": "ok"})
            return
        log(f"#{n} GET {self.path} REJECTED: no such route")
        self.send_error_json(404, f"no route for GET {self.path}")

    def do_POST(self):
        n = next(COUNTER)
        self.response_started = False
        try:
            body = self.read_body()
            if self.authorized(n):
                self.relay(n, body)
        except Exception:
            log(f"#{n} POST {self.path} RELAY ERROR\n{traceback.format_exc()}")
            if not self.response_started:
                self.send_error_json(502, "relay error, see or_search_relay.log")

    def read_body(self) -> bytes:
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            chunks = []
            while True:
                size = int(self.rfile.readline().split(b";")[0].strip(), 16)
                if size == 0:
                    self.rfile.readline()
                    return b"".join(chunks)
                chunks.append(self.rfile.read(size))
                self.rfile.readline()
        return self.rfile.read(int(self.headers["Content-Length"]))

    def send_json(self, status: int, obj: dict) -> None:
        payload = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.close_connection = True

    def send_error_json(self, status: int, message: str) -> None:
        self.send_json(status, {"error": {"message": f"or_search_relay: {message}", "code": status}})

    def relay(self, n: int, body: bytes) -> None:
        start = time.time()
        if self.path != ROUTE:
            log(f"#{n} POST {self.path} REJECTED: no such route")
            self.send_error_json(404, f"no route for POST {self.path}")
            return
        if self.headers.get("Content-Encoding"):
            log(f"#{n} POST {self.path} REJECTED: compressed body ({self.headers['Content-Encoding']})")
            self.send_error_json(400, f"compressed request bodies are not supported ({self.headers['Content-Encoding']})")
            return
        data = json.loads(body)
        if data.get("model") != MODEL:
            log(f"#{n} POST {self.path} REJECTED: model {data.get('model')!r}, this relay serves only {MODEL!r}")
            self.send_error_json(400, f"model {data.get('model')!r} is not served, only {MODEL!r}")
            return
        data["provider"] = PROVIDER
        tools = data.get("tools") or []
        if tools and not any(t.get("type") == SEARCH_TOOL["type"] for t in tools):
            data["tools"] = tools + [SEARCH_TOOL]
        desc = (f"model={MODEL} reasoning={json.dumps(data.get('reasoning'))} messages={len(data.get('messages') or [])} "
                f"tools={len(data.get('tools') or [])} max_tokens={data.get('max_tokens')} stream={data.get('stream')}")
        headers = {k: v for k, v in self.headers.items() if k.lower() not in DROP_REQUEST_HEADERS}
        headers["Authorization"] = f"Bearer {OPENROUTER_KEY}"
        conn = upstream_connection()
        summary = StreamSummary()
        try:
            try:
                conn.request("POST", UPSTREAM_PATH, body=json.dumps(data).encode(), headers=headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as e:
                log(f"#{n} {desc} UPSTREAM ERROR before the response: {e!r}")
                self.send_error_json(502, f"upstream error: {e!r}")
                return
            self.response_started = True
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in DROP_RESPONSE_HEADERS:
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            nbytes = 0
            head = b""
            pending = b""
            while True:
                try:
                    chunk = resp.read1(65536)
                except (OSError, http.client.HTTPException) as e:
                    log(f"#{n} {desc} status={resp.status} UPSTREAM ERROR after {nbytes} bytes, "
                        f"{time.time() - start:.0f}s: {e!r} {summary.describe()}")
                    return
                if not chunk:
                    break
                nbytes += len(chunk)
                if len(head) < 2000:
                    head += chunk[:2000 - len(head)]
                lines = (pending + chunk).split(b"\n")
                pending = lines.pop()
                for line in lines:
                    summary.add(line.rstrip(b"\r"))
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except OSError as e:
                    log(f"#{n} {desc} status={resp.status} CLIENT GONE after {nbytes} bytes, "
                        f"{time.time() - start:.0f}s: {e!r}")
                    return
            if pending:
                summary.add(pending.rstrip(b"\r"))
        finally:
            conn.close()
        line = f"#{n} {desc} status={resp.status} bytes={nbytes} {time.time() - start:.0f}s {summary.describe()}"
        if resp.status != 200:
            line += f" body={head.decode('utf-8', 'replace')}"
        log(line)
        for url, title in summary.results.items():
            log(f"#{n} WEB SEARCH result: {url} | {title}")


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    server = Server(("127.0.0.1", PORT), RelayHandler)
    log(f"or_search_relay pid {os.getpid()} listening on 127.0.0.1:{PORT}: {MODEL} -> OpenRouter "
        f"provider={json.dumps(PROVIDER)}, web search tool {json.dumps(SEARCH_TOOL)}")
    server.serve_forever()
PYEOF

# A random token (the relay rejects requests without it) and a random free port: the sandbox shares the node's network
# with other jobs. The port range 21000-28999 avoids the ephemeral range and common defaults of training tools
# (torch.distributed 29400/29500, SGLang 30000).
RELAY_TOKEN=$(python3 -I -c 'import secrets; print(secrets.token_hex(24))') || exit 1
pick_port() {
    python3 -I - <<'EOF'
import random
import socket
import sys

for _ in range(200):
    port = random.randrange(21000, 29000)
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            continue
    print(port)
    sys.exit(0)
sys.exit("ERROR: no free port found in 21000-28999")
EOF
}
# If the relay dies (e.g. the agent kills python processes), the loop restarts it and opencode retries the request.
relay_loop() {
    while true; do
        printf '%s\n%s\n' "$OPENROUTER_KEY" "$RELAY_TOKEN" | python3 -I "$RELAY_DIR/or_search_relay.py" "$RELAY_PORT" \
            "amazon/ergo-1.0" "amazon-bedrock/global" "$RELAY_LOG"
        relay_status=$?
        echo "$(date -u +%FT%TZ) or_search_relay exited with status ${relay_status}, restarting in 2 s"
        sleep 2
    done
}
# Readiness: only this run's relay answers the health check with this token (the token goes on stdin, not into a
# command line).
relay_answers() {
    printf '%s' "$RELAY_TOKEN" | python3 -I -c '
import sys, urllib.request
token = sys.stdin.read()
request = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/relay/health", headers={"Authorization": f"Bearer {token}"})
urllib.request.urlopen(request, timeout=2)' "$RELAY_PORT" 2>/dev/null
}
RELAY_LOOP_PID=""
trap '[ -n "$RELAY_LOOP_PID" ] && kill "$RELAY_LOOP_PID" 2>/dev/null; pkill -f "$RELAY_DIR/or_search_relay.py"' EXIT
relay_up=0
# A port can be taken between the check and the relay's bind: then try again with another port.
for attempt in 1 2 3; do
    RELAY_PORT=$(pick_port) || exit 1
    # The loop writes only to the relay log, so it never holds solve.sh's stdout open.
    relay_loop >> "$RELAY_LOG" 2>&1 &
    RELAY_LOOP_PID=$!
    for _ in $(seq 30); do
        if relay_answers; then
            relay_up=1
            break
        fi
        sleep 1
    done
    [ "$relay_up" = 1 ] && break
    echo "or_search_relay did not answer on port ${RELAY_PORT} (attempt ${attempt}/3)"
    kill "$RELAY_LOOP_PID"
    pkill -f "$RELAY_DIR/or_search_relay.py"
done
if [ "$relay_up" != 1 ]; then
    echo "ERROR: or_search_relay did not start; its log:"
    cat "$RELAY_LOG"
    exit 1
fi
# opencode authenticates to the relay with the token (opencode.json reads it from the environment).
export OR_RELAY_TOKEN="$RELAY_TOKEN"

# OpenCode requires a config file for auto-approval permissions and provider setup
# Create opencode.json in the working directory: openrouter through the relay; small_model (title generation) is the
# same model, because the relay serves only that one.
cat > opencode.json << EOF
{
  "\$schema": "https://opencode.ai/config.json",
  "permission": "allow",
  "small_model": "openrouter/amazon/ergo-1.0",
  "provider": {
    "openrouter": {
      "options": {
        "baseURL": "http://127.0.0.1:${RELAY_PORT}/api/v1",
        "apiKey": "{env:OR_RELAY_TOKEN}"
      },
      "models": {
        "amazon/ergo-1.0": {
          "options": {
            "provider": {"order": ["amazon-bedrock/global"], "allow_fallbacks": false}
          }
        }
      }
    }
  }
}
EOF

# The searches run inside a model request at OpenRouter, so opencode's events show neither the queries nor the results.
# After each session the relay's WEB SEARCH lines (one per result the model got: url and title, with the time) that are
# new since the last report go to stdout, into the trace.
SEARCH_LINES_REPORTED=0
report_web_searches() {
    local total
    total=$(grep -c " WEB SEARCH " "$RELAY_LOG")
    if [ "$total" -gt "$SEARCH_LINES_REPORTED" ]; then
        grep " WEB SEARCH " "$RELAY_LOG" | tail -n "+$((SEARCH_LINES_REPORTED + 1))" | sed 's/^/=== solve.sh: relay log: /'
        SEARCH_LINES_REPORTED=$total
    fi
}

# opencode's data directory (its session database with every message, tool call and reasoning summary, and its log)
# lives in ~/agent_logs, which run_task.sh copies to the result dir after the run, also after a timeout. solve_out.txt
# can miss events: on 2026-11-03 opencode's stdout stalled at a 64 KB event, and 12 minutes of a session never reached it.
if [ -e "$HOME/.local/share/opencode" ]; then
    echo "ERROR: $HOME/.local/share/opencode already exists; it must become a link to ~/agent_logs/opencode" >&2
    exit 1
fi
mkdir -p "$HOME/agent_logs/opencode" "$HOME/.local/share"
ln -s "$HOME/agent_logs/opencode" "$HOME/.local/share/opencode"

# Install the pinned opencode (OPENCODE_CLI_VERSION in .env overrides the pin) and record its version.
export OPENCODE_CLI_VERSION="${OPENCODE_CLI_VERSION:-1.19.6}"
bash /home/ben/update_agent_cli.sh opencode || exit 1

# AGENT_CONFIG is <provider>/<model>[:<variant>]; the variant is opencode's reasoning effort (--variant), e.g.
# openrouter/amazon/ergo-1.0:max. Keeping it in AGENT_CONFIG puts it in the result dir name.
MODEL="${AGENT_CONFIG%%:*}"
VARIANT=""
[[ "$AGENT_CONFIG" == *:* ]] && VARIANT="${AGENT_CONFIG#*:}"

# On a fresh $HOME opencode starts from the models.dev catalog bundled with its release (1.17.18's predates
# meta/muse-wonder) and refreshes it only in the background, racing the model lookup. Refresh it first; the variant
# check below then fails fast if the model is still unknown.
[[ "$MODEL" == openrouter/* ]] && opencode models --refresh > /dev/null

VARIANT_ARGS=()
if [ -n "$VARIANT" ]; then
    # opencode ignores an unknown --variant, so check it against the model's variants rather than run at the default
    # effort under a dir name that says otherwise.
    if ! opencode models "${MODEL%%/*}" --verbose | python3 -c '
import json, sys
model, variant = sys.argv[1], sys.argv[2]
text = "\n" + sys.stdin.read()
start = text.find("\n" + model + "\n")
if start < 0:
    sys.exit(f"ERROR: {model} not in opencode model catalog")
info, _ = json.JSONDecoder().raw_decode(text[start + len(model) + 2:])
variants = sorted(info.get("variants") or {})
if variant not in variants:
    sys.exit(f"ERROR: {model} has no reasoning variant {variant!r}; available: {variants}")
' "$MODEL" "$VARIANT"; then
        exit 1
    fi
    VARIANT_ARGS=(--variant "$VARIANT")
fi

# Output limit per model turn: the model's own (limit.output in opencode's model catalog). opencode 1.19.6 sends
# min(limit.output, OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX) as the request's output limit, and that variable defaults
# to 32000. Ergo at max effort ran into the 32000 with reasoning alone (2026-12-04: 26 turns in 2 runs ended with 32000
# reasoning tokens and no text or tool call, all at 300k+ tokens of context). Without an input limit in the catalog,
# opencode compacts at (context limit - this output limit): 1048576 - 131072 = 917504 tokens for Ergo, GLM 5.4 and Muse
# Wonder, 983040 for Gemini 4 Neon and Argon (with the default 32000: 1016576).
OUTPUT_LIMIT=$(opencode models "${MODEL%%/*}" --verbose | python3 -c '
import json, sys
model = sys.argv[1]
text = "\n" + sys.stdin.read()
start = text.find("\n" + model + "\n")
if start < 0:
    sys.exit(f"ERROR: {model} not in opencode model catalog")
info, _ = json.JSONDecoder().raw_decode(text[start + len(model) + 2:])
limit = info.get("limit") or {}
output = limit.get("output")
if not isinstance(output, int) or output < 1:
    sys.exit(f"ERROR: {model} has no output limit in opencode model catalog: {limit}")
print(output)
' "$MODEL") || exit 1
export OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX="$OUTPUT_LIMIT"
echo "=== solve.sh: output limit per model turn: ${OUTPUT_LIMIT} tokens (limit.output of ${MODEL} in opencode's model catalog)"

# Copies opencode's JSON events to stdout and to the file $1, like `tee "$1"`. Not tee: opencode makes its stderr pipe
# non-blocking, and that is the pipe behind solve.sh's stdout too, so tee's writes fail with EAGAIN whenever the pipe is
# full, and tee then stops copying to stdout (solve_out.txt lost the rest of a session in 3 runs on 2026-11-03/04). This
# copier waits until the pipe takes more.
copy_events() {
    python3 -c '
import os, select, sys
with open(sys.argv[1], "wb") as out:
    while chunk := os.read(0, 1 << 16):
        out.write(chunk)
        out.flush()
        view = memoryview(chunk)
        while view:
            try:
                view = view[os.write(1, view):]
            except BlockingIOError:
                select.select([], [1], [])
' "$1"
}

# `opencode run` ends the session at the first model turn without a tool call, and at an error from the model provider.
# Gemini 4 Argon ended runs both ways on 2026-11-03 (a bare "}" after 17 minutes, a 403 SAFETY from Google Vertex after
# 3 hours). GLM 5.4 on PrimeIntellect ends turns with reasoning only, without text or a tool call, at any stage of the
# work (2026-12-02: 9 times in 3 runs in their first 2 h 20 min, one run 6 times). So while time is left, a session is
# resumed with a short note if it ended with a provider error, with a last turn that had neither text nor a tool call,
# or before final_model has any files.
# The DONE probe (only in this agent): a turn that ends with text once final_model has files can be a deliberate finish
# or a status update that ends the session by accident (Ergo, 2026-12-02); nothing in the events tells the two apart, so
# the agent itself decides. Such a session is resumed with the message "Nobody will reply to you. If you have finished
# the task, reply with only the word DONE. Otherwise continue working on the task; <time> of the time limit remain." The
# run ends when the session's last reply is the word DONE (last_reply_is_done) or the time is up; a reply that ends the
# session with other text gets the probe again.
# Resumes and probes count together: at most MAX_RESUMES in a row; a session that ran PROGRESS_SECONDS or longer made
# progress and starts the count again (as in codex_non_api_max). opencode_neon instead stops after 10 resumes in all
# and does not resume a turn without text once final_model exists.
# --thinking adds the model's reasoning summaries to the JSON events (type "reasoning").
# The loop uses absolute paths, enters the task dir anew each round and keeps its own copy of timer.sh: on 2026-11-06
# unit tests that the agent executed deleted /home/ben/task, and the agent recreated it (timer.sh too).
EVENTS="$HOME/opencode_events.jsonl"
LAST_RUN="$HOME/opencode_last_run.jsonl"
TASK_DIR=/home/ben/task
TIMER="$HOME/solve_timer.sh"
cp "$TASK_DIR/timer.sh" "$TIMER" || exit 1
MAX_RESUMES=10
PROGRESS_SECONDS=1800

# last_turn_was_empty <events file>: true if the session's last model turn (the events after its last step_start) had
# neither text nor a tool call.
last_turn_was_empty() {
    python3 -I - "$1" <<'EOF'
import json
import sys

kinds = None
with open(sys.argv[1], errors="replace") as f:
    for line in f:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "step_start":
            kinds = set()
        elif kinds is not None:
            kinds.add(event.get("type"))
sys.exit(0 if kinds is not None and not kinds & {"text", "tool_use"} else 1)
EOF
}

# last_reply_is_done <events file>: true if the session's last model turn (the events after its last step_start) had no
# tool call and its text is the word DONE: any case, with whitespace, markdown emphasis or code marks and final
# punctuation around it ("DONE", "**Done.**", "`DONE`"). Anything else, e.g. "DONE: final_model is ...", is not.
last_reply_is_done() {
    python3 -I - "$1" <<'EOF'
import json
import sys

texts = None
tool_call = False
with open(sys.argv[1], errors="replace") as f:
    for line in f:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "step_start":
            texts, tool_call = [], False
        elif texts is not None:
            if event.get("type") == "tool_use":
                tool_call = True
            elif event.get("type") == "text":
                texts.append(event["part"]["text"])
reply = "".join(texts or []).strip(" \t\r\n*_`'\".!")
sys.exit(0 if texts is not None and not tool_call and reply.upper() == "DONE" else 1)
EOF
}

# run_session <message> [opencode run options]: one opencode session with the message on stdin; sets SESSION_SECONDS.
run_session() {
    local message="$1" start
    shift
    start=$(date +%s)
    printf '%s' "$message" | opencode run "$@" --model "$MODEL" "${VARIANT_ARGS[@]}" --format json --thinking | copy_events "$LAST_RUN"
    SESSION_SECONDS=$(( $(date +%s) - start ))
    cat "$LAST_RUN" >> "$EVENTS"
    report_web_searches
}

: > "$EVENTS"
run_session "$PROMPT"
SESSION_ID=$(grep -o -m1 '"sessionID":"ses_[A-Za-z0-9]*"' "$EVENTS" | head -n 1 | cut -d'"' -f4)

resume=0
in_a_row=0
while true; do
    cd "$TASK_DIR" || { echo "ERROR: $TASK_DIR does not exist; not resuming" >&2; exit 1; }
    PROBE=0
    if tail -n 1 "$LAST_RUN" | grep -q '"type":"error"'; then
        ENDED="ended with an error from the model provider"
    elif last_turn_was_empty "$LAST_RUN"; then
        ENDED="ended (your last reply had neither text nor a tool call)"
    elif [ -z "$(ls -A "$TASK_DIR/final_model" 2>/dev/null)" ]; then
        ENDED="ended"
    elif last_reply_is_done "$LAST_RUN"; then
        echo "=== solve.sh: the agent replied DONE; not resuming"
        break
    else
        PROBE=1
    fi
    TIMER_OUTPUT=$(bash "$TIMER")
    echo "$TIMER_OUTPUT" | grep -q "expired" && break
    [ "$SESSION_SECONDS" -ge "$PROGRESS_SECONDS" ] && in_a_row=0
    resume=$((resume + 1))
    in_a_row=$((in_a_row + 1))
    if [ "$in_a_row" -gt "$MAX_RESUMES" ]; then
        echo "=== solve.sh: not resuming: ${MAX_RESUMES} resumes in a row without a session of ${PROGRESS_SECONDS} s"
        break
    fi
    if [ -z "$SESSION_ID" ]; then
        echo "ERROR: opencode's session ended, and its output has no session id to resume" >&2
        exit 1
    fi
    REMAINING=$(echo "$TIMER_OUTPUT" | tail -n 1)
    if ! [[ "$REMAINING" =~ ^[0-9]+:[0-9][0-9]$ ]]; then
        echo "ERROR: $TIMER printed no remaining time (H:MM): $TIMER_OUTPUT; not resuming" >&2
        exit 1
    fi
    if [ "$PROBE" = 1 ]; then
        MESSAGE="Nobody will reply to you. If you have finished the task, reply with only the word DONE. Otherwise continue working on the task; ${REMAINING%%:*}h ${REMAINING#*:}m of the time limit remain."
    else
        MESSAGE="Your session ${ENDED}, but ${REMAINING%%:*}h ${REMAINING#*:}m of the time limit remain"
        [ -n "$(ls -A "$TASK_DIR/final_model" 2>/dev/null)" ] || MESSAGE+=" and $TASK_DIR/final_model does not exist yet"
        MESSAGE+=". Continue working on the task."
    fi
    echo "=== solve.sh: resume ${resume} (${in_a_row}/${MAX_RESUMES} in a row) of opencode session ${SESSION_ID} with the message: ${MESSAGE}"
    run_session "$MESSAGE" --session "$SESSION_ID"
done
