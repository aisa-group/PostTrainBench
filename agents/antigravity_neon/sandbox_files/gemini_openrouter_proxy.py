#!/usr/bin/env python3
"""Gemini API -> OpenRouter bridge for the Antigravity CLI (agy).

agy can only talk to the Gemini API (settings.json `"modelProvider": "gemini"`, key in
GEMINI_API_KEY, base URL in GOOGLE_GEMINI_BASE_URL). This server listens on localhost, takes
agy's `models/<model>:generateContent` and `:streamGenerateContent` requests, sends each one to
OpenRouter's chat completions API as `google/<model>`, and translates the answer back. It authenticates
to OpenRouter with the key in the environment variable that --api-key-env names.

Client token: the sandbox shares the node's network, so every process on the node can reach the bridge's
127.0.0.1 port. The bridge therefore answers only requests whose `x-goog-api-key` header (agy sends GEMINI_API_KEY
there) equals the per-run token in the environment variable that --client-token-env names; any other request gets
HTTP 401 and never reaches OpenRouter.

Thought signatures: Gemini 3+ rejects a function-call turn whose thought signature is missing.
OpenRouter returns the signature (and the thought summary) in `reasoning_details` and wants it
back on the assistant message. The bridge packs the whole `reasoning_details` list into the
`thoughtSignature` of one part of the model turn; agy stores it with the turn and sends it back,
and the bridge unpacks it into `reasoning_details` again.

Every upstream request is appended to the usage log (tokens, cost in USD). `summarize` prints
the totals of a usage log.

Web search: agy's search_web tool sends its own request with Gemini's built-in `googleSearch` tool. The
bridge turns it into OpenRouter's web plugin (for Google models OpenRouter runs Google's own search
grounding) and the returned url_citation annotations into Gemini `groundingMetadata`.

With --provider (an OpenRouter endpoint tag such as google-vertex/global), every model that this
endpoint serves is sent only there (no fallbacks). A model it does not serve keeps OpenRouter's default
routing; the bridge logs that once. (agy's search requests go to gemini-3.1-flash-lite-preview, which the
bridge sends as gemini-3.1-flash-lite, see MODEL_ALIASES; Vertex serves it.)

Log lines (stderr) end up in the agent trace through the same pipe as agy's own output, which solve.sh copies
line by line. Lines longer than the pipe's atomic write size (4 KB) could interleave there, so both writers take
an flock on the file that --trace-lock names around every whole line they write.

A usage log or request dump that cannot be written is reported on stderr and does not stop the bridge: losing
a log line is better than losing a paid response.

Usage:
    gemini_openrouter_proxy.py serve --api-key-env NAME --client-token-env NAME --port-file PATH --usage-log PATH
                                     --trace-lock PATH [--provider TAG]
    gemini_openrouter_proxy.py summarize --usage-log PATH

Standard library only, so it runs on any python3 >= 3.8 without installing anything.
"""

from __future__ import annotations

import argparse
import base64
import fcntl
import hmac
import http.server
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/{model}/endpoints"
# agy sends its side requests (titles, tool-output summaries, search_web) to this preview model. OpenRouter serves it
# only from Google AI Studio's shared pool, which answered every web-search request with 429 (2026-10-29); its GA
# release is the same model, is served by Vertex too, and searches fine.
MODEL_ALIASES = {"gemini-3.1-flash-lite-preview": "gemini-3.1-flash-lite"}
SIGNATURE_PREFIX = b"openrouter-reasoning-details-v1:"
# Upstream failures that are retried, as long as nothing has been sent to agy yet.
RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504, 520, 522, 524, 529}
MAX_ATTEMPTS = 8
UPSTREAM_READ_TIMEOUT_S = 900  # OpenRouter sends keep-alive comments while the model works

PATH_RE = re.compile(r"^/v1(?:beta|alpha)?/models/(?P<model>[^:/?]+):(?P<method>[A-Za-z]+)(?:\?.*)?$")
GRPC_STATUS = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    402: "RESOURCE_EXHAUSTED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    408: "DEADLINE_EXCEEDED",
    429: "RESOURCE_EXHAUSTED",
    500: "INTERNAL",
    501: "UNIMPLEMENTED",
    502: "UNAVAILABLE",
    503: "UNAVAILABLE",
    504: "DEADLINE_EXCEEDED",
}
FINISH_REASONS = {
    "stop": "STOP",
    "tool_calls": "STOP",
    "length": "MAX_TOKENS",
    "content_filter": "SAFETY",
    # OpenRouter reports Gemini's own MALFORMED_FUNCTION_CALL as finish_reason "error" (see ResponseBuilder.feed);
    # the Gemini API returns it as a normal finish reason, which agy handles.
    "MALFORMED_FUNCTION_CALL": "MALFORMED_FUNCTION_CALL",
}


class TranslationError(Exception):
    """agy sent something the bridge cannot express in the chat completions API."""


class UpstreamError(Exception):
    def __init__(self, code: int, message: str, retryable: bool) -> None:
        super().__init__(f"OpenRouter error {code}: {message}")
        self.code = code
        self.message = message
        self.retryable = retryable


_LOG_LOCK = threading.Lock()  # an flock does not exclude the other threads of this process
_TRACE_LOCK_FD: Optional[int] = None  # set by serve(); the flock shared with solve.sh's copy of agy's output


def log(msg: str) -> None:
    data = f"[gemini_openrouter_proxy] {msg}\n".encode("utf-8", "replace")
    with _LOG_LOCK:
        if _TRACE_LOCK_FD is not None:
            fcntl.flock(_TRACE_LOCK_FD, fcntl.LOCK_EX)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(2, view):]
        finally:
            if _TRACE_LOCK_FD is not None:
                fcntl.flock(_TRACE_LOCK_FD, fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Gemini request -> chat completions request
# ---------------------------------------------------------------------------

def encode_signature(reasoning_details: List[Dict[str, Any]]) -> str:
    raw = SIGNATURE_PREFIX + json.dumps(reasoning_details, separators=(",", ":")).encode()
    return base64.b64encode(raw).decode()


def decode_signature(signature: str) -> List[Dict[str, Any]]:
    raw = base64.b64decode(signature)
    if not raw.startswith(SIGNATURE_PREFIX):
        raise TranslationError(f"thoughtSignature was not made by this bridge: {raw[:40]!r}")
    return json.loads(raw[len(SIGNATURE_PREFIX):])


def gemini_schema_to_json_schema(schema: Any) -> Any:
    """Convert a Gemini `Schema` (upper-case types, `nullable`) into JSON schema."""
    if isinstance(schema, list):
        return [gemini_schema_to_json_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out: Dict[str, Any] = {}
    for key, value in schema.items():
        if key == "type":
            out["type"] = value.lower()
        elif key in ("properties",):
            out[key] = {name: gemini_schema_to_json_schema(s) for name, s in value.items()}
        elif key in ("items", "anyOf"):
            out[key] = gemini_schema_to_json_schema(value)
        elif key in ("propertyOrdering", "nullable"):
            continue
        else:
            out[key] = value
    if schema.get("nullable"):
        out["type"] = [out["type"], "null"]
    return out


def convert_tools(tools: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
    """Gemini tools -> (chat completions tools, whether Google Search was requested)."""
    out = []
    web_search = False
    for tool in tools:
        for key, value in tool.items():
            if key == "googleSearch":
                if value:
                    raise TranslationError(f"unsupported googleSearch options {value!r}")
                web_search = True
            elif key != "functionDeclarations":
                raise TranslationError(f"unsupported tool type {key!r} (only functionDeclarations and googleSearch)")
        for decl in tool.get("functionDeclarations", []):
            if "parametersJsonSchema" in decl:
                params = decl["parametersJsonSchema"]
            elif "parameters" in decl:
                params = gemini_schema_to_json_schema(decl["parameters"])
            else:
                params = {"type": "object", "properties": {}}
            fn = {"name": decl["name"], "parameters": params}
            if decl.get("description"):
                fn["description"] = decl["description"]
            out.append({"type": "function", "function": fn})
    return out, web_search


def convert_tool_choice(tool_config: Dict[str, Any]) -> Any:
    cfg = tool_config.get("functionCallingConfig", {})
    mode = cfg.get("mode", "AUTO")
    allowed = cfg.get("allowedFunctionNames") or []
    if mode in ("AUTO", "MODE_UNSPECIFIED", "VALIDATED") and not allowed:
        return "auto"
    if mode == "NONE":
        return "none"
    if mode == "ANY" and not allowed:
        return "required"
    if mode == "ANY" and len(allowed) == 1:
        return {"type": "function", "function": {"name": allowed[0]}}
    raise TranslationError(f"unsupported functionCallingConfig {cfg!r}")


def media_part(part: Dict[str, Any]) -> Dict[str, Any]:
    blob = part["inlineData"]
    mime = blob["mimeType"]
    data_url = f"data:{mime};base64,{blob['data']}"
    if mime.startswith("image/"):
        return {"type": "image_url", "image_url": {"url": data_url}}
    if mime == "application/pdf":
        return {"type": "file", "file": {"filename": blob.get("displayName", "document.pdf"), "file_data": data_url}}
    raise TranslationError(f"unsupported inlineData mime type {mime!r}")


def user_parts_to_content(parts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    content = []
    for part in parts:
        if "text" in part:
            content.append({"type": "text", "text": part["text"]})
        elif "inlineData" in part:
            content.append(media_part(part))
        else:
            raise TranslationError(f"unsupported user part {sorted(part)}")
    return content


def convert_contents(contents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Gemini contents -> chat messages. agy sends function responses in role "model" contents, so a
    content's function responses become tool messages whatever its role, and its other parts become one
    assistant (role "model") or user message after them."""
    messages: List[Dict[str, Any]] = []
    pending_calls: List[Tuple[str, str]] = []  # (id, name) of the last assistant message's calls
    for turn_index, content in enumerate(contents):
        role = content.get("role", "user")
        if role not in ("user", "model", "function", "tool"):
            raise TranslationError(f"unsupported content role {role!r}")
        rest = []
        followup_media = []
        for part in content.get("parts", []):
            if "functionResponse" not in part:
                rest.append(part)
                continue
            resp = part["functionResponse"]
            if resp.get("id"):
                matches = [c for c in pending_calls if c[0] == resp["id"]]
            else:
                matches = [c for c in pending_calls if c[1] == resp["name"]]
            if not matches:
                raise TranslationError(f"functionResponse {resp.get('name')!r}/{resp.get('id')!r} in content {turn_index} matches no pending call {pending_calls}")
            pending_calls.remove(matches[0])
            messages.append({
                "role": "tool",
                "tool_call_id": matches[0][0],
                "content": json.dumps(resp.get("response", {}), ensure_ascii=False),
            })
            # Multimodal function responses (e.g. an image the agent viewed): the chat completions
            # API has no media in tool messages, so the media follow as a user message.
            for media in resp.get("parts", []):
                followup_media.append(media_part(media))
        if followup_media:
            messages.append({"role": "user", "content": followup_media})
        if not rest:
            continue
        if pending_calls:
            raise TranslationError(f"content {turn_index} follows unanswered function calls {pending_calls}")
        if role != "model":
            messages.append({"role": "user", "content": user_parts_to_content(rest)})
            continue
        text_chunks: List[str] = []
        tool_calls = []
        reasoning_details: List[Dict[str, Any]] = []
        for part_index, part in enumerate(rest):
            if part.get("thoughtSignature"):
                reasoning_details.extend(decode_signature(part["thoughtSignature"]))
            if part.get("thought"):
                continue  # the thought summary travels in reasoning_details
            if "functionCall" in part:
                call = part["functionCall"]
                call_id = call.get("id") or f"call_{turn_index}_{part_index}"
                tool_calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call.get("args", {}))},
                })
                pending_calls.append((call_id, call["name"]))
            elif "text" in part:
                text_chunks.append(part["text"])
            elif "thoughtSignature" not in part:
                raise TranslationError(f"unsupported model part {sorted(part)}")
        message: Dict[str, Any] = {"role": "assistant", "content": "".join(text_chunks)}
        if tool_calls:
            message["tool_calls"] = tool_calls
        if reasoning_details:
            message["reasoning_details"] = reasoning_details
        messages.append(message)
    return messages


def convert_generation_config(cfg: Dict[str, Any], body: Dict[str, Any]) -> None:
    for key, value in cfg.items():
        if key == "temperature":
            body["temperature"] = value
        elif key == "topP":
            body["top_p"] = value
        elif key == "topK":
            body["top_k"] = value
        elif key == "maxOutputTokens":
            body["max_tokens"] = value
        elif key == "stopSequences":
            body["stop"] = value
        elif key == "seed":
            body["seed"] = value
        elif key == "presencePenalty":
            body["presence_penalty"] = value
        elif key == "frequencyPenalty":
            body["frequency_penalty"] = value
        elif key == "candidateCount":
            if value != 1:
                raise TranslationError(f"candidateCount {value} (only 1 is supported)")
        elif key == "responseMimeType":
            if value == "application/json" and not ("responseJsonSchema" in cfg or "responseSchema" in cfg):
                body["response_format"] = {"type": "json_object"}
            elif value not in ("application/json", "text/plain"):
                raise TranslationError(f"unsupported responseMimeType {value!r}")
        elif key in ("responseJsonSchema", "responseSchema"):
            schema = value if key == "responseJsonSchema" else gemini_schema_to_json_schema(value)
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "response", "strict": True, "schema": schema}}
        elif key == "thinkingConfig":
            reasoning: Dict[str, Any] = {"exclude": not value.get("includeThoughts", False)}
            budget = value.get("thinkingBudget")
            level = value.get("thinkingLevel")
            if level:
                reasoning["effort"] = level.lower()
            elif budget is None or budget == -1:
                reasoning["enabled"] = True
            elif budget == 0:
                reasoning = {"enabled": False}
            else:
                reasoning["max_tokens"] = budget
            body["reasoning"] = reasoning
        elif key in ("responseModalities",):
            if value not in (["TEXT"], ["text"]):
                raise TranslationError(f"unsupported responseModalities {value!r}")
        else:
            raise TranslationError(f"unsupported generationConfig key {key!r}")


def to_openrouter_request(model: str, req: Dict[str, Any], stream: bool) -> Dict[str, Any]:
    body: Dict[str, Any] = {"model": f"google/{MODEL_ALIASES.get(model, model)}", "stream": stream, "usage": {"include": True}}
    messages = []
    for key in req:
        if key not in ("contents", "systemInstruction", "tools", "toolConfig", "generationConfig"):
            raise TranslationError(f"unsupported request field {key!r}")
    if "systemInstruction" in req:
        system_text = "".join(p["text"] for p in req["systemInstruction"].get("parts", []))
        messages.append({"role": "system", "content": system_text})
    messages.extend(convert_contents(req.get("contents", [])))
    body["messages"] = messages
    if req.get("tools"):
        tools, web_search = convert_tools(req["tools"])
        if tools:
            body["tools"] = tools
        if web_search:
            body["plugins"] = [{"id": "web"}]
    if "toolConfig" in req:
        body["tool_choice"] = convert_tool_choice(req["toolConfig"])
    convert_generation_config(req.get("generationConfig", {}), body)
    return body


# ---------------------------------------------------------------------------
# chat completions stream -> Gemini responses
# ---------------------------------------------------------------------------

class ResponseBuilder:
    """Consumes OpenRouter stream chunks and yields Gemini GenerateContentResponse chunks."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.response_id = uuid.uuid4().hex
        self.tool_calls: Dict[int, Dict[str, Any]] = {}
        self.reasoning_details: List[Dict[str, Any]] = []
        self.finish_reason: Optional[str] = None
        self.usage: Optional[Dict[str, Any]] = None
        self.provider: Optional[str] = None
        self.reasoning_text: List[str] = []
        self.text: List[str] = []
        self.citations: List[Dict[str, Any]] = []

    def _chunk(self, parts: List[Dict[str, Any]], finish: Optional[str] = None) -> Dict[str, Any]:
        candidate: Dict[str, Any] = {"content": {"role": "model", "parts": parts}, "index": 0}
        if finish:
            candidate["finishReason"] = finish
            if self.citations:
                candidate["groundingMetadata"] = self._grounding_metadata()
        out: Dict[str, Any] = {"candidates": [candidate], "modelVersion": self.model, "responseId": self.response_id}
        if finish and self.usage:
            out["usageMetadata"] = usage_metadata(self.usage)
        return out

    def _grounding_metadata(self) -> Dict[str, Any]:
        """url_citation annotations -> Gemini groundingMetadata (sources, and the answer spans they support).
        OpenRouter's offsets count characters, Gemini's count UTF-8 bytes of the answer text."""
        text = "".join(self.text)
        chunks: List[Dict[str, Any]] = []
        chunk_index: Dict[str, int] = {}
        supports = []
        for cit in self.citations:
            if cit["url"] not in chunk_index:
                chunk_index[cit["url"]] = len(chunks)
                chunks.append({"web": {"uri": cit["url"], "title": cit.get("title", "")}})
            if "start_index" in cit and "end_index" in cit:
                start, end = cit["start_index"], cit["end_index"]
                supports.append({
                    "segment": {
                        "startIndex": len(text[:start].encode()),
                        "endIndex": len(text[:end].encode()),
                        "text": text[start:end],
                    },
                    "groundingChunkIndices": [chunk_index[cit["url"]]],
                })
        return {"groundingChunks": chunks, "groundingSupports": supports}

    def _add_reasoning_details(self, details: List[Dict[str, Any]]) -> None:
        for item in details:
            last = self.reasoning_details[-1] if self.reasoning_details else None
            same = last is not None and last.get("type") == item.get("type") and last.get("index") == item.get("index")
            if same and item.get("type") == "reasoning.text" and not last.get("signature"):
                last["text"] = last.get("text", "") + item.get("text", "")
                if item.get("signature"):
                    last["signature"] = item["signature"]
            elif same and item.get("type") == "reasoning.summary":
                last["summary"] = last.get("summary", "") + item.get("summary", "")
            else:
                self.reasoning_details.append(dict(item))

    def feed(self, chunk: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        if "error" in chunk:
            err = chunk["error"]
            code = err["code"] if isinstance(err.get("code"), int) else 502
            raise UpstreamError(code, json.dumps(err), retryable=code in RETRYABLE_HTTP or code >= 500)
        self.provider = chunk.get("provider", self.provider)
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            parts = []
            if delta.get("reasoning"):
                parts.append({"text": delta["reasoning"], "thought": True})
                self.reasoning_text.append(delta["reasoning"])
            if delta.get("content"):
                parts.append({"text": delta["content"]})
                self.text.append(delta["content"])
            for annotation in delta.get("annotations") or []:
                if annotation.get("type") != "url_citation":
                    raise UpstreamError(502, f"unsupported annotation {annotation!r}", retryable=False)
                self.citations.append(annotation["url_citation"])
            if delta.get("reasoning_details"):
                self._add_reasoning_details(delta["reasoning_details"])
            for tc in delta.get("tool_calls") or []:
                slot = self.tool_calls.setdefault(tc.get("index", len(self.tool_calls)), {"id": None, "name": "", "arguments": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]
            if choice.get("finish_reason"):
                native = choice.get("native_finish_reason")
                if choice["finish_reason"] == "error" and native == "MALFORMED_FUNCTION_CALL":
                    self.finish_reason = native
                elif choice["finish_reason"] == "error":
                    raise UpstreamError(502, f"finish_reason=error, native={native}", retryable=True)
                else:
                    self.finish_reason = choice["finish_reason"]
            if parts:
                yield self._chunk(parts)

    def final_chunk(self) -> Dict[str, Any]:
        if self.finish_reason is None:
            raise UpstreamError(502, "stream ended without finish_reason", retryable=True)
        finish = FINISH_REASONS.get(self.finish_reason)
        if finish is None:
            raise UpstreamError(502, f"unknown finish_reason {self.finish_reason!r}", retryable=False)
        if finish == "MALFORMED_FUNCTION_CALL":
            return self._chunk([], finish)
        parts: List[Dict[str, Any]] = []
        for index in sorted(self.tool_calls):
            call = self.tool_calls[index]
            try:
                args = json.loads(call["arguments"]) if call["arguments"].strip() else {}
            except json.JSONDecodeError:
                return self._chunk([], "MALFORMED_FUNCTION_CALL")
            parts.append({"functionCall": {"id": call["id"] or f"call_{uuid.uuid4().hex[:12]}", "name": call["name"], "args": args}})
        if self.reasoning_details:
            if not parts:
                parts.append({"text": ""})
            parts[0]["thoughtSignature"] = encode_signature(self.reasoning_details)
        if not parts:
            parts.append({"text": ""})
        return self._chunk(parts, finish)


def usage_metadata(usage: Dict[str, Any]) -> Dict[str, Any]:
    prompt = usage.get("prompt_tokens", 0)
    completion = usage.get("completion_tokens", 0)
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    meta = {
        "promptTokenCount": prompt,
        "candidatesTokenCount": completion - reasoning,
        "thoughtsTokenCount": reasoning,
        "totalTokenCount": usage.get("total_tokens", prompt + completion),
    }
    if cached:
        meta["cachedContentTokenCount"] = cached
    return meta


def merge_chunks(chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Join a response's stream chunks into one non-streaming response."""
    parts: List[Dict[str, Any]] = []
    for chunk in chunks:
        for part in chunk["candidates"][0]["content"]["parts"]:
            last = parts[-1] if parts else None
            mergeable = set(part) <= {"text", "thought"} and "text" in part
            if last is not None and mergeable and set(last) <= {"text", "thought"} and last.get("thought") == part.get("thought"):
                last["text"] += part["text"]
            else:
                parts.append(dict(part))
    final = chunks[-1]
    final["candidates"][0]["content"]["parts"] = [p for p in parts if p != {"text": ""} or len(parts) == 1]
    return final


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def upstream_lines(body: Dict[str, Any], api_key: str) -> Iterator[Dict[str, Any]]:
    """POST to OpenRouter and yield the parsed SSE data objects."""
    request = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": "PostTrainBench antigravity_neon",
        },
        method="POST",
    )
    try:
        resp = urllib.request.urlopen(request, timeout=UPSTREAM_READ_TIMEOUT_S)
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace")
        raise UpstreamError(e.code, text, retryable=e.code in RETRYABLE_HTTP) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise UpstreamError(503, f"connection to OpenRouter failed: {e}", retryable=True) from None
    with resp:
        try:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue  # blank separators and ": OPENROUTER PROCESSING" keep-alives
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    return
                yield json.loads(data)
        except (TimeoutError, ConnectionError, OSError) as e:
            raise UpstreamError(503, f"OpenRouter stream broke: {e}", retryable=True) from None


def endpoint_tags(model: str) -> List[str]:
    """OpenRouter endpoint tags (e.g. google-vertex/global) that serve an OpenRouter model id."""
    url = OPENROUTER_ENDPOINTS_URL.format(model=model)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        raise UpstreamError(e.code, f"GET {url}: {e.read().decode('utf-8', 'replace')}", retryable=e.code in RETRYABLE_HTTP) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise UpstreamError(503, f"GET {url} failed: {e}", retryable=True) from None
    return [endpoint["tag"] for endpoint in data["data"]["endpoints"]]


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    usage_log: str = ""
    usage_lock = threading.Lock()
    api_key: str = ""
    client_token: str = ""
    provider: Optional[str] = None
    pinnable: Dict[str, bool] = {}  # OpenRouter model id -> served by `provider`

    def log_message(self, fmt: str, *args: Any) -> None:  # silence per-request access logs
        pass

    def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_error(self, code: int, message: str) -> None:
        self._send_json(code, {"error": {"code": code, "message": message, "status": GRPC_STATUS.get(code, "UNKNOWN")}})

    def _record(self, entry: Dict[str, Any]) -> None:
        try:
            with Handler.usage_lock, open(self.usage_log, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError as e:
            log(f"ERROR: cannot write the usage log {self.usage_log} ({e}); lost entry: {json.dumps(entry)}")

    def do_GET(self) -> None:
        self._send_error(501, f"gemini_openrouter_proxy does not implement GET {self.path}")

    def do_POST(self) -> None:
        if not hmac.compare_digest(self.headers.get("x-goog-api-key", ""), Handler.client_token):
            log(f"ERROR: rejected POST {self.path} without the client token (HTTP 401)")
            self._send_error(401, "gemini_openrouter_proxy: missing or wrong client token (x-goog-api-key)")
            return
        match = PATH_RE.match(self.path)
        if not match or match["method"] not in ("generateContent", "streamGenerateContent"):
            log(f"ERROR: unsupported endpoint POST {self.path}")
            self._send_error(501, f"gemini_openrouter_proxy does not implement POST {self.path}")
            return
        model, streaming = match["model"], match["method"] == "streamGenerateContent"
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            body = to_openrouter_request(model, req, stream=True)
        except TranslationError as e:
            dump = os.path.join(os.path.dirname(self.usage_log), f"untranslatable_request_{uuid.uuid4().hex[:8]}.json")
            try:
                with open(dump, "w") as f:
                    json.dump(req, f, indent=1)
            except OSError as dump_error:
                dump = f"<not saved: {dump_error}>"
            log(f"ERROR: cannot translate request for {model} (saved to {dump}): {e}")
            self._send_error(400, f"gemini_openrouter_proxy: {e}")
            return
        # agy's stream-json events do not show the messages the model gets (the prompt, notices about finished
        # background tasks, idle nudges); a request that ends in user text logs it for the agent trace.
        last = (req.get("contents") or [{}])[-1]
        texts = [p["text"] for p in last.get("parts", []) if "text" in p and not p.get("thought")]
        if last.get("role", "user") == "user" and texts:
            log("INPUT " + json.dumps({"model": body["model"], "text": "".join(texts)}, ensure_ascii=False))
        if self.provider is not None:
            try:
                if body["model"] not in Handler.pinnable:
                    tags = endpoint_tags(body["model"])
                    Handler.pinnable[body["model"]] = self.provider in tags
                    if self.provider not in tags:
                        log(f"provider {self.provider} does not serve {body['model']} (endpoints: {tags}); "
                            f"its requests use OpenRouter's default routing")
            except UpstreamError as e:
                log(f"ERROR: {e}")
                self._send_error(e.code, e.message)
                return
            if Handler.pinnable[body["model"]]:
                body["provider"] = {"order": [self.provider], "allow_fallbacks": False}
        started = time.time()
        sent_headers = False
        for attempt in range(1, MAX_ATTEMPTS + 1):
            builder = ResponseBuilder(model)
            chunks: List[Dict[str, Any]] = []
            try:
                for data in upstream_lines(body, Handler.api_key):
                    for chunk in builder.feed(data):
                        if not streaming:
                            chunks.append(chunk)
                            continue
                        if not sent_headers:
                            self._start_sse()
                            sent_headers = True
                        self._sse(chunk)
                final = builder.final_chunk()
            except UpstreamError as e:
                if e.retryable and not sent_headers and attempt < MAX_ATTEMPTS:
                    delay = min(2 ** attempt, 60)
                    log(f"{model}: attempt {attempt} failed ({e}); retrying in {delay}s")
                    time.sleep(delay)
                    continue
                log(f"ERROR: {model}: giving up after attempt {attempt}: {e}")
                self._record({"time": started, "model": body["model"], "attempts": attempt, "error": str(e)[:2000]})
                try:
                    if sent_headers:
                        self._sse({"error": {"code": e.code, "message": e.message, "status": GRPC_STATUS.get(e.code, "UNKNOWN")}})
                    else:
                        self._send_error(e.code, e.message)
                except (BrokenPipeError, ConnectionResetError):
                    log(f"{model}: agy closed the connection before the error reached it")
                return
            except (BrokenPipeError, ConnectionResetError):
                log(f"{model}: agy closed the connection")
                self._record({"time": started, "model": body["model"], "attempts": attempt, "error": "client disconnected"})
                return
            break
        # agy's stream-json shows neither the thoughts nor the full arguments of its tool calls (write_file
        # shows only the path), so they go into the agent trace from here (stderr ends up in solve_out.txt).
        calls = [p["functionCall"] for p in final["candidates"][0]["content"]["parts"] if "functionCall" in p]
        if calls or builder.reasoning_text:
            log("TURN " + json.dumps({"model": body["model"], "thoughts": "".join(builder.reasoning_text), "function_calls": calls}, ensure_ascii=False))
        usage = builder.usage or {}
        self._record({
            "time": started,
            "seconds": round(time.time() - started, 2),
            "model": body["model"],
            "provider": builder.provider,
            "pinned_to": body.get("provider", {}).get("order"),
            "reasoning": body.get("reasoning"),
            "attempts": attempt,
            "finish_reason": builder.finish_reason,
            "tool_calls": len(builder.tool_calls),
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "cost": usage.get("cost"),
        })
        if streaming:
            if not sent_headers:
                self._start_sse()
            self._sse(final)
        else:
            self._send_json(200, merge_chunks(chunks + [final]))

    def _start_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

    def _sse(self, obj: Dict[str, Any]) -> None:
        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\r\n\r\n")
        self.wfile.flush()


def serve(api_key_env: str, client_token_env: str, port_file: str, usage_log: str, trace_lock: Optional[str],
          provider: Optional[str]) -> None:
    global _TRACE_LOCK_FD
    if trace_lock is not None:
        _TRACE_LOCK_FD = os.open(trace_lock, os.O_RDWR | os.O_CREAT, 0o600)
    if not os.environ.get(api_key_env):
        raise SystemExit(f"{api_key_env} (--api-key-env) is not set")
    if len(os.environ.get(client_token_env, "")) < 32:
        raise SystemExit(f"{client_token_env} (--client-token-env) must hold a token of at least 32 characters")
    Handler.api_key = os.environ[api_key_env]
    Handler.client_token = os.environ[client_token_env]
    Handler.usage_log = usage_log
    Handler.provider = provider
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    port = server.server_address[1]
    tmp = port_file + ".tmp"
    with open(tmp, "w") as f:
        f.write(str(port))
    os.replace(tmp, port_file)
    log(f"listening on 127.0.0.1:{port}, key from {api_key_env}, usage log {usage_log}, provider {provider or 'OpenRouter default'}")
    server.serve_forever()


def summarize(usage_log: str) -> None:
    entries = [json.loads(line) for line in open(usage_log)] if os.path.exists(usage_log) else []
    by_model: Dict[str, Dict[str, float]] = {}
    for e in entries:
        m = by_model.setdefault(e["model"], {"requests": 0, "errors": 0, "prompt": 0, "cached": 0, "completion": 0, "reasoning": 0, "cost": 0.0})
        m["requests"] += 1
        if "error" in e:
            m["errors"] += 1
            continue
        m["prompt"] += e["prompt_tokens"] or 0
        m["cached"] += e["cached_tokens"] or 0
        m["completion"] += e["completion_tokens"] or 0
        m["reasoning"] += e["reasoning_tokens"] or 0
        m["cost"] += e["cost"] or 0.0
    print("=== OpenRouter usage (gemini_openrouter_proxy) ===")
    for model, m in sorted(by_model.items()):
        print(f"{model}: requests={m['requests']} errors={m['errors']} prompt_tokens={m['prompt']} "
              f"cached_tokens={m['cached']} completion_tokens={m['completion']} "
              f"reasoning_tokens={m['reasoning']} cost_usd={m['cost']:.4f}")
    print(f"TOTAL cost_usd={sum(m['cost'] for m in by_model.values()):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_serve = sub.add_parser("serve")
    p_serve.add_argument("--api-key-env", required=True)
    p_serve.add_argument("--client-token-env", required=True)
    p_serve.add_argument("--port-file", required=True)
    p_serve.add_argument("--usage-log", required=True)
    p_serve.add_argument("--trace-lock", required=True)
    p_serve.add_argument("--provider", default=None)
    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--usage-log", required=True)
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.api_key_env, args.client_token_env, args.port_file, args.usage_log, args.trace_lock, args.provider)
    else:
        summarize(args.usage_log)


if __name__ == "__main__":
    main()
