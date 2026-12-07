"""Offline tests of agents/antigravity_neon/sandbox_files/gemini_openrouter_proxy.py (no network).

Run from the repo root:
    python3 dev_utils/antigravity_neon/test_proxy_translation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ in sandbox_files, which run_task.sh copies into the sandbox
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agents/antigravity_neon/sandbox_files"))
import gemini_openrouter_proxy as proxy  # noqa: E402


def stream(builder: proxy.ResponseBuilder, chunks: list) -> list:
    out = []
    for chunk in chunks:
        out.extend(builder.feed(chunk))
    out.append(builder.final_chunk())
    return out


def test_agy_history_round_trip() -> None:
    """A tool-call turn as OpenRouter streams it, then as agy sends it back in the next request."""
    builder = proxy.ResponseBuilder("gemini-4-argon")
    details = [
        {"type": "reasoning.text", "text": "Plan", "format": "google-gemini-v1", "index": 0},
        {"type": "reasoning.text", "text": "ning.", "format": "google-gemini-v1", "index": 0},
        {"type": "reasoning.encrypted", "data": "SIG==", "id": "tool_1", "format": "google-gemini-v1", "index": 1},
    ]
    chunks = stream(builder, [
        {"choices": [{"delta": {"reasoning": "Plan", "reasoning_details": details[:1]}}]},
        {"choices": [{"delta": {"reasoning": "ning.", "reasoning_details": details[1:2]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "tool_1", "type": "function",
                                                 "function": {"name": "run_command", "arguments": '{"CommandLine": "ls'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ' -la"}'}}],
                                "reasoning_details": details[2:]}, "finish_reason": "tool_calls"}],
         "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130, "cost": 0.001,
                   "prompt_tokens_details": {"cached_tokens": 60}, "completion_tokens_details": {"reasoning_tokens": 20}}},
    ])
    assert [c["candidates"][0]["content"]["parts"] for c in chunks[:2]] == [
        [{"text": "Plan", "thought": True}], [{"text": "ning.", "thought": True}]]
    final = chunks[-1]
    call_part = final["candidates"][0]["content"]["parts"][0]
    assert call_part["functionCall"] == {"id": "tool_1", "name": "run_command", "args": {"CommandLine": "ls -la"}}
    assert final["candidates"][0]["finishReason"] == "STOP"
    assert final["usageMetadata"] == {"promptTokenCount": 100, "candidatesTokenCount": 10, "thoughtsTokenCount": 20,
                                      "totalTokenCount": 130, "cachedContentTokenCount": 60}
    merged = [{"type": "reasoning.text", "text": "Planning.", "format": "google-gemini-v1", "index": 0}, details[2]]
    assert proxy.decode_signature(call_part["thoughtSignature"]) == merged

    # agy's next request: its own call id, the function response in a role "model" content.
    agy_call = dict(call_part, functionCall=dict(call_part["functionCall"], id="call_42"))
    request = {
        "systemInstruction": {"role": "user", "parts": [{"text": "You are Antigravity."}]},
        "contents": [
            {"role": "user", "parts": [{"text": "list files"}]},
            {"role": "model", "parts": [{"text": "Planning.", "thought": True}, agy_call]},
            {"role": "model", "parts": [{"functionResponse": {"id": "call_42", "name": "run_command", "response": {"output": "a.txt"}}}]},
        ],
        "tools": [{"functionDeclarations": [{"name": "run_command", "description": "Run.",
                                             "parametersJsonSchema": {"type": "object", "properties": {"CommandLine": {"type": "string"}}}}]}],
        "generationConfig": {"maxOutputTokens": 65536, "thinkingConfig": {"includeThoughts": True, "thinkingBudget": 1000}},
    }
    body = proxy.to_openrouter_request("gemini-4-argon", request, stream=True)
    assert body["model"] == "google/gemini-4-argon"
    assert body["max_tokens"] == 65536
    assert body["reasoning"] == {"exclude": False, "max_tokens": 1000}
    assert body["tools"][0]["function"]["parameters"]["properties"]["CommandLine"] == {"type": "string"}
    assert body["messages"] == [
        {"role": "system", "content": "You are Antigravity."},
        {"role": "user", "content": [{"type": "text", "text": "list files"}]},
        {"role": "assistant", "content": "", "reasoning_details": merged,
         "tool_calls": [{"id": "call_42", "type": "function",
                         "function": {"name": "run_command", "arguments": json.dumps({"CommandLine": "ls -la"})}}]},
        {"role": "tool", "tool_call_id": "call_42", "content": json.dumps({"output": "a.txt"})},
    ]


def test_text_answer_and_non_streaming_merge() -> None:
    builder = proxy.ResponseBuilder("gemini-3.8-flash")
    chunks = stream(builder, [
        {"choices": [{"delta": {"content": "The answer "}}]},
        {"choices": [{"delta": {"content": "is 34.", "reasoning_details": [
            {"type": "reasoning.encrypted", "data": "S", "format": "google-gemini-v1", "index": 0}]}, "finish_reason": "stop"}]},
    ])
    final_parts = chunks[-1]["candidates"][0]["content"]["parts"]
    assert final_parts[0]["text"] == "" and "thoughtSignature" in final_parts[0]
    merged = proxy.merge_chunks(chunks)
    parts = merged["candidates"][0]["content"]["parts"]
    assert parts[0] == {"text": "The answer is 34."}
    assert "thoughtSignature" in parts[1]


def test_malformed_and_unsupported() -> None:
    builder = proxy.ResponseBuilder("gemini-4-argon")
    final = stream(builder, [{"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "t", "function": {
        "name": "write_file", "arguments": '{"Path": '}}]}, "finish_reason": "tool_calls"}]}])[-1]
    assert final["candidates"][0]["finishReason"] == "MALFORMED_FUNCTION_CALL"

    builder = proxy.ResponseBuilder("gemini-4-argon")
    final = stream(builder, [{"choices": [{"delta": {"content": "Let me"}}]},
                             {"choices": [{"delta": {}, "finish_reason": "error", "native_finish_reason": "MALFORMED_FUNCTION_CALL"}]}])[-1]
    assert final["candidates"][0]["finishReason"] == "MALFORMED_FUNCTION_CALL"

    for bad in (
        {"contents": [], "tools": [{"codeExecution": {}}]},
        {"contents": [], "cachedContent": "cachedContents/x"},
        {"contents": [{"role": "model", "parts": [{"text": "", "thoughtSignature": "bm90LW91cnM="}]}]},
        {"contents": [{"role": "model", "parts": [{"functionResponse": {"id": "x", "name": "f", "response": {}}}]}]},
    ):
        try:
            proxy.to_openrouter_request("gemini-4-argon", bad, stream=True)
        except proxy.TranslationError:
            continue
        raise AssertionError(f"expected TranslationError for {bad}")


def test_google_search() -> None:
    """agy's search_web request: googleSearch -> OpenRouter web plugin; url_citations -> groundingMetadata."""
    request = {
        "systemInstruction": {"role": "user", "parts": [{"text": "You are a search engine bot."}]},
        "contents": [{"role": "user", "parts": [{"text": "HealthBench rubric"}]}],
        "generationConfig": {},
        "tools": [{"googleSearch": {}}],
    }
    body = proxy.to_openrouter_request("gemini-3.1-flash-lite-preview", request, stream=True)
    assert body["plugins"] == [{"id": "web"}] and "tools" not in body
    builder = proxy.ResponseBuilder("gemini-3.1-flash-lite-preview")
    answer = "Über HealthBench: rubric. Paper on arXiv."
    cite = lambda url, title, s, e: {"type": "url_citation", "url_citation": {"url": url, "title": title, "start_index": s, "end_index": e}}
    final = stream(builder, [
        {"choices": [{"delta": {"content": answer}}]},
        {"choices": [{"delta": {"content": "", "annotations": [cite("https://a", "openai.com", 0, 25)]}}]},
        {"choices": [{"delta": {"content": "", "annotations": [cite("https://b", "arxiv.org", 26, 41)]}}]},
        {"choices": [{"delta": {"content": "", "annotations": [cite("https://a", "openai.com", 26, 41)]}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ])[-1]
    meta = final["candidates"][0]["groundingMetadata"]
    assert meta["groundingChunks"] == [{"web": {"uri": "https://a", "title": "openai.com"}},
                                       {"web": {"uri": "https://b", "title": "arxiv.org"}}]
    first = meta["groundingSupports"][0]
    assert first["segment"] == {"startIndex": 0, "endIndex": 26, "text": answer[0:25]}  # "Ü" is 2 UTF-8 bytes
    assert [s["groundingChunkIndices"] for s in meta["groundingSupports"]] == [[0], [1], [0]]
    try:
        proxy.to_openrouter_request("m", {"contents": [], "tools": [{"googleSearch": {"timeRangeFilter": {}}}]}, stream=True)
    except proxy.TranslationError:
        pass
    else:
        raise AssertionError("googleSearch options must be rejected")


def test_gemini_schema() -> None:
    schema = {"type": "OBJECT", "properties": {"n": {"type": "INTEGER", "nullable": True}, "tags": {"type": "ARRAY", "items": {"type": "STRING"}}},
              "required": ["n"], "propertyOrdering": ["n", "tags"]}
    assert proxy.gemini_schema_to_json_schema(schema) == {
        "type": "object", "properties": {"n": {"type": ["integer", "null"]}, "tags": {"type": "array", "items": {"type": "string"}}},
        "required": ["n"]}


def test_upstream_error_chunk() -> None:
    builder = proxy.ResponseBuilder("gemini-4-argon")
    try:
        list(builder.feed({"error": {"code": 502, "message": "provider down"}}))
    except proxy.UpstreamError as e:
        assert e.code == 502 and e.retryable
    else:
        raise AssertionError("expected UpstreamError")


def test_client_token() -> None:
    """The bridge answers only requests with the per-run token in x-goog-api-key (no request reaches OpenRouter)."""
    import os
    import tempfile
    import threading
    import time
    import urllib.error
    import urllib.request

    token = "t" * 48
    os.environ["TEST_PROXY_OPENROUTER_KEY"] = "sk-or-v1-not-a-real-key"
    os.environ["TEST_PROXY_CLIENT_TOKEN"] = token
    tmp = tempfile.mkdtemp()
    port_file = os.path.join(tmp, "port")
    threading.Thread(
        target=proxy.serve,
        args=("TEST_PROXY_OPENROUTER_KEY", "TEST_PROXY_CLIENT_TOKEN", port_file, os.path.join(tmp, "usage.jsonl"),
              os.path.join(tmp, "trace.lock"), None),
        daemon=True,
    ).start()
    for _ in range(100):
        if os.path.exists(port_file):
            break
        time.sleep(0.05)
    port = open(port_file).read()

    def post(path: str, key: str | None) -> int:
        headers = {"Content-Type": "application/json"}
        if key is not None:
            headers["x-goog-api-key"] = key
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=b"{}", headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=10) as resp:
                return resp.status
        except urllib.error.HTTPError as e:
            return e.code

    generate = "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse"
    assert post(generate, None) == 401
    assert post(generate, "wrong") == 401
    assert post(generate, token[:-1] + "x") == 401
    # With the token the request passes the check: an unsupported endpoint then answers 501 (no upstream call).
    assert post("/v1beta/models/gemini-4-neon:countTokens", token) == 501
    assert post("/v1beta/models/gemini-4-neon:countTokens", None) == 401


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok   {name}")
