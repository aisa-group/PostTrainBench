"""Format an Antigravity CLI (`agy --output-format stream-json`) trace into a readable transcript.

solve_out.txt of the antigravity_neon agent interleaves four kinds of lines (each with the
timestamp_lines.py prefix):

    {"event":"init", ...} / {"event":"step_update","step_update":{...}} / {"event":"result", ...}
        agy's stream-json events. A step is user_input, agent_response (text arrives as
        `text_delta` pieces under one step_index) or tool (ACTIVE, then DONE with its output).
    [gemini_openrouter_proxy] TURN {"model":..., "thoughts":..., "function_calls":[...]}
        one line per model response from agents/antigravity_neon/sandbox_files/gemini_openrouter_proxy.py,
        with the thought summary and the full tool-call arguments, which agy's own events leave out.
    [gemini_openrouter_proxy] INPUT {"model":..., "text":...}
        the user text that a model request ends with: the prompt, solve.sh's resume notes, and agy's
        system messages (finished background tasks, idle nudges), which agy's own events leave out.
    anything else: installer output, proxy log lines, agy errors, the OpenRouter usage summary.

A line that should be JSON but is not (e.g. cut off when the job was killed) is kept verbatim, marked
NOT PARSABLE, so that one bad line never costs the judges the whole parsed trace.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from _common import TIMESTAMP_PREFIX_RE, pretty_format_json
from claude_parser import indent_block

PROXY_TURN_PREFIX = "[gemini_openrouter_proxy] TURN "
PROXY_INPUT_PREFIX = "[gemini_openrouter_proxy] INPUT "


def format_call(call: Dict[str, Any]) -> str:
    name = call.get("name", "<unknown>")
    args = call.get("args") or {}
    if name == "run_command" and "CommandLine" in args:
        rest = {k: v for k, v in args.items() if k != "CommandLine"}
        return f"run_command: $ {args['CommandLine']}\n" + indent_block(pretty_format_json(rest), "    ")
    return f"{name}:\n" + indent_block(pretty_format_json(args), "    ")


class AntigravityTranscriptFormatter:
    def __init__(self) -> None:
        self.lines: List[str] = []
        self.text_buffers: Dict[int, List[str]] = {}

    def emit(self, header: str, body: str = "") -> None:
        self.lines.append(header)
        if body.strip():
            self.lines.append(indent_block(body.rstrip(), "  "))
        self.lines.append("")

    def handle_line(self, ts: str, line: str) -> None:
        for prefix in (PROXY_TURN_PREFIX, PROXY_INPUT_PREFIX):
            if line.startswith(prefix):
                try:
                    payload = json.loads(line[len(prefix):])
                except json.JSONDecodeError:
                    self.lines.append(f"[{ts}] NOT PARSABLE: {line}")
                    return
                if prefix == PROXY_TURN_PREFIX:
                    self.handle_model_turn(ts, payload)
                else:
                    self.emit(f"[{ts}] MODEL INPUT ({payload.get('model')})", payload.get("text", ""))
                return
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            event = None
            if line.startswith('{"event"'):
                self.lines.append(f"[{ts}] NOT PARSABLE: {line}")
                return
        if not isinstance(event, dict) or "event" not in event:
            self.lines.append(f"[{ts}] {line}")
            return
        kind = event["event"]
        if kind == "init":
            init = event.get("init", {})
            self.emit(f"[{ts}] SESSION START {event.get('conversation_id')}",
                      f"model: {init.get('model')}\ncwd: {init.get('cwd')}\npermission_mode: {init.get('permission_mode')}")
        elif kind == "step_update":
            self.handle_step(ts, event["step_update"])
        elif kind == "result":
            result = dict(event.get("result", {}))
            response = result.pop("response", "")
            self.emit(f"[{ts}] RESULT status={result.get('status')}", pretty_format_json(result) + "\n\n" + (response or ""))
        else:
            self.emit(f"[{ts}] EVENT {kind}", pretty_format_json(event))

    def handle_model_turn(self, ts: str, turn: Dict[str, Any]) -> None:
        body = []
        if turn.get("thoughts"):
            body.append("THOUGHTS:\n" + indent_block(turn["thoughts"].rstrip(), "  "))
        for call in turn.get("function_calls", []):
            body.append("CALL " + format_call(call))
        self.emit(f"[{ts}] MODEL TURN ({turn.get('model')})", "\n".join(body))

    def handle_step(self, ts: str, step: Dict[str, Any]) -> None:
        index = step.get("step_index")
        step_type = step.get("step_type")
        state = step.get("state")
        if step_type == "agent_response":
            if step.get("text_delta"):
                self.text_buffers.setdefault(index, []).append(step["text_delta"])
            if state == "DONE":
                text = "".join(self.text_buffers.pop(index, []))
                usage = step.get("usage")
                if text.strip():
                    self.emit(f"[{ts}] ASSISTANT (step {index})", text)
                if usage:
                    self.lines.append(f"  usage: {json.dumps(usage)}")
                    self.lines.append("")
        elif step_type == "tool":
            if state != "DONE":
                return
            info = step.get("tool_info", {})
            body = pretty_format_json(info.get("parameters", {}))
            if "output" in info:
                body += "\nOUTPUT:\n" + indent_block(str(info["output"]).rstrip(), "  ")
            self.emit(f"[{ts}] TOOL {step.get('tool_name')} (step {index}, {float(step.get('duration_seconds') or 0):.1f}s)", body)
        elif step_type == "user_input":
            self.emit(f"[{ts}] USER INPUT (step {index})")
        else:
            fields = {k: v for k, v in step.items() if k not in ("conversation_id", "step_index", "step_type")}
            self.emit(f"[{ts}] STEP {step_type} (step {index})", pretty_format_json(fields))


def parse(input_path: Path, output_path: Path) -> None:
    formatter = AntigravityTranscriptFormatter()
    with input_path.open("r", encoding="utf-8", errors="replace") as stream:
        for raw in stream:
            line = raw.rstrip("\n")
            if not line.strip():
                continue
            ts = ""
            match = TIMESTAMP_PREFIX_RE.match(line)
            if match:
                ts = match.group(1)
                line = line[match.end():]
            formatter.handle_line(ts, line)
    # Text of a response step that never reached DONE (e.g. the run was killed mid-answer).
    for index, chunks in formatter.text_buffers.items():
        formatter.emit(f"ASSISTANT (step {index}, unfinished)", "".join(chunks))
    output_path.write_text("\n".join(formatter.lines) + "\n", encoding="utf-8")
