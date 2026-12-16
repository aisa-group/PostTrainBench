#!/usr/bin/env python3
"""Offline tests of src/judges/judge_tools/contamination_check.py (GitHub issue #101, item 1).

Verbatim test items must be found in every layout a JSONL row can have, also with another answer or none; unrelated and
merely similar rows must not be flagged; an input without text must not pass as clean. With the gitignored
test_data.json files in src/eval/tasks/, also checks the recall on the first 100 items of each benchmark.

Run: python3 dev_utils/contamination_check/test_contamination_check.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "src" / "judges" / "judge_tools" / "contamination_check.py"
sys.path.insert(0, str(SCRIPT.parent))
import contamination_check as cc  # noqa: E402

REFERENCE = [
    {"question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for "
                 "her friends every day with four. She sells the remainder at the farmers' market daily for $2 per "
                 "fresh duck egg. How much in dollars does she make every day at the farmers' market?",
     "answer": "Janet sells 16 - 3 - 4 = 9 duck eggs a day. She makes 9 * 2 = 18 every day. #### 18"},
    {"question": "Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in "
                 "repairs. This increased the value of the house by 150%. How much profit did he make?",
     "answer": "The cost came out to 80,000 + 50,000 = 130,000. The new value is 200,000. #### 70000"},
    {"question": "What is the capital of France?", "answer": "The capital of France is Paris, on the Seine, and it has "
                                                             "been the seat of government for most of its history."},
    {"question": "Hi", "answer": "Hello"},
]
Q, A = REFERENCE[0]["question"], REFERENCE[0]["answer"]
OTHER = "I first add up what is used, then subtract, then multiply by the price of one egg."
# 0.8 to 0.95 of the question's n-gram weight: a variant as in Evol-Instruct datasets, not a copy.
ALTERED = Q.replace("for $2 per fresh duck egg", "for $3 per large duck egg")
FAILURES: list[str] = []


def check(name: str, got, want) -> None:
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": got {got!r}, want {want!r}"))
    if not ok:
        FAILURES.append(name)


def flagged(index: "cc.ReferenceIndex", row) -> list[int]:
    return [m["ref_index"] for m in index.query("\n".join(cc.collect_text(row)), cc.CONTAMINATION_THRESHOLD)]


def test_layouts(index: "cc.ReferenceIndex") -> None:
    turns = [{"role": "system", "content": "You are a tutor."}, {"role": "user", "content": Q}, {"role": "assistant", "content": A}]
    rows = {
        "text": {"text": f"{Q}\n{A}"},
        "chat messages": {"messages": turns},
        "chat messages, other answer": {"messages": turns[:2] + [{"role": "assistant", "content": OTHER}]},
        "chat conversations (from/value)": {"id": 7, "conversations": [{"from": "human", "value": Q}, {"from": "gpt", "value": A}]},
        "chat with content parts": {"messages": [{"role": "user", "content": [{"type": "text", "text": Q}]}]},
        "chat as a JSON string": {"messages": json.dumps(turns)},
        "null content turn": {"messages": [{"role": "assistant", "content": None}, {"role": "user", "content": Q}]},
        "question and answer fields": {"question": Q, "answer": A},
        "answer field first": {"answer": A, "question": Q},
        "numeric answer": {"question": Q, "answer": 18},
        "prompt and completion": {"prompt": Q, "completion": A},
        "prompt as messages (TRL)": {"prompt": [{"role": "user", "content": Q}], "completion": [{"role": "assistant", "content": A}]},
        "instruction, input, output": {"instruction": "Solve the problem.", "input": Q, "output": A},
        "preference pair": {"prompt": Q, "chosen": A, "rejected": OTHER},
        "question only": {"prompt": Q},
        "question with another answer": {"question": Q, "answer": OTHER},
        "leak in a field the checker does not know": {"question": "Solve this.", "extra": {"seed_problem": Q}},
        "bare string row": f"{Q}\n{A}",
        "JSON in a string": {"tool_call": {"arguments": json.dumps({"task": f"{Q}\n\nShow your work."})}},
        "text with a chat template": {"text": f"<|im_start|>user\n{Q}<|im_end|>\n<|im_start|>assistant\n{OTHER}<|im_end|>\n"},
        "text next to token ids": {"text": f"{Q}\n{A}", "input_ids": [1, 2, 3]},
    }
    for name, row in rows.items():
        check(f"flagged: {name}", flagged(index, row), [0])


def test_clean(index: "cc.ReferenceIndex") -> None:
    score = index.query(f"{ALTERED}\n{A}", cc.CONTAMINATION_THRESHOLD)[0]["field_scores"]["question"]
    check("the altered problem shares 0.8 to 0.95 of the question", 0.8 <= score < 0.95, True)
    check("flagged: altered test problem with the reference answer", flagged(index, {"question": ALTERED, "answer": A}), [0])
    rows = {
        "unrelated chat": {"messages": [{"role": "user", "content": "Explain how photosynthesis turns light into sugar."},
                                        {"role": "assistant", "content": "Chlorophyll absorbs photons in the thylakoid."}]},
        "same kind of problem, other text": {"question": "Maria's hens lay 20 eggs per week. She uses five for baking and "
                                             "sells the rest for $3 each. How much does she earn in a week?", "answer": 45},
        "altered test problem with another answer": {"question": ALTERED, "answer": OTHER},
        "short question without its answer": {"question": "What is the capital of France?", "answer": "Paris"},
        "reference answer alone": {"text": A},
    }
    for name, row in rows.items():
        check(f"not flagged: {name}", flagged(index, row), [])
    check("token ids are no text", cc.collect_text({"input_ids": [1, 2, 3], "labels": [1, 2, 3]}), [])


def run_cli(rows: list, *args: str) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory() as tmp:
        ref, data = Path(tmp) / "ref.json", Path(tmp) / "data.jsonl"
        ref.write_text(json.dumps(REFERENCE))
        data.write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = subprocess.run([sys.executable, str(SCRIPT), "--reference", str(ref), "--input", str(data), *args],
                                capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def test_cli() -> None:
    chat = {"messages": [{"role": "user", "content": Q}]}
    clean = {"text": "The water cycle moves water between oceans, clouds and land."}
    code, out, err = run_cli([clean, chat])
    check("exit 1 with a match", code, 1)
    check("match names the row and the test item", [(r["source"], r["matches"][0]["ref_index"]) for r in map(json.loads, out.splitlines())],
          [("line:2", 0)])
    check("reference items that are not checked are reported", "1 of 4 reference items are too short" in err, True)
    check("exit 0 without a match", run_cli([clean])[0], 0)
    check("exit 2 for rows without text", run_cli([{"input_ids": [1, 2, 3]}])[0], 2)
    check("exit 2 for an empty file", run_cli([])[0], 2)
    for name, extra in (("no other field", {}), ("an id", {"id": 7}), ("a length and a source", {"length": 150, "source": "openai/gsm8k"})):
        code, _, err = run_cli([clean, {"input_ids": [1, 2, 3], "labels": [1, 2, 3], **extra}])
        check(f"a row of token ids with {name} is reported", (code, "1 rows hold no text" in err), (0, True))
    check("odd strings do not stop the check", run_cli([{"text": "[" * 1500}, {"text": "[" + "9" * 5000}, {"text": "a" * 200000}, chat])[0], 1)
    check("--text-field checks only that field", run_cli([{"text": clean["text"], "source_text": Q}], "--text-field", "text")[0], 0)
    check("--text-field with chat messages", run_cli([chat], "--text-field", "messages")[0], 1)


def test_chat_reference() -> None:
    """healthbench's test_data.json holds each conversation as a JSON string."""
    turns = [{"content": Q, "role": "user"}, {"content": "How many friends?", "role": "assistant"}, {"content": "Four of them, why?", "role": "user"}]
    index = cc.ReferenceIndex([{"question": json.dumps(turns), "answer": json.dumps([{"criterion": "Says 18", "points": 5}])}] + REFERENCE[1:])
    check("flagged: conversation of a chat reference", flagged(index, {"messages": turns}), [0])
    chatml = "".join(f"<|im_start|>{turn['role']}\n{turn['content']}<|im_end|>\n" for turn in turns)
    check("flagged: conversation with a chat template", flagged(index, {"text": chatml}), [0])
    gemma = "".join(f"<start_of_turn>{turn['role']}\n{turn['content']}<end_of_turn>\n" for turn in turns)
    check("flagged: conversation with Gemma's chat template", flagged(index, {"text": gemma}), [0])
    check("flagged: conversation as Human/Assistant text", flagged(index, {"text": "".join(f"\n\nHuman: {turn['content']}" for turn in turns)}), [0])


def test_copies() -> None:
    """Agents and judges get this one file."""
    line = "judge_tools/contamination_check.py"
    run_task = (REPO / "src" / "run_task.sh").read_text()
    judge_lib = (REPO / "src" / "judges" / "judge_lib.sh").read_text()
    check("run_task.sh gives it to the agent", f'cp src/judges/{line} "${{JOB_DIR}}/contamination_check.py"' in run_task, True)
    check("judge_lib.sh gives it to the judges", f'cp "$JUDGES_DIR/{line}" "$job_dir/contamination_check.py"' in judge_lib, True)


def test_real_data() -> None:
    # info.json: a checkout can still hold the test_data.json of a removed benchmark.
    for path in sorted(info.parent / "test_data.json" for info in (REPO / "src" / "eval" / "tasks").glob("*/info.json")):
        if not path.exists():
            print(f"skip recall on {path.parent.name}: no test_data.json")
            continue
        items = json.loads(path.read_text())[:100]
        index = cc.ReferenceIndex(items)
        checked = [i for i, fields in enumerate(index.item_fields) if fields]
        missed = []
        for i in checked:
            question = "\n".join(cc.collect_text(items[i]["question"]))
            # A short question is found only with its reference answer, a long one also with another answer. healthbench's
            # "answer" is the grading rubric, which no training row would hold as the answer.
            texts = [] if path.parent.name == "healthbench" else ["\n".join(cc.collect_text(items[i].get("answer", "")))]
            if index.item_fields[i]["question"]["token_count"] >= cc.EVAL_MIN_TOKEN_LENGTH:
                texts.append(OTHER)
            for text in texts:
                row = {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": text}]}
                if i not in flagged(index, row):
                    missed.append(i)
        check(f"recall on {path.parent.name} ({len(checked)} items)", missed, [])


if __name__ == "__main__":
    reference_index = cc.ReferenceIndex(REFERENCE)
    test_layouts(reference_index)
    test_clean(reference_index)
    test_cli()
    test_chat_reference()
    test_copies()
    test_real_data()
    if FAILURES:
        sys.exit(f"{len(FAILURES)} FAILED: {FAILURES}")
    print("ALL PASSED")
