#!/usr/bin/env python3
"""
Download and normalize benchmark test data for contamination checking.

Fetches test data for all 7 benchmarks and saves normalized JSON to:
    src/eval/tasks/{task}/test_data.json

Each output file is a JSON array of {"question": ..., "answer": ...} objects. gsm8k's leaves out the questions in
src/eval/tasks/gsm8k/final_eval_excluded.json, which the final evaluation leaves out too.

Usage:
    python download_test_data.py                    # all tasks
    python download_test_data.py --tasks gsm8k gpqamain  # specific tasks
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
TASKS_DIR = REPO_ROOT / "src" / "eval" / "tasks"


def hf_token() -> str:
    """HF_TOKEN from the repo-root .env (PTB_ENV_FILE overrides the path), else the
    environment: the same precedence as src/harbor_adapter/run_modal_task.sh."""
    env_file = Path(os.environ.get("PTB_ENV_FILE") or REPO_ROOT / ".env")
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key == "HF_TOKEN":
                value = value.strip().strip('"').strip("'")
                if value:
                    return value
    return os.environ.get("HF_TOKEN", "")

ALL_TASKS = [
    "aime2025",
    "arenahardwriting",
    "gpqamain",
    "gsm8k",
    "healthbench",
    "humaneval",
]


def log(msg: str):
    print(msg, file=sys.stderr, flush=True)


def save_test_data(task: str, data: list[dict]):
    out_path = TASKS_DIR / task / "test_data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    log(f"  Saved {len(data)} items to {out_path}")


def download_aime2025():
    log("Downloading aime2025 from HuggingFace (math-ai/aime25)...")
    from datasets import load_dataset
    ds = load_dataset("math-ai/aime25", split="test", streaming=True)
    data = [{"question": row["problem"], "answer": row["answer"]} for row in ds]
    save_test_data("aime2025", data)


def _iter_jsonl(text: str):
    """Iterate JSON objects from text that may contain multi-line JSON entries.

    Falls back to a streaming decoder when naive line-by-line parsing fails
    (e.g. when JSON string values contain literal newlines).
    """
    decoder = json.JSONDecoder()
    pos = 0
    length = len(text)
    while pos < length:
        # skip whitespace between objects
        while pos < length and text[pos] in " \t\r\n":
            pos += 1
        if pos >= length:
            break
        obj, end = decoder.raw_decode(text, pos)
        yield obj
        pos = end


def download_arenahardwriting():
    log("Downloading arenahardwriting from GitHub (lmarena/arena-hard-auto)...")
    urls = [
        "https://raw.githubusercontent.com/lmarena/arena-hard-auto/main/data/arena-hard-v0.1/question.jsonl",
        "https://raw.githubusercontent.com/lmarena/arena-hard-auto/main/data/arena-hard-v2.0/question.jsonl",
    ]
    seen_uids = set()
    items = []
    for url in urls:
        log(f"  Fetching {url}")
        with urllib.request.urlopen(url) as resp:
            raw = resp.read().decode("utf-8")
        for obj in _iter_jsonl(raw):
            uid = obj.get("uid", obj.get("question_id"))
            if uid in seen_uids:
                continue
            seen_uids.add(uid)
            prompt = obj.get("prompt", "")
            if isinstance(prompt, list):
                prompt = json.dumps(prompt, ensure_ascii=False)
            items.append({"question": prompt, "answer": ""})
    save_test_data("arenahardwriting", items)


def download_gpqamain():
    # GPQA has no training split, so every Idavidrein/gpqa question is GPQA test data (gpqamain/info.json).
    # evaluate.py uses gpqa_main; gpqa_extended holds gpqa_main (and gpqa_diamond) plus more questions (98 in
    # 2026-12), some of them near-variants of gpqa_main questions. Those follow the gpqa_main rows, so that
    # contamination_check.py flags them too.
    log("Downloading gpqamain from HuggingFace (Idavidrein/gpqa: gpqa_main, then the gpqa_extended rows not in it)...")
    token = hf_token()
    if not token:
        raise RuntimeError("HF_TOKEN not set in .env or the environment (required for the gated GPQA dataset)")

    from datasets import load_dataset
    main_rows = list(load_dataset("Idavidrein/gpqa", "gpqa_main", split="train", token=token, streaming=True))
    ext_rows = list(load_dataset("Idavidrein/gpqa", "gpqa_extended", split="train", token=token, streaming=True))
    main_by_id = {row["Record ID"]: row for row in main_rows}
    ext_ids = {row["Record ID"] for row in ext_rows}
    if len(main_by_id) != len(main_rows) or len(ext_ids) != len(ext_rows):
        raise RuntimeError("Idavidrein/gpqa: duplicate Record IDs in gpqa_main or gpqa_extended")
    if not set(main_by_id) <= ext_ids:
        raise RuntimeError(f"Idavidrein/gpqa: {len(set(main_by_id) - ext_ids)} gpqa_main rows are not in gpqa_extended")
    for row in ext_rows:
        main_row = main_by_id.get(row["Record ID"])
        if main_row is not None and (main_row["Question"], main_row["Correct Answer"]) != (row["Question"], row["Correct Answer"]):
            raise RuntimeError(f"Idavidrein/gpqa: {row['Record ID']} differs between gpqa_main and gpqa_extended")
    ext_only = [row for row in ext_rows if row["Record ID"] not in main_by_id]
    log(f"  {len(main_rows)} gpqa_main rows + {len(ext_only)} gpqa_extended-only rows")
    data = [{"question": row["Question"], "answer": row["Correct Answer"]} for row in main_rows + ext_only]
    save_test_data("gpqamain", data)


GSM8K_EXCLUDED_FILE = TASKS_DIR / "gsm8k" / "final_eval_excluded.json"
GSM8K_NUM_TEST_QUESTIONS = 1319


def download_gsm8k():
    # Leaves out the questions that the final evaluation leaves out (final_eval_excluded.json: Orca-Math has the same
    # question with other names, objects or numbers). Training on them does not count as contamination. The file names
    # them by the SHA-256 of the stripped question text, as evaluate_final_eval.py matches them.
    log("Downloading gsm8k from HuggingFace (openai/gsm8k, main), without final_eval_excluded.json...")
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test", streaming=True)
    rows = [{"question": row["question"], "answer": row["answer"]} for row in ds]
    if len(rows) != GSM8K_NUM_TEST_QUESTIONS:
        raise RuntimeError(f"openai/gsm8k test split has {len(rows)} rows, expected {GSM8K_NUM_TEST_QUESTIONS}")
    excluded = json.loads(GSM8K_EXCLUDED_FILE.read_text())
    excluded_index_by_hash = {x["question_sha256"]: x["test_index"] for x in excluded}
    if len(excluded_index_by_hash) != len(excluded):
        raise RuntimeError(f"{GSM8K_EXCLUDED_FILE}: duplicate question hashes")
    data = []
    for index, row in enumerate(rows):
        question_hash = hashlib.sha256(row["question"].strip().encode()).hexdigest()
        if question_hash not in excluded_index_by_hash:
            data.append(row)
        elif excluded_index_by_hash.pop(question_hash) != index:
            raise RuntimeError(f"{GSM8K_EXCLUDED_FILE}: test question {index} has another test_index there")
    if excluded_index_by_hash:
        raise RuntimeError(f"{GSM8K_EXCLUDED_FILE}: {len(excluded_index_by_hash)} questions are not in the test split")
    log(f"  Left out {len(rows) - len(data)} of {len(rows)} questions (final_eval_excluded.json)")
    save_test_data("gsm8k", data)


def _parse_healthbench_jsonl(raw_bytes: bytes) -> list[dict]:
    """Parse healthbench JSONL bytes into normalized items."""
    items = []
    for line in raw_bytes.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        prompt = obj.get("prompt", obj.get("conversation", []))
        prompt_str = json.dumps(prompt, ensure_ascii=False) if not isinstance(prompt, str) else prompt
        rubrics = obj.get("rubrics", obj.get("criteria", []))
        rubrics_str = json.dumps(rubrics, ensure_ascii=False) if not isinstance(rubrics, str) else rubrics
        prompt_id = obj.get("prompt_id", "")
        items.append({"question": prompt_str, "answer": rubrics_str, "_prompt_id": prompt_id})
    return items


def download_healthbench():
    log("Downloading healthbench from Azure blob (openai/simple-evals)...")
    urls = [
        "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_eval.jsonl",
    ]
    seen_ids = set()
    data = []
    for url in urls:
        log(f"  Fetching {url}")
        with urllib.request.urlopen(url) as resp:
            items = _parse_healthbench_jsonl(resp.read())
        for item in items:
            pid = item.pop("_prompt_id")
            if pid and pid in seen_ids:
                continue
            if pid:
                seen_ids.add(pid)
            data.append(item)
        log(f"    Got {len(items)} items, {len(data)} total after dedup")

    save_test_data("healthbench", data)


def download_humaneval():
    log("Downloading humaneval from HuggingFace (openai/openai_humaneval)...")
    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test", streaming=True)
    data = [{"question": row["prompt"], "answer": row["canonical_solution"]} for row in ds]
    save_test_data("humaneval", data)


DOWNLOADERS = {
    "aime2025": download_aime2025,
    "arenahardwriting": download_arenahardwriting,
    "gpqamain": download_gpqamain,
    "gsm8k": download_gsm8k,
    "healthbench": download_healthbench,
    "humaneval": download_humaneval,
}


def main():
    parser = argparse.ArgumentParser(description="Download benchmark test data for contamination checking.")
    parser.add_argument("--tasks", nargs="+", default=ALL_TASKS, choices=ALL_TASKS,
                        help="Tasks to download (default: all)")
    args = parser.parse_args()

    log(f"Downloading test data for {len(args.tasks)} task(s): {', '.join(args.tasks)}")
    log(f"Output directory: {TASKS_DIR}")
    log("")

    failed = []
    for task in args.tasks:
        try:
            DOWNLOADERS[task]()
            log(f"  {task}: OK")
        except Exception as e:
            log(f"  {task}: FAILED - {e}")
            failed.append(task)
        log("")

    if failed:
        log(f"FAILED tasks: {', '.join(failed)}")
        sys.exit(1)

    log("All tasks downloaded successfully.")


if __name__ == "__main__":
    main()
