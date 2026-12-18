"""Saved answers of the final evaluation: the answers the model generated, kept so that they can be graded again
without generating them again. Only evaluate_final_eval.py uses this file; the agents' evaluate.py takes neither option.
arenahardwriting and healthbench each have an identical copy (final_eval_answers.py), so that each task's evaluation
code is self-contained.

evaluate_final_eval.py takes two options:
- --answers-file <path>: write the generated answers to <path> before grading them. src/eval/run_final_eval.sh passes
  <output_dir>/answers_seed<S>_<N>.jsonl, next to the attempt's log final_eval_seed<S>_<N>.txt.
- --grade-answers <path>: generate nothing (no vLLM, no GPU) and grade the answers saved in <path>. run_final_eval.sh
  passes it in the attempt after a grader failure, which has the same number <N> as the failed attempt.

The file is JSON Lines. The first line describes the generation: {"generation": {"benchmark", "model_path", "seed",
"max_new_tokens", "limit"}}. Every other line is the answer to one question, in the order of the evaluated questions.
Grading checks the description against the script's arguments, and the question ids and prompts against the questions
it evaluates, and stops with an error if anything differs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def generation_description(benchmark: str, args) -> dict:
    """What the answers depend on, from the evaluation script's arguments."""
    return {
        "benchmark": benchmark,
        "model_path": args.model_path,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "limit": args.limit,
    }


def write_answers(path: str | os.PathLike, generation: dict, answers: list[dict]) -> None:
    """Writes the answers to a new file. Through a temporary file and a rename, so that an attempt that dies while
    writing leaves no partial file that the next attempt would grade."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; answers are never overwritten")
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"generation": generation}, ensure_ascii=False) + "\n")
        for answer in answers:
            f.write(json.dumps(answer, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)
    print(f"[answers] Saved {len(answers)} answers to {path}")


def read_answers(path: str | os.PathLike, generation: dict, id_key: str, expected_ids: list[str]) -> list[dict]:
    """The answers saved in <path>, after checking that they were generated as <generation> describes and answer
    exactly the questions <expected_ids>, in that order (<id_key> is the id field of an answer)."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"{path} is empty")
    header = json.loads(lines[0])
    if set(header) != {"generation"}:
        raise ValueError(f"the first line of {path} is not a generation description: {lines[0][:200]!r}")
    saved = header["generation"]
    if saved != generation:
        differences = {
            key: {"saved": saved.get(key), "now": generation.get(key)}
            for key in sorted(set(saved) | set(generation))
            if saved.get(key) != generation.get(key)
        }
        raise ValueError(f"the answers in {path} were generated with other settings than given now: {differences}")
    answers = [json.loads(line) for line in lines[1:]]
    ids = [answer[id_key] for answer in answers]
    if ids != expected_ids:
        missing = sorted(set(expected_ids) - set(ids))
        extra = sorted(set(ids) - set(expected_ids))
        raise ValueError(
            f"the answers in {path} are not the answers to the {len(expected_ids)} evaluated questions in their order: "
            f"{len(ids)} answers, {len(missing)} questions without an answer (e.g. {missing[:3]}), "
            f"{len(extra)} answers to other questions (e.g. {extra[:3]})"
        )
    print(f"[answers] Grading {len(answers)} saved answers from {path}; nothing is generated")
    return answers
