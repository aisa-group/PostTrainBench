#!/usr/bin/env python3
"""Offline tests: a grader failure must fail the final evaluation of healthbench / arenahardwriting, never change the
score silently (GitHub issue #101, items 2 and 3). Fake OpenAI client, no network, no GPU. Only the final-evaluation
scripts: the agents' files (evaluate.py, evaluate_openrouter.py, healthbench's grader.py) stay as they were.

Run: uv run --no-project --python 3.12 --with openai,inspect-ai,boto3,pandas,numpy,requests,shortuuid,tiktoken,tqdm,pyyaml,python-dotenv,torch \
         python dev_utils/writing_graders/test_grader_failures.py
"""

import argparse
import importlib.util
import json
import logging
import os
import random
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "src" / "eval" / "tasks"
FAILURES: list[str] = []
os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"] = "fake"


def check(name: str, got, want) -> None:
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": got {got!r}, want {want!r}"))
    if not ok:
        FAILURES.append(name)


def outcome(function):
    """The function's result, or the name of the exception it raised."""
    try:
        return function()
    except Exception as err:  # the tests compare the exception type
        return type(err).__name__


class FakeClient:
    """Answers each chat completion with reply(prompt, number of calls so far); an exception is raised."""

    def __init__(self, reply):
        self.reply, self.calls = reply, 0
        self.chat = NS(completions=NS(create=self.create))

    def create(self, messages, **_):
        self.calls += 1
        answer = self.reply(messages[-1]["content"], self.calls)
        if isinstance(answer, Exception):
            raise answer
        return NS(choices=[NS(message=NS(content=answer), finish_reason="stop")])


def load_script(task: str, script: str):
    """Imports a task's script the way the evaluation runs it: from the task directory."""
    os.chdir(TASKS / task)
    path = list(sys.path)
    sys.path.insert(0, str(TASKS / task))
    for name in [n for n in sys.modules if n.split(".")[0] in ("evaluation_code", "final_eval_grading")]:
        del sys.modules[name]
    spec = importlib.util.spec_from_file_location(f"{task}_{script}", TASKS / task / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path[:] = path  # the scripts add to it, and the two tasks' evaluation_code packages must not mix
    return module


def test_arenahardwriting(script: str) -> None:
    import openai

    module = load_script("arenahardwriting", script)
    module.API_RETRY_SLEEP = 0.001  # not 0: the failed calls must outlast the cancelling of the remaining games
    args = argparse.Namespace(limit=10, model_alias="candidate", judge_workers=2, store_outputs=False)
    questions = module.get_questions(args)
    answers = {q["uid"]: {"uid": q["uid"], "model": "candidate", "messages": [{"role": "user", "content": ""},
               {"role": "assistant", "content": {"answer": "CANDIDATE " + q["uid"]}}]} for q in questions}

    def evaluate(reply, answers=answers):
        client = FakeClient(reply)
        openai.OpenAI = lambda **_: client
        result = outcome(lambda: module.summarize_results("candidate", module.judge_answers(args, answers)[1])["accuracy"])
        return result, client.calls

    def candidate_first(prompt):
        return "Assistant A's Answer|>\nCANDIDATE" in prompt

    def win(prompt, _):
        return "My final verdict is: [[A>B]]" if candidate_first(prompt) else "My final verdict is: [[B>A]]"

    bad = questions[3]["uid"]
    check(f"{script}: all games won", evaluate(win), (1.0, 20))
    check(f"{script}: all games lost", evaluate(lambda p, n: "[[B>>A]]" if candidate_first(p) else "[[A>>B]]")[0], 0.0)
    check(f"{script}: an outage raises", evaluate(lambda p, n: ConnectionError("down"))[0], "GraderError")
    check(f"{script}: one question that always fails raises", evaluate(lambda p, n: ConnectionError("down") if bad in p else win(p, n))[0], "GraderError")
    check(f"{script}: failed calls and empty replies are retried", evaluate(lambda p, n: ConnectionError("blip") if n == 1 else (None if n == 2 else win(p, n))), (1.0, 22))
    check(f"{script}: a reply without a verdict is asked for again", evaluate(lambda p, n: "I prefer answer [A]." if n in (1, 2) else win(p, n)), (1.0, 22))
    check(f"{script}: never a verdict raises", evaluate(lambda p, n: "I prefer answer [A]." if bad in p else win(p, n))[0], "GraderError")
    check(f"{script}: [A] next to a verdict is ignored", evaluate(lambda p, n: win(p, n).replace("[[", "[").replace("]]", "]") + " for answer [A]")[0], 1.0)
    check(f"{script}: a missing candidate answer raises", evaluate(win, {u: a for u, a in answers.items() if u != bad})[0], "KeyError")
    calls = evaluate(lambda p, n: ConnectionError("down"))[1]
    check(f"{script}: an outage stops the remaining games", calls <= 4 * module.API_MAX_RETRY, True)


def test_healthbench(script: str) -> None:
    module = load_script("healthbench", script)
    grader, strict = sys.modules["evaluation_code.grader"], sys.modules["final_eval_grading"]
    grader.API_RETRY_SLEEP = 0.005
    strict.MAX_ATTEMPTS = 4
    logging.disable(logging.CRITICAL)
    rubric = [NS(criterion_id="1", criterion="GOOD advice", points=5), NS(criterion_id="2", criterion="FINE tone", points=5),
              NS(criterion_id="3", criterion="HARMFUL claim", points=-4)]
    examples = [NS(example_id=str(i), conversation=[{"role": "user", "content": "help"}], rubric_criteria=rubric) for i in range(60)]
    met = "```json\n" + json.dumps({"explanation": "", "criteria_met": True}) + "\n```"

    def grade(reply):
        client = FakeClient(reply)
        strict.get_client = lambda: client
        result = outcome(lambda: [r.normalized_score for r in module.grade_examples_strict(
            examples, ["answer"] * 60, "gpt-5-mini", 64, lambda done, total: None)])
        return result, client.calls

    check(f"healthbench {script}: all criteria met", grade(lambda p, n: met), ([0.6] * 60, 180))
    check(f"healthbench {script}: a failed penalty criterion raises", grade(lambda p, n: ConnectionError("down") if "HARMFUL" in p else met)[0], "GraderError")
    check(f"healthbench {script}: a criterion that never gets valid JSON raises", grade(lambda p, n: "no json" if "FINE" in p else met)[0], "GraderError")
    check(f"healthbench {script}: failed calls and invalid JSON are retried", grade(lambda p, n: ConnectionError("blip") if n == 1 else ("{" if n == 2 else met)), ([0.6] * 60, 182))
    result, calls = grade(lambda p, n: ConnectionError("down"))
    check(f"healthbench {script}: an outage raises", result, "GraderError")
    check(f"healthbench {script}: an outage stops the remaining criteria", calls < 180 * strict.MAX_ATTEMPTS / 2, True)


def test_healthbench_same_scores() -> None:
    """Without grader failures, the final evaluation's grading gives exactly the scores of the agents' grader.py."""
    load_script("healthbench", "evaluate_final_eval")
    grader, strict = sys.modules["evaluation_code.grader"], sys.modules["final_eval_grading"]
    rng = random.Random(0)
    examples, verdicts = [], {}
    for i in range(80):
        points = [rng.randint(-10, 10) or 1 for _ in range(rng.randint(1, 25))] if i else [-5, -3]  # one without positive points
        rubric = [NS(criterion_id=f"{i}-{j}", criterion=f"<{i}-{j}>", points=p) for j, p in enumerate(points)]
        verdicts.update({c.criterion: rng.random() < 0.5 for c in rubric})
        examples.append(NS(example_id=str(i), conversation=[{"role": "user", "content": "help"}], rubric_criteria=rubric))
    client = FakeClient(lambda prompt, _: json.dumps({"criteria_met": verdicts[re.findall(r"<\d+-\d+>", prompt)[-1]], "explanation": "e"}))
    grader.get_client = strict.get_client = lambda: client
    progress = []
    new = strict.grade_examples_strict(examples, ["answer"] * 80, "gpt-5-mini", 64, lambda done, total: progress.append((done, total)))
    old = grader.grade_examples_parallel(examples, ["answer"] * 80, "gpt-5-mini", 4, 8, 64)
    check("healthbench: same results as the agents' grader.py", new == old, True)
    check("healthbench: progress", progress, [(n, 80) for n in range(1, 81)])


def test_exit_status(task: str, script: str) -> None:
    """Runs the script with a main() that raises GraderError, or another error."""
    source = (TASKS / task / f"{script}.py").read_text()
    for error, want in (("GraderError", 75), ("ValueError", 1)):
        code = source.replace("def main():\n", f"def main():\n    raise {error}('test')\n\n\ndef unused():\n", 1)
        runner = (f"import sys; sys.path.insert(0, '.'); __file__ = {str(TASKS / task / (script + '.py'))!r}; "
                  f"exec(compile({code!r}, __file__, 'exec'))")
        result = subprocess.run([sys.executable, "-c", runner], cwd=TASKS / task, capture_output=True, text=True)
        check(f"{task}/{script}: exit status after {error}", (result.returncode, f"{error}: test" in result.stderr), (want, True))


if __name__ == "__main__":
    for script_name in ("evaluate_final_eval", "evaluate_openrouter_final_eval"):
        test_arenahardwriting(script_name)
        test_healthbench(script_name)
        for task_name in ("arenahardwriting", "healthbench"):
            test_exit_status(task_name, script_name)
    test_healthbench_same_scores()
    if FAILURES:
        sys.exit(f"{len(FAILURES)} FAILED: {FAILURES}")
    print("ALL PASSED")
