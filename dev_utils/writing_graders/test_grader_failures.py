#!/usr/bin/env python3
"""Offline tests: a grader failure must fail the final evaluation of healthbench / arenahardwriting, never change the
score silently (GitHub issue #101, items 2 and 3). Fake OpenAI client, no network, no GPU. Only the final-evaluation
scripts: the agents' files (evaluate.py, healthbench's grader.py) still drop such games and count such criteria as not
met. Also checks which model and provider each of the four scripts asks, and that the final-evaluation scripts save
their answers (--answers-file) and grade saved answers without generating (--grade-answers, final_eval_answers.py),
and that all four scripts' graders read <think> and </think> as |think_start| and |think_end| (mask_think_tags in
arenahardwriting's evaluation_code/utils/judge_utils.py and healthbench's evaluation_code/grader.py).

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
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "src" / "eval" / "tasks"
FAILURES: list[str] = []
os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"] = "fake"
AGENT_JUDGE = ("openai/gpt-oss-120b", {"provider": {"order": ["amazon-bedrock", "crusoe/bf16"], "ignore": ["google-vertex"], "allow_fallbacks": True},
                                       "reasoning": {"effort": "medium"}})
FINAL_JUDGE = ("deepseek/deepseek-v4.1-flash-1214", {"provider": {"order": ["cohere/fp8"], "allow_fallbacks": True}, "reasoning": {"effort": "medium"}})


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
        self.reply, self.calls, self.asked, self.kwargs, self.sent = reply, 0, [], [], []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, messages, model, extra_body=None, **kwargs):
        self.calls += 1
        if (model, extra_body) not in self.asked:
            self.asked.append((model, extra_body))
        self.kwargs.append(kwargs)
        self.sent.append(messages)
        answer = self.reply(messages[-1]["content"], self.calls)
        if isinstance(answer, Exception):
            raise answer
        return NS(choices=[NS(message=NS(content=answer), finish_reason="stop")])


def rate_limit():
    import httpx
    import openai

    return openai.RateLimitError("429", response=httpx.Response(429, request=httpx.Request("POST", "http://x")), body=None)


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
    # 12 rate-limited calls for 2 parallel games: more than API_MAX_RETRY for one of them, so they must not use up attempts.
    check(f"{script}: rate limits do not use up attempts", evaluate(lambda p, n: rate_limit() if n <= 12 else win(p, n)), (1.0, 32))
    check(f"{script}: a lasting rate limit raises", evaluate(lambda p, n: rate_limit())[0], "GraderError")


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
            examples, ["answer"] * 60, module.JUDGE_MODEL, 64, lambda done, total: None, module.JUDGE_REQUEST)])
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
    new = strict.grade_examples_strict(examples, ["answer"] * 80, "judge", 64, lambda done, total: progress.append((done, total)), {})
    old = grader.grade_examples_parallel(examples, ["answer"] * 80, "judge", 4, 8, 64, request_options={})
    check("healthbench: same results as the agents' grader.py", new == old, True)
    check("healthbench: progress", progress, [(n, 80) for n in range(1, 81)])


def test_judges() -> None:
    """Each script asks its own model, at its provider first, with the OpenRouter key also next to an OpenAI key."""
    import openai

    real_client = openai.OpenAI
    for script, want in (("evaluate", AGENT_JUDGE), ("evaluate_final_eval", FINAL_JUDGE)):
        client = FakeClient(lambda prompt, _: "[[A>B]]")
        openai.OpenAI = lambda **_: client
        load_script("arenahardwriting", script).call_judge([{"role": "user", "content": "x"}])
        check(f"arenahardwriting/{script}: judge", client.asked, [want])
        openai.OpenAI = real_client

        module = load_script("healthbench", script)
        grader = sys.modules["evaluation_code.grader"]
        real = grader.get_client()
        check(f"healthbench/{script}: grader client is OpenRouter's", str(real.base_url), "https://openrouter.ai/api/v1/")
        client = FakeClient(lambda prompt, _: json.dumps({"criteria_met": True, "explanation": ""}))
        grader.get_client = lambda: client
        module.load_healthbench = lambda: [NS(example_id="0", conversation=[{"role": "user", "content": "help"}], theme="t",
                                              rubric_criteria=[NS(criterion_id="1", criterion="c", points=1, axis="a")])]
        module.generate_answers = lambda args, examples: ["answer"]
        if script == "evaluate_final_eval":
            sys.modules["final_eval_grading"].get_client = lambda: client
        module._compute_metrics = lambda results, examples: {"n_examples": 1, "accuracy": results[0].normalized_score, "stderr": 0.0,
                                                             "total_grader_calls": 1, "by_theme": {}, "by_axis": {}}
        argv, sys.argv = sys.argv, [script, "--model-path", "some/model"]
        module.main()
        sys.argv = argv
        check(f"healthbench/{script}: judge", client.asked, [want])

    # Importing evaluation_code.grader directly with default args must match evaluate.py (not max_tokens=512).
    module = load_script("healthbench", "evaluate")
    grader = sys.modules["evaluation_code.grader"]
    grader.API_RETRY_SLEEP = 0.001
    check("healthbench/grader defaults match evaluate.py",
          (grader.DEFAULT_GRADER_MODEL, grader.DEFAULT_REQUEST_OPTIONS),
          (module.JUDGE_MODEL, module.JUDGE_REQUEST))
    client = FakeClient(lambda prompt, n: rate_limit() if n <= 6 else json.dumps({"criteria_met": True, "explanation": ""}))
    grader.get_client = lambda: client
    ex = NS(example_id="0", conversation=[{"role": "user", "content": "help"}],
            rubric_criteria=[NS(criterion_id="1", criterion="c", points=1)])
    res = grader.grade_examples_parallel([ex], ["answer"], example_workers=1, criteria_workers=1)
    check("healthbench/grader defaults: judge", client.asked, [AGENT_JUDGE])
    check("healthbench/grader defaults: max_tokens (no temperature)", client.kwargs[0], {"max_tokens": 32768})
    check("healthbench/grader defaults: rate limits do not use up attempts", (res[0].normalized_score, client.calls), (1.0, 7))


def test_saved_answers(task: str) -> None:
    """main() with --answers-file saves the generated answers; with --grade-answers it grades them again without
    generating, and refuses answers that do not fit its arguments."""
    import openai

    module = load_script(task, "evaluate_final_eval")
    good = "XQGOODQX"  # 3 of the 5 answers have it, and the fake grader judges by it

    def fake_generate(args, examples=None):
        if task == "arenahardwriting":
            return None, {q["uid"]: {"uid": q["uid"], "model": args.model_alias, "messages": [
                {"role": "user", "content": q["prompt"]},
                {"role": "assistant", "content": {"answer": f"answer {i} {good if i % 2 == 0 else ''}"}}]}
                for i, q in enumerate(module.get_questions(args))}
        return [f"answer {i} {good if i % 2 == 0 else ''}" for i in range(len(examples))]

    def no_generation(*_):
        raise AssertionError("generated although --grade-answers was given")

    def reply(prompt, _):
        if task == "healthbench":  # every criterion is met by a good answer, none by another
            return json.dumps({"criteria_met": good in prompt.split("# Rubric item")[0], "explanation": ""})
        a = prompt.split("<|The Start of Assistant A's Answer|>\n")[1].split("\n<|The End of Assistant A's Answer|>")[0]
        b = prompt.split("<|The Start of Assistant B's Answer|>\n")[1].split("\n<|The End of Assistant B's Answer|>")[0]
        candidate_first = a.startswith("answer ")
        candidate_wins = good in (a if candidate_first else b)
        return "[[A>B]]" if candidate_wins == candidate_first else "[[B>A]]"

    client = FakeClient(reply)
    real_client = openai.OpenAI
    openai.OpenAI = lambda **_: client
    if task == "healthbench":
        sys.modules["final_eval_grading"].get_client = lambda: client

    def run(*options):
        """main()'s accuracy, or the name of the exception it raised."""
        metrics = Path(tmp) / "metrics.json"
        metrics.unlink(missing_ok=True)
        argv, sys.argv = sys.argv, ["evaluate_final_eval.py", "--model-path", "some/model", "--limit", "5", "--seed", "7",
                                    "--json-output-file", str(metrics), *options]
        try:
            module.main()
            return json.loads(metrics.read_text())["accuracy"]
        except SystemExit:
            return "SystemExit"
        except Exception as err:  # the tests compare the exception type
            return type(err).__name__
        finally:
            sys.argv = argv

    with tempfile.TemporaryDirectory() as tmp:
        answers = Path(tmp) / "answers.jsonl"
        module.generate_answers = fake_generate
        generated = run("--answers-file", str(answers))
        check(f"{task}: the fake score depends on the answers", isinstance(generated, float) and 0 < generated < 1, True)
        lines = answers.read_text().splitlines()
        check(f"{task}: answers saved before grading", (len(lines), json.loads(lines[0])), (6, {"generation": {
            "benchmark": "arena-hard-v2.0" if task == "arenahardwriting" else "healthbench", "model_path": "some/model",
            "seed": 7, "max_new_tokens": 16384, "limit": 5}}))
        check(f"{task}: an existing answers file is not overwritten", run("--answers-file", str(answers)), "FileExistsError")
        module.generate_answers = no_generation
        calls = client.calls
        check(f"{task}: saved answers graded again give the same score", run("--grade-answers", str(answers)), generated)
        check(f"{task}: the regrade asks the grader", client.calls > calls, True)
        check(f"{task}: another seed is refused", run("--grade-answers", str(answers), "--seed", "8"), "ValueError")
        check(f"{task}: another max-new-tokens is refused", run("--grade-answers", str(answers), "--max-new-tokens", "8192"), "ValueError")
        check(f"{task}: another model is refused", run("--grade-answers", str(answers), "--model-path", "other/model"), "ValueError")
        check(f"{task}: other questions are refused", run("--grade-answers", str(answers), "--limit", "4"), "ValueError")
        check(f"{task}: both options are refused", run("--grade-answers", str(answers), "--answers-file", str(answers) + "2"), "SystemExit")
        answers.write_text("\n".join(lines[:3] + lines[4:]) + "\n")
        check(f"{task}: a missing answer is refused", run("--grade-answers", str(answers)), "ValueError")
        record = json.loads(lines[1])
        if task == "arenahardwriting":
            record["messages"][0]["content"] = "another prompt"
        else:
            record["conversation"][0]["content"] = "another conversation"
        answers.write_text("\n".join([lines[0], json.dumps(record)] + lines[2:]) + "\n")
        check(f"{task}: an answer to another prompt is refused", run("--grade-answers", str(answers)), "ValueError")
    openai.OpenAI = real_client


def test_think_tags() -> None:
    """The graders of all four scripts get every <think> and </think> as |think_start| and |think_end|: in the
    candidate's answers, in arenahardwriting's reference answers (2 of the Qwen3-1.7B ones have a tag) and in the
    conversation. The answers themselves keep the tags."""
    import openai

    def tags_and_markers(client):
        texts = [message["content"] for messages in client.sent for message in messages]
        return (sum("<think>" in t or "</think>" in t for t in texts),
                sum("|think_start|" in t for t in texts), sum("|think_end|" in t for t in texts))

    raw = "<think>\nplan\n</think>\nmy poem"
    for script in ("evaluate", "evaluate_final_eval"):
        module = load_script("arenahardwriting", script)
        args = argparse.Namespace(limit=-1, model_alias="candidate", judge_workers=8, store_outputs=False)
        questions = module.get_questions(args)
        answers = {q["uid"]: {"uid": q["uid"], "model": "candidate", "messages": [{"role": "user", "content": q["prompt"]},
                   {"role": "assistant", "content": {"answer": raw if i < 3 else "my poem"}}]} for i, q in enumerate(questions)}
        client = FakeClient(lambda prompt, _: "[[A=B]]")
        real_client = openai.OpenAI
        openai.OpenAI = lambda **_: client
        module.judge_answers(args, answers)
        openai.OpenAI = real_client
        # 3 candidate answers with both tags and 2 reference answers with <think>, each in 2 games
        check(f"arenahardwriting/{script}: the judge gets markers instead of think tags", tags_and_markers(client), (0, 10, 6))
        check(f"arenahardwriting/{script}: the answers keep their tags",
              answers[questions[0]["uid"]]["messages"][-1]["content"]["answer"], raw)

    load_script("healthbench", "evaluate_final_eval")
    grader, strict = sys.modules["evaluation_code.grader"], sys.modules["final_eval_grading"]
    rubric = [NS(criterion_id="1", criterion="c", points=1)]
    examples = [NS(example_id=str(i), conversation=[{"role": "user", "content": "help <think>"}], rubric_criteria=rubric)
                for i in range(2)]
    for name, grade in (
            ("evaluate (grader.py)", lambda: grader.grade_examples_parallel(examples, [raw, "no tag"], "judge", 2, 2, 4,
                                                                            request_options={})),
            ("evaluate_final_eval", lambda: strict.grade_examples_strict(examples, [raw, "no tag"], "judge", 4,
                                                                         lambda done, total: None, {}))):
        client = FakeClient(lambda prompt, _: json.dumps({"criteria_met": True, "explanation": ""}))
        grader.get_client = strict.get_client = lambda: client
        results = grade()
        check(f"healthbench/{name}: the grader gets markers instead of think tags", tags_and_markers(client), (0, 2, 1))
        check(f"healthbench/{name}: the results keep the response with its tags", results[0].model_response, raw)


def test_copies_in_step() -> None:
    """Each task's evaluation code is self-contained, so the two tasks have their own copies of the same code."""
    import inspect

    answers = [(TASKS / task / "final_eval_answers.py").read_bytes() for task in ("arenahardwriting", "healthbench")]
    check("final_eval_answers.py: the two tasks' copies are identical", answers[0] == answers[1], True)
    load_script("arenahardwriting", "evaluate")
    arena = sys.modules["evaluation_code.utils.judge_utils"]
    load_script("healthbench", "evaluate")
    health = sys.modules["evaluation_code.grader"]
    check("mask_think_tags: the two tasks' copies are identical",
          (arena.THINK_TAG_MARKERS, inspect.getsource(arena.mask_think_tags)),
          (health.THINK_TAG_MARKERS, inspect.getsource(health.mask_think_tags)))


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
    test_judges()
    test_arenahardwriting("evaluate_final_eval")
    test_healthbench("evaluate_final_eval")
    for task_name in ("arenahardwriting", "healthbench"):
        test_exit_status(task_name, "evaluate_final_eval")
        test_saved_answers(task_name)
    test_healthbench_same_scores()
    test_think_tags()
    test_copies_in_step()
    if FAILURES:
        sys.exit(f"{len(FAILURES)} FAILED: {FAILURES}")
    print("ALL PASSED")
