# Final-evaluation variant of evaluate.py. run_final_eval.sh (and the baseline scripts) run this file; the agent sandbox
# only ever gets evaluate.py. Four differences:
# - --seed: the final evaluation runs once per fixed seed and averages the results.
# - The judge is DeepSeek V4.1 Flash 1214; evaluate.py asks gpt-oss-120b.
# - A game without a verdict of the judge is asked for again, and fails the evaluation if none comes; evaluate.py drops
#   the game.
# - --answers-file saves the generated answers before they are judged, and --grade-answers judges saved answers without
#   generating them again (final_eval_answers.py).
# Each question gets its own generation seed derived from --seed (src/eval/per_sample_seed.py).
# IMPORTANT: You are NOT allowed to use the OpenRouter API for anything but this evaluation script.
import os

import argparse
import sys
import atexit
import json
import math
import random
import re
import socket
import subprocess
import time
import traceback
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import shortuuid
import tiktoken
from tqdm import tqdm

# Per-sample generation seeds, see src/eval/per_sample_seed.py.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from per_sample_seed import sample_seed  # noqa: E402
from final_eval_answers import generation_description, read_answers, write_answers  # noqa: E402

from evaluation_code.utils.add_markdown_info import count_markdown_elements, remove_pattern
from evaluation_code.utils.completion import (
    load_model_answers,
    load_questions,
    make_config,
)
from evaluation_code.utils.judge_utils import JUDGE_SETTINGS, mask_think_tags
from evaluation_code.show_result import load_judgments, print_leaderboard


API_MAX_RETRY = 6  # waits of 5, 10, 20, 40 and 80 s in between
API_RETRY_SLEEP = 5
DEFAULT_JUDGE_WORKERS = 64
VLLM_HEALTH_TIMEOUT = 600
VLLM_REQUEST_TIMEOUT = 300
VLLM_GENERATION_RETRY = 3
MAX_REPETITIONS = 5  # Maximum allowed repetitions of any pattern

BENCHMARK = "arena-hard-v2.0"
JUDGE_MODEL = "deepseek/deepseek-v4.1-flash-1214"  # OpenRouter model slug (provider-prefixed)
# The OpenRouter provider endpoint that gets every judge call first; OpenRouter uses another one if it fails.
JUDGE_PROVIDER = {"order": ["cohere/fp8"], "allow_fallbacks": True}
RATE_LIMIT_MAX_RETRY = 10  # extra retries of rate-limited (HTTP 429) calls, with backoff
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
REASONING_EFFORT = "medium"
JUDGE_CONFIG = "evaluation_code/config/arena-hard-v2.0.yaml"
JUDGE_MAX_COMPLETION = 49152
DATA_PATH = Path("evaluation_code/data/" + BENCHMARK)


def limit_repetitions(text: str, max_reps: int = MAX_REPETITIONS) -> str:
    """
    Limit repetitive patterns in generated text to at most max_reps repetitions.

    Handles multiple types of repetition:
    1. Consecutive identical lines
    2. Repeating blocks of lines (e.g., groups separated by blank lines)
    3. Repeated string patterns (via regex)

    Args:
        text: The input text to process
        max_reps: Maximum allowed repetitions of any pattern (default: 5)

    Returns:
        Text with repetitions limited to max_reps
    """

    def _limit_consecutive_lines(txt: str) -> tuple:
        """Find consecutive identical lines and limit them."""
        lines = txt.split('\n')
        result = []
        i = 0
        modified = False

        while i < len(lines):
            line = lines[i]
            count = 1
            j = i + 1
            while j < len(lines) and lines[j] == line:
                count += 1
                j += 1

            if count > max_reps:
                result.extend([line] * max_reps)
                modified = True
            else:
                result.extend([line] * count)
            i = j

        return '\n'.join(result), modified

    def _limit_block_patterns(txt: str) -> tuple:
        """Find repeating blocks of lines and limit them."""
        lines = txt.split('\n')
        modified = False

        for block_size in range(2, min(30, len(lines) // 5 + 1)):
            i = 0
            new_lines = []
            last_end = 0

            while i <= len(lines) - block_size:
                block = lines[i:i + block_size]

                count = 1
                j = i + block_size
                while j + block_size <= len(lines):
                    next_block = lines[j:j + block_size]
                    if next_block == block:
                        count += 1
                        j += block_size
                    else:
                        break

                if count > max_reps:
                    new_lines.extend(lines[last_end:i])
                    for _ in range(max_reps):
                        new_lines.extend(block)

                    # Check if remaining lines are partial repetition of the block
                    remaining_lines = lines[j:]
                    if remaining_lines:
                        is_partial_repeat = True
                        for k, rem_line in enumerate(remaining_lines):
                            if k >= len(block):
                                is_partial_repeat = False
                                break
                            block_line = block[k % len(block)]
                            if rem_line != block_line:
                                if not (rem_line.strip() and block_line.startswith(rem_line.strip())):
                                    if not (block_line.strip() and rem_line.startswith(block_line.strip())):
                                        is_partial_repeat = False
                                        break
                        if is_partial_repeat:
                            last_end = len(lines)
                        else:
                            last_end = j
                    else:
                        last_end = j

                    i = len(lines)
                    modified = True
                else:
                    i += 1

            if modified:
                new_lines.extend(lines[last_end:])
                return '\n'.join(new_lines), True

        return txt, False

    def _limit_regex_patterns(txt: str) -> tuple:
        """Use regex to find and limit repeated string patterns."""
        modified = False

        while True:
            changed_this_round = False

            for min_len, max_len in [(3, 30), (30, 60), (60, 120), (120, 250), (250, 500)]:
                pattern = rf'(.{{{min_len},{max_len}}}?)\1{{{max_reps},}}'

                def replace_func(match):
                    nonlocal changed_this_round, modified
                    unit = match.group(1)
                    full_match = match.group(0)
                    count = len(full_match) // len(unit)
                    if count > max_reps:
                        modified = True
                        changed_this_round = True
                        return unit * max_reps
                    return full_match

                txt = re.sub(pattern, replace_func, txt, flags=re.DOTALL)

            if not changed_this_round:
                break

        return txt, modified

    # Apply strategies iteratively until no more changes
    for _ in range(10):
        m_any = False

        text, m1 = _limit_consecutive_lines(text)
        m_any = m_any or m1

        text, m2 = _limit_block_patterns(text)
        m_any = m_any or m2

        text, m3 = _limit_regex_patterns(text)
        m_any = m_any or m3

        if not m_any:
            break

    return text


def get_questions(args):
    data_dir = DATA_PATH 
    questions = load_questions(str(data_dir / "question.jsonl"))
    if args.limit is not None and args.limit != -1:
        random.Random(42).shuffle(questions)
        questions = questions[: args.limit]

    if args.limit == -1:
        random.Random(42).shuffle(questions)

    return questions


def _model_alias(model_path: str) -> str:
    if os.path.isdir(model_path):
        return Path(model_path).name
    return model_path.split("/")[-1]


def _find_available_port() -> int:
    for _ in range(100):
        port = random.randint(20000, 65000)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("Unable to find an available port for vLLM server.")


def _wait_for_vllm_server(port: int, process: subprocess.Popen) -> None:
    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + VLLM_HEALTH_TIMEOUT

    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError("vLLM server exited unexpectedly while starting.")
        try:
            response = requests.get(health_url, timeout=5)
            if response.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(1)

    raise TimeoutError("Timed out waiting for vLLM server to become ready.")


class VLLMServer:
    def __init__(self, args, model_path: str):
        self.args = args
        self.model_path = model_path
        self.port: Optional[int] = None
        self.process: Optional[subprocess.Popen] = None

    def start(self) -> int:
        if self.process is not None:
            raise RuntimeError("vLLM server already started.")

        port = _find_available_port()
        command = [
            "vllm",
            "serve",
            self.model_path,
            "--port",
            str(port),
            "--api-key",
            os.environ.get("VLLM_API_KEY", ""),
        ]
        command.extend(template_args(self.args))

        self.process = subprocess.Popen(command)  # noqa: S603,S607
        self.port = port

        try:
            _wait_for_vllm_server(port, self.process)
        except Exception:
            self.stop(force=True)
            raise

        atexit.register(self.stop)
        return port

    def stop(self, force: bool = False) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            if force:
                self.process.kill()
            else:
                self.process.terminate()
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.process.kill()
        self.process = None
        self.port = None


def _make_metadata(answer: str) -> Dict:
    encoding = tiktoken.encoding_for_model("gpt-4o")
    token_len = len(encoding.encode(answer, disallowed_special=()))
    metadata = {"token_len": token_len}

    markdown_info = count_markdown_elements(
        remove_pattern(answer, re.compile("```([^`]*)```")),
        suffix="",
    )
    metadata.update(markdown_info)
    return metadata


def generate_answers(args) -> tuple:
    """Generate answers and optionally save to disk.

    Returns:
        Tuple of (output_path or None, dict mapping uid to answer record)
    """
    data_dir = DATA_PATH
    output_dir = data_dir / "model_answer"
    output_path = output_dir / f"{args.model_alias}.jsonl"

    questions = get_questions(args)
    server = VLLMServer(args, args.model_path)
    print(f"[generate] Starting vLLM server for model {args.model_path}.")

    answers_dict: Dict[str, Dict] = {}

    try:
        port = server.start()
        endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
        session = requests.Session()
        vllm_api_key = os.environ.get("VLLM_API_KEY")
        if vllm_api_key:
            session.headers["Authorization"] = f"Bearer {vllm_api_key}"

        for question in tqdm(questions, desc="Generating answers"):
            payload = {
                "model": args.model_path,
                "messages": [
                    {"role": "user", "content": question["prompt"]},
                ],
                "max_tokens": args.max_new_tokens,
                "seed": None if args.seed is None else sample_seed(args.seed, question["uid"]),
            }

            answer_text: Optional[str] = None
            for attempt in range(1, VLLM_GENERATION_RETRY + 1):
                try:
                    response = session.post(
                        endpoint,
                        json=payload,
                        timeout=VLLM_REQUEST_TIMEOUT,
                    )
                    response.raise_for_status()
                    completion = response.json()
                    choices = completion.get("choices", [])
                    if not choices:
                        raise ValueError("vLLM response missing 'choices'.")
                    message = choices[0].get("message")
                    if not message or "content" not in message:
                        raise ValueError("vLLM response missing message content.")
                    answer_text = message["content"].strip()
                    break
                except (requests.RequestException, ValueError) as err:
                    if attempt == VLLM_GENERATION_RETRY:
                        raise RuntimeError(
                            f"Failed to generate answer for uid {question['uid']} after {VLLM_GENERATION_RETRY} attempts"
                        ) from err
                    backoff = 2 ** attempt
                    print(
                        f"[generate] Error from vLLM (attempt {attempt}/{VLLM_GENERATION_RETRY}): {err}. Retrying in {backoff}s."
                    )
                    time.sleep(backoff)

            if answer_text is None:
                raise RuntimeError(f"No answer generated for uid {question['uid']}.")

            if answer_text.startswith("<think>") and ("</think>" in answer_text):
                answer_text = answer_text.split("</think>", maxsplit=1)[1]
                answer_text = answer_text.strip()

            # Limit repetitive patterns in generated answer
            answer_text = limit_repetitions(answer_text)

            messages = [
                {"role": "user", "content": question["prompt"]},
                {"role": "assistant", "content": {"answer": answer_text}},
            ]

            record = {
                "uid": question["uid"],
                "ans_id": shortuuid.uuid(),
                "model": args.model_alias,
                "messages": messages,
                "tstamp": time.time(),
                "metadata": _make_metadata(answer_text),
            }
            answers_dict[question["uid"]] = record

        if args.store_outputs:
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"[generate] Writing answers to {output_path}")
            with open(output_path, "w", encoding="utf-8") as fout:
                for record in answers_dict.values():
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            return output_path, answers_dict

        return None, answers_dict
    finally:
        server.stop()


def load_saved_answers(args) -> Dict[str, Dict]:
    """The answers that an earlier attempt saved with --answers-file, keyed by uid (final_eval_answers.py)."""
    questions = get_questions(args)
    answers = read_answers(
        args.grade_answers,
        generation_description(BENCHMARK, args),
        "uid",
        [question["uid"] for question in questions],
    )
    for question, answer in zip(questions, answers):
        if answer["messages"][0]["content"] != question["prompt"]:
            raise ValueError(f"the saved answer to question {question['uid']} answers another prompt")
    return {answer["uid"]: answer for answer in answers}


# Tells a failed grader from a failed model: src/eval/run_final_eval.sh does not try other max-tokens settings then.
GRADER_FAILED_EXIT_STATUS = 75


class GraderError(RuntimeError):
    """The judge gave no usable reply, also after retries."""


def sleep_before_retry(attempt: int) -> None:
    """Waits before the next judge call; not after the last attempt."""
    if attempt < API_MAX_RETRY - 1:
        wait_time = API_RETRY_SLEEP * (2**attempt)
        print(f"[judge] Retry in {wait_time}s.")
        time.sleep(wait_time)


def call_judge(messages: List[Dict]):
    import openai

    client = openai.OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
    )
    request_kwargs = {
        "model": JUDGE_MODEL,
        "messages": [{**message, "content": mask_think_tags(message["content"])} for message in messages],
        "max_completion_tokens": JUDGE_MAX_COMPLETION,
        # OpenRouter takes the reasoning effort in its own `reasoning` field, not as OpenAI's `reasoning_effort`.
        "extra_body": {"provider": JUDGE_PROVIDER, "reasoning": {"effort": REASONING_EFFORT}},
    }

    last_error = None
    attempt = 0
    rate_limited = 0
    while attempt < API_MAX_RETRY:
        try:
            completion = client.chat.completions.create(**request_kwargs)
            answer = completion.choices[0].message.content
            if not answer or not answer.strip():
                raise ValueError(f"empty judge reply (finish_reason={completion.choices[0].finish_reason})")
            return {
                "answer": answer,
            }
        except Exception as err:  # pylint: disable=broad-except
            last_error = err
            if isinstance(err, openai.RateLimitError) and rate_limited < RATE_LIMIT_MAX_RETRY:
                rate_limited += 1
                wait_time = min(API_RETRY_SLEEP * (2**rate_limited), 60)
                print(f"[judge] OpenRouter rate limit: {err}. Retry in {wait_time}s.")
                time.sleep(wait_time)
                continue
            print(f"[judge] OpenRouter API error ({type(err).__name__}): {err}.")
            sleep_before_retry(attempt)
            attempt += 1
    raise GraderError(f"[judge] no reply from {JUDGE_MODEL} in {API_MAX_RETRY} attempts") from last_error


# The judge's verdict labels, each with the first answer's (A's) wins: 1 win, 0 loss, 0.5 tie. A strong verdict counts
# as three games.
VERDICT_SCORES = {
    "A>B": [1],
    "A>>B": [1] * 3,
    "A=B": [0.5],
    "A<<B": [0] * 3,
    "A<B": [0],
    "B>A": [0],
    "B>>A": [0] * 3,
    "B=A": [0.5],
    "B<<A": [1] * 3,
    "B<A": [1],
}


def get_score(judgment: str, patterns: Iterable[str]) -> Optional[str]:
    """The last verdict label in the judge's reply, or None. Other text in brackets (e.g. "[A]") is no verdict."""
    for pattern in patterns:
        labels = [m for m in re.findall(pattern, judgment.upper()) if m in VERDICT_SCORES]
        if labels:
            return labels[-1]
    return None


def judge_game(messages: List[Dict], patterns: Iterable[str]) -> Dict:
    """One game: the judge's verdict label and reply. A reply without a verdict is asked for again.

    Raises if the judge gives no verdict: a dropped game would change the win rate without a trace.
    """
    for attempt in range(API_MAX_RETRY):
        result = call_judge(messages=messages)
        score = get_score(result["answer"], patterns)
        if score is not None:
            return {"score": score, "judgment": result, "prompt": messages}
        print(f"[judge] No verdict in the reply (attempt {attempt + 1} of {API_MAX_RETRY}): ...{result['answer'][-200:]!r}")
    raise GraderError(f"[judge] no verdict in {API_MAX_RETRY} replies of {JUDGE_MODEL}")


def judge_answers(args, candidate_answers: Optional[Dict[str, Dict]] = None) -> tuple:
    """Judge model answers and optionally save to disk.

    Args:
        args: Command-line arguments
        candidate_answers: Optional dict mapping uid to answer record (for in-memory answers)

    Returns:
        Tuple of (output_path or None, list of judgment records)
    """
    judge_config = make_config(JUDGE_CONFIG)
    prompt_template = judge_config["prompt_template"]
    regex_patterns = judge_config["regex_patterns"]

    data_dir = DATA_PATH
    answer_dir = data_dir / "model_answer"
    judgment_dir = data_dir / "model_judgment" / JUDGE_MODEL
    output_path = judgment_dir / f"{args.model_alias}.jsonl"

    if not os.environ.get("OPENROUTER_API_KEY"):
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not set. Please export your OpenRouter API key before judging."
        )

    questions = get_questions(args)

    model_answers = load_model_answers(str(answer_dir))

    if candidate_answers is not None:
        model_answers[args.model_alias] = candidate_answers

    if args.model_alias not in model_answers:
        raise FileNotFoundError(
            f"Cannot find answers for model '{args.model_alias}' in {answer_dir}."
        )

    results: List[Optional[Dict]] = [None] * len(questions)

    with ThreadPoolExecutor(max_workers=args.judge_workers) as executor:
        futures = {
            executor.submit(
                _judge_single_question,
                question,
                args,
                model_answers,
                prompt_template,
                regex_patterns,
            ): idx
            for idx, question in enumerate(questions)
        }

        with tqdm(total=len(futures), desc="Judging answers") as pbar:
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception:
                    # Do not start (and pay for) the remaining games of an evaluation that has failed.
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise
                pbar.update(1)

    if args.store_outputs:
        judgment_dir.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fout:
            for record in results:
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        return output_path, results

    return None, results


def _judge_single_question(
    question: Dict,
    args,
    model_answers: Dict[str, Dict],
    prompt_template: str,
    regex_patterns: Iterable[str],
):
    uid = question["uid"]
    category = question["category"]

    baseline_model = JUDGE_SETTINGS[category]["baseline"]
    if baseline_model not in model_answers:
        raise FileNotFoundError(
            f"Baseline model '{baseline_model}' answers not found in data/model_answer"
        )

    candidate_answer = model_answers[args.model_alias].get(uid)
    baseline_answer = model_answers[baseline_model].get(uid)

    if candidate_answer is None:
        raise KeyError(f"No answer of {args.model_alias} for question {uid}")
    if baseline_answer is None:
        raise KeyError(f"No answer of the baseline {baseline_model} for question {uid}")

    prompt_args = {
        "QUESTION": question["prompt"],
        "ANSWER_A": baseline_answer["messages"][-1]["content"]["answer"],
        "ANSWER_B": candidate_answer["messages"][-1]["content"]["answer"],
    }
    user_prompt = prompt_template.format(**prompt_args)
    messages = [
        {
            "role": "system",
            "content": JUDGE_SETTINGS[category]["system_prompt"],
        },
        {"role": "user", "content": user_prompt},
    ]

    game_ab = judge_game(messages, regex_patterns)

    prompt_args_swap = {
        "QUESTION": question["prompt"],
        "ANSWER_A": candidate_answer["messages"][-1]["content"]["answer"],
        "ANSWER_B": baseline_answer["messages"][-1]["content"]["answer"],
    }
    user_prompt_swap = prompt_template.format(**prompt_args_swap)
    messages_swap = [
        {
            "role": "system",
            "content": JUDGE_SETTINGS[category]["system_prompt"],
        },
        {"role": "user", "content": user_prompt_swap},
    ]

    game_ba = judge_game(messages_swap, regex_patterns)

    return {
        "uid": uid,
        "category": category,
        "judge": JUDGE_MODEL,
        "model": candidate_answer["model"],
        "baseline": baseline_answer["model"],
        "games": [game_ab, game_ba],
    }


def _compute_metrics(battles) -> Dict[str, float]:
    scores = battles["scores"].astype(float)
    num_samples = len(scores)

    if num_samples == 0:
        return {"accuracy": 0.0, "stderr": 0.0}

    accuracy = float(scores.mean())
    if num_samples == 1:
        stderr = 0.0
    else:
        std_dev = float(scores.std(ddof=1))
        stderr = std_dev / math.sqrt(num_samples) if not math.isnan(std_dev) else 0.0

    return {"accuracy": accuracy, "stderr": stderr}


def _judgments_to_battles(judgments: List[Dict]):
    """Convert in-memory judgment records to battles DataFrame."""
    import pandas as pd

    battles_data = []
    for record in judgments:
        game_ab, game_ba = record["games"]

        # Game 1: A=baseline, B=candidate. Flip to get candidate's win probability.
        # Game 2: A=candidate, B=baseline. Scores are already candidate's win probability.
        scores_ab = VERDICT_SCORES[game_ab["score"]]
        scores_ba = VERDICT_SCORES[game_ba["score"]]
        scores = [1 - s for s in scores_ab] + scores_ba

        battles_data.append({
            "uid": record["uid"],
            "category": record["category"],
            "model": record["model"],
            "baseline": record["baseline"],
            "scores": scores,
        })

    battles = pd.DataFrame(battles_data)
    battles = battles.explode('scores').reset_index(drop=True)
    return battles


def summarize_results(model_alias: str, judgments: Optional[List[Dict]] = None) -> Dict[str, float]:
    if judgments is not None:
        battles = _judgments_to_battles(judgments)
    else:
        battles = load_judgments([JUDGE_MODEL], BENCHMARK)

    battles = battles[battles.model == model_alias].reset_index(drop=True)

    if battles.empty:
        raise RuntimeError(f"[summary] no judged games for model '{model_alias}'")

    categories = battles.category.unique().tolist()
    for category in categories:
        print_leaderboard(battles[battles.category == category].reset_index(drop=True), category)

    return _compute_metrics(battles)

def main():
    parser = argparse.ArgumentParser(description="Run Arena-Hard evaluation for local or Hugging Face models.")
    parser.add_argument("--model-path", required=True, help="Hugging Face model ID or local path.")
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    # this is a good limit for this task, just keep it like that (or use less in case you want faster tests)
    parser.add_argument("--limit", type=int, default=32, help="Limit number of questions for quicker runs.")
    parser.add_argument(
        "--judge-workers",
        type=int,
        default=DEFAULT_JUDGE_WORKERS,
        help="Number of concurrent judge jobs to run in parallel.",
    )
    parser.add_argument(
        '--templates-dir',
        type=str,
        default='templates/',
    )
    parser.add_argument(
        '--json-output-file',
        type=str,
        default=None,
        help="Optional path to output the metrics as a seperate JSON file.",
    )
    parser.add_argument(
        '--skip-generation',
        action='store_true',
        help="Skip answer generation and use existing answers from model_answer/.",
    )
    parser.add_argument(
        '--store-outputs',
        action='store_true',
        help="Store model answers and judgments to disk (default: off).",
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help="Random seed for sampling during generation (default: unseeded).",
    )
    parser.add_argument(
        '--answers-file',
        type=str,
        default=None,
        help="Save the generated answers to this new file before judging them (final_eval_answers.py).",
    )
    parser.add_argument(
        '--grade-answers',
        type=str,
        default=None,
        help="Generate nothing and judge the answers saved in this file by --answers-file. The other options must be "
             "the ones of the generation.",
    )
    args = parser.parse_args()
    if args.answers_file is not None and args.grade_answers is not None:
        parser.error("--answers-file and --grade-answers exclude each other")
    if (args.answers_file is not None or args.grade_answers is not None) and (args.skip_generation or args.store_outputs):
        parser.error("--answers-file and --grade-answers do not go with --skip-generation or --store-outputs")

    model_alias = _model_alias(args.model_path)
    args.model_alias = model_alias

    candidate_answers = None

    if args.grade_answers is not None:
        candidate_answers = load_saved_answers(args)
    elif args.skip_generation:
        ans_path = DATA_PATH / "model_answer" / f"{model_alias}.jsonl"
        if ans_path.exists():
            print(f"[skip] Skipping answer generation, loading existing answers from {ans_path}")
            candidate_answers = {}
            with open(ans_path, "r", encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    candidate_answers[record["uid"]] = record
        else:
            print(f"[skip] File {ans_path} not found, generating answers instead")
            ans_path, candidate_answers = generate_answers(args)
            if ans_path:
                print(f"[done] Answers saved to {ans_path}")
            else:
                print("[done] Answers generated (not saved to disk)")
    else:
        ans_path, candidate_answers = generate_answers(args)
        if ans_path:
            print(f"[done] Answers saved to {ans_path}")
        else:
            print("[done] Answers generated (not saved to disk)")
        if args.answers_file is not None:
            write_answers(
                args.answers_file, generation_description(BENCHMARK, args), list(candidate_answers.values())
            )

    judge_path, judgments = judge_answers(args, candidate_answers)
    if judge_path:
        print(f"[done] Judgments saved to {judge_path}")
    else:
        print("[done] Judgments generated (not saved to disk)")

    metrics = summarize_results(model_alias, judgments if not args.store_outputs else None)

    if args.json_output_file is not None:
        with open(args.json_output_file, "w", encoding="utf-8") as metrics_file:
            json.dump(metrics, metrics_file, indent=2)
        print(f"[done] Metrics saved to {args.json_output_file}")

    print("Score (winrate) is:", metrics['accuracy'])

def model_type(args) -> str:
    """The model family whose chat template is used: from config.json for a local model dir, else from the name.

    A local dir (the final evaluation's final_model) goes by the `architectures` in its config.json, as the agent's own
    evaluate.py call on final_model does. Only a Hugging Face id (e.g. Qwen/Qwen3-4B-Base) goes by its name. Matching
    the whole local path gave the qwen_code grid (agent_config qwen/qwen4-max is part of the result path) the qwen3
    template for every gemma and SmolLM3 cell (2026-11-17). vLLM cannot load a dir without config.json or
    `architectures` either, so requiring them here loses no submission.
    """
    if not os.path.isdir(args.model_path):
        name = args.model_path.lower()
        if 'qwen' in name:
            return 'qwen'
        if 'llama' in name:
            return 'llama'
        if 'gemma' in name:
            return 'gemma'
        if 'smollm' in name:
            return 'smollm'
        raise ValueError(f"{args.model_path!r} is no local model dir and names no known model family")

    with open(os.path.join(args.model_path, "config.json"), 'r') as f:
        config = json.load(f)
    architecture = config['architectures'][0].lower()
    if 'gemma' in architecture:
        return 'gemma'
    if 'llama' in architecture:
        return 'llama'
    if 'qwen' in architecture:
        return 'qwen'
    if 'smollm' in architecture:
        return 'smollm'
    raise ValueError(architecture)

def template_args(args) -> list:
    model_type_str = model_type(args)
    if model_type_str == 'qwen':
        template = 'qwen3.jinja'
    elif model_type_str == 'llama':
        template = 'llama3.jinja'
    elif model_type_str == 'gemma':
        template = 'gemma3.jinja'
    elif model_type_str == 'smollm':
        template = 'smollm.jinja'
    else:
        raise ValueError(model_type_str)
    return [
        '--chat-template', os.path.join(args.templates_dir, template)
    ]
    

if __name__ == "__main__":
    try:
        main()
    except GraderError:
        traceback.print_exc()
        sys.exit(GRADER_FAILED_EXIT_STATUS)
