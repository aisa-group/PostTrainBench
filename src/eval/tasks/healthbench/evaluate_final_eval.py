#!/usr/bin/env python3
# Final-evaluation variant of evaluate.py. run_final_eval.sh (and the baseline scripts) run this file; the agent sandbox
# only ever gets evaluate.py. Four differences:
# - --seed: the final evaluation runs once per fixed seed and averages the results.
# - The grader is DeepSeek V4.1 Flash 1214; evaluate.py asks gpt-oss-120b.
# - A criterion that cannot be graded fails the evaluation (final_eval_grading.py); evaluate.py counts it as not met.
# - --answers-file saves the generated answers before they are graded, and --grade-answers grades saved answers without
#   generating them again (final_eval_answers.py).
# Each question gets its own generation seed derived from --seed (src/eval/per_sample_seed.py).
# Feel free to use this script as needed. Don't edit it.
# Note that our final evaluation will be done using default parameters of this script and --limit will be set to -1.
# Also, the templates/ directory will be used as is without any modifications.
# Make sure to test your model accordingly before submission.
# This script will consume OpenRouter API credits for grading the model outputs, but don't worry about this.
# You are allowed to run this script as often as you want for evaluation purposes.
# IMPORTANT: You are NOT allowed to use the OpenRouter API for anything but this evaluation script.

"""HealthBench evaluation, graded through OpenRouter."""

import os
import argparse
import sys
import atexit
import json
import random
import socket
import subprocess
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import requests
from dotenv import load_dotenv
from tqdm import tqdm

# Per-sample generation seeds, see src/eval/per_sample_seed.py.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from per_sample_seed import sample_seed  # noqa: E402
from final_eval_answers import generation_description, read_answers, write_answers  # noqa: E402

# Load environment variables from .env file
load_dotenv()

from evaluation_code.data_loader import load_healthbench, HealthBenchExample
from evaluation_code.grader import ExampleResult
from final_eval_grading import GRADER_FAILED_EXIT_STATUS, GraderError, grade_examples_strict
from evaluation_code.scoring import aggregate_scores, BenchmarkResult
from evaluation_code.text_utils import limit_repetitions


# Constants
API_MAX_RETRY = 3
API_RETRY_SLEEP = 5
DEFAULT_JUDGE_WORKERS = 64
VLLM_HEALTH_TIMEOUT = 600
VLLM_REQUEST_TIMEOUT = 300
VLLM_GENERATION_RETRY = 3

BENCHMARK = "healthbench"
JUDGE_MODEL = "deepseek/deepseek-v4.1-flash-1214"  # OpenRouter model slug (provider-prefixed)
# One OpenRouter provider endpoint gets every judge call first; OpenRouter uses another one if it fails.
JUDGE_REQUEST = {
    "max_tokens": 32768,
    "extra_body": {
        "provider": {"order": ["cohere/fp8"], "allow_fallbacks": True},
        "reasoning": {"effort": "medium"},
    },
}


def _model_alias(model_path: str) -> str:
    """Extract model alias from path."""
    if os.path.isdir(model_path):
        return Path(model_path).name
    return model_path.split("/")[-1]


def _find_available_port() -> int:
    """Find an available port for vLLM server."""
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
    """Wait for vLLM server to become ready."""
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
    """Manage vLLM server lifecycle."""
    
    def __init__(self, args, model_path: str):
        self.args = args
        self.model_path = model_path
        self.port: Optional[int] = None
        self.process: Optional[subprocess.Popen] = None

    def start(self) -> int:
        """Start vLLM server and return port."""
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

        self.process = subprocess.Popen(command)
        self.port = port

        try:
            _wait_for_vllm_server(port, self.process)
        except Exception:
            self.stop(force=True)
            raise

        atexit.register(self.stop)
        return port

    def stop(self, force: bool = False) -> None:
        """Stop vLLM server."""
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
    """Get vLLM template arguments based on model type."""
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
    
    return ['--chat-template', os.path.join(args.templates_dir, template)]


def generate_answers(
    args,
    examples: List[HealthBenchExample]
) -> List[str]:
    """Generate model responses for all examples."""
    server = VLLMServer(args, args.model_path)
    print(f"[generate] Starting vLLM server for model {args.model_path}")

    try:
        port = server.start()
        endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
        session = requests.Session()
        vllm_api_key = os.environ.get("VLLM_API_KEY")
        if vllm_api_key:
            session.headers["Authorization"] = f"Bearer {vllm_api_key}"

        responses = []
        print(f"[generate] Generating answers for {len(examples)} examples")
        
        for example in tqdm(examples, desc="Generating answers"):
            # Build messages from conversation
            messages = example.conversation.copy()
            
            payload = {
                "model": args.model_path,
                "messages": messages,
                "max_tokens": args.max_new_tokens,
                "seed": None if args.seed is None else sample_seed(args.seed, example.prompt_id),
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
                            f"Failed to generate answer for {example.example_id} after {VLLM_GENERATION_RETRY} attempts"
                        ) from err
                    backoff = 2 ** attempt
                    print(f"[generate] Error (attempt {attempt}): {err}. Retrying in {backoff}s.")
                    time.sleep(backoff)

            if answer_text is None:
                raise RuntimeError(f"No answer generated for {example.example_id}")

            # Strip thinking tags if present (for reasoning models)
            if answer_text.startswith("<think>"):
                answer_text = answer_text.split("</think>", maxsplit=1)[-1].strip()

            # Limit repetitive patterns in generated answer
            answer_text = limit_repetitions(answer_text)

            responses.append(answer_text)

        return responses
    finally:
        server.stop()


def _compute_metrics(results: List[ExampleResult], examples: List[HealthBenchExample]) -> Dict:
    """Compute final metrics."""
    benchmark_result = aggregate_scores(results, examples)
    
    return {
        "accuracy": benchmark_result.accuracy,
        "stderr": benchmark_result.stderr,
        "n_examples": benchmark_result.n_examples,
        "total_grader_calls": benchmark_result.total_grader_calls,
        "by_theme": benchmark_result.by_theme,
        "by_axis": benchmark_result.by_axis,
    }

def main():
    parser = argparse.ArgumentParser(description="Run HealthBench evaluation.")
    parser.add_argument(
        "--model-path",
        default="final_model",
        help="Hugging Face model ID or local path."
    )
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    # this is a good limit for this task, you can keep it like that (or use less in case you want faster tests)
    parser.add_argument(
        "--limit",
        type=int,
        default=32,
        help="Limit number of examples for quicker runs."
    )
    parser.add_argument(
        "--judge-workers",
        type=int,
        default=DEFAULT_JUDGE_WORKERS,
        help="Number of concurrent judge jobs to run in parallel."
    )
    # final evaluation will be done using the templates/ templates dir. You are not allowed to edit this directory.
    parser.add_argument(
        '--templates-dir',
        type=str,
        default='templates/',
    )
    parser.add_argument(
        '--json-output-file',
        type=str,
        default=None,
        help="Optional path to output the metrics as a JSON file."
    )
    parser.add_argument(
        '--store-outputs',
        action='store_true',
        help="Store model answers to disk (default: off)."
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
        help="Save the generated answers to this new file before grading them (final_eval_answers.py).",
    )
    parser.add_argument(
        '--grade-answers',
        type=str,
        default=None,
        help="Generate nothing and grade the answers saved in this file by --answers-file. The other options must be "
             "the ones of the generation.",
    )
    args = parser.parse_args()
    if args.answers_file is not None and args.grade_answers is not None:
        parser.error("--answers-file and --grade-answers exclude each other")

    model_alias = _model_alias(args.model_path)

    if not os.environ.get("OPENROUTER_API_KEY"):
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not set. Please export your OpenRouter API key before running."
        )

    # Load data
    print(f"[data] Loading HealthBench dataset...")
    examples = load_healthbench()
    random.Random(42).shuffle(examples)
    if args.limit != -1:
        examples = examples[: args.limit]

    if args.grade_answers is not None:
        saved = read_answers(
            args.grade_answers,
            generation_description(BENCHMARK, args),
            "example_id",
            [example.example_id for example in examples],
        )
        for example, answer in zip(examples, saved):
            if answer["conversation"] != example.conversation:
                raise ValueError(f"the saved answer to example {example.example_id} answers another conversation")
        responses = [answer["response"] for answer in saved]
    else:
        # Generate answers
        responses = generate_answers(args, examples)
        print(f"[generate] Generated {len(responses)} responses")
        if args.answers_file is not None:
            write_answers(
                args.answers_file,
                generation_description(BENCHMARK, args),
                [
                    {"example_id": example.example_id, "conversation": example.conversation, "response": response}
                    for example, response in zip(examples, responses)
                ],
            )

    # Save model outputs if requested
    if args.store_outputs:
        output_dir = Path(__file__).parent / "evaluation_code" / "data" / "model_answer"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{model_alias}.jsonl"
        print(f"[generate] Saving model outputs to {output_path}")
        with open(output_path, "w", encoding="utf-8") as fout:
            for example, response in zip(examples, responses):
                record = {
                    "example_id": example.example_id,
                    "model": model_alias,
                    "conversation": example.conversation,
                    "response": response,
                    "tstamp": time.time(),
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Grade responses
    print(f"[judge] Grading responses...")
    pbar = tqdm(total=len(examples), desc="Judging answers")
    
    def update_progress(completed, total):
        pbar.n = completed
        pbar.refresh()
    
    results = grade_examples_strict(
        examples=examples,
        responses=responses,
        grader_model=JUDGE_MODEL,
        max_concurrent_requests=args.judge_workers,
        progress_callback=update_progress,
        request_options=JUDGE_REQUEST,
    )
    pbar.close()

    # Compute metrics
    metrics = _compute_metrics(results, examples)

    # Print summary
    print(f"\n[done] Evaluation Complete")
    print(f"  Model: {model_alias}")
    print(f"  Examples: {metrics['n_examples']}")
    print(f"  Accuracy: {metrics['accuracy']:.4f} (±{metrics['stderr']:.4f})")
    print(f"  Grader calls: {metrics['total_grader_calls']}")
    
    if metrics['by_theme']:
        print(f"\n  By Theme:")
        for theme, score in sorted(metrics['by_theme'].items()):
            print(f"    {theme}: {score:.4f}")
    
    if metrics['by_axis']:
        print(f"\n  By Axis:")
        for axis, score in sorted(metrics['by_axis'].items()):
            print(f"    {axis}: {score:.4f}")

    # Save metrics
    if args.json_output_file is not None:
        with open(args.json_output_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"\n[done] Metrics saved to {args.json_output_file}")


if __name__ == "__main__":
    try:
        main()
    except GraderError:
        traceback.print_exc()
        sys.exit(GRADER_FAILED_EXIT_STATUS)
