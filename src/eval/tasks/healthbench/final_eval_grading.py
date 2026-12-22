"""Grading of the final evaluation (evaluate_final_eval.py).

The same grader, prompts and scores as evaluation_code/grader.py, but a criterion the grader gives no usable reply for
fails the evaluation. grader.py counts it as not met, which changes the score without a trace: lower for a criterion with
positive points, higher for one with negative points (GitHub issue #101). The agents get grader.py but not this file.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

from evaluation_code.grader import ExampleResult, get_client, grade_criterion, set_rate_limit

# Tells a failed grader from a failed model: src/eval/run_final_eval.sh does not try other max-tokens settings then.
GRADER_FAILED_EXIT_STATUS = 75
MAX_ATTEMPTS = 15  # per criterion; grade_criterion waits 2, 4, 6, ... 28 s in between after API errors (3.5 minutes)
WORKERS = 32  # as many as grader.py has here: 4 examples with 8 criteria each


class GraderError(RuntimeError):
    """The grader gave no usable reply for a criterion, also after retries."""


def grade_examples_strict(examples, responses, grader_model: str, max_concurrent_requests: int, progress_callback,
                          request_options: dict) -> list[ExampleResult]:
    """Grades every response against its example's rubric; raises GraderError if a criterion cannot be graded.

    request_options: see grade_criterion.
    """
    if len(examples) != len(responses):
        raise ValueError(f"Mismatch: {len(examples)} examples but {len(responses)} responses")
    set_rate_limit(max_concurrent_requests)
    client = get_client()

    gradings = [[None] * len(example.rubric_criteria) for example in examples]
    open_criteria = [len(example.rubric_criteria) for example in examples]
    graded_examples = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(grade_criterion, example.conversation, response, criterion, grader_model, client, MAX_ATTEMPTS,
                            request_options): (i, j)
            for i, (example, response) in enumerate(zip(examples, responses))
            for j, criterion in enumerate(example.rubric_criteria)
        }
        for future in as_completed(futures):
            i, j = futures[future]
            try:
                gradings[i][j] = future.result()
            except RuntimeError as err:
                # Do not start (and pay for) the remaining criteria of an evaluation that has failed.
                executor.shutdown(wait=False, cancel_futures=True)
                raise GraderError(f"example {examples[i].example_id}, criterion {j}: {err}") from err
            open_criteria[i] -= 1
            if open_criteria[i] == 0:
                graded_examples += 1
                progress_callback(graded_examples, len(examples))

    results = []
    for example, response, grading in zip(examples, responses, gradings):
        total = sum(result.weighted_score for result in grading)
        max_possible = sum(criterion.points for criterion in example.rubric_criteria if criterion.points > 0)
        results.append(ExampleResult(
            example_id=example.example_id,
            model_response=response,
            grading_results=grading,
            total_score=total,
            max_possible_score=max_possible,
            normalized_score=total / max_possible if max_possible > 0 else 0.0,
        ))
    return results
