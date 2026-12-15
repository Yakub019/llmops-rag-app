import argparse
import os
import re
import time
from pathlib import Path

os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "900")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "3600")

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.dataset.dataset import EvaluationDataset
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)
from deepeval.models import OpenAIModel

from src.config.config import params_config

app_params = params_config.evaluation
dataset_params = params_config.evaluation_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRIC_DELAY_SECONDS = app_params.async_config.throttle_value
load_dotenv(PROJECT_ROOT / ".env")


class ThrottledGroqModel(OpenAIModel):
    def supports_structured_outputs(self):
        return False

    def supports_json_mode(self):
        return True

    def generate(self, *args, **kwargs):
        if args and isinstance(args[0], str):
            args = (
                args[0] + "\nKeep each reason field to at most 8 words.",
                *args[1:],
            )
        time.sleep(METRIC_DELAY_SECONDS)
        for attempt in range(5):
            try:
                return super().generate(*args, **kwargs)
            except Exception as error:
                if getattr(error, "status_code", None) != 429 or attempt == 4:
                    raise

                response = getattr(error, "response", None)
                headers = getattr(response, "headers", {}) or {}
                retry_after = headers.get("retry-after")
                if retry_after is not None:
                    try:
                        wait_seconds = float(str(retry_after).rstrip("s"))
                    except ValueError:
                        retry_after = None
                if retry_after is None:
                    match = re.search(
                        r"try again in (?:(\d+)m)?([0-9.]+)s", str(error)
                    )
                    if match:
                        minutes = int(match.group(1) or 0)
                        wait_seconds = minutes * 60 + float(match.group(2))
                    else:
                        wait_seconds = 2 ** (attempt + 1)

                if wait_seconds > 900:
                    raise
                print(
                    f"Groq rate limit hit; retrying in {wait_seconds:.0f}s "
                    f"(attempt {attempt + 2}/5).",
                    flush=True,
                )
                time.sleep(wait_seconds)


api_key = os.getenv("GROQ_API_KEY_D", "").strip()
if not api_key:
    raise RuntimeError("GROQ_API_KEY_D is missing from the environment or .env.")
if any(character.isspace() for character in api_key):
    raise RuntimeError(
        "GROQ_API_KEY_D contains whitespace. Re-save the GitHub Actions secret "
        "without spaces or line breaks."
    )

judge_model = ThrottledGroqModel(
    model=app_params.judge_llm,
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1",
    temperature=0,
    generation_kwargs={"max_tokens": 3072, "reasoning_effort": "low"},
)

recall = ContextualRecallMetric(
    model=judge_model, include_reason=True, async_mode=False
)
precision = ContextualPrecisionMetric(
    model=judge_model, include_reason=True, async_mode=False
)
answer_relevancy = AnswerRelevancyMetric(
    model=judge_model, include_reason=True, async_mode=False
)
faithfulness = FaithfulnessMetric(
    model=judge_model, include_reason=True, async_mode=False
)


def evaluate_app(batch_size=None, batch_number=None):
    if (batch_size is None) != (batch_number is None):
        raise ValueError("Provide both batch_size and batch_number, or neither.")
    if batch_size is not None and (batch_size < 1 or batch_number < 1):
        raise ValueError("batch_size and batch_number must be positive integers.")

    dataset_path = (
        PROJECT_ROOT
        / "data"
        / "evaluation"
        / "eval_dataset"
        / f"{dataset_params.evaluation_dataset_filename}.json"
    )
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")

    dataset = EvaluationDataset()
    dataset.add_test_cases_from_json_file(
        file_path=str(dataset_path),
        input_key_name="input",
        actual_output_key_name="actual_output",
        expected_output_key_name="expected_output",
        retrieval_context_key_name="retrieval_context",
    )
    if len(dataset.test_cases) != app_params.expected_test_cases:
        raise ValueError(
            f"Expected {app_params.expected_test_cases} evaluation cases, "
            f"but the dataset contains {len(dataset.test_cases)}. "
            "Restore the missing case's actual_output and retrieval_context first."
        )

    case_start = 0
    test_cases = dataset.test_cases
    if batch_size is not None:
        total_batches = (len(dataset.test_cases) + batch_size - 1) // batch_size
        if batch_number > total_batches:
            raise ValueError(
                f"batch_number must be between 1 and {total_batches} "
                f"for batch_size {batch_size}."
            )
        case_start = (batch_number - 1) * batch_size
        case_end = min(case_start + batch_size, len(dataset.test_cases))
        test_cases = dataset.test_cases[case_start:case_end]
        print(
            f"Evaluating cases {case_start + 1}-{case_end} "
            f"of {len(dataset.test_cases)} (batch {batch_number}/{total_batches}).",
            flush=True,
        )

    metrics = [
        recall,
        precision,
        answer_relevancy,
        faithfulness,
    ]

    deepeval_report_dir = PROJECT_ROOT / app_params.display_config.report_dir
    deepeval_report_dir.mkdir(parents=True, exist_ok=True)
    deepeval_results_dir = PROJECT_ROOT / app_params.display_config.results_dir
    deepeval_results_dir.mkdir(parents=True, exist_ok=True)

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(
            run_async=False,
            max_concurrent=app_params.async_config.max_concurrent,
        ),
        # DeepEval validates cached results against the exact test case and
        # metric configuration, so completed work can be reused after a
        # rate-limit interruption without reusing mismatched scores.
        cache_config=CacheConfig(write_cache=True, use_cache=True),
        display_config=DisplayConfig(
            print_results=True,
            results_folder=deepeval_results_dir.as_posix(),
            file_type="md",
            file_output_dir=deepeval_report_dir.as_posix(),
        ),
    )

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the RAG app, optionally processing one case batch."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Number of evaluation cases to run in this batch.",
    )
    parser.add_argument(
        "--batch-number",
        type=int,
        help="1-based batch number to run; requires --batch-size.",
    )
    args = parser.parse_args()
    if (args.batch_size is None) != (args.batch_number is None):
        parser.error("--batch-size and --batch-number must be provided together.")
    evaluate_app(batch_size=args.batch_size, batch_number=args.batch_number)
