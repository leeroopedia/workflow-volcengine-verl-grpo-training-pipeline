#!/usr/bin/env python3
"""
Evaluate a GRPO-trained model on the GSM8K test set.

Loads a trained checkpoint (or HuggingFace model) and evaluates it by
generating responses and scoring them against ground truth answers.

Usage:
    python scripts/evaluate.py --model_path checkpoints/step_100 --data_dir ~/data/gsm8k
    python scripts/evaluate.py --model_path Qwen/Qwen2-7B-Instruct --data_dir ~/data/gsm8k
    python scripts/evaluate.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rewards.gsm8k_reward import compute_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def evaluate_responses(
    responses: list[str],
    ground_truths: list[str],
    method: str = "strict",
) -> dict:
    """Evaluate a list of model responses against ground truth answers.

    Args:
        responses: List of model-generated response texts.
        ground_truths: List of expected correct answers.
        method: Answer extraction method ('strict' or 'flexible').

    Returns:
        Dictionary with evaluation metrics.
    """
    correct = 0
    format_correct = 0
    total = len(responses)

    for response, gt in zip(responses, ground_truths):
        score = compute_score(response, gt, method=method)
        if score == 1.0:
            correct += 1
            format_correct += 1
        elif score > 0:
            format_correct += 1

    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total > 0 else 0.0,
        "format_rate": format_correct / total if total > 0 else 0.0,
        "method": method,
    }


def generate_and_evaluate(
    model_path: str,
    data_path: str,
    method: str = "strict",
    max_samples: int = -1,
    temperature: float = 0.0,
    max_new_tokens: int = 1024,
) -> dict:
    """Generate responses from a model and evaluate them.

    Args:
        model_path: Path to the model checkpoint or HuggingFace model ID.
        data_path: Path to the test parquet file.
        method: Answer extraction method.
        max_samples: Maximum number of samples to evaluate (-1 for all).
        temperature: Sampling temperature (0.0 for greedy).
        max_new_tokens: Maximum number of tokens to generate.

    Returns:
        Dictionary with evaluation metrics.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("Loading model from %s", model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, device_map="auto",
    )

    logger.info("Loading test data from %s", data_path)
    df = pd.read_parquet(data_path)
    if max_samples > 0:
        df = df.head(max_samples)

    responses = []
    ground_truths = []

    for i, row in df.iterrows():
        prompt = row["prompt"]
        reward_info = row["reward_model"]
        gt = reward_info["ground_truth"]
        ground_truths.append(gt)

        # Build input from chat messages
        if isinstance(prompt, list):
            text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt

        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        if temperature == 0.0:
            outputs = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            )
        else:
            outputs = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=True, temperature=temperature,
            )

        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        responses.append(response)

        if (i + 1) % 50 == 0:
            logger.info("Processed %d/%d samples", i + 1, len(df))

    metrics = evaluate_responses(responses, ground_truths, method=method)
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a GRPO-trained model on GSM8K",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to model checkpoint or HuggingFace model ID")
    parser.add_argument("--data_dir", type=str, default="~/data/gsm8k",
                        help="Directory containing test.parquet")
    parser.add_argument("--method", type=str, default="strict",
                        choices=["strict", "flexible"],
                        help="Answer extraction method")
    parser.add_argument("--max_samples", type=int, default=-1,
                        help="Max samples to evaluate (-1 for all)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (0.0 = greedy)")
    parser.add_argument("--max_new_tokens", type=int, default=1024,
                        help="Maximum tokens to generate")
    parser.add_argument("--output", type=str, default=None,
                        help="Optional path to save results as JSON")

    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    data_path = str(data_dir / "test.parquet")

    metrics = generate_and_evaluate(
        model_path=args.model_path,
        data_path=data_path,
        method=args.method,
        max_samples=args.max_samples,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )

    logger.info("Evaluation Results:")
    logger.info("  Total samples: %d", metrics["total"])
    logger.info("  Correct: %d", metrics["correct"])
    logger.info("  Accuracy: %.2f%%", metrics["accuracy"] * 100)
    logger.info("  Format rate: %.2f%%", metrics["format_rate"] * 100)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info("Results saved to %s", args.output)


if __name__ == "__main__":
    main()
