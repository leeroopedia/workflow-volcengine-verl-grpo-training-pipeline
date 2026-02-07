"""
GSM8K reward scoring function for GRPO training.

Implements rule-based reward computation by extracting the numeric answer
from a model's generated response and comparing it to the ground truth.
This is the default reward function used in verl's GRPO examples.

Reference:
    Trung, Luong, et al. "Reft: Reasoning with Reinforced Fine-Tuning."
    ACL 2024.
"""

import re
from typing import Optional

_SOLUTION_CLIP_CHARS = 300


def extract_solution(solution_str: str, method: str = "strict") -> Optional[str]:
    """Extract the numeric answer from a model's generated solution.

    Supports two extraction methods:
      - strict: Requires the '#### <number>' format, testing both answer
                correctness and format compliance.
      - flexible: Finds the last numeric value in the response.

    Args:
        solution_str: The model's generated response text.
        method: Extraction method, either 'strict' or 'flexible'.

    Returns:
        Extracted answer string, or None if no answer is found.
    """
    if method not in ("strict", "flexible"):
        raise ValueError(f"method must be 'strict' or 'flexible', got '{method}'")

    # Optimization: only search the last portion of the response
    if len(solution_str) > _SOLUTION_CLIP_CHARS:
        solution_str = solution_str[-_SOLUTION_CLIP_CHARS:]

    if method == "strict":
        solutions = re.findall(r"#### (\-?[0-9\.\,]+)", solution_str)
        if len(solutions) == 0:
            return None
        final_answer = solutions[-1].replace(",", "").replace("$", "")
        return final_answer

    # flexible method
    answer = re.findall(r"(\-?[0-9\.\,]+)", solution_str)
    if len(answer) == 0:
        return None
    invalid_str = {"", "."}
    for final_answer in reversed(answer):
        if final_answer not in invalid_str:
            return final_answer
    return None


def compute_score(
    solution_str: str,
    ground_truth: str,
    method: str = "strict",
    format_score: float = 0.0,
    score: float = 1.0,
) -> float:
    """Compute the reward score for a GSM8K response.

    Extracts the answer from the model's response and compares it to the
    ground truth. Returns full score for correct answers, format_score for
    correctly formatted but wrong answers, and 0 for unparseable responses.

    Args:
        solution_str: The model's generated response text.
        ground_truth: The expected correct answer.
        method: Extraction method ('strict' or 'flexible').
        format_score: Partial score awarded for correct formatting but wrong answer.
        score: Full score awarded for a correct answer.

    Returns:
        Reward score as a float.
    """
    answer = extract_solution(solution_str=solution_str, method=method)
    if answer is None:
        return 0.0
    if answer == ground_truth:
        return score
    return format_score
