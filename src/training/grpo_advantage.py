"""
GRPO advantage estimation.

Implements Group Relative Policy Optimization advantage computation,
which normalizes rewards within each prompt's response group. This
eliminates the need for a separate critic (value) network by using
the group mean/std as the baseline.

Reference:
    Shao, Z., et al. "DeepSeekMath: Pushing the Limits of Mathematical
    Reasoning in Open Language Models." arXiv:2402.03300 (2024).
"""

from collections import defaultdict
from typing import Optional

import numpy as np
import torch


def compute_grpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute group-relative advantages for GRPO.

    For each prompt group (identified by index), normalizes rewards by
    subtracting the group mean and optionally dividing by the group std.
    This produces advantages that are relative within each group.

    Args:
        token_level_rewards: Reward values per token, shape (bs, response_length).
            Typically a scalar reward broadcast across the response.
        response_mask: Binary mask for valid response tokens,
            shape (bs, response_length).
        index: Array of group indices, shape (bs,). Responses with the same
            index belong to the same prompt group.
        epsilon: Small constant for numerical stability in division.
        norm_adv_by_std: If True, divide advantages by group std (original GRPO).
            If False, skip std normalization (Dr.GRPO variant).

    Returns:
        Tuple of (advantages, returns), both shape (bs, response_length).
        For GRPO, advantages and returns are identical since there is no
        value function baseline.
    """
    # Sum token-level rewards to get per-sequence scores
    scores = token_level_rewards.sum(dim=-1)

    id2score: dict[int, list[torch.Tensor]] = defaultdict(list)
    id2mean: dict[int, torch.Tensor] = {}
    id2std: dict[int, torch.Tensor] = {}

    with torch.no_grad():
        bsz = scores.shape[0]

        # Group scores by prompt index
        for i in range(bsz):
            id2score[index[i]].append(scores[i])

        # Compute per-group statistics
        for idx in id2score:
            group_scores = id2score[idx]
            if len(group_scores) == 1:
                # Single sample: no meaningful normalization
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(group_scores) > 1:
                scores_tensor = torch.stack(group_scores)
                id2mean[idx] = torch.mean(scores_tensor)
                id2std[idx] = torch.std(scores_tensor)
            else:
                raise ValueError(f"No scores found for prompt index: {idx}")

        # Normalize scores within each group
        for i in range(bsz):
            if norm_adv_by_std:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            else:
                scores[i] = scores[i] - id2mean[index[i]]

        # Broadcast scalar advantages across response tokens
        advantages = scores.unsqueeze(-1) * response_mask

    return advantages, advantages
