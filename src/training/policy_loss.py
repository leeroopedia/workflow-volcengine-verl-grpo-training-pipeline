"""
Policy loss computation for GRPO/PPO training.

Implements the clipped surrogate objective used in PPO-style policy
optimization, with dual-clip support for additional stability.
"""

import torch


def masked_mean(tensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute the mean of tensor elements where mask is nonzero.

    Args:
        tensor: Input tensor.
        mask: Binary mask tensor of the same shape.

    Returns:
        Scalar mean of masked elements.
    """
    masked_sum = (tensor * mask).sum()
    mask_count = mask.sum().clamp(min=1)
    return masked_sum / mask_count


def compute_policy_loss(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    cliprange: float = 0.2,
    cliprange_low: float = None,
    cliprange_high: float = None,
    clip_ratio_c: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the clipped policy loss for PPO/GRPO.

    Uses the standard PPO clipped surrogate objective with an optional
    dual-clip extension for negative advantages.

    Args:
        old_log_prob: Log-probs under the old policy, shape (bs, seq_len).
        log_prob: Log-probs under the current policy, shape (bs, seq_len).
        advantages: Advantage estimates, shape (bs, seq_len).
        response_mask: Binary mask for valid tokens, shape (bs, seq_len).
        cliprange: Standard PPO clip parameter epsilon.
        cliprange_low: Lower clip bound (defaults to cliprange).
        cliprange_high: Upper clip bound (defaults to cliprange).
        clip_ratio_c: Lower bound ratio for dual-clip PPO.

    Returns:
        Tuple of:
          - pg_loss: Scalar policy gradient loss.
          - pg_clipfrac: Fraction of tokens where clipping was active.
          - ppo_kl: Approximate KL divergence between old and new policies.
          - pg_clipfrac_lower: Fraction of tokens clipped by the lower bound.
    """
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange

    # Compute probability ratio
    negative_approx_kl = log_prob - old_log_prob
    negative_approx_kl = torch.clamp(negative_approx_kl, min=-20.0, max=20.0)
    ratio = torch.exp(negative_approx_kl)
    ppo_kl = masked_mean(-negative_approx_kl, response_mask)

    # Standard clipped objective
    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1 - cliprange_low, 1 + cliprange_high)

    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    pg_clipfrac = masked_mean(torch.gt(pg_losses2, pg_losses1).float(), response_mask)

    # Dual-clip: lower bound for negative advantages
    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = masked_mean(
        torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(),
        response_mask,
    )

    # Final loss: apply dual-clip only for negative advantages
    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    pg_loss = masked_mean(pg_losses, response_mask)

    return pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower
