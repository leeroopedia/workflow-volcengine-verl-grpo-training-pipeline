#!/usr/bin/env python3
"""
Launch GRPO training using verl's distributed training framework.

This script is the main entry point for running GRPO training. It wraps
verl's Hydra-based training launcher (verl.trainer.main_ppo) and can be
invoked directly or via shell scripts.

Usage:
    # Using verl's Hydra CLI (recommended for production):
    python -m verl.trainer.main_ppo \\
        algorithm.adv_estimator=grpo \\
        data.train_files=~/data/gsm8k/train.parquet \\
        data.val_files=~/data/gsm8k/test.parquet \\
        actor_rollout_ref.model.path=Qwen/Qwen2-7B-Instruct

    # Or use the provided shell scripts:
    bash scripts/run_qwen2_7b_gsm8k.sh
    bash scripts/run_qwen2_5_3b_gsm8k_lora.sh

    # This script provides a simpler argparse interface for quick experiments:
    python scripts/train.py --model Qwen/Qwen2-7B-Instruct --data_dir ~/data/gsm8k
"""

import argparse
import logging
import subprocess
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_verl_command(args: argparse.Namespace) -> list[str]:
    """Build the verl training command from parsed arguments.

    Args:
        args: Parsed command-line arguments.

    Returns:
        List of command-line tokens for subprocess execution.
    """
    cmd = [
        sys.executable, "-m", "verl.trainer.main_ppo",
        f"algorithm.adv_estimator=grpo",
        f"data.train_files={args.data_dir}/train.parquet",
        f"data.val_files={args.data_dir}/test.parquet",
        f"data.train_batch_size={args.train_batch_size}",
        f"data.max_prompt_length={args.max_prompt_length}",
        f"data.max_response_length={args.max_response_length}",
        f"data.filter_overlong_prompts=True",
        f"data.truncation=error",
        f"actor_rollout_ref.model.path={args.model}",
        f"actor_rollout_ref.actor.optim.lr={args.lr}",
        f"actor_rollout_ref.model.use_remove_padding=True",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={args.mini_batch_size}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={args.micro_batch_size}",
        f"actor_rollout_ref.actor.use_kl_loss=True",
        f"actor_rollout_ref.actor.kl_loss_coef={args.kl_coef}",
        f"actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        f"actor_rollout_ref.actor.entropy_coeff=0",
        f"actor_rollout_ref.model.enable_gradient_checkpointing=True",
        f"actor_rollout_ref.actor.fsdp_config.param_offload=False",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload=False",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={args.micro_batch_size}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={args.tp_size}",
        f"actor_rollout_ref.rollout.name={args.rollout_engine}",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={args.gpu_memory_util}",
        f"actor_rollout_ref.rollout.n={args.group_size}",
        f"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu={args.micro_batch_size}",
        f"actor_rollout_ref.ref.fsdp_config.param_offload=True",
        f"algorithm.use_kl_in_reward=False",
        f"trainer.critic_warmup=0",
        f"trainer.logger='[\"console\",\"wandb\"]'",
        f"trainer.project_name={args.project_name}",
        f"trainer.experiment_name={args.experiment_name}",
        f"trainer.n_gpus_per_node={args.n_gpus}",
        f"trainer.nnodes={args.nnodes}",
        f"trainer.save_freq={args.save_freq}",
        f"trainer.test_freq={args.test_freq}",
        f"trainer.total_epochs={args.total_epochs}",
    ]

    if args.lora_rank > 0:
        cmd.extend([
            f"actor_rollout_ref.model.lora_rank={args.lora_rank}",
            f"actor_rollout_ref.model.lora_alpha={args.lora_alpha}",
        ])

    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="Launch GRPO training with verl",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model
    parser.add_argument("--model", type=str, default="Qwen/Qwen2-7B-Instruct",
                        help="HuggingFace model ID or local path")
    parser.add_argument("--lora_rank", type=int, default=0,
                        help="LoRA rank (0 = full fine-tuning)")
    parser.add_argument("--lora_alpha", type=int, default=32,
                        help="LoRA alpha scaling factor")

    # Data
    parser.add_argument("--data_dir", type=str, default="~/data/gsm8k",
                        help="Directory containing train.parquet and test.parquet")
    parser.add_argument("--train_batch_size", type=int, default=1024,
                        help="Global prompt batch size")
    parser.add_argument("--max_prompt_length", type=int, default=512)
    parser.add_argument("--max_response_length", type=int, default=1024)

    # GRPO algorithm
    parser.add_argument("--group_size", type=int, default=5,
                        help="Number of samples per prompt (GRPO group size)")
    parser.add_argument("--lr", type=float, default=1e-6, help="Learning rate")
    parser.add_argument("--kl_coef", type=float, default=0.001,
                        help="KL loss coefficient")
    parser.add_argument("--mini_batch_size", type=int, default=256,
                        help="PPO mini-batch size")
    parser.add_argument("--micro_batch_size", type=int, default=40,
                        help="Micro-batch size per GPU")

    # Rollout
    parser.add_argument("--rollout_engine", type=str, default="vllm",
                        choices=["vllm", "sglang"])
    parser.add_argument("--tp_size", type=int, default=2,
                        help="Tensor parallel size for rollout")
    parser.add_argument("--gpu_memory_util", type=float, default=0.6,
                        help="GPU memory utilization for rollout engine")

    # Distributed
    parser.add_argument("--n_gpus", type=int, default=8,
                        help="GPUs per node")
    parser.add_argument("--nnodes", type=int, default=1,
                        help="Number of nodes")

    # Training
    parser.add_argument("--total_epochs", type=int, default=15)
    parser.add_argument("--save_freq", type=int, default=20,
                        help="Checkpoint save frequency (steps)")
    parser.add_argument("--test_freq", type=int, default=5,
                        help="Validation frequency (steps)")

    # Tracking
    parser.add_argument("--project_name", type=str,
                        default="verl_grpo_example_gsm8k")
    parser.add_argument("--experiment_name", type=str,
                        default="grpo_training")

    # Execution
    parser.add_argument("--dry_run", action="store_true",
                        help="Print the command without executing")

    args = parser.parse_args()
    cmd = build_verl_command(args)

    if args.dry_run:
        print("Command:")
        print(" \\\n    ".join(cmd))
        return

    logger.info("Starting GRPO training...")
    logger.info("Model: %s", args.model)
    logger.info("Data: %s", args.data_dir)
    logger.info("Group size: %d", args.group_size)
    logger.info("GPUs: %d x %d nodes", args.n_gpus, args.nnodes)

    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
