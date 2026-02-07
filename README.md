# GRPO Training Pipeline with verl

> End-to-end Group Relative Policy Optimization (GRPO) training for large language models, from data preparation through distributed RL training with vLLM rollout generation.

## Overview

### What is this?

This repository provides a complete workflow for post-training LLMs using GRPO, a reinforcement learning algorithm that improves model performance on task-specific objectives (like math reasoning) without requiring a separate critic or reward model. It uses the [verl](https://github.com/volcengine/verl) framework for distributed training.

### Why use this?

Traditional RL fine-tuning methods like PPO require training both an actor (policy) and a critic (value) network, which doubles the GPU memory and adds training complexity. GRPO eliminates the critic by generating multiple responses per prompt and using relative performance within the group as the learning signal. This makes it simpler to set up and more memory-efficient while achieving competitive results.

### When to use this?

Use this workflow when you:
- Have a verifiable task where answers can be checked programmatically (math, coding, factual QA)
- Want to improve an LLM's reasoning capability via reinforcement learning
- Prefer a simpler setup over full PPO with actor-critic architecture
- Have access to multiple GPUs (2+ for LoRA, 8+ for full fine-tuning)

**Example use cases:**
- Training a model to solve GSM8K math problems with step-by-step reasoning
- Improving code generation accuracy with rule-based test-case rewards
- Fine-tuning instruction-following with format compliance rewards

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPUs (minimum 2 GPUs for LoRA, 8 GPUs for full fine-tuning)
- CUDA 12.1+ with compatible drivers

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-volcengine-verl-grpo-training-pipeline.git
cd workflow-volcengine-verl-grpo-training-pipeline
pip install -r requirements.txt
```

### Basic Usage

**Step 1: Prepare training data**

```bash
python scripts/preprocess_data.py --dataset gsm8k --local_save_dir ~/data/gsm8k
```

**Step 2: Launch GRPO training**

```bash
# Full fine-tuning on 8 GPUs
bash scripts/run_qwen2_7b_gsm8k.sh

# Or LoRA fine-tuning on 2 GPUs
bash scripts/run_qwen2_5_3b_gsm8k_lora.sh
```

**Step 3: Evaluate the trained model**

```bash
python scripts/evaluate.py --model_path checkpoints/step_100 --data_dir ~/data/gsm8k
```

---

## Project Structure

```
workflow-volcengine-verl-grpo-training-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                        # Default training hyperparameters
│   └── experiments/
│       ├── qwen2_7b_gsm8k.yaml            # Full fine-tuning config
│       └── qwen2_5_3b_gsm8k_lora.yaml     # LoRA config
├── src/
│   ├── data/
│   │   └── preprocess.py                   # Dataset → verl parquet conversion
│   ├── training/
│   │   ├── trainer.py                      # Training orchestration
│   │   ├── grpo_advantage.py               # GRPO advantage estimation
│   │   └── policy_loss.py                  # Clipped surrogate policy loss
│   ├── rewards/
│   │   └── gsm8k_reward.py                 # Rule-based GSM8K scoring
│   └── utils/
│       └── helpers.py                      # Config loading, logging, validation
└── scripts/
    ├── train.py                            # Python training entry point
    ├── preprocess_data.py                  # Data preprocessing entry point
    ├── evaluate.py                         # Model evaluation script
    ├── run_qwen2_7b_gsm8k.sh              # Shell script: 8-GPU full training
    └── run_qwen2_5_3b_gsm8k_lora.sh       # Shell script: 2-GPU LoRA training
```

**Why this structure?** The repository separates concerns into domain-specific directories following ML training conventions. `config/` holds hyperparameters externally so experiments are reproducible without code changes. `src/` contains reusable modules organized by responsibility (data, training, rewards). `scripts/` provides clear entry points for each pipeline stage. This mirrors how production ML projects organize training workflows.

---

## Configuration

Training is configured via YAML files in `config/` and Hydra command-line overrides. The `config/default.yaml` file defines all parameters with their defaults.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `algorithm.adv_estimator` | Advantage estimation method | `"grpo"` |
| `actor_rollout_ref.model.path` | HuggingFace model ID or local path | `"Qwen/Qwen2-7B-Instruct"` |
| `actor_rollout_ref.rollout.n` | Group size (samples per prompt) | `5` |
| `actor_rollout_ref.actor.use_kl_loss` | Enable KL regularization | `true` |
| `actor_rollout_ref.actor.kl_loss_coef` | KL loss coefficient | `0.001` |
| `actor_rollout_ref.actor.cliprange` | PPO clip range | `0.2` |
| `actor_rollout_ref.rollout.name` | Inference engine | `"vllm"` |
| `actor_rollout_ref.rollout.tensor_model_parallel_size` | Tensor parallelism for rollout | `2` |
| `actor_rollout_ref.model.lora_rank` | LoRA rank (0 = full fine-tuning) | `0` |
| `data.train_batch_size` | Global prompt batch size | `1024` |
| `trainer.total_epochs` | Number of training epochs | `15` |
| `trainer.n_gpus_per_node` | GPUs per node | `8` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Environment Setup

Install verl and its dependencies. Choose vLLM or SGLang as your rollout engine:

```bash
pip install verl>=0.3.0
pip install vllm>=0.8.2   # or: pip install sglang
```

Verify GPU availability:

```bash
python -c "import torch; print(f'GPUs: {torch.cuda.device_count()}')"
```

#### 2. Data Preparation

Convert your dataset to verl's parquet format. The GSM8K preprocessor is included:

```bash
python scripts/preprocess_data.py --dataset gsm8k --local_save_dir ~/data/gsm8k
```

This creates `train.parquet` and `test.parquet` with the required schema:
- `data_source` (str): Dataset identifier
- `prompt` (list[dict]): Chat messages in `[{"role": "user", "content": "..."}]` format
- `ability` (str): Task category
- `reward_model` (dict): `{"style": "rule", "ground_truth": "42"}`
- `extra_info` (dict): Additional metadata

#### 3. Launch Training

**Option A: Shell scripts (recommended for standard experiments)**

```bash
# Full fine-tuning with 8 GPUs
bash scripts/run_qwen2_7b_gsm8k.sh

# LoRA fine-tuning with 2 GPUs
bash scripts/run_qwen2_5_3b_gsm8k_lora.sh

# Override specific parameters
bash scripts/run_qwen2_7b_gsm8k.sh trainer.total_epochs=30 actor_rollout_ref.rollout.n=8
```

**Option B: Python script with argparse**

```bash
python scripts/train.py \
    --model Qwen/Qwen2-7B-Instruct \
    --data_dir ~/data/gsm8k \
    --group_size 5 \
    --n_gpus 8 \
    --total_epochs 15

# Preview command without executing
python scripts/train.py --model Qwen/Qwen2-7B-Instruct --dry_run
```

**Option C: Direct verl CLI**

```bash
python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=~/data/gsm8k/train.parquet \
    data.val_files=~/data/gsm8k/test.parquet \
    actor_rollout_ref.model.path=Qwen/Qwen2-7B-Instruct \
    actor_rollout_ref.rollout.n=5
```

#### 4. Evaluate Results

```bash
python scripts/evaluate.py \
    --model_path checkpoints/step_100 \
    --data_dir ~/data/gsm8k \
    --method strict \
    --output results.json
```

### Advanced Options

**DrGRPO (length-bias correction):**

```bash
bash scripts/run_qwen2_7b_gsm8k.sh \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm \
    actor_rollout_ref.actor.use_kl_loss=False \
    algorithm.norm_adv_by_std_in_grpo=False
```

**Multi-node training:**

```bash
bash scripts/run_qwen2_7b_gsm8k.sh trainer.nnodes=2 trainer.n_gpus_per_node=8
```

**Custom reward function:**

Register a custom reward function by creating a module that implements `compute_score(solution_str, ground_truth, **kwargs) -> float` and configuring it in the reward manager.

---

## Pipeline Architecture

The GRPO training loop repeats the following cycle:

```
For each epoch:
  1. Sample a batch of prompts
  2. Generate N responses per prompt (rollout via vLLM/SGLang)
  3. Score each response with the reward function
  4. Compute group-relative advantages (normalize within each group)
  5. Update policy using clipped surrogate loss + KL regularization
  6. Periodically evaluate on held-out test set and save checkpoints
```

Key design choices:
- **No critic network**: GRPO uses group normalization instead of a learned value baseline
- **Hybrid architecture**: Training uses FSDP for memory-efficient parameter sharding; inference uses vLLM/SGLang for high-throughput generation
- **Ray orchestration**: Workers are distributed via Ray for multi-GPU/multi-node execution

---

## References

- [verl Repository](https://github.com/volcengine/verl) - The underlying training framework
- [verl Documentation](https://verl.readthedocs.io/en/latest/)
- [DeepSeekMath (GRPO paper)](https://arxiv.org/abs/2402.03300) - Original GRPO algorithm
- [HybridFlow (verl paper)](https://arxiv.org/abs/2409.19256v2) - verl's architecture
- [Dr.GRPO](https://arxiv.org/abs/2503.20783) - Length-bias correction for GRPO

---

## License

This project is licensed under the Apache License 2.0. See the verl repository for the original framework license.
