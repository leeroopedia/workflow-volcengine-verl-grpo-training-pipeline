"""
GRPO training orchestration.

Provides the main training launcher that initializes verl's distributed
GRPO training pipeline with Ray, configuring the actor, rollout engine,
reference policy, reward computation, and data loading.

This module wraps verl's RayPPOTrainer with GRPO-specific settings,
handling the full lifecycle from Ray cluster initialization through
training loop execution.
"""

import logging
import os
import socket
from typing import Any, Optional

logger = logging.getLogger(__name__)


def launch_grpo_training(config: Any) -> None:
    """Launch distributed GRPO training using verl's Ray-based trainer.

    This is the main entry point that:
      1. Initializes a Ray cluster with the configured resources
      2. Sets up actor/rollout/reference workers with FSDP
      3. Loads the dataset and reward functions
      4. Runs the GRPO training loop

    Args:
        config: OmegaConf configuration object containing all training
            parameters (model, data, algorithm, trainer settings).

    Raises:
        ImportError: If verl or its dependencies are not installed.
    """
    import ray
    from omegaconf import OmegaConf

    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.trainer.ppo.reward import load_reward_manager
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.utils.dataset.rl_dataset import collate_fn
    from verl.utils.device import auto_set_device
    from verl.utils.fs import copy_to_local

    logger.info("TaskRunner hostname: %s, PID: %d", socket.gethostname(), os.getpid())
    OmegaConf.resolve(config)

    # --- Worker Setup ---
    role_worker_mapping = {}
    mapping = {}

    from verl.single_controller.ray import RayWorkerGroup
    from verl.trainer.ppo.ray_trainer import Role

    if config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}:
        from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker
        actor_rollout_cls = AsyncActorRolloutRefWorker
    elif config.actor_rollout_ref.actor.strategy == "megatron":
        from verl.workers.megatron_workers import AsyncActorRolloutRefWorker
        actor_rollout_cls = AsyncActorRolloutRefWorker
    else:
        raise ValueError(
            f"Unsupported actor strategy: {config.actor_rollout_ref.actor.strategy}"
        )

    role_worker_mapping[Role.ActorRollout] = ray.remote(actor_rollout_cls)
    mapping[Role.ActorRollout] = "global_pool"

    # Reference policy (for KL computation)
    if need_reference_policy(config):
        role_worker_mapping[Role.RefPolicy] = ray.remote(actor_rollout_cls)
        mapping[Role.RefPolicy] = "global_pool"

    # GRPO does not use a critic, but verl still requires mapping
    if need_critic(config):
        if config.critic.strategy in {"fsdp", "fsdp2"}:
            from verl.workers.fsdp_workers import CriticWorker
        elif config.critic.strategy == "megatron":
            from verl.workers.megatron_workers import CriticWorker
        else:
            raise ValueError(f"Unsupported critic strategy: {config.critic.strategy}")
        role_worker_mapping[Role.Critic] = ray.remote(CriticWorker)
        mapping[Role.Critic] = "global_pool"

    # --- Resource Pool ---
    from verl.trainer.ppo.ray_trainer import ResourcePoolManager

    global_pool_id = "global_pool"
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    resource_pool_manager = ResourcePoolManager(
        resource_pool_spec=resource_pool_spec,
        mapping=mapping,
    )

    # --- Config Validation ---
    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )

    # --- Model & Tokenizer ---
    local_path = copy_to_local(
        config.actor_rollout_ref.model.path,
        use_shm=config.actor_rollout_ref.model.get("use_shm", False),
    )

    from verl.utils import hf_processor, hf_tokenizer

    trust_remote_code = config.data.get("trust_remote_code", False)
    tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
    processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

    # --- Reward Functions ---
    use_reward_loop = config.reward_model.use_reward_loop
    if not use_reward_loop:
        reward_fn = load_reward_manager(
            config, tokenizer, num_examine=0,
            **config.reward_model.get("reward_kwargs", {}),
        )
        val_reward_fn = load_reward_manager(
            config, tokenizer, num_examine=1,
            **config.reward_model.get("reward_kwargs", {}),
        )
    else:
        reward_fn = None
        val_reward_fn = None

    # --- Datasets ---
    from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

    train_dataset = create_rl_dataset(
        config.data.train_files, config.data, tokenizer, processor,
        is_train=True, max_samples=config.data.get("train_max_samples", -1),
    )
    val_dataset = create_rl_dataset(
        config.data.val_files, config.data, tokenizer, processor,
        is_train=False, max_samples=config.data.get("val_max_samples", -1),
    )
    train_sampler = create_rl_sampler(config.data, train_dataset)

    # --- Launch Training ---
    trainer = RayPPOTrainer(
        config=config,
        tokenizer=tokenizer,
        processor=processor,
        role_worker_mapping=role_worker_mapping,
        resource_pool_manager=resource_pool_manager,
        ray_worker_group_cls=RayWorkerGroup,
        reward_fn=reward_fn,
        val_reward_fn=val_reward_fn,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        collate_fn=collate_fn,
        train_sampler=train_sampler,
    )
    trainer.init_workers()
    logger.info("Starting GRPO training loop...")
    trainer.fit()
    logger.info("Training completed.")
