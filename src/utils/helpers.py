"""
Utility functions for the GRPO training pipeline.

Provides configuration loading, logging setup, and validation helpers.
"""

import logging
from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(config_path: str) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing the configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    return config


def setup_logging(level: str = "INFO") -> None:
    """Configure logging with a standard format.

    Args:
        level: Logging level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def validate_gpu_requirements(n_gpus_per_node: int, nnodes: int) -> None:
    """Validate that the requested GPU resources are available.

    Args:
        n_gpus_per_node: Number of GPUs required per node.
        nnodes: Number of nodes required.

    Raises:
        RuntimeError: If torch is not available or CUDA GPUs are insufficient.
    """
    try:
        import torch
    except ImportError:
        raise RuntimeError("PyTorch is not installed. Install with: pip install torch")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. GRPO training requires GPU(s). "
            "Ensure CUDA drivers and PyTorch with CUDA support are installed."
        )

    available_gpus = torch.cuda.device_count()
    if available_gpus < n_gpus_per_node:
        raise RuntimeError(
            f"Requested {n_gpus_per_node} GPUs per node but only "
            f"{available_gpus} are available."
        )
