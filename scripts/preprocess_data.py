#!/usr/bin/env python3
"""
Preprocess datasets into verl's parquet format for GRPO training.

Usage:
    python scripts/preprocess_data.py --dataset gsm8k --local_save_dir ~/data/gsm8k
    python scripts/preprocess_data.py --help
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preprocess import main

if __name__ == "__main__":
    main()
