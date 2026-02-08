#!/usr/bin/env python3
"""Validate REINFORCE training setup before launching.

Performs pre-flight checks to ensure all prerequisites are met:
- Configuration files are valid
- Checkpoint files exist
- Data files are accessible and properly formatted
- Reward model server is reachable
- GPU resources are available

Usage:
    python scripts/validate.py \\
        --checkpoint /path/to/sft_model.nemo \\
        --data /path/to/prompts.jsonl \\
        --rm-host localhost \\
        --rm-port 5555

    # Skip RM server check (e.g., server not started yet)
    python scripts/validate.py \\
        --checkpoint /path/to/sft_model.nemo \\
        --data /path/to/prompts.jsonl \\
        --skip-rm-check
"""

import argparse
import json
import logging
import socket
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def check_file_exists(path: str, description: str) -> bool:
    """Check if a file exists and is readable."""
    p = Path(path)
    if not p.exists():
        logger.error(f"[FAIL] {description}: file not found at {path}")
        return False
    if not p.is_file():
        logger.error(f"[FAIL] {description}: {path} is not a file")
        return False
    logger.info(f"[OK]   {description}: {path}")
    return True


def check_jsonl_format(path: str, max_lines: int = 100) -> bool:
    """Validate JSONL file format."""
    try:
        valid = 0
        with open(path, "r") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                if not isinstance(data, dict):
                    logger.error(f"[FAIL] Line {i+1}: expected JSON object, got {type(data).__name__}")
                    return False
                valid += 1

        if valid == 0:
            logger.error(f"[FAIL] Data file is empty: {path}")
            return False

        logger.info(f"[OK]   Data format: {valid} valid JSONL lines checked")
        return True
    except json.JSONDecodeError as e:
        logger.error(f"[FAIL] Data format: malformed JSON - {e}")
        return False
    except Exception as e:
        logger.error(f"[FAIL] Data format: {e}")
        return False


def check_rm_server(host: str, port: int, timeout: float = 5.0) -> bool:
    """Check if the reward model server is reachable."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        result = sock.connect_ex((host, port))
        sock.close()
        if result == 0:
            logger.info(f"[OK]   Reward model server: {host}:{port} is reachable")
            return True
        else:
            logger.error(f"[FAIL] Reward model server: {host}:{port} is not reachable")
            return False
    except Exception as e:
        logger.error(f"[FAIL] Reward model server: {e}")
        return False


def check_gpu() -> bool:
    """Check GPU availability."""
    try:
        import torch

        if not torch.cuda.is_available():
            logger.error("[FAIL] No CUDA GPUs available")
            return False
        gpu_count = torch.cuda.device_count()
        for i in range(gpu_count):
            name = torch.cuda.get_device_name(i)
            mem = torch.cuda.get_device_properties(i).total_mem / (1024**3)
            logger.info(f"[OK]   GPU {i}: {name} ({mem:.1f} GB)")
        return True
    except ImportError:
        logger.error("[FAIL] PyTorch not installed")
        return False


def check_dependencies() -> bool:
    """Check that required packages are installed."""
    required = [
        "torch",
        "pytorch_lightning",
        "omegaconf",
        "hydra",
    ]
    optional = [
        ("nemo", "nemo_toolkit"),
        ("nemo_aligner", "nemo_aligner"),
        ("pytriton", "pytriton"),
    ]

    all_ok = True
    for pkg in required:
        try:
            __import__(pkg)
            logger.info(f"[OK]   Package: {pkg}")
        except ImportError:
            logger.error(f"[FAIL] Required package missing: {pkg}")
            all_ok = False

    for import_name, pip_name in optional:
        try:
            __import__(import_name)
            logger.info(f"[OK]   Package: {pip_name}")
        except ImportError:
            logger.warning(f"[WARN] Optional package missing: {pip_name}")

    return all_ok


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", default=None, help="Path to SFT model .nemo checkpoint"
    )
    parser.add_argument(
        "--rm-checkpoint", default=None, help="Path to reward model .nemo checkpoint"
    )
    parser.add_argument(
        "--data", default=None, help="Path to prompt JSONL data file"
    )
    parser.add_argument(
        "--rm-host", default="localhost", help="Reward model server host"
    )
    parser.add_argument(
        "--rm-port", type=int, default=5555, help="Reward model server port"
    )
    parser.add_argument(
        "--skip-rm-check", action="store_true", help="Skip reward model server check"
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("REINFORCE Training - Pre-flight Validation")
    logger.info("=" * 60)

    checks_passed = 0
    checks_failed = 0

    # Check dependencies
    logger.info("\n--- Checking dependencies ---")
    if check_dependencies():
        checks_passed += 1
    else:
        checks_failed += 1

    # Check GPU
    logger.info("\n--- Checking GPUs ---")
    if check_gpu():
        checks_passed += 1
    else:
        checks_failed += 1

    # Check checkpoint
    if args.checkpoint:
        logger.info("\n--- Checking SFT checkpoint ---")
        if check_file_exists(args.checkpoint, "SFT checkpoint"):
            checks_passed += 1
        else:
            checks_failed += 1

    # Check RM checkpoint
    if args.rm_checkpoint:
        logger.info("\n--- Checking RM checkpoint ---")
        if check_file_exists(args.rm_checkpoint, "RM checkpoint"):
            checks_passed += 1
        else:
            checks_failed += 1

    # Check data
    if args.data:
        logger.info("\n--- Checking data ---")
        if check_file_exists(args.data, "Prompt data"):
            if check_jsonl_format(args.data):
                checks_passed += 1
            else:
                checks_failed += 1
        else:
            checks_failed += 1

    # Check RM server
    if not args.skip_rm_check:
        logger.info("\n--- Checking reward model server ---")
        if check_rm_server(args.rm_host, args.rm_port):
            checks_passed += 1
        else:
            checks_failed += 1

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info(f"Results: {checks_passed} passed, {checks_failed} failed")
    if checks_failed > 0:
        logger.error("Some checks failed. Please fix the issues above.")
        sys.exit(1)
    else:
        logger.info("All checks passed. Ready for REINFORCE training.")


if __name__ == "__main__":
    main()
