#!/usr/bin/env python3
"""Prepare prompt data for REINFORCE training.

Converts various data formats into the JSONL prompt format expected by
the REINFORCE training pipeline. Each line in the output file contains
a JSON object with a "prompt" key.

Usage:
    # Convert a text file (one prompt per line)
    python scripts/prepare_data.py \\
        --input prompts.txt \\
        --output train_prompts.jsonl \\
        --format text

    # Convert from Anthropic HH-RLHF format
    python scripts/prepare_data.py \\
        --input hh_rlhf_train.jsonl \\
        --output train_prompts.jsonl \\
        --format hh-rlhf

    # Split into train/val
    python scripts/prepare_data.py \\
        --input prompts.txt \\
        --output train_prompts.jsonl \\
        --val-output val_prompts.jsonl \\
        --val-split 0.05 \\
        --format text

    # Show data statistics
    python scripts/prepare_data.py \\
        --input train_prompts.jsonl \\
        --stats-only
"""

import argparse
import json
import logging
import random
from pathlib import Path
from typing import List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_text_prompts(path: str) -> List[str]:
    """Load prompts from a plain text file (one per line)."""
    prompts = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(line)
    return prompts


def load_jsonl_prompts(path: str, key: str = "prompt") -> List[str]:
    """Load prompts from a JSONL file."""
    prompts = []
    with open(path, "r") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if key in data:
                    prompts.append(data[key])
                else:
                    logger.warning(
                        f"Line {line_num}: key '{key}' not found, skipping"
                    )
            except json.JSONDecodeError as e:
                logger.warning(f"Line {line_num}: malformed JSON: {e}")
    return prompts


def load_hh_rlhf_prompts(path: str) -> List[str]:
    """Load prompts from Anthropic HH-RLHF format.

    HH-RLHF format has 'chosen' and 'rejected' fields containing
    full conversations. We extract just the prompt (Human turns).
    """
    prompts = []
    with open(path, "r") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                chosen = data.get("chosen", "")
                # Extract prompt: everything up to the last "Assistant:" turn
                parts = chosen.rsplit("\n\nAssistant:", 1)
                if len(parts) >= 1:
                    prompt = parts[0].strip()
                    if prompt:
                        prompts.append(prompt + "\n\nAssistant:")
            except json.JSONDecodeError as e:
                logger.warning(f"Line {line_num}: malformed JSON: {e}")
    return prompts


def write_jsonl(prompts: List[str], output_path: str) -> None:
    """Write prompts to a JSONL file."""
    with open(output_path, "w") as f:
        for prompt in prompts:
            f.write(json.dumps({"prompt": prompt}) + "\n")
    logger.info(f"Wrote {len(prompts)} prompts to {output_path}")


def print_stats(prompts: List[str]) -> None:
    """Print statistics about the prompt dataset."""
    if not prompts:
        logger.info("No prompts found.")
        return

    lengths = [len(p.split()) for p in prompts]
    char_lengths = [len(p) for p in prompts]

    logger.info(f"Dataset statistics:")
    logger.info(f"  Total prompts: {len(prompts)}")
    logger.info(f"  Word count - min: {min(lengths)}, max: {max(lengths)}, "
                f"mean: {sum(lengths)/len(lengths):.1f}")
    logger.info(f"  Char count - min: {min(char_lengths)}, max: {max(char_lengths)}, "
                f"mean: {sum(char_lengths)/len(char_lengths):.1f}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", required=True, help="Input file path"
    )
    parser.add_argument(
        "--output", default=None, help="Output JSONL file path"
    )
    parser.add_argument(
        "--val-output", default=None, help="Validation split output path"
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.05,
        help="Fraction of data for validation (default: 0.05)",
    )
    parser.add_argument(
        "--format",
        choices=["text", "jsonl", "hh-rlhf"],
        default="jsonl",
        help="Input data format (default: jsonl)",
    )
    parser.add_argument(
        "--prompt-key",
        default="prompt",
        help="JSON key for prompt in JSONL format (default: prompt)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for splitting"
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Only print statistics, don't write output",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {args.input}")
        return

    # Load prompts
    if args.format == "text":
        prompts = load_text_prompts(args.input)
    elif args.format == "hh-rlhf":
        prompts = load_hh_rlhf_prompts(args.input)
    else:
        prompts = load_jsonl_prompts(args.input, key=args.prompt_key)

    logger.info(f"Loaded {len(prompts)} prompts from {args.input}")
    print_stats(prompts)

    if args.stats_only:
        return

    if args.output is None:
        logger.error("--output is required when not using --stats-only")
        return

    # Split into train/val if requested
    if args.val_output:
        random.seed(args.seed)
        random.shuffle(prompts)
        val_size = int(len(prompts) * args.val_split)
        val_prompts = prompts[:val_size]
        train_prompts = prompts[val_size:]
        write_jsonl(train_prompts, args.output)
        write_jsonl(val_prompts, args.val_output)
    else:
        write_jsonl(prompts, args.output)


if __name__ == "__main__":
    main()
