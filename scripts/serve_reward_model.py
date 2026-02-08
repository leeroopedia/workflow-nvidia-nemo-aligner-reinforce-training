#!/usr/bin/env python3
"""Reward model inference server.

Launches a PyTriton HTTP server that serves reward model predictions.
The REINFORCE actor training process sends generated prompt+response pairs
to this server and receives scalar reward scores.

This server must be running before starting REINFORCE training.

Usage:
    # Start reward model server
    python scripts/serve_reward_model.py \\
        rm_model_file=/path/to/reward_model.nemo

    # Custom port and batch size
    python scripts/serve_reward_model.py \\
        rm_model_file=/path/to/reward_model.nemo \\
        inference.port=5556 \\
        model.forward_micro_batch_size=8

    # With multiple GPUs
    torchrun --nproc_per_node=8 scripts/serve_reward_model.py \\
        rm_model_file=/path/to/reward_model.nemo

Prerequisites:
    - A trained reward model checkpoint (.nemo format)
    - GPU(s) with sufficient memory for the reward model
"""

import torch
from pytorch_lightning.trainer.trainer import Trainer

from nemo.collections.nlp.parts.nlp_overrides import NLPDDPStrategy
from nemo.core.config import hydra_runner
from nemo_aligner.algorithms.reward_server import RewardModelServer
from nemo_aligner.models.nlp.gpt.reward_model_classes import (
    REWARD_MODEL_CLASS_DICT,
    RewardModelType,
)
from nemo_aligner.utils.text_generation_utils import tokenize_batch
from nemo_aligner.utils.train_script_utils import init_distributed
from nemo_aligner.utils.utils import (
    load_and_override_model_config,
    load_from_nemo,
    set_autocast_gpu_dtype,
)


@hydra_runner(config_path="../config", config_name="inference_rm")
def main(cfg) -> None:
    """Main reward model server function."""
    cfg.model = load_and_override_model_config(cfg.rm_model_file, cfg.model)
    trainer = Trainer(strategy=NLPDDPStrategy(), **cfg.trainer)

    # Configure mixed precision
    set_autocast_gpu_dtype(cfg.trainer.precision)
    if trainer.precision == "16":
        cfg.model.megatron_amp_O2 = False
    elif trainer.precision in ["bf16", "bf16-mixed"] and cfg.get(
        "megatron_amp_O2", False
    ):
        cfg.model.megatron_amp_O2 = True

    # Load and freeze reward model
    reward_model_type = RewardModelType(
        cfg.model.get("reward_model_type", "binary_ranking")
    )
    reward_model_cls = REWARD_MODEL_CLASS_DICT[reward_model_type]

    ptl_model = load_from_nemo(
        reward_model_cls,
        cfg.model,
        trainer,
        strict=True,
        restore_path=cfg.rm_model_file,
    )
    ptl_model.freeze()

    init_distributed(trainer, ptl_model, cfg.model.get("transformer_engine", False))
    ptl_model = ptl_model.cuda()
    ptl_model.prepare_for_inference()

    def tokenize_func(sentences):
        return tokenize_batch(
            sentences=sentences,
            tokenizer=ptl_model.tokenizer,
            max_len=ptl_model.cfg.encoder_seq_length,
            add_BOS=False,
            add_EOS=False,
        )

    # Start PyTriton server
    inference_cfg = cfg.inference
    server = RewardModelServer(
        infer_fn=ptl_model.infer,
        tokenize_func=tokenize_func,
        model_name=inference_cfg.get("model_name", "reward_model"),
        port=inference_cfg.get("port", 5555),
        inference_micro_batch_size=inference_cfg.get("inference_micro_batch_size", 2),
        model_forward_micro_batch_size=cfg.model.get(
            "forward_micro_batch_size", cfg.model.micro_batch_size
        ),
        strip_sequence_length_to_multiple=inference_cfg.get(
            "strip_sequence_length_to_multiple", None
        ),
        max_queue_delay_microseconds=inference_cfg.get(
            "max_queue_delay_microseconds", 2000
        ),
    )
    server.run_server()


if __name__ == "__main__":
    with torch.no_grad():
        main()
