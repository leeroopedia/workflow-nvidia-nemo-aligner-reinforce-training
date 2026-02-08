#!/usr/bin/env python3
"""REINFORCE actor training entry point.

Launches the REINFORCE alignment training pipeline. This script:
1. Loads a pretrained SFT model as the REINFORCE actor
2. Saves initial policy weights for KL penalty computation
3. Builds RLHF prompt datasets
4. Connects to the remote reward model server
5. Runs the REINFORCE training loop

Usage:
    # Basic training
    python scripts/train.py \\
        pretrained_checkpoint.restore_from_path=/path/to/sft_model.nemo \\
        model.data.data_prefix=/path/to/prompts.jsonl

    # With experiment config override
    python scripts/train.py --config-name experiments/llama_7b \\
        pretrained_checkpoint.restore_from_path=/path/to/llama-7b-sft.nemo \\
        model.data.data_prefix=/path/to/prompts.jsonl

    # Custom RM server address
    python scripts/train.py \\
        pretrained_checkpoint.restore_from_path=/path/to/sft_model.nemo \\
        model.data.data_prefix=/path/to/prompts.jsonl \\
        remote_rm.reward_model.ip=10.0.0.5 \\
        remote_rm.reward_model.port=5555

Prerequisites:
    - A trained SFT model checkpoint (.nemo format)
    - A reward model server running (see scripts/serve_reward_model.py)
    - Prompt-only JSONL data for training
    - Multi-GPU setup (8+ GPUs recommended)
"""

from functools import partial

import torch
import torch.multiprocessing as mp
from megatron.core.utils import divide
from omegaconf.omegaconf import OmegaConf

from nemo.core.config import hydra_runner
from nemo.utils import logging
from nemo.utils.exp_manager import exp_manager
from nemo_aligner.algorithms.reinforce import ReinforceTrainer
from nemo_aligner.data.nlp.builders import (
    build_dataloader,
    build_train_valid_test_rlhf_datasets,
    collate_with_pad_to_max_batch,
)
from nemo_aligner.models.nlp.gpt.megatron_gpt_reinforce_actor import (
    MegatronGPTReinforceActorModel,
)
from nemo_aligner.models.nlp.gpt.reward_critic_clients import RemoteGPTRMClient
from nemo_aligner.utils import parallel_state
from nemo_aligner.utils.batch_iterators import get_batch_iterator_cls
from nemo_aligner.utils.distributed import Timer
from nemo_aligner.utils.train_script_utils import (
    CustomLoggerWrapper,
    add_custom_checkpoint_callback,
    extract_optimizer_scheduler_from_ptl_model,
    init_distributed,
    init_peft,
    init_using_ptl,
    resolve_and_create_trainer,
    retrieve_custom_trainer_state_dict,
)
from nemo_aligner.utils.utils import (
    load_and_override_model_config,
    load_from_nemo,
    retrieve_model_state_dict_in_cpu,
)

OmegaConf.register_new_resolver("multiply", lambda x, y: x * y, replace=True)
OmegaConf.register_new_resolver("int_div", lambda x, y: x // y, replace=True)
OmegaConf.register_new_resolver("subtract", lambda x, y: x - y, replace=True)

mp.set_start_method("spawn", force=True)


@hydra_runner(config_path="../config", config_name="default")
def main(cfg) -> None:
    """Main REINFORCE training function."""
    cfg.model = load_and_override_model_config(
        cfg.pretrained_checkpoint.restore_from_path, cfg.model
    )

    logging.info("\n\n************** Experiment configuration ***********")
    logging.info(f"\n{OmegaConf.to_yaml(cfg)}")

    # Step 1: Create trainer and load actor model
    trainer = resolve_and_create_trainer(cfg, "reinforce")
    exp_manager(trainer, cfg.exp_manager)
    logger = CustomLoggerWrapper(trainer.loggers)

    ptl_model = load_from_nemo(
        MegatronGPTReinforceActorModel,
        cfg.model,
        trainer,
        strict=True,
        restore_path=cfg.pretrained_checkpoint.restore_from_path,
    )

    init_peft(ptl_model, cfg.model)

    # Step 2: Save initial policy for KL penalty computation
    init_policy_state_dict = None
    if (
        cfg.trainer.reinforce.initial_policy_kl_penalty > 0
        and cfg.model.peft.peft_scheme == "none"
    ):
        init_policy_state_dict = retrieve_model_state_dict_in_cpu(
            ptl_model, megatron_amp_O2=cfg.model.get("megatron_amp_O2", False)
        )
    ptl_model.init_policy_state_dict = init_policy_state_dict

    # Check for checkpoint resumption
    trainer_restore_path = trainer.ckpt_path
    if trainer_restore_path is not None:
        custom_trainer_state_dict = retrieve_custom_trainer_state_dict(trainer)
    else:
        custom_trainer_state_dict = None

    # Step 3: Initialize distributed training and build datasets
    init_distributed(trainer, ptl_model, cfg.model.get("transformer_engine", False))

    train_valid_test_num_samples = [-1, -1, -1]
    train_ds, validation_ds, _ = build_train_valid_test_rlhf_datasets(
        cfg=cfg.model,
        data_prefix=cfg.model.data.data_prefix,
        data_impl=cfg.model.data.data_impl,
        splits_string=cfg.model.data.splits_string,
        train_valid_test_num_samples=train_valid_test_num_samples,
        seq_length=cfg.model.data.seq_length,
        seed=cfg.model.seed,
        tokenizer=ptl_model.tokenizer,
    )

    max_seqlen = cfg.model.reinforce.length_params.max_length
    eos_id = ptl_model.tokenizer.eos_id

    collate_fn = collate_with_pad_to_max_batch(
        max_seqlen, eos_id, cfg, generate_masks_and_position_ids=False
    )

    train_dataloader_builder = partial(
        build_dataloader,
        cfg=cfg,
        dataset=train_ds,
        mbs=cfg.model.reinforce.rollout_micro_batch_size,
        gbs=cfg.model.reinforce.num_rollout_samples,
        collate_fn=collate_fn,
        load_gbs=False,
    )

    val_dataloader_builder = partial(
        build_dataloader,
        cfg=cfg,
        dataset=validation_ds,
        mbs=cfg.model.reinforce.val_rollout_micro_batch_size,
        gbs=cfg.model.reinforce.num_val_samples,
        collate_fn=collate_fn,
        load_gbs=False,
        use_random_sampler=False,
    )

    # Dummy dataloader for PTL max steps computation
    dummy_train_dataloader = torch.utils.data.DataLoader(
        dataset=train_ds,
        batch_size=divide(
            cfg.model.global_batch_size,
            parallel_state.get_data_parallel_world_size(),
        ),
    )

    init_using_ptl(trainer, ptl_model, dummy_train_dataloader, train_ds)
    del ptl_model._train_dl
    del dummy_train_dataloader

    # Step 4: Extract optimizer/scheduler and set up RM client
    optimizer, scheduler = extract_optimizer_scheduler_from_ptl_model(ptl_model)
    ckpt_callback = add_custom_checkpoint_callback(trainer, ptl_model)

    logger.log_hyperparams(OmegaConf.to_container(cfg))

    rm = RemoteGPTRMClient(cfg.remote_rm)
    timer = Timer(cfg.exp_manager.get("max_time_per_run") if cfg.exp_manager else None)

    batch_iterator_cfg = cfg.trainer.reinforce.get("batch_iterator", {})
    batch_iterator_cls = get_batch_iterator_cls(batch_iterator_cfg)

    # Step 5: Create and run REINFORCE trainer
    reinforce_trainer = ReinforceTrainer(
        cfg=cfg.trainer.reinforce,
        model=ptl_model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_dataloader_builder=train_dataloader_builder,
        val_dataloader_builder=val_dataloader_builder,
        collate_fn=collate_fn,
        rm=rm,
        batch_iterator_cls=batch_iterator_cls,
        logger=logger,
        ckpt_callback=ckpt_callback,
        run_timer=timer,
    )

    if custom_trainer_state_dict is not None:
        reinforce_trainer.load_state_dict(custom_trainer_state_dict)

    reinforce_trainer.fit()

    # Cleanup HTTP connections
    rm.communicator.close()


if __name__ == "__main__":
    main()
