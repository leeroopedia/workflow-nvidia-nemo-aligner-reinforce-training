"""Distributed training setup utilities.

Handles initialization of distributed process groups, data parallelism,
tensor/pipeline model parallelism, and PyTorch Lightning training
infrastructure for multi-node REINFORCE training.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


def setup_distributed_training(
    trainer: Any,
    model: Any,
    train_dataset: Any,
    use_transformer_engine: bool = False,
) -> None:
    """Initialize distributed training infrastructure.

    Sets up:
    - Distributed data parallel (DDP) process groups
    - Megatron-Core tensor/pipeline model parallelism
    - PyTorch Lightning training hooks
    - Optional Transformer Engine TP groups

    Args:
        trainer: PyTorch Lightning trainer.
        model: The REINFORCE actor model.
        train_dataset: Training dataset (used for max steps computation).
        use_transformer_engine: Whether to initialize TE groups.
    """
    from nemo_aligner.utils.train_script_utils import (
        init_distributed,
        init_using_ptl,
    )
    from nemo_aligner.utils import parallel_state
    from megatron.core.utils import divide
    import torch

    init_distributed(trainer, model, use_transformer_engine)

    dummy_train_dataloader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_size=divide(
            model.cfg.global_batch_size,
            parallel_state.get_data_parallel_world_size(),
        ),
    )

    init_using_ptl(trainer, model, dummy_train_dataloader, train_dataset)

    del model._train_dl
    del dummy_train_dataloader

    logger.info("Distributed training infrastructure initialized")
