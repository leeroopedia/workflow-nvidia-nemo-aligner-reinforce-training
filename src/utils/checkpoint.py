"""Checkpoint management for REINFORCE training.

Handles saving and loading of model checkpoints during REINFORCE training.
Checkpoints include:
- Model weights (actor policy)
- Optimizer state
- Trainer progress (step count, consumed samples, epoch)
- REINFORCE-specific state (optimization step counter)

NeMo Aligner checkpoints are saved in ``.nemo`` format and are compatible
with the NeMo ecosystem for downstream inference and evaluation.
"""

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def save_checkpoint(trainer: Any, model: Any) -> Any:
    """Set up custom checkpoint callbacks for REINFORCE training.

    Wraps the PyTorch Lightning trainer's checkpoint callback with
    NeMo Aligner's custom save function that includes training state.

    Args:
        trainer: PyTorch Lightning trainer.
        model: The REINFORCE actor model.

    Returns:
        Checkpoint callback instance.
    """
    from nemo_aligner.utils.train_script_utils import add_custom_checkpoint_callback

    ckpt_callback = add_custom_checkpoint_callback(trainer, model)
    logger.info("Initialized checkpoint callback for REINFORCE training")
    return ckpt_callback


def load_checkpoint_state(trainer: Any) -> Optional[dict]:
    """Load training state from a checkpoint.

    Extracts the REINFORCE trainer state dict from a resumed checkpoint,
    including step count, consumed samples, and optimization step counter.

    Args:
        trainer: PyTorch Lightning trainer (must have ``ckpt_path`` set).

    Returns:
        State dict with keys ``step``, ``consumed_samples``, ``epoch``,
        ``reinforce_optimization_step``, or ``None`` if no checkpoint.
    """
    from nemo_aligner.utils.train_script_utils import retrieve_custom_trainer_state_dict

    if trainer.ckpt_path is not None:
        state_dict = retrieve_custom_trainer_state_dict(trainer)
        logger.info(
            f"Loaded checkpoint state: step={state_dict.get('step')}, "
            f"consumed_samples={state_dict.get('consumed_samples')}"
        )
        return state_dict

    logger.info("No checkpoint found, starting from scratch")
    return None
