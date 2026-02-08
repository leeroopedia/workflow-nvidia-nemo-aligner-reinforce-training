"""REINFORCE training algorithm orchestration.

Implements the REINFORCE alignment training loop, which alternates between:

1. **Rollout phase**: The actor generates responses to sampled prompts, and
   the reward model scores them via the remote server.
2. **Data processing phase**: Computes KL penalty, RLOO baseline, and
   reward adjustments.
3. **Training phase**: Applies REINFORCE policy gradient updates using the
   computed rewards and baselines.
4. **Checkpoint/validation phase**: Periodically validates and saves model
   checkpoints.

The REINFORCE loss for each token is:
    ``loss = -log_prob(token) * (reward_with_kl - baseline)``

where:
    - ``reward_with_kl = reward - kl_penalty * KL(policy || reference_policy)``
    - ``baseline`` is computed using RLOO (leave-one-out mean reward)

This module wraps the NeMo Aligner ``ReinforceTrainer`` and provides
configuration dataclasses for cleaner parameterization.
"""

import logging
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class ReinforceTrainerConfig:
    """Configuration for the REINFORCE training loop.

    Attributes:
        max_epochs: Maximum number of training epochs.
        max_steps: Maximum training steps (-1 for full dataset).
        val_check_interval: Validate every N steps.
        save_interval: Save checkpoint every N steps.
        gradient_clip_val: Maximum gradient norm for clipping.
        initial_policy_kl_penalty: KL penalty coefficient against
            the reference policy. Controls how far the actor can
            diverge from the original SFT model.
        use_absolute_kl: Use absolute value of KL divergence.
        num_rollouts_per_prompt: Number of response rollouts per
            prompt for variance reduction.
        rollout_batch_seq_length: Pad rollout batch to this length.
            Set to ``null`` for dynamic padding.
    """

    max_epochs: int = 1
    max_steps: int = -1
    val_check_interval: int = 10
    save_interval: int = 10
    gradient_clip_val: float = 1.0
    initial_policy_kl_penalty: float = 0.01
    use_absolute_kl: bool = True
    num_rollouts_per_prompt: int = 4
    rollout_batch_seq_length: Optional[int] = None


def run_reinforce_training(
    cfg: Any,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    train_dataloader_builder: Any,
    val_dataloader_builder: Any,
    collate_fn: Any,
    rm_client: Any,
    batch_iterator_cls: Any,
    logger_wrapper: Any,
    ckpt_callback: Any,
    run_timer: Any,
    custom_trainer_state_dict: Optional[dict] = None,
) -> None:
    """Run the REINFORCE training loop.

    Constructs a ``ReinforceTrainer`` from NeMo Aligner and executes the
    training loop. This function encapsulates the full training lifecycle
    including optional checkpoint resumption.

    Args:
        cfg: Trainer configuration (``trainer.reinforce`` section).
        model: The REINFORCE actor model.
        optimizer: Optimizer instance.
        scheduler: Learning rate scheduler.
        train_dataloader_builder: Callable that builds the training dataloader.
        val_dataloader_builder: Callable that builds the validation dataloader.
        collate_fn: Collation function for batching.
        rm_client: Remote reward model client (``RemoteGPTRMClient``).
        batch_iterator_cls: Batch iterator class for distributing work.
        logger_wrapper: Logger for metrics.
        ckpt_callback: Checkpoint callback.
        run_timer: Timer for wall-clock limits.
        custom_trainer_state_dict: Optional state dict for resuming training.
    """
    from nemo_aligner.algorithms.reinforce import ReinforceTrainer

    reinforce_trainer = ReinforceTrainer(
        cfg=cfg,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_dataloader_builder=train_dataloader_builder,
        val_dataloader_builder=val_dataloader_builder,
        collate_fn=collate_fn,
        rm=rm_client,
        batch_iterator_cls=batch_iterator_cls,
        logger=logger_wrapper,
        ckpt_callback=ckpt_callback,
        run_timer=run_timer,
    )

    if custom_trainer_state_dict is not None:
        reinforce_trainer.load_state_dict(custom_trainer_state_dict)
        logger.info("Resumed REINFORCE trainer from checkpoint state")

    logger.info("Starting REINFORCE training loop")
    reinforce_trainer.fit()
    logger.info("REINFORCE training completed")
