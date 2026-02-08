"""Reward model inference server.

Launches a PyTriton-based HTTP server that serves reward model inference.
The REINFORCE actor sends generated prompt+response pairs to this server,
which returns scalar reward scores.

Unlike PPO (which requires a combined critic+reward model server), REINFORCE
only needs a reward model server, simplifying the deployment architecture.

Server architecture:
    - Rank 0 hosts the PyTriton HTTP endpoint
    - All ranks participate in distributed inference
    - Dynamic batching aggregates requests for efficiency
    - Thread-safe inference with locking
"""

import logging
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Union

logger = logging.getLogger(__name__)


@dataclass
class RewardServerConfig:
    """Configuration for the reward model inference server.

    Attributes:
        port: HTTP port for the PyTriton server.
        model_name: Triton model name for the endpoint.
        inference_micro_batch_size: Preferred batch size(s) for PyTriton batching.
            Can be a single int or a list of preferred sizes.
        model_forward_micro_batch_size: Micro batch size for model forward passes.
            Should match the RM model's internal batch size.
        strip_sequence_length_to_multiple: Strip padded sequences to this multiple
            for memory efficiency. ``None`` to disable.
        max_queue_delay_microseconds: Maximum delay in the dynamic batcher
            queue before dispatching a partially-filled batch.
    """

    port: int = 5555
    model_name: str = "reward_model"
    inference_micro_batch_size: Union[int, List[int]] = 2
    model_forward_micro_batch_size: int = 4
    strip_sequence_length_to_multiple: Optional[int] = None
    max_queue_delay_microseconds: float = 2000


def launch_reward_server(
    model: Any,
    tokenizer: Any,
    config: RewardServerConfig,
    max_seq_length: int = 4096,
) -> None:
    """Launch the reward model PyTriton inference server.

    Loads the reward model, freezes its weights, and starts an HTTP server
    that accepts tokenized prompt+response pairs and returns reward scores.

    Args:
        model: The trained reward model (frozen).
        tokenizer: Tokenizer instance for the reward model.
        config: Server configuration.
        max_seq_length: Maximum sequence length for tokenization.

    Note:
        This function blocks until the server is shut down. In production,
        this runs as a separate process (typically on dedicated GPU nodes).
    """
    from nemo_aligner.algorithms.reward_server import RewardModelServer
    from nemo_aligner.utils.text_generation_utils import tokenize_batch

    def tokenize_func(sentences):
        return tokenize_batch(
            sentences=sentences,
            tokenizer=tokenizer,
            max_len=max_seq_length,
            add_BOS=False,
            add_EOS=False,
        )

    server = RewardModelServer(
        infer_fn=model.infer,
        tokenize_func=tokenize_func,
        model_name=config.model_name,
        port=config.port,
        inference_micro_batch_size=config.inference_micro_batch_size,
        model_forward_micro_batch_size=config.model_forward_micro_batch_size,
        strip_sequence_length_to_multiple=config.strip_sequence_length_to_multiple,
        max_queue_delay_microseconds=config.max_queue_delay_microseconds,
    )

    logger.info(f"Starting reward model server on port {config.port}")
    server.run_server()
