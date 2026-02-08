"""Remote reward model client.

Provides the client-side interface for communicating with the reward model
server during REINFORCE training. The actor process uses this client to
send generated rollout responses and receive reward scores asynchronously.

Communication is handled via PyTriton's ``FuturesModelClient`` over HTTP,
enabling non-blocking reward inference that overlaps with generation.
"""

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class RMClientConfig:
    """Configuration for the remote reward model client.

    Attributes:
        reward_model_name: Triton model name on the server.
        reward_model_ip: IP address of the reward model server.
        reward_model_port: Port of the reward model server.
        pad_to_length: Pad token sequences to this length before sending.
            Typically set to ``encoder_seq_length`` for consistent batching.
    """

    reward_model_name: str = "reward_model"
    reward_model_ip: str = "localhost"
    reward_model_port: int = 5555
    pad_to_length: int = 4096


def create_rm_client(cfg: Any) -> Any:
    """Create a remote reward model client.

    Instantiates a ``RemoteGPTRMClient`` that communicates with the reward
    model server via HTTP. The client sends tokenized prompt+response pairs
    and receives scalar reward scores asynchronously.

    Args:
        cfg: Remote RM configuration (OmegaConf DictConfig) with structure::

            remote_rm:
              pad_to_length: 4096
              reward_model:
                name: reward_model
                ip: localhost
                port: 5555

    Returns:
        ``RemoteGPTRMClient`` instance.

    Example:
        >>> from omegaconf import OmegaConf
        >>> cfg = OmegaConf.load("config/default.yaml")
        >>> rm_client = create_rm_client(cfg.remote_rm)
        >>> # During training, the client is called with rollout batches:
        >>> # future = rm_client.infer_rm(rollout_batch)
        >>> # rewards = future.result()
    """
    from nemo_aligner.models.nlp.gpt.reward_critic_clients import RemoteGPTRMClient

    client = RemoteGPTRMClient(cfg)
    logger.info(
        f"Created RM client connecting to "
        f"{cfg.reward_model.ip}:{cfg.reward_model.port}"
    )
    return client
