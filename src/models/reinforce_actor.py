"""REINFORCE actor model wrapper.

Wraps the NeMo Aligner ``MegatronGPTReinforceActorModel`` with configuration
loading and initialization logic. The actor model is responsible for:

1. **Generating responses** to prompts during rollout (``infer()``)
2. **Computing log probabilities** for generated tokens (``get_inference_log_probs()``)
3. **Computing reference policy log probs** for KL penalty (``get_init_policy_logprobs()``)
4. **Training** via REINFORCE policy gradient updates (``get_loss_and_metrics()``)

The actor supports memory-efficient training through:
- Adam optimizer state offloading to CPU during generation
- TensorRT-LLM acceleration for faster response generation
- LoRA/PEFT for parameter-efficient fine-tuning
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class GenerationParams:
    """Parameters controlling response generation during rollout.

    Attributes:
        max_length: Maximum number of tokens to generate per response.
        min_length: Minimum number of tokens to generate.
        use_greedy: Use greedy decoding instead of sampling.
        temperature: Sampling temperature (higher = more random).
        top_k: Top-k sampling parameter (0 = disabled).
        top_p: Nucleus sampling parameter (1.0 = disabled).
        repetition_penalty: Penalty for repeated tokens (1.0 = no penalty).
    """

    max_length: int = 2048
    min_length: int = 1
    use_greedy: bool = False
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0


@dataclass
class TRTLLMConfig:
    """TensorRT-LLM acceleration configuration.

    Attributes:
        enable: Whether to use TRT-LLM for generation.
        reshard: Whether to reshard model for TP-only inference.
        model_type: Model architecture type (llama, gptj, gptnext, gemma, falcon).
        unload_engine_train: Free TRT-LLM engine memory during training phase.
    """

    enable: bool = True
    reshard: bool = False
    model_type: str = "llama"
    unload_engine_train: bool = False


@dataclass
class ReinforceActorConfig:
    """Configuration for the REINFORCE actor model.

    Attributes:
        rollout_micro_batch_size: Micro batch size for response generation.
        num_rollout_samples: Total number of rollout samples per training step.
        forward_micro_batch_size: Micro batch size for log probability inference.
        val_rollout_micro_batch_size: Micro batch size for validation generation.
        num_val_samples: Total validation samples.
        offload_adam_states: Offload optimizer states to CPU during generation.
        micro_batch_size: Training micro batch size.
        global_batch_size: Training global batch size.
        encoder_seq_length: Maximum sequence length the model supports.
        megatron_amp_O2: Use Megatron O2-level mixed precision.
        generation: Response generation parameters.
        trt_llm: TensorRT-LLM acceleration configuration.
    """

    rollout_micro_batch_size: int = 8
    num_rollout_samples: int = 512
    forward_micro_batch_size: int = 8
    val_rollout_micro_batch_size: int = 8
    num_val_samples: int = 512
    offload_adam_states: bool = True
    micro_batch_size: int = 1
    global_batch_size: int = 64
    encoder_seq_length: int = 4096
    megatron_amp_O2: bool = True
    generation: GenerationParams = field(default_factory=GenerationParams)
    trt_llm: TRTLLMConfig = field(default_factory=TRTLLMConfig)


def load_reinforce_actor(
    model_cfg: Any,
    trainer: Any,
    restore_path: str,
    peft_cfg: Optional[Any] = None,
) -> Any:
    """Load a pretrained GPT model as a REINFORCE actor.

    Loads a NeMo checkpoint and initializes it as a
    ``MegatronGPTReinforceActorModel`` ready for REINFORCE training.

    Args:
        model_cfg: Model configuration (OmegaConf DictConfig).
        trainer: PyTorch Lightning trainer instance.
        restore_path: Path to the pretrained ``.nemo`` checkpoint.
        peft_cfg: Optional PEFT configuration for LoRA adapters.

    Returns:
        Initialized ``MegatronGPTReinforceActorModel`` instance.

    Example:
        >>> from omegaconf import OmegaConf
        >>> cfg = OmegaConf.load("config/default.yaml")
        >>> actor = load_reinforce_actor(cfg.model, trainer, cfg.pretrained_checkpoint.restore_from_path)
    """
    from nemo_aligner.models.nlp.gpt.megatron_gpt_reinforce_actor import (
        MegatronGPTReinforceActorModel,
    )
    from nemo_aligner.utils.train_script_utils import init_peft
    from nemo_aligner.utils.utils import load_from_nemo

    ptl_model = load_from_nemo(
        MegatronGPTReinforceActorModel,
        model_cfg,
        trainer,
        strict=True,
        restore_path=restore_path,
    )

    if peft_cfg is not None:
        init_peft(ptl_model, peft_cfg)

    logger.info(
        f"Loaded REINFORCE actor from {restore_path} "
        f"(seq_length={model_cfg.get('encoder_seq_length', 'unknown')})"
    )

    return ptl_model
