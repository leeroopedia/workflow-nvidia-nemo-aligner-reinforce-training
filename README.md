# NVIDIA NeMo Aligner REINFORCE Training

> REINFORCE-based RLHF alignment for language models — a simpler alternative to PPO that eliminates the critic network while achieving competitive alignment quality.

## Overview

### What is this?

This workflow aligns a language model with human preferences using the REINFORCE algorithm. After a model has been fine-tuned on instructions (SFT) and a reward model has been trained on human preference data, REINFORCE optimizes the model's policy to generate responses that score highly according to the reward model, while staying close to the original model via a KL divergence penalty.

### Why use this?

Standard RLHF with PPO requires four models running simultaneously: the actor (policy), the critic (value network), the reward model, and the reference policy. REINFORCE simplifies this to three by removing the critic network entirely. The reward signal is used directly for policy gradient estimation, with the RLOO (REINFORCE Leave-One-Out) technique providing variance reduction by using other samples in the batch as a baseline. This approach was used to train [Llama-3.1-Nemotron-70B-Instruct](https://huggingface.co/nvidia/Llama-3.1-Nemotron-70B-Instruct), demonstrating its effectiveness at scale.

### When to use this?

Choose REINFORCE over PPO when:
- You want a simpler RLHF architecture with fewer moving parts
- You have limited GPU resources (no critic network needed)
- You want less configuration complexity while still achieving strong alignment

**Example use cases:**
- Aligning an instruction-tuned LLM to generate more helpful, harmless, and honest responses
- Fine-tuning a domain-specific model to follow user preferences
- Producing a production-ready aligned model from an SFT checkpoint and reward model

**Prerequisites from earlier pipeline stages:**
- A supervised fine-tuned (SFT) model checkpoint (`.nemo` format)
- A trained reward model checkpoint (`.nemo` format)
- A prompt-only dataset (JSONL) for training

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPUs (8+ GPUs recommended, tested on A100/H100)
- CUDA 12.0+
- [NVIDIA NeMo Framework](https://github.com/NVIDIA/NeMo) >= 1.20.0
- [NeMo Aligner](https://github.com/NVIDIA/NeMo-Aligner) >= 0.4.0

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-nemo-aligner-reinforce-training.git
cd workflow-nvidia-nemo-aligner-reinforce-training
pip install -r requirements.txt
```

### Basic Usage

The workflow runs as two processes: a reward model server and the actor training process.

**1. Start the reward model server:**

```bash
python scripts/serve_reward_model.py \
    rm_model_file=/path/to/reward_model.nemo
```

**2. Start REINFORCE training (in a separate terminal/process):**

```bash
python scripts/train.py \
    pretrained_checkpoint.restore_from_path=/path/to/sft_model.nemo \
    model.data.data_prefix=/path/to/prompts.jsonl
```

---

## Project Structure

```
workflow-nvidia-nemo-aligner-reinforce-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Full training configuration
│   ├── inference_rm.yaml         # Reward model server config
│   └── experiments/
│       └── llama_7b.yaml         # Llama 7B experiment overrides
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── prompt_dataset.py     # Prompt dataset loading
│   │   └── collation.py          # Batch collation functions
│   ├── models/
│   │   ├── __init__.py
│   │   └── reinforce_actor.py    # Actor model config and loading
│   ├── training/
│   │   ├── __init__.py
│   │   └── reinforce_trainer.py  # Training loop orchestration
│   ├── serving/
│   │   ├── __init__.py
│   │   ├── reward_server.py      # RM server wrapper
│   │   └── rm_client.py          # RM client wrapper
│   └── utils/
│       ├── __init__.py
│       ├── checkpoint.py         # Checkpoint management
│       └── distributed.py        # Distributed training setup
├── scripts/
│   ├── train.py                  # Main training entry point
│   ├── serve_reward_model.py     # RM server entry point
│   ├── prepare_data.py           # Data preparation utility
│   └── validate.py               # Pre-flight validation checks
└── tests/
    ├── __init__.py
    └── test_data.py              # Data loading tests
```

**Why this structure?** This is an ML training workflow with a client-server architecture (actor ↔ reward model). The code is organized by responsibility: `data/` handles prompt loading, `models/` handles actor configuration, `training/` handles the REINFORCE loop, and `serving/` handles the reward model server. The `scripts/` directory provides clear entry points, and `config/` centralizes all hyperparameters with Hydra-based overrides.

---

## Configuration

All configuration is managed via YAML files with [Hydra](https://hydra.cc/) for hierarchical overrides.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `trainer.reinforce.initial_policy_kl_penalty` | KL penalty against reference policy | `0.01` |
| `trainer.reinforce.num_rollouts_per_prompt` | Rollouts per prompt for RLOO baseline | `4` |
| `trainer.reinforce.gradient_clip_val` | Gradient norm clipping | `1.0` |
| `trainer.reinforce.val_check_interval` | Validate every N steps | `10` |
| `trainer.reinforce.save_interval` | Checkpoint every N steps | `10` |
| `model.reinforce.rollout_micro_batch_size` | Generation micro batch size | `8` |
| `model.reinforce.num_rollout_samples` | Total rollout samples per step | `512` |
| `model.global_batch_size` | Training global batch size | `64` |
| `model.optim.lr` | Learning rate | `9e-7` |
| `model.reinforce.sampling_params.temperature` | Sampling temperature | `1.0` |
| `model.reinforce.length_params.max_length` | Max generated tokens | `encoder_seq_length / 2` |
| `model.reinforce.offload_adam_states` | Offload optimizer to CPU during generation | `true` |
| `trainer.reinforce.trt_llm.enable` | Use TensorRT-LLM for generation | `false` |
| `remote_rm.reward_model.port` | Reward model server port | `5555` |

### Override via CLI

```bash
python scripts/train.py \
    trainer.reinforce.initial_policy_kl_penalty=0.02 \
    model.global_batch_size=128 \
    model.optim.lr=5e-7
```

### Use an experiment config

```bash
python scripts/train.py --config-name experiments/llama_7b \
    pretrained_checkpoint.restore_from_path=/path/to/model.nemo \
    model.data.data_prefix=/path/to/prompts.jsonl
```

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Prepare prompt data

Create a JSONL file with prompts (no responses). The format should match the template used during SFT training:

```json
{"prompt": "Human: What is the capital of France?\n\nAssistant:"}
{"prompt": "Human: Explain quantum computing in simple terms.\n\nAssistant:"}
```

Use the data preparation script for format conversion:

```bash
# Convert from Anthropic HH-RLHF format
python scripts/prepare_data.py \
    --input hh_rlhf_data.jsonl \
    --output train_prompts.jsonl \
    --val-output val_prompts.jsonl \
    --val-split 0.05 \
    --format hh-rlhf
```

#### Step 2: Launch the reward model server

The reward model server runs as a separate process and must be started first:

```bash
python scripts/serve_reward_model.py \
    rm_model_file=/path/to/reward_model.nemo \
    inference.port=5555 \
    trainer.devices=8
```

The server loads the reward model, freezes its weights, and exposes a PyTriton HTTP endpoint.

#### Step 3: Launch REINFORCE training

Start the actor training process, pointing it to the reward model server:

```bash
python scripts/train.py \
    pretrained_checkpoint.restore_from_path=/path/to/sft_model.nemo \
    model.data.data_prefix=/path/to/prompts.jsonl \
    remote_rm.reward_model.ip=localhost \
    remote_rm.reward_model.port=5555 \
    trainer.num_nodes=4 \
    trainer.devices=8
```

#### Step 4: Monitor training

Key metrics to watch:
- **`rewards`**: Mean reward should increase over training
- **`init_policy_kl`**: KL divergence from reference policy — should stay bounded
- **`actor_loss`**: Policy gradient loss

Enable Weights & Biases logging:

```bash
python scripts/train.py \
    ... \
    exp_manager.create_wandb_logger=true \
    exp_manager.wandb_logger_kwargs.project=my_reinforce_run
```

#### Step 5: Use the aligned model

After training, the checkpoint is saved in NeMo format at the experiment directory. Load it for inference using standard NeMo tools.

### Advanced Options

#### TensorRT-LLM acceleration

Enable TRT-LLM to accelerate response generation during rollout:

```bash
python scripts/train.py \
    ... \
    trainer.reinforce.trt_llm.enable=true \
    trainer.reinforce.trt_llm.model_type=llama
```

#### LoRA / PEFT

Use parameter-efficient fine-tuning to reduce memory requirements:

```bash
python scripts/train.py \
    ... \
    model.peft.peft_scheme=lora \
    model.peft.lora_tuning.adapter_dim=32 \
    model.peft.lora_tuning.target_modules='[attention_qkv]'
```

#### Multi-node training with Slurm

For multi-node training, launch the reward model server and actor training as separate Slurm jobs using a heterogeneous job (`--hetjob`):

```bash
# Example Slurm submission
srun --het-group=0 python scripts/serve_reward_model.py ... &
srun --het-group=1 python scripts/train.py ...
```

#### Flask-based load balancing

When generation lengths vary across data parallel ranks, enable load balancing:

```bash
python scripts/train.py \
    ... \
    trainer.reinforce.batch_iterator.use_flask=true \
    trainer.reinforce.batch_iterator.port=5557
```

### Pre-flight validation

Run checks before starting training:

```bash
python scripts/validate.py \
    --checkpoint /path/to/sft_model.nemo \
    --data /path/to/prompts.jsonl \
    --rm-host localhost \
    --rm-port 5555
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Code Style

This project follows the NeMo codebase conventions with type hints, docstrings, and logging throughout.

---

## Architecture

The REINFORCE training loop alternates between two phases:

```
┌─────────────────────────────────────────────────────┐
│                  ROLLOUT PHASE                       │
│                                                     │
│  Prompts ──► Actor generates responses              │
│                    │                                │
│                    ▼                                │
│  Responses ──► Reward Model Server ──► Rewards      │
│                    │                                │
│  Responses ──► Log probability computation          │
│  Responses ──► Reference policy log probs (for KL)  │
└─────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────┐
│               TRAINING PHASE                         │
│                                                     │
│  reward_with_kl = reward - kl_penalty * KL          │
│  baseline = RLOO(rewards)                           │
│  loss = -log_prob * (reward_with_kl - baseline)     │
│                    │                                │
│                    ▼                                │
│  Gradient clipping ──► Optimizer step               │
└─────────────────────────────────────────────────────┘
```

The actor offloads Adam optimizer states to CPU during the rollout phase to free GPU memory for generation, then reloads them for the training phase.

---

## References

- [NeMo-Aligner Repository](https://github.com/NVIDIA/NeMo-Aligner) — Source implementation
- [NeMo Aligner REINFORCE User Guide](https://docs.nvidia.com/nemo-framework/user-guide/latest/modelalignment/reinforce.html) — Official documentation
- [NeMo-Aligner: Scalable Toolkit for Efficient Model Alignment](https://arxiv.org/abs/2405.01481) — Technical paper
- [REINFORCE Algorithm (Williams, 1992)](https://link.springer.com/article/10.1007/BF00992696) — Original REINFORCE paper

---

## License

This workflow is provided under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), consistent with the NeMo-Aligner source project.
