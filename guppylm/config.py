"""GuppyLM configuration."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class GuppyConfig:
    vocab_size: int = 4096
    max_seq_len: int = 128
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    ffn_hidden: int = 768
    dropout: float = 0.1

    # Special tokens
    pad_id: int = 0
    bos_id: int = 1  # <|im_start|>
    eos_id: int = 2  # <|im_end|>


@dataclass
class TrainConfig:
    batch_size: int = 32
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 200
    max_steps: int = 20000
    eval_interval: int = 200
    log_interval: int = 100
    save_interval: int = 500
    grad_clip: float = 1.0
    device: str = "auto"
    seed: int = 42
    data_dir: str = "data"
    output_dir: str = "checkpoints"
    init_checkpoint: Optional[str] = None


@dataclass
class QatConfig:
    """Quantization-aware training recipe, applied with torchao (see guppylm/qat.py).

    mode: "eager" (torchao `quantize_` swaps in fake-quantized modules) or "graph" (torchao PT2E:
    `torch.export` + `prepare_qat_pt2e`/`convert_pt2e`, int8 only);
    strategy: a preset name or an "[act+]weight[/granularity]" spec such as "int8-dyn+int4/group32";
    group_size: overrides the group size of per-group weight quantization;
    exclude: comma-separated module names kept in full precision;
    embeddings: also fake-quantize the embedding tables (eager mode only);
    range_learning: learn weight scales/zero-points instead of recomputing them each step (eager mode only).
    """

    mode: str = "eager"
    strategy: str = "int8-dynamic-int4-weight"
    group_size: Optional[int] = None
    exclude: str = "lm_head"
    embeddings: bool = False
    range_learning: bool = False
