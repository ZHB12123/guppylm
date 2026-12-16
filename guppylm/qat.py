"""Quantization-aware training (QAT) for GuppyLM, built on torchao.

A quantization strategy is a short spec string:

    [<activation>+]<weight dtype>[/<granularity>]

    int4/group32                         int4 weights with one scale per group of 32 inputs, fp32 activations
    int8/rowwise                         int8 weights with one scale per output row (alias: channel)
    int8/tensorwise                      int8 weights with one scale for the whole tensor
    int8-dyn+int4/group32                dynamic int8 activations + int4 per-group weights (W4A8)
    int8-dyn-tensorwise+int8/tensorwise  dynamic int8 activations and int8 weights, one scale per tensor
    fp8-dyn-rowwise+fp8/rowwise          dynamic fp8 activations and fp8 weights with one scale per row

Weight dtypes are int2..int8 (symmetric) and uint2..uint8 (asymmetric) with `tensorwise`,
`rowwise` or `group<N>` granularity (sub-byte dtypes need groups), or fp8 with `tensorwise` or
`rowwise`. Activations are `int8-dyn` or `fp8-dyn`, optionally with their own `-tensorwise` /
`-rowwise` granularity; for activations `rowwise` means one scale per token. Without an explicit
granularity activations follow the weights, falling back to `rowwise`. PRESETS maps friendlier
names such as `int8-dynamic-int4-weight` onto these specs.

Torchao's `quantize_` swaps the selected `nn.Linear`/`nn.Embedding` modules for fake-quantized
ones that round weights and activations in the forward pass, with a straight-through gradient in
the backward pass. Training must call `prepare_qat` before building the optimizer; inference
re-applies it so a QAT checkpoint reproduces its fake-quantized numerics.
"""

import re
from dataclasses import dataclass, replace
from typing import Optional

import torch
import torch.nn as nn

from .config import QatConfig

__all__ = [
    "PRESETS",
    "Strategy",
    "build_qat_config",
    "describe_qat",
    "parse_strategy",
    "prepare_qat",
    "resolve_strategy",
    "resolved",
    "selected_modules",
]

PRESETS = {
    "int8-weight-only": "int8/rowwise",
    "int4-weight-only": "int4/group32",
    "int8-dynamic-int8-weight": "int8-dyn+int8/rowwise",
    "int8-dynamic-int4-weight": "int8-dyn+int4/group32",
    "int8-tensorwise-dynamic-int8-weight": "int8-dyn-tensorwise+int8/tensorwise",
    "fp8-weight-only": "fp8/rowwise",
    "fp8-dynamic-fp8-weight": "fp8-dyn+fp8/rowwise",
}
DEFAULT_GROUP_SIZE = 32
GRANULARITY_ALIASES = {
    "tensor": "tensorwise", "per-tensor": "tensorwise",
    "row": "rowwise", "channel": "rowwise", "per-row": "rowwise", "per-channel": "rowwise",
}
_SPEC_RE = re.compile(
    r"^(?:(?P<act>int8-dyn|fp8-dyn)(?:-(?P<act_gran>tensorwise|rowwise))?\+)?"
    r"(?P<dtype>u?int[2-8]|fp8)(?:/(?P<gran>[a-z0-9-]+))?$"
)


@dataclass(frozen=True)
class Strategy:
    """A parsed strategy spec.

    `activation` is None, "int8-dyn" or "fp8-dyn"; `activation_granularity` is "tensorwise",
    "rowwise" or None (unspecified); `granularity` is "tensorwise", "rowwise" or "group" with the
    size in `group_size`.
    """

    activation: Optional[str]
    activation_granularity: Optional[str]
    dtype: str
    granularity: str
    group_size: Optional[int]


def _torchao():
    """Import the torchao pieces used here; torchao is an optional dependency."""
    try:
        from torchao.quantization import granularity, qat
    except ImportError as e:
        raise ImportError(
            "QAT requires torchao, install it with: pip install 'torchao>=0.18,<0.19'"
        ) from e
    return qat, granularity


def resolve_strategy(strategy: str, group_size: Optional[int] = None) -> str:
    """Expand presets and aliases, fill in weight defaults and validate; return the canonical spec."""
    spec = PRESETS.get(strategy, strategy).strip().lower()
    match = _SPEC_RE.match(spec)
    if not match:
        presets = ", ".join(sorted(PRESETS))
        raise ValueError(
            f"Unknown QAT strategy '{strategy}'. Use a preset ({presets}) or a spec such as "
            "'int4/group32', 'int8/rowwise', 'int8-dyn-tensorwise+int8/tensorwise' or 'fp8-dyn+fp8/rowwise'"
        )
    dtype, gran = match["dtype"], match["gran"]
    if gran is None or gran == "group":
        gran = "group" if dtype not in ("int8", "uint8", "fp8") else "rowwise"
    if gran.startswith("group"):
        size = int(gran[5:] or DEFAULT_GROUP_SIZE)
        if group_size is not None:
            size = group_size
        if size < 2:
            raise ValueError(f"group_size must be at least 2, got {size}")
        gran = f"group{size}"
    else:
        if group_size is not None:
            raise ValueError(
                f"group_size only applies to per-group weights, but '{spec}' uses '{gran}' granularity"
            )
        gran = GRANULARITY_ALIASES.get(gran, gran)
        if gran not in ("tensorwise", "rowwise"):
            raise ValueError(f"Unknown weight granularity '{match['gran']}' in '{strategy}'")
        if dtype not in ("int8", "uint8", "fp8"):
            raise ValueError(f"Granularity '{gran}' needs int8, uint8 or fp8 weights, got {dtype}")
    act, act_gran = match["act"], match["act_gran"]
    activation = f"{act}-{act_gran}+" if act_gran else f"{act}+" if act else ""
    return f"{activation}{dtype}/{gran}"


def parse_strategy(spec: str) -> Strategy:
    """Parse a canonical spec."""
    match = _SPEC_RE.match(spec)
    gran = match["gran"]
    return Strategy(
        activation=match["act"],
        activation_granularity=match["act_gran"],
        dtype=match["dtype"],
        granularity="group" if gran.startswith("group") else gran,
        group_size=int(gran[5:]) if gran.startswith("group") else None,
    )


def resolved(qc: QatConfig) -> QatConfig:
    """Return `qc` with a canonical, fully explicit strategy, ready to be saved.

    An activation without an explicit granularity takes the weight granularity when that is
    `tensorwise` or `rowwise`, otherwise `rowwise` (per-token).
    """
    spec = resolve_strategy(qc.strategy, qc.group_size)
    strategy = parse_strategy(spec)
    if strategy.activation is not None and strategy.activation_granularity is None:
        gran = strategy.granularity if strategy.granularity in ("tensorwise", "rowwise") else "rowwise"
        spec = f"{strategy.activation}-{gran}+{spec.split('+', 1)[1]}"
    return replace(qc, strategy=spec, group_size=None)


def _excluded(qc: QatConfig):
    return {name.strip() for name in qc.exclude.split(",") if name.strip()}


def selected_modules(model: nn.Module, qc: QatConfig):
    """The `(name, module)` pairs a strategy fake-quantizes.

    Every `nn.Linear` whose name is not excluded and, when `embeddings` is set, every `nn.Embedding`.
    """
    exclude = _excluded(qc)
    return [
        (name, module) for name, module in model.named_modules()
        if (isinstance(module, nn.Linear) and name not in exclude)
        or (qc.embeddings and isinstance(module, nn.Embedding))
    ]


def prepare_qat(model: nn.Module, qc: QatConfig, device=None) -> nn.Module:
    """Apply the QAT strategy `qc` to `model` in place; call it before building the optimizer."""
    device = torch.device(device) if device is not None else next(model.parameters()).device
    return _prepare_eager_qat(model, qc, device)


def describe_qat(model: nn.Module, qc: QatConfig) -> str:
    """Summarize what `prepare_qat` did to `model`."""
    parts = [f"QAT {resolved(qc).strategy}"]
    api, _ = _torchao()
    linears = sum(isinstance(m, api.FakeQuantizedLinear) for m in model.modules())
    embeddings = sum(isinstance(m, api.FakeQuantizedEmbedding) for m in model.modules())
    parts[0] += f": {linears} linear layer(s) fake-quantized"
    if embeddings:
        parts.append(f"{embeddings} embedding(s) fake-quantized")
    if qc.range_learning:
        parts.append("weight range learning")
    if any(getattr(m, "cpu_cast", False) for m in model.modules()):
        parts.append("float8 rounding on CPU (device has no float8 support)")
    if qc.exclude:
        parts.append(f"{qc.exclude} kept in fp32")
    return ", ".join(parts)


def build_qat_config(qc: QatConfig):
    """Return the torchao eager mode `QATConfig` (prepare step) that fake-quantizes according to `qc`.

    torchao has no tensorwise integer fake quantizer, so those are requested with a per-row
    placeholder here and replaced by `_make_tensorwise` after `quantize_`.
    """
    api, granularity = _torchao()
    s = parse_strategy(resolved(qc).strategy)
    if s.dtype == "fp8":
        if qc.range_learning:
            raise ValueError("range learning is only supported for integer weights")
        weight_config = api.Float8FakeQuantizeConfig(granularity=_float8_granularity(s.granularity, granularity))
    else:
        if s.granularity == "group":
            weight_granularity = granularity.PerGroup(s.group_size)
        else:
            weight_granularity = granularity.PerAxis(0)
        weight_config = api.IntxFakeQuantizeConfig(
            getattr(torch, s.dtype),
            weight_granularity,
            is_symmetric=s.dtype.startswith("int"),
            is_dynamic=not qc.range_learning,
            range_learning=qc.range_learning,
        )
    if s.activation == "int8-dyn":
        if s.activation_granularity == "rowwise":
            activation_config = api.IntxFakeQuantizeConfig(torch.int8, "per_token", is_symmetric=False)
        else:
            activation_config = api.IntxFakeQuantizeConfig(torch.int8, granularity.PerAxis(0), is_symmetric=False)
    elif s.activation == "fp8-dyn":
        activation_config = api.Float8FakeQuantizeConfig(
            granularity=_float8_granularity(s.activation_granularity, granularity)
        )
    else:
        activation_config = None
    return api.QATConfig(
        activation_config=activation_config, weight_config=weight_config, step="prepare"
    )


def _float8_granularity(name, granularity):
    return granularity.PerTensor() if name == "tensorwise" else granularity.PerRow()


def _tensorwise_fake_quantizer_class():
    """An `IntxFakeQuantizer` using one scale for the whole tensor, for the tensorwise strategies."""
    api, _ = _torchao()
    from torchao.quantization.quant_primitives import (
        _DTYPE_TO_QVALUE_BOUNDS,
        _fake_quantize_affine,
        choose_qparams_affine,
    )

    class TensorwiseFakeQuantizer(api.IntxFakeQuantizer):
        tensorwise = True

        def forward(self, x):
            if not self.enabled:
                return x
            if self.config.range_learning and not self._initialized and (
                self.scale is None or self.zero_point is None
            ):
                raise ValueError(
                    "Scales and zero points must be initialized for range learning. Please call "
                    "`initialize_fake_quantizers` before initializing the optimizer."
                )
            qmin, qmax = _DTYPE_TO_QVALUE_BOUNDS[self.config.dtype]
            if self._should_compute_qparams():
                self.scale, self.zero_point = choose_qparams_affine(
                    x,
                    mapping_type=self.config.mapping_type,
                    block_size=x.shape,
                    target_dtype=self.config.dtype,
                    quant_min=qmin,
                    quant_max=qmax,
                    eps=self.config.eps,
                    scale_dtype=self.config.scale_precision,
                    zero_point_dtype=self.config.zero_point_precision,
                )
                self.zero_point = self.zero_point.to(self.config.zero_point_precision)
                self._maybe_update_qparams_for_range_learning()
            return _fake_quantize_affine(
                x, x.shape, self.scale, self.zero_point, self.config.dtype, qmin, qmax,
                self.config.zero_point_domain,
            )

    return TensorwiseFakeQuantizer


def _make_tensorwise(model: nn.Module, attribute: str):
    """Replace the integer fake quantizers stored under `attribute` with tensorwise ones."""
    api, _ = _torchao()
    tensorwise = _tensorwise_fake_quantizer_class()
    for module in model.modules():
        quantizer = getattr(module, attribute, None)
        if isinstance(quantizer, api.IntxFakeQuantizer) and not getattr(quantizer, "tensorwise", False):
            setattr(module, attribute, tensorwise(quantizer.config))


def _prepare_eager_qat(model: nn.Module, qc: QatConfig, device) -> nn.Module:
    api, _ = _torchao()
    from torchao.quantization import quantize_

    qc = resolved(qc)
    s = parse_strategy(qc.strategy)
    exclude = _excluded(qc)

    def select_linear(module, fqn):
        return isinstance(module, nn.Linear) and fqn not in exclude

    def select_embedding(module, fqn):
        return qc.embeddings and isinstance(module, nn.Embedding)

    targets = [m for _, m in selected_modules(model, qc)]
    if not targets:
        raise ValueError(
            f"QAT strategy '{qc.strategy}' selected no modules; check --qat-exclude ({qc.exclude!r})"
        )
    if s.group_size:
        widths = sorted({m.weight.shape[1] for m in targets if m.weight.shape[1] % s.group_size})
        if widths:
            raise ValueError(
                f"group_size {s.group_size} must divide the input width of every quantized layer; "
                f"incompatible widths: {widths}"
            )

    quantize_(model, build_qat_config(qc), filter_fn=select_linear)
    if qc.embeddings:
        quantize_(model, build_qat_config(replace(qc, strategy=qc.strategy.split("+")[-1])), filter_fn=select_embedding)
    if s.dtype != "fp8" and s.granularity == "tensorwise":
        _make_tensorwise(model, "weight_fake_quantizer")
    if s.activation == "int8-dyn" and s.activation_granularity == "tensorwise":
        _make_tensorwise(model, "activation_fake_quantizer")
    if qc.range_learning:
        example = torch.zeros((1, 1), dtype=torch.long, device=device)
        api.initialize_fake_quantizers(model, (example,))
    _use_cpu_float8_where_unsupported(model, device)
    return model


def _float8_supported(device) -> bool:
    try:
        torch.zeros(1, device=device).to(torch.float8_e4m3fn)
    except (RuntimeError, TypeError):
        return False
    return True


def _use_cpu_float8_where_unsupported(model: nn.Module, device) -> bool:
    """Swap in a CPU-rounding float8 fake quantizer where float8 is unsupported (e.g. MPS)."""
    api, _ = _torchao()
    if not any(isinstance(m, api.Float8FakeQuantizer) for m in model.modules()):
        return False
    if _float8_supported(device):
        return False

    from torchao.quantization.quant_primitives import (
        _choose_scale_float8,
        _dequantize_affine_float8,
        _quantize_affine_float8,
    )
    from torchao.quantization.utils import get_block_size

    class CpuCastFloat8FakeQuantizer(api.Float8FakeQuantizer):
        """Bit-identical to torchao's Float8FakeQuantizer, rounding through float8 on CPU."""

        cpu_cast = True

        def forward(self, x):
            if not self.enabled:
                return x
            x_cpu = x.detach().to("cpu")
            block_size = get_block_size(x_cpu.shape, self.config.granularity)
            scale = _choose_scale_float8(
                x_cpu,
                block_size,
                self.config.dtype,
                hp_value_lb=self.config.hp_value_lb,
                hp_value_ub=self.config.hp_value_ub,
            )
            dq = _dequantize_affine_float8(
                _quantize_affine_float8(x_cpu, scale, self.config.dtype), scale, x.dtype
            )
            return dq.to(x.device) + (x - x.detach())

    def swap(module):
        for name in ("activation_fake_quantizer", "weight_fake_quantizer"):
            quantizer = getattr(module, name, None)
            if type(quantizer) is api.Float8FakeQuantizer:
                setattr(module, name, CpuCastFloat8FakeQuantizer(quantizer.config))

    model.apply(swap)
    return True
