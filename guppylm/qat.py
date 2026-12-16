"""Quantization-aware training (QAT) for GuppyLM, built on torchao.

A quantization strategy is a short spec string:

    [<activation>+]<weight dtype>[/<granularity>]

    int4/group32                         int4 weights with one scale per group of 32 inputs, fp32 activations
    int8/rowwise                         int8 weights with one scale per output row (alias: channel)
    int8/tensorwise                      int8 weights with one scale for the whole tensor
    int8-dyn+int4/group32                dynamic int8 activations + int4 per-group weights (W4A8)
    int8-dyn-tensorwise+int8/tensorwise  dynamic int8 activations and int8 weights, one scale per tensor
    int8-static+int8/rowwise             static int8 per-tensor activations + int8 weights (graph mode only)
    fp8-dyn-rowwise+fp8/rowwise          dynamic fp8 activations and fp8 weights with one scale per row

Weight dtypes are int2..int8 (symmetric) and uint2..uint8 (asymmetric) with `tensorwise`,
`rowwise` or `group<N>` granularity (sub-byte dtypes need groups), or fp8 with `tensorwise` or
`rowwise`. Activations are `int8-dyn`, `int8-static` (graph mode only) or `fp8-dyn`, optionally
with their own `-tensorwise` / `-rowwise` granularity; for activations `rowwise` means one scale
per token. Without an explicit granularity activations follow the weights, falling back to
`rowwise` in eager mode and `tensorwise` in graph mode. PRESETS maps friendlier names such as
`int8-dynamic-int4-weight` onto these specs.

`QatConfig.mode` selects how a strategy is applied:

    eager  torchao `quantize_` swaps the selected `nn.Linear`/`nn.Embedding` modules for
           fake-quantized ones that round weights and activations in the forward pass, with a
           straight-through gradient in the backward pass. Every spec above is supported except
           `int8-static` and activations are always quantized dynamically.
    graph  torchao PT2E: `torch.export` captures the model, `prepare_qat_pt2e` inserts fake-quant
           nodes for the `aten.linear` ops and `convert_pt2e` turns the trained graph into a real
           quantize/dequantize graph. Only int8 weights with `rowwise` or `tensorwise`
           granularity and optional int8 per-tensor activations are supported.

Training must call `prepare_qat` before building the optimizer; inference re-applies it so a QAT
checkpoint reproduces its quantized numerics.
"""

import re
from dataclasses import dataclass, replace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import QatConfig
from .model import GuppyLM

MODES = ("eager", "graph")
PRESETS = {
    "int8-weight-only": "int8/rowwise",
    "int4-weight-only": "int4/group32",
    "int8-dynamic-int8-weight": "int8-dyn+int8/rowwise",
    "int8-dynamic-int4-weight": "int8-dyn+int4/group32",
    "int8-tensorwise-dynamic-int8-weight": "int8-dyn-tensorwise+int8/tensorwise",
    "int8-static-int8-weight": "int8-static+int8/rowwise",
    "fp8-weight-only": "fp8/rowwise",
    "fp8-dynamic-fp8-weight": "fp8-dyn+fp8/rowwise",
}
DEFAULT_GROUP_SIZE = 32
GRANULARITY_ALIASES = {
    "tensor": "tensorwise", "per-tensor": "tensorwise",
    "row": "rowwise", "channel": "rowwise", "per-row": "rowwise", "per-channel": "rowwise",
}
_SPEC_RE = re.compile(
    r"^(?:(?P<act>int8-static|int8-dyn|fp8-dyn)(?:-(?P<act_gran>tensorwise|rowwise))?\+)?"
    r"(?P<dtype>u?int[2-8]|fp8)(?:/(?P<gran>[a-z0-9-]+))?$"
)


@dataclass(frozen=True)
class Strategy:
    """A parsed strategy spec.

    `activation` is None, "int8-dyn", "int8-static" or "fp8-dyn"; `activation_granularity` is
    "tensorwise", "rowwise" or None (unspecified); `granularity` is "tensorwise", "rowwise" or
    "group" with the size in `group_size`.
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
    if act == "int8-static" and act_gran == "rowwise":
        raise ValueError("int8-static activations are always per tensor; use 'int8-static'")
    if act == "int8-static":
        act_gran = None
    activation = f"{act}-{act_gran}+" if act_gran else f"{act}+" if act else ""
    return f"{activation}{dtype}/{gran}"


def parse_strategy(spec: str) -> Strategy:
    """Parse a canonical spec."""
    match = _SPEC_RE.match(spec)
    gran = match["gran"]
    return Strategy(
        activation=match["act"],
        activation_granularity=match["act_gran"] if match["act"] not in (None, "int8-static") else None,
        dtype=match["dtype"],
        granularity="group" if gran.startswith("group") else gran,
        group_size=int(gran[5:]) if gran.startswith("group") else None,
    )


def resolved(qc: QatConfig) -> QatConfig:
    """Return `qc` with a canonical, fully explicit strategy, ready to be saved.

    An activation without an explicit granularity takes the weight granularity when that is
    `tensorwise` or `rowwise` and the mode supports it, otherwise `rowwise` in eager mode and
    `tensorwise` in graph mode.
    """
    if qc.mode not in MODES:
        raise ValueError(f"Unknown QAT mode '{qc.mode}', expected one of {MODES}")
    spec = resolve_strategy(qc.strategy, qc.group_size)
    strategy = parse_strategy(spec)
    if strategy.activation not in (None, "int8-static") and strategy.activation_granularity is None:
        gran = strategy.granularity if strategy.granularity in ("tensorwise", "rowwise") else None
        if gran is None or (qc.mode == "graph" and gran == "rowwise"):
            gran = "tensorwise" if qc.mode == "graph" else "rowwise"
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


def prepare_qat(model: nn.Module, qc: QatConfig, device=None, calibrate_on=None) -> nn.Module:
    """Apply the QAT strategy `qc` to `model`; call it before building the optimizer.

    Returns the model to train and evaluate: `model` itself, fake-quantized in place, in eager
    mode, or a `GraphQATModel` wrapping the prepared graph in graph mode. `calibrate_on` (an
    iterable of `(x, y)` batches) primes graph mode activation statistics so that evaluating the
    model before any training step is meaningful.
    """
    device = torch.device(device) if device is not None else next(model.parameters()).device
    if qc.mode == "eager":
        return _prepare_eager_qat(model, qc, device)
    if qc.mode == "graph":
        qat_model = _prepare_graph_qat(model, qc, device)
        if calibrate_on is not None:
            qat_model.calibrate(calibrate_on)
        return qat_model
    raise ValueError(f"Unknown QAT mode '{qc.mode}', expected one of {MODES}")


def describe_qat(model: nn.Module, qc: QatConfig) -> str:
    """Summarize what `prepare_qat` did to `model`."""
    parts = [f"QAT {resolved(qc).strategy} ({qc.mode} mode)"]
    if isinstance(model, GraphQATModel):
        weights = [
            n for n in model.graph.graph.nodes
            if n.op == "call_module" and str(n.target).startswith("activation_post_process")
            and n.args and n.args[0].op == "get_attr"
        ]
        parts[0] += f": {len(weights)} linear layer(s) fake-quantized"
    else:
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
    if s.activation == "int8-static":
        raise ValueError("int8-static activations are only supported in graph mode (--qat-mode graph)")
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


class GraphQATModel(nn.Module):
    """GuppyLM-compatible model whose forward runs a torchao PT2E (graph mode) QAT graph.

    `graph` is the GraphModule from `torch.export.export(...).module()` after `prepare_qat_pt2e`
    (trainable, fake-quantized) or `convert_pt2e` (quantized). State dicts are those of the graph,
    so the weights keep their `GuppyLM` names and the fake-quant statistics are saved with them.
    `tied_weights` lists groups of parameter names that share one tensor (e.g. the embedding and
    `lm_head`); graph rewrites may drop all but one name from the state dict, so it is restored.
    With `dynamic` activations the scales come from the batch being processed, so the activation
    statistics are refreshed in eval mode as well.
    """

    generate = GuppyLM.generate
    param_count = GuppyLM.param_count
    param_summary = GuppyLM.param_summary

    def __init__(self, config, graph, dynamic=False, tied_weights=()):
        super().__init__()
        self.config = config
        self.graph = graph
        self.dynamic = dynamic
        self.tied_weights = tuple(tied_weights)

    def forward(self, idx, targets=None):
        logits = self.graph(idx)[0]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=self.config.pad_id,
            )
        return logits, loss

    def train(self, mode=True):
        self.graph.train(mode)
        self._observe(mode or self.dynamic)
        return self

    def calibrate(self, batches):
        """Update the activation statistics from `(x, y)` batches without changing weights."""
        self.eval()
        self._observe(True)
        device = next(self.graph.parameters()).device
        with torch.no_grad():
            for x, _ in batches:
                self.graph(x.to(device))
        self.eval()

    def _observe(self, enabled):
        from torchao.quantization.pt2e.fake_quantize import (
            disable_observer,
            enable_fake_quant,
            enable_observer,
        )

        self.graph.apply(enable_fake_quant)
        self.graph.apply(enable_observer if enabled else disable_observer)

    def state_dict(self, *args, **kwargs):
        state = self.graph.state_dict(*args, **kwargs)
        for names in self.tied_weights:
            present = [name for name in names if name in state]
            for name in names:
                if present:
                    state[name] = state[present[0]]
        return state

    def load_state_dict(self, *args, **kwargs):
        return self.graph.load_state_dict(*args, **kwargs)


def convert_qat(model: GraphQATModel) -> GraphQATModel:
    """Turn a prepared graph mode QAT model into a real quantize/dequantize graph (PT2E convert).

    The prepared graph is converted in place, so `model` must not be used afterwards.
    """
    from torchao.quantization.pt2e import allow_exported_model_train_eval
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e

    if not isinstance(model, GraphQATModel):
        raise TypeError("convert_qat expects a graph mode QAT model")
    model.eval()
    graph = convert_pt2e(model.graph)
    allow_exported_model_train_eval(graph)
    return GraphQATModel(model.config, graph)


def _prepare_graph_qat(model: GuppyLM, qc: QatConfig, device) -> GraphQATModel:
    from torchao.quantization.pt2e import allow_exported_model_train_eval
    from torchao.quantization.pt2e.quantize_pt2e import prepare_qat_pt2e

    quantizer = _graph_quantizer(qc, device)
    if not any(isinstance(m, nn.Linear) for _, m in selected_modules(model, qc)):
        raise ValueError(f"QAT strategy selected no modules; check --qat-exclude ({qc.exclude!r})")
    batch, seq = torch.export.Dim("batch", min=1), torch.export.Dim("seq", min=1, max=model.config.max_seq_len)
    example = torch.zeros((2, 4), dtype=torch.long, device=device)
    graph = torch.export.export(model, (example,), dynamic_shapes={"idx": {0: batch, 1: seq}}).module()
    graph = prepare_qat_pt2e(graph, quantizer).to(device)
    allow_exported_model_train_eval(graph)
    groups = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        groups.setdefault(id(param), []).append(name)
    tied_weights = tuple(names for names in groups.values() if len(names) > 1)
    dynamic = parse_strategy(resolved(qc).strategy).activation == "int8-dyn"
    return GraphQATModel(model.config, graph, dynamic, tied_weights)


def _aten_fake_quantize_supported(device) -> bool:
    try:
        zeros = torch.zeros(2, 2, device=device)
        one, two = torch.ones(1, device=device), torch.ones(2, device=device)
        zp_scalar = torch.zeros(1, dtype=torch.long, device=device)
        zp_channel = torch.zeros(2, dtype=torch.int32, device=device)
        torch.fake_quantize_per_tensor_affine(zeros, one, zp_scalar, -128, 127)
        torch.fake_quantize_per_channel_affine(zeros, two, zp_channel, 0, -128, 127)
    except (RuntimeError, NotImplementedError):
        return False
    return True


class _MaskedSTE(torch.autograd.Function):
    """Return `fake`, with the gradient of `x` masked to the values that were not clipped."""

    @staticmethod
    def forward(ctx, x, fake, mask):
        ctx.save_for_backward(mask)
        return fake

    @staticmethod
    def backward(ctx, grad_output):
        (mask,) = ctx.saved_tensors
        return grad_output * mask, None, None


def _fake_quantize_affine(x, scale, zero_point, quant_min, quant_max, axis=None):
    """torch.fake_quantize_per_tensor_affine / _per_channel_affine in plain tensor operations."""
    shape = [1] * x.dim()
    if axis is not None:
        shape[axis] = -1
        scale, zero_point = scale.view(shape), zero_point.view(shape)
    with torch.no_grad():
        q = (x * (1.0 / scale)).round() + zero_point
        mask = (q >= quant_min) & (q <= quant_max)
        fake = (q.clamp(quant_min, quant_max) - zero_point) * scale
    return _MaskedSTE.apply(x, fake, mask)


def _pure_torch_fake_quantize_class():
    """torchao's pt2e FakeQuantize rewritten with plain tensor ops, for devices lacking the aten kernels.

    MPS has no implementation of the aten fake-quantize operators.
    """
    from torchao.quantization.pt2e.fake_quantize import FakeQuantize

    class PureTorchFakeQuantize(FakeQuantize):
        def forward(self, X):
            if self.observer_enabled[0] == 1:
                self.activation_post_process(X.detach())
                scale, zero_point = self.calculate_qparams()
                if self.scale.shape != scale.shape:
                    self.scale.resize_(scale.shape)
                    self.zero_point.resize_(zero_point.shape)
                self.scale.copy_(scale)
                self.zero_point.copy_(zero_point)
            if self.fake_quant_enabled[0] == 1:
                X = _fake_quantize_affine(
                    X, self.scale, self.zero_point, self.quant_min, self.quant_max,
                    self.ch_axis if self.is_per_channel else None,
                )
            return X

    return PureTorchFakeQuantize


def _graph_quantizer(qc: QatConfig, device):
    """Build the torchao PT2E quantizer for a graph mode strategy.

    Fake quantization uses the non-fused `FakeQuantize` rather than torchao's default
    `FusedMovingAvgObsFakeQuantize`: its scales are the ones `convert_pt2e` uses, so the fake-quantized
    model matches the final quantized graph, and it can be replaced by a plain-ops version on devices
    without the aten fake-quant kernels.
    """
    from torchao.quantization.pt2e.fake_quantize import FakeQuantize
    from torchao.quantization.pt2e.observer import (
        MovingAverageMinMaxObserver,
        MovingAveragePerChannelMinMaxObserver,
    )
    from torchao.quantization.pt2e.quantizer import QuantizationConfig, QuantizationSpec
    from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import X86InductorQuantizer

    s = parse_strategy(resolved(qc).strategy)
    if s.dtype != "int8":
        raise ValueError(
            f"graph mode only supports int8 weights, got '{s.dtype}'; use eager mode for other dtypes"
        )
    if s.activation_granularity == "rowwise":
        raise ValueError(
            "graph mode has no per-token (rowwise) activations; use eager mode or int8-dyn-tensorwise"
        )
    if qc.embeddings:
        raise ValueError("embeddings are only supported in eager mode")
    if qc.range_learning:
        raise ValueError("range learning is only supported in eager mode")
    if not _aten_fake_quantize_supported(device):
        fake_quant = _pure_torch_fake_quantize_class()
    else:
        fake_quant = FakeQuantize
    is_dynamic = s.activation == "int8-dyn"
    if s.activation is None:
        act_spec = None
    else:
        observer = (
            MovingAverageMinMaxObserver.with_args(averaging_constant=1)
            if is_dynamic else MovingAverageMinMaxObserver
        )
        act_spec = QuantizationSpec(
            dtype=torch.uint8, quant_min=0, quant_max=255, qscheme=torch.per_tensor_affine,
            is_dynamic=is_dynamic,
            observer_or_fake_quant_ctr=fake_quant.with_args(observer=observer, eps=2**-12),
        )
    if s.granularity == "tensorwise":
        weight_spec = QuantizationSpec(
            dtype=torch.int8, quant_min=-128, quant_max=127, qscheme=torch.per_tensor_symmetric,
            observer_or_fake_quant_ctr=fake_quant.with_args(observer=MovingAverageMinMaxObserver, eps=2**-12),
        )
    else:
        weight_spec = QuantizationSpec(
            dtype=torch.int8, quant_min=-128, quant_max=127, qscheme=torch.per_channel_symmetric, ch_axis=0,
            observer_or_fake_quant_ctr=fake_quant.with_args(
                observer=MovingAveragePerChannelMinMaxObserver, eps=2**-12
            ),
        )
    config = QuantizationConfig(act_spec, act_spec, weight_spec, None, True)
    quantizer = X86InductorQuantizer().set_global(config)
    for name in _excluded(qc):
        quantizer.set_module_name_qconfig(name, None)
    return quantizer
