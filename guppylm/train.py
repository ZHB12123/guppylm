"""GuppyLM training loop."""

import json
import math
import os
import time
from itertools import islice

import torch

from .config import GuppyConfig, QatConfig, TrainConfig
from .dataset import get_dataloader
from .model import GuppyLM
from .qat import PRESETS, describe_qat, prepare_qat, resolved
from .trainlog import TrainLog, sync

CALIBRATION_BATCHES = 32


def get_device(config):
    if config.device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(config.device)


def get_lr(step, config):
    if step < config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps)
    coeff = 0.5 * (1 + math.cos(math.pi * progress))
    return config.min_lr + (config.learning_rate - config.min_lr) * coeff


@torch.no_grad()
def evaluate(model, loader, device, max_batches=None):
    model.eval()
    total_loss, n = 0, 0
    for x, y in loader:
        if max_batches is not None and n >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        n += 1
    model.train()
    return total_loss / max(1, n)


def _load_init_checkpoint(path, mc, overridden):
    """Return the weights to start from, adopting the checkpoint's architecture for fields not in `overridden`."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = ckpt.get("config") if isinstance(ckpt, dict) else None
    if config is None:
        config_path = os.path.join(os.path.dirname(os.path.abspath(path)), "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                config = json.load(f).get("model")
    for field in ("max_seq_len", "d_model", "n_layers", "n_heads", "ffn_hidden", "dropout",
                  "pad_id", "bos_id", "eos_id"):
        if config and field not in overridden and field in config:
            setattr(mc, field, config[field])
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    return ckpt


def train(data_dir=None, output_dir=None, max_steps=None, batch_size=None, device=None,
          d_model=None, n_layers=None, n_heads=None, ffn_hidden=None, dropout=None,
          qat=None, init_checkpoint=None, learning_rate=None, log_interval=None):
    mc = GuppyConfig()
    tc = TrainConfig()
    if data_dir is not None:
        tc.data_dir = data_dir
    if output_dir is not None:
        tc.output_dir = output_dir
    if max_steps is not None:
        tc.max_steps = max_steps
    if batch_size is not None:
        tc.batch_size = batch_size
    if device is not None:
        tc.device = device
    if learning_rate is not None:
        tc.learning_rate = learning_rate
    if log_interval is not None:
        tc.log_interval = log_interval
    if init_checkpoint is not None:
        tc.init_checkpoint = init_checkpoint
    overridden = {field: value for field, value in (("d_model", d_model), ("n_layers", n_layers),
                                                    ("n_heads", n_heads), ("ffn_hidden", ffn_hidden),
                                                    ("dropout", dropout))
                  if value is not None}
    for field, value in overridden.items():
        setattr(mc, field, value)
    init_state = _load_init_checkpoint(tc.init_checkpoint, mc, overridden) if tc.init_checkpoint else None
    if qat is not None:
        try:
            qat = resolved(qat)
        except ValueError as e:
            raise SystemExit(f"QAT 配置错误: {e}")
    if mc.d_model % mc.n_heads != 0:
        raise SystemExit("d_model 必须能被 n_heads 整除")
    device = get_device(tc)
    torch.manual_seed(tc.seed)

    print(f"Device: {device}")

    tokenizer_path = os.path.join(tc.data_dir, "tokenizer.json")
    from tokenizers import Tokenizer
    mc.vocab_size = Tokenizer.from_file(tokenizer_path).get_vocab_size()
    model = GuppyLM(mc).to(device)
    if init_state is not None:
        model.load_state_dict({k: v for k, v in init_state.items() if k in model.state_dict()})
        print(f"Initialized from {tc.init_checkpoint}")

    train_loader = get_dataloader(
        os.path.join(tc.data_dir, "train.jsonl"), tokenizer_path,
        mc.max_seq_len, tc.batch_size, shuffle=True,
    )
    eval_loader = get_dataloader(
        os.path.join(tc.data_dir, "eval.jsonl"), tokenizer_path,
        mc.max_seq_len, tc.batch_size, shuffle=False,
    )
    print(f"Train: {len(train_loader.dataset):,}, Eval: {len(eval_loader.dataset):,}")

    if qat is not None:
        try:
            calibrate_on = islice(train_loader, CALIBRATION_BATCHES) if init_state is not None else None
            model = prepare_qat(model, qat, device, calibrate_on=calibrate_on)
        except (ValueError, ImportError) as e:
            raise SystemExit(f"QAT 初始化失败: {e}")
        print(describe_qat(model, qat))
    print(model.param_summary())

    if init_state is not None:
        label = " (fake-quantized, no QAT steps yet)" if qat is not None else ""
        initial_eval = evaluate(model, eval_loader, device)
        print(f"Initial eval loss{label}: {initial_eval:.4f}")
    else:
        initial_eval = None

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tc.learning_rate,
        weight_decay=tc.weight_decay, betas=(0.9, 0.95),
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    qat_meta = vars(qat) if qat is not None else None
    os.makedirs(tc.output_dir, exist_ok=True)
    with open(os.path.join(tc.output_dir, "config.json"), "w") as f:
        json.dump({"model": vars(mc), "train": vars(tc), "qat": qat_meta}, f, indent=2)

    model.train()
    step, best_eval = 0, float("inf")
    losses, window = [], []
    t0 = time.time()
    step_end = time.perf_counter()
    log = TrainLog(
        os.path.join(tc.output_dir, "train_log.jsonl"), device,
        {"model": vars(mc), "train": vars(tc), "qat": qat_meta, "params": model.param_count()[0]},
    )
    if initial_eval is not None:
        log.event(event="eval", step=0, eval_loss=initial_eval, initial=True)

    def report(eval_loss=None, train_loss=None):
        """Print one progress line with the averages of the steps logged since the previous line."""
        count = max(1, len(window))
        ms = sum(r["step_ms"] for r in window) / count
        tokens_per_s = sum(r["tokens_per_s"] for r in window) / count
        grad_norm = sum(r["grad_norm"] for r in window) / count
        peaks = [r["mem_peak_mb"] for r in window if r["mem_peak_mb"] is not None]
        memory = f"{max(peaks):7.0f}" if peaks else f"{'--':>7}"
        train = train_loss if train_loss is not None else sum(r["loss"] for r in window) / count
        eval_str = f"{eval_loss:10.4f}" if eval_loss is not None else f"{'--':>10}"
        print(
            f"{step:6d} | {lr:10.6f} | {train:10.4f} | {eval_str} | {ms:8.1f} | {tokens_per_s:8.0f} "
            f"| {grad_norm:8.3f} | {memory} | {time.time() - t0:7.1f}s"
        )
        window.clear()

    print(f"\nTraining for {tc.max_steps} steps...")
    print(
        f"{'Step':>6} | {'LR':>10} | {'Train':>10} | {'Eval':>10} | {'ms/step':>8} | {'tok/s':>8} "
        f"| {'GradNorm':>8} | {'Mem MB':>7} | {'Time':>8}"
    )
    print("-" * 96)

    while step < tc.max_steps:
        for x, y in train_loader:
            if step >= tc.max_steps:
                break

            data_ms = (time.perf_counter() - step_end) * 1000
            step_start = time.perf_counter()
            x, y = x.to(device), y.to(device)
            lr = get_lr(step, tc)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            if use_amp:
                with torch.amp.autocast("cuda"):
                    _, loss = model(x, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                _, loss = model(x, y)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            sync(device)
            step_end = time.perf_counter()
            loss_value = loss.item()
            losses.append(loss_value)
            window.append(log.step(
                step, lr, loss_value, float(grad_norm), data_ms,
                (step_end - step_start) * 1000, x.numel(),
            ))

            is_eval_step = step > 0 and step % tc.eval_interval == 0
            if not is_eval_step and step % tc.log_interval == 0:
                report()

            if is_eval_step:
                eval_start = time.perf_counter()
                el = evaluate(model, eval_loader, device)
                best = el < best_eval
                if best:
                    best_eval = el
                    torch.save({
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "config": vars(mc),
                        "qat": qat_meta,
                        "eval_loss": el,
                    }, os.path.join(tc.output_dir, "best_model.pt"))
                avg_train = sum(losses[-tc.eval_interval:]) / min(len(losses), tc.eval_interval)
                log.event(event="eval", step=step, eval_loss=el, train_loss=avg_train,
                          eval_ms=round((time.perf_counter() - eval_start) * 1000), best=best)
                report(el, avg_train)
                step_end = time.perf_counter()
                if best:
                    print(f"  -> Best model (eval={el:.4f})")

            if step > 0 and step % tc.save_interval == 0:
                torch.save({
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "config": vars(mc),
                    "qat": qat_meta,
                }, os.path.join(tc.output_dir, f"step_{step}.pt"))

            step += 1

    # Final save
    torch.save({
        "step": step,
        "model_state_dict": model.state_dict(),
        "config": vars(mc),
        "qat": qat_meta,
        "train_losses": losses,
    }, os.path.join(tc.output_dir, "final_model.pt"))

    elapsed = time.time() - t0
    log.close(steps=step, total_s=round(elapsed, 1),
              best_eval_loss=None if math.isinf(best_eval) else best_eval)
    print(f"\nDone! {elapsed:.0f}s, best eval: {best_eval:.4f}")
    print(f"Training log: {log.path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", help="包含 train.jsonl、eval.jsonl、tokenizer.json 的目录")
    parser.add_argument("--output-dir", help="检查点输出目录")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--n-layers", type=int)
    parser.add_argument("--n-heads", type=int)
    parser.add_argument("--ffn-hidden", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--learning-rate", type=float, help="学习率（QAT 微调时建议调小）")
    parser.add_argument("--log-interval", type=int,
                        help="每隔多少步在终端打印一行进度，默认 100；train_log.jsonl 里会记录每一步")
    parser.add_argument("--init-checkpoint",
                        help="从已有 checkpoint 的权重开始训练（例如 QAT 微调）；未显式指定的模型结构参数沿用该 checkpoint")
    parser.add_argument("--qat", help="QAT 量化感知训练的策略：预设名（%s）或 spec，"
                        "如 int4/group32、int8/tensorwise、int8-dyn-tensorwise+int8/tensorwise、fp8-dyn+fp8/rowwise" % ", ".join(sorted(PRESETS)))
    parser.add_argument("--qat-mode", choices=("eager", "graph"), default="eager",
                        help="QAT 的实现方式：eager=torchao quantize_ 模块替换（支持全部策略）；"
                        "graph=torchao PT2E 图模式（torch.export + prepare_qat_pt2e/convert_pt2e，仅支持 int8 的 tensorwise/rowwise）")
    parser.add_argument("--qat-group-size", type=int, help="QAT：覆盖分组权重量的 group size（默认 32）")
    parser.add_argument("--qat-exclude", default="lm_head",
                        help='QAT：不做假量化的模块名，逗号分隔；lm_head 与词嵌入共享权重，默认保持全精度，传 "" 则量化全部 Linear')
    parser.add_argument("--qat-embeddings", action="store_true", help="QAT：同时假量化 embedding 表")
    parser.add_argument("--qat-range-learning", action="store_true",
                        help="QAT：把权重的 scale/zero-point 作为可训练参数，而不是每步重新计算")
    args = parser.parse_args()
    qat = None
    if args.qat:
        qat = QatConfig(
            mode=args.qat_mode,
            strategy=args.qat, group_size=args.qat_group_size, exclude=args.qat_exclude,
            embeddings=args.qat_embeddings, range_learning=args.qat_range_learning,
        )
    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        device=args.device,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_hidden=args.ffn_hidden,
        dropout=args.dropout,
        qat=qat,
        init_checkpoint=args.init_checkpoint,
        learning_rate=args.learning_rate,
        log_interval=args.log_interval,
    )


if __name__ == "__main__":
    main()
