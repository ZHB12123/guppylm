"""Per-step training log for GuppyLM: loss, timing and memory as JSON lines, plus a run comparison.

`train` writes `train_log.jsonl` into its output directory, one record per step:

    {"event": "step", "step": 12, "lr": 0.000123, "loss": 7.1234, "grad_norm": 1.23,
     "data_ms": 1.2, "step_ms": 430.1, "tokens_per_s": 7524.0,
     "mem_alloc_mb": 123.4, "mem_peak_mb": 812.3}

between a `start` record holding the model, training and QAT configuration, `eval` records and a
final `end` record. `python -m guppylm logs DIR...` summarizes several runs side by side.
"""

import argparse
import json
import math
import os
import sys
import time

import torch


def sync(device):
    """Wait for queued work on `device` so that timings cover the whole step."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "npu":
        torch.npu.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def memory_mb(device):
    """Memory in MB as `(allocated, peak)`.

    CUDA and MPS report tensor memory, where the peak is the most the device has had allocated
    for the process. On CPU `allocated` is None and the peak is the process's maximum resident
    set size.
    """
    if device.type == "cuda":
        return (torch.cuda.memory_allocated() / 2**20, torch.cuda.max_memory_allocated() / 2**20)
    if device.type == "npu":
        return (torch.npu.memory_allocated() / 2**20, torch.npu.max_memory_allocated() / 2**20)
    if device.type == "mps":
        return (torch.mps.current_allocated_memory() / 2**20, torch.mps.driver_allocated_memory() / 2**20)
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return None, rss / 2**20 if sys.platform == "darwin" else rss / 1024
    except ImportError:
        return None, None


class TrainLog:
    """The JSON lines training log of one run."""

    def __init__(self, path, device, metadata):
        self.path, self.device = path, device
        self.peak_mb = None
        self.file = open(path, "w")
        self.write(event="start", time=time.strftime("%Y-%m-%dT%H:%M:%S"), device=str(device),
                   torch=torch.__version__, **metadata)

    def write(self, **record):
        self.file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.file.flush()

    def step(self, step, lr, loss, grad_norm, data_ms, step_ms, tokens):
        """Record one training step and return the record; times are in milliseconds."""
        allocated, peak = memory_mb(self.device)
        if peak is not None:
            self.peak_mb = peak if self.peak_mb is None else max(self.peak_mb, peak)
        record = {
            "event": "step", "step": step, "lr": lr, "loss": loss, "grad_norm": grad_norm,
            "data_ms": round(data_ms, 3), "step_ms": round(step_ms, 3),
            "tokens_per_s": round(tokens * 1000 / max(step_ms, 1e-6), 1),
            "mem_alloc_mb": None if allocated is None else round(allocated, 2),
            "mem_peak_mb": None if self.peak_mb is None else round(self.peak_mb, 2),
        }
        self.write(**record)
        return record

    def event(self, **record):
        self.write(**record)

    def close(self, **record):
        """Write the final record and close the file."""
        self.write(event="end", **record)
        self.file.close()


def read_log(path):
    """Parse a training log (a run directory or a `train_log.jsonl`) into its records."""
    if os.path.isdir(path):
        path = os.path.join(path, "train_log.jsonl")
    log = {"path": path, "start": {}, "steps": [], "evals": [], "end": {}}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            event = record.get("event")
            if event in ("start", "end"):
                log[event] = record
            elif event == "step":
                log["steps"].append(record)
            elif event == "eval":
                log["evals"].append(record)
    return log


def summarize(path):
    """One row comparing a run to others: speed, memory and loss at several points.

    Speed is measured over the steps after the first 5% so that warm-up does not count.
    """
    log = read_log(path)
    steps, evals, start = log["steps"], log["evals"], log["start"]
    qat = start.get("qat") or {}
    directory = os.path.dirname(os.path.abspath(log["path"]))
    row = {
        "name": os.path.basename(directory) or directory,
        "strategy": qat.get("strategy") or "fp32",
        "mode": qat.get("mode") or "-",
        "steps": len(steps),
        "total_s": log["end"].get("total_s"),
    }
    steady = steps[len(steps) // 20:]
    row["step_ms"] = _median(r["step_ms"] for r in steady)
    row["data_ms"] = _mean(r["data_ms"] for r in steady)
    row["tokens_per_s"] = _mean(r["tokens_per_s"] for r in steady)
    row["grad_norm"] = _mean(r["grad_norm"] for r in steps[-200:])
    peaks = [r["mem_peak_mb"] for r in steps if r.get("mem_peak_mb") is not None]
    row["mem_peak_mb"] = max(peaks) if peaks else math.nan
    interval = (start.get("train") or {}).get("eval_interval") or 200
    row["train_loss"] = _mean(r["loss"] for r in steps[-interval:])
    scored = [e for e in evals if not e.get("initial")]
    row["best_eval"] = min((e["eval_loss"] for e in scored), default=math.nan)
    max_step = max((r["step"] for r in steps), default=0)
    row["eval_at"] = {
        fraction: min(scored, key=lambda e: abs(e["step"] - fraction * max_step))["eval_loss"]
        if scored else math.nan
        for fraction in (0.25, 0.5, 0.75, 1.0)
    }
    return row


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else math.nan


def _median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else math.nan


def format_comparison(rows):
    """The run comparison table as text."""
    header = (
        f"{'运行':<26} {'策略':<36} {'模式':<6} {'步数':>6} {'ms/step':>8} {'tok/s':>8} {'数据ms':>7} "
        f"{'峰值内存MB':>10} {'最终train':>9} {'最佳eval':>8} "
        f"{'eval@25%':>8} {'eval@50%':>8} {'eval@75%':>8} {'eval@末尾':>8} {'总耗时':>8}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['name'][:26]:<26} {r['strategy'][:36]:<36} {r['mode']:<6} {r['steps']:>6} "
            f"{_num(r['step_ms']):>8} {_num(r['tokens_per_s']):>8} {_num(r['data_ms']):>7} "
            f"{_num(r['mem_peak_mb']):>10} {_num(r['train_loss'], 4):>9} {_num(r['best_eval'], 4):>8} "
            + " ".join(f"{_num(r['eval_at'][f], 4):>8}" for f in (0.25, 0.5, 0.75, 1.0))
            + f" {_seconds(r['total_s']):>8}"
        )
    return "\n".join(lines)


def _num(value, digits=1):
    return "—" if value is None or value != value else f"{value:.{digits}f}"


def _seconds(value):
    if value is None or value != value:
        return "—"
    return f"{value / 60:.1f}min" if value >= 120 else f"{value:.0f}s"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="对比多次训练的日志（每个目录下的 train_log.jsonl）：步耗时、吞吐、内存和各阶段 loss"
    )
    parser.add_argument("runs", nargs="+", help="训练输出目录，或 train_log.jsonl 文件")
    args = parser.parse_args(argv)
    print(format_comparison([summarize(path) for path in args.runs]))


if __name__ == "__main__":
    main()
