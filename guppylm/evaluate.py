"""GuppyLM evaluation suite: score checkpoint variants (quantization strategies, QAT models)
against a baseline from several angles.

    python -m guppylm eval --model checkpoints/best_model.pt \\
        --ptq int8-weight-only int4/group32 int3/group32

Dimensions:
    language    loss and perplexity on held-out conversations, overall and per category / scene
    fidelity    token-level agreement with the baseline model: top-1 match, KL divergence,
                cosine similarity and SQNR of the logits
    behavior    rule checks on greedy chat replies: termination, no repetition loops, readable
                characters and, when `--persona` is given, persona keywords
    reference   ROUGE-L against the dataset reply and against the baseline's own reply
    judge       optional LLM review: blind pairwise comparison with the baseline's reply
    efficiency  theoretical size of the quantized weights (bits per parameter, compression)

Every candidate gets a 0-100 score for language quality, fidelity and behavior plus a pass or
fail verdict against a quality budget; the smallest candidate that passes is the recommendation.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import QatConfig
from .inference import GuppyInference
from .model import GuppyLM
from .qat import parse_strategy, prepare_qat, resolved, selected_modules

TURN_RE = re.compile(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>", re.S)
LOOP_RE = re.compile(r"(.{2,40}?)\1{2,}")
GROUP_LABELS = {"category": "类别", "scene": "场景"}
CHECK_LABELS = {
    "terminated": "正常结束", "nonempty": "非空回复", "no_loop": "无循环重复",
    "readable": "字符可读", "persona": "角色关键词",
}
CALIBRATION_BATCHES = 32


@dataclass
class Budget:
    """Quality budget a candidate must meet against the baseline on the primary dataset."""

    max_ppl_increase: float = 0.01
    min_top1: float = 0.95
    max_behavior_drop: float = 0.05


class _Conversations(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        ids = self.samples[i]["ids"]
        return torch.tensor(ids[:-1]), torch.tensor(ids[1:]), i


def _collate(batch, pad_id=0):
    xs, ys, index = zip(*batch)
    x = torch.full((len(xs), max(map(len, xs))), pad_id, dtype=torch.long)
    y = torch.full_like(x, pad_id)
    for row, (a, b) in enumerate(zip(xs, ys)):
        x[row, : len(a)] = a
        y[row, : len(b)] = b
    return x, y, torch.tensor(index)


class EvalSet:
    """Held-out conversations: a dataloader for perplexity and prompts for generation."""

    def __init__(self, name, path, tokenizer, max_len, batch_size, pad_id, group_by):
        self.name, self.path, self.pad_id = name, path, pad_id
        self.samples = []
        with open(path) as f:
            for line in f:
                data = json.loads(line)
                messages = [
                    {"role": role, "content": content.strip()}
                    for role, content in TURN_RE.findall(data["text"])
                ]
                ids = tokenizer.encode(data["text"]).ids[:max_len]
                if len(ids) >= 2 and messages and messages[-1]["role"] == "assistant":
                    meta = {k: str(data[k]) for k in group_by if data.get(k) is not None}
                    self.samples.append({"ids": ids, "messages": messages, "meta": meta})
        self.groups = {}
        for field in group_by:
            names = sorted({s["meta"][field] for s in self.samples if field in s["meta"]})
            if names:
                self.groups[field] = names
        for sample in self.samples:
            sample["gid"] = {
                field: names.index(sample["meta"][field]) if field in sample["meta"] else len(names)
                for field, names in self.groups.items()
            }
        self.loader = DataLoader(
            _Conversations(self.samples), batch_size=batch_size, shuffle=True,
            collate_fn=_collate, generator=torch.Generator().manual_seed(0),
        )

    def prompts(self, budget):
        """Up to `budget` conversations, spread evenly over the first grouping field."""
        if not self.groups:
            return self.samples[:budget]
        field, names = next(iter(self.groups.items()))
        buckets = {}
        for sample in self.samples:
            buckets.setdefault(sample["meta"].get(field), []).append(sample)
        share, remainder = divmod(budget, len(names))
        return [
            sample for i, name in enumerate(names)
            for sample in buckets.get(name, [])[: share + (i < remainder)]
        ]


def resolve_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _run_config(path):
    config_path = os.path.join(os.path.dirname(os.path.abspath(path)), "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            return json.load(f)
    return {}


def _checkpoint_name(path):
    parent = os.path.basename(os.path.normpath(os.path.dirname(os.path.abspath(path))))
    return parent or os.path.splitext(os.path.basename(path))[0]


class Candidate:
    def __init__(self, name, source, path, engine, qat):
        self.name, self.source, self.path = name, source, path
        self.engine, self.qat = engine, qat
        self.size = estimate_size(engine.config, qat)

    @property
    def label(self):
        if self.qat is None:
            return "fp32"
        return f"{resolved(self.qat).strategy} [{'graph' if self.qat.mode == 'graph' else 'eager'}]"


def _calibration_batches(path, engine):
    """Batches from the checkpoint's training data, used to calibrate graph mode observers."""
    data_dir = _run_config(path).get("train", {}).get("data_dir", "data")
    train_path = os.path.join(data_dir, "train.jsonl")
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"graph mode needs calibration data, but {train_path} does not exist")
    from .dataset import get_dataloader

    loader = get_dataloader(train_path, engine.tokenizer_path, engine.config.max_seq_len, 32, shuffle=False)
    return islice(loader, CALIBRATION_BATCHES)


def load_candidate(name, source, path, device, qat=None):
    """Load a checkpoint; with `qat`, fake-quantize it under that strategy without training (PTQ)."""
    engine = GuppyInference(path, device=device, verbose=False)
    if qat is not None:
        qat = resolved(qat)
        calibrate_on = _calibration_batches(path, engine) if qat.mode == "graph" else None
        engine.model = prepare_qat(engine.model, qat, engine.device, calibrate_on=calibrate_on)
        engine.qat = qat
    engine.model.eval()
    return Candidate(name, source, path, engine, engine.qat)


def estimate_size(config, qc):
    """Theoretical storage of the parameters under strategy `qc` (fp32 when `qc` is None).

    Quantized weights count their bits plus fp32 scales (and one zero point per scale for
    asymmetric dtypes); everything else stays fp32. A weight shared by a quantized and an
    unquantized module (the tied embedding and `lm_head`) is stored in both forms.
    """
    with torch.device("meta"):
        model = GuppyLM(config)
    selected = dict(selected_modules(model, qc)) if qc else {}
    quantized = None
    if qc:
        s = parse_strategy(resolved(qc).strategy)
        bits = 8 if s.dtype == "fp8" else int(s.dtype[-1])
        scale_bytes = 5 if s.dtype.startswith("uint") else 4

        def quantized(module):
            out_features, in_features = module.weight.shape
            if s.granularity == "group":
                scales = out_features * math.ceil(in_features / s.group_size)
            elif s.granularity == "rowwise":
                scales = out_features
            else:
                scales = 1
            return module.weight.numel() * bits / 8 + scales * scale_bytes

    shared = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            shared.setdefault(id(module.weight), {"numel": module.weight.numel(), "uses": []})
            shared[id(module.weight)]["uses"].append((name, module))
    total = 0.0
    for weight in shared.values():
        if any(name not in selected for name, _ in weight["uses"]):
            total += 4 * weight["numel"]
        if qc:
            total += sum(quantized(module) for name, module in weight["uses"] if name in selected)
    for _, param in model.named_parameters(remove_duplicate=False):
        if id(param) not in shared:
            total += 4 * param.numel()
    params = sum(p.numel() for p in model.parameters())
    fp32_bytes = 4 * params
    return {
        "params": params,
        "bits_per_param": total * 8 / params,
        "size_mb": total / 1e6,
        "fp32_size_mb": fp32_bytes / 1e6,
        "compression": fp32_bytes / total,
    }


def measure_language(evalset, candidates, baseline, device, max_batches):
    """Teacher-forced loss for every candidate and its token-level agreement with the baseline."""
    sizes = {"all": 1, **{f: len(names) + 1 for f, names in evalset.groups.items()}}
    keys = ("nll", "n", "top1", "kl", "cos", "sig2", "noise2")
    acc = {
        c.name: {f: {k: torch.zeros(n, dtype=torch.float64) for k in keys} for f, n in sizes.items()}
        for c in candidates
    }
    seconds = {c.name: 0.0 for c in candidates}
    batches = 0
    for x, y, index in islice(evalset.loader, max_batches) if max_batches else evalset.loader:
        x, y = x.to(device), y.to(device)
        valid = (y != evalset.pad_id).to(torch.float32)
        gids = {
            field: torch.tensor([evalset.samples[i]["gid"].get(field, len(names)) for i in index.tolist()])
            for field, names in evalset.groups.items()
        }
        with torch.no_grad():
            base = None
            if baseline is not None:
                start = time.perf_counter()
                base = baseline.engine.model(x)[0].float()
                _sync(device)
                seconds[baseline.name] += time.perf_counter() - start
                base_logp, base_top = base.log_softmax(-1), base.argmax(-1)
            for c in candidates:
                if base is not None and c is baseline:
                    logits = base
                else:
                    start = time.perf_counter()
                    logits = c.engine.model(x)[0].float()
                    _sync(device)
                    seconds[c.name] += time.perf_counter() - start
                logp = logits.log_softmax(-1)
                per = {
                    "nll": -(logp.gather(-1, y.unsqueeze(-1)).squeeze(-1) * valid).sum(1),
                    "n": valid.sum(1),
                }
                if base is None or c is baseline:
                    per.update(top1=per["n"], cos=per["n"])
                else:
                    per["top1"] = ((logits.argmax(-1) == base_top).to(torch.float32) * valid).sum(1)
                    per["kl"] = ((base_logp.exp() * (base_logp - logp)).sum(-1) * valid).sum(1)
                    per["cos"] = (F.cosine_similarity(logits, base, dim=-1) * valid).sum(1)
                    per["sig2"] = (base.pow(2).sum(-1) * valid).sum(1)
                    per["noise2"] = ((logits - base).pow(2).sum(-1) * valid).sum(1)
                per = {k: v.cpu().double() for k, v in per.items()}
                for k, v in per.items():
                    acc[c.name]["all"][k] += v.sum()
                for field, gid in gids.items():
                    for k, v in per.items():
                        acc[c.name][field][k].index_add_(0, gid, v)
        batches += 1

    def summarize(a):
        tokens = int(a["n"].sum().item())
        if tokens == 0:
            return {"tokens": 0}
        nll, noise = a["nll"].sum().item(), a["noise2"].sum().item()
        return {
            "tokens": tokens,
            "loss": nll / tokens,
            "ppl": math.exp(nll / tokens),
            "top1": a["top1"].sum().item() / tokens,
            "kl": a["kl"].sum().item() / tokens,
            "cosine": a["cos"].sum().item() / tokens,
            "sqnr_db": 10 * math.log10(a["sig2"].sum().item() / noise) if noise > 0 else math.inf,
        }

    result = {}
    for c in candidates:
        result[c.name] = {
            "overall": summarize(acc[c.name]["all"]),
            "by_group": {
                field: {name: summarize({k: v[i] for k, v in acc[c.name][field].items()}) for i, name in enumerate(names)}
                for field, names in evalset.groups.items()
            },
        }
    return result, {c.name: 1000 * seconds[c.name] / max(batches, 1) for c in candidates}


def add_ppl_change(language, baseline_name):
    """Relative perplexity change against the baseline, overall and per group."""
    def attach(row, base_row):
        if row.get("tokens") and base_row.get("tokens"):
            row["ppl_change"] = math.exp(row["loss"] - base_row["loss"]) - 1

    for entry in language.values():
        base = language[baseline_name]
        attach(entry["overall"], base["overall"])
        for field, groups in entry["by_group"].items():
            for group, row in groups.items():
                attach(row, base["by_group"][field][group])


@torch.no_grad()
def greedy_reply(engine, messages, max_new_tokens):
    """Greedy reply to `messages` as token ids; None when the prompt leaves no room for a reply."""
    ids = engine.tokenizer.encode(engine.format_prompt(messages)).ids
    room = engine.config.max_seq_len - len(ids) - 1
    if room <= 0:
        return None
    out = torch.tensor([ids], dtype=torch.long, device=engine.device)
    for _ in range(min(max_new_tokens, room)):
        next_id = engine.model(out[:, -engine.config.max_seq_len :])[0][:, -1].argmax().item()
        out = torch.cat([out, torch.tensor([[next_id]], device=out.device)], dim=1)
        if next_id == engine.config.eos_id:
            break
    return out[0, len(ids) :].tolist()


def reply_text(tokenizer, ids):
    """Decoded reply, cut at the end-of-turn token like `chat` does."""
    text = tokenizer.decode(ids)
    return text.split("<|im_end|>")[0].split("<|im_start|>")[0].strip()


def readable_ratio(text):
    """Fraction of characters that are ordinary text: CJK, ASCII, common punctuation or emoji."""
    ordinary = 0
    for ch in text:
        code = ord(ch)
        if (
            ch.isspace() or code < 128 or 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF
            or 0x2000 <= code <= 0x206F or 0x3000 <= code <= 0x303F or 0xFF00 <= code <= 0xFFEF
            or 0x2600 <= code <= 0x27BF or 0x1F000 <= code <= 0x1FAFF or code == 0xFE0F
        ):
            ordinary += 1
    return ordinary / max(1, len(text))


def rouge_l(a, b):
    """Character-level ROUGE-L F1 between two short texts."""
    a, b = re.sub(r"\s+", "", a), re.sub(r"\s+", "", b)
    if not a or not b:
        return 0.0
    previous = [0] * (len(b) + 1)
    for ca in a:
        current = [0]
        for j, cb in enumerate(b):
            current.append(previous[j] + 1 if ca == cb else max(previous[j + 1], current[j]))
        previous = current
    common = previous[-1]
    if common == 0:
        return 0.0
    precision, recall = common / len(a), common / len(b)
    return 2 * precision * recall / (precision + recall)


def generate_replies(candidate, prompts, max_tokens):
    """Greedy reply for every prompt, with the decoding speed in tokens per second."""
    engine = candidate.engine
    records, tokens, seconds = [], 0, 0.0
    for sample in prompts:
        start = time.perf_counter()
        ids = greedy_reply(engine, sample["messages"][:-1], max_tokens) or []
        _sync(engine.device)
        seconds += time.perf_counter() - start
        records.append({
            "context": sample["messages"][:-1],
            "prompt": sample["messages"][-2]["content"],
            "reference": sample["messages"][-1]["content"],
            "gid": sample["gid"],
            "text": reply_text(engine.tokenizer, ids),
            "ended": bool(ids) and ids[-1] == engine.config.eos_id,
        })
        tokens += len(ids)
    return records, tokens / max(seconds, 1e-6)


def score_generation(records, base_records, persona, groups):
    """Rule checks on the replies and their overlap with the dataset reply and the baseline's reply."""
    rows = []
    for i, record in enumerate(records):
        text = record["text"]
        checks = {
            "terminated": record["ended"],
            "nonempty": bool(text),
            "no_loop": LOOP_RE.search(re.sub(r"\s+", "", text)) is None,
            "readable": readable_ratio(text) >= 0.9,
        }
        if persona:
            checks["persona"] = any(word in text for word in persona)
        row = {**record, "checks": checks, "rouge_reference": rouge_l(text, record["reference"])}
        if base_records is not None:
            row["baseline_text"] = base_records[i]["text"]
            row["exact_match"] = text == base_records[i]["text"]
            row["rouge_baseline"] = rouge_l(text, base_records[i]["text"])
        rows.append(row)

    def summarize(selected):
        if not selected:
            return {"n": 0}
        n = len(selected)
        out = {"n": n, **{check: sum(r["checks"][check] for r in selected) / n for check in selected[0]["checks"]}}
        structural = [check for check in selected[0]["checks"] if check != "persona"]
        out["behavior"] = sum(out[check] for check in structural) / len(structural)
        out["rouge_reference"] = sum(r["rouge_reference"] for r in selected) / n
        if base_records is not None:
            out["exact_match"] = sum(r["exact_match"] for r in selected) / n
            out["rouge_baseline"] = sum(r["rouge_baseline"] for r in selected) / n
        return out

    result = summarize(rows)
    result["by_group"] = {
        field: {name: summarize([r for r in rows if r["gid"].get(field) == i]) for i, name in enumerate(names)}
        for field, names in groups.items()
    }
    result["replies"] = rows
    return result


class Judge:
    """Blind pairwise comparison of a reply with the baseline's reply through an OpenAI-compatible chat API."""

    PROMPT = """你是严格的对话质量评审。下面是用户与助手的对话，以及两份候选回复 A、B。
{persona}
请从相关性、流畅通顺、角色和风格一致、没有重复或乱码这几方面综合判断哪份回复更好；两份质量相当时判为 tie。

[对话]
{context}

[回复 A]
{a}

[回复 B]
{b}

只输出一行 JSON：{{"winner": "A" 或 "B" 或 "tie", "score_a": 1 到 5 的整数, "score_b": 1 到 5 的整数}}"""

    def __init__(self, model, base_url, api_key, persona=None, workers=4, timeout=120):
        self.model, self.base_url, self.api_key = model, base_url, api_key
        self.workers, self.timeout = workers, timeout
        self.persona_line = (
            f"助手的角色设定：{persona}。回复应当保持这个角色。" if persona else "助手是一个聊天助手。"
        )

    def compare(self, record):
        """Judge a reply against the baseline's reply once per order; returns None on API failure."""
        context = "\n".join(
            f"{'用户' if m['role'] == 'user' else '助手'}：{m['content']}" for m in record["context"]
        )
        try:
            outcomes, scores, base_scores = [], [], []
            for first, second, flipped in (
                (record["text"], record["baseline_text"], False),
                (record["baseline_text"], record["text"], True),
            ):
                verdict = self._ask(self.PROMPT.format(
                    persona=self.persona_line, context=context, a=first, b=second
                ))
                if verdict["winner"] == "tie":
                    outcomes.append("tie")
                else:
                    outcomes.append("win" if (verdict["winner"] == "A") != flipped else "loss")
                scores.append(verdict["score_b" if flipped else "score_a"])
                base_scores.append(verdict["score_a" if flipped else "score_b"])
        except RuntimeError as e:
            print(f"  judge skipped one prompt: {e}")
            return None
        return {
            "gid": record["gid"],
            "outcome": outcomes[0] if outcomes[0] == outcomes[1] else "tie",
            "score": sum(scores) / 2,
            "baseline_score": sum(base_scores) / 2,
        }

    def _ask(self, prompt):
        payload = json.dumps({
            "model": self.model, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions", data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        error = None
        for _ in range(2):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    content = json.load(response)["choices"][0]["message"]["content"]
                verdict = json.loads(re.search(r"\{.*\}", content, re.S).group())
                if verdict["winner"] in ("A", "B", "tie"):
                    return {
                        "winner": verdict["winner"],
                        "score_a": float(verdict["score_a"]),
                        "score_b": float(verdict["score_b"]),
                    }
                error = f"unexpected judge reply {content[:80]!r}"
            except (urllib.error.URLError, OSError, KeyError, IndexError, TypeError, ValueError) as e:
                error = e
        raise RuntimeError(f"judge API call failed: {error}")


def judge_replies(judge, records, groups):
    """Win / tie / loss rates of the replies against the baseline's, overall and per group."""
    with ThreadPoolExecutor(judge.workers) as pool:
        verdicts = list(pool.map(judge.compare, records))
    valid = [v for v in verdicts if v is not None]
    if not valid:
        raise RuntimeError("judge API 调用全部失败")

    def summarize(selected):
        if not selected:
            return {"n": 0}
        n = len(selected)
        return {
            "n": n,
            **{o: sum(v["outcome"] == o for v in selected) / n for o in ("win", "tie", "loss")},
            "score": sum(v["score"] for v in selected) / n,
            "baseline_score": sum(v["baseline_score"] for v in selected) / n,
        }

    result = summarize(valid)
    result["failed"] = len(verdicts) - len(valid)
    result["by_group"] = {
        field: {name: summarize([v for v in valid if v["gid"].get(field) == i]) for i, name in enumerate(names)}
        for field, names in groups.items()
    }
    return result


def score_candidate(result, base, budget, primary):
    """0-100 scores against the baseline and the quality budget checks on the primary dataset."""
    lang, base_lang = result["language"][primary]["overall"], base["language"][primary]["overall"]
    scores = {
        "quality": 100 * min(1.0, math.exp(base_lang["loss"] - lang["loss"])),
        "fidelity": 100 * lang["top1"],
        "ppl_change": math.exp(lang["loss"] - base_lang["loss"]) - 1,
    }
    failed = []
    if scores["ppl_change"] > budget.max_ppl_increase:
        failed.append(f"困惑度增幅 {scores['ppl_change']:+.2%} 超过 {budget.max_ppl_increase:.2%}")
    if lang["top1"] < budget.min_top1:
        failed.append(f"top-1 一致率 {lang['top1']:.2%} 低于 {budget.min_top1:.0%}")
    if primary in result["generation"]:
        gen, base_gen = result["generation"][primary], base["generation"][primary]
        scores["behavior"] = 100 * gen["behavior"]
        drop = base_gen["behavior"] - gen["behavior"]
        if drop > budget.max_behavior_drop:
            failed.append(f"行为通过率比基线低 {drop:.1%}，超过 {budget.max_behavior_drop:.0%}")
    return scores, failed


def _pct(value, digits=1):
    return f"{100 * value:.{digits}f}%"


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else math.nan


def print_overview(report):
    primary = report["datasets"][0]
    budget = report["budget"]
    print(f"\n== 总览（主数据集: {primary}）==")
    print(
        f"{'候选':<40} {'bits/参数':>8} {'大小MB':>8} {'压缩比':>7} {'loss':>7} "
        f"{'困惑度变化':>10} {'top-1一致':>9} {'回答一致率':>10} {'行为分':>7} {'评审 胜/平/负':>13} 结论"
    )
    for row in report["candidates"]:
        lang = row["language"][primary]["overall"]
        gen = row["generation"].get(primary, {})
        change = "—" if row["source"] == "baseline" else f"{row['scores']['ppl_change']:+.2%}"
        behavior = f"{row['scores']['behavior']:.1f}" if "behavior" in row["scores"] else "—"
        match = _pct(gen["exact_match"]) if "exact_match" in gen else "—"
        judge = row["judge"].get(primary)
        verdict = "—" if row["source"] == "baseline" else ("通过" if row["passed"] else "未通过")
        size = row["efficiency"]
        print(
            f"{row['name'][:40]:<40} {size['bits_per_param']:>8.2f} "
            f"{size['size_mb']:>8.2f} {size['compression']:>6.2f}x {lang['loss']:>7.4f} {change:>10} "
            f"{_pct(lang['top1']):>9} {match:>10} {behavior:>7} "
            + (f"{judge['win']:.0%}/{judge['tie']:.0%}/{judge['loss']:.0%}" if judge else "—").rjust(13)
            + f" {verdict}"
        )
    for row in report["candidates"]:
        if row["source"] == "checkpoint":
            print(f"  {row['name']} 的策略: {row['label']}")
    print(
        f"\n质量预算: 困惑度增幅 ≤ {budget['max_ppl_increase']:.2%}，top-1 一致率 ≥ {budget['min_top1']:.0%}，"
        f"行为通过率下降 ≤ {budget['max_behavior_drop']:.0%}"
    )
    print("通过质量预算的方案: " + (", ".join(report["passing"]) if report["passing"] else "无"))
    if report["recommended"]:
        size = next(r for r in report["candidates"] if r["name"] == report["recommended"])["efficiency"]
        print(
            f"推荐（通过预算且模型最小）: {report['recommended']}，"
            f"{size['bits_per_param']:.2f} bits/参数，{size['size_mb']:.2f} MB"
        )
    for row in report["candidates"]:
        for reason in row["failed"]:
            print(f"  {row['name']}: {reason}")
    field = next(iter(report["candidates"][0]["language"][primary]["by_group"]), None)
    others = [row for row in report["candidates"] if row["source"] != "baseline"]
    if field and others:
        groups = report["candidates"][0]["language"][primary]["by_group"][field]
        ranked = sorted(
            (g for g, base in groups.items() if base.get("tokens")),
            key=lambda g: -_mean(row["language"][primary]["by_group"][field][g].get("ppl_change", 0) for row in others),
        )
        print(f"\n== 对量化最敏感的{GROUP_LABELS.get(field, field)}（按平均困惑度增幅）==")
        print(f"{GROUP_LABELS.get(field, field):<20} {'基线loss':>9} " + " ".join(f"{row['name'][:24]:>24}" for row in others))
        for group in ranked[:8]:
            cells = " ".join(
                f"{row['language'][primary]['by_group'][field][group].get('ppl_change', math.nan):>+23.2%} "
                for row in others
            )
            print(f"{group:<20} {groups[group]['loss']:>9.4f} {cells}")


def render_markdown(report):
    rows = report["candidates"]
    names = [row["name"] for row in rows]
    lines = [
        "# GuppyLM 量化评测报告", "",
        f"- 生成时间: {report['created_at']}",
        f"- 设备: {report['device']}",
        f"- 基线: `{report['baseline']}`",
        f"- 质量预算: 困惑度增幅 ≤ {report['budget']['max_ppl_increase']:.2%}，"
        f"top-1 一致率 ≥ {report['budget']['min_top1']:.0%}，行为通过率下降 ≤ {report['budget']['max_behavior_drop']:.0%}",
        "", "## 总览", "",
        "| 候选 | 策略 | bits/参数 | 大小 (MB) | 压缩比 | loss | 困惑度变化 | top-1 一致率 | KL | 余弦相似度 | SQNR (dB) | "
        "行为分 | 与基线回答一致 | 评审 胜/平/负 | 结论 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    primary = report["datasets"][0]
    for row in rows:
        lang = row["language"][primary]["overall"]
        gen = row["generation"].get(primary, {})
        judge = row["judge"].get(primary)
        cells = [
            row["name"], row["label"], f"{row['efficiency']['bits_per_param']:.2f}",
            f"{row['efficiency']['size_mb']:.2f}", f"{row['efficiency']['compression']:.2f}x",
            f"{lang['loss']:.4f}",
            "—" if row["source"] == "baseline" else f"{row['scores']['ppl_change']:+.2%}",
            _pct(lang["top1"], 2), f"{lang['kl']:.4f}", f"{lang['cosine']:.4f}",
            "—" if math.isinf(lang["sqnr_db"]) else f"{lang['sqnr_db']:.1f}",
            f"{row['scores']['behavior']:.1f}" if "behavior" in row["scores"] else "—",
            _pct(gen["exact_match"]) if "exact_match" in gen else "—",
            f"{judge['win']:.0%} / {judge['tie']:.0%} / {judge['loss']:.0%}" if judge else "—",
            "—" if row["source"] == "baseline" else ("通过" if row["passed"] else "未通过"),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"通过质量预算的方案: {', '.join(report['passing']) or '无'}。"]
    if report["recommended"]:
        lines.append(f"推荐方案（通过预算且模型最小）: **{report['recommended']}**。")
    lines += [f"- {row['name']}: {reason}" for row in rows for reason in row["failed"]]
    for dataset in report["datasets"]:
        lines += ["", f"## 数据集 {dataset}", ""]
        for field, groups in rows[0]["language"][dataset]["by_group"].items():
            label = GROUP_LABELS.get(field, field)
            lines += [
                f"### {dataset} — 各{label}的困惑度变化", "",
                f"| {label} | token 数 | 基线 loss | " + " | ".join(names) + " |",
                "|---|---:|---:|" + "---:|" * len(names),
            ]
            for group, base in groups.items():
                if not base.get("tokens"):
                    continue
                cells = [
                    "—" if row["source"] == "baseline"
                    else f"{row['language'][dataset]['by_group'][field][group].get('ppl_change', math.nan):+.2%}"
                    for row in rows
                ]
                lines.append(f"| {group} | {base['tokens']} | {base['loss']:.4f} | " + " | ".join(cells) + " |")
            lines.append("")
            if all(dataset in row["generation"] for row in rows):
                lines += [
                    f"### {dataset} — 各{label}的行为通过率", "",
                    f"| {label} | 回复数 | " + " | ".join(names) + " |",
                    "|---|---:|" + "---:|" * len(names),
                ]
                for group in groups:
                    counts = [row["generation"][dataset]["by_group"].get(field, {}).get(group, {}) for row in rows]
                    lines.append(
                        f"| {group} | {counts[0].get('n', 0)} | "
                        + " | ".join(_pct(c["behavior"]) if c.get("n") else "—" for c in counts) + " |"
                    )
                lines.append("")
        if all(dataset in row["generation"] for row in rows):
            checks = [c for c in rows[0]["generation"][dataset] if c in CHECK_LABELS]
            lines += [
                f"### {dataset} — 行为检查通过率", "",
                "| 检查 | " + " | ".join(names) + " |",
                "|---|" + "---:|" * len(names),
            ]
            for check in checks:
                lines.append(
                    f"| {CHECK_LABELS[check]} | "
                    + " | ".join(_pct(row["generation"][dataset][check]) for row in rows) + " |"
                )
            lines.append("")
    lines += ["## 回复样例", ""]
    for dataset in report["datasets"]:
        samples = rows[0]["generation"].get(dataset, {}).get("replies", [])
        for i, sample in enumerate(samples[:20]):
            lines += [
                f"### {dataset} 样例 {i + 1}", "", f"用户: {sample['prompt']}", "",
                f"参考回复: {sample['reference']}", "",
                *[f"- **{row['name']}**: {row['generation'][dataset]['replies'][i]['text']}" for row in rows], "",
            ]
    return "\n".join(lines)


def run(args):
    device = torch.device(resolve_device(args.device))
    print(f"设备: {device}")
    budget = Budget(args.max_ppl_increase, args.min_top1, args.max_behavior_drop)
    keywords = [w for w in re.split(r"[,，\s]+", args.persona_keywords) if w] if args.persona_keywords else None

    model = load_candidate("model", "model", args.model, device)
    if args.baseline:
        baseline = load_candidate("baseline", "baseline", args.baseline, device)
    elif model.engine.qat is None:
        baseline, model = model, None
        baseline.name = baseline.source = "baseline"
    else:
        raise SystemExit("--model 是 QAT 模型，请用 --baseline 指定它训练前的 fp32 模型")
    if baseline.engine.qat is not None:
        raise SystemExit("--baseline 必须是不带量化的 fp32 模型")

    candidates, used = [baseline], {"baseline"}

    def add(candidate, name):
        unique, suffix = name, 2
        while unique in used:
            unique = f"{name}#{suffix}"
            suffix += 1
        candidate.name = unique
        used.add(unique)
        candidates.append(candidate)

    if model is not None:
        add(model, _checkpoint_name(model.path))
    for spec in args.ptq:
        qc = QatConfig(mode=args.ptq_mode, strategy=spec, exclude=args.ptq_exclude, embeddings=args.ptq_embeddings)
        name = resolved(qc).strategy
        add(load_candidate(name, "ptq", baseline.path, device, qc), name)
    for path in args.compare:
        add(load_candidate(_checkpoint_name(path), "checkpoint", path, device), _checkpoint_name(path))

    fingerprint = hashlib.sha1(baseline.engine.tokenizer.to_str().encode()).hexdigest()
    for candidate in candidates[1:]:
        if hashlib.sha1(candidate.engine.tokenizer.to_str().encode()).hexdigest() != fingerprint:
            raise SystemExit(f"{candidate.name} 使用了不同的 tokenizer，无法与基线比较")

    judge = None
    if args.judge_model:
        api_key = os.environ.get(args.judge_api_key_env)
        if not api_key:
            raise SystemExit(f"未设置环境变量 {args.judge_api_key_env}，无法使用 LLM 评审")
        judge = Judge(args.judge_model, args.judge_base_url, api_key, args.persona, args.judge_workers)

    data_dir = _run_config(baseline.path).get("train", {}).get("data_dir", "data")
    sources = [(os.path.basename(os.path.normpath(data_dir)), os.path.join(data_dir, "eval.jsonl"))]
    for item in args.dataset:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit("--dataset 的格式应为 name=path")
        sources.append((name, path))
    for name, path in list(sources):
        if not os.path.exists(path):
            print(f"警告: 找不到 {path}，跳过数据集 {name}")
            sources.remove((name, path))
    if not sources:
        raise SystemExit("没有可用的评估数据集")
    datasets = [
        EvalSet(name, path, baseline.engine.tokenizer, baseline.engine.config.max_seq_len,
                args.batch_size, baseline.engine.config.pad_id, args.group_by)
        for name, path in sources
    ]

    results = {
        c.name: {
            "name": c.name, "source": c.source, "path": c.path,
            "qat": vars(c.qat) if c.qat else None, "label": c.label, "efficiency": c.size,
            "language": {}, "generation": {}, "judge": {}, "speed": {},
        }
        for c in candidates
    }
    for evalset in datasets:
        grouping = "，".join(f"{GROUP_LABELS.get(f, f)} {len(names)} 个" for f, names in evalset.groups.items())
        print(f"\n== 数据集 {evalset.name}: {len(evalset.samples)} 段对话" + (f"，按 {grouping} 分组" if grouping else "") + " ==")
        language, ms_per_batch = measure_language(evalset, candidates, baseline, device, args.max_batches)
        add_ppl_change(language, baseline.name)
        for c in candidates:
            overall = language[c.name]["overall"]
            results[c.name]["language"][evalset.name] = language[c.name]
            results[c.name]["speed"][evalset.name] = {"ms_per_batch": ms_per_batch[c.name]}
            detail = "" if c is baseline else (
                f"，困惑度变化 {overall['ppl_change']:+.2%}，top-1 一致率 {_pct(overall['top1'], 2)}，KL {overall['kl']:.3f}"
            )
            print(f"  {c.name}: loss {overall['loss']:.4f}{detail}")
        if args.no_generate:
            continue
        prompts = evalset.prompts(args.prompts)
        print(f"  对 {len(prompts)} 条提示词做贪心解码...")
        replies = {}
        for c in candidates:
            replies[c.name], tokens_per_s = generate_replies(c, prompts, args.max_tokens)
            results[c.name]["speed"][evalset.name]["tokens_per_s"] = tokens_per_s
        for c in candidates:
            gen = score_generation(replies[c.name], None if c is baseline else replies[baseline.name], keywords, evalset.groups)
            results[c.name]["generation"][evalset.name] = gen
            detail = "" if c is baseline else f"，与基线回答一致 {_pct(gen['exact_match'])}，ROUGE-L {gen['rouge_baseline']:.3f}"
            print(f"  {c.name}: 行为通过率 {_pct(gen['behavior'])}{detail}")
        if judge:
            for c in candidates[1:]:
                verdict = judge_replies(judge, results[c.name]["generation"][evalset.name]["replies"], evalset.groups)
                results[c.name]["judge"][evalset.name] = verdict
                print(
                    f"  {c.name}: LLM 评审 胜/平/负 {_pct(verdict['win'])}/{_pct(verdict['tie'])}/{_pct(verdict['loss'])}，"
                    f"评分 {verdict['score']:.2f}（基线 {verdict['baseline_score']:.2f}）"
                )

    primary = datasets[0].name
    for row in results.values():
        row["scores"], row["failed"] = score_candidate(row, results[baseline.name], budget, primary)
        row["passed"] = not row["failed"]
    passing = [r["name"] for r in results.values() if r["source"] != "baseline" and r["passed"]]
    report = {
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "device": str(device),
        "baseline": baseline.path,
        "budget": vars(budget),
        "datasets": [d.name for d in datasets],
        "options": {"prompts": args.prompts, "max_tokens": args.max_tokens, "max_batches": args.max_batches, "persona_keywords": keywords},
        "candidates": list(results.values()),
        "passing": passing,
        "recommended": min(passing, key=lambda n: results[n]["efficiency"]["size_mb"]) if passing else None,
    }
    print_overview(report)
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        json_path = os.path.join(args.output_dir, "report.json")
        md_path = os.path.join(args.output_dir, "report.md")
        with open(json_path, "w") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        with open(md_path, "w") as f:
            f.write(render_markdown(report))
        print(f"\n报告已保存: {json_path}, {md_path}")
    return report


def build_parser():
    p = argparse.ArgumentParser(
        description="评测 GuppyLM：以 fp32 模型为基线，从语言质量、输出保真、对话行为、模型大小等维度对比各种量化方案"
    )
    p.add_argument("--model", required=True, help="要评测的 checkpoint；可以是 fp32 模型或 QAT 模型")
    p.add_argument("--baseline", help="作为基线的 fp32 checkpoint；默认用 --model 本身（此时 --model 必须是 fp32 模型）")
    p.add_argument("--ptq", nargs="*", default=[], metavar="SPEC",
                   help="把基线权重按这些策略直接假量化（不做训练）后评测，如 int4/group32")
    p.add_argument("--ptq-mode", choices=("eager", "graph"), default="eager", help="--ptq 使用的量化模式")
    p.add_argument("--ptq-exclude", default="lm_head", help="--ptq 不量化的模块，逗号分隔")
    p.add_argument("--ptq-embeddings", action="store_true", help="--ptq 同时量化 embedding 表")
    p.add_argument("--compare", nargs="*", default=[], metavar="CHECKPOINT",
                   help="其他要一起对比的 checkpoint，例如 QAT 训练得到的模型")
    p.add_argument("--dataset", nargs="*", default=[], metavar="NAME=PATH",
                   help="额外的评估集（jsonl，用模型的 tokenizer 编码）；默认评估模型自己的 eval.jsonl")
    p.add_argument("--group-by", nargs="*", default=["category", "scene"], metavar="FIELD",
                   help="按 jsonl 里的这些字段分组统计，默认 category scene")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-batches", type=int, default=0, help="每个数据集最多评估多少个 batch，0 表示全部")
    p.add_argument("--prompts", type=int, default=120, help="每个数据集贪心解码多少条提示词")
    p.add_argument("--max-tokens", type=int, default=64, help="每条回复最多生成的 token 数")
    p.add_argument("--persona", help="模型扮演的角色描述，例如“一只猫”，只用于 LLM 评审")
    p.add_argument("--persona-keywords", help="角色关键词，逗号分隔，例如“猫,喵,爪子”；回复含有任一关键词即通过角色检查")
    p.add_argument("--no-generate", action="store_true", help="只算困惑度和输出保真，不做贪心解码")
    p.add_argument("--max-ppl-increase", type=float, default=0.01, help="质量预算：困惑度增幅上限")
    p.add_argument("--min-top1", type=float, default=0.95, help="质量预算：与基线 top-1 一致率下限")
    p.add_argument("--max-behavior-drop", type=float, default=0.05, help="质量预算：行为通过率相对基线的下降上限")
    p.add_argument("--judge-model", help="LLM 评审使用的模型（OpenAI 兼容接口）；不填则不做 LLM 评审")
    p.add_argument("--judge-base-url", default="https://api.openai.com/v1", help="LLM 评审接口地址")
    p.add_argument("--judge-api-key-env", default="GUPPYLM_JUDGE_API_KEY", help="从哪个环境变量读取 LLM 评审的 API key")
    p.add_argument("--judge-workers", type=int, default=4, help="LLM 评审的并发请求数")
    p.add_argument("--output-dir", default=os.path.join("eval_reports", datetime.datetime.now().strftime("%Y%m%d-%H%M%S")),
                   help="保存 report.json 和 report.md 的目录")
    return p


def main(argv=None):
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
