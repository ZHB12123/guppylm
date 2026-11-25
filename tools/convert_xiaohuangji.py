"""把小黄鸡语料 xiaohuangji50w_nofenci.conv 转换为 GuppyLM 训练数据。

输入格式（.conv）：
    E
    M <用户消息>
    M <机器人回复>
    E
    ...
其中 `E` 是对话分隔符，每块内 `M ` 开头的行按顺序成对出现（用户 -> 回复）。

输出格式与 guppylm/generate_data.py 完全一致，训练脚本 guppylm/train.py 会读取：
    <out-dir>/train.jsonl        每行 {"text": ChatML, "category": "xiaohuangji"}
    <out-dir>/eval.jsonl
    <out-dir>/train_openai.jsonl 每行 {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}
    <out-dir>/eval_openai.jsonl
    <out-dir>/tokenizer.json     （默认用新语料重新训练 BPE 分词器）

用法：
    python tools/convert_xiaohuangji.py                      # 转换 + 重新训练分词器
    python tools/convert_xiaohuangji.py --out-dir data_xiaohuangji
    python tools/convert_xiaohuangji.py --no-tokenizer       # 只转换数据
"""

import argparse
import json
import os
import random

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_conv(path):
    """解析 .conv 文件，返回 [(user, assistant), ...]。"""
    pairs = []
    block = []

    def flush():
        # 每块按顺序两两配对，多余的单行丢弃
        for i in range(0, len(block) - 1, 2):
            pairs.append((block[i], block[i + 1]))

    with open(path, encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\n").strip()
            if line == "E":
                flush()
                block = []
            elif line.startswith("M "):
                block.append(line[2:].strip())
            elif line.startswith("M") and len(line) > 1:
                block.append(line[1:].strip())
            # 其它（空行等）忽略
        flush()
    return pairs


def format_sample(user, assistant):
    """与 guppylm/generate_data.py 相同的 ChatML 格式。"""
    return (
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant}<|im_end|>"
    )


def to_openai(user, assistant):
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def main():
    parser = argparse.ArgumentParser(description="转换小黄鸡语料为 GuppyLM 数据")
    parser.add_argument("--input", default=os.path.join(PROJECT_ROOT, "xiaohuangji50w_nofenci.conv"),
                        help="输入的 .conv 文件")
    parser.add_argument("--out-dir", default="data_xiaohuangji",
                        help="输出目录（train.jsonl / eval.jsonl / tokenizer.json）")
    parser.add_argument("--eval-ratio", type=float, default=0.05, help="测试集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--no-dedup", action="store_true", help="不去重（默认对 (input, output) 去重）")
    parser.add_argument("--max-chars", type=int, default=0,
                        help="丢弃单条消息过长的对话（>0 时生效，按字符数）")
    parser.add_argument("--no-tokenizer", action="store_true", help="不重新训练分词器")
    parser.add_argument("--vocab-size", type=int, default=8000, help="BPE 词表大小")
    args = parser.parse_args()

    random.seed(args.seed)

    print(f"读取 {args.input} ...")
    pairs = parse_conv(args.input)
    print(f"解析出 {len(pairs):,} 对对话")

    samples = []
    seen = set()
    dropped = 0
    for user, assistant in pairs:
        if not user or not assistant:
            dropped += 1
            continue
        if args.max_chars and (len(user) > args.max_chars or len(assistant) > args.max_chars):
            dropped += 1
            continue
        if not args.no_dedup:
            key = (user, assistant)
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
        samples.append({"input": user, "output": assistant, "category": "xiaohuangji"})

    print(f"过滤/去重后剩余 {len(samples):,} 条（丢弃 {dropped:,}）")

    random.shuffle(samples)
    n_eval = int(len(samples) * args.eval_ratio)
    eval_samples, train_samples = samples[:n_eval], samples[n_eval:]

    os.makedirs(args.out_dir, exist_ok=True)

    text_files = [
        (os.path.join(args.out_dir, "train.jsonl"), train_samples),
        (os.path.join(args.out_dir, "eval.jsonl"), eval_samples),
    ]
    openai_files = [
        (os.path.join(args.out_dir, "train_openai.jsonl"), train_samples),
        (os.path.join(args.out_dir, "eval_openai.jsonl"), eval_samples),
    ]

    for path, data in text_files:
        with open(path, "w", encoding="utf-8") as f:
            for s in data:
                f.write(json.dumps(
                    {"text": format_sample(s["input"], s["output"]), "category": s["category"]},
                    ensure_ascii=False,
                ) + "\n")
    for path, data in openai_files:
        with open(path, "w", encoding="utf-8") as f:
            for s in data:
                f.write(json.dumps(to_openai(s["input"], s["output"]), ensure_ascii=False) + "\n")

    print(f"训练集: {len(train_samples):,}，测试集: {n_eval:,}")
    print(f"输出目录: {args.out_dir}/")
    for path, _ in text_files + openai_files:
        print(f"  {os.path.basename(path)}")

    if not args.no_tokenizer:
        import sys
        sys.path.insert(0, PROJECT_ROOT)
        from guppylm.prepare_data import train_tokenizer

        texts = [format_sample(s["input"], s["output"]) for s in samples]
        tokenizer_path = os.path.join(args.out_dir, "tokenizer.json")
        print(f"\n用 {len(texts):,} 条文本重新训练分词器（词表 {args.vocab_size}）...")
        tok = train_tokenizer(texts, tokenizer_path, vocab_size=args.vocab_size)
        print(f"  -> {tokenizer_path}（{tok.get_vocab_size()} tokens）")
        if tok.get_vocab_size() != 8000:
            print("提醒：词表大小与 GuppyConfig.vocab_size 不一致时需同步修改 guppylm/config.py")

    print("\n完成。用该数据训练：")
    print(f"  1. 将 guppylm/config.py 的 TrainConfig.data_dir 设为 \"{args.out_dir}\"")
    print("  2. python -m guppylm train")


if __name__ == "__main__":
    main()
